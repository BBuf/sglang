# SPDX-License-Identifier: Apache-2.0
"""2D L2-resident tiled Flash-GEMM attention for wide-head Wan VAE bottlenecks.

``WanAttentionBlock`` / ``WanDistAttentionBlock`` run single-head spatial
self-attention with ``head_dim > 256`` (384 on Wan 2.1/2.2 14B, 512 on 5B).
Because cuDNN FlashAttention caps at ``head_dim <= 256``, PyTorch SDPA falls
back to an SM80 memory-efficient FMHA kernel (non-Tensor-Core for FP32).

This module tiles both query and key/value sequences into 4096-token blocks
using native FP16/BF16 Tensor Core batched GEMMs with FP32 accumulation
(``torch.bmm(..., out_dtype=torch.float32)``) and a spill-free single-pass
Triton online softmax. For FP32 inputs (gated on ``cudnn.allow_tf32``), exact
power-of-2 dynamic scaling computed entirely on device (zero host sync) maps
Q/K/V into normal FP16 range while keeping 11-bit significand precision and
preserving extreme dynamic range and NaN/Inf values.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_Q_TILE = 4096
_K_TILE = 4096
_MIN_SIDE = 2048
_MIN_AREA = 4096 * 4096
_MAX_HEAD_DIM = 1024


@triton.jit
def _pow2_scale_from_amax(amax_ptr):
    amax = tl.load(amax_ptr).to(tl.float32)
    bits = amax.to(tl.int32, bitcast=True)
    exp_biased = (bits >> 23) & 0xFF
    valid = (exp_biased > 0) & (exp_biased < 255)
    exp = exp_biased - 127
    # Map max|x| into [64, 128) via exact power-of-2 exponent shift so dot
    # products stay well below FP16 max and values stay above FP16 subnormals.
    k = tl.maximum(tl.minimum(6 - exp, 120), -120)
    inv_s = tl.where(valid, ((127 + k) << 23).to(tl.float32, bitcast=True), 1.0)
    out_s = tl.where(valid, ((127 - k) << 23).to(tl.float32, bitcast=True), 1.0)
    return inv_s, out_s


@triton.jit
def _scale_cast_to_fp16_kernel(
    src_ptr,
    dst_ptr,
    amax_ptr,
    D,
    stride_sb,
    stride_sm,
    stride_db,
    stride_dm,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    batch = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    inv_s, _ = _pow2_scale_from_amax(amax_ptr)
    v = tl.load(
        src_ptr + batch * stride_sb + row * stride_sm + cols, mask=mask, other=0.0
    ).to(tl.float32)
    tl.store(
        dst_ptr + batch * stride_db + row * stride_dm + cols,
        (v * inv_s).to(tl.float16),
        mask=mask,
    )


@triton.jit
def _online_softmax_fp32_to_half(
    logits_ptr,
    probs_ptr,
    m_ptr,
    l_ptr,
    alpha_ptr,
    q_amax_ptr,
    k_amax_ptr,
    N,
    stride_lb,
    stride_lm,
    stride_pb,
    stride_pm,
    stride_mb,
    BASE_SCALE,
    USE_QK_SCALE: tl.constexpr,
    IS_FIRST: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    batch = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    l_row_ptr = logits_ptr + batch * stride_lb + row * stride_lm + cols
    p_row_ptr = probs_ptr + batch * stride_pb + row * stride_pm + cols
    s = tl.load(l_row_ptr, mask=mask, other=-float("inf")).to(tl.float32)
    if USE_QK_SCALE:
        _, q_out_s = _pow2_scale_from_amax(q_amax_ptr)
        _, k_out_s = _pow2_scale_from_amax(k_amax_ptr)
        # Apply sequentially so extreme complementary exponents cannot overflow.
        s = ((s * q_out_s) * k_out_s) * BASE_SCALE
    else:
        s = s * BASE_SCALE
    tile_m = tl.max(s, axis=0)
    # Propagate NaN rows instead of clamping them away.
    has_nan = tl.sum((s != s).to(tl.int32), axis=0) > 0
    tile_m = tl.where(has_nan, float("nan"), tile_m)

    state_off = batch * stride_mb + row
    if IS_FIRST:
        new_m = tile_m
        alpha = 0.0
        old_l = 0.0
    else:
        old_m = tl.load(m_ptr + state_off)
        old_l = tl.load(l_ptr + state_off)
        new_m = tl.where(
            (old_m != old_m) | (tile_m != tile_m),
            float("nan"),
            tl.maximum(old_m, tile_m),
        )
        alpha = tl.exp(old_m - new_m)
    p = tl.where(mask, tl.exp(s - new_m), 0.0)
    new_l = old_l * alpha + tl.sum(p, axis=0)
    tl.store(p_row_ptr, p.to(probs_ptr.dtype.element_ty), mask=mask)
    tl.store(m_ptr + state_off, new_m)
    tl.store(l_ptr + state_off, new_l)
    tl.store(alpha_ptr + state_off, alpha)


@triton.jit
def _acc_update_kernel(
    acc_ptr,
    pv_ptr,
    out_ptr,
    alpha_ptr,
    l_ptr,
    v_amax_ptr,
    D,
    stride_ab,
    stride_am,
    stride_pvb,
    stride_pvm,
    stride_ob,
    stride_om,
    stride_mb,
    USE_V_SCALE: tl.constexpr,
    IS_FIRST: tl.constexpr,
    IS_LAST: tl.constexpr,
    WRITE_OUT: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    batch = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    state_off = batch * stride_mb + row
    pv = tl.load(
        pv_ptr + batch * stride_pvb + row * stride_pvm + cols, mask=mask, other=0.0
    ).to(tl.float32)
    if IS_FIRST:
        val = pv
    else:
        alpha = tl.load(alpha_ptr + state_off)
        prev = tl.load(
            acc_ptr + batch * stride_ab + row * stride_am + cols, mask=mask, other=0.0
        ).to(tl.float32)
        val = prev * alpha + pv
    if IS_LAST:
        inv_l = 1.0 / tl.load(l_ptr + state_off)
        val = val * inv_l
        if USE_V_SCALE:
            _, v_out_s = _pow2_scale_from_amax(v_amax_ptr)
            val = val * v_out_s
    if WRITE_OUT:
        tl.store(
            out_ptr + batch * stride_ob + row * stride_om + cols,
            val.to(out_ptr.dtype.element_ty),
            mask=mask,
        )
    else:
        tl.store(acc_ptr + batch * stride_ab + row * stride_am + cols, val, mask=mask)


def can_use_wan_vae_tiled_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> bool:
    if (
        torch.version.cuda is None
        or torch.version.hip is not None
        or not q.is_cuda
        or not k.is_cuda
        or not v.is_cuda
        or q.device != k.device
        or q.device != v.device
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or q.ndim != 4
        or k.ndim != 4
        or v.ndim != 4
        or q.shape[1] != 1
        or k.shape[1] != 1
        or v.shape[1] != 1
        or q.shape[0] != k.shape[0]
        or k.shape != v.shape
        or q.shape[3] != k.shape[3]
        or q.dtype != k.dtype
        or q.dtype != v.dtype
        or q.stride(-1) != 1
        or k.stride(-1) != 1
        or v.stride(-1) != 1
    ):
        return False
    _, _, sq, d = q.shape
    sk = k.shape[2]
    if d <= 256 or d > _MAX_HEAD_DIM or sq < _MIN_SIDE or sk < _MIN_SIDE:
        return False
    if sq * sk < _MIN_AREA:
        return False
    if torch.cuda.get_device_capability(q.device)[0] < 8:
        return False
    if q.dtype == torch.float32:
        return bool(torch.backends.cudnn.allow_tf32)
    return q.dtype in (torch.bfloat16, torch.float16)


def try_wan_vae_tiled_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor | None:
    """2D L2-resident tiled Flash-GEMM for wide-head Wan VAE self-attention."""
    if not can_use_wan_vae_tiled_attention(q, k, v):
        return None
    b, _, sq, d = q.shape
    sk = k.shape[2]
    scale = d**-0.5
    q3 = q.squeeze(1)
    k3 = k.squeeze(1)
    v3 = v.squeeze(1)
    is_fp32 = q.dtype == torch.float32
    gemm_dtype = torch.float16 if is_fp32 else q.dtype

    qm_max = min(_Q_TILE, sq)
    kn_max = min(_K_TILE, sk)
    block_d = triton.next_power_of_2(d)
    n_k = (sk + _K_TILE - 1) // _K_TILE

    try:
        out = torch.empty((b, sq, d), device=q.device, dtype=q.dtype)
        logits_buf = torch.empty(
            (b, qm_max, kn_max), device=q.device, dtype=torch.float32
        )
        probs_buf = torch.empty((b, qm_max, kn_max), device=q.device, dtype=gemm_dtype)
        acc_buf = (
            out
            if is_fp32
            else torch.empty((b, qm_max, d), device=q.device, dtype=torch.float32)
        )
        pv_buf = torch.empty((b, qm_max, d), device=q.device, dtype=torch.float32)
        m_buf = torch.empty((b, qm_max), device=q.device, dtype=torch.float32)
        l_buf = torch.empty((b, qm_max), device=q.device, dtype=torch.float32)
        a_buf = torch.empty((b, qm_max), device=q.device, dtype=torch.float32)
        if is_fp32:
            q_gemm = torch.empty((b, sq, d), device=q.device, dtype=torch.float16)
            k_gemm = torch.empty((b, sk, d), device=q.device, dtype=torch.float16)
            v_gemm = torch.empty((b, sk, d), device=q.device, dtype=torch.float16)
        else:
            q_gemm, k_gemm, v_gemm = q3, k3, v3
    except torch.OutOfMemoryError:
        return None

    with torch.autocast("cuda", enabled=False):
        if is_fp32:
            q_amax = torch.linalg.vector_norm(q3, ord=float("inf"))
            k_amax = torch.linalg.vector_norm(k3, ord=float("inf"))
            v_amax = torch.linalg.vector_norm(v3, ord=float("inf"))
            _scale_cast_to_fp16_kernel[(sq, b)](
                q3,
                q_gemm,
                q_amax,
                d,
                q3.stride(0),
                q3.stride(1),
                q_gemm.stride(0),
                q_gemm.stride(1),
                BLOCK_D=block_d,
                num_warps=4,
            )
            _scale_cast_to_fp16_kernel[(sk, b)](
                k3,
                k_gemm,
                k_amax,
                d,
                k3.stride(0),
                k3.stride(1),
                k_gemm.stride(0),
                k_gemm.stride(1),
                BLOCK_D=block_d,
                num_warps=4,
            )
            _scale_cast_to_fp16_kernel[(sk, b)](
                v3,
                v_gemm,
                v_amax,
                d,
                v3.stride(0),
                v3.stride(1),
                v_gemm.stride(0),
                v_gemm.stride(1),
                BLOCK_D=block_d,
                num_warps=4,
            )
        else:
            q_amax = k_amax = v_amax = m_buf

        kt_gemm = k_gemm.transpose(1, 2)
        for q0 in range(0, sq, _Q_TILE):
            qm = min(_Q_TILE, sq - q0)
            q_blk = q_gemm[:, q0 : q0 + qm]
            out_blk = out[:, q0 : q0 + qm]
            acc_blk = out_blk if is_fp32 else acc_buf[:, :qm]
            pv_blk = pv_buf[:, :qm]
            m_blk = m_buf[:, :qm]
            l_blk = l_buf[:, :qm]
            a_blk = a_buf[:, :qm]
            stride_mb = m_blk.stride(0)

            for ki in range(n_k):
                k0 = ki * _K_TILE
                kn = min(_K_TILE, sk - k0)
                is_first = ki == 0
                is_last = ki == n_k - 1
                logits_view = logits_buf.reshape(-1)[: b * qm * kn].view(b, qm, kn)
                probs_view = probs_buf.reshape(-1)[: b * qm * kn].view(b, qm, kn)

                torch.bmm(
                    q_blk,
                    kt_gemm[:, :, k0 : k0 + kn],
                    out=logits_view,
                    out_dtype=torch.float32,
                )
                _online_softmax_fp32_to_half[(qm, b)](
                    logits_view,
                    probs_view,
                    m_blk,
                    l_blk,
                    a_blk,
                    q_amax,
                    k_amax,
                    kn,
                    logits_view.stride(0),
                    logits_view.stride(1),
                    probs_view.stride(0),
                    probs_view.stride(1),
                    stride_mb,
                    scale,
                    USE_QK_SCALE=is_fp32,
                    IS_FIRST=is_first,
                    BLOCK_N=_K_TILE,
                    num_warps=8,
                )
                torch.bmm(
                    probs_view,
                    v_gemm[:, k0 : k0 + kn],
                    out=pv_blk,
                    out_dtype=torch.float32,
                )
                _acc_update_kernel[(qm, b)](
                    acc_blk,
                    pv_blk,
                    out_blk,
                    a_blk,
                    l_blk,
                    v_amax,
                    d,
                    acc_blk.stride(0),
                    acc_blk.stride(1),
                    pv_blk.stride(0),
                    pv_blk.stride(1),
                    out_blk.stride(0),
                    out_blk.stride(1),
                    stride_mb,
                    USE_V_SCALE=is_fp32,
                    IS_FIRST=is_first,
                    IS_LAST=is_last,
                    WRITE_OUT=is_last,
                    BLOCK_D=block_d,
                    num_warps=4,
                )

    return out.unsqueeze(1)
