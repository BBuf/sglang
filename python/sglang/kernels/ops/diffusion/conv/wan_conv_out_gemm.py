# SPDX-License-Identifier: Apache-2.0
"""Minimal-dt strip-chunked GEMM + shift-accumulate for narrow-output 3x3x3 CausalConv3d.

For ``WanDecoder3d.conv_out`` (``Cin=96 -> Cout=3``, ``kernel_size=(3, 3, 3)``,
FP32 with TF32 enabled), cuDNN falls back to an Ampere ``sm80_xmma_128x16``
implicit-GEMM kernel plus a ``convertTensor`` pre-pass (~5.75 ms per chunk at
``4x720x1280``, plus ~1.20 ms and 2.12 GiB of ``cat_pad_channels_last_3d``
input materialization).

Decomposing the ``3x3x3`` convolution into per-frame 1x1x1 channel projections
(evaluating only each input frame's active temporal taps ``dt in [dt_lo, dt_hi]``,
padded to an 8-aligned GEMM width ``32 / 56 / 88``) followed by a Triton
3x3x3 shift-accumulate kernel:

- runs the channel reduction on native SM90+ TF32 Tensor Cores via ``torch.mm``,
- reads ``(cache_x, x)`` directly without materializing the padded 5D input
  (cutting peak temporary memory by ~1.5-1.8 GiB on 1 GPU / ~0.9 GiB/GPU on 2 GPUs),
- preserves or improves FP64-oracle accuracy relative to cuDNN TF32, and
- supports both single-GPU and height-sharded multi-GPU ``SpatialParallelCausalConv3d``
  by exchanging only 1 top/bottom border row over P2P.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F
import triton  # type: ignore
import triton.language as tl  # type: ignore

# Cap per-strip projection workspace at ~320 MiB to keep peak VRAM well below
# the 2.12 GiB padded conv_out input buffer it replaces.
_TARGET_WORKSPACE_BYTES = 320 * 1024 * 1024
_SUPPORTED_COUT = 3


def _is_dense_cl3d(x: torch.Tensor) -> bool:
    if x.dim() != 5:
        return False
    b, c, t, h, w = x.shape
    return (
        c > 1
        and x.stride(1) == 1
        and x.stride(4) == c
        and x.stride(3) == w * c
        and (t == 1 or x.stride(2) == h * w * c)
        and (b == 1 or x.stride(0) == t * h * w * c)
    )


def _pack_dt_weights(weight: torch.Tensor) -> dict[tuple[int, int], torch.Tensor]:
    """Pack ``[Cout=3, Cin, 3, 3, 3]`` into 8-aligned ``[Cin, pad_n]`` slices per active ``dt`` range."""
    key = (weight._version, weight.data_ptr(), weight.dtype, weight.device)
    cached = getattr(weight, "_sgl_conv_out_gemm_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]

    cout, cin = weight.shape[0], weight.shape[1]
    assert cout == _SUPPORTED_COUT
    # [Cin, kt=3, kh=3, kw=3, co=3] -> [Cin, 3, 27]
    w_raw = weight.permute(1, 2, 3, 4, 0).reshape(cin, 3, 27).contiguous()
    table: dict[tuple[int, int], torch.Tensor] = {}
    for dt_lo in range(3):
        for dt_hi in range(dt_lo, 3):
            cols = (dt_hi - dt_lo + 1) * 27
            pad_n = ((cols + 7) // 8) * 8  # 32, 56, 88
            wp = torch.zeros((cin, pad_n), device=weight.device, dtype=weight.dtype)
            wp[:, :cols] = w_raw[:, dt_lo : dt_hi + 1, :].reshape(cin, cols)
            table[(dt_lo, dt_hi)] = wp
    # Also cache 2D last-tap weight for T == 1, cache_x is None fast path.
    table[(-1, -1)] = weight[:, :, -1, :, :].contiguous(
        memory_format=torch.channels_last
    )
    weight._sgl_conv_out_gemm_cache = (key, table)
    return table


@triton.jit
def _shift_accum_one_frame_kernel(
    p0_ptr,
    p1_ptr,
    p2_ptr,
    bias_ptr,
    out_ptr,
    h0,
    H_strip,
    H_full,
    H_in,
    h_pad_top,
    W,
    t_out,
    s0_n: tl.constexpr,
    s1_n: tl.constexpr,
    s2_n: tl.constexpr,
    off0: tl.constexpr,
    off1: tl.constexpr,
    off2: tl.constexpr,
    HAS_P0: tl.constexpr,
    HAS_P1: tl.constexpr,
    HAS_P2: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_w = tl.program_id(0)
    hs = tl.program_id(1)
    if hs >= H_strip:
        return

    w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = w < W

    if HAS_BIAS:
        a0 = tl.full((BLOCK_W,), tl.load(bias_ptr + 0).to(tl.float32), tl.float32)
        a1 = tl.full((BLOCK_W,), tl.load(bias_ptr + 1).to(tl.float32), tl.float32)
        a2 = tl.full((BLOCK_W,), tl.load(bias_ptr + 2).to(tl.float32), tl.float32)
    else:
        a0 = tl.zeros((BLOCK_W,), dtype=tl.float32)
        a1 = tl.zeros((BLOCK_W,), dtype=tl.float32)
        a2 = tl.zeros((BLOCK_W,), dtype=tl.float32)

    w_l = w - 1
    w_r = w + 1
    m_l = w_mask & (w_l >= 0)
    m_r = w_mask & (w_r < W)

    for dh in tl.static_range(3):
        hi = hs + dh - 1 + h_pad_top
        if hi >= 0 and hi < H_in:
            dh_off = dh * 9
            if HAS_P0:
                row0 = hi.to(tl.int64) * W * s0_n + off0 + dh_off
                o_l = row0 + w_l.to(tl.int64) * s0_n
                o_c = row0 + w.to(tl.int64) * s0_n + 3
                o_r = row0 + w_r.to(tl.int64) * s0_n + 6
                a0 += tl.load(p0_ptr + o_l + 0, mask=m_l, other=0.0).to(tl.float32)
                a1 += tl.load(p0_ptr + o_l + 1, mask=m_l, other=0.0).to(tl.float32)
                a2 += tl.load(p0_ptr + o_l + 2, mask=m_l, other=0.0).to(tl.float32)
                a0 += tl.load(p0_ptr + o_c + 0, mask=w_mask, other=0.0).to(tl.float32)
                a1 += tl.load(p0_ptr + o_c + 1, mask=w_mask, other=0.0).to(tl.float32)
                a2 += tl.load(p0_ptr + o_c + 2, mask=w_mask, other=0.0).to(tl.float32)
                a0 += tl.load(p0_ptr + o_r + 0, mask=m_r, other=0.0).to(tl.float32)
                a1 += tl.load(p0_ptr + o_r + 1, mask=m_r, other=0.0).to(tl.float32)
                a2 += tl.load(p0_ptr + o_r + 2, mask=m_r, other=0.0).to(tl.float32)
            if HAS_P1:
                row1 = hi.to(tl.int64) * W * s1_n + off1 + dh_off
                o_l = row1 + w_l.to(tl.int64) * s1_n
                o_c = row1 + w.to(tl.int64) * s1_n + 3
                o_r = row1 + w_r.to(tl.int64) * s1_n + 6
                a0 += tl.load(p1_ptr + o_l + 0, mask=m_l, other=0.0).to(tl.float32)
                a1 += tl.load(p1_ptr + o_l + 1, mask=m_l, other=0.0).to(tl.float32)
                a2 += tl.load(p1_ptr + o_l + 2, mask=m_l, other=0.0).to(tl.float32)
                a0 += tl.load(p1_ptr + o_c + 0, mask=w_mask, other=0.0).to(tl.float32)
                a1 += tl.load(p1_ptr + o_c + 1, mask=w_mask, other=0.0).to(tl.float32)
                a2 += tl.load(p1_ptr + o_c + 2, mask=w_mask, other=0.0).to(tl.float32)
                a0 += tl.load(p1_ptr + o_r + 0, mask=m_r, other=0.0).to(tl.float32)
                a1 += tl.load(p1_ptr + o_r + 1, mask=m_r, other=0.0).to(tl.float32)
                a2 += tl.load(p1_ptr + o_r + 2, mask=m_r, other=0.0).to(tl.float32)
            if HAS_P2:
                row2 = hi.to(tl.int64) * W * s2_n + off2 + dh_off
                o_l = row2 + w_l.to(tl.int64) * s2_n
                o_c = row2 + w.to(tl.int64) * s2_n + 3
                o_r = row2 + w_r.to(tl.int64) * s2_n + 6
                a0 += tl.load(p2_ptr + o_l + 0, mask=m_l, other=0.0).to(tl.float32)
                a1 += tl.load(p2_ptr + o_l + 1, mask=m_l, other=0.0).to(tl.float32)
                a2 += tl.load(p2_ptr + o_l + 2, mask=m_l, other=0.0).to(tl.float32)
                a0 += tl.load(p2_ptr + o_c + 0, mask=w_mask, other=0.0).to(tl.float32)
                a1 += tl.load(p2_ptr + o_c + 1, mask=w_mask, other=0.0).to(tl.float32)
                a2 += tl.load(p2_ptr + o_c + 2, mask=w_mask, other=0.0).to(tl.float32)
                a0 += tl.load(p2_ptr + o_r + 0, mask=m_r, other=0.0).to(tl.float32)
                a1 += tl.load(p2_ptr + o_r + 1, mask=m_r, other=0.0).to(tl.float32)
                a2 += tl.load(p2_ptr + o_r + 2, mask=m_r, other=0.0).to(tl.float32)

    h = h0 + hs
    out_base = (tl.full((), t_out, tl.int64) * H_full + h.to(tl.int64)) * W * 3 + w.to(
        tl.int64
    ) * 3
    tl.store(out_ptr + out_base + 0, a0.to(out_ptr.dtype.element_ty), mask=w_mask)
    tl.store(out_ptr + out_base + 1, a1.to(out_ptr.dtype.element_ty), mask=w_mask)
    tl.store(out_ptr + out_base + 2, a2.to(out_ptr.dtype.element_ty), mask=w_mask)


def _exchange_single_row_halos(
    frames: list[torch.Tensor],
    parallel_group,
) -> tuple[list[torch.Tensor] | None, list[torch.Tensor] | None]:
    """Exchange 1 top row and 1 bottom row of ``frames`` (each ``[H, W, C]``) across neighbors."""
    rank = parallel_group.rank_in_group
    world_size = parallel_group.world_size
    if world_size <= 1:
        return None, None
    group = parallel_group.device_group
    group_ranks = parallel_group.ranks
    tin = len(frames)
    w, c = frames[0].shape[1], frames[0].shape[2]
    dtype = frames[0].dtype
    device = frames[0].device

    recv_top = (
        torch.empty((tin, 1, w, c), device=device, dtype=dtype) if rank > 0 else None
    )
    recv_bot = (
        torch.empty((tin, 1, w, c), device=device, dtype=dtype)
        if rank < world_size - 1
        else None
    )
    p2p_ops = []
    if rank > 0:
        prev_rank = group_ranks[rank - 1]
        send_top = torch.stack([f[0:1] for f in frames], dim=0).contiguous()
        p2p_ops.append(dist.P2POp(dist.irecv, recv_top, prev_rank, group))
        p2p_ops.append(dist.P2POp(dist.isend, send_top, prev_rank, group))
    if rank < world_size - 1:
        next_rank = group_ranks[rank + 1]
        send_bot = torch.stack([f[-1:] for f in frames], dim=0).contiguous()
        p2p_ops.append(dist.P2POp(dist.isend, send_bot, next_rank, group))
        p2p_ops.append(dist.P2POp(dist.irecv, recv_bot, next_rank, group))
    if p2p_ops:
        reqs = dist.batch_isend_irecv(p2p_ops)
        for req in reqs:
            req.wait()
    top_list = [recv_top[i] for i in range(tin)] if recv_top is not None else None
    bot_list = [recv_bot[i] for i in range(tin)] if recv_bot is not None else None
    return top_list, bot_list


def _compute_h_strip(H: int, W: int, total_cols: int, elem_bytes: int) -> int:
    bytes_per_row = max(1, W * total_cols * elem_bytes)
    max_rows = max(16, _TARGET_WORKSPACE_BYTES // bytes_per_row - 2)
    return min(H, max_rows)


def try_wan_conv_out_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    cache_x: torch.Tensor | None = None,
    parallel_group=None,
) -> torch.Tensor | None:
    """Fast path for narrow-output ``3x3x3`` causal ``conv_out`` (``Cout == 3``).

    Returns the ``channels_last_3d`` output tensor ``[1, 3, T, H, W]`` on
    supported CUDA FP32/TF32 inputs, or ``None`` when the caller should fall
    back to its standard path.
    """
    if (
        not x.is_cuda
        or torch.version.hip is not None
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or x.dtype != torch.float32
        or weight.dtype != torch.float32
        or not torch.backends.cudnn.allow_tf32
    ):
        return None
    if (
        x.dim() != 5
        or x.shape[0] != 1
        or weight.dim() != 5
        or weight.shape[0] != _SUPPORTED_COUT
        or weight.shape[2:] != (3, 3, 3)
        or weight.shape[1] != x.shape[1]
        or weight.shape[1] < 32
        or weight.shape[1] % 8 != 0
        or not _is_dense_cl3d(x)
    ):
        return None
    if cache_x is not None:
        if (
            not _is_dense_cl3d(cache_x)
            or cache_x.device != x.device
            or cache_x.dtype != x.dtype
            or cache_x.shape[0] != 1
            or cache_x.shape[1] != x.shape[1]
            or cache_x.shape[2] > 2
            or cache_x.shape[3:] != x.shape[3:]
        ):
            return None
    if bias is not None and (
        not bias.is_cuda
        or bias.device != x.device
        or bias.dtype != x.dtype
        or bias.numel() != _SUPPORTED_COUT
    ):
        return None

    _, cin, T, H, W = x.shape
    if T == 0 or H == 0 or W == 0:
        return None

    # Only accelerate shapes large enough that cuDNN's sm80_xmma + convertTensor
    # dominates kernel launch overhead (32768 still covers 4-GPU/8-GPU shards).
    if T * H * W < 32768:
        return None

    w_table = _pack_dt_weights(weight)

    # Single-frame T == 1 with no temporal history: collapse directly to Conv2d.
    if T == 1 and cache_x is None and parallel_group is None:
        x2d = x.as_strided((1, cin, H, W), (H * W * cin, 1, W * cin, cin))
        y2d = F.conv2d(x2d, w_table[(-1, -1)], bias, stride=1, padding=1)
        if y2d.is_contiguous(memory_format=torch.channels_last):
            return y2d.as_strided((1, 3, 1, H, W), (H * W * 3, 1, H * W * 3, W * 3, 3))
        return y2d.unsqueeze(2).contiguous(memory_format=torch.channels_last_3d)

    Tc = 0 if cache_x is None else cache_x.shape[2]
    pad_t_zero = 2 - Tc
    Tin = Tc + T

    xv = x.permute(0, 2, 3, 4, 1).view(T, H, W, cin)
    cxv = cache_x.permute(0, 2, 3, 4, 1).view(Tc, H, W, cin) if Tc > 0 else None
    frames = [cxv[i] for i in range(Tc)] + [xv[i] for i in range(T)]

    # Active dt range for each real input frame ti (at padded temporal index ti + pad_t_zero).
    ranges: list[tuple[int, int]] = []
    for ti in range(Tin):
        t_pad = ti + pad_t_zero
        dt_lo = max(0, t_pad - (T - 1))
        dt_hi = min(2, t_pad)
        ranges.append((dt_lo, dt_hi))

    top_halo_rows, bot_halo_rows = (
        _exchange_single_row_halos(frames, parallel_group)
        if parallel_group is not None
        else (None, None)
    )

    total_cols = sum(w_table[r].shape[1] for r in ranges)
    h_strip = _compute_h_strip(H, W, total_cols, x.element_size())

    out = torch.empty(
        (1, 3, T, H, W),
        device=x.device,
        dtype=x.dtype,
        memory_format=torch.channels_last_3d,
    )
    outv = out.permute(0, 2, 3, 4, 1).view(T, H, W, 3)

    max_hin = min(H, h_strip) + 2
    bufs = [
        torch.empty((max_hin, W, w_table[r].shape[1]), device=x.device, dtype=x.dtype)
        for r in ranges
    ]
    bias_contig = bias.reshape(-1).contiguous() if bias is not None else out

    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        for h0 in range(0, H, h_strip):
            h1 = min(H, h0 + h_strip)
            use_top_ext = h0 == 0 and top_halo_rows is not None
            use_bot_ext = h1 == H and bot_halo_rows is not None
            in_h0 = max(0, h0 - 1)
            in_h1 = min(H, h1 + 1)
            local_hin = in_h1 - in_h0
            h_pad_top = (1 if use_top_ext else 0) + (h0 - in_h0)
            hin = local_hin + (1 if use_top_ext else 0) + (1 if use_bot_ext else 0)

            projs: list[torch.Tensor] = []
            for ti, r in enumerate(ranges):
                wp = w_table[r]
                pad_n = wp.shape[1]
                buf = bufs[ti][:hin]
                row_cursor = 0
                if use_top_ext:
                    torch.mm(
                        top_halo_rows[ti].reshape(W, cin),
                        wp,
                        out=buf[0].reshape(W, pad_n),
                    )
                    row_cursor = 1
                local_slice = frames[ti][in_h0:in_h1]
                torch.mm(
                    local_slice.reshape(local_hin * W, cin),
                    wp,
                    out=buf[row_cursor : row_cursor + local_hin].reshape(
                        local_hin * W, pad_n
                    ),
                )
                row_cursor += local_hin
                if use_bot_ext:
                    torch.mm(
                        bot_halo_rows[ti].reshape(W, cin),
                        wp,
                        out=buf[row_cursor].reshape(W, pad_n),
                    )
                projs.append(buf)

            strip_h = h1 - h0
            BLOCK_W = 256
            grid = (triton.cdiv(W, BLOCK_W), strip_h)
            dummy = projs[0]
            for t_out in range(T):
                # Map dt = 0, 1, 2 to input frame ti = t_out + dt - pad_t_zero.
                ptrs = [dummy, dummy, dummy]
                sn = [32, 32, 32]
                offs = [0, 0, 0]
                has = [False, False, False]
                for dt in range(3):
                    ti = t_out + dt - pad_t_zero
                    if 0 <= ti < Tin:
                        dt_lo, dt_hi = ranges[ti]
                        if dt_lo <= dt <= dt_hi:
                            ptrs[dt] = projs[ti]
                            sn[dt] = projs[ti].shape[2]
                            offs[dt] = (dt - dt_lo) * 27
                            has[dt] = True
                _shift_accum_one_frame_kernel[grid](
                    ptrs[0],
                    ptrs[1],
                    ptrs[2],
                    bias_contig,
                    outv,
                    h0,
                    strip_h,
                    H,
                    hin,
                    h_pad_top,
                    W,
                    t_out,
                    s0_n=sn[0],
                    s1_n=sn[1],
                    s2_n=sn[2],
                    off0=offs[0],
                    off1=offs[1],
                    off2=offs[2],
                    HAS_P0=has[0],
                    HAS_P1=has[1],
                    HAS_P2=has[2],
                    HAS_BIAS=(bias is not None),
                    BLOCK_W=BLOCK_W,
                    num_warps=8,
                )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32

    return out
