# SPDX-License-Identifier: Apache-2.0
"""Unit and CUDA bit-exactness tests for SM100+ 256-bit quarter-warp QKNorm+RoPE."""

import pytest
import torch

from sglang.kernels.ops.diffusion.rope.qknorm_rope_jit import (
    _jit_qknorm_rope_module,
    fused_inplace_qknorm_rope,
    fused_qknorm_rope_out_of_place,
    fused_qknorm_rope_out_of_place_qkv,
)

_IS_SM100_PLUS_CUDA = (
    torch.cuda.is_available()
    and torch.version.hip is None
    and torch.cuda.get_device_capability()[0] >= 10
)


def _make_qkv_and_cache(
    T: int,
    Hq: int,
    Hk: int,
    rope_dim: int,
    full_width: bool,
    dtype: torch.dtype,
    cache_dtype: torch.dtype,
    pos_dtype: torch.dtype,
    seed: int,
):
    device = torch.device("cuda")
    g = torch.Generator(device="cpu").manual_seed(seed)
    qkv = (3 * torch.randn(T, (Hq + 2 * Hk) * 128, generator=g)).to(device, dtype)
    q = qkv[:, : Hq * 128].view(T, Hq, 128)
    k = qkv[:, Hq * 128 : (Hq + Hk) * 128].view(T, Hk, 128)
    v = qkv[:, (Hq + Hk) * 128 :].view(T, Hk, 128)
    qw = (torch.rand(128, generator=g) + 0.5).to(device, dtype)
    kw = (torch.rand(128, generator=g) + 0.5).to(device, dtype)
    freqs = 50 * torch.randn(T, rope_dim if full_width else rope_dim // 2, generator=g)
    cache = (
        torch.cat((freqs.cos(), freqs.sin()), -1).to(device, cache_dtype).contiguous()
    )
    pos = torch.randperm(T, generator=g).to(device, pos_dtype)
    return qkv, q, k, v, qw, kw, cache, pos


@pytest.mark.skipif(
    not _IS_SM100_PLUS_CUDA, reason="requires NVIDIA Blackwell SM100+ CUDA"
)
@pytest.mark.parametrize(
    "T,Hq,Hk,rope_dim,is_neox,round_norm,full_width,dtype,cache_dtype,pos_dtype,oop,copy_v",
    [
        # NeoX rounded (MiniMax-H3, LTX-2, Wan-style)
        (
            1037,
            8,
            8,
            96,
            True,
            True,
            False,
            torch.bfloat16,
            torch.bfloat16,
            torch.int32,
            False,
            False,
        ),
        (
            1037,
            56,
            56,
            96,
            True,
            True,
            False,
            torch.bfloat16,
            torch.bfloat16,
            torch.int64,
            True,
            False,
        ),
        (
            1037,
            16,
            4,
            96,
            True,
            True,
            False,
            torch.bfloat16,
            torch.bfloat16,
            torch.int32,
            True,
            True,
        ),
        (
            513,
            8,
            8,
            128,
            True,
            True,
            False,
            torch.float16,
            torch.float16,
            torch.int32,
            False,
            False,
        ),
        (
            513,
            8,
            8,
            128,
            True,
            True,
            True,
            torch.bfloat16,
            torch.bfloat16,
            torch.int64,
            True,
            False,
        ),
        (
            513,
            8,
            8,
            64,
            True,
            True,
            False,
            torch.bfloat16,
            torch.bfloat16,
            torch.int32,
            False,
            False,
        ),
        (
            513,
            8,
            8,
            32,
            True,
            True,
            False,
            torch.bfloat16,
            torch.bfloat16,
            torch.int32,
            True,
            False,
        ),
        # Interleaved rounded
        (
            513,
            8,
            8,
            128,
            False,
            True,
            False,
            torch.bfloat16,
            torch.bfloat16,
            torch.int32,
            False,
            False,
        ),
        (
            513,
            8,
            8,
            128,
            False,
            True,
            True,
            torch.bfloat16,
            torch.bfloat16,
            torch.int64,
            True,
            False,
        ),
        (
            513,
            8,
            8,
            64,
            False,
            True,
            False,
            torch.float16,
            torch.float16,
            torch.int32,
            True,
            True,
        ),
        # Interleaved unrounded FP32 (FLUX / Qwen-Image / Joy)
        (
            1037,
            8,
            8,
            128,
            False,
            False,
            False,
            torch.bfloat16,
            torch.float32,
            torch.int64,
            False,
            False,
        ),
        (
            1037,
            8,
            8,
            128,
            False,
            False,
            False,
            torch.bfloat16,
            torch.float32,
            torch.int32,
            True,
            True,
        ),
        (
            513,
            8,
            8,
            64,
            False,
            False,
            False,
            torch.bfloat16,
            torch.bfloat16,
            torch.int64,
            False,
            False,
        ),
        (
            513,
            8,
            8,
            64,
            False,
            False,
            True,
            torch.float16,
            torch.float16,
            torch.int32,
            True,
            False,
        ),
        # Non-multiple-of-4 head count fallback (e.g., H=2 pipe chunks, H=7)
        (
            513,
            2,
            2,
            96,
            True,
            True,
            False,
            torch.bfloat16,
            torch.bfloat16,
            torch.int32,
            True,
            False,
        ),
        (
            513,
            7,
            7,
            96,
            True,
            True,
            False,
            torch.bfloat16,
            torch.bfloat16,
            torch.int32,
            False,
            False,
        ),
    ],
)
def test_quarter_warp_128_bit_exact_against_warp_oracle(
    T,
    Hq,
    Hk,
    rope_dim,
    is_neox,
    round_norm,
    full_width,
    dtype,
    cache_dtype,
    pos_dtype,
    oop,
    copy_v,
):
    qkv, q, k, v, qw, kw, cache, pos = _make_qkv_and_cache(
        T,
        Hq,
        Hk,
        rope_dim,
        full_width,
        dtype,
        cache_dtype,
        pos_dtype,
        seed=rope_dim + Hq,
    )
    ref_mod = _jit_qknorm_rope_module(
        128,
        rope_dim,
        is_neox,
        dtype,
        cache_dtype,
        round_norm,
        False,
        full_width,
        oop,
        half_warp=False,
        copy_v=copy_v,
    )
    new_mod = _jit_qknorm_rope_module(
        128,
        rope_dim,
        is_neox,
        dtype,
        cache_dtype,
        round_norm,
        False,
        full_width,
        oop,
        half_warp=True,
        copy_v=copy_v,
    )
    if copy_v:
        qo_r = torch.empty(T, Hq, 128, device="cuda", dtype=dtype)
        ko_r = torch.empty(T, Hk, 128, device="cuda", dtype=dtype)
        vo_r = torch.empty(T, Hk, 128, device="cuda", dtype=dtype)
        qo_n = torch.empty_like(qo_r)
        ko_n = torch.empty_like(ko_r)
        vo_n = torch.empty_like(vo_r)
        before = qkv.clone()
        ref_mod.qknorm_rope_out_of_place_qkv(
            q, k, v, qo_r, ko_r, vo_r, qw, kw, cache, pos, 1e-5
        )
        new_mod.qknorm_rope_out_of_place_qkv(
            q, k, v, qo_n, ko_n, vo_n, qw, kw, cache, pos, 1e-5
        )
        assert torch.equal(qkv, before)
        assert torch.equal(qo_r, qo_n)
        assert torch.equal(ko_r, ko_n)
        assert torch.equal(vo_r, vo_n)
    elif oop:
        qo_r = torch.empty(T, Hq, 128, device="cuda", dtype=dtype)
        ko_r = torch.empty(T, Hk, 128, device="cuda", dtype=dtype)
        qo_n = torch.empty_like(qo_r)
        ko_n = torch.empty_like(ko_r)
        before = qkv.clone()
        ref_mod.qknorm_rope_out_of_place(q, k, qo_r, ko_r, qw, kw, cache, pos, 1e-5)
        new_mod.qknorm_rope_out_of_place(q, k, qo_n, ko_n, qw, kw, cache, pos, 1e-5)
        assert torch.equal(qkv, before)
        assert torch.equal(qo_r, qo_n)
        assert torch.equal(ko_r, ko_n)
    else:
        qr, kr = q.clone(), k.clone()
        qn, kn = q.clone(), k.clone()
        ref_mod.qknorm_rope(qr, kr, qw, kw, cache, pos, 1e-5)
        new_mod.qknorm_rope(qn, kn, qw, kw, cache, pos, 1e-5)
        assert torch.equal(qr, qn)
        assert torch.equal(kr, kn)


@pytest.mark.skipif(
    not _IS_SM100_PLUS_CUDA, reason="requires NVIDIA Blackwell SM100+ CUDA"
)
def test_quarter_warp_128_unaligned_fallback_and_cuda_graph():
    T, H, rope_dim = 517, 8, 96
    device = torch.device("cuda")
    torch.manual_seed(42)

    # 16-byte aligned (NOT 32-byte aligned) base pointer -> must fall back cleanly and match oracle
    backing = torch.randn(T, (2 * H * 128) + 8, device=device, dtype=torch.bfloat16)
    q_unaligned = backing[:, 8 : 8 + H * 128].view(T, H, 128)
    k_unaligned = backing[:, 8 + H * 128 :].view(T, H, 128)
    assert q_unaligned.data_ptr() % 32 == 16
    qw = torch.rand(128, device=device, dtype=torch.bfloat16) + 0.5
    kw = torch.rand(128, device=device, dtype=torch.bfloat16) + 0.5
    freqs = torch.randn(T, rope_dim // 2, device=device)
    cache = torch.cat((freqs.cos(), freqs.sin()), -1).to(torch.bfloat16).contiguous()
    pos = torch.arange(T, device=device, dtype=torch.int32)

    ref_mod = _jit_qknorm_rope_module(
        128,
        rope_dim,
        True,
        torch.bfloat16,
        torch.bfloat16,
        True,
        False,
        False,
        True,
        half_warp=False,
    )
    qo_ref = torch.empty(T, H, 128, device=device, dtype=torch.bfloat16)
    ko_ref = torch.empty_like(qo_ref)
    qo_got = torch.empty_like(qo_ref)
    ko_got = torch.empty_like(ko_ref)
    ref_mod.qknorm_rope_out_of_place(
        q_unaligned, k_unaligned, qo_ref, ko_ref, qw, kw, cache, pos, 1e-6
    )
    fused_qknorm_rope_out_of_place(
        q_unaligned,
        k_unaligned,
        qo_got,
        ko_got,
        qw,
        kw,
        cache,
        pos,
        is_neox=True,
        eps=1e-6,
        head_dim=128,
        rope_dim=rope_dim,
        round_norm_before_rope=True,
    )
    assert torch.equal(qo_got, qo_ref)
    assert torch.equal(ko_got, ko_ref)

    # CUDA Graph capture & replay on 32-byte aligned OOP+V path
    qkv = torch.randn(T, 3, H, 128, device=device, dtype=torch.bfloat16)
    q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
    qo_e, ko_e, vo_e = (
        torch.empty(T, H, 128, device=device, dtype=torch.bfloat16) for _ in range(3)
    )
    qo_g, ko_g, vo_g = (torch.empty_like(qo_e) for _ in range(3))
    fused_qknorm_rope_out_of_place_qkv(
        q,
        k,
        v,
        qo_e,
        ko_e,
        vo_e,
        qw,
        kw,
        cache,
        pos,
        is_neox=True,
        eps=1e-6,
        head_dim=128,
        rope_dim=rope_dim,
        round_norm_before_rope=True,
    )
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fused_qknorm_rope_out_of_place_qkv(
            q,
            k,
            v,
            qo_g,
            ko_g,
            vo_g,
            qw,
            kw,
            cache,
            pos,
            is_neox=True,
            eps=1e-6,
            head_dim=128,
            rope_dim=rope_dim,
            round_norm_before_rope=True,
        )
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(qo_g, qo_e)
    assert torch.equal(ko_g, ko_e)
    assert torch.equal(vo_g, vo_e)

    # In-place API sanity check
    qi, ki = q.clone(), k.clone()
    fused_inplace_qknorm_rope(
        qi,
        ki,
        qw,
        kw,
        cache,
        pos,
        is_neox=True,
        eps=1e-6,
        head_dim=128,
        rope_dim=rope_dim,
        round_norm_before_rope=True,
    )
    assert torch.equal(qi, qo_e)
    assert torch.equal(ki, ko_e)
