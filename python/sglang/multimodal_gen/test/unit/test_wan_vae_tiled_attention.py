# SPDX-License-Identifier: Apache-2.0
"""Unit tests for 2D L2-resident tiled Flash-GEMM attention in Wan VAE."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion.attention import wan_vae_attn
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    VaeFastPathGate,
    register_vae_fast_path_gate,
    use_vae_decode_quality,
)
from sglang.multimodal_gen.runtime.models.vaes.wanvae import (
    WanAttentionBlock,
    attention_block_forward,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.cuda is None
    or torch.cuda.get_device_capability()[0] < 8,
    reason="NVIDIA SM80+ CUDA required for Wan VAE tiled attention",
)


@pytest.mark.parametrize(
    "b,sq,sk,d,dtype,strided",
    [
        (1, 4096, 4096, 384, torch.float32, True),
        (1, 6000, 6000, 384, torch.float32, True),
        (1, 3000, 6000, 384, torch.float32, True),
        (2, 2048, 8192, 384, torch.float32, True),
        (2, 4096, 4096, 512, torch.float32, False),
        (1, 4096, 4096, 384, torch.bfloat16, True),
        (1, 3000, 6000, 384, torch.bfloat16, True),
        (2, 4096, 4096, 512, torch.float16, False),
    ],
)
@torch.inference_mode()
def test_wan_vae_tiled_attention_fp64_oracle(b, sq, sk, d, dtype, strided):
    torch.manual_seed(42)
    prev_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = True
    try:
        if strided:
            qkv = torch.randn(b, 1, sk, 3 * d, device="cuda", dtype=dtype)
            q, k, v = qkv.chunk(3, dim=-1)
            q = q[:, :, :sq]
        else:
            q = torch.randn(b, 1, sq, d, device="cuda", dtype=dtype)
            k = torch.randn(b, 1, sk, d, device="cuda", dtype=dtype)
            v = torch.randn(b, 1, sk, d, device="cuda", dtype=dtype)

        ref64 = F.scaled_dot_product_attention(q.double(), k.double(), v.double())
        y_sdpa = F.scaled_dot_product_attention(q, k, v)
        y_tiled = wan_vae_attn.try_wan_vae_tiled_attention(q, k, v)
        assert y_tiled is not None
        assert y_tiled.shape == (b, 1, sq, d)
        assert y_tiled.dtype == dtype

        err_tiled = y_tiled.double() - ref64
        rms_tiled = err_tiled.pow(2).mean().sqrt().item()
        max_tiled = err_tiled.abs().max().item()
        bias_tiled = abs(err_tiled.mean().item())
        if dtype == torch.float32:
            assert rms_tiled < 2e-5, f"fp32/tf32 rms={rms_tiled:.3e}"
            assert max_tiled < 2e-4, f"fp32/tf32 max={max_tiled:.3e}"
            assert bias_tiled < 1e-6, f"fp32/tf32 bias={bias_tiled:.3e}"
        else:
            err_sdpa = y_sdpa.double() - ref64
            rms_sdpa = err_sdpa.pow(2).mean().sqrt().item()
            assert rms_tiled <= max(1.05 * rms_sdpa, 1e-3), (
                f"{dtype} rms_tiled={rms_tiled:.3e} vs rms_sdpa={rms_sdpa:.3e}"
            )
    finally:
        torch.backends.cudnn.allow_tf32 = prev_tf32


@torch.inference_mode()
def test_wan_vae_tiled_attention_preserves_nan():
    prev_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = True
    try:
        q = torch.randn(1, 1, 4096, 384, device="cuda", dtype=torch.float32)
        k = torch.randn(1, 1, 4096, 384, device="cuda", dtype=torch.float32)
        v = torch.randn(1, 1, 4096, 384, device="cuda", dtype=torch.float32)
        q[0, 0, 17, 5] = float("nan")
        y = wan_vae_attn.try_wan_vae_tiled_attention(q, k, v)
        assert y is not None
        assert torch.isnan(y[0, 0, 17]).all()
        assert torch.isfinite(y[0, 0, 0]).all()
    finally:
        torch.backends.cudnn.allow_tf32 = prev_tf32


def test_wan_vae_tiled_attention_guards():
    prev_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = True
    try:
        q = torch.randn(1, 1, 4096, 384, device="cuda", dtype=torch.float32)
        k = torch.randn(1, 1, 4096, 384, device="cuda", dtype=torch.float32)
        v = torch.randn(1, 1, 4096, 384, device="cuda", dtype=torch.float32)

        with torch.inference_mode():
            # allow_tf32=False -> None
            torch.backends.cudnn.allow_tf32 = False
            assert wan_vae_attn.try_wan_vae_tiled_attention(q, k, v) is None
            torch.backends.cudnn.allow_tf32 = True

            # head_dim <= 256 -> None (native FlashAttention handles it)
            q256 = torch.randn(1, 1, 4096, 256, device="cuda", dtype=torch.float32)
            assert wan_vae_attn.try_wan_vae_tiled_attention(q256, q256, q256) is None

            # small seq -> None
            q_sm = torch.randn(1, 1, 1024, 384, device="cuda", dtype=torch.float32)
            assert wan_vae_attn.try_wan_vae_tiled_attention(q_sm, q_sm, q_sm) is None

            # non-unit last stride -> None
            q_bad = q.transpose(2, 3).contiguous().transpose(2, 3)
            assert wan_vae_attn.try_wan_vae_tiled_attention(q_bad, k, v) is None

            # CPU -> None
            q_cpu = torch.randn(1, 1, 4096, 384, dtype=torch.float32)
            assert wan_vae_attn.try_wan_vae_tiled_attention(q_cpu, q_cpu, q_cpu) is None

            # ROCm guard -> None
            with patch.object(torch.version, "hip", "6.2"):
                assert wan_vae_attn.try_wan_vae_tiled_attention(q, k, v) is None

        # Grad enabled -> None
        with torch.enable_grad():
            assert wan_vae_attn.try_wan_vae_tiled_attention(q, k, v) is None
    finally:
        torch.backends.cudnn.allow_tf32 = prev_tf32


@torch.inference_mode()
def test_wan_attention_block_quality_gate_and_rows():
    prev_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = True
    try:
        block = WanAttentionBlock(384).cuda().eval()
        gate = VaeFastPathGate()
        block._sgl_gate = gate
        register_vae_fast_path_gate(block, gate)
        x = torch.randn(1, 384, 1, 64, 128, device="cuda", dtype=torch.float32)

        # quality="exact" must bypass tiled attention and match ungated bitwise
        ref = block(x)
        with use_vae_decode_quality(block, "exact"):
            y_exact = block(x)
        assert torch.equal(ref, y_exact)

        # quality="lossless" runs tiled attention and matches reference tightly
        calls = []
        orig_fn = wan_vae_attn.try_wan_vae_tiled_attention

        def spy(q, k, v):
            res = orig_fn(q, k, v)
            calls.append(res is not None)
            return res

        with (
            patch.object(wan_vae_attn, "try_wan_vae_tiled_attention", side_effect=spy),
            use_vae_decode_quality(block, "lossless"),
        ):
            y_lossless = block(x)
            # Also exercise asymmetric spatial-parallel rows=(0, 32) -> Sq=4096, Sk=8192
            y_rows = attention_block_forward(block, x, rows=(0, 32))
        assert calls == [True, True]
        assert (y_lossless - ref).abs().max().item() < 1e-3
        assert y_rows.shape == (1, 384, 1, 32, 128)
    finally:
        torch.backends.cudnn.allow_tf32 = prev_tf32


@pytest.mark.parametrize(
    "q_s,k_s,v_s",
    [
        (1e-18, 1e-18, 1e-18),
        (1e12, 1e-12, 1e18),
        (1e-12, 1e12, 1e-18),
        (0.0, 0.0, 1.0),
    ],
)
@torch.inference_mode()
def test_wan_vae_tiled_attention_extreme_dynamic_range(q_s, k_s, v_s):
    prev_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.manual_seed(7)
        q = torch.randn(1, 1, 4096, 384, device="cuda", dtype=torch.float32) * q_s
        k = torch.randn(1, 1, 4096, 384, device="cuda", dtype=torch.float32) * k_s
        v = torch.randn(1, 1, 4096, 384, device="cuda", dtype=torch.float32) * v_s
        y = wan_vae_attn.try_wan_vae_tiled_attention(q, k, v)
        assert y is not None
        assert torch.isfinite(y).all()
        ref = F.scaled_dot_product_attention(q.double(), k.double(), v.double())
        rel = (y.double() - ref).abs().max().item() / max(ref.abs().max().item(), 1e-38)
        assert rel < 1e-2, f"rel={rel} for ({q_s}, {k_s}, {v_s})"
    finally:
        torch.backends.cudnn.allow_tf32 = prev_tf32
