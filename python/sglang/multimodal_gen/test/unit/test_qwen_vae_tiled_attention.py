# SPDX-License-Identifier: Apache-2.0
"""Unit tests for 2D L2-resident tiled Flash-GEMM Qwen-Image VAE attention."""

from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion.attention.qwen_vae_attn import (
    can_use_qwen_vae_tiled_attention,
    try_qwen_vae_tiled_attention,
)
from sglang.multimodal_gen.runtime.models.vaes.autoencoder_kl_qwenimage import (
    QwenImageAttentionBlock,
)
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import VaeFastPathGate

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability()[0] < 8,
    reason="NVIDIA SM80+ CUDA GPU required",
)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("b,sq,sk,d", [(1, 4129, 4129, 512), (2, 4096, 4096, 512)])
@torch.no_grad()
def test_qwen_vae_tiled_attention_matches_fp64_oracle(dtype, b, sq, sk, d):
    torch.manual_seed(0)
    prev_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = True
    try:
        q = torch.randn(b, 1, sq, d, device="cuda", dtype=dtype)
        k = torch.randn(b, 1, sk, d, device="cuda", dtype=dtype)
        v = torch.randn(b, 1, sk, d, device="cuda", dtype=dtype)

        y_tiled = try_qwen_vae_tiled_attention(q, k, v)
        assert y_tiled is not None
        assert y_tiled.shape == q.shape
        assert y_tiled.dtype == dtype

        y_sdpa = F.scaled_dot_product_attention(q, k, v)
        # Compare FP64 oracle on first 64 query rows.
        y64 = (
            torch.softmax(
                (q[:, 0, :64, :].double() @ k[:, 0].double().transpose(-1, -2))
                * (d**-0.5),
                dim=-1,
            )
            @ v[:, 0].double()
        )
        rms_tiled = (y_tiled[:, 0, :64, :].double() - y64).pow(2).mean().sqrt().item()
        rms_sdpa = (y_sdpa[:, 0, :64, :].double() - y64).pow(2).mean().sqrt().item()
        if dtype == torch.float32:
            assert rms_tiled < 5e-4
        else:
            assert rms_tiled <= max(rms_sdpa * 1.15, 1e-4)
    finally:
        torch.backends.cudnn.allow_tf32 = prev_tf32


@requires_cuda
@torch.no_grad()
def test_qwen_vae_tiled_attention_extreme_range_and_nan_fp32():
    prev_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = True
    try:
        for scale in (1e-5, 1e4):
            torch.manual_seed(1)
            q = torch.randn(1, 1, 4096, 512, device="cuda", dtype=torch.float32) * scale
            k = torch.randn(1, 1, 4096, 512, device="cuda", dtype=torch.float32) / scale
            v = torch.randn(1, 1, 4096, 512, device="cuda", dtype=torch.float32) * scale
            out = try_qwen_vae_tiled_attention(q, k, v)
            assert out is not None
            assert torch.isfinite(out).all()
            ref = F.scaled_dot_product_attention(q, k, v)
            rel = (out - ref).abs().max().item() / max(ref.abs().max().item(), 1e-12)
            assert rel < 2e-3

        # NaN propagation must be preserved (never silently masked to 0).
        q_nan = torch.randn(1, 1, 4096, 512, device="cuda", dtype=torch.bfloat16)
        k_nan = torch.randn(1, 1, 4096, 512, device="cuda", dtype=torch.bfloat16)
        v_nan = torch.randn(1, 1, 4096, 512, device="cuda", dtype=torch.bfloat16)
        q_nan[0, 0, 5, 0] = float("nan")
        out_nan = try_qwen_vae_tiled_attention(q_nan, k_nan, v_nan)
        assert out_nan is not None
        assert torch.isnan(out_nan[0, 0, 5]).all()
        assert torch.isfinite(out_nan[0, 0, 0]).all()
    finally:
        torch.backends.cudnn.allow_tf32 = prev_tf32


@requires_cuda
def test_qwen_vae_tiled_attention_guards_and_exact_gate():
    q = torch.randn(1, 1, 4096, 512, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 1, 4096, 512, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, 1, 4096, 512, device="cuda", dtype=torch.bfloat16)

    with torch.no_grad():
        # Small sequence -> rejected.
        assert not can_use_qwen_vae_tiled_attention(
            q[:, :, :1024], k[:, :, :1024], v[:, :, :1024]
        )
        # Narrow head_dim <= 256 -> rejected (FlashAttention handles it).
        assert not can_use_qwen_vae_tiled_attention(
            q[..., :256].contiguous(),
            k[..., :256].contiguous(),
            v[..., :256].contiguous(),
        )
        # ROCm -> rejected.
        with mock.patch.object(torch.version, "hip", "6.3.0"):
            assert not can_use_qwen_vae_tiled_attention(q, k, v)
        # FP32 with allow_tf32=False -> rejected.
        prev_tf32 = torch.backends.cudnn.allow_tf32
        torch.backends.cudnn.allow_tf32 = False
        try:
            assert not can_use_qwen_vae_tiled_attention(q.float(), k.float(), v.float())
        finally:
            torch.backends.cudnn.allow_tf32 = prev_tf32

    # Grad enabled -> rejected.
    with torch.enable_grad():
        assert not can_use_qwen_vae_tiled_attention(q, k, v)

    # QwenImageAttentionBlock quality="exact" (gate disabled) is 100% bitwise identical.
    torch.manual_seed(2)
    block = QwenImageAttentionBlock(512).to(device="cuda", dtype=torch.bfloat16).eval()
    x = torch.randn(1, 512, 1, 64, 64, device="cuda", dtype=torch.bfloat16).to(
        memory_format=torch.channels_last_3d
    )
    with torch.no_grad():
        ref = block(x)
        gate = VaeFastPathGate()
        gate.enabled = False
        block._sgl_gate = gate
        exact_out = block(x)
        assert torch.equal(exact_out, ref)

        gate.enabled = True
        fast_out = block(x)
        assert fast_out.is_contiguous(memory_format=torch.channels_last_3d)
        torch.testing.assert_close(fast_out, ref, atol=2e-2, rtol=2e-2)
