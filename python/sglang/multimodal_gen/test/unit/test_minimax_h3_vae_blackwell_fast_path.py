# SPDX-License-Identifier: Apache-2.0
"""Unit and CUDA tests for MiniMax-H3 visual VAE Blackwell MLP & TF32 proj_out fast paths."""

from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import VaeFastPathGate
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae import (
    base_module,
    vae_vit,
)
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.base_module import (
    FeedForward,
    TransformerBlock,
)

_IS_SM10X_CUDA = (
    torch.cuda.is_available()
    and torch.version.hip is None
    and torch.cuda.get_device_capability() in ((10, 0), (10, 3))
)
_IS_SM80_PLUS_CUDA = (
    torch.cuda.is_available()
    and torch.version.hip is None
    and torch.cuda.get_device_capability()[0] >= 8
)


def _has_quack() -> bool:
    return base_module._get_quack_swiglu_kernel() is not None


class _DummyLinearSubclass(nn.Linear):
    pass


def test_sm10x_device_guard_rejects_non_sm10x_and_rocm():
    base_module._is_sm10x_cuda_device.cache_clear()
    try:
        for cap, expected in [
            ((8, 0), False),
            ((8, 9), False),
            ((9, 0), False),
            ((10, 0), True),
            ((10, 3), True),
            ((12, 0), False),
        ]:
            base_module._is_sm10x_cuda_device.cache_clear()
            with (
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.version, "hip", None),
                patch.object(torch.cuda, "get_device_capability", return_value=cap),
            ):
                assert base_module._is_sm10x_cuda_device(0) is expected

        base_module._is_sm10x_cuda_device.cache_clear()
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.version, "hip", "6.4"),
            patch.object(torch.cuda, "get_device_capability", return_value=(10, 3)),
        ):
            assert base_module._is_sm10x_cuda_device(0) is False
    finally:
        base_module._is_sm10x_cuda_device.cache_clear()


def test_feedforward_fused_swiglu_static_guards_cpu():
    ff = FeedForward(dim=1024, mult=2, activation_fn="silu", bias=True, use_gated=True)
    x_cpu = torch.randn(2, 1024, 1024)
    assert ff._try_sm10x_fused_swiglu(x_cpu) is None
    ff_gelu = FeedForward(
        dim=1024, mult=2, activation_fn="gelu", bias=True, use_gated=True
    )
    assert ff_gelu._try_sm10x_fused_swiglu(x_cpu) is None
    ff_nogate = FeedForward(
        dim=1024, mult=2, activation_fn="silu", bias=True, use_gated=False
    )
    assert ff_nogate._try_sm10x_fused_swiglu(x_cpu) is None


@pytest.mark.skipif(not _IS_SM80_PLUS_CUDA, reason="requires NVIDIA SM80+ CUDA")
def test_can_use_tf32_proj_out_guards():
    mod = nn.Module()
    mod.proj_out = nn.Linear(64, 128, device="cuda", dtype=torch.float32)
    x = torch.randn(1, 16, 64, device="cuda", dtype=torch.float32)

    assert vae_vit._can_use_tf32_proj_out(mod, x) is False
    mod._sgl_gate = VaeFastPathGate()
    assert vae_vit._can_use_tf32_proj_out(mod, x) is False

    mod._sgl_gate.enabled = True
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cudnn.allow_tf32 = True
        with torch.inference_mode():
            assert vae_vit._can_use_tf32_proj_out(mod, x) is True

            torch.backends.cudnn.allow_tf32 = False
            assert vae_vit._can_use_tf32_proj_out(mod, x) is False
            torch.backends.cudnn.allow_tf32 = True

            with torch.enable_grad():
                assert vae_vit._can_use_tf32_proj_out(mod, x) is False

            h = mod.proj_out.register_forward_hook(lambda m, i, o: o)
            try:
                assert vae_vit._can_use_tf32_proj_out(mod, x) is False
            finally:
                h.remove()

            with patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)):
                assert vae_vit._can_use_tf32_proj_out(mod, x) is False
            with patch.object(torch.version, "hip", "6.4"):
                assert vae_vit._can_use_tf32_proj_out(mod, x) is False

            mod.proj_out = _DummyLinearSubclass(
                64, 128, device="cuda", dtype=torch.float32
            )
            assert vae_vit._can_use_tf32_proj_out(mod, x) is False

            mod.proj_out = nn.Linear(64, 128, device="cuda", dtype=torch.float16)
            assert vae_vit._can_use_tf32_proj_out(mod, x) is False
    finally:
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


@pytest.mark.skipif(not _IS_SM80_PLUS_CUDA, reason="requires NVIDIA SM80+ CUDA")
def test_vit3d_proj_out_tf32_restores_precision_and_keeps_exact_bitwise():
    dec = (
        vae_vit.ViT3DDecoder(
            patch_size=2,
            patch_size_t=2,
            in_channels=4,
            out_channels=3,
            num_layers=1,
            heads=2,
            dim_head=32,
            norm_type="rms_norm",
            qk_norm_type="rms_norm",
            ffn_activation_fn="silu",
            ffn_use_gated=True,
            rope_dim_ratio=0.75,
            num_register_tokens=4,
        )
        .to(device="cuda", dtype=torch.float32)
        .eval()
    )
    gate = VaeFastPathGate()
    dec._sgl_gate = gate
    z = torch.randn(2, 4, 2, 4, 4, device="cuda", dtype=torch.float32)

    prev_prec = torch.get_float32_matmul_precision()
    prev_cudnn = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = True

        gate.enabled = False
        with torch.inference_mode():
            y_exact = dec(z)
        dec._sgl_gate = None
        with torch.inference_mode():
            y_nogate = dec(z)
        assert torch.equal(y_exact, y_nogate)
        assert torch.get_float32_matmul_precision() == "highest"

        dec._sgl_gate = gate
        gate.enabled = True
        with torch.inference_mode():
            y_fast = dec(z)
        assert torch.get_float32_matmul_precision() == "highest"
        assert torch.isfinite(y_fast).all()
        assert (y_fast - y_exact).abs().max().item() < 5e-3

        def _boom(*args, **kwargs):
            raise RuntimeError("injected proj_out failure")

        with patch.object(dec.proj_out, "forward", side_effect=_boom):
            with pytest.raises(RuntimeError, match="injected proj_out failure"):
                with torch.inference_mode():
                    dec(z)
        assert torch.get_float32_matmul_precision() == "highest"
    finally:
        torch.set_float32_matmul_precision(prev_prec)
        torch.backends.cudnn.allow_tf32 = prev_cudnn


@pytest.mark.skipif(
    not (_IS_SM10X_CUDA and _has_quack()),
    reason="requires NVIDIA SM100/SM103 CUDA and quack",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bias", [True, False])
def test_sm10x_fused_w1_swiglu_fp64_oracle_and_guards(dtype, bias):
    torch.manual_seed(123)
    ff = (
        FeedForward(dim=2048, mult=4, activation_fn="silu", bias=bias, use_gated=True)
        .to(device="cuda", dtype=dtype)
        .eval()
    )
    x = torch.randn(2, 2053, 2048, device="cuda", dtype=dtype)

    with torch.inference_mode():
        y_ref = ff(x, use_fused_swiglu=False)
        y_fused = ff(x, use_fused_swiglu=True)

        x64 = x[0, :512].double()
        w1 = ff.w1.weight.double()
        b1 = ff.w1.bias.double() if bias else None
        w2 = ff.w2.weight.double()
        b2 = ff.w2.bias.double() if bias else None
        g64 = x64 @ w1[:8192].t() + (b1[:8192] if b1 is not None else 0.0)
        u64 = x64 @ w1[8192:].t() + (b1[8192:] if b1 is not None else 0.0)
        act64 = F.silu(g64) * u64
        ref64 = act64 @ w2.t() + (b2 if b2 is not None else 0.0)

        rms_ref = (y_ref[0, :512].double() - ref64).pow(2).mean().sqrt().item()
        rms_fused = (y_fused[0, :512].double() - ref64).pow(2).mean().sqrt().item()
        assert torch.isfinite(y_fused).all()
        assert rms_fused <= rms_ref * 1.05

        x_fp32 = x.float()
        with torch.autocast("cuda", dtype=dtype):
            y_ac_ref = ff(x_fp32, use_fused_swiglu=False)
            y_ac_fused = ff(x_fp32, use_fused_swiglu=True)
        assert y_ac_fused.dtype == y_ac_ref.dtype
        assert torch.isfinite(y_ac_fused).all()

        x_small = x[:, :512, :].contiguous()
        assert ff._try_sm10x_fused_swiglu(x_small) is None
        assert torch.equal(
            ff(x_small, use_fused_swiglu=True), ff(x_small, use_fused_swiglu=False)
        )

        hook_called = []
        h = ff.w1.register_forward_hook(lambda m, i, o: hook_called.append(True) or o)
        try:
            assert ff._try_sm10x_fused_swiglu(x) is None
            _ = ff(x, use_fused_swiglu=True)
            assert hook_called == [True]
        finally:
            h.remove()

        with patch.object(
            base_module,
            "_get_quack_swiglu_kernel",
            return_value=(
                lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")),
                None,
            ),
        ):
            y_fb = ff(x, use_fused_swiglu=True)
            assert ff._sgl_fused_swiglu_failed is True
            assert torch.equal(y_fb, y_ref)


@pytest.mark.skipif(
    not (_IS_SM10X_CUDA and _has_quack()),
    reason="requires NVIDIA SM100/SM103 CUDA and quack",
)
def test_sm10x_fused_w1_swiglu_cuda_graph_capture_replay():
    ff = (
        FeedForward(dim=2048, mult=4, activation_fn="silu", bias=True, use_gated=True)
        .to(device="cuda", dtype=torch.float16)
        .eval()
    )
    x = torch.randn(2, 2053, 2048, device="cuda", dtype=torch.float16)
    with torch.inference_mode():
        y_eager = ff(x, use_fused_swiglu=True)
        x_static = x.clone()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y_graph = ff(x_static, use_fused_swiglu=True)
        x_static.copy_(x)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(y_eager, y_graph)


@pytest.mark.skipif(
    not (_IS_SM10X_CUDA and _has_quack()),
    reason="requires NVIDIA SM100/SM103 CUDA and quack",
)
def test_transformer_block_exact_mode_never_calls_fused_swiglu():
    blk = (
        TransformerBlock(
            heads=32,
            dim_head=64,
            norm_type="rms_norm",
            qk_norm_type="rms_norm",
            ffn_activation_fn="silu",
            ffn_use_gated=True,
            use_scale=True,
            bias=True,
        )
        .to(device="cuda", dtype=torch.float16)
        .eval()
    )
    x = torch.randn(1, 2053, 2048, device="cuda", dtype=torch.float16)
    called = []
    orig = blk.ff._try_sm10x_fused_swiglu

    def _spy(inp):
        called.append(True)
        return orig(inp)

    with (
        patch.object(blk.ff, "_try_sm10x_fused_swiglu", side_effect=_spy),
        patch.object(blk.attn, "forward", return_value=torch.zeros_like(x)),
        torch.inference_mode(),
    ):
        _ = blk(x, rotary_pos_emb=None, fused_norm=False)
        assert called == []
