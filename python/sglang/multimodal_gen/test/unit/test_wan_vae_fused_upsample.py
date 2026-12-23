# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Wan-family VAE fused upsample2x+conv (1-GPU and spatial-parallel)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    can_use_slice_conv_bias_epilogue_nhwc,
    slice_conv_bias_epilogue_nhwc,
)
from sglang.multimodal_gen.runtime.layers.parallel_conv import SpatialParallelConv2d
from sglang.multimodal_gen.runtime.models.vaes import wan_vae_cuda_opt
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    VaeFastPathGate,
    use_vae_decode_quality,
)
from sglang.multimodal_gen.runtime.models.vaes.wan_vae_cuda_opt import (
    FusedWanUpsample2xConv,
    GatedChannelsLastUpsample,
    _foldable_wan_resample,
)
from sglang.multimodal_gen.runtime.models.vaes.wanvae import (
    WanResample,
    WanUpsample,
)
from sglang.multimodal_gen.runtime.models.vaes.weight_fold import (
    can_fold_upsample_conv,
    fold_upsample2x_conv2d_weight,
)

CUDA_AVAILABLE = torch.cuda.is_available() and torch.version.hip is None
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="NVIDIA CUDA required")


def _fp64_upsample_conv_ref(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    x64 = x.detach().double()
    up64 = F.interpolate(x64, scale_factor=(2.0, 2.0), mode="nearest-exact")
    w64 = weight.detach().double()
    b64 = bias.detach().double() if bias is not None else None
    return F.conv2d(up64, w64, b64, stride=1, padding=1)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("n,h,w", [(1, 15, 23), (4, 32, 48)])
@pytest.mark.parametrize("with_bias", [True, False])
def test_slice_conv_bias_epilogue_nhwc_bit_exact(dtype, n, h, w, with_bias):
    torch.manual_seed(42)
    x = torch.randn(n, 128, h, w, device="cuda", dtype=dtype).contiguous(
        memory_format=torch.channels_last
    )
    bias = torch.randn(96, device="cuda", dtype=dtype) if with_bias else None

    assert can_use_slice_conv_bias_epilogue_nhwc(x, 96, bias)
    out = slice_conv_bias_epilogue_nhwc(x, 96, bias)

    ref = x[:, :96].contiguous(memory_format=torch.channels_last)
    if bias is not None:
        ref = ref + bias.view(1, -1, 1, 1)

    assert out.shape == (n, 96, h, w)
    assert out.stride() == (h * w * 96, 1, w * 96, 96)
    assert torch.equal(out, ref)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "n,cin,cout,h,w",
    [
        (1, 384, 384, 15, 20),
        (2, 384, 192, 16, 24),
        (2, 192, 96, 24, 32),  # exercises Cout=96 pad_output on SM90
    ],
)
@torch.no_grad()
def test_fused_wan_upsample_fp64_oracle_and_exact_gate(dtype, n, cin, cout, h, w):
    torch.manual_seed(7)
    resample = WanResample(cin, mode="upsample2d", upsample_out_dim=cout).to(
        device="cuda", dtype=dtype
    )
    orig_keys = list(resample.state_dict().keys())

    # Reference eager chain before wrapping
    x_5d = torch.randn(1, cin, n, h, w, device="cuda", dtype=dtype).contiguous(
        memory_format=torch.channels_last_3d
    )
    # Reproduce resample_forward's exact view (degenerate batch stride when n == 1)
    x_4d = x_5d.permute(0, 2, 1, 3, 4).reshape(n, cin, h, w)

    gate = VaeFastPathGate()
    resample.resample[0] = GatedChannelsLastUpsample(resample.resample[0], gate)
    assert _foldable_wan_resample(resample, WanUpsample)

    eager_exact = resample.resample(x_4d)
    ref64 = _fp64_upsample_conv_ref(
        x_4d, resample.resample[1].weight, resample.resample[1].bias
    )

    resample.resample = FusedWanUpsample2xConv(resample.resample, gate)
    assert list(resample.state_dict().keys()) == orig_keys

    # Gate OFF (quality="exact"): must be 100% bitwise identical to pre-wrap exact path
    out_exact = resample.resample(x_4d)
    assert torch.equal(out_exact, eager_exact)

    # Gate ON (quality="lossless"): dense channels_last output, FP64-oracle parity
    gate.enabled = True
    out_fast = resample.resample(x_4d)
    assert out_fast.shape == (n, cout, h * 2, w * 2)
    assert out_fast.is_contiguous(memory_format=torch.channels_last)
    assert out_fast.stride() == (h * 2 * w * 2 * cout, 1, w * 2 * cout, cout)

    eager_err = (eager_exact.double() - ref64).abs()
    fast_err = (out_fast.double() - ref64).abs()
    eager_rms = eager_err.pow(2).mean().sqrt().item()
    fast_rms = fast_err.pow(2).mean().sqrt().item()

    if dtype == torch.float32:
        assert fast_rms <= max(eager_rms * 1.25, 1e-4)
        assert fast_err.max().item() <= max(eager_err.max().item() * 1.5, 5e-4)
    else:
        assert fast_rms <= max(eager_rms * 1.25, 5e-3)
        assert fast_err.max().item() <= max(eager_err.max().item() * 1.5, 5e-2)

    # Verify load_state_dict invalidates the cached folded weight
    sd = {k: v.clone() * 0.5 for k, v in resample.state_dict().items()}
    resample.load_state_dict(sd)
    assert resample.resample._sgl_folded is None
    out_reloaded = resample.resample(x_4d)
    ref64_reloaded = _fp64_upsample_conv_ref(
        x_4d, resample.resample[1].weight, resample.resample[1].bias
    )
    reload_rms = (out_reloaded.double() - ref64_reloaded).pow(2).mean().sqrt().item()
    assert reload_rms <= (2e-4 if dtype == torch.float32 else 1e-2)


@requires_cuda
@pytest.mark.parametrize("world_size", [2, 3, 4])
@pytest.mark.parametrize("h_local", [1, 7, 8])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("cout", [192, 96])
@torch.no_grad()
def test_spatial_parallel_fused_upsample_matches_global(
    monkeypatch, world_size, h_local, dtype, cout
):
    """Simulate multi-GPU SpatialParallelConv2d halo exchange across even/odd/H=1
    shard heights and verify every rank's fused ConvTranspose2d(padding=(3, 1))
    output matches the global single-GPU reference with zero seam discontinuity."""
    torch.manual_seed(123)
    cin = 192
    n, w = 2, 16
    h_global = h_local * world_size

    x_global = torch.randn(n, cin, h_global, w, device="cuda", dtype=dtype).contiguous(
        memory_format=torch.channels_last
    )
    plain_conv = nn.Conv2d(cin, cout, 3, padding=1).to(device="cuda", dtype=dtype)
    ref64_global = _fp64_upsample_conv_ref(x_global, plain_conv.weight, plain_conv.bias)

    # Also compute single-GPU fused reference for direct comparison
    single_gate = VaeFastPathGate()
    single_gate.enabled = True
    single_seq = FusedWanUpsample2xConv(
        nn.Sequential(
            WanUpsample(scale_factor=(2.0, 2.0), mode="nearest-exact"), plain_conv
        ),
        single_gate,
    )
    single_fast = single_seq(x_global)

    shards = list(torch.chunk(x_global, world_size, dim=-2))
    out_shards = []

    monkeypatch.setattr(
        wan_vae_cuda_opt, "spatial_parallel_decode_disabled", lambda: False
    )

    for rank in range(world_size):
        fake_group = SimpleNamespace(rank_in_group=rank, world_size=world_size)
        sp_conv = SpatialParallelConv2d(
            cin, cout, 3, padding=1, parallel_group=fake_group
        ).to(device="cuda", dtype=dtype)
        sp_conv.weight.copy_(plain_conv.weight)
        sp_conv.bias.copy_(plain_conv.bias)
        assert can_fold_upsample_conv(sp_conv, allow_spatial_parallel=True)

        top = (
            shards[rank - 1][..., -1:, :]
            if rank > 0
            else torch.zeros_like(shards[rank][..., :1, :])
        )
        bot = (
            shards[rank + 1][..., :1, :]
            if rank < world_size - 1
            else torch.zeros_like(shards[rank][..., :1, :])
        )

        def _fake_halo(
            x, height_halo_size=1, recv_top_buf=None, recv_bottom_buf=None, **kw
        ):
            assert height_halo_size == 1
            padded = torch.cat([top, x, bot], dim=-2).contiguous(
                memory_format=torch.channels_last
            )
            return padded, top, bot

        monkeypatch.setattr(wan_vae_cuda_opt, "halo_exchange", _fake_halo)

        gate = VaeFastPathGate()
        gate.enabled = True
        fused = FusedWanUpsample2xConv(
            nn.Sequential(
                GatedChannelsLastUpsample(
                    WanUpsample(scale_factor=(2.0, 2.0), mode="nearest-exact"), gate
                ),
                sp_conv,
            ),
            gate,
        )
        y_rank = fused(shards[rank])
        assert y_rank.shape == (n, cout, h_local * 2, w * 2)
        assert y_rank.is_contiguous(memory_format=torch.channels_last)
        out_shards.append(y_rank)

    y_cat = torch.cat(out_shards, dim=-2)
    rms_vs_fp64 = (y_cat.double() - ref64_global).pow(2).mean().sqrt().item()
    single_rms = (single_fast.double() - ref64_global).pow(2).mean().sqrt().item()
    assert rms_vs_fp64 <= max(
        single_rms * 1.15, 2e-4 if dtype == torch.float32 else 1e-2
    )

    # Seam rows between adjacent ranks must match the global fused reference tightly
    for r in range(1, world_size):
        seam = r * h_local * 2
        seam_diff = (
            (
                y_cat[:, :, seam - 2 : seam + 2, :]
                - single_fast[:, :, seam - 2 : seam + 2, :]
            )
            .abs()
            .max()
            .item()
        )
        assert seam_diff <= (5e-4 if dtype == torch.float32 else 2e-2)


def test_fold_guards_and_fallback_paths():
    # Non-Conv2d module must return False without raising AttributeError
    assert not can_fold_upsample_conv(nn.Identity(), allow_spatial_parallel=True)
    assert not can_fold_upsample_conv(
        nn.Conv2d(8, 8, 3, padding=0), allow_spatial_parallel=True
    )
    assert not can_fold_upsample_conv(
        nn.Conv2d(8, 8, 3, stride=2, padding=1), allow_spatial_parallel=True
    )
    assert not can_fold_upsample_conv(
        nn.Conv2d(8, 8, 3, padding=1, groups=2), allow_spatial_parallel=True
    )
    with pytest.raises(ValueError):
        fold_upsample2x_conv2d_weight(nn.Conv2d(8, 8, 1))

    # Downsample WanResample must not be flagged as foldable
    down = WanResample(16, mode="downsample2d")
    assert not _foldable_wan_resample(down, WanUpsample)

    # CPU tensor and grad-enabled CUDA path fall back cleanly to super().forward(x)
    gate = VaeFastPathGate()
    gate.enabled = True
    up_mod = WanResample(16, mode="upsample2d", upsample_out_dim=8)
    fused = FusedWanUpsample2xConv(up_mod.resample, gate)
    x_cpu = torch.randn(1, 16, 4, 4)
    y_cpu = fused(x_cpu)
    assert y_cpu.shape == (1, 8, 8, 8)
    assert fused._sgl_folded is None

    if CUDA_AVAILABLE:
        fused_cuda = fused.cuda()
        x_grad = torch.randn(1, 16, 4, 4, device="cuda", requires_grad=True)
        with torch.enable_grad():
            y_grad = fused_cuda(x_grad)
            assert y_grad.requires_grad
            y_grad.sum().backward()
            assert x_grad.grad is not None
        assert fused_cuda._sgl_folded is None

        # Context manager quality="exact" disables the fast path
        wrapper = nn.Module()
        wrapper.resample = fused_cuda
        wan_vae_cuda_opt.register_vae_fast_path_gate(wrapper, gate)
        with torch.no_grad(), use_vae_decode_quality(wrapper, "exact"):
            assert not gate.enabled
            _ = fused_cuda(x_grad.detach())
        assert fused_cuda._sgl_folded is None


@requires_cuda
@torch.no_grad()
def test_non_sm90_spatial_parallel_fp32_cout96_fallback_skips_halo_exchange(
    monkeypatch,
):
    """Non-SM90 SpatialParallel FP32 Cout=96 fallback must pass unpadded x to super().forward."""
    torch.manual_seed(7)
    n, cin, cout, h_local, w = 2, 192, 96, 15, 24
    x = torch.randn(n, cin, h_local, w, device="cuda", dtype=torch.float32).to(
        memory_format=torch.channels_last
    )
    conv_ref = nn.Conv2d(cin, cout, 3, padding=1).cuda().eval()

    fake_group = SimpleNamespace(rank_in_group=0, world_size=2)
    sp_conv = SpatialParallelConv2d(
        cin, cout, 3, padding=1, parallel_group=fake_group
    ).cuda()
    sp_conv.weight.data.copy_(conv_ref.weight.data)
    sp_conv.bias.data.copy_(conv_ref.bias.data)
    sp_conv.eval()

    monkeypatch.setattr(
        wan_vae_cuda_opt, "spatial_parallel_decode_disabled", lambda: False
    )

    gate = VaeFastPathGate()
    gate.enabled = True
    fused = FusedWanUpsample2xConv(
        nn.Sequential(
            GatedChannelsLastUpsample(
                WanUpsample(scale_factor=(2.0, 2.0), mode="nearest-exact"), gate
            ),
            sp_conv,
        ),
        gate,
    )

    seen_shapes: list[tuple[int, ...]] = []

    def _mock_sp_forward(inp):
        seen_shapes.append(tuple(inp.shape))
        return F.conv2d(inp, sp_conv.weight, sp_conv.bias, padding=1)

    def _forbid_halo(*args, **kwargs):
        raise AssertionError("halo_exchange must not run before non-SM90 fallback")

    monkeypatch.setattr(sp_conv, "forward", _mock_sp_forward)
    monkeypatch.setattr(wan_vae_cuda_opt, "halo_exchange", _forbid_halo)
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device=None: (10, 3)
    )

    out = fused(x)
    assert seen_shapes == [(n, cin, h_local * 2, w * 2)]
    assert out.shape == (n, cout, h_local * 2, w * 2)
    assert fused._sgl_folded is None
