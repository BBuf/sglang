# SPDX-License-Identifier: Apache-2.0
"""Unit tests for minimal-dt strip-GEMM + shift-accumulate Wan VAE conv_out."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion.conv import wan_conv_out_gemm as conv_out_mod
from sglang.kernels.ops.diffusion.conv.wan_conv_out_gemm import try_wan_conv_out_gemm
from sglang.multimodal_gen.runtime.layers.parallel_conv import (
    SpatialParallelCausalConv3d,
)
from sglang.multimodal_gen.runtime.models.vaes.wanvae import (
    WanCausalConv3d,
    _run_decoder_conv_out,
    _use_wan_conv_out_gemm,
)


def _fp64_causal_conv3d(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None,
    cache_x: torch.Tensor | None,
) -> torch.Tensor:
    if cache_x is not None:
        cat = torch.cat([cache_x.double(), x.double()], dim=2)
        pad_t = 2 - cache_x.shape[2]
    else:
        cat = x.double()
        pad_t = 2
    padded = F.pad(cat, (1, 1, 1, 1, pad_t, 0))
    return F.conv3d(
        padded,
        w.double(),
        bias.double() if bias is not None else None,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "t_in,tc,h,w,use_bias",
    [
        (4, 2, 180, 128, True),
        (4, 1, 180, 128, True),
        (4, 0, 180, 128, False),
        (1, 0, 256, 256, True),
        (1, 2, 256, 256, True),
        (2, 2, 200, 180, True),
    ],
)
def test_conv_out_gemm_matches_fp64_oracle(
    t_in: int, tc: int, h: int, w: int, use_bias: bool
):
    torch.manual_seed(0)
    device = torch.device("cuda")
    prev_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = True
    try:
        x = torch.randn(1, 96, t_in, h, w, device=device, dtype=torch.float32).to(
            memory_format=torch.channels_last_3d
        )
        cache_x = (
            torch.randn(1, 96, tc, h, w, device=device, dtype=torch.float32).to(
                memory_format=torch.channels_last_3d
            )
            if tc > 0
            else None
        )
        weight = (
            torch.randn(3, 96, 3, 3, 3, device=device, dtype=torch.float32) * 0.02
        ).to(memory_format=torch.channels_last_3d)
        bias = torch.randn(3, device=device, dtype=torch.float32) if use_bias else None

        with torch.no_grad():
            y_fast = try_wan_conv_out_gemm(x, weight, bias, cache_x=cache_x)
            assert y_fast is not None
            assert y_fast.is_contiguous(memory_format=torch.channels_last_3d)
            assert y_fast.shape == (1, 3, t_in, h, w)

            # Reference cuDNN TF32 & FP64 oracle on full tensor (small enough here).
            cat = torch.cat([cache_x, x], dim=2) if cache_x is not None else x
            padded = F.pad(cat, (1, 1, 1, 1, 2 - tc, 0)).contiguous(
                memory_format=torch.channels_last_3d
            )
            y_cudnn = F.conv3d(padded, weight, bias)
            y_fp64 = _fp64_causal_conv3d(x, weight, bias, cache_x)

        err_cudnn = (y_cudnn.double() - y_fp64).abs().max().item()
        err_fast = (y_fast.double() - y_fp64).abs().max().item()
        assert err_fast <= max(err_cudnn * 1.5, 1e-3)
    finally:
        torch.backends.cudnn.allow_tf32 = prev_tf32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_conv_out_strip_chunking_invariance_and_weight_mutation():
    torch.manual_seed(1)
    device = torch.device("cuda")
    prev_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = True
    try:
        x = torch.randn(1, 96, 4, 180, 128, device=device, dtype=torch.float32).to(
            memory_format=torch.channels_last_3d
        )
        cache_x = torch.randn(
            1, 96, 2, 180, 128, device=device, dtype=torch.float32
        ).to(memory_format=torch.channels_last_3d)
        weight = (
            torch.randn(3, 96, 3, 3, 3, device=device, dtype=torch.float32) * 0.02
        ).to(memory_format=torch.channels_last_3d)
        bias = torch.randn(3, device=device, dtype=torch.float32)

        with torch.no_grad():
            y_full = try_wan_conv_out_gemm(x, weight, bias, cache_x=cache_x)
            # Force multi-strip chunking (h_strip = 37, non-divisible!).
            with mock.patch.object(conv_out_mod, "_compute_h_strip", return_value=37):
                y_strip = try_wan_conv_out_gemm(x, weight, bias, cache_x=cache_x)
            assert torch.allclose(y_full, y_strip, atol=1e-5, rtol=1e-5)

            # Mutate weight in-place -> packed weight cache must invalidate.
            weight.mul_(2.0)
            y_scaled = try_wan_conv_out_gemm(x, weight, bias, cache_x=cache_x)
            b_view = bias.view(1, 3, 1, 1, 1)
            # Doubling weights changes exponent by +1 without changing mantissa bits.
            assert torch.allclose(
                y_scaled - b_view, 2.0 * (y_full - b_view), atol=1e-4, rtol=1e-4
            )
            y_fp64 = _fp64_causal_conv3d(x, weight, bias, cache_x)
            cat = torch.cat([cache_x, x], dim=2)
            padded = F.pad(cat, (1, 1, 1, 1, 0, 0)).contiguous(
                memory_format=torch.channels_last_3d
            )
            y_cudnn2 = F.conv3d(padded, weight, bias)
            err_cudnn2 = (y_cudnn2.double() - y_fp64).abs().max().item()
            err_fast2 = (y_scaled.double() - y_fp64).abs().max().item()
            assert err_fast2 <= max(err_cudnn2 * 1.5, 1e-3)
            assert not torch.allclose(y_scaled, y_full, atol=1e-2)
    finally:
        torch.backends.cudnn.allow_tf32 = prev_tf32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("world_size", [2, 3])
@pytest.mark.parametrize("h_local", [63, 64])
def test_conv_out_spatial_parallel_seam_parity(world_size: int, h_local: int):
    torch.manual_seed(2)
    device = torch.device("cuda")
    prev_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = True
    try:
        total_h = world_size * h_local
        w = 256
        x_full = torch.randn(
            1, 96, 4, total_h, w, device=device, dtype=torch.float32
        ).to(memory_format=torch.channels_last_3d)
        c_full = torch.randn(
            1, 96, 2, total_h, w, device=device, dtype=torch.float32
        ).to(memory_format=torch.channels_last_3d)
        weight = (
            torch.randn(3, 96, 3, 3, 3, device=device, dtype=torch.float32) * 0.02
        ).to(memory_format=torch.channels_last_3d)
        bias = torch.randn(3, device=device, dtype=torch.float32)

        with torch.no_grad():
            y_ref = try_wan_conv_out_gemm(x_full, weight, bias, cache_x=c_full)
            assert y_ref is not None

        x_shards = [
            x_full[:, :, :, r * h_local : (r + 1) * h_local, :].contiguous(
                memory_format=torch.channels_last_3d
            )
            for r in range(world_size)
        ]
        c_shards = [
            c_full[:, :, :, r * h_local : (r + 1) * h_local, :].contiguous(
                memory_format=torch.channels_last_3d
            )
            for r in range(world_size)
        ]

        # Build full frame lists per rank for mock halo exchange.
        rank_frames = []
        for r in range(world_size):
            xv = x_shards[r].permute(0, 2, 3, 4, 1).view(4, h_local, w, 96)
            cv = c_shards[r].permute(0, 2, 3, 4, 1).view(2, h_local, w, 96)
            rank_frames.append([cv[0], cv[1], xv[0], xv[1], xv[2], xv[3]])

        def _mock_halo(frames, pg):
            r = pg.rank_in_group
            ws = pg.world_size
            top = (
                [rank_frames[r - 1][i][-1:] for i in range(len(frames))]
                if r > 0
                else None
            )
            bot = (
                [rank_frames[r + 1][i][0:1] for i in range(len(frames))]
                if r < ws - 1
                else None
            )
            return top, bot

        out_shards = []
        with (
            torch.no_grad(),
            mock.patch.object(
                conv_out_mod, "_exchange_single_row_halos", side_effect=_mock_halo
            ),
            mock.patch.object(conv_out_mod, "_compute_h_strip", return_value=29),
        ):
            for r in range(world_size):
                pg = SimpleNamespace(rank_in_group=r, world_size=world_size)
                yr = try_wan_conv_out_gemm(
                    x_shards[r],
                    weight,
                    bias,
                    cache_x=c_shards[r],
                    parallel_group=pg,
                )
                assert yr is not None
                out_shards.append(yr)

        y_sp = torch.cat(out_shards, dim=3)
        assert torch.allclose(y_sp, y_ref, atol=1e-5, rtol=1e-5)
    finally:
        torch.backends.cudnn.allow_tf32 = prev_tf32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_conv_out_guards_and_exact_gate():
    torch.manual_seed(3)
    device = torch.device("cuda")
    conv = WanCausalConv3d(96, 3, 3, padding=1).to(device=device).eval()
    conv.weight.data = conv.weight.data.to(memory_format=torch.channels_last_3d)
    x = torch.randn(1, 96, 4, 180, 128, device=device, dtype=torch.float32).to(
        memory_format=torch.channels_last_3d
    )

    prev_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = True
    try:
        # Gate disabled (quality="exact"): exact bitwise match with _run_cached_causal_conv.
        cache_a = [None]
        cache_b = [None]
        with torch.no_grad():
            y_exact = _run_decoder_conv_out(conv, x, cache_a, 0)
            y_ref = conv(x)
        assert torch.equal(y_exact, y_ref)

        # Gate enabled + allow_tf32=False -> falls back cleanly.
        torch.backends.cudnn.allow_tf32 = False
        with torch.no_grad(), _use_wan_conv_out_gemm(True):
            assert try_wan_conv_out_gemm(x, conv.weight, conv.bias) is None
        torch.backends.cudnn.allow_tf32 = True

        # Gate enabled + allow_tf32=True -> fast path runs and refreshes cache bit-identically.
        with torch.no_grad(), _use_wan_conv_out_gemm(True):
            y_fast = _run_decoder_conv_out(conv, x, cache_b, 0)
        assert torch.equal(cache_b[0], x[:, :, -2:, :, :])
        assert torch.allclose(y_fast, y_ref, atol=2e-2, rtol=2e-2)

        # Grad enabled -> returns None.
        with torch.enable_grad():
            assert try_wan_conv_out_gemm(x, conv.weight, conv.bias) is None

        # Confirm SpatialParallelCausalConv3d class is compatible.
        assert issubclass(SpatialParallelCausalConv3d, torch.nn.Conv3d)
    finally:
        torch.backends.cudnn.allow_tf32 = prev_tf32
