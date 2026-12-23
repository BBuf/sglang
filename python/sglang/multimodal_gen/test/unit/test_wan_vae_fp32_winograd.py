# SPDX-License-Identifier: Apache-2.0
"""Unit tests for lossless strip-chunked FP32 F(2,3) Winograd Conv3D in Wan VAE."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion.conv import winograd_conv3d_triton as wino
from sglang.multimodal_gen.runtime.layers.parallel_conv import (
    SpatialParallelCausalConv3d,
)
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    lossless_decode_enabled,
    use_vae_decode_quality,
)
from sglang.multimodal_gen.runtime.models.vaes.wanvae import (
    WanCausalConv3d,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None,
    reason="CUDA required for FP32 Winograd Conv3D Triton kernels",
)


def _fp64_conv3d_ref(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    fuse_cache: bool,
    history: torch.Tensor | None,
    bias: torch.Tensor | None,
    residual: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if fuse_cache:
        if history is not None:
            cat = torch.cat([history, x], dim=2)
            pad_t = max(0, 2 - history.size(2))
            if pad_t > 0:
                cat = F.pad(cat, (0, 0, 0, 0, pad_t, 0))
            next_hist = cat[:, :, -2:].clone()
        else:
            cat = F.pad(x, (0, 0, 0, 0, 2, 0))
            next_hist = cat[:, :, -2:].clone()
        inp = F.pad(cat, (1, 1, 1, 1, 0, 0))
    else:
        inp = x
        next_hist = None
    out = F.conv3d(
        inp.double().cpu(),
        w.double().cpu(),
        None if bias is None else bias.double().cpu(),
    )
    if residual is not None:
        out = out + residual.double().cpu()
    return out.to(device=x.device), next_hist


@pytest.mark.parametrize(
    "cin,cout,out_d,out_h,out_w,fuse_cache,hist_frames,use_bias,use_res",
    [
        (96, 96, 4, 24, 32, True, 2, True, True),
        (96, 96, 1, 19, 23, True, 0, True, False),
        (96, 96, 1, 19, 23, True, 1, False, True),
        (192, 192, 4, 20, 28, True, 2, True, True),
        (384, 384, 2, 18, 22, True, 2, True, True),
        (192, 384, 2, 16, 20, False, 0, True, True),
        (96, 96, 4, 21, 27, False, 0, True, False),
    ],
)
def test_fp32_winograd_f23_matches_fp64_oracle(
    cin, cout, out_d, out_h, out_w, fuse_cache, hist_frames, use_bias, use_res
):
    torch.manual_seed(1234)
    prev_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = True
    try:
        if fuse_cache:
            x = torch.randn(1, cin, out_d, out_h, out_w, device="cuda").to(
                memory_format=torch.channels_last_3d
            )
            history = (
                torch.randn(1, cin, hist_frames, out_h, out_w, device="cuda").to(
                    memory_format=torch.channels_last_3d
                )
                if hist_frames > 0
                else None
            )
        else:
            x = torch.randn(1, cin, out_d + 2, out_h + 2, out_w + 2, device="cuda").to(
                memory_format=torch.channels_last_3d
            )
            history = None
        w = (torch.randn(cout, cin, 3, 3, 3, device="cuda") / math.sqrt(cin * 27)).to(
            memory_format=torch.channels_last_3d
        )
        bias = torch.randn(cout, device="cuda") * 0.1 if use_bias else None
        residual = (
            torch.randn(1, cout, out_d, out_h, out_w, device="cuda").to(
                memory_format=torch.channels_last_3d
            )
            if use_res
            else None
        )

        ref64, ref_hist = _fp64_conv3d_ref(
            x, w, fuse_cache=fuse_cache, history=history, bias=bias, residual=residual
        )

        # cuDNN TF32 baseline on same input
        if fuse_cache:
            inp_pad = (
                F.pad(
                    torch.cat([history, x], dim=2),
                    (1, 1, 1, 1, max(0, 2 - history.size(2)), 0),
                )
                if history is not None
                else F.pad(x, (1, 1, 1, 1, 2, 0))
            ).to(memory_format=torch.channels_last_3d)
        else:
            inp_pad = x
        y_cudnn = F.conv3d(inp_pad, w, bias)
        if residual is not None:
            y_cudnn = y_cudnn + residual

        cache = {}
        res_wino = wino.try_winograd_conv3d(
            x,
            w,
            cache,
            fuse_cache=fuse_cache,
            history=history,
            bias=bias,
            residual=residual,
        )
        assert res_wino is not None
        if fuse_cache:
            y_wino, next_hist = res_wino
            assert torch.equal(next_hist, ref_hist)
        else:
            y_wino = res_wino

        assert y_wino.dtype == torch.float32
        assert y_wino.is_contiguous(memory_format=torch.channels_last_3d)

        err_cudnn = y_cudnn.double() - ref64
        err_wino = y_wino.double() - ref64
        rms_cudnn = err_cudnn.pow(2).mean().sqrt().item()
        rms_wino = err_wino.pow(2).mean().sqrt().item()
        # F(2,3) dyadic transform + FP16->FP32 bmm matches TF32 10-bit precision
        # within sqrt(3) on uncorrelated Gaussian inputs (and ~1.1x on real video).
        assert rms_wino <= max(2.0 * rms_cudnn, 1e-3), (
            f"rms_wino={rms_wino:.3e} vs rms_cudnn={rms_cudnn:.3e}"
        )
        assert err_wino.mean().abs().item() < 5e-4
    finally:
        torch.backends.cudnn.allow_tf32 = prev_tf32


def test_fp32_winograd_strip_chunking_bitwise_identical_and_noncontig_residual():
    torch.manual_seed(7)
    prev_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = True
    try:
        x = torch.randn(1, 96, 4, 34, 42, device="cuda").to(
            memory_format=torch.channels_last_3d
        )
        hist = torch.randn(1, 96, 2, 34, 42, device="cuda").to(
            memory_format=torch.channels_last_3d
        )
        w = (torch.randn(96, 96, 3, 3, 3, device="cuda") * 0.02).to(
            memory_format=torch.channels_last_3d
        )
        bias = torch.randn(96, device="cuda")
        res = torch.randn(1, 96, 4, 34, 42, device="cuda").to(
            memory_format=torch.channels_last_3d
        )

        cache = {}
        y_single, h_single = wino.try_winograd_conv3d(
            x, w, cache, fuse_cache=True, history=hist, bias=bias, residual=res
        )
        # Force ~5 strips by shrinking the byte budget
        with patch.object(wino, "_FP32_PACKED_BUDGET_BYTES", 16 * 6 * 96 * 2 * 80):
            y_multi, h_multi = wino.try_winograd_conv3d(
                x, w, cache, fuse_cache=True, history=hist, bias=bias, residual=res
            )
        assert torch.equal(y_single, y_multi)
        assert torch.equal(h_single, h_multi)

        # Non-contiguous NCDHW residual still succeeds via post-unpack fallback add
        res_ncdhw = res.contiguous()
        y_nc, _ = wino.try_winograd_conv3d(
            x, w, cache, fuse_cache=True, history=hist, bias=bias, residual=res_ncdhw
        )
        assert torch.allclose(y_single, y_nc, atol=1e-6, rtol=1e-6)
    finally:
        torch.backends.cudnn.allow_tf32 = prev_tf32


@pytest.mark.parametrize(
    "x_scale,w_scale", [(1e-18, 1e-10), (1e18, 1e8), (1e12, 1e-12), (0.0, 1.0)]
)
def test_fp32_winograd_extreme_dynamic_range_no_overflow_or_underflow(x_scale, w_scale):
    torch.manual_seed(99)
    prev_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = True
    try:
        x = (torch.randn(1, 96, 6, 14, 18, device="cuda") * x_scale).to(
            memory_format=torch.channels_last_3d
        )
        w = (
            torch.randn(96, 96, 3, 3, 3, device="cuda") * (w_scale / math.sqrt(96 * 27))
        ).to(memory_format=torch.channels_last_3d)
        bias = torch.randn(96, device="cuda") * (
            x_scale * w_scale if x_scale > 0 else 1.0
        )
        y_wino = wino.try_winograd_conv3d(x, w, {}, bias=bias)
        assert y_wino is not None
        assert torch.isfinite(y_wino).all()
        y_ref = F.conv3d(x, w, bias)
        if x_scale == 0.0:
            assert torch.equal(y_wino, bias.view(1, -1, 1, 1, 1).expand_as(y_wino))
        else:
            rel_err = (y_wino - y_ref).abs().max().item() / max(
                y_ref.abs().max().item(), 1e-38
            )
            assert rel_err < 1e-2, (
                f"rel_err={rel_err} for x_scale={x_scale}, w_scale={w_scale}"
            )
    finally:
        torch.backends.cudnn.allow_tf32 = prev_tf32


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf")])
def test_fp32_winograd_preserves_nan_and_inf(bad_val):
    prev_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = True
    try:
        x = torch.randn(1, 96, 4, 10, 10, device="cuda").to(
            memory_format=torch.channels_last_3d
        )
        x[0, 0, 2, 5, 5] = bad_val
        w = (torch.randn(96, 96, 3, 3, 3, device="cuda") * 0.01).to(
            memory_format=torch.channels_last_3d
        )
        y = wino.try_winograd_conv3d(x, w, {})
        assert y is not None
        if math.isnan(bad_val):
            assert torch.isnan(y).any()
        else:
            assert (torch.isinf(y) | torch.isnan(y)).any()
    finally:
        torch.backends.cudnn.allow_tf32 = prev_tf32


def test_quality_gate_tf32_gate_and_weight_refit_invalidation():
    conv = WanCausalConv3d(96, 96, 3, padding=1).cuda().eval()
    conv.weight.data = conv.weight.data.to(memory_format=torch.channels_last_3d)
    conv._use_winograd = True
    x = torch.randn(1, 96, 4, 16, 16, device="cuda").to(
        memory_format=torch.channels_last_3d
    )

    prev_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = True
    try:
        # Missing scope -> exact (no Winograd)
        assert not lossless_decode_enabled()
        assert conv._winograd_cache() is None

        # quality="exact" -> no Winograd
        with use_vae_decode_quality(conv, "exact"):
            assert not lossless_decode_enabled()
            assert conv._winograd_cache() is None

        # quality="lossless" + allow_tf32=False -> no Winograd
        with torch.inference_mode(), use_vae_decode_quality(conv, "lossless"):
            assert lossless_decode_enabled()
            torch.backends.cudnn.allow_tf32 = False
            assert conv._winograd_cache() is None
            torch.backends.cudnn.allow_tf32 = True
            cache = conv._winograd_cache()
            assert cache is not None
            y1 = conv(x)
            assert ("f2_fp32",) in cache

            # In-place weight refit via weight_loader clears cached packed weights
            new_w = (torch.randn_like(conv.weight) * 0.02).to(
                memory_format=torch.channels_last_3d
            )
            conv.weight.weight_loader(conv.weight, new_w)
            assert len(cache) == 0
            with torch.inference_mode():
                y2 = conv(x)
                y_ref = F.conv3d(
                    F.pad(x, (1, 1, 1, 1, 2, 0)).to(
                        memory_format=torch.channels_last_3d
                    ),
                    conv.weight,
                    conv.bias,
                )
            assert torch.allclose(y2, y_ref, atol=2e-2, rtol=2e-2)
            assert not torch.allclose(y1, y2)
    finally:
        torch.backends.cudnn.allow_tf32 = prev_tf32


def test_spatial_parallel_causal_conv3d_winograd_gate_and_enable():
    fake_group = SimpleNamespace(rank_in_group=0, world_size=2)
    pconv = (
        SpatialParallelCausalConv3d(96, 96, 3, padding=1, parallel_group=fake_group)
        .cuda()
        .eval()
    )
    pconv.weight.data = pconv.weight.data.to(memory_format=torch.channels_last_3d)
    pconv._use_winograd = True
    prev_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = True
    try:
        with torch.inference_mode():
            with use_vae_decode_quality(pconv, "exact"):
                assert pconv._winograd_cache() is None
            with use_vae_decode_quality(pconv, "lossless"):
                assert pconv._winograd_cache() is not None
    finally:
        torch.backends.cudnn.allow_tf32 = prev_tf32
