# SPDX-License-Identifier: Apache-2.0
"""Unit tests for bit-exact SpatialParallelCausalConv3d / SpatialParallelConv2d
epilogue, deferred bias, and fused cache-pad paths."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.layers.parallel_conv import (
    SpatialParallelCausalConv3d,
    SpatialParallelConv2d,
    disable_spatial_parallel_decode,
)
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    VaeFastPathGate,
    use_vae_fast_path,
)
from sglang.multimodal_gen.runtime.models.vaes.wan_vae_cuda_opt import (
    FusedWanRMSNormSiLU,
)
from sglang.multimodal_gen.runtime.models.vaes.wanvae import (
    CACHE_T,
    WanDistResidualBlock,
    _run_cached_causal_conv,
    feat_cache,
    feat_idx,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA required for spatial-parallel Wan VAE epilogue tests",
)


class _SingleRankGroup:
    """Minimal single-rank GroupCoordinator stand-in for unit tests."""

    rank_in_group = 0
    world_size = 1
    device_group = None
    ranks = [0]


def _make_sp_causal_conv3d(
    in_c: int,
    out_c: int,
    kernel_size=(3, 3, 3),
    padding=(1, 1, 1),
    dtype: torch.dtype = torch.float32,
) -> SpatialParallelCausalConv3d:
    conv = SpatialParallelCausalConv3d(
        in_c,
        out_c,
        kernel_size=kernel_size,
        padding=padding,
        parallel_group=_SingleRankGroup(),
    ).cuda()
    conv = conv.to(dtype=dtype).eval()
    conv.weight.data = conv.weight.data.to(memory_format=torch.channels_last_3d)
    return conv


def _eager_causal_conv3d_ref(
    conv: SpatialParallelCausalConv3d,
    x: torch.Tensor,
    cache_x: torch.Tensor | None,
    residual: torch.Tensor | None = None,
    skip_bias: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    next_cache = x[:, :, -CACHE_T:, :, :].clone()
    if next_cache.shape[2] < 2 and cache_x is not None:
        next_cache = torch.cat([cache_x[:, :, -1:, :, :], next_cache], dim=2)
    pad = list(conv._padding)
    pad[2] = conv.height_pad_top
    pad[3] = conv.height_pad_bottom
    inp = x
    if cache_x is not None and pad[4] > 0:
        inp = torch.cat([cache_x, inp], dim=2)
        pad[4] -= cache_x.shape[2]
    if any(pad):
        inp = F.pad(inp, pad)
    inp = inp.contiguous(memory_format=torch.channels_last_3d)
    out = F.conv3d(
        inp,
        conv.weight,
        None if skip_bias else conv.bias,
        conv.stride,
        (0, 0, 0),
        conv.dilation,
        conv.groups,
    )
    if residual is not None:
        out = out + residual
    return out, next_cache


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "kernel_size,padding", [((3, 3, 3), (1, 1, 1)), ((3, 1, 1), (1, 0, 0))]
)
@pytest.mark.parametrize("has_cache", [False, True])
@pytest.mark.parametrize(
    "has_residual,skip_bias", [(False, False), (True, False), (False, True)]
)
def test_sp_causal_conv3d_forward_with_cache_bit_exact(
    dtype, kernel_size, padding, has_cache, has_residual, skip_bias
):
    torch.manual_seed(0)
    conv = _make_sp_causal_conv3d(
        16, 16, kernel_size=kernel_size, padding=padding, dtype=dtype
    )
    x = torch.randn(1, 16, 4, 12, 16, device="cuda", dtype=dtype).to(
        memory_format=torch.channels_last_3d
    )
    cache_x = (
        torch.randn(1, 16, 2, 12, 16, device="cuda", dtype=dtype).to(
            memory_format=torch.channels_last_3d
        )
        if has_cache
        else None
    )
    residual = (
        torch.randn_like(x).to(memory_format=torch.channels_last_3d)
        if has_residual
        else None
    )

    with torch.no_grad():
        ref_out, ref_cache = _eager_causal_conv3d_ref(
            conv, x, cache_x, residual=residual, skip_bias=skip_bias
        )
        res = conv.forward_with_cache(
            x, cache_x, keep_cache_t=CACHE_T, residual=residual, skip_bias=skip_bias
        )
        assert res is not None
        out, next_cache = res
        assert torch.equal(out, ref_out)
        assert torch.equal(next_cache, ref_cache)


def test_sp_causal_conv3d_disabled_sp_and_noncached_bit_exact():
    torch.manual_seed(1)
    conv = _make_sp_causal_conv3d(16, 16, dtype=torch.float32)
    x = torch.randn(1, 16, 4, 10, 12, device="cuda", dtype=torch.float32).to(
        memory_format=torch.channels_last_3d
    )
    residual = torch.randn_like(x).to(memory_format=torch.channels_last_3d)

    with torch.no_grad():
        ref_out, _ = _eager_causal_conv3d_ref(conv, x, None, residual=residual)
        out_sp = conv(x, None, residual=residual)
        assert torch.equal(out_sp, ref_out)
        with disable_spatial_parallel_decode():
            out_disabled = conv(x, None, residual=residual)
            assert torch.equal(out_disabled, ref_out)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("batch", [1, 4])
def test_sp_conv2d_inplace_halo_and_epilogue_bit_exact(dtype, batch):
    torch.manual_seed(2)
    conv = (
        SpatialParallelConv2d(
            32,
            16,
            kernel_size=3,
            stride=1,
            padding=1,
            padding_mode="zeros",
            parallel_group=_SingleRankGroup(),
        )
        .cuda()
        .to(dtype=dtype)
        .eval()
    )
    x = torch.randn(batch, 32, 24, 32, device="cuda", dtype=dtype).to(
        memory_format=torch.channels_last
    )
    with torch.no_grad():
        ref = F.conv2d(x, conv.weight, conv.bias, stride=1, padding=1)
        out = conv(x)
        assert out.is_contiguous(memory_format=torch.channels_last)
        assert torch.equal(out, ref)


def test_sp_conv2d_fallbacks_preserve_exactness():
    torch.manual_seed(3)
    # Stride 2 fallback (non-height-preserving) + reflect padding fallback.
    conv_s2 = (
        SpatialParallelConv2d(
            16,
            16,
            kernel_size=3,
            stride=2,
            padding=1,
            padding_mode="zeros",
            parallel_group=_SingleRankGroup(),
        )
        .cuda()
        .eval()
    )
    x = torch.randn(2, 16, 16, 16, device="cuda").to(memory_format=torch.channels_last)
    with torch.no_grad():
        out = conv_s2(x)
        ref = F.conv2d(x, conv_s2.weight, conv_s2.bias, stride=2, padding=1)
        assert torch.equal(out, ref)

    conv_ref = (
        SpatialParallelConv2d(
            16,
            16,
            kernel_size=3,
            stride=1,
            padding=1,
            padding_mode="reflect",
            parallel_group=_SingleRankGroup(),
        )
        .cuda()
        .eval()
    )
    with torch.no_grad():
        out_r = conv_ref(x)
        ref_r = F.conv2d(
            F.pad(x, (1, 1, 1, 1), mode="reflect"),
            conv_ref.weight,
            conv_ref.bias,
            stride=1,
            padding=0,
        )
        assert torch.equal(out_r, ref_r)


@pytest.mark.parametrize("fast_on", [True, False])
def test_wan_dist_residual_block_deferred_bias_and_cache_bit_exact(fast_on):
    torch.manual_seed(4)
    block = (
        WanDistResidualBlock(32, 32, parallel_group=_SingleRankGroup()).cuda().eval()
    )
    for m in block.modules():
        if isinstance(m, nn.Conv3d):
            m.weight.data = m.weight.data.to(memory_format=torch.channels_last_3d)

    gate = VaeFastPathGate()
    block.norm1 = FusedWanRMSNormSiLU(block.norm1, gate)
    block.norm2 = FusedWanRMSNormSiLU(block.norm2, gate)
    block.nonlinearity = nn.Identity()

    x0 = torch.randn(1, 32, 1, 16, 16, device="cuda").to(
        memory_format=torch.channels_last_3d
    )
    x1 = torch.randn(1, 32, 4, 16, 16, device="cuda").to(
        memory_format=torch.channels_last_3d
    )

    def run_two_chunks(disable_fast_epilogue: bool):
        caches: list = [None, None]
        tok_c = feat_cache.set(caches)
        tok_i = feat_idx.set(0)
        try:
            with torch.no_grad(), use_vae_fast_path(block, enabled=fast_on):
                if disable_fast_epilogue:
                    with (
                        patch(
                            "sglang.multimodal_gen.runtime.layers.parallel_conv.conv_bias_epilogue",
                            None,
                        ),
                        patch.object(
                            SpatialParallelCausalConv3d,
                            "forward_with_cache",
                            return_value=None,
                        ),
                    ):
                        y0 = block(x0)
                        feat_idx.set(0)
                        y1 = block(x1)
                else:
                    y0 = block(x0)
                    feat_idx.set(0)
                    y1 = block(x1)
            return y0, y1
        finally:
            feat_cache.reset(tok_c)
            feat_idx.reset(tok_i)

    # Register gate so use_vae_fast_path controls it.
    from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
        register_vae_fast_path_gate,
    )

    register_vae_fast_path_gate(block, gate)
    ref0, ref1 = run_two_chunks(disable_fast_epilogue=True)
    opt0, opt1 = run_two_chunks(disable_fast_epilogue=False)
    assert torch.equal(opt0, ref0)
    assert torch.equal(opt1, ref1)


def test_sp_causal_conv3d_autograd_and_rocm_hook_safety():
    torch.manual_seed(5)
    conv = _make_sp_causal_conv3d(16, 16, dtype=torch.float32)
    x = torch.randn(1, 16, 3, 8, 8, device="cuda", requires_grad=True)
    res = torch.randn(1, 16, 3, 8, 8, device="cuda", requires_grad=True)
    # Autograd must bypass fused Triton cat_pad & inplace epilogue and propagate grads.
    assert conv.forward_with_cache(x, None, keep_cache_t=2, residual=res) is None
    out = conv(x, None, residual=res)
    out.sum().backward()
    assert x.grad is not None and res.grad is not None and conv.weight.grad is not None

    # ROCm _halo_conv_forward hook must remain untouched and still add residual.
    conv_hook = _make_sp_causal_conv3d(16, 16, dtype=torch.float32)
    called = []

    def fake_hook(inp):
        called.append(inp.shape)
        return F.conv3d(inp, conv_hook.weight, conv_hook.bias)

    conv_hook._halo_conv_forward = fake_hook
    x_ng = torch.randn(1, 16, 3, 8, 8, device="cuda").to(
        memory_format=torch.channels_last_3d
    )
    res_ng = torch.randn_like(x_ng)
    with torch.no_grad():
        assert conv_hook.forward_with_cache(x_ng, None, keep_cache_t=2) is None
        caches: list = [None]
        out_hook = _run_cached_causal_conv(conv_hook, x_ng, caches, 0, residual=res_ng)
        assert len(called) == 1
        ref_out, _ = _eager_causal_conv3d_ref(conv_hook, x_ng, None, residual=res_ng)
        assert torch.equal(out_hook, ref_out)
