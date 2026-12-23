# SPDX-License-Identifier: Apache-2.0
"""Bit-exact unit tests for LTXVideoUpsampler3d NDHWC depth-to-space fusion."""

from contextlib import contextmanager
from unittest import mock

import pytest
import torch

from sglang.kernels.ops.diffusion import BitExactFusionGate
from sglang.multimodal_gen.configs.models.vaes.ltx_video import LTXVideoVAEConfig
from sglang.multimodal_gen.runtime.models.vaes import ltx_2_vae as vae_module
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    use_vae_decode_quality,
)
from sglang.multimodal_gen.runtime.models.vaes.ltx_2_vae import (
    AutoencoderKLLTX2Video,
    LTXVideoUpsampler3d,
)
from sglang.multimodal_gen.runtime.platforms import current_platform

cuda_only = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="needs the CUDA kernel"
)


@contextmanager
def _eager_upsample():
    with mock.patch.multiple(
        vae_module,
        ltx2_vae_upsample_ndhwc=None,
        can_use_ltx2_vae_upsample_ndhwc=None,
    ):
        yield


@contextmanager
def _counting_upsample():
    calls = []
    real = vae_module.ltx2_vae_upsample_ndhwc

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    with mock.patch.object(vae_module, "ltx2_vae_upsample_ndhwc", spy):
        yield calls


def _make_upsampler(
    in_channels, stride, residual, upscale_factor, dtype, *, channels_last=True
):
    m = (
        LTXVideoUpsampler3d(
            in_channels=in_channels,
            stride=stride,
            residual=residual,
            upscale_factor=upscale_factor,
            spatial_padding_mode="reflect",
        )
        .to("cuda", dtype)
        .eval()
    )
    if channels_last:
        m = m.to(memory_format=torch.channels_last_3d)
    return m


@cuda_only
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "in_channels,stride,residual,upscale_factor",
    [
        (256, (2, 2, 2), True, 2),
        (256, (2, 2, 2), False, 2),
        (128, (1, 2, 2), False, 1),
        (128, (2, 1, 1), False, 1),
        (256, (2, 2, 2), True, 1),
    ],
)
@pytest.mark.parametrize("causal", [True, False])
def test_upsampler_ndhwc_matches_eager_bit_exact(
    dtype, in_channels, stride, residual, upscale_factor, causal
):
    torch.manual_seed(0)
    up = _make_upsampler(in_channels, stride, residual, upscale_factor, dtype)
    x = torch.randn(1, in_channels, 3, 6, 8, device="cuda", dtype=dtype).contiguous(
        memory_format=torch.channels_last_3d
    )
    with torch.no_grad():
        with _eager_upsample():
            ref = up(x, causal=causal)
        with _counting_upsample() as calls:
            out = up(x, causal=causal)
    assert len(calls) == 1
    assert not vae_module._UPSAMPLE_FUSION.disabled
    assert out.is_contiguous(memory_format=torch.channels_last_3d)
    assert out.shape == ref.shape
    assert torch.equal(out, ref)


@cuda_only
@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("residual", [False, True])
def test_upsampler_ndhwc_streamed_chunks_match_eager(batch_size, residual):
    torch.manual_seed(0)
    up = _make_upsampler(256, (2, 2, 2), residual, 2, torch.bfloat16)
    chunks = [
        torch.randn(
            batch_size, 256, t, 6, 8, device="cuda", dtype=torch.bfloat16
        ).contiguous(memory_format=torch.channels_last_3d)
        for t in (1, 2, 1)
    ]
    cache, ref_cache = {}, {}
    with torch.no_grad():
        for chunk in chunks:
            with _eager_upsample():
                ref = up(chunk, causal=True, conv_cache=ref_cache, cache_key="up")
            with _counting_upsample() as calls:
                out = up(chunk, causal=True, conv_cache=cache, cache_key="up")
            assert len(calls) == 1
            assert out.is_contiguous(memory_format=torch.channels_last_3d)
            assert torch.equal(out, ref)
    assert cache.keys() == ref_cache.keys()


@cuda_only
def test_upsampler_ndhwc_fallbacks_stay_eager():
    torch.manual_seed(0)
    # Unsupported C_out (16 < 64) and NCDHW input must stay eager.
    up_small = _make_upsampler(32, (2, 2, 2), True, 2, torch.bfloat16)
    x_small = torch.randn(
        1, 32, 3, 6, 8, device="cuda", dtype=torch.bfloat16
    ).contiguous(memory_format=torch.channels_last_3d)
    up_nchw = _make_upsampler(
        256, (2, 2, 2), True, 2, torch.bfloat16, channels_last=False
    )
    x_nchw = torch.randn(1, 256, 3, 6, 8, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad(), _counting_upsample() as calls:
        out_small = up_small(x_small)
        out_nchw = up_nchw(x_nchw)
        with _eager_upsample():
            assert torch.equal(out_small, up_small(x_small))
            assert torch.equal(out_nchw, up_nchw(x_nchw))
    assert not calls


@cuda_only
def test_upsampler_ndhwc_mismatching_kernel_falls_back_to_eager():
    torch.manual_seed(0)
    up = _make_upsampler(256, (2, 2, 2), True, 2, torch.bfloat16)
    x = torch.randn(1, 256, 3, 6, 8, device="cuda", dtype=torch.bfloat16).contiguous(
        memory_format=torch.channels_last_3d
    )

    def wrong(conv_out, res_in, stride, trim_start):
        b, c_conv, t, h, w = conv_out.shape
        st, sh, sw = stride
        return torch.ones(
            (b, c_conv // (st * sh * sw), t * st - trim_start, h * sh, w * sw),
            device=conv_out.device,
            dtype=conv_out.dtype,
            memory_format=torch.channels_last_3d,
        )

    gate = BitExactFusionGate("test LTX upsample", per_signature=True)
    with torch.no_grad():
        with _eager_upsample():
            ref = up(x)
        with mock.patch.multiple(
            vae_module, ltx2_vae_upsample_ndhwc=wrong, _UPSAMPLE_FUSION=gate
        ):
            assert torch.equal(up(x), ref)
            assert gate.disabled
            assert torch.equal(up(x), ref)


@cuda_only
def test_autoencoder_upsample_respects_quality_gate():
    torch.manual_seed(0)
    cfg = LTXVideoVAEConfig()
    cfg.update_model_arch(
        {
            "in_channels": 3,
            "out_channels": 3,
            "latent_channels": 16,
            "block_out_channels": [64, 64, 64, 64],
            "down_block_types": [
                "LTX2VideoDownBlock3D",
                "LTX2VideoDownBlock3D",
                "LTX2VideoDownBlock3D",
                "LTX2VideoDownBlock3D",
            ],
            "spatio_temporal_scaling": [True, True, True, False],
            "layers_per_block": [1, 1, 1, 1, 1],
            "decoder_block_out_channels": [128, 256, 512],
            "decoder_spatio_temporal_scaling": [True, True, True],
            "decoder_layers_per_block": [1, 1, 1, 1],
            "decoder_inject_noise": [False, False, False, False],
            "upsample_residual": [True, True, True],
            "upsample_factor": [2, 2, 2],
            "timestep_conditioning": False,
            "decoder_spatial_padding_mode": "reflect",
            "patch_size": 2,
            "patch_size_t": 1,
        }
    )
    vae = AutoencoderKLLTX2Video(cfg).to("cuda", torch.bfloat16).eval()
    for m in vae.modules():
        if isinstance(m, torch.nn.Conv3d):
            m.weight.data = m.weight.data.to(memory_format=torch.channels_last_3d)
    z = torch.randn(1, 16, 2, 4, 4, device="cuda", dtype=torch.bfloat16)

    with torch.no_grad():
        with _eager_upsample():
            ref = vae.decode(z).sample
        # Default / quality="exact" must bypass NDHWC upsample bit-for-bit.
        with use_vae_decode_quality(vae, "exact"), _counting_upsample() as exact_calls:
            out_exact = vae.decode(z).sample
        assert not exact_calls
        assert torch.equal(out_exact, ref)

        # quality="lossless" activates NDHWC upsampling on all 3 upsamplers.
        with (
            use_vae_decode_quality(vae, "lossless"),
            _counting_upsample() as lossless_calls,
        ):
            out_lossless = vae.decode(z).sample
        assert len(lossless_calls) == 3
        assert out_lossless.shape == ref.shape
        torch.testing.assert_close(out_lossless, ref, rtol=1e-2, atol=1e-2)
