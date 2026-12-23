# SPDX-License-Identifier: Apache-2.0
"""Unit tests for T=1 causal Conv3d -> Conv2d collapse in AutoencoderKLQwenImage."""

import math
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn as nn

from sglang.multimodal_gen.configs.models.vaes.qwenimage import QwenImageVAEConfig
from sglang.multimodal_gen.runtime.layers.parallel_conv import (
    SpatialParallelCausalConv3d,
)
from sglang.multimodal_gen.runtime.models.vaes import (
    autoencoder_kl_qwenimage as qwen_vae_mod,
)
from sglang.multimodal_gen.runtime.models.vaes.autoencoder_kl_qwenimage import (
    AutoencoderKLQwenImage,
    QwenImageCausalConv3d,
    QwenImageResidualBlock,
    _try_t1_causal_conv2d,
    _use_t1_causal_conv2d,
)
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    VaeFastPathGate,
    register_vae_fast_path_gate,
    use_vae_fast_path,
)


def _tiny_qwen_vae(dtype: torch.dtype, device: torch.device) -> AutoencoderKLQwenImage:
    cfg = QwenImageVAEConfig()
    cfg.arch_config.base_dim = 16
    cfg.arch_config.z_dim = 4
    cfg.arch_config.dim_mult = (1, 2)
    cfg.arch_config.num_res_blocks = 1
    cfg.arch_config.attn_scales = ()
    cfg.arch_config.temperal_downsample = (False,)
    cfg.arch_config.dropout = 0.0
    cfg.arch_config.latents_mean = [0.0] * 4
    cfg.arch_config.latents_std = [1.0] * 4
    vae = AutoencoderKLQwenImage(cfg).to(device=device, dtype=dtype).eval()
    for m in vae.modules():
        if isinstance(m, nn.Conv3d):
            m.weight.data = m.weight.data.to(memory_format=torch.channels_last_3d)
    gate = VaeFastPathGate()
    register_vae_fast_path_gate(vae, gate)
    return vae


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_t1_causal_conv2d_matches_fp64_oracle(dtype: torch.dtype, batch_size: int):
    torch.manual_seed(0)
    device = torch.device("cuda")
    conv = (
        QwenImageCausalConv3d(32, 24, kernel_size=3, padding=1)
        .to(device=device, dtype=dtype)
        .eval()
    )
    conv.weight.data = conv.weight.data.to(memory_format=torch.channels_last_3d)
    x = torch.randn(batch_size, 32, 1, 20, 28, device=device, dtype=dtype).to(
        memory_format=torch.channels_last_3d
    )
    res = torch.randn(batch_size, 24, 1, 20, 28, device=device, dtype=dtype).to(
        memory_format=torch.channels_last_3d
    )

    with torch.no_grad():
        # Disabled gate -> falls back cleanly (None) and matches eager Conv3d bitwise.
        assert _try_t1_causal_conv2d(conv, x) is None
        y_ref = conv(x)
        y_ref_res = y_ref + res

        # Enabled gate -> collapses to Conv2d and stays within dtype rounding of FP64 oracle.
        with _use_t1_causal_conv2d(True):
            y_fast = conv(x)
            y_fast_res = _try_t1_causal_conv2d(conv, x, residual=res)
            assert y_fast_res is not None

        # FP64 oracle: causal front padding = (1, 1, 1, 1, 2, 0)
        x_pad64 = torch.nn.functional.pad(x.double(), (1, 1, 1, 1, 2, 0))
        y_fp64 = torch.nn.functional.conv3d(
            x_pad64, conv.weight.double(), conv.bias.double()
        )
        y_fp64_res = y_fp64 + res.double()

    err_ref = (y_ref.double() - y_fp64).abs().max().item()
    err_fast = (y_fast.double() - y_fp64).abs().max().item()
    err_res = (y_fast_res.double() - y_fp64_res).abs().max().item()
    tol = (
        2e-1 if dtype == torch.bfloat16 else (2e-2 if dtype == torch.float16 else 2e-3)
    )
    assert err_fast <= max(err_ref * 2.5, tol)
    assert err_res <= max(
        (y_ref_res.double() - y_fp64_res).abs().max().item() * 2.5, tol
    )
    assert y_fast.is_contiguous(memory_format=torch.channels_last_3d)
    assert y_fast_res.is_contiguous(memory_format=torch.channels_last_3d)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_qwen_vae_t1_decode_encode_and_exact_gate():
    torch.manual_seed(1)
    device = torch.device("cuda")
    vae = _tiny_qwen_vae(torch.bfloat16, device)

    z_t1 = torch.randn(1, 4, 1, 16, 16, device=device, dtype=torch.bfloat16)
    img_t1 = torch.randn(1, 3, 1, 32, 32, device=device, dtype=torch.bfloat16)

    with torch.no_grad():
        # quality="exact" (gate off): feat_cache=None is 100% bitwise exact vs cached path.
        with vae._fresh_feature_cache():
            x_pq = vae.post_quant_conv(z_t1)
            y_cached_ref = vae.decoder(
                x_pq, feat_cache=vae._feat_map, feat_idx=[0]
            ).clamp(-1.0, 1.0)
        y_exact = vae.decode(z_t1)
        assert torch.equal(y_exact, y_cached_ref)

        # Single-frame _encode with feat_cache=None is 100% bitwise exact.
        with vae._fresh_feature_cache():
            enc_ref = vae.quant_conv(
                vae.encoder(img_t1, feat_cache=vae._enc_feat_map, feat_idx=[0])
            )
        enc_fast = vae._encode(img_t1)
        assert torch.equal(enc_fast, enc_ref)

        # quality="lossless" (gate on): T=1 Conv2d path runs and matches high PSNR.
        with use_vae_fast_path(vae, True):
            y_fast = vae.decode(z_t1)
        a = ((y_exact.float() + 1.0) * 127.5).clamp(0, 255)
        b = ((y_fast.float() + 1.0) * 127.5).clamp(0, 255)
        mse = ((a - b) ** 2).mean().item()
        psnr = float("inf") if mse == 0 else 10.0 * math.log10(255.0**2 / mse)
        assert psnr > 45.0

        # Multi-frame decode (T=2): chunk 0 takes T=1 Conv2d and populates exact cache for chunk 1.
        z_t2 = torch.randn(1, 4, 2, 16, 16, device=device, dtype=torch.bfloat16)
        y_t2_exact = vae.decode(z_t2)
        with use_vae_fast_path(vae, True):
            y_t2_fast = vae.decode(z_t2)
        assert y_t2_fast.shape == y_t2_exact.shape
        assert torch.allclose(
            y_t2_fast.float(), y_t2_exact.float(), atol=5e-2, rtol=5e-2
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_t1_weight_cache_invalidates_on_mutation_and_guards():
    torch.manual_seed(2)
    device = torch.device("cuda")
    conv = (
        QwenImageCausalConv3d(16, 16, kernel_size=3, padding=1)
        .to(device=device, dtype=torch.bfloat16)
        .eval()
    )
    conv.weight.data = conv.weight.data.to(memory_format=torch.channels_last_3d)
    x = torch.randn(1, 16, 1, 12, 12, device=device, dtype=torch.bfloat16).to(
        memory_format=torch.channels_last_3d
    )

    with torch.no_grad(), _use_t1_causal_conv2d(True):
        y1 = conv(x)
        # Mutate weight in-place (simulates LoRA merge / reload).
        conv.weight.mul_(2.0)
        y2 = conv(x)
        y2_ref = _run_eager_conv3d(conv, x)
        assert torch.allclose(y2.float(), y2_ref.float(), atol=2e-2, rtol=2e-2)
        assert not torch.allclose(y1.float(), y2.float(), atol=1e-2)

        # T > 1 falls back cleanly to None.
        x_t2 = torch.randn(1, 16, 2, 12, 12, device=device, dtype=torch.bfloat16).to(
            memory_format=torch.channels_last_3d
        )
        assert _try_t1_causal_conv2d(conv, x_t2) is None

        # Non-channels_last_3d weight falls back cleanly to None.
        conv_nchw = (
            QwenImageCausalConv3d(16, 16, kernel_size=3, padding=1)
            .to(device=device, dtype=torch.bfloat16)
            .eval()
        )
        assert _try_t1_causal_conv2d(conv_nchw, x) is None

    # Autograd enabled falls back cleanly to None.
    with torch.enable_grad(), _use_t1_causal_conv2d(True):
        assert _try_t1_causal_conv2d(conv, x) is None


def _run_eager_conv3d(conv: QwenImageCausalConv3d, x: torch.Tensor) -> torch.Tensor:
    with _use_t1_causal_conv2d(False):
        return conv(x)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("world_size", [2, 3])
@pytest.mark.parametrize("h_local", [7, 8])
def test_t1_spatial_parallel_causal_conv2d_seam_parity(world_size: int, h_local: int):
    torch.manual_seed(3)
    device = torch.device("cuda")
    dtype = torch.float32
    total_h = world_size * h_local
    w = 16
    x_full = torch.randn(1, 16, 1, total_h, w, device=device, dtype=dtype).to(
        memory_format=torch.channels_last_3d
    )
    res_full = torch.randn(1, 16, 1, total_h, w, device=device, dtype=dtype).to(
        memory_format=torch.channels_last_3d
    )

    ref_conv = (
        QwenImageCausalConv3d(16, 16, kernel_size=3, padding=1)
        .to(device=device, dtype=dtype)
        .eval()
    )
    ref_conv.weight.data = ref_conv.weight.data.to(memory_format=torch.channels_last_3d)
    with torch.no_grad():
        y_ref = ref_conv(x_full) + res_full

    shards = [
        x_full[:, :, :, r * h_local : (r + 1) * h_local, :].contiguous(
            memory_format=torch.channels_last_3d
        )
        for r in range(world_size)
    ]
    res_shards = [
        res_full[:, :, :, r * h_local : (r + 1) * h_local, :].contiguous(
            memory_format=torch.channels_last_3d
        )
        for r in range(world_size)
    ]

    # Simulate halo_exchange across ranks in-process.
    def _mock_fill_halo(x_padded, halo, recv_top, recv_bot, pg):
        r = pg.rank_in_group
        ws = pg.world_size
        if r > 0:
            x_padded[..., :halo, :] = shards[r - 1][..., -halo:, :]
        if r < ws - 1:
            x_padded[..., -halo:, :] = shards[r + 1][..., :halo, :]
        return recv_top, recv_bot

    out_shards = []
    with (
        torch.no_grad(),
        _use_t1_causal_conv2d(True),
        mock.patch.object(qwen_vae_mod, "fill_halo_rows_", side_effect=_mock_fill_halo),
    ):
        for r in range(world_size):
            pg = SimpleNamespace(rank_in_group=r, world_size=world_size)
            sp_conv = (
                SpatialParallelCausalConv3d(
                    16, 16, kernel_size=3, padding=1, parallel_group=pg
                )
                .to(device=device, dtype=dtype)
                .eval()
            )
            sp_conv.weight.data.copy_(ref_conv.weight.data)
            sp_conv.weight.data = sp_conv.weight.data.to(
                memory_format=torch.channels_last_3d
            )
            sp_conv.bias.data.copy_(ref_conv.bias.data)
            out_r = _try_t1_causal_conv2d(sp_conv, shards[r], residual=res_shards[r])
            assert out_r is not None
            out_shards.append(out_r)

    y_sp = torch.cat(out_shards, dim=3)
    assert torch.allclose(y_sp, y_ref, atol=2e-3, rtol=2e-3)

    # Confirm QwenImageResidualBlock still runs cleanly with fused residual path.
    block = (
        QwenImageResidualBlock(16, 16).to(device=device, dtype=torch.bfloat16).eval()
    )
    for m in block.modules():
        if isinstance(m, nn.Conv3d):
            m.weight.data = m.weight.data.to(memory_format=torch.channels_last_3d)
    xb = torch.randn(1, 16, 1, 16, 16, device=device, dtype=torch.bfloat16).to(
        memory_format=torch.channels_last_3d
    )
    with torch.no_grad():
        yb_ref = block(xb, feat_cache=None)
        with _use_t1_causal_conv2d(True):
            yb_fast = block(xb, feat_cache=None)
    assert torch.allclose(yb_fast.float(), yb_ref.float(), atol=5e-2, rtol=5e-2)
