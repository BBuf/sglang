# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Qwen-Image cross-block MLP residual + norm1 fusion."""

import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    maybe_init_distributed_environment_and_model_parallel,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits.qwen_image import (
    QwenImageTransformer2DModel,
    QwenImageTransformerBlock,
)
from sglang.multimodal_gen.runtime.server_args.server_args import (
    ServerArgs,
    get_global_server_args,
    set_global_server_args,
)


def _ensure_single_rank_env() -> None:
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29561")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    try:
        get_global_server_args()
    except ValueError:
        set_global_server_args(ServerArgs(model_path="Qwen/Qwen-Image"))
    maybe_init_distributed_environment_and_model_parallel(1, 1)


def _make_freqs(img_len: int, txt_len: int, device: torch.device):
    img_cos = torch.randn(img_len, 64, device=device, dtype=torch.float32)
    img_sin = torch.randn(img_len, 64, device=device, dtype=torch.float32)
    txt_cos = torch.randn(txt_len, 64, device=device, dtype=torch.float32)
    txt_sin = torch.randn(txt_len, 64, device=device, dtype=torch.float32)
    return (
        torch.cat([img_cos, img_sin], dim=-1),
        torch.cat([txt_cos, txt_sin], dim=-1),
    )


def _init_block_params(block: nn.Module) -> None:
    for p in block.parameters():
        nn.init.normal_(p, std=0.02)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("batch_size", [1, 2])
def test_qwen_block_boundary_fusion_bit_exact(batch_size: int):
    _ensure_single_rank_env()
    torch.manual_seed(0)
    device = torch.device("cuda")
    prev_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device(device):
            blocks = nn.ModuleList(
                [
                    QwenImageTransformerBlock(
                        dim=3072,
                        num_attention_heads=24,
                        attention_head_dim=128,
                    ).eval()
                    for _ in range(3)
                ]
            )
    finally:
        torch.set_default_dtype(prev_dtype)

    for b in blocks:
        _init_block_params(b)
        assert b.chains_mlp_residual is True
        assert not any("norm1_residual" in k for k in b.state_dict())

    img_len, txt_len = 128, 35
    img = torch.randn(batch_size, img_len, 3072, device=device, dtype=torch.bfloat16)
    txt = torch.randn(batch_size, txt_len, 3072, device=device, dtype=torch.bfloat16)
    temb = torch.randn(batch_size, 3072, device=device, dtype=torch.bfloat16)
    freqs_cis = _make_freqs(img_len, txt_len, device)

    with torch.no_grad(), set_forward_context(current_timestep=0, attn_metadata=None):
        t_ref, i_ref = txt, img
        for b in blocks:
            t_ref, i_ref = b(i_ref, t_ref, None, temb, temb, freqs_cis)

        t_fus, i_fus = txt, img
        p_txt = None
        p_img = None
        for idx, b in enumerate(blocks):
            defer = idx + 1 < len(blocks)
            out = b(
                i_fus,
                t_fus,
                None,
                temb,
                temb,
                freqs_cis,
                pending_img=p_img,
                pending_txt=p_txt,
                defer_mlp_residual=defer,
            )
            if defer:
                t_fus, i_fus, p_txt, p_img = out
                assert p_txt[1] is None and p_img[1] is None
            else:
                t_fus, i_fus = out

    assert torch.isfinite(i_ref).all() and torch.isfinite(t_ref).all()
    assert torch.equal(i_ref, i_fus)
    assert torch.equal(t_ref, t_fus)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_qwen_block_boundary_guards():
    _ensure_single_rank_env()
    torch.manual_seed(1)
    device = torch.device("cuda")
    prev_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device(device):
            block = QwenImageTransformerBlock(
                dim=3072,
                num_attention_heads=24,
                attention_head_dim=128,
            ).eval()
    finally:
        torch.set_default_dtype(prev_dtype)

    _init_block_params(block)
    assert block.chains_mlp_residual is True

    # Forward hook on block disables deferral.
    h = block.register_forward_hook(lambda _m, _i, o: o)
    assert block.chains_mlp_residual is False
    h.remove()
    assert block.chains_mlp_residual is True

    # Forward pre-hook on block disables deferral.
    h = block.register_forward_pre_hook(lambda _m, i: i)
    assert block.chains_mlp_residual is False
    h.remove()
    assert block.chains_mlp_residual is True

    # Hook on img_norm1 or txt_norm1 disables deferral.
    h = block.img_norm1.register_forward_hook(lambda _m, _i, o: o)
    assert block.chains_mlp_residual is False
    h.remove()
    h = block.txt_norm1.register_forward_hook(lambda _m, _i, o: o)
    assert block.chains_mlp_residual is False
    h.remove()
    assert block.chains_mlp_residual is True

    # FP8 attn norm-quant disables deferral.
    block._fp8_img_attn_norm_quant = True
    assert block.chains_mlp_residual is False
    block._fp8_img_attn_norm_quant = False
    block._fp8_txt_attn_norm_quant = True
    assert block.chains_mlp_residual is False
    block._fp8_txt_attn_norm_quant = False
    assert block.chains_mlp_residual is True

    # Instance-level monkey-patched forward disables deferral.
    block.forward = lambda *args, **kwargs: None  # type: ignore[method-assign]
    assert block.chains_mlp_residual is False
    del block.forward
    assert block.chains_mlp_residual is True

    # Non-None deferred bias falls back cleanly to finite, matching output.
    img = torch.randn(1, 32, 3072, device=device, dtype=torch.bfloat16)
    txt = torch.randn(1, 16, 3072, device=device, dtype=torch.bfloat16)
    temb = torch.randn(1, 3072, device=device, dtype=torch.bfloat16)
    prev_out_i = torch.randn_like(img)
    prev_bias_i = torch.randn(3072, device=device, dtype=torch.bfloat16)
    prev_gate_i = torch.randn(1, 1, 3072, device=device, dtype=torch.bfloat16)
    prev_out_t = torch.randn_like(txt)
    prev_bias_t = torch.randn(3072, device=device, dtype=torch.bfloat16)
    prev_gate_t = torch.randn(1, 1, 3072, device=device, dtype=torch.bfloat16)
    freqs_cis = _make_freqs(32, 16, device)
    with torch.no_grad(), set_forward_context(current_timestep=0, attn_metadata=None):
        ref_img_in = block._bias_mul_add(
            prev_out_i, prev_bias_i, prev_gate_i, img, use_bcg_helpers=False
        )
        ref_txt_in = block._bias_mul_add(
            prev_out_t, prev_bias_t, prev_gate_t, txt, use_bcg_helpers=False
        )
        t_ref, i_ref = block(ref_img_in, ref_txt_in, None, temb, temb, freqs_cis)
        t_fus, i_fus = block(
            img,
            txt,
            None,
            temb,
            temb,
            freqs_cis,
            pending_img=(prev_out_i, prev_bias_i, prev_gate_i),
            pending_txt=(prev_out_t, prev_bias_t, prev_gate_t),
        )
    assert torch.isfinite(i_ref).all() and torch.isfinite(i_fus).all()
    assert torch.isfinite(t_ref).all() and torch.isfinite(t_fus).all()
    assert torch.allclose(i_ref, i_fus, atol=1e-2, rtol=1e-2)
    assert torch.allclose(t_ref, t_fus, atol=1e-2, rtol=1e-2)

    # Confirm model class still exposes expected entry class.
    assert isinstance(SimpleNamespace(cls=QwenImageTransformer2DModel).cls, type)
