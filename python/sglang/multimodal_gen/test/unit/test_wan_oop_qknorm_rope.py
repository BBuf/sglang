# SPDX-License-Identifier: Apache-2.0
"""Unit & CUDA bit-exact tests for single-launch fused Q/K RMSNorm + interleaved
RoPE + dense V copy in Wan self-attention."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.multimodal_gen.runtime.layers.attention.backends import (
    flashinfer_cute_dsl as fi_mod,
)
from sglang.multimodal_gen.runtime.layers.attention.backends import sdpa as sdpa_mod
from sglang.multimodal_gen.runtime.layers.attention.backends.flashinfer_cute_dsl import (
    FlashInferCuteDSLImpl,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.sdpa import (
    DynamicCudnnSDPAImpl,
)
from sglang.multimodal_gen.runtime.layers.attention.layer import USPAttention
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits import wanvideo as wan_mod


class _FakeCudaTensor:
    """Lightweight shape/dtype/device stub for pure-CPU prefers_dense_qkv tests."""

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype = torch.bfloat16,
        device_type: str = "cuda",
    ) -> None:
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.device = SimpleNamespace(type=device_type)

    def unsqueeze(self, dim: int) -> _FakeCudaTensor:
        assert dim == 0
        return _FakeCudaTensor((1, *self.shape), self.dtype, self.device.type)


def _make_dynamic_impl(
    monkeypatch: pytest.MonkeyPatch,
    capability: tuple[int, int] = (10, 0),
    causal: bool = False,
) -> DynamicCudnnSDPAImpl:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda *a, **kw: capability
    )
    monkeypatch.setattr(
        sdpa_mod,
        "_build_sm100_flashinfer_cute_dsl_impl",
        lambda **_kw: FlashInferCuteDSLImpl(
            num_heads=40,
            head_size=128,
            causal=causal,
            softmax_scale=128**-0.5,
            check_cuda_graph_capture=False,
        ),
    )
    return DynamicCudnnSDPAImpl(
        num_heads=40,
        head_size=128,
        causal=causal,
        softmax_scale=128**-0.5,
    )


def test_dynamic_cudnn_prefers_dense_qkv_sm100_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    impl = _make_dynamic_impl(monkeypatch, capability=(10, 0))
    monkeypatch.setattr(fi_mod, "is_cuda_graph_capture_active", lambda: False)
    monkeypatch.setattr(torch.version, "hip", None)

    q4 = _FakeCudaTensor((1, 75600, 40, 128), torch.bfloat16, "cuda")
    q3 = _FakeCudaTensor((75600, 40, 128), torch.bfloat16, "cuda")

    # Fail-closed without forward context.
    assert not impl.prefers_dense_qkv(q4, q4, q4)
    assert not impl.prefers_dense_qkv(q3, q3, q3)

    # Activates on Wan2.2 4D and 3D shapes under lossless context on SM100.
    with set_forward_context(
        current_timestep=0, attn_metadata=None, quality="lossless"
    ):
        assert impl.prefers_dense_qkv(q4, q4, q4)
        assert impl.prefers_dense_qkv(q3, q3, q3)

        # Fail-closed on CPU tensor, bad ndim, ROCm, short KV, small heads, head_dim!=128, fp32.
        q_cpu = _FakeCudaTensor((1, 75600, 40, 128), torch.bfloat16, "cpu")
        assert not impl.prefers_dense_qkv(q_cpu, q_cpu, q_cpu)

        q2d = _FakeCudaTensor((75600, 5120), torch.bfloat16, "cuda")
        assert not impl.prefers_dense_qkv(q2d, q2d, q2d)

        k_short = _FakeCudaTensor((1, 512, 40, 128), torch.bfloat16, "cuda")
        assert not impl.prefers_dense_qkv(q4, k_short, k_short)

        q_h2 = _FakeCudaTensor((1, 75600, 2, 128), torch.bfloat16, "cuda")
        assert not impl.prefers_dense_qkv(q_h2, q_h2, q_h2)

        q_d64 = _FakeCudaTensor((1, 75600, 40, 64), torch.bfloat16, "cuda")
        assert not impl.prefers_dense_qkv(q_d64, q_d64, q_d64)

        q_fp32 = _FakeCudaTensor((1, 75600, 40, 128), torch.float32, "cuda")
        assert not impl.prefers_dense_qkv(q_fp32, q_fp32, q_fp32)

        with patch.object(torch.version, "hip", "6.2"):
            assert not impl.prefers_dense_qkv(q4, q4, q4)

        # Fail-closed during CUDA graph capture.
        with patch.object(fi_mod, "is_cuda_graph_capture_active", return_value=True):
            assert not impl.prefers_dense_qkv(q4, q4, q4)

    # Fail-closed under quality="exact".
    with set_forward_context(current_timestep=0, attn_metadata=None, quality="exact"):
        assert not impl.prefers_dense_qkv(q4, q4, q4)
        assert not impl.prefers_dense_qkv(q3, q3, q3)

    # Fail-closed on causal attention.
    causal_impl = _make_dynamic_impl(monkeypatch, capability=(10, 0), causal=True)
    with set_forward_context(
        current_timestep=0, attn_metadata=None, quality="lossless"
    ):
        assert not causal_impl.prefers_dense_qkv(q4, q4, q4)


@pytest.mark.parametrize("capability", [(9, 0), (10, 3), (12, 0)])
def test_dynamic_cudnn_prefers_dense_qkv_disabled_off_sm100(
    monkeypatch: pytest.MonkeyPatch, capability: tuple[int, int]
) -> None:
    impl = _make_dynamic_impl(monkeypatch, capability=capability)
    monkeypatch.setattr(fi_mod, "is_cuda_graph_capture_active", lambda: False)
    monkeypatch.setattr(torch.version, "hip", None)
    q4 = _FakeCudaTensor((1, 75600, 40, 128), torch.bfloat16, "cuda")
    with set_forward_context(
        current_timestep=0, attn_metadata=None, quality="lossless"
    ):
        assert not impl.prefers_dense_qkv(q4, q4, q4)


def test_flashinfer_cute_dsl_prefers_dense_qkv_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fi_mod, "is_cuda_graph_capture_active", lambda: False)
    monkeypatch.setattr(torch.version, "hip", None)
    impl = FlashInferCuteDSLImpl(
        num_heads=40, head_size=128, causal=False, softmax_scale=128**-0.5
    )

    q4 = _FakeCudaTensor((1, 75600, 40, 128), torch.bfloat16, "cuda")
    q3 = _FakeCudaTensor((75600, 40, 128), torch.bfloat16, "cuda")
    assert impl.prefers_dense_qkv(q4, q4, q4)
    assert impl.prefers_dense_qkv(q3, q3, q3)

    # Fail-closed on CPU, ROCm, short KV, small heads, BCG capture.
    q_cpu = _FakeCudaTensor((1, 75600, 40, 128), torch.bfloat16, "cpu")
    assert not impl.prefers_dense_qkv(q_cpu, q_cpu, q_cpu)

    with patch.object(torch.version, "hip", "6.2"):
        assert not impl.prefers_dense_qkv(q4, q4, q4)

    k_short = _FakeCudaTensor((1, 512, 40, 128), torch.bfloat16, "cuda")
    assert not impl.prefers_dense_qkv(q4, k_short, k_short)

    q_h2 = _FakeCudaTensor((1, 75600, 2, 128), torch.bfloat16, "cuda")
    assert not impl.prefers_dense_qkv(q_h2, q_h2, q_h2)

    with patch.object(fi_mod, "is_cuda_graph_capture_active", return_value=True):
        assert not impl.prefers_dense_qkv(q4, q4, q4)


def test_wan_block_norm_qk_dispatches_and_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify WanTransformerBlock._norm_qk routes strided QKV to the single-launch
    dense QKV kernel only when attn_impl.prefers_dense_qkv is True and sp_size==1."""
    block = object.__new__(wan_mod.WanTransformerBlock)
    torch.nn.Module.__init__(block)
    block.dim_head = 128
    block.use_offline_qk_rotation = False
    block.tp_rmsnorm = False
    block.norm_q = SimpleNamespace(
        weight=torch.ones(512, dtype=torch.bfloat16), variance_epsilon=1e-6
    )
    block.norm_k = SimpleNamespace(
        weight=torch.ones(512, dtype=torch.bfloat16), variance_epsilon=1e-6
    )

    attn = object.__new__(USPAttention)
    torch.nn.Module.__init__(attn)
    attn.skip_sequence_parallel = False
    prefers = {"val": True}
    attn.attn_impl = SimpleNamespace(prefers_dense_qkv=lambda q, k, v: prefers["val"])
    block.attn1 = attn

    calls: list[str] = []

    def fake_fused_qkv(q, k, v, wq, wk, cs, eps_q, eps_k, head_dim):
        calls.append("qkv")
        return q.contiguous() + 1, k.contiguous() + 2, v.contiguous() + 3

    def fake_inplace(x, w, cs, eps, head_dim):
        calls.append("inplace")
        return x

    monkeypatch.setattr(block, "_fuses_qk_norm_rope", lambda q, k, cs: True)
    monkeypatch.setattr(wan_mod, "get_sp_world_size", lambda: 1)
    monkeypatch.setattr(
        wan_mod,
        "can_use_fused_rmsnorm_interleaved_rope_qkv",
        lambda *a, **kw: True,
        raising=False,
    )
    monkeypatch.setattr(
        wan_mod, "fused_rmsnorm_interleaved_rope_qkv", fake_fused_qkv, raising=False
    )
    monkeypatch.setattr(
        wan_mod, "fused_rmsnorm_interleaved_rope_", fake_inplace, raising=False
    )

    qkv = torch.zeros(1, 16, 3 * 512, dtype=torch.bfloat16)
    q, k, v = qkv.split(512, dim=-1)
    cs = torch.zeros(16, 128, dtype=torch.float32)

    # 1. Strided packed QKV + prefers_dense_qkv=True + sp_size=1 -> single-launch QKV.
    qo, ko, vo, roped = block._norm_qk(q, k, v, local_heads=4, rope_cos_sin_cache=cs)
    assert roped is True
    assert calls == ["qkv"]
    assert qo.is_contiguous() and ko.is_contiguous() and vo.is_contiguous()
    assert qo.shape == (1, 16, 4, 128)
    assert torch.all(qo == 1) and torch.all(ko == 2) and torch.all(vo == 3)
    assert torch.all(qkv == 0)

    # 2. Already contiguous QKV -> falls back to in-place (no redundant copy).
    calls.clear()
    qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
    block._norm_qk(qc, kc, vc, local_heads=4, rope_cos_sin_cache=cs)
    assert calls == ["inplace", "inplace"]

    # 3. prefers_dense_qkv=False -> falls back to in-place.
    calls.clear()
    prefers["val"] = False
    block._norm_qk(q, k, v, local_heads=4, rope_cos_sin_cache=cs)
    assert calls == ["inplace", "inplace"]

    # 4. sp_size > 1 -> falls back to in-place.
    calls.clear()
    prefers["val"] = True
    monkeypatch.setattr(wan_mod, "get_sp_world_size", lambda: 2)
    block._norm_qk(q, k, v, local_heads=4, rope_cos_sin_cache=cs)
    assert calls == ["inplace", "inplace"]


def _has_sm90_plus_cuda() -> bool:
    return (
        torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability()[0] >= 9
    )


@pytest.mark.skipif(not _has_sm90_plus_cuda(), reason="Requires NVIDIA SM90+ CUDA GPU")
@pytest.mark.parametrize(
    "batch,seq_len,num_heads,head_dim,dtype,eps_q,eps_k",
    [
        (1, 75600, 40, 128, torch.bfloat16, 1e-6, 1e-6),
        (1, 17, 40, 128, torch.bfloat16, 1e-6, 1e-5),
        (2, 1024, 40, 128, torch.bfloat16, 1e-6, 1e-6),
        (2, 513, 12, 128, torch.float16, 1e-6, 2e-6),
    ],
)
def test_fused_rmsnorm_interleaved_rope_qkv_cuda_bitexact(
    batch: int,
    seq_len: int,
    num_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    eps_q: float,
    eps_k: float,
) -> None:
    from sglang.kernels.ops.diffusion import (
        can_use_fused_rmsnorm_interleaved_rope_qkv,
        fused_rmsnorm_interleaved_rope_,
        fused_rmsnorm_interleaved_rope_qkv,
    )

    torch.manual_seed(42)
    H = num_heads * head_dim
    qkv = torch.randn(batch, seq_len, 3 * H, dtype=dtype, device="cuda")
    qkv_ref = qkv.clone()
    qkv_snapshot = qkv.clone()
    wq = torch.randn(H, dtype=dtype, device="cuda")
    wk = torch.randn(H, dtype=dtype, device="cuda")
    cs = torch.randn(seq_len, head_dim, dtype=torch.float32, device="cuda")

    q_in, k_in, v_in = qkv.split(H, dim=-1)
    q2, k2, v2 = q_in.view(-1, H), k_in.view(-1, H), v_in.view(-1, H)
    assert can_use_fused_rmsnorm_interleaved_rope_qkv(q2, k2, v2, wq, wk, cs, head_dim)
    assert not can_use_fused_rmsnorm_interleaved_rope_qkv(
        q2[:0], k2[:0], v2[:0], wq, wk, cs, head_dim
    )
    assert not can_use_fused_rmsnorm_interleaved_rope_qkv(
        q2.cpu(), k2.cpu(), v2.cpu(), wq.cpu(), wk.cpu(), cs.cpu(), head_dim
    )

    qo, ko, vo = fused_rmsnorm_interleaved_rope_qkv(
        q2, k2, v2, wq, wk, cs, eps_q, eps_k, head_dim
    )
    # Inputs untouched and outputs contiguous.
    assert torch.equal(qkv, qkv_snapshot)
    assert qo.is_contiguous() and ko.is_contiguous() and vo.is_contiguous()
    assert qo.shape == (batch * seq_len, H)

    # Bit-exact parity against reference in-place Q/K + contiguous copy.
    qr, kr, vr = qkv_ref.split(H, dim=-1)
    fused_rmsnorm_interleaved_rope_(qr.view(-1, H), wq, cs, eps_q, head_dim)
    fused_rmsnorm_interleaved_rope_(kr.view(-1, H), wk, cs, eps_k, head_dim)
    assert torch.equal(qo, qr.view(-1, H).contiguous())
    assert torch.equal(ko, kr.view(-1, H).contiguous())
    assert torch.equal(vo, vr.view(-1, H).contiguous())


@pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability() == (10, 0)
    ),
    reason="Requires NVIDIA B200 SM100 GPU",
)
def test_sm100_wan_fused_qkv_flashinfer_fmha_bitexact() -> None:
    """End-to-end SM100 check: fused_rmsnorm_interleaved_rope_qkv feeds
    FlashInferCuteDSLImpl with zero copies and bit-identical attention output."""
    from sglang.kernels.ops.diffusion import (
        fused_rmsnorm_interleaved_rope_,
        fused_rmsnorm_interleaved_rope_qkv,
    )

    torch.manual_seed(7)
    seq_len, num_heads, head_dim = 2048, 40, 128
    H = num_heads * head_dim
    qkv = torch.randn(1, seq_len, 3 * H, dtype=torch.bfloat16, device="cuda")
    qkv_ref = qkv.clone()
    wq = torch.randn(H, dtype=torch.bfloat16, device="cuda")
    wk = torch.randn(H, dtype=torch.bfloat16, device="cuda")
    cs = torch.randn(seq_len, head_dim, dtype=torch.float32, device="cuda")

    impl = FlashInferCuteDSLImpl(
        num_heads=num_heads,
        head_size=head_dim,
        causal=False,
        softmax_scale=head_dim**-0.5,
    )

    # Reference path: in-place Q/K on strided qkv + FlashInfer internal copies.
    qr, kr, vr = qkv_ref.split(H, dim=-1)
    fused_rmsnorm_interleaved_rope_(qr.view(-1, H), wq, cs, 1e-6, head_dim)
    fused_rmsnorm_interleaved_rope_(kr.view(-1, H), wk, cs, 1e-6, head_dim)
    qr_4d, kr_4d, vr_4d = (t.unflatten(2, (num_heads, head_dim)) for t in (qr, kr, vr))
    assert impl.prefers_dense_qkv(qr_4d, kr_4d, vr_4d)
    ref_out = impl.forward(qr_4d, kr_4d, vr_4d)

    # Fast path: single-launch out-of-place Q/K/V -> contiguous Q/K/V -> FlashInfer.
    q_in, k_in, v_in = qkv.split(H, dim=-1)
    qo, ko, vo = fused_rmsnorm_interleaved_rope_qkv(
        q_in.view(-1, H),
        k_in.view(-1, H),
        v_in.view(-1, H),
        wq,
        wk,
        cs,
        1e-6,
        1e-6,
        head_dim,
    )
    qo_4d, ko_4d, vo_4d = (
        t.view(1, seq_len, num_heads, head_dim) for t in (qo, ko, vo)
    )
    assert qo_4d.is_contiguous() and ko_4d.is_contiguous() and vo_4d.is_contiguous()
    fast_out = impl.forward(qo_4d, ko_4d, vo_4d)
    assert torch.equal(fast_out, ref_out)
