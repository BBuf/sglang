# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.diffusion import residual_gate_add
from sglang.kernels.ops.diffusion.norm.flux2_gated_resnorm_jit import (
    can_defer_flux2_gated_residual,
    can_use_flux2_gated_resnorm,
    flux2_gated_resnorm_raw,
    try_anima_gated_resnorm,
)
from sglang.multimodal_gen.runtime.models.dits.flux_2 import (
    _defer_gated_residual,
    _flux2_gated_resnorm,
)

requires_sm100_cuda = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or not current_arch().is_sm_at_least(10),
    reason="Requires NVIDIA SM100+ CUDA GPU",
)


def _reference_gated_resnorm(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    norm = nn.LayerNorm(residual.shape[-1], elementwise_affine=False, eps=eps).to(
        residual.device
    )
    ref_residual = residual_gate_add(residual, update, gate)
    ref_out = norm(ref_residual) * (1 + scale) + shift
    return ref_out, ref_residual


@requires_sm100_cuda
@pytest.mark.parametrize("hidden", [3072, 4096, 6144])
@pytest.mark.parametrize("seq_len", [1, 77, 512, 4096])
def test_flux2_gated_resnorm_bit_exact(hidden: int, seq_len: int) -> None:
    torch.manual_seed(hidden + seq_len)
    device = torch.device("cuda")
    residual = torch.randn(1, seq_len, hidden, device=device, dtype=torch.bfloat16)
    update = torch.randn(1, seq_len, hidden, device=device, dtype=torch.bfloat16)
    # Chunked modulation buffer mimics Flux2Modulation output views.
    mod = torch.randn(1, 1, hidden * 3, device=device, dtype=torch.bfloat16)
    shift, scale, gate = torch.chunk(mod, 3, dim=-1)
    eps = 1e-6

    assert can_defer_flux2_gated_residual(residual, update, gate)
    assert can_use_flux2_gated_resnorm(residual, update, gate, scale, shift)

    out, res_out = flux2_gated_resnorm_raw(residual, update, gate, scale, shift, eps)
    ref_out, ref_res = _reference_gated_resnorm(
        residual, update, gate, scale, shift, eps
    )

    assert torch.equal(res_out.view(torch.int16), ref_res.view(torch.int16))
    assert torch.equal(out.view(torch.int16), ref_out.view(torch.int16))


@requires_sm100_cuda
def test_flux2_gated_resnorm_special_values_bit_exact() -> None:
    device = torch.device("cuda")
    hidden = 3072
    residual = torch.zeros(1, 6, hidden, device=device, dtype=torch.bfloat16)
    update = torch.zeros(1, 6, hidden, device=device, dtype=torch.bfloat16)
    # Row 0: all zeros; Row 1: large magnitude; Row 2: tiny subnormal-scale;
    # Row 3: alternating +/-; Row 4: NaN; Row 5: Inf.
    residual[0, 1] = 1e3
    update[0, 1] = -5e2
    residual[0, 2] = 1e-5
    update[0, 2] = 1e-5
    residual[0, 3, ::2] = 3.5
    residual[0, 3, 1::2] = -3.5
    residual[0, 4, 0] = float("nan")
    residual[0, 5, 0] = float("inf")

    gate = torch.full((1, 1, hidden), 0.75, device=device, dtype=torch.bfloat16)
    scale = torch.full((1, 1, hidden), 0.25, device=device, dtype=torch.bfloat16)
    shift = torch.full((1, 1, hidden), -0.5, device=device, dtype=torch.bfloat16)
    eps = 1e-6

    out, res_out = flux2_gated_resnorm_raw(residual, update, gate, scale, shift, eps)
    ref_out, ref_res = _reference_gated_resnorm(
        residual, update, gate, scale, shift, eps
    )

    # Rows 0-3 must match bit-for-bit; rows 4-5 must preserve NaN/Inf positions.
    assert torch.equal(
        res_out[:, :4].view(torch.int16), ref_res[:, :4].view(torch.int16)
    )
    assert torch.equal(out[:, :4].view(torch.int16), ref_out[:, :4].view(torch.int16))
    assert torch.equal(torch.isnan(res_out[:, 4:]), torch.isnan(ref_res[:, 4:]))
    assert torch.equal(torch.isinf(res_out[:, 4:]), torch.isinf(ref_res[:, 4:]))
    assert torch.equal(torch.isnan(out[:, 4:]), torch.isnan(ref_out[:, 4:]))


@requires_sm100_cuda
def test_anima_gated_resnorm_still_bit_exact() -> None:
    torch.manual_seed(2048)
    device = torch.device("cuda")
    hidden = 2048
    residual = torch.randn(1, 256, hidden, device=device, dtype=torch.bfloat16)
    update = torch.randn(1, 256, hidden, device=device, dtype=torch.bfloat16)
    gate = torch.randn(1, 1, hidden, device=device, dtype=torch.bfloat16)
    scale = torch.randn(1, 1, hidden, device=device, dtype=torch.bfloat16)
    shift = torch.randn(1, 1, hidden, device=device, dtype=torch.bfloat16)
    eps = 1e-6

    pair = try_anima_gated_resnorm(residual, update, gate, scale, shift, eps)
    assert pair is not None
    out, res_out = pair
    ref_out, ref_res = _reference_gated_resnorm(
        residual, update, gate, scale, shift, eps
    )
    assert torch.equal(res_out.view(torch.int16), ref_res.view(torch.int16))
    assert torch.equal(out.view(torch.int16), ref_out.view(torch.int16))


@requires_sm100_cuda
def test_flux2_gated_resnorm_guards_and_fallback() -> None:
    device = torch.device("cuda")
    # Unsupported hidden width falls back cleanly.
    for bad_hidden in (1536, 2048, 5120):
        res = torch.randn(1, 32, bad_hidden, device=device, dtype=torch.bfloat16)
        upd = torch.randn_like(res)
        g = torch.randn(1, 1, bad_hidden, device=device, dtype=torch.bfloat16)
        s = torch.randn_like(g)
        sh = torch.randn_like(g)
        assert not can_defer_flux2_gated_residual(res, upd, g)
        assert not can_use_flux2_gated_resnorm(res, upd, g, s, sh)

    # Batch > 1 and FP16/FP32 fall back cleanly.
    res_b2 = torch.randn(2, 32, 3072, device=device, dtype=torch.bfloat16)
    g_b2 = torch.randn(2, 1, 3072, device=device, dtype=torch.bfloat16)
    assert not can_defer_flux2_gated_residual(res_b2, res_b2, g_b2)

    res_fp16 = torch.randn(1, 32, 3072, device=device, dtype=torch.float16)
    g_fp16 = torch.randn(1, 1, 3072, device=device, dtype=torch.float16)
    assert not can_defer_flux2_gated_residual(res_fp16, res_fp16, g_fp16)

    # Non-contiguous residual falls back cleanly.
    res_nc = torch.randn(1, 64, 3072, device=device, dtype=torch.bfloat16)[:, ::2, :]
    g_ok = torch.randn(1, 1, 3072, device=device, dtype=torch.bfloat16)
    assert not can_defer_flux2_gated_residual(res_nc, res_nc.contiguous(), g_ok)


@requires_sm100_cuda
def test_flux2_klein_model_helpers_activate_and_match_eager() -> None:
    torch.manual_seed(3072)
    device = torch.device("cuda")
    hidden = 3072
    norm = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6).to(device)
    residual = torch.randn(1, 1024, hidden, device=device, dtype=torch.bfloat16)
    update = torch.randn(1, 1024, hidden, device=device, dtype=torch.bfloat16)
    mod = torch.randn(1, 1, hidden * 3, device=device, dtype=torch.bfloat16)
    shift, scale, gate = torch.chunk(mod, 3, dim=-1)

    # Defer must return a pending tuple for FLUX.2-klein-4B (D=3072).
    deferred = _defer_gated_residual(residual, update, gate)
    assert isinstance(deferred, tuple) and len(deferred) == 3

    out, res_out = _flux2_gated_resnorm(norm, residual, update, gate, scale, shift)
    ref_out, ref_res = _reference_gated_resnorm(
        residual, update, gate, scale, shift, 1e-6
    )
    assert torch.equal(res_out.view(torch.int16), ref_res.view(torch.int16))
    assert torch.equal(out.view(torch.int16), ref_out.view(torch.int16))


@requires_sm100_cuda
def test_flux2_gated_resnorm_cuda_graph_capture_and_replay() -> None:
    torch.manual_seed(4096)
    device = torch.device("cuda")
    hidden = 3072
    residual = torch.randn(1, 256, hidden, device=device, dtype=torch.bfloat16)
    update = torch.randn(1, 256, hidden, device=device, dtype=torch.bfloat16)
    mod = torch.randn(1, 1, hidden * 3, device=device, dtype=torch.bfloat16)
    shift, scale, gate = torch.chunk(mod, 3, dim=-1)
    eps = 1e-6

    # Warmup JIT outside capture.
    flux2_gated_resnorm_raw(residual, update, gate, scale, shift, eps)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_g, res_g = flux2_gated_resnorm_raw(
            residual, update, gate, scale, shift, eps
        )
    graph.replay()
    torch.cuda.synchronize()

    ref_out, ref_res = _reference_gated_resnorm(
        residual, update, gate, scale, shift, eps
    )
    assert torch.equal(res_g.view(torch.int16), ref_res.view(torch.int16))
    assert torch.equal(out_g.view(torch.int16), ref_out.view(torch.int16))
