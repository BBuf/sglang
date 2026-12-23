from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.kernels.ops.diffusion.common.partial_sum import PartialSum
from sglang.kernels.ops.diffusion.norm import (
    indexed_norm_jit,
)
from sglang.kernels.ops.diffusion.norm.indexed_norm_jit import (
    _select_launch_config,
    can_use_indexed_norm_cuda,
)
from sglang.kernels.ops.diffusion.norm.rmsnorm_scale_shift_triton import (
    _indexed_gate_rmsnorm_scale_shift_cuda,
    _rmsnorm_indexed_scale_shift_cuda,
    indexed_gate_rmsnorm_scale_shift_,
    rmsnorm_indexed_scale_shift,
)


def _fp64_oracle_rmsnorm_mod(x, weight, scale, shift, indices, eps):
    x64 = x.double()
    w64 = weight.double()
    idx = indices.long()
    sc64 = scale[idx].double()
    sh64 = shift[idx].double()
    rstd64 = torch.rsqrt((x64 * x64).mean(dim=-1, keepdim=True) + float(eps))
    return (x64 * rstd64 * w64) * (1.0 + sc64) + sh64


@pytest.mark.parametrize(
    "dim,expected",
    [
        (5376, (7, 3)),
        (5120, (5, 4)),
        (4096, (8, 2)),
        (3072, (6, 2)),
        (2048, (8, 1)),
        (520, (3, 1)),
    ],
)
def test_select_launch_config(dim: int, expected: tuple[int, int]):
    num_warps, vecs = _select_launch_config(dim)
    assert (num_warps, vecs) == expected
    assert num_warps * 32 * vecs * 8 >= dim


def test_can_use_indexed_norm_cuda_rocm_and_guards():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    dev = torch.device("cuda")
    x = torch.randn(32, 5376, dtype=torch.bfloat16, device=dev)
    w = torch.randn(5376, dtype=torch.bfloat16, device=dev)
    mod = torch.randn(4, 6 * 5376, dtype=torch.bfloat16, device=dev)
    shift, scale, gate = mod.chunk(6, dim=-1)[:3]
    other = torch.randn_like(x)
    idx = torch.randint(0, 4, (32,), dtype=torch.int64, device=dev)

    assert can_use_indexed_norm_cuda(x, w, shift, scale, idx)
    assert can_use_indexed_norm_cuda(x, w, shift, scale, idx, gate=gate, other=other)

    # Non-NVIDIA (e.g. ROCm) must return False and never compile .cuh
    fake_arch = SimpleNamespace(cuda=None)
    with mock.patch.object(indexed_norm_jit, "current_arch", return_value=fake_arch):
        assert not can_use_indexed_norm_cuda(x, w, shift, scale, idx)

    # Unsupported dtype / dimension / unaligned slice
    assert not can_use_indexed_norm_cuda(
        x.half(), w.half(), shift.half(), scale.half(), idx
    )
    x_bad_d = torch.randn(16, 524, dtype=torch.bfloat16, device=dev)
    assert not can_use_indexed_norm_cuda(
        x_bad_d,
        torch.randn(524, dtype=torch.bfloat16, device=dev),
        torch.randn(4, 524, dtype=torch.bfloat16, device=dev),
        torch.randn(4, 524, dtype=torch.bfloat16, device=dev),
        torch.randint(0, 4, (16,), dtype=torch.int64, device=dev),
    )
    # Unaligned 16-byte pointer offset (+2 bytes) must safely reject
    buf = torch.randn(32, 5378, dtype=torch.bfloat16, device=dev)
    shift_unaligned = buf[:4, 1:5377]
    scale_unaligned = buf[:4, 1:5377]
    assert not can_use_indexed_norm_cuda(x, w, shift_unaligned, scale_unaligned, idx)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dim", [5376, 5120, 4096, 3072, 1024, 520])
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("strided_idx", [False, True])
def test_vectorized_cuda_fp64_oracle_and_bit_exact_residual(
    dim: int, idx_dtype: torch.dtype, strided_idx: bool
):
    dev = torch.device("cuda")
    torch.manual_seed(123 + dim)
    rows = 256 if dim != 5376 else 512
    x0 = torch.randn(rows, dim, dtype=torch.bfloat16, device=dev)
    other = torch.randn(rows, dim, dtype=torch.bfloat16, device=dev)
    w = torch.randn(dim, dtype=torch.bfloat16, device=dev)
    # Realistic chunk(6, dim=-1) strided views from AdaLN projection
    mod = torch.randn(6, 6 * dim, dtype=torch.bfloat16, device=dev)
    shift, scale, gate = mod.chunk(6, dim=-1)[:3]
    raw_idx = torch.randint(0, 6, (rows * 2,), dtype=idx_dtype, device=dev)
    idx = raw_idx[::2] if strided_idx else raw_idx[:rows]
    eps = 1e-6

    # 1. rmsnorm_indexed_scale_shift
    y_cuda = rmsnorm_indexed_scale_shift(x0, w, shift, scale, idx, eps)
    y_triton = _rmsnorm_indexed_scale_shift_cuda(x0, w, shift, scale, idx, eps)
    y64 = _fp64_oracle_rmsnorm_mod(x0, w, scale, shift, idx, eps)
    rms_cu = (y_cuda.double() - y64).pow(2).mean().sqrt().item()
    rms_tr = (y_triton.double() - y64).pow(2).mean().sqrt().item()
    max_cu = (y_cuda.double() - y64).abs().max().item()
    max_tr = (y_triton.double() - y64).abs().max().item()
    bias_cu = (y_cuda.double() - y64).mean().item()
    assert rms_cu <= max(rms_tr * 1.05, 1e-6)
    assert max_cu <= max(max_tr * 1.05, 1e-5)
    assert abs(bias_cu) < 5e-4

    # 2. indexed_gate_rmsnorm_scale_shift_
    x_cu = x0.clone()
    x_tr = x0.clone()
    yg_cuda = indexed_gate_rmsnorm_scale_shift_(
        x_cu, gate, other, w, shift, scale, idx, eps
    )
    yg_triton = _indexed_gate_rmsnorm_scale_shift_cuda(
        x_tr, gate, other, None, w, shift, scale, idx, eps
    )
    # Residual update MUST be 100% bit-exact
    assert torch.equal(x_cu, x_tr)
    yg64 = _fp64_oracle_rmsnorm_mod(x_tr, w, scale, shift, idx, eps)
    rms_g_cu = (yg_cuda.double() - yg64).pow(2).mean().sqrt().item()
    rms_g_tr = (yg_triton.double() - yg64).pow(2).mean().sqrt().item()
    max_g_cu = (yg_cuda.double() - yg64).abs().max().item()
    max_g_tr = (yg_triton.double() - yg64).abs().max().item()
    assert rms_g_cu <= max(rms_g_tr * 1.05, 1e-6)
    assert max_g_cu <= max(max_g_tr * 1.05, 1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_vectorized_cuda_partial_sum_bit_exact():
    dev = torch.device("cuda")
    torch.manual_seed(77)
    rows, dim = 256, 5376
    x0 = torch.randn(rows, dim, dtype=torch.bfloat16, device=dev)
    mine = torch.randn(rows, dim, dtype=torch.bfloat16, device=dev)
    theirs = torch.randn(rows, dim, dtype=torch.bfloat16, device=dev)
    reduced = mine + theirs
    w = torch.randn(dim, dtype=torch.bfloat16, device=dev)
    mod = torch.randn(4, 6 * dim, dtype=torch.bfloat16, device=dev)
    shift, scale, gate = mod.chunk(6, dim=-1)[:3]
    idx = torch.randint(0, 4, (rows,), dtype=torch.int64, device=dev)

    x_ref = x0.clone()
    y_ref = indexed_gate_rmsnorm_scale_shift_(
        x_ref, gate, reduced, w, shift, scale, idx, 1e-6
    )
    x_ps = x0.clone()
    y_ps = indexed_gate_rmsnorm_scale_shift_(
        x_ps, gate, PartialSum(mine, theirs), w, shift, scale, idx, 1e-6
    )
    assert torch.equal(x_ps, x_ref)
    assert torch.equal(y_ps, y_ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_vectorized_cuda_nan_inf_and_fallback():
    dev = torch.device("cuda")
    rows, dim = 16, 5376
    x = torch.randn(rows, dim, dtype=torch.bfloat16, device=dev)
    x[0, 3] = float("nan")
    x[1, 5] = float("inf")
    w = torch.ones(dim, dtype=torch.bfloat16, device=dev)
    shift = torch.zeros(2, dim, dtype=torch.bfloat16, device=dev)
    scale = torch.zeros(2, dim, dtype=torch.bfloat16, device=dev)
    idx = torch.zeros(rows, dtype=torch.int64, device=dev)

    y_cu = rmsnorm_indexed_scale_shift(x, w, shift, scale, idx, 1e-6)
    y_tr = _rmsnorm_indexed_scale_shift_cuda(x, w, shift, scale, idx, 1e-6)
    assert torch.isnan(y_cu[0]).all() == torch.isnan(y_tr[0]).all()
    assert torch.isnan(y_cu[1]).all() == torch.isnan(y_tr[1]).all()
    assert torch.isfinite(y_cu[2:]).all()

    # Non-multiple-of-8 falls back cleanly to Triton
    x_fb = torch.randn(8, 524, dtype=torch.bfloat16, device=dev)
    w_fb = torch.ones(524, dtype=torch.bfloat16, device=dev)
    sh_fb = torch.zeros(2, 524, dtype=torch.bfloat16, device=dev)
    sc_fb = torch.zeros(2, 524, dtype=torch.bfloat16, device=dev)
    idx_fb = torch.zeros(8, dtype=torch.int64, device=dev)
    y_fb = rmsnorm_indexed_scale_shift(x_fb, w_fb, sh_fb, sc_fb, idx_fb, 1e-6)
    assert y_fb.shape == x_fb.shape and torch.isfinite(y_fb).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_vectorized_cuda_graph_capture_and_replay():
    dev = torch.device("cuda")
    rows, dim = 128, 5376
    x = torch.randn(rows, dim, dtype=torch.bfloat16, device=dev)
    other = torch.randn(rows, dim, dtype=torch.bfloat16, device=dev)
    w = torch.randn(dim, dtype=torch.bfloat16, device=dev)
    mod = torch.randn(4, 6 * dim, dtype=torch.bfloat16, device=dev)
    shift, scale, gate = mod.chunk(6, dim=-1)[:3]
    idx = torch.randint(0, 4, (rows,), dtype=torch.int64, device=dev)

    # Warm up JIT modules before capture
    _ = rmsnorm_indexed_scale_shift(x, w, shift, scale, idx, 1e-6)
    _ = indexed_gate_rmsnorm_scale_shift_(
        x.clone(), gate, other, w, shift, scale, idx, 1e-6
    )
    torch.cuda.synchronize()

    x_cap = x.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y1 = rmsnorm_indexed_scale_shift(x_cap, w, shift, scale, idx, 1e-6)
        y2 = indexed_gate_rmsnorm_scale_shift_(
            x_cap, gate, other, w, shift, scale, idx, 1e-6
        )

    # Replay with brand new input values
    x_new = torch.randn_like(x)
    other_new = torch.randn_like(other)
    x_cap.copy_(x_new)
    other.copy_(other_new)
    g.replay()
    torch.cuda.synchronize()

    x_ref = x_new.clone()
    y1_ref = rmsnorm_indexed_scale_shift(x_ref, w, shift, scale, idx, 1e-6)
    y2_ref = indexed_gate_rmsnorm_scale_shift_(
        x_ref, gate, other_new, w, shift, scale, idx, 1e-6
    )
    assert torch.equal(y1, y1_ref)
    assert torch.equal(x_cap, x_ref)
    assert torch.equal(y2, y2_ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_minimax_h3_cross_block_mlp_gate_norm1_fusion_exact():
    """Verify cross-block MLP gated residual + next-block norm1 fusion on
    MiniMaxH3DiTBlock matches unfused execution bit-for-bit and honors gates."""
    from sglang.kernels.ops.diffusion import MINIMAX_H3_NORM_MODULATE
    from sglang.multimodal_gen.runtime.models.dits import minimax_h3
    from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import MiniMaxH3DiTBlock

    dev = torch.device("cuda")
    torch.manual_seed(99)
    rows, dim = 64, 5376

    def make_stub_block(layer_idx: int) -> MiniMaxH3DiTBlock:
        blk = MiniMaxH3DiTBlock.__new__(MiniMaxH3DiTBlock)
        torch.nn.Module.__init__(blk)
        blk.layer_index = layer_idx
        blk.preserve_input_for_cache_dit = False
        blk.norm1 = torch.nn.RMSNorm(dim, eps=1e-6, device=dev, dtype=torch.bfloat16)
        blk.norm2 = torch.nn.RMSNorm(dim, eps=1e-6, device=dev, dtype=torch.bfloat16)
        blk.norm1.weight.data.normal_()
        blk.norm2.weight.data.normal_()
        MINIMAX_H3_NORM_MODULATE.mark(blk)

        w_attn = torch.randn(dim, dim, dtype=torch.bfloat16, device=dev) * 0.01
        w_mlp = torch.randn(dim, dim, dtype=torch.bfloat16, device=dev) * 0.01

        class _StubAttn(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.qkv_proj = object()
                self.out_proj = object()
                self.hybrid = None

            def forward(self, h, **_kwargs):
                return (h @ w_attn).contiguous()

        class _StubMlp(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = object()
                self.fc2 = object()

            def forward(self, h):
                return (h @ w_mlp).contiguous()

        blk.attn = _StubAttn()
        blk.mlp = _StubMlp()
        blk.adaln_proj = None
        return blk

    block_list = torch.nn.ModuleList([make_stub_block(i) for i in range(3)])
    blocks = list(block_list)
    adaln_all = tuple(
        tuple(
            torch.randn(4, 6 * dim, dtype=torch.bfloat16, device=dev).chunk(6, dim=-1)
        )
        for _ in range(3)
    )
    x0 = torch.randn(rows, dim, dtype=torch.bfloat16, device=dev)
    idx = torch.randint(0, 4, (rows,), dtype=torch.int64, device=dev)
    common = dict(
        adaln_input=torch.empty(0, device=dev),
        combined_indices=idx,
        rope_cache=(torch.empty(0, device=dev), torch.empty(0, device=dev)),
        cu_seqlens=torch.empty(0, device=dev),
        cu_seqlens_host=None,
        max_seqlen=rows,
        block_adaln_params=adaln_all,
    )

    assert MINIMAX_H3_NORM_MODULATE.mount(block_list)
    # Reference: unfused block-by-block
    h_ref = x0.clone()
    for blk in blocks:
        h_ref = blk(h_ref, **common)

    # Fused cross-block chain
    call_counts = {"grss": 0, "rss": 0, "gate": 0}
    orig_grss = minimax_h3.indexed_gate_rmsnorm_scale_shift_
    orig_rss = minimax_h3.rmsnorm_indexed_scale_shift
    orig_gate = minimax_h3._modulate_gate

    def wrap_grss(*a, **kw):
        call_counts["grss"] += 1
        return orig_grss(*a, **kw)

    def wrap_rss(*a, **kw):
        call_counts["rss"] += 1
        return orig_rss(*a, **kw)

    def wrap_gate(*a, **kw):
        call_counts["gate"] += 1
        return orig_gate(*a, **kw)

    with (
        mock.patch.object(minimax_h3, "indexed_gate_rmsnorm_scale_shift_", wrap_grss),
        mock.patch.object(minimax_h3, "rmsnorm_indexed_scale_shift", wrap_rss),
        mock.patch.object(minimax_h3, "_modulate_gate", wrap_gate),
    ):
        h_fused = x0.clone()
        pending = None
        for i, blk in enumerate(blocks):
            defer = (
                i + 1 < len(blocks) and blocks[i + 1]._can_accept_deferred_gate_norm1()
            )
            out = blk(
                h_fused,
                **common,
                pending_mlp_gate=pending,
                defer_mlp_gate=defer,
            )
            if defer:
                h_fused, pending = out
            else:
                h_fused, pending = out, None

    assert torch.equal(h_fused, h_ref)
    # 3 blocks -> 1 initial rss (block 0), 5 fused grss (3 attn->mlp + 2 cross-block mlp->norm1), 1 final gate (block 2)
    assert call_counts == {"grss": 5, "rss": 1, "gate": 1}

    # Verify runtime fallback when deferred gate is FP32 (e.g., curve checkpoint)
    adaln_fp32 = tuple(tuple(t.float() for t in adaln_all[i]) for i in range(3))
    common_fp32 = dict(common, block_adaln_params=adaln_fp32)
    h_ref32 = x0.clone()
    for blk in blocks:
        h_ref32 = blk(h_ref32, **common_fp32)
    h_fb32 = x0.clone()
    pending = None
    for i, blk in enumerate(blocks):
        defer = i + 1 < len(blocks)
        out = blk(h_fb32, **common_fp32, pending_mlp_gate=pending, defer_mlp_gate=defer)
        if defer:
            h_fb32, pending = out
        else:
            h_fb32, pending = out, None
    assert torch.equal(h_fb32, h_ref32)

    # Verify quality="exact" (gate unmounted) declines cross-block deferral
    MINIMAX_H3_NORM_MODULATE.unmount(block_list)
    assert not blocks[1]._can_accept_deferred_gate_norm1()


@pytest.mark.parametrize(
    "dim,expected",
    [
        (5376, (6, 2)),
        (5120, (5, 2)),
        (4096, (4, 2)),
        (3072, (3, 2)),
        (2048, (2, 2)),
    ],
)
def test_select_launch_config_256b(dim: int, expected: tuple[int, int]):
    num_warps, vecs = _select_launch_config(dim, 16)
    assert (num_warps, vecs) == expected
    assert num_warps * 32 * vecs * 16 >= dim


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_vectorized_cuda_16b_aligned_fallback_and_compile_guard():
    dev = torch.device("cuda")
    rows, dim = 64, 5376
    x = torch.randn(rows, dim, dtype=torch.bfloat16, device=dev)
    other = torch.randn(rows, dim, dtype=torch.bfloat16, device=dev)
    w = torch.randn(dim, dtype=torch.bfloat16, device=dev)
    # Offset by 8 bf16 elements (16 bytes, NOT 32 bytes) to exercise 128-bit path on SM100+
    buf = torch.randn(4, dim + 16, dtype=torch.bfloat16, device=dev)
    shift_16b = buf[:, 8 : 8 + dim]
    scale_16b = buf[:, 8 : 8 + dim]
    gate_16b = buf[:, 8 : 8 + dim]
    idx = torch.randint(0, 4, (rows,), dtype=torch.int64, device=dev)

    assert (shift_16b.data_ptr() & 15) == 0
    assert (shift_16b.data_ptr() & 31) != 0
    assert can_use_indexed_norm_cuda(
        x, w, shift_16b, scale_16b, idx, gate=gate_16b, other=other
    )
    assert (
        indexed_norm_jit._select_vec_elems(
            x, w, shift_16b, scale_16b, gate=gate_16b, other=other
        )
        == 8
    )

    x_cu = x.clone()
    x_tr = x.clone()
    y_cu = indexed_gate_rmsnorm_scale_shift_(
        x_cu, gate_16b, other, w, shift_16b, scale_16b, idx, 1e-6
    )
    y_tr = _indexed_gate_rmsnorm_scale_shift_cuda(
        x_tr, gate_16b, other, None, w, shift_16b, scale_16b, idx, 1e-6
    )
    assert torch.equal(x_cu, x_tr)
    assert torch.allclose(y_cu.float(), y_tr.float(), atol=1e-2, rtol=1e-2)

    # torch.compiler.is_compiling() must decline safely without touching data_ptr()
    with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
        assert not can_use_indexed_norm_cuda(x, w, shift_16b, scale_16b, idx)
