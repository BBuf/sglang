# SPDX-License-Identifier: Apache-2.0
"""Vectorized 128-bit/256-bit CUDA JIT kernels for indexed RMSNorm + AdaLN modulation.

Eliminates the power-of-two padding and register spills of the Triton fallback on
non-power-of-two hidden dimensions (e.g. ``D = 5376``, where
``next_power_of_2(5376) = 8192`` wastes 34% of lanes), hoists streaming loads for
full HBM memory-level parallelism, and uses 256-bit ``ld/st.global.cs.v8.u32`` on
Blackwell (SM100+) when 32-byte aligned, while preserving exact residual-update
rounding and FP64-oracle lossless parity on the modulated output.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_MAX_CUDA_HIDDEN_DIM = 8192
_WARMED_MODULES: set[tuple[int, int, bool, bool]] = set()


def _select_launch_config(dim: int, vec_elems: int = 8) -> tuple[int, int]:
    """Choose ``(num_warps, vecs_per_thread)`` for 128-bit (8-bf16) or 256-bit (16-bf16) vectors."""
    num_vecs = dim // vec_elems
    if vec_elems == 16:
        # Target 2 vectors/thread (64B in flight per streaming tensor per thread)
        # with up to 8 warps per row so hoisted loads saturate HBM bandwidth.
        num_warps = min(8, max(1, math.ceil(num_vecs / 64)))
        vecs_per_thread = math.ceil(num_vecs / (num_warps * 32))
        return num_warps, vecs_per_thread
    if num_vecs % 32 == 0:
        total_warps = num_vecs // 32
        for w in range(8, 3, -1):
            if total_warps % w == 0:
                return w, total_warps // w
        if 1 <= total_warps <= 8:
            return total_warps, 1
    num_warps = min(8, max(1, math.ceil(num_vecs / 32)))
    vecs_per_thread = math.ceil(num_vecs / (num_warps * 32))
    return num_warps, vecs_per_thread


def _is_aligned(t: torch.Tensor, align_bytes: int) -> bool:
    return (t.data_ptr() & (align_bytes - 1)) == 0


def _is_compact_bf16_2d(t: torch.Tensor, dim: int, align_bytes: int = 16) -> bool:
    return (
        t.is_cuda
        and t.dim() == 2
        and t.dtype == torch.bfloat16
        and t.stride(1) == 1
        and t.stride(0) == dim
        and _is_aligned(t, align_bytes)
    )


def _select_vec_elems(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    *,
    gate: torch.Tensor | None = None,
    other: torch.Tensor | None = None,
    peer: torch.Tensor | None = None,
) -> int:
    dim = x.shape[1]
    if (
        (dim & 15) == 0
        and current_arch().is_sm_at_least(10)
        and (shift.stride(0) & 15) == 0
        and _is_aligned(x, 32)
        and _is_aligned(weight, 32)
        and _is_aligned(shift, 32)
        and _is_aligned(scale, 32)
        and (
            gate is None
            or (
                (gate.stride(0) & 15) == 0
                and _is_aligned(gate, 32)
                and other is not None
                and _is_aligned(other, 32)
                and (peer is None or _is_aligned(peer, 32))
            )
        )
    ):
        return 16
    return 8


def can_use_indexed_norm_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    *,
    gate: torch.Tensor | None = None,
    other: torch.Tensor | None = None,
    peer: torch.Tensor | None = None,
) -> bool:
    """Return True when the vectorized BF16 NVIDIA CUDA kernel can execute."""
    if (
        torch.compiler.is_compiling()
        or torch.version.hip is not None
        or current_arch().cuda is None
    ):
        return False
    if x.dim() != 2 or x.numel() == 0:
        return False
    dim = x.shape[1]
    if dim == 0 or (dim & 7) != 0 or dim > _MAX_CUDA_HIDDEN_DIM:
        return False
    if not _is_compact_bf16_2d(x, dim):
        return False
    has_gate = gate is not None or other is not None
    has_peer = peer is not None
    if not (
        weight.is_cuda
        and weight.device == x.device
        and weight.dtype == torch.bfloat16
        and weight.dim() == 1
        and weight.stride(0) == 1
        and weight.numel() == dim
        and _is_aligned(weight, 16)
    ):
        return False
    if not (
        shift.is_cuda
        and scale.is_cuda
        and shift.device == x.device
        and scale.device == x.device
        and shift.dtype == scale.dtype == torch.bfloat16
        and shift.dim() == scale.dim() == 2
        and shift.shape == scale.shape
        and shift.shape[1] == dim
        and shift.stride(1) == scale.stride(1) == 1
        and shift.stride(0) == scale.stride(0)
        and (shift.stride(0) & 7) == 0
        and _is_aligned(shift, 16)
        and _is_aligned(scale, 16)
    ):
        return False
    if not (
        indices.is_cuda
        and indices.device == x.device
        and indices.dim() == 1
        and indices.numel() == x.shape[0]
        and indices.dtype in (torch.int32, torch.int64)
    ):
        return False
    if has_gate:
        if gate is None or other is None:
            return False
        if not (
            other.shape == x.shape
            and other.device == x.device
            and _is_compact_bf16_2d(other, dim)
            and gate.is_cuda
            and gate.device == x.device
            and gate.dtype == torch.bfloat16
            and gate.dim() == 2
            and gate.shape[1] == dim
            and gate.stride(1) == 1
            and (gate.stride(0) & 7) == 0
            and _is_aligned(gate, 16)
        ):
            return False
        if peer is not None and not (
            peer.shape == x.shape
            and peer.device == x.device
            and _is_compact_bf16_2d(peer, dim)
        ):
            return False
    vec_elems = _select_vec_elems(
        x, weight, shift, scale, gate=gate, other=other, peer=peer
    )
    if (
        torch.cuda.is_current_stream_capturing()
        and (dim, vec_elems, has_gate, has_peer) not in _WARMED_MODULES
    ):
        return False
    return True


@cache_once
def _jit_indexed_norm_module(
    dim: int,
    vec_elems: int,
    has_gate: bool,
    has_peer: bool,
) -> Module:
    num_warps, vecs_per_thread = _select_launch_config(dim, vec_elems)
    args = make_cpp_args(dim, vec_elems, num_warps, vecs_per_thread, has_gate, has_peer)
    wrapper_name = "run_gated" if has_gate else "run_rmsnorm"
    mod = load_jit(
        "indexed_norm_scale_shift",
        *args,
        cuda_files=["diffusion/indexed_norm_scale_shift.cuh"],
        cuda_wrappers=[
            (wrapper_name, f"IndexedNormScaleShiftKernel<{args}>::{wrapper_name}")
        ],
    )
    _WARMED_MODULES.add((dim, vec_elems, has_gate, has_peer))
    return mod


@register_custom_op(
    op_name="rmsnorm_indexed_scale_shift_vec_cuda",
    out_shape="x",
)
def rmsnorm_indexed_scale_shift_vec_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    out = torch.empty_like(x)
    vec_elems = _select_vec_elems(x, weight, shift, scale)
    if vec_elems == 16 and not _is_aligned(out, 32):
        vec_elems = 8
    mod = _jit_indexed_norm_module(x.shape[1], vec_elems, False, False)
    mod.run_rmsnorm(out, x, weight, scale, shift, indices, float(eps))
    return out


@register_custom_op(
    op_name="indexed_gate_rmsnorm_scale_shift_vec_cuda",
    mutates_args=["x"],
    out_shape="x",
)
def indexed_gate_rmsnorm_scale_shift_vec_cuda(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    peer: torch.Tensor | None,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    out = torch.empty_like(x)
    has_peer = peer is not None
    vec_elems = _select_vec_elems(
        x, weight, shift, scale, gate=gate, other=other, peer=peer
    )
    if vec_elems == 16 and not _is_aligned(out, 32):
        vec_elems = 8
    mod = _jit_indexed_norm_module(x.shape[1], vec_elems, True, has_peer)
    mod.run_gated(
        out,
        x,
        other,
        other if peer is None else peer,
        gate,
        weight,
        scale,
        shift,
        indices,
        float(eps),
    )
    return out


__all__ = [
    "can_use_indexed_norm_cuda",
    "indexed_gate_rmsnorm_scale_shift_vec_cuda",
    "rmsnorm_indexed_scale_shift_vec_cuda",
]
