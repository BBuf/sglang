# SPDX-License-Identifier: Apache-2.0
"""Single-launch fused Q/K RMSNorm + interleaved RoPE with dense V copy.

For packed QKV projections (``qkv.split(H, dim=-1)``) feeding attention kernels
that require contiguous NHD inputs (such as SM100 FlashInfer CuTe-DSL FMHA),
the in-place ``fused_rmsnorm_interleaved_rope_`` path writes normalized Q and K
back into strided ``qkv`` and then launches three separate dense copies for Q,
K, and V.

This module fuses all three into a single CTA pass per row tile: Q and K reuse
one ``cos_sin_cache`` load and the exact ``RMSNormInterleavedRope`` reduction
and rotation arithmetic (bit-identical to ``fused_rmsnorm_interleaved_rope_``),
and V is copied directly into a contiguous output buffer in the same launch.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int64
from flashinfer.norm.utils import (
    COPY_BITS,
    predicate_k,
    row_reduce_sum_multirow,
)

from sglang.kernels.ops.diffusion.rope.rmsnorm_interleaved_rope_cutedsl import (
    _TORCH_TO_CUTE,
    _threads_per_row,
    can_use_fused_rmsnorm_interleaved_rope,
)

_COMPILE_CACHE: dict[tuple[torch.dtype, int, int], object] = {}


class RMSNormInterleavedRopeQKV:
    """Single-launch out-of-place Q/K RMSNorm+interleaved-RoPE + dense V copy."""

    def __init__(self, dtype: cutlass.Numeric, H: int, head_dim: int):
        self.dtype = dtype
        self.H = H
        self.head_dim = head_dim
        elem_bytes = dtype.width // 8
        self.vec_size = min(H & (-H), COPY_BITS // 8 // elem_bytes)
        self.copy_bits = self.vec_size * dtype.width
        self.threads_per_row = _threads_per_row(H)
        self.num_threads = 128 if H <= 16384 else 256
        self.rows_per_block = self.num_threads // self.threads_per_row
        self.warps_per_row = max(self.threads_per_row // 32, 1)
        self.num_vec_blocks = max(
            1,
            (H // self.vec_size + self.threads_per_row - 1) // self.threads_per_row,
        )
        self.cols_per_tile = self.vec_size * self.num_vec_blocks * self.threads_per_row
        tile_bytes = self.rows_per_block * self.cols_per_tile * elem_bytes
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        self.use_async_copy = tile_bytes <= props.shared_memory_per_block_optin // 2

    def _smem_size_in_bytes(self) -> int:
        tile_bytes = (
            self.rows_per_block * self.cols_per_tile * (self.dtype.width // 8)
            if self.use_async_copy
            else 0
        )
        return tile_bytes + self.rows_per_block * self.warps_per_row * 4

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mWQ: cute.Tensor,
        mWK: cute.Tensor,
        mQO: cute.Tensor,
        mKO: cute.Tensor,
        mVO: cute.Tensor,
        mCS: cute.Tensor,
        M: Int64,
        seq_len: Int64,
        eps_q: Float32,
        eps_k: Float32,
        stream: cuda.CUstream,
    ):
        tv_shape = (
            (self.threads_per_row, self.rows_per_block),
            (self.vec_size, self.num_vec_blocks),
        )
        tv_stride = (
            (self.vec_size * self.rows_per_block, 1),
            (
                self.rows_per_block,
                self.rows_per_block * self.vec_size * self.threads_per_row,
            ),
        )
        tv_layout = cute.make_layout(tv_shape, stride=tv_stride)
        tiler_mn = (self.rows_per_block, self.cols_per_tile)
        self.kernel(
            mQ,
            mK,
            mV,
            mWQ,
            mWK,
            mQO,
            mKO,
            mVO,
            mCS,
            M,
            seq_len,
            eps_q,
            eps_k,
            tv_layout,
            tiler_mn,
        ).launch(
            grid=[cute.ceil_div(M, self.rows_per_block), 1, 1],
            block=[self.num_threads, 1, 1],
            smem=self._smem_size_in_bytes(),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mWQ: cute.Tensor,
        mWK: cute.Tensor,
        mQO: cute.Tensor,
        mKO: cute.Tensor,
        mVO: cute.Tensor,
        mCS: cute.Tensor,
        M: Int64,
        seq_len: Int64,
        eps_q: Float32,
        eps_k: Float32,
        tv_layout: cute.Layout,
        tiler_mn: cute.Shape,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        H = self.H
        threads_per_row = tv_layout.shape[0][0]
        rows_per_block = tiler_mn[0]
        warps_per_row = max(threads_per_row // 32, 1)
        half = self.head_dim // 2
        pairs = self.vec_size // 2

        smem = cutlass.utils.SmemAllocator()
        if cutlass.const_expr(self.use_async_copy):
            sX = smem.allocate_tensor(
                mQ.element_type,
                cute.make_ordered_layout(tiler_mn, order=(1, 0)),
                byte_alignment=16,
            )
        reduction_buffer = smem.allocate_tensor(
            Float32,
            cute.make_layout((rows_per_block, warps_per_row)),
            byte_alignment=4,
        )

        copy_atom_sync = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            mQ.element_type,
            num_bits_per_copy=self.copy_bits,
        )
        copy_atom_store = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            mQO.element_type,
            num_bits_per_copy=self.copy_bits,
        )
        tiled_copy_sync = cute.make_tiled_copy(copy_atom_sync, tv_layout, tiler_mn)
        tiled_copy_store = cute.make_tiled_copy(copy_atom_store, tv_layout, tiler_mn)
        if cutlass.const_expr(self.use_async_copy):
            copy_atom_async = cute.make_copy_atom(
                cute.nvgpu.cpasync.CopyG2SOp(),
                mQ.element_type,
                num_bits_per_copy=self.copy_bits,
            )
            tiled_copy_load = cute.make_tiled_copy(copy_atom_async, tv_layout, tiler_mn)
        else:
            tiled_copy_load = tiled_copy_sync

        thr_copy_X = tiled_copy_load.get_slice(tidx)
        thr_copy_S = tiled_copy_sync.get_slice(tidx)
        thr_copy_O = tiled_copy_store.get_slice(tidx)

        idX = cute.make_identity_tensor(mQ.shape)
        cX = cute.local_tile(idX, tiler_mn, (bidx, 0))
        tXcX = thr_copy_X.partition_S(cX)
        tXpX = predicate_k(tXcX, limit=H)
        tWpW = predicate_k(thr_copy_S.partition_S(cX), limit=H)
        row_coord = tXcX[(0, 0), 0, 0]
        row_in_bounds = row_coord[0] < M

        if cutlass.const_expr(self.use_async_copy):
            tXsX = thr_copy_X.partition_D(sX)

        gQ = cute.local_tile(mQ, tiler_mn, (bidx, 0))
        gK = cute.local_tile(mK, tiler_mn, (bidx, 0))
        gV = cute.local_tile(mV, tiler_mn, (bidx, 0))
        gQO = cute.local_tile(mQO, tiler_mn, (bidx, 0))
        gKO = cute.local_tile(mKO, tiler_mn, (bidx, 0))
        gVO = cute.local_tile(mVO, tiler_mn, (bidx, 0))

        mWQ_2d = cute.make_tensor(
            mWQ.iterator,
            cute.prepend(mWQ.layout, cute.make_layout((tiler_mn[0],), stride=(0,))),
        )
        mWK_2d = cute.make_tensor(
            mWK.iterator,
            cute.prepend(mWK.layout, cute.make_layout((tiler_mn[0],), stride=(0,))),
        )
        gWQ = cute.local_tile(mWQ_2d, tiler_mn, (0, 0))
        gWK = cute.local_tile(mWK_2d, tiler_mn, (0, 0))

        tXgQ = thr_copy_X.partition_S(gQ)
        tXgK = thr_copy_X.partition_S(gK)
        tVgV = thr_copy_S.partition_S(gV)
        tXrX = cute.make_fragment_like(tXgQ)
        tWgQ = thr_copy_S.partition_S(gWQ)
        tWgK = thr_copy_S.partition_S(gWK)
        tWrW = cute.make_fragment_like(tWgQ)
        tXrW = thr_copy_X.retile(tWrW)
        tXgQO = thr_copy_O.partition_D(gQO)
        tXgKO = thr_copy_O.partition_D(gKO)
        tVgO = thr_copy_O.partition_D(gVO)
        tXrO = cute.make_fragment_like(tXgQO)

        # Pass 1: Q (overlap async load of Q with wQ and shared cos/sin load).
        if cutlass.const_expr(self.use_async_copy):
            if row_in_bounds:
                cute.copy(copy_atom_async, tXgQ, tXsX, pred=tXpX)
            cute.arch.cp_async_commit_group()
            cute.copy(copy_atom_sync, tWgQ, tWrW, pred=tWpW)
        else:
            tXrX.store(cute.zeros_like(tXrX, dtype=mQ.element_type))
            if row_in_bounds:
                cute.copy(copy_atom_sync, tXgQ, tXrX, pred=tXpX)
            cute.copy(copy_atom_sync, tWgQ, tWrW, pred=tWpW)

        pair0 = (tXcX[(0, 0), 0, 0][1] % self.head_dim) // 2
        tCS = cute.make_rmem_tensor(cute.make_layout((self.vec_size,)), Float32)
        tCS.fill(0.0)
        if row_in_bounds:
            pos = Int64(row_coord[0]) % seq_len
            gC = cute.local_tile(mCS, (1, pairs), (pos, pair0 // pairs))
            gS = cute.local_tile(mCS, (1, pairs), (pos, (half + pair0) // pairs))
            tC = cute.make_rmem_tensor(cute.make_layout((1, pairs)), Float32)
            tS = cute.make_rmem_tensor(cute.make_layout((1, pairs)), Float32)
            cute.autovec_copy(gC, tC)
            cute.autovec_copy(gS, tS)
            for i in cutlass.range_constexpr(pairs):
                tCS[i] = tC[0, i]
                tCS[pairs + i] = tS[0, i]

        if cutlass.const_expr(self.use_async_copy):
            cute.arch.cp_async_wait_group(0)
            cute.autovec_copy(tXsX, tXrX)

        x = tXrX.load().to(Float32)
        sum_sq = row_reduce_sum_multirow(
            x * x, threads_per_row, reduction_buffer, None, 1
        )
        rstd = cute.math.rsqrt(sum_sq / Float32(H) + eps_q, fastmath=True)
        cute.arch.barrier()
        if cutlass.const_expr(self.use_async_copy):
            cute.autovec_copy(tXsX, tXrX)
            x = tXrX.load().to(Float32)
        w = tXrW.load().to(Float32)
        tXrO.store((x * rstd * (w + Float32(0.0))).to(mQO.element_type))
        for blk in cutlass.range_constexpr(self.num_vec_blocks):
            for v in cutlass.range_constexpr(0, self.vec_size, 2):
                a = tXrO[(v, blk), 0, 0].to(Float32)
                b = tXrO[(v + 1, blk), 0, 0].to(Float32)
                c = tCS[v // 2]
                s = tCS[pairs + v // 2]
                tXrO[(v, blk), 0, 0] = (a * c + (-b) * s).to(mQO.element_type)
                tXrO[(v + 1, blk), 0, 0] = (b * c + a * s).to(mQO.element_type)
        if row_in_bounds:
            cute.copy(copy_atom_store, tXrO, tXgQO, pred=tXpX)

        # Pass 2: K (reuse sX, reduction_buffer, and cached cos/sin in tCS).
        cute.arch.barrier()
        if cutlass.const_expr(self.use_async_copy):
            if row_in_bounds:
                cute.copy(copy_atom_async, tXgK, tXsX, pred=tXpX)
            cute.arch.cp_async_commit_group()
            cute.copy(copy_atom_sync, tWgK, tWrW, pred=tWpW)
            cute.arch.cp_async_wait_group(0)
            cute.autovec_copy(tXsX, tXrX)
        else:
            tXrX.store(cute.zeros_like(tXrX, dtype=mK.element_type))
            if row_in_bounds:
                cute.copy(copy_atom_sync, tXgK, tXrX, pred=tXpX)
            cute.copy(copy_atom_sync, tWgK, tWrW, pred=tWpW)

        x = tXrX.load().to(Float32)
        sum_sq = row_reduce_sum_multirow(
            x * x, threads_per_row, reduction_buffer, None, 1
        )
        rstd = cute.math.rsqrt(sum_sq / Float32(H) + eps_k, fastmath=True)
        cute.arch.barrier()
        if cutlass.const_expr(self.use_async_copy):
            cute.autovec_copy(tXsX, tXrX)
            x = tXrX.load().to(Float32)
        w = tXrW.load().to(Float32)
        tXrO.store((x * rstd * (w + Float32(0.0))).to(mKO.element_type))
        for blk in cutlass.range_constexpr(self.num_vec_blocks):
            for v in cutlass.range_constexpr(0, self.vec_size, 2):
                a = tXrO[(v, blk), 0, 0].to(Float32)
                b = tXrO[(v + 1, blk), 0, 0].to(Float32)
                c = tCS[v // 2]
                s = tCS[pairs + v // 2]
                tXrO[(v, blk), 0, 0] = (a * c + (-b) * s).to(mKO.element_type)
                tXrO[(v + 1, blk), 0, 0] = (b * c + a * s).to(mKO.element_type)
        if row_in_bounds:
            cute.copy(copy_atom_store, tXrO, tXgKO, pred=tXpX)

        # Pass 3: V dense copy.
        if row_in_bounds:
            cute.copy(copy_atom_sync, tVgV, tXrO, pred=tXpX)
            cute.copy(copy_atom_store, tXrO, tVgO, pred=tXpX)


def can_use_fused_rmsnorm_interleaved_rope_qkv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    head_dim: int,
) -> bool:
    """Whether ``fused_rmsnorm_interleaved_rope_qkv`` accepts 2D ``[M, H]`` Q, K, V."""
    return (
        q.dim() == 2
        and q.shape[0] > 0
        and q.shape == k.shape
        and q.shape == v.shape
        and q.dtype == k.dtype
        and q.dtype == v.dtype
        and q.device == k.device
        and q.device == v.device
        and can_use_fused_rmsnorm_interleaved_rope(q, q_weight, cos_sin_cache, head_dim)
        and can_use_fused_rmsnorm_interleaved_rope(k, k_weight, cos_sin_cache, head_dim)
        and v.is_cuda
        and v.stride(-1) == 1
        and v.stride(0) % 8 == 0
        and v.data_ptr() % 16 == 0
    )


def _get_compiled(dtype: torch.dtype, H: int, head_dim: int):
    key = (dtype, H, head_dim)
    compiled = _COMPILE_CACHE.get(key)
    if compiled is None:
        cute_dtype = _TORCH_TO_CUTE[dtype]
        sym_m = cute.sym_int(64)

        def _fake_2d():
            return cute.runtime.make_fake_tensor(
                cute_dtype,
                (sym_m, H),
                (cute.sym_int64(divisibility=8), 1),
                assumed_align=16,
            )

        w_fake = cute.runtime.make_fake_compact_tensor(
            cute_dtype, (H,), assumed_align=16
        )
        cs_fake = cute.runtime.make_fake_compact_tensor(
            Float32,
            (cute.sym_int(64), head_dim),
            stride_order=(1, 0),
            assumed_align=16,
        )
        compiled = _COMPILE_CACHE[key] = cute.compile(
            RMSNormInterleavedRopeQKV(cute_dtype, H, head_dim),
            _fake_2d(),
            _fake_2d(),
            _fake_2d(),
            w_fake,
            w_fake,
            _fake_2d(),
            _fake_2d(),
            _fake_2d(),
            cs_fake,
            Int64(1),
            Int64(1),
            Float32(1e-6),
            Float32(1e-6),
            cuda.CUstream(cuda.CUstream_flags.CU_STREAM_DEFAULT),
            options="--enable-tvm-ffi",
        )
    return compiled


def fused_rmsnorm_interleaved_rope_qkv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    eps_q: float,
    eps_k: float,
    head_dim: int,
    *,
    out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Out-of-place Q/K RMSNorm + interleaved RoPE and dense V copy in one launch.

    Reads 2D ``[M, H]`` strided or contiguous ``q``, ``k``, ``v`` without
    mutating them and returns contiguous ``(q_out, k_out, v_out)`` of shape
    ``[M, H]``. Output bits match ``fused_rmsnorm_interleaved_rope_`` on Q/K
    and an exact copy on V.
    """
    M, H = q.shape
    if out is None:
        buf = torch.empty((3, M, H), dtype=q.dtype, device=q.device)
        q_out, k_out, v_out = buf.unbind(0)
    else:
        q_out, k_out, v_out = out
        for dst in (q_out, k_out, v_out):
            if (
                dst.shape != (M, H)
                or dst.dtype != q.dtype
                or dst.device != q.device
                or dst.stride(-1) != 1
                or dst.stride(0) % 8 != 0
                or dst.data_ptr() % 16 != 0
            ):
                raise ValueError(
                    "fused_rmsnorm_interleaved_rope_qkv out tensors must be 16-byte "
                    f"aligned [M, H] with stride(0) % 8 == 0, got shape={dst.shape}, "
                    f"stride={dst.stride()}, dtype={dst.dtype}, device={dst.device}"
                )
    compiled = _get_compiled(q.dtype, H, head_dim)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled(
        q,
        k,
        v,
        q_weight,
        k_weight,
        q_out,
        k_out,
        v_out,
        cos_sin_cache,
        M,
        cos_sin_cache.shape[0],
        eps_q,
        eps_k,
        stream,
    )
    return q_out, k_out, v_out
