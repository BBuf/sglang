#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>

#include <cstdint>
#include <cuda_bf16.h>
#include <type_traits>

namespace sglang {

struct IndexedNormScaleShiftParams {
  void* __restrict__ y_ptr;
  void* __restrict__ x_ptr;
  const void* __restrict__ other_ptr;
  const void* __restrict__ peer_ptr;
  const void* __restrict__ gate_ptr;
  const void* __restrict__ w_ptr;
  const void* __restrict__ scale_ptr;
  const void* __restrict__ shift_ptr;
  const void* __restrict__ idx_ptr;
  int64_t gate_row_stride_elems;
  int64_t mod_row_stride_elems;
  int64_t idx_stride_elems;
  uint32_t num_rows;
  float eps;
};

struct alignas(32) u32x8 {
  uint32_t v[8];
};

template <int kVecElems>
struct IndexedNormVecTraits;

template <>
struct IndexedNormVecTraits<8> {
  using VecT = uint4;
  static constexpr int kBf16Pairs = 4;

  static __device__ __forceinline__ VecT load_stream(const VecT* ptr) {
    return __ldcs(ptr);
  }

  static __device__ __forceinline__ VecT load_const(const VecT* ptr) {
    return __ldg(ptr);
  }

  static __device__ __forceinline__ void store_stream(VecT* ptr, const VecT& v) {
    __stcs(ptr, v);
  }
};

template <>
struct IndexedNormVecTraits<16> {
  using VecT = u32x8;
  static constexpr int kBf16Pairs = 8;

  static __device__ __forceinline__ VecT load_stream(const VecT* ptr) {
    VecT r{};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
    asm volatile(
        "ld.global.cs.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]), "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
        : "l"(ptr));
#else
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    uint4 a = __ldcs(p);
    uint4 b = __ldcs(p + 1);
    r.v[0] = a.x;
    r.v[1] = a.y;
    r.v[2] = a.z;
    r.v[3] = a.w;
    r.v[4] = b.x;
    r.v[5] = b.y;
    r.v[6] = b.z;
    r.v[7] = b.w;
#endif
    return r;
  }

  static __device__ __forceinline__ VecT load_const(const VecT* ptr) {
    VecT r{};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
    asm volatile(
        "ld.global.nc.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]), "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
        : "l"(ptr));
#else
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    uint4 a = __ldg(p);
    uint4 b = __ldg(p + 1);
    r.v[0] = a.x;
    r.v[1] = a.y;
    r.v[2] = a.z;
    r.v[3] = a.w;
    r.v[4] = b.x;
    r.v[5] = b.y;
    r.v[6] = b.z;
    r.v[7] = b.w;
#endif
    return r;
  }

  static __device__ __forceinline__ void store_stream(VecT* ptr, const VecT& r) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
    asm volatile("st.global.cs.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :
                 : "l"(ptr),
                   "r"(r.v[0]),
                   "r"(r.v[1]),
                   "r"(r.v[2]),
                   "r"(r.v[3]),
                   "r"(r.v[4]),
                   "r"(r.v[5]),
                   "r"(r.v[6]),
                   "r"(r.v[7]));
#else
    uint4* p = reinterpret_cast<uint4*>(ptr);
    __stcs(p, make_uint4(r.v[0], r.v[1], r.v[2], r.v[3]));
    __stcs(p + 1, make_uint4(r.v[4], r.v[5], r.v[6], r.v[7]));
#endif
  }
};

__device__ __forceinline__ float indexed_norm_warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffff, v, offset);
  }
  return v;
}

template <int kDim, int kVecElems, int kNumWarps, int kVecsPerThread, bool kHasGate, bool kHasPeer, typename IdxT>
__global__ void indexed_norm_scale_shift_bf16_kernel(const __grid_constant__ IndexedNormScaleShiftParams params) {
  using Traits = IndexedNormVecTraits<kVecElems>;
  using VecT = typename Traits::VecT;
  constexpr int kNumVecs = kDim / kVecElems;
  constexpr int kThreads = kNumWarps * 32;
  constexpr bool kExactFit = (kNumVecs == kThreads * kVecsPerThread);
  constexpr int kPairs = Traits::kBf16Pairs;

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= static_cast<int64_t>(params.num_rows)) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;

  const auto* idx_base = static_cast<const IdxT*>(params.idx_ptr);
  const int64_t index = static_cast<int64_t>(idx_base[row * params.idx_stride_elems]);

  const int64_t row_off = row * kDim;
  const int64_t g_off = index * params.gate_row_stride_elems;
  const int64_t m_off = index * params.mod_row_stride_elems;

  auto* x_row = static_cast<__nv_bfloat16*>(params.x_ptr) + row_off;
  const VecT* x_v = reinterpret_cast<const VecT*>(x_row);
  VecT* x_out_v = reinterpret_cast<VecT*>(x_row);

  const VecT* o_v = nullptr;
  const VecT* p_v = nullptr;
  const VecT* g_v = nullptr;
  if constexpr (kHasGate) {
    o_v = reinterpret_cast<const VecT*>(static_cast<const __nv_bfloat16*>(params.other_ptr) + row_off);
    g_v = reinterpret_cast<const VecT*>(static_cast<const __nv_bfloat16*>(params.gate_ptr) + g_off);
    if constexpr (kHasPeer) {
      p_v = reinterpret_cast<const VecT*>(static_cast<const __nv_bfloat16*>(params.peer_ptr) + row_off);
    }
  }

  // Hoist all Pass-1 vector loads to maximize memory-level parallelism before
  // computing the gated residual update and caching the BF16 row in registers.
  VecT x_cache[kVecsPerThread];
  VecT o_buf[kHasGate ? kVecsPerThread : 1];
  VecT p_buf[(kHasGate && kHasPeer) ? kVecsPerThread : 1];
  VecT g_buf[kHasGate ? kVecsPerThread : 1];

#pragma unroll
  for (int k = 0; k < kVecsPerThread; ++k) {
    const int vi = tid + k * kThreads;
    if constexpr (!kExactFit) {
      if (vi >= kNumVecs) {
        continue;
      }
    }
    x_cache[k] = Traits::load_stream(x_v + vi);
    if constexpr (kHasGate) {
      o_buf[k] = Traits::load_stream(o_v + vi);
      g_buf[k] = Traits::load_const(g_v + vi);
      if constexpr (kHasPeer) {
        p_buf[k] = Traits::load_stream(p_v + vi);
      }
    }
  }

  float local_sq = 0.0f;
#pragma unroll
  for (int k = 0; k < kVecsPerThread; ++k) {
    const int vi = tid + k * kThreads;
    if constexpr (!kExactFit) {
      if (vi >= kNumVecs) {
        continue;
      }
    }
    const auto* x2 = reinterpret_cast<const __nv_bfloat162*>(&x_cache[k]);
    if constexpr (kHasGate) {
      const auto* o2 = reinterpret_cast<const __nv_bfloat162*>(&o_buf[k]);
      const auto* g2 = reinterpret_cast<const __nv_bfloat162*>(&g_buf[k]);
      const __nv_bfloat162* p2 = nullptr;
      if constexpr (kHasPeer) {
        p2 = reinterpret_cast<const __nv_bfloat162*>(&p_buf[k]);
      }
      VecT out_v;
      auto* out2 = reinterpret_cast<__nv_bfloat162*>(&out_v);
#pragma unroll
      for (int j = 0; j < kPairs; ++j) {
        float2 xf = __bfloat1622float2(x2[j]);
        float2 of = __bfloat1622float2(o2[j]);
        if constexpr (kHasPeer) {
          float2 pf2 = __bfloat1622float2(p2[j]);
          __nv_bfloat162 sum_o = __float22bfloat162_rn(make_float2(of.x + pf2.x, of.y + pf2.y));
          of = __bfloat1622float2(sum_o);
        }
        float2 gf = __bfloat1622float2(g2[j]);
        __nv_bfloat162 prod_bf = __float22bfloat162_rn(make_float2(gf.x * of.x, gf.y * of.y));
        float2 pf = __bfloat1622float2(prod_bf);
        __nv_bfloat162 sum_bf = __float22bfloat162_rn(make_float2(xf.x + pf.x, xf.y + pf.y));
        out2[j] = sum_bf;
        float2 sf = __bfloat1622float2(sum_bf);
        local_sq += sf.x * sf.x + sf.y * sf.y;
      }
      x_cache[k] = out_v;
      Traits::store_stream(x_out_v + vi, out_v);
    } else {
#pragma unroll
      for (int j = 0; j < kPairs; ++j) {
        float2 xf = __bfloat1622float2(x2[j]);
        local_sq += xf.x * xf.x + xf.y * xf.y;
      }
    }
  }

  __shared__ float smem[kNumWarps];
  local_sq = indexed_norm_warp_sum(local_sq);
  if (lane_id == 0) {
    smem[warp_id] = local_sq;
  }
  __syncthreads();

  float total_sq = 0.0f;
#pragma unroll
  for (int w = 0; w < kNumWarps; ++w) {
    total_sq += smem[w];
  }
  const float rstd = rsqrtf(total_sq / static_cast<float>(kDim) + params.eps);

  const VecT* w_v = reinterpret_cast<const VecT*>(static_cast<const __nv_bfloat16*>(params.w_ptr));
  const VecT* sc_v = reinterpret_cast<const VecT*>(static_cast<const __nv_bfloat16*>(params.scale_ptr) + m_off);
  const VecT* sh_v = reinterpret_cast<const VecT*>(static_cast<const __nv_bfloat16*>(params.shift_ptr) + m_off);
  VecT* y_out_v = reinterpret_cast<VecT*>(static_cast<__nv_bfloat16*>(params.y_ptr) + row_off);

#pragma unroll
  for (int k = 0; k < kVecsPerThread; ++k) {
    const int vi = tid + k * kThreads;
    if constexpr (!kExactFit) {
      if (vi >= kNumVecs) {
        continue;
      }
    }
    VecT wv = Traits::load_const(w_v + vi);
    VecT scv = Traits::load_const(sc_v + vi);
    VecT shv = Traits::load_const(sh_v + vi);
    const auto* x2 = reinterpret_cast<const __nv_bfloat162*>(&x_cache[k]);
    const auto* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const auto* sc2 = reinterpret_cast<const __nv_bfloat162*>(&scv);
    const auto* sh2 = reinterpret_cast<const __nv_bfloat162*>(&shv);
    VecT yv;
    auto* y2 = reinterpret_cast<__nv_bfloat162*>(&yv);
#pragma unroll
    for (int j = 0; j < kPairs; ++j) {
      float2 xf = __bfloat1622float2(x2[j]);
      float2 wf = __bfloat1622float2(w2[j]);
      float2 scf = __bfloat1622float2(sc2[j]);
      float2 shf = __bfloat1622float2(sh2[j]);
      float y0 = (xf.x * rstd * wf.x) * (1.0f + scf.x) + shf.x;
      float y1 = (xf.y * rstd * wf.y) * (1.0f + scf.y) + shf.y;
      y2[j] = __float22bfloat162_rn(make_float2(y0, y1));
    }
    Traits::store_stream(y_out_v + vi, yv);
  }
}

template <int kDim, int kVecElems, int kNumWarps, int kVecsPerThread, bool kHasGate, bool kHasPeer>
struct IndexedNormScaleShiftKernel {
  static constexpr uint32_t kThreads = static_cast<uint32_t>(kNumWarps * 32);

  static void run_rmsnorm(
      tvm::ffi::TensorView out,
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::TensorView scale,
      const tvm::ffi::TensorView shift,
      const tvm::ffi::TensorView indices,
      float eps) {
    using namespace host;

    auto S = SymbolicSize{"num_rows"};
    auto D = SymbolicSize{"hidden_dim"};
    auto M = SymbolicSize{"mod_rows"};
    auto mod_stride = SymbolicSize{"mod_row_stride"};
    auto idx_stride = SymbolicSize{"idx_stride"};
    auto device = SymbolicDevice{};
    auto idx_type = SymbolicDType{};
    D.set_value(kDim);
    device.set_options<kDLGPU>();

    TensorMatcher({S, D}).with_strides({D, 1}).with_dtype<bf16_t>().with_device(device).verify(out).verify(x);
    TensorMatcher({D}).with_strides({1}).with_dtype<bf16_t>().with_device(device).verify(weight);
    TensorMatcher({M, D})
        .with_strides({mod_stride, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(scale)
        .verify(shift);
    TensorMatcher({S})
        .with_strides({idx_stride})
        .with_dtype<int32_t, int64_t>(idx_type)
        .with_device(device)
        .verify(indices);

    const auto num_rows = static_cast<uint32_t>(S.unwrap());
    if (num_rows == 0) {
      return;
    }

    IndexedNormScaleShiftParams params{};
    params.y_ptr = out.data_ptr();
    params.x_ptr = const_cast<void*>(x.data_ptr());
    params.w_ptr = weight.data_ptr();
    params.scale_ptr = scale.data_ptr();
    params.shift_ptr = shift.data_ptr();
    params.idx_ptr = indices.data_ptr();
    params.mod_row_stride_elems = static_cast<int64_t>(mod_stride.unwrap());
    params.idx_stride_elems = static_cast<int64_t>(idx_stride.unwrap());
    params.num_rows = num_rows;
    params.eps = eps;

    if (idx_type.is_type<int32_t>()) {
      LaunchKernel(num_rows, kThreads, device.unwrap())(
          indexed_norm_scale_shift_bf16_kernel<kDim, kVecElems, kNumWarps, kVecsPerThread, false, false, int32_t>,
          params);
    } else {
      LaunchKernel(num_rows, kThreads, device.unwrap())(
          indexed_norm_scale_shift_bf16_kernel<kDim, kVecElems, kNumWarps, kVecsPerThread, false, false, int64_t>,
          params);
    }
  }

  static void run_gated(
      tvm::ffi::TensorView out,
      tvm::ffi::TensorView x,
      const tvm::ffi::TensorView other,
      const tvm::ffi::TensorView peer,
      const tvm::ffi::TensorView gate,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::TensorView scale,
      const tvm::ffi::TensorView shift,
      const tvm::ffi::TensorView indices,
      float eps) {
    using namespace host;

    auto S = SymbolicSize{"num_rows"};
    auto D = SymbolicSize{"hidden_dim"};
    auto Mg = SymbolicSize{"gate_rows"};
    auto Mm = SymbolicSize{"mod_rows"};
    auto gate_stride = SymbolicSize{"gate_row_stride"};
    auto mod_stride = SymbolicSize{"mod_row_stride"};
    auto idx_stride = SymbolicSize{"idx_stride"};
    auto device = SymbolicDevice{};
    auto idx_type = SymbolicDType{};
    D.set_value(kDim);
    device.set_options<kDLGPU>();

    TensorMatcher({S, D}).with_strides({D, 1}).with_dtype<bf16_t>().with_device(device).verify(out).verify(x).verify(
        other);
    if constexpr (kHasPeer) {
      TensorMatcher({S, D}).with_strides({D, 1}).with_dtype<bf16_t>().with_device(device).verify(peer);
    }
    TensorMatcher({Mg, D}).with_strides({gate_stride, 1}).with_dtype<bf16_t>().with_device(device).verify(gate);
    TensorMatcher({D}).with_strides({1}).with_dtype<bf16_t>().with_device(device).verify(weight);
    TensorMatcher({Mm, D})
        .with_strides({mod_stride, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(scale)
        .verify(shift);
    TensorMatcher({S})
        .with_strides({idx_stride})
        .with_dtype<int32_t, int64_t>(idx_type)
        .with_device(device)
        .verify(indices);

    const auto num_rows = static_cast<uint32_t>(S.unwrap());
    if (num_rows == 0) {
      return;
    }

    IndexedNormScaleShiftParams params{};
    params.y_ptr = out.data_ptr();
    params.x_ptr = x.data_ptr();
    params.other_ptr = other.data_ptr();
    params.peer_ptr = kHasPeer ? peer.data_ptr() : nullptr;
    params.gate_ptr = gate.data_ptr();
    params.w_ptr = weight.data_ptr();
    params.scale_ptr = scale.data_ptr();
    params.shift_ptr = shift.data_ptr();
    params.idx_ptr = indices.data_ptr();
    params.gate_row_stride_elems = static_cast<int64_t>(gate_stride.unwrap());
    params.mod_row_stride_elems = static_cast<int64_t>(mod_stride.unwrap());
    params.idx_stride_elems = static_cast<int64_t>(idx_stride.unwrap());
    params.num_rows = num_rows;
    params.eps = eps;

    if (idx_type.is_type<int32_t>()) {
      LaunchKernel(num_rows, kThreads, device.unwrap())(
          indexed_norm_scale_shift_bf16_kernel<kDim, kVecElems, kNumWarps, kVecsPerThread, true, kHasPeer, int32_t>,
          params);
    } else {
      LaunchKernel(num_rows, kThreads, device.unwrap())(
          indexed_norm_scale_shift_bf16_kernel<kDim, kVecElems, kNumWarps, kVecsPerThread, true, kHasPeer, int64_t>,
          params);
    }
  }
};

}  // namespace sglang
