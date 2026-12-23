// Bit-exact single-pass PerChannelRMSNorm (+ optional scale/shift modulation) +
// SiLU + 3D temporal replicate & spatial reflect padding for channels_last_3d
// (NDHWC) LTX-2 / LTX-2.3 Video VAE activations.
//
// Matches PyTorch ATen Reduce.cuh contiguous inner-dimension reduction
// bit-for-bit:
//   - pure bf16/fp16 (kFp32Chain=false): input_vec_size=8 (128-bit load/store),
//     group_width=min(C/8, 32) (16 for C=128, 32 for C>=256), decreasing
//     sub-warp shuffle tree.
//   - fp32-chain / autocast (kFp32Chain=true): input_vec_size=4 (128-bit fp32),
//     group_width=32, decreasing warp shuffle tree 16->8->4->2->1.

#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <cmath>
#include <cstdint>

namespace sglang {

namespace ltx2_vae_norm_pad {

constexpr int kBlockThreads = 256;

struct NormPadParams {
  void* output;
  const void* input;
  const void* scale_factor;  // optional [B, C] float32 precomputed (1 + scale)
  const void* shift;         // optional [B, C] float32
  int64_t batch;
  int64_t t_in;
  int64_t h_in;
  int64_t w_in;
  int64_t t_out;
  int64_t h_out;
  int64_t w_out;
  int64_t t_left;
  int64_t t_right;
  int64_t h_pad;
  int64_t w_pad;
  int64_t write_left_pad;  // 1 to replicate t=0 into [0, t_left), 0 when conv_cache fills it
  float eps;
};

struct Pad3dParams {
  void* output;
  const void* input;
  int64_t batch;
  int64_t channels;
  int64_t t_in;
  int64_t h_in;
  int64_t w_in;
  int64_t t_out;
  int64_t h_out;
  int64_t w_out;
  int64_t t_left;
  int64_t h_pad;
  int64_t w_pad;
};

template <typename T>
SGL_DEVICE float to_f32(T v) {
  return static_cast<float>(v);
}

template <typename T>
SGL_DEVICE T from_f32(float v) {
  return static_cast<T>(v);
}

template <typename InT, typename OutT, int kVecElems, bool kFp32Chain, bool kHasMod>
SGL_DEVICE device::AlignedVector<OutT, kVecElems>
compute_norm_silu_vec(const InT* x_ptr, const float* scale_ptr, const float* shift_ptr, int col, float rms) {
  using namespace device;
  AlignedVector<InT, kVecElems> v;
  v.load(x_ptr + col);

  float sc[kVecElems];
  float sh[kVecElems];
  if constexpr (kHasMod) {
#pragma unroll
    for (int sub = 0; sub < kVecElems; sub += 4) {
      AlignedVector<float, 4> sc4;
      AlignedVector<float, 4> sh4;
      sc4.load(scale_ptr + col + sub);
      sh4.load(shift_ptr + col + sub);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        sc[sub + j] = sc4[j];
        sh[sub + j] = sh4[j];
      }
    }
  }

  AlignedVector<OutT, kVecElems> ov;
#pragma unroll
  for (int e = 0; e < kVecElems; ++e) {
    const float fv = to_f32(v[e]);
    float val;
    if constexpr (kFp32Chain) {
      val = __fdiv_rn(fv, rms);
      if constexpr (kHasMod) {
        val = __fadd_rn(__fmul_rn(val, sc[e]), sh[e]);
      }
      val = __fdiv_rn(val, __fadd_rn(1.0f, expf(-val)));
      ov[e] = from_f32<OutT>(val);
    } else {
      val = to_f32(from_f32<InT>(__fdiv_rn(fv, rms)));
      if constexpr (kHasMod) {
        val = to_f32(from_f32<InT>(__fmul_rn(val, sc[e])));
        val = to_f32(from_f32<InT>(__fadd_rn(val, sh[e])));
      }
      val = __fdiv_rn(val, __fadd_rn(1.0f, expf(-val)));
      ov[e] = from_f32<OutT>(val);
    }
  }
  return ov;
}

template <typename OutT, int kChannels, int kVecElems>
SGL_DEVICE void store_row_w(
    OutT* row_base, int64_t w0, int64_t w1, int64_t w2, int col, const device::AlignedVector<OutT, kVecElems>& ov) {
  ov.store(row_base + w0 * kChannels + col);
  if (w1 >= 0) {
    ov.store(row_base + w1 * kChannels + col);
  }
  if (w2 >= 0) {
    ov.store(row_base + w2 * kChannels + col);
  }
}

template <typename InT, typename OutT, int kChannels, bool kFp32Chain, bool kHasMod>
__global__ void norm_silu_pad3d_kernel(const NormPadParams __grid_constant__ params) {
  // Match ATen Reduce.cuh: 128-bit input_vec_size (8 for bf16/fp16, 4 for fp32).
  constexpr int kVecElems = kFp32Chain ? 4 : 8;
  constexpr int kGroupThreads = (kChannels / kVecElems < 32) ? (kChannels / kVecElems) : 32;
  constexpr int kPixelsPerBlock = kBlockThreads / kGroupThreads;
  static_assert(kChannels % (kGroupThreads * kVecElems) == 0);
  constexpr int kIters = kChannels / (kGroupThreads * kVecElems);
  using namespace device;
  using InVec = AlignedVector<InT, kVecElems>;
  using OutVec = AlignedVector<OutT, kVecElems>;

  const int lane = threadIdx.x & (kGroupThreads - 1);
  const int group = threadIdx.x / kGroupThreads;
  const int64_t pixel_idx = int64_t(blockIdx.x) * kPixelsPerBlock + group;
  const int64_t hw = params.h_in * params.w_in;
  const int64_t dhw = params.t_in * hw;
  const int64_t total_pixels = params.batch * dhw;
  if (pixel_idx >= total_pixels) {
    return;
  }

  const int64_t b = pixel_idx / dhw;
  const int64_t rem_t = pixel_idx - b * dhw;
  const int64_t t = rem_t / hw;
  const int64_t rem_h = rem_t - t * hw;
  const int64_t h = rem_h / params.w_in;
  const int64_t w = rem_h - h * params.w_in;

  const InT* x_ptr = static_cast<const InT*>(params.input) + pixel_idx * kChannels;
  float acc[kVecElems];
#pragma unroll
  for (int e = 0; e < kVecElems; ++e) {
    acc[e] = 0.0f;
  }

#pragma unroll
  for (int it = 0; it < kIters; ++it) {
    const int col = (it * kGroupThreads + lane) * kVecElems;
    InVec v;
    v.load(x_ptr + col);
#pragma unroll
    for (int e = 0; e < kVecElems; ++e) {
      const float fv = to_f32(v[e]);
      float sq;
      if constexpr (kFp32Chain) {
        sq = __fmul_rn(fv, fv);
      } else {
        // Pure bf16/fp16 path: aten pow(x, 2) rounds to InT before mean().
        sq = to_f32(from_f32<InT>(__fmul_rn(fv, fv)));
      }
      acc[e] = __fadd_rn(acc[e], sq);
    }
  }

  float sum = acc[0];
#pragma unroll
  for (int e = 1; e < kVecElems; ++e) {
    sum = __fadd_rn(sum, acc[e]);
  }
#pragma unroll
  for (int offset = kGroupThreads >> 1; offset > 0; offset >>= 1) {
    sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, offset, kGroupThreads));
  }
  sum = __shfl_sync(0xffffffffu, sum, 0, kGroupThreads);

  constexpr float kInvC = 1.0f / float(kChannels);
  float rms;
  if constexpr (kFp32Chain) {
    const float mean_sq = __fmul_rn(sum, kInvC);
    rms = sqrtf(__fadd_rn(mean_sq, params.eps));
  } else {
    // Pure bf16/fp16 path: mean -> InT, (mean + eps) -> InT, sqrt -> InT.
    const float mean_sq = to_f32(from_f32<InT>(__fmul_rn(sum, kInvC)));
    const float mean_plus_eps = to_f32(from_f32<InT>(__fadd_rn(mean_sq, params.eps)));
    rms = to_f32(from_f32<InT>(sqrtf(mean_plus_eps)));
  }

  const int64_t t_lo = (t == 0 && params.write_left_pad) ? 0 : (t + params.t_left);
  const int64_t t_hi =
      (t == params.t_in - 1) ? (params.t_left + params.t_in - 1 + params.t_right) : (t + params.t_left);

  const int64_t h0 = h + params.h_pad;
  const int64_t h1 = (params.h_pad > 0 && h >= 1 && h <= params.h_pad) ? (params.h_pad - h) : -1;
  const int64_t h2 = (params.h_pad > 0 && h >= params.h_in - 1 - params.h_pad && h <= params.h_in - 2)
                         ? (params.h_pad + 2 * (params.h_in - 1) - h)
                         : -1;

  const int64_t w0 = w + params.w_pad;
  const int64_t w1 = (params.w_pad > 0 && w >= 1 && w <= params.w_pad) ? (params.w_pad - w) : -1;
  const int64_t w2 = (params.w_pad > 0 && w >= params.w_in - 1 - params.w_pad && w <= params.w_in - 2)
                         ? (params.w_pad + 2 * (params.w_in - 1) - w)
                         : -1;

  const int64_t out_hw = params.h_out * params.w_out;
  const int64_t out_thw = params.t_out * out_hw;
  OutT* out_base = static_cast<OutT*>(params.output) + b * out_thw * kChannels;

  const float* scale_ptr = kHasMod ? (static_cast<const float*>(params.scale_factor) + b * kChannels) : nullptr;
  const float* shift_ptr = kHasMod ? (static_cast<const float*>(params.shift) + b * kChannels) : nullptr;

  const bool is_interior = (t_lo == t_hi && h1 < 0 && h2 < 0 && w1 < 0 && w2 < 0);
  if (is_interior) {
    OutT* dst = out_base + (t_lo * out_hw + h0 * params.w_out + w0) * kChannels;
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
      const int col = (it * kGroupThreads + lane) * kVecElems;
      const OutVec ov =
          compute_norm_silu_vec<InT, OutT, kVecElems, kFp32Chain, kHasMod>(x_ptr, scale_ptr, shift_ptr, col, rms);
      ov.store(dst + col);
    }
  } else {
#pragma unroll 1
    for (int it = 0; it < kIters; ++it) {
      const int col = (it * kGroupThreads + lane) * kVecElems;
      const OutVec ov =
          compute_norm_silu_vec<InT, OutT, kVecElems, kFp32Chain, kHasMod>(x_ptr, scale_ptr, shift_ptr, col, rms);
      for (int64_t to = t_lo; to <= t_hi; ++to) {
        OutT* t_base = out_base + to * out_hw * kChannels;
        store_row_w<OutT, kChannels, kVecElems>(t_base + h0 * params.w_out * kChannels, w0, w1, w2, col, ov);
        if (h1 >= 0) {
          store_row_w<OutT, kChannels, kVecElems>(t_base + h1 * params.w_out * kChannels, w0, w1, w2, col, ov);
        }
        if (h2 >= 0) {
          store_row_w<OutT, kChannels, kVecElems>(t_base + h2 * params.w_out * kChannels, w0, w1, w2, col, ov);
        }
      }
    }
  }
}

template <typename T, int kVec>
__global__ void pad3d_ndhwc_kernel(const Pad3dParams __grid_constant__ params) {
  using namespace device;
  using Vec = AlignedVector<T, kVec>;

  const int64_t vecs_per_pixel = params.channels / kVec;
  const int64_t out_hw = params.h_out * params.w_out;
  const int64_t out_thw = params.t_out * out_hw;
  const int64_t total_vecs = params.batch * out_thw * vecs_per_pixel;
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vecs) {
    return;
  }

  const int64_t p_idx = idx / vecs_per_pixel;
  const int64_t v_col = idx - p_idx * vecs_per_pixel;

  const int64_t b = p_idx / out_thw;
  const int64_t rem_t = p_idx - b * out_thw;
  const int64_t to = rem_t / out_hw;
  const int64_t rem_h = rem_t - to * out_hw;
  const int64_t ho = rem_h / params.w_out;
  const int64_t wo = rem_h - ho * params.w_out;

  int64_t ti = to - params.t_left;
  if (ti < 0) ti = 0;
  if (ti >= params.t_in) ti = params.t_in - 1;

  int64_t hi = ho - params.h_pad;
  if (hi < 0) hi = -hi;
  if (hi >= params.h_in) hi = 2 * (params.h_in - 1) - hi;

  int64_t wi = wo - params.w_pad;
  if (wi < 0) wi = -wi;
  if (wi >= params.w_in) wi = 2 * (params.w_in - 1) - wi;

  const int64_t in_p = ((b * params.t_in + ti) * params.h_in + hi) * params.w_in + wi;
  const T* src = static_cast<const T*>(params.input) + in_p * params.channels + v_col * kVec;
  T* dst = static_cast<T*>(params.output) + p_idx * params.channels + v_col * kVec;

  Vec val;
  val.load(src);
  val.store(dst);
}

template <typename InT, typename OutT, int kChannels, bool kFp32Chain, bool kHasMod>
struct NormPadKernel {
  static void
  run(tvm::ffi::TensorView output,
      tvm::ffi::TensorView input,
      tvm::ffi::TensorView scale_factor,
      tvm::ffi::TensorView shift,
      int64_t batch,
      int64_t t_in,
      int64_t h_in,
      int64_t w_in,
      int64_t t_out,
      int64_t h_out,
      int64_t w_out,
      int64_t t_left,
      int64_t t_right,
      int64_t h_pad,
      int64_t w_pad,
      int64_t write_left_pad,
      double eps) {
    using namespace host;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    auto in_size = SymbolicSize{"in_size"};
    auto out_size = SymbolicSize{"out_size"};
    TensorMatcher({in_size}).with_dtype<InT>().with_device(device).verify(input);
    TensorMatcher({out_size}).with_dtype<OutT>().with_device(device).verify(output);
    if constexpr (kHasMod) {
      auto mod_size = SymbolicSize{"mod_size"};
      TensorMatcher({mod_size}).with_dtype<float>().with_device(device).verify(scale_factor).verify(shift);
    }

    const int64_t total_pixels = batch * t_in * h_in * w_in;
    RuntimeCheck(total_pixels > 0, "total_pixels must be positive");
    RuntimeCheck(t_left >= 0 && t_left <= 4 && t_right >= 0 && t_right <= 4, "t_pad out of range");
    RuntimeCheck(h_pad >= 0 && h_pad < h_in && w_pad >= 0 && w_pad < w_in, "spatial reflect pad out of range");

    const auto params = NormPadParams{
        .output = output.data_ptr(),
        .input = input.data_ptr(),
        .scale_factor = kHasMod ? scale_factor.data_ptr() : nullptr,
        .shift = kHasMod ? shift.data_ptr() : nullptr,
        .batch = batch,
        .t_in = t_in,
        .h_in = h_in,
        .w_in = w_in,
        .t_out = t_out,
        .h_out = h_out,
        .w_out = w_out,
        .t_left = t_left,
        .t_right = t_right,
        .h_pad = h_pad,
        .w_pad = w_pad,
        .write_left_pad = write_left_pad,
        .eps = static_cast<float>(eps),
    };
    constexpr int kVecElems = kFp32Chain ? 4 : 8;
    constexpr int kGroupThreads = (kChannels / kVecElems < 32) ? (kChannels / kVecElems) : 32;
    constexpr int kPixelsPerBlock = kBlockThreads / kGroupThreads;
    const uint32_t blocks = static_cast<uint32_t>((total_pixels + kPixelsPerBlock - 1) / kPixelsPerBlock);
    LaunchKernel(blocks, kBlockThreads, device.unwrap())(
        norm_silu_pad3d_kernel<InT, OutT, kChannels, kFp32Chain, kHasMod>, params);
  }
};

template <typename T, int kVec>
struct Pad3dKernel {
  static void
  run(tvm::ffi::TensorView output,
      tvm::ffi::TensorView input,
      int64_t batch,
      int64_t channels,
      int64_t t_in,
      int64_t h_in,
      int64_t w_in,
      int64_t t_out,
      int64_t h_out,
      int64_t w_out,
      int64_t t_left,
      int64_t h_pad,
      int64_t w_pad) {
    using namespace host;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    auto in_size = SymbolicSize{"in_size"};
    auto out_size = SymbolicSize{"out_size"};
    TensorMatcher({in_size}).with_dtype<T>().with_device(device).verify(input);
    TensorMatcher({out_size}).with_dtype<T>().with_device(device).verify(output);

    RuntimeCheck(channels > 0 && channels % kVec == 0, "channels must be divisible by kVec");
    RuntimeCheck(h_pad >= 0 && h_pad < h_in && w_pad >= 0 && w_pad < w_in, "spatial reflect pad out of range");
    const int64_t total_vecs = batch * t_out * h_out * w_out * (channels / kVec);
    RuntimeCheck(total_vecs > 0, "total_vecs must be positive");

    const auto params = Pad3dParams{
        .output = output.data_ptr(),
        .input = input.data_ptr(),
        .batch = batch,
        .channels = channels,
        .t_in = t_in,
        .h_in = h_in,
        .w_in = w_in,
        .t_out = t_out,
        .h_out = h_out,
        .w_out = w_out,
        .t_left = t_left,
        .h_pad = h_pad,
        .w_pad = w_pad,
    };
    const uint32_t blocks = static_cast<uint32_t>((total_vecs + kBlockThreads - 1) / kBlockThreads);
    LaunchKernel(blocks, kBlockThreads, device.unwrap())(pad3d_ndhwc_kernel<T, kVec>, params);
  }
};

}  // namespace ltx2_vae_norm_pad

}  // namespace sglang
