// Bit-exact single-pass 3D depth-to-space upsampling (+ optional repeated
// residual add) in channels_last_3d (NDHWC) layout for LTX-2 / LTX-2.3
// Video VAE LTXVideoUpsampler3d.
//
// Each 64-thread block handles one (input_pixel, 64-channel tile), performing
// coalesced 128-bit loads from NDHWC conv_out (and optional res_in), an
// in-SMEM [64, S] -> [S, 64] transpose with exact per-op float addition, and
// coalesced 128-bit stores directly to NDHWC output while applying causal
// trim_start. Preserving channels_last_3d also eliminates downstream
// NCDHW<->NDHWC conversions and mixed-layout residual adds in subsequent
// 3D ResNet blocks.

#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <cstdint>

namespace sglang {

namespace ltx2_vae_upsample {

constexpr int kCTile = 64;
constexpr int kThreads = 64;

struct UpsampleParams {
  void* output;
  const void* conv_out;
  const void* res_in;  // optional [B, C_in, T, H, W] NDHWC
  int64_t batch;
  int64_t c_out;
  int64_t c_res;  // c_in / S when kHasResidual
  int64_t t_in;
  int64_t h_in;
  int64_t w_in;
  int64_t t_out;
  int64_t h_out;
  int64_t w_out;
  int64_t st;
  int64_t sh;
  int64_t sw;
  int64_t trim_start;
};

template <typename T>
SGL_DEVICE float to_f32(T v) {
  return static_cast<float>(v);
}

template <typename T>
SGL_DEVICE T from_f32(float v) {
  return static_cast<T>(v);
}

template <typename T, int kS>
SGL_DEVICE void load_subpixels(const T* ptr, T (&vals)[kS]) {
  using namespace device;
  constexpr int kMaxVec = (sizeof(T) == 2) ? 8 : 4;
  constexpr int kChunk = (kS < kMaxVec) ? kS : kMaxVec;
  static_assert(kS % kChunk == 0);
#pragma unroll
  for (int base = 0; base < kS; base += kChunk) {
    AlignedVector<T, kChunk> v;
    v.load(ptr + base);
#pragma unroll
    for (int i = 0; i < kChunk; ++i) {
      vals[base + i] = v[i];
    }
  }
}

template <typename T, int kS, bool kHasResidual>
__global__ void upsample_depth_to_space_ndhwc_kernel(const UpsampleParams __grid_constant__ params) {
  using namespace device;
  constexpr int kStoreVec = (sizeof(T) == 2) ? 8 : 4;
  constexpr int kVecsPerSub = kCTile / kStoreVec;
  constexpr int kTotalStoreVecs = kS * kVecsPerSub;
  constexpr int kSmemStride = kCTile + kStoreVec;  // 16-byte aligned, avoids cross-sub bank conflicts

  __shared__ alignas(16) T smem[kS][kSmemStride];

  const int64_t c_tiles = params.c_out / kCTile;
  const int64_t blk = int64_t(blockIdx.x);
  const int64_t in_p = blk / c_tiles;
  const int64_t c_base = (blk - in_p * c_tiles) * kCTile;

  const int64_t in_hw = params.h_in * params.w_in;
  const int64_t in_dhw = params.t_in * in_hw;
  if (in_p >= params.batch * in_dhw) {
    return;
  }

  const int64_t b = in_p / in_dhw;
  const int64_t rem_t = in_p - b * in_dhw;
  const int64_t ti = rem_t / in_hw;
  const int64_t rem_h = rem_t - ti * in_hw;
  const int64_t hi = rem_h / params.w_in;
  const int64_t wi = rem_h - hi * params.w_in;

  const int tid = threadIdx.x;
  const int64_t co = c_base + tid;
  const int64_t c_conv = params.c_out * kS;
  const T* conv_ptr = static_cast<const T*>(params.conv_out) + in_p * c_conv + co * kS;

  T cv[kS];
  load_subpixels<T, kS>(conv_ptr, cv);

  if constexpr (kHasResidual) {
    const int64_t c_in = params.c_res * kS;
    const int64_t cr = co % params.c_res;
    const T* res_ptr = static_cast<const T*>(params.res_in) + in_p * c_in + cr * kS;
    T rv[kS];
    load_subpixels<T, kS>(res_ptr, rv);
#pragma unroll
    for (int s = 0; s < kS; ++s) {
      if constexpr (std::is_same_v<T, float>) {
        smem[s][tid] = __fadd_rn(cv[s], rv[s]);
      } else {
        smem[s][tid] = from_f32<T>(__fadd_rn(to_f32(cv[s]), to_f32(rv[s])));
      }
    }
  } else {
#pragma unroll
    for (int s = 0; s < kS; ++s) {
      smem[s][tid] = cv[s];
    }
  }

  __syncthreads();

  const int64_t out_hw = params.h_out * params.w_out;
  const int64_t out_dhw = params.t_out * out_hw;
  T* out_base = static_cast<T*>(params.output) + b * out_dhw * params.c_out;

#pragma unroll
  for (int idx = tid; idx < kTotalStoreVecs; idx += kThreads) {
    const int sub = idx / kVecsPerSub;
    const int col = (idx - sub * kVecsPerSub) * kStoreVec;
    const int64_t dw = sub % params.sw;
    const int64_t rem_s = sub / params.sw;
    const int64_t dh = rem_s % params.sh;
    const int64_t dt = rem_s / params.sh;

    const int64_t t_full = ti * params.st + dt;
    if (t_full >= params.trim_start) {
      const int64_t to = t_full - params.trim_start;
      const int64_t ho = hi * params.sh + dh;
      const int64_t wo = wi * params.sw + dw;
      const int64_t out_p = to * out_hw + ho * params.w_out + wo;
      AlignedVector<T, kStoreVec> ov;
      ov.load(&smem[sub][col]);
      ov.store(out_base + out_p * params.c_out + c_base + col);
    }
  }
}

template <typename T, int kS, bool kHasResidual>
struct UpsampleKernel {
  static void
  run(tvm::ffi::TensorView output,
      tvm::ffi::TensorView conv_out,
      tvm::ffi::TensorView res_in,
      int64_t batch,
      int64_t c_out,
      int64_t c_res,
      int64_t t_in,
      int64_t h_in,
      int64_t w_in,
      int64_t t_out,
      int64_t h_out,
      int64_t w_out,
      int64_t st,
      int64_t sh,
      int64_t sw,
      int64_t trim_start) {
    using namespace host;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    auto conv_size = SymbolicSize{"conv_size"};
    auto out_size = SymbolicSize{"out_size"};
    TensorMatcher({conv_size}).with_dtype<T>().with_device(device).verify(conv_out);
    TensorMatcher({out_size}).with_dtype<T>().with_device(device).verify(output);
    if constexpr (kHasResidual) {
      auto res_size = SymbolicSize{"res_size"};
      TensorMatcher({res_size}).with_dtype<T>().with_device(device).verify(res_in);
    }

    RuntimeCheck(c_out > 0 && c_out % kCTile == 0, "c_out must be divisible by 64");
    RuntimeCheck(st * sh * sw == kS, "stride product must match kS");
    RuntimeCheck(trim_start >= 0 && trim_start < st, "trim_start out of range");
    if constexpr (kHasResidual) {
      RuntimeCheck(c_res > 0 && c_out % c_res == 0, "c_out must be divisible by c_res");
    }

    const int64_t total_blocks = batch * t_in * h_in * w_in * (c_out / kCTile);
    RuntimeCheck(total_blocks > 0, "total_blocks must be positive");

    const auto params = UpsampleParams{
        .output = output.data_ptr(),
        .conv_out = conv_out.data_ptr(),
        .res_in = kHasResidual ? res_in.data_ptr() : nullptr,
        .batch = batch,
        .c_out = c_out,
        .c_res = c_res,
        .t_in = t_in,
        .h_in = h_in,
        .w_in = w_in,
        .t_out = t_out,
        .h_out = h_out,
        .w_out = w_out,
        .st = st,
        .sh = sh,
        .sw = sw,
        .trim_start = trim_start,
    };
    const uint32_t blocks = static_cast<uint32_t>(total_blocks);
    LaunchKernel(blocks, kThreads, device.unwrap())(upsample_depth_to_space_ndhwc_kernel<T, kS, kHasResidual>, params);
  }
};

}  // namespace ltx2_vae_upsample

}  // namespace sglang
