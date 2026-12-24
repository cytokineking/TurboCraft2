// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0 AND MIT
// Zero-PyTorch JAX XLA FFI wrapper for FoldJet H100 sm_90a WGMMA+TMA TriangleAttention (C=128, H=4, D=32).
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "sm90_runtime.cuh"
#include <cmath>
#include <cstdint>

#ifndef TC2_NO_XLA_FFI
#include "xla/ffi/api/c_api.h"
#include "xla/ffi/api/ffi.h"
namespace ffi = xla::ffi;
#endif

namespace tc2_sm90_ta {
cudaError_t warmup_core();
cudaError_t warmup_mod();
cudaError_t warmup_bwd();
int slab_count(int B, int N, int H, int S, int dev);
cudaError_t launch_front(
    int B, int L, int S_pad, float eps, float inv_scale, int trans,
    const __nv_bfloat16* x, const __nv_bfloat16* w4, const __nv_bfloat16* wb16,
    const float* lnw, const float* lnb,
    const uint8_t* mask_u8, const int* any_live,
    __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v, __nv_bfloat16* g,
    __nv_bfloat16* sbias, cudaStream_t stream);
cudaError_t launch_core_fwd(
    int B, int N, int H, int S, int L_valid, float scale,
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* sbias,
    __nv_bfloat16* out, float* lse,
    int* flags_ws, int* sched_ws, int* fix_ws, cudaStream_t stream);
cudaError_t launch_tail(
    int B, int L, int S_pad, int trans, bool add_res,
    const __nv_bfloat16* g, const __nv_bfloat16* o, const __nv_bfloat16* x,
    const __nv_bfloat16* wo, const float* bo_f32, const float* gb_f32,
    const uint8_t* row_valid, __nv_bfloat16* out, cudaStream_t stream);
cudaError_t launch_gate_bwd(
    int B, int L, int S_pad, int trans, bool add_res,
    const __nv_bfloat16* dy, const __nv_bfloat16* g, const __nv_bfloat16* o,
    const __nv_bfloat16* wo, const float* gb_f32, const uint8_t* row_valid,
    __nv_bfloat16* dO, __nv_bfloat16* dG, __nv_bfloat16* seed,
    float* delta, cudaStream_t stream);
cudaError_t launch_bwd_kv(
    int B, int N, int H, int S, int L_valid, float scale,
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* sbias, const __nv_bfloat16* dout,
    const float* lse, const float* delta,
    __nv_bfloat16* dk, __nv_bfloat16* dv, cudaStream_t stream);
cudaError_t launch_bwd_q(
    int B, int N, int H, int S, int L_valid, float scale,
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* sbias, const __nv_bfloat16* dout,
    const float* lse, const float* delta,
    float* slab_ws, float* dbias, __nv_bfloat16* dq, int P_alloc, cudaStream_t stream);
cudaError_t launch_head_bwd(
    int B, int L, int S_pad, float eps, int trans, bool add_res,
    const __nv_bfloat16* dq, const __nv_bfloat16* dk, const __nv_bfloat16* dv, const __nv_bfloat16* dg,
    const float* dbias, const __nv_bfloat16* x, const __nv_bfloat16* w4,
    const float* wb_f32, const float* lnw_f32, const uint8_t* row_valid,
    __nv_bfloat16* dpair, cudaStream_t stream);
}  // namespace tc2_sm90_ta

namespace tc2_fj_triattn_sm90 {

using bf = __nv_bfloat16;

// Single-block CUDA-graph-safe check for whether any token in mask_u8[0..L-1] is nonzero.
__global__ void compute_any_live_kernel(const uint8_t* __restrict__ mask_u8, int L, int* __restrict__ out) {
  int live = 0;
  for (int i = threadIdx.x; i < L; i += blockDim.x) {
    if (mask_u8[i] != 0) live = 1;
  }
  live = __syncthreads_or(live);
  if (threadIdx.x == 0) out[0] = live;
}

// Pack AF2 TriAttn weights for sm_90a:
//   w4     [512, 128] bf16  ([Wq; Wk; Wv; Wg])
//   wb16   [16, 128]  bf16  (Wb rows 0..3, zeros rows 4..15)
//   wb_f32 [4, 128]   fp32
//   gb_f32 [128]      fp32
//   bo_f32 [128]      fp32
__global__ void __launch_bounds__(256) pack_af2_triattn_sm90_kernel(
    const bf* __restrict__ wq, const bf* __restrict__ wk,
    const bf* __restrict__ wv, const bf* __restrict__ wg,
    const bf* __restrict__ wb, const bf* __restrict__ gb, const bf* __restrict__ bo,
    bf* __restrict__ w4, bf* __restrict__ wb16,
    float* __restrict__ wb_f32, float* __restrict__ gb_f32, float* __restrict__ bo_f32) {
  constexpr long n4 = 4L * 128L * 128L;
  constexpr long nb = 16L * 128L;
  constexpr long nwbf = 4L * 128L;
  constexpr long total = n4 + nb + nwbf + 128L + 128L;
  for (long i = (long)blockIdx.x * 256 + threadIdx.x; i < total; i += (long)gridDim.x * 256) {
    if (i < n4) {
      const int t = (int)(i / (128L * 128L));
      const long e = i - (long)t * 128L * 128L;
      const bf* src = (t == 0) ? wq : (t == 1) ? wk : (t == 2) ? wv : wg;
      w4[i] = src[e];
    } else if (i < n4 + nb) {
      const long j = i - n4;
      wb16[j] = (j < nwbf) ? wb[j] : __float2bfloat16_rn(0.f);
    } else if (i < n4 + nb + nwbf) {
      const long j = i - n4 - nb;
      wb_f32[j] = __bfloat162float(wb[j]);
    } else if (i < n4 + nb + nwbf + 128L) {
      const long j = i - n4 - nb - nwbf;
      gb_f32[j] = __bfloat162float(gb[j]);
    } else {
      const long j = i - n4 - nb - nwbf - 128L;
      bo_f32[j] = __bfloat162float(bo[j]);
    }
  }
}

}  // namespace tc2_fj_triattn_sm90

extern "C" int tc2_fj_triattn_warmup() {
  return tc2_fj_runtime::warm_devices([](int dev) -> cudaError_t {
    if (!tc2_sm90::encoder()) return cudaErrorInitializationError;
    auto err = tc2_fj_runtime::load_kernels(tc2_fj_triattn_sm90::pack_af2_triattn_sm90_kernel,
                                            tc2_fj_triattn_sm90::compute_any_live_kernel);
    if (err == cudaSuccess) err = tc2_sm90_ta::warmup_core();
    if (err == cudaSuccess) err = tc2_sm90_ta::warmup_mod();
    if (err == cudaSuccess) err = tc2_sm90_ta::warmup_bwd();
    return err;
  });
}

extern "C" int tc2_fj_triattn_is_sm90() { return 1; }
extern "C" int tc2_fj_triattn_slab_count(int L) {
  int dev = 0;
  cudaGetDevice(&dev);
  return tc2_sm90_ta::slab_count(1, L, 4, ((L + 63) / 64) * 64, dev);
}
extern "C" int tc2_fj_triattn_slab_count_ns(int N, int S_pad) {
  int dev = 0;
  cudaGetDevice(&dev);
  return tc2_sm90_ta::slab_count(1, N, 4, S_pad, dev);
}

#ifndef TC2_NO_XLA_FFI
namespace tc2_fj_triattn_sm90_ffi {
using bf = __nv_bfloat16;

static ffi::Error PackImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> wq, ffi::Buffer<ffi::BF16> wk,
    ffi::Buffer<ffi::BF16> wv, ffi::Buffer<ffi::BF16> wg,
    ffi::Buffer<ffi::BF16> wb, ffi::Buffer<ffi::BF16> gb,
    ffi::Buffer<ffi::BF16> bo,
    ffi::ResultBuffer<ffi::BF16> w4,
    ffi::ResultBuffer<ffi::BF16> wb16,
    ffi::ResultBuffer<ffi::F32> wb_f32,
    ffi::ResultBuffer<ffi::F32> gb_f32,
    ffi::ResultBuffer<ffi::F32> bo_f32) {
  tc2_fj_triattn_sm90::pack_af2_triattn_sm90_kernel<<<268, 256, 0, stream>>>(
      (const bf*)wq.typed_data(), (const bf*)wk.typed_data(),
      (const bf*)wv.typed_data(), (const bf*)wg.typed_data(),
      (const bf*)wb.typed_data(), (const bf*)gb.typed_data(), (const bf*)bo.typed_data(),
      (bf*)w4->typed_data(), (bf*)wb16->typed_data(),
      wb_f32->typed_data(), gb_f32->typed_data(), bo_f32->typed_data());
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

static ffi::Error FwdImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> x, ffi::Buffer<ffi::U8> key_mask, ffi::Buffer<ffi::U8> row_valid,
    ffi::Buffer<ffi::BF16> w4, ffi::Buffer<ffi::BF16> wb16,
    ffi::Buffer<ffi::F32> gb_f32, ffi::Buffer<ffi::F32> bo_f32,
    ffi::Buffer<ffi::BF16> wo, ffi::Buffer<ffi::F32> gamma, ffi::Buffer<ffi::F32> beta,
    int32_t transposed, float eps, int32_t add_res,
    ffi::ResultBuffer<ffi::BF16> out,
    ffi::ResultBuffer<ffi::BF16> q_ws,
    ffi::ResultBuffer<ffi::BF16> k_ws,
    ffi::ResultBuffer<ffi::BF16> v_ws,
    ffi::ResultBuffer<ffi::BF16> g_ws,
    ffi::ResultBuffer<ffi::BF16> sbias,
    ffi::ResultBuffer<ffi::BF16> o_ws,
    ffi::ResultBuffer<ffi::F32> lse,
    ffi::ResultBuffer<ffi::S32> flags_ws,
    ffi::ResultBuffer<ffi::S32> sched_ws,
    ffi::ResultBuffer<ffi::S32> fix_ws,
    ffi::ResultBuffer<ffi::S32> any_live_ws) {
  const int L = (int)x.dimensions()[0];
  const int S_pad = (int)sbias->dimensions()[2];
  constexpr float kScale = 0.17677669529663689f;      // 1 / sqrt(32)
  constexpr float kInvScale = 5.656854249492381f;     // sqrt(32)
  tc2_fj_triattn_sm90::compute_any_live_kernel<<<1, 128, 0, stream>>>(key_mask.typed_data(), L, any_live_ws->typed_data());
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));

  err = tc2_sm90_ta::launch_front(
      1, L, S_pad, eps, kInvScale, (int)transposed,
      (const bf*)x.typed_data(), (const bf*)w4.typed_data(), (const bf*)wb16.typed_data(),
      gamma.typed_data(), beta.typed_data(),
      key_mask.typed_data(), any_live_ws->typed_data(),
      (bf*)q_ws->typed_data(), (bf*)k_ws->typed_data(), (bf*)v_ws->typed_data(), (bf*)g_ws->typed_data(),
      (bf*)sbias->typed_data(), stream);
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));

  err = tc2_sm90_ta::launch_core_fwd(
      1, L, 4, S_pad, L, kScale,
      (const bf*)q_ws->typed_data(), (const bf*)k_ws->typed_data(), (const bf*)v_ws->typed_data(),
      (const bf*)sbias->typed_data(),
      (bf*)o_ws->typed_data(), lse->typed_data(),
      flags_ws->typed_data(), sched_ws->typed_data(), fix_ws->typed_data(), stream);
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));

  err = tc2_sm90_ta::launch_tail(
      1, L, S_pad, (int)transposed, add_res != 0,
      (const bf*)g_ws->typed_data(), (const bf*)o_ws->typed_data(), (const bf*)x.typed_data(),
      (const bf*)wo.typed_data(), bo_f32.typed_data(), gb_f32.typed_data(),
      row_valid.typed_data(), (bf*)out->typed_data(), stream);
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

static ffi::Error BwdDxImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> x, ffi::Buffer<ffi::BF16> dout, ffi::Buffer<ffi::U8> row_valid,
    ffi::Buffer<ffi::BF16> w4, ffi::Buffer<ffi::F32> wb_f32, ffi::Buffer<ffi::F32> gb_f32,
    ffi::Buffer<ffi::BF16> wo, ffi::Buffer<ffi::F32> gamma,
    ffi::Buffer<ffi::BF16> q, ffi::Buffer<ffi::BF16> k, ffi::Buffer<ffi::BF16> v,
    ffi::Buffer<ffi::BF16> g, ffi::Buffer<ffi::BF16> sbias,
    ffi::Buffer<ffi::BF16> o, ffi::Buffer<ffi::F32> lse,
    int32_t transposed, float eps, int32_t add_res,
    ffi::ResultBuffer<ffi::BF16> dpair,
    ffi::ResultBuffer<ffi::BF16> dO_ws,
    ffi::ResultBuffer<ffi::BF16> dG_ws,
    ffi::ResultBuffer<ffi::BF16> dq_ws,
    ffi::ResultBuffer<ffi::BF16> dk_ws,
    ffi::ResultBuffer<ffi::BF16> dv_ws,
    ffi::ResultBuffer<ffi::F32> delta_ws,
    ffi::ResultBuffer<ffi::F32> dbias_ws,
    ffi::ResultBuffer<ffi::F32> slab_ws) {
  const int L = (int)x.dimensions()[0];
  const int S_pad = (int)sbias.dimensions()[2];
  constexpr float kScale = 0.17677669529663689f;
  const int P_alloc = (int)slab_ws->dimensions()[0];

  cudaError_t err = tc2_sm90_ta::launch_gate_bwd(
      1, L, S_pad, (int)transposed, add_res != 0,
      (const bf*)dout.typed_data(), (const bf*)g.typed_data(), (const bf*)o.typed_data(),
      (const bf*)wo.typed_data(), gb_f32.typed_data(), row_valid.typed_data(),
      (bf*)dO_ws->typed_data(), (bf*)dG_ws->typed_data(), (bf*)dpair->typed_data(),
      delta_ws->typed_data(), stream);
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));

  err = tc2_sm90_ta::launch_bwd_kv(
      1, L, 4, S_pad, L, kScale,
      (const bf*)q.typed_data(), (const bf*)k.typed_data(), (const bf*)v.typed_data(),
      (const bf*)sbias.typed_data(), (const bf*)dO_ws->typed_data(),
      lse.typed_data(), delta_ws->typed_data(),
      (bf*)dk_ws->typed_data(), (bf*)dv_ws->typed_data(), stream);
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));

  err = tc2_sm90_ta::launch_bwd_q(
      1, L, 4, S_pad, L, kScale,
      (const bf*)q.typed_data(), (const bf*)k.typed_data(), (const bf*)v.typed_data(),
      (const bf*)sbias.typed_data(), (const bf*)dO_ws->typed_data(),
      lse.typed_data(), delta_ws->typed_data(),
      slab_ws->typed_data(), dbias_ws->typed_data(), (bf*)dq_ws->typed_data(), P_alloc, stream);
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));

  err = tc2_sm90_ta::launch_head_bwd(
      1, L, S_pad, eps, (int)transposed, add_res != 0,
      (const bf*)dq_ws->typed_data(), (const bf*)dk_ws->typed_data(),
      (const bf*)dv_ws->typed_data(), (const bf*)dG_ws->typed_data(),
      dbias_ws->typed_data(), (const bf*)x.typed_data(), (const bf*)w4.typed_data(),
      wb_f32.typed_data(), gamma.typed_data(), row_valid.typed_data(),
      (bf*)dpair->typed_data(), stream);
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    FjTriattnPackHandler, PackImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    FjTriattnFwdHandler, FwdImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("transposed").Attr<float>("eps").Attr<int32_t>("add_res")
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::S32>>().Ret<ffi::Buffer<ffi::S32>>()
        .Ret<ffi::Buffer<ffi::S32>>().Ret<ffi::Buffer<ffi::S32>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    FjTriattnBwdDxHandler, BwdDxImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("transposed").Attr<float>("eps").Attr<int32_t>("add_res")
        .Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>());

}  // namespace tc2_fj_triattn_sm90_ffi
#endif
