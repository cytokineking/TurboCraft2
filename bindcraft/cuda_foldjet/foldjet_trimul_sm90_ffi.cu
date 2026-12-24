// Modified by Ariax Bio (2026) for TurboCraft2 FoldJet integration.
// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0 AND Apache-2.0
// Zero-PyTorch JAX XLA FFI wrapper for FoldJet H100 sm_90a WGMMA+TMA TriangleMultiplication (C=128, Hs=128).
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "sm90_runtime.cuh"
#include <cublas_v2.h>
#include "scratch_pool.cuh"
#include <cstdint>
#include <mutex>
#include <unordered_map>

#ifndef TC2_NO_XLA_FFI
#include "xla/ffi/api/c_api.h"
#include "xla/ffi/api/ffi.h"
namespace ffi = xla::ffi;
#endif

namespace tc2_sm90_tm {
cudaError_t warmup_k1k3();
cudaError_t warmup_b1();
cudaError_t warmup_b7();
int max_b7_clusters(int dev, cudaStream_t stream);
cudaError_t launch_k1(
    int L, float eps_in, bool emit_xn,
    const __nv_bfloat16* z, const uint8_t* mask_u8,
    const __nv_bfloat16* w1, const float* gi, const float* bi,
    const float* bg_bias, const float* bp_bias,
    __nv_bfloat16* planes, __nv_bfloat16* xn, cudaStream_t stream);
cudaError_t launch_k3(
    int L, float eps_out, bool add_res,
    const __nv_bfloat16* z, const uint8_t* mask_u8, const __nv_bfloat16* tri,
    const __nv_bfloat16* wo, const __nv_bfloat16* wgo,
    const float* gi, const float* bi, const float* go, const float* bo_ln,
    const float* bo_bias, const float* bgo_bias,
    __nv_bfloat16* out, cudaStream_t stream);
cudaError_t launch_b1(
    int L,
    const __nv_bfloat16* x, const __nv_bfloat16* xn, const __nv_bfloat16* tri,
    const __nv_bfloat16* dy, const __nv_bfloat16* wo, const __nv_bfloat16* wgo,
    const float* go, const float* bo_ln,
    const float* bo_bias, const float* bgo_bias, const uint8_t* mask_u8,
    __nv_bfloat16* dg, __nv_bfloat16* dt, cudaStream_t stream);
cudaError_t launch_b7(
    int L, bool add_res,
    const __nv_bfloat16* x, const __nv_bfloat16* xn,
    const __nv_bfloat16* w1, const __nv_bfloat16* wt5,
    const __nv_bfloat16* dl, const __nv_bfloat16* dr,
    const __nv_bfloat16* dg, const __nv_bfloat16* dy,
    const uint8_t* mask_u8,
    const float* gi, const float* bi,
    const float* bg_bias, const float* bp_bias,
    __nv_bfloat16* dx,
    uint8_t* ring_ws, unsigned* flags_ws, int clusters_alloc, cudaStream_t stream);
}  // namespace tc2_sm90_tm

namespace tc2_fj_trimul_sm90 {

using bf = __nv_bfloat16;

static cudaError_t bmm_bf16(
    cublasHandle_t h, cublasOperation_t opA, cublasOperation_t opB,
    const bf* A, const bf* B, bf* C, int L, int batch) {
  const float alpha = 1.0f, beta = 0.0f;
  const long long stride = (long long)L * (long long)L;
  cublasStatus_t st = cublasGemmStridedBatchedEx(
      h, opA, opB, L, L, L,
      &alpha,
      A, CUDA_R_16BF, L, stride,
      B, CUDA_R_16BF, L, stride,
      &beta,
      C, CUDA_R_16BF, L, stride,
      batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  return (st == CUBLAS_STATUS_SUCCESS) ? cudaSuccess : cudaErrorUnknown;
}

// Pack AF2 TriMul weights for sm_90a (halves already swapped by caller when outgoing=False!):
//   w1      [512, 128] bf16: 8 blocks of 64 rows: [lg(32), lp(32), ..., rg(32), rp(32)]
//   wt5     [5, 128, 128] bf16: [wl^T, wlg^T, wr^T, wrg^T, wgo^T]
//   bg_bias [256] f32: [l_bg(128), r_bg(128)]
//   bp_bias [256] f32: [l_bp(128), r_bp(128)]
//   bo_bias [128] f32
//   bgo_bias [128] f32
__global__ void __launch_bounds__(256) pack_af2_trimul_sm90_kernel(
    const bf* __restrict__ wp, const bf* __restrict__ bp,
    const bf* __restrict__ wg, const bf* __restrict__ bg,
    const bf* __restrict__ bo, const bf* __restrict__ wgo, const bf* __restrict__ bgo,
    bf* __restrict__ w1, bf* __restrict__ wt5,
    float* __restrict__ bg_bias, float* __restrict__ bp_bias,
    float* __restrict__ bo_bias, float* __restrict__ bgo_bias) {
  constexpr long n_w1 = 512L * 128L;
  constexpr long n_wt = 5L * 128L * 128L;
  constexpr long total = n_w1 + n_wt + 256L + 256L + 128L + 128L;
  for (long i = (long)blockIdx.x * 256 + threadIdx.x; i < total; i += (long)gridDim.x * 256) {
    if (i < n_w1) {
      const int row = (int)(i >> 7);
      const int col = (int)(i & 127);
      const int blk = row >> 6;          // 0..7 (0..3 left, 4..7 right)
      const int in_blk = row & 63;       // 0..31 gate, 32..63 proj
      const bool is_gate = (in_blk < 32);
      const int ch = blk * 32 + (in_blk & 31);  // 0..255
      const bf* src = is_gate ? wg : wp;
      w1[i] = src[(long)ch * 128L + col];
    } else if (i < n_w1 + n_wt) {
      const long j = i - n_w1;
      const int t = (int)(j / (128L * 128L));
      const long e = j - (long)t * 128L * 128L;
      const int r = (int)(e >> 7);       // in_ch (0..127)
      const int c = (int)(e & 127);      // out_ch (0..127)
      const bf* src = (t == 0) ? wp : (t == 1) ? wg : (t == 2) ? (wp + 128L * 128L) : (t == 3) ? (wg + 128L * 128L) : wgo;
      wt5[j] = src[(long)c * 128L + r];
    } else if (i < n_w1 + n_wt + 256L) {
      const long j = i - n_w1 - n_wt;
      bg_bias[j] = __bfloat162float(bg[j]);
    } else if (i < n_w1 + n_wt + 512L) {
      const long j = i - n_w1 - n_wt - 256L;
      bp_bias[j] = __bfloat162float(bp[j]);
    } else if (i < n_w1 + n_wt + 640L) {
      const long j = i - n_w1 - n_wt - 512L;
      bo_bias[j] = __bfloat162float(bo[j]);
    } else {
      const long j = i - n_w1 - n_wt - 640L;
      bgo_bias[j] = __bfloat162float(bgo[j]);
    }
  }
}

}  // namespace tc2_fj_trimul_sm90

extern "C" int tc2_fj_trimul_warmup() {
  return tc2_fj_runtime::warm_devices([](int dev) -> cudaError_t {
    if (!tc2_sm90::encoder()) return cudaErrorInitializationError;
    auto err = tc2_fj_runtime::load_kernels(tc2_fj_trimul_sm90::pack_af2_trimul_sm90_kernel);
    if (err == cudaSuccess) err = tc2_sm90_tm::warmup_k1k3();
    if (err == cudaSuccess) err = tc2_sm90_tm::warmup_b1();
    if (err == cudaSuccess) err = tc2_sm90_tm::warmup_b7();
    if (err == cudaSuccess) err = tc2_fj_runtime::ScopedCublasHandle::warmup(dev);
    return err;
  });
}

extern "C" int tc2_fj_trimul_is_sm90() { return 1; }
extern "C" int tc2_fj_trimul_max_b7_clusters() {
  int dev = 0;
  cudaGetDevice(&dev);
  return tc2_sm90_tm::max_b7_clusters(dev, nullptr);
}
extern "C" int tc2_fj_trimul_num_sms() {
  int dev = 0, n = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
  return n > 0 ? n : 1;
}

#ifndef TC2_NO_XLA_FFI
namespace tc2_fj_trimul_sm90_ffi {
using bf = __nv_bfloat16;

static ffi::Error PackImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> wp, ffi::Buffer<ffi::BF16> bp,
    ffi::Buffer<ffi::BF16> wg, ffi::Buffer<ffi::BF16> bg,
    ffi::Buffer<ffi::BF16> bo, ffi::Buffer<ffi::BF16> wgo, ffi::Buffer<ffi::BF16> bgo,
    ffi::ResultBuffer<ffi::BF16> w1,
    ffi::ResultBuffer<ffi::BF16> wt5,
    ffi::ResultBuffer<ffi::F32> bg_bias,
    ffi::ResultBuffer<ffi::F32> bp_bias,
    ffi::ResultBuffer<ffi::F32> bo_bias,
    ffi::ResultBuffer<ffi::F32> bgo_bias) {
  tc2_fj_trimul_sm90::pack_af2_trimul_sm90_kernel<<<580, 256, 0, stream>>>(
      (const bf*)wp.typed_data(), (const bf*)bp.typed_data(),
      (const bf*)wg.typed_data(), (const bf*)bg.typed_data(),
      (const bf*)bo.typed_data(), (const bf*)wgo.typed_data(), (const bf*)bgo.typed_data(),
      (bf*)w1->typed_data(), (bf*)wt5->typed_data(),
      bg_bias->typed_data(), bp_bias->typed_data(),
      bo_bias->typed_data(), bgo_bias->typed_data());
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

static ffi::Error FwdCommon(
    cudaStream_t stream, bool save_xn,
    ffi::Buffer<ffi::BF16> z, ffi::Buffer<ffi::U8> mask,
    ffi::Buffer<ffi::BF16> w1, ffi::Buffer<ffi::BF16> wo, ffi::Buffer<ffi::BF16> wgo,
    ffi::Buffer<ffi::F32> gi, ffi::Buffer<ffi::F32> bi,
    ffi::Buffer<ffi::F32> go, ffi::Buffer<ffi::F32> bo_ln,
    ffi::Buffer<ffi::F32> bg_bias, ffi::Buffer<ffi::F32> bp_bias,
    ffi::Buffer<ffi::F32> bo_bias, ffi::Buffer<ffi::F32> bgo_bias,
    int32_t direction, float eps_in, float eps_out, int32_t add_res,
    bf* out_ptr, bf* planes_ptr, bf* tri_ptr, bf* xn_ptr, void* workspace) {
  const int L = (int)z.dimensions()[0];
  const size_t plane_elems = (size_t)128 * (size_t)L * (size_t)L;
  cudaError_t err = tc2_sm90_tm::launch_k1(
      L, eps_in, save_xn,
      (const bf*)z.typed_data(), mask.typed_data(),
      (const bf*)w1.typed_data(), gi.typed_data(), bi.typed_data(),
      bg_bias.typed_data(), bp_bias.typed_data(),
      planes_ptr, xn_ptr, stream);
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));

  int dev = 0;
  cudaGetDevice(&dev);
  tc2_fj_runtime::ScopedCublasHandle handle(dev, stream, workspace);
  cublasHandle_t h = handle.get();
  if (!h) return ffi::Error::Internal("FoldJet cuBLAS handle or workspace unavailable");
  const bf* A = planes_ptr;
  const bf* B = planes_ptr + plane_elems;
  // Row-major A@B^T (dir=1) <=> col-major B_cm^T @ A_cm.
  // Row-major A^T@B (dir=2) <=> col-major B_cm @ A_cm^T.
  if (direction == 1) {
    err = tc2_fj_trimul_sm90::bmm_bf16(h, CUBLAS_OP_T, CUBLAS_OP_N, B, A, tri_ptr, L, 128);
  } else {
    err = tc2_fj_trimul_sm90::bmm_bf16(h, CUBLAS_OP_N, CUBLAS_OP_T, B, A, tri_ptr, L, 128);
  }
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));

  err = tc2_sm90_tm::launch_k3(
      L, eps_out, add_res != 0,
      (const bf*)z.typed_data(), mask.typed_data(), tri_ptr,
      (const bf*)wo.typed_data(), (const bf*)wgo.typed_data(),
      gi.typed_data(), bi.typed_data(), go.typed_data(), bo_ln.typed_data(),
      bo_bias.typed_data(), bgo_bias.typed_data(),
      out_ptr, stream);
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

static ffi::Error FwdImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> z, ffi::Buffer<ffi::U8> mask,
    ffi::Buffer<ffi::BF16> w1, ffi::Buffer<ffi::BF16> wo, ffi::Buffer<ffi::BF16> wgo,
    ffi::Buffer<ffi::F32> gi, ffi::Buffer<ffi::F32> bi,
    ffi::Buffer<ffi::F32> go, ffi::Buffer<ffi::F32> bo_ln,
    ffi::Buffer<ffi::F32> bg_bias, ffi::Buffer<ffi::F32> bp_bias,
    ffi::Buffer<ffi::F32> bo_bias, ffi::Buffer<ffi::F32> bgo_bias,
    int32_t direction, float eps_in, float eps_out, int32_t add_res,
    ffi::ResultBuffer<ffi::BF16> out,
    ffi::ResultBuffer<ffi::BF16> planes,
    ffi::ResultBuffer<ffi::BF16> tri,
    ffi::ResultBuffer<ffi::BF16> xn,
    std::optional<ffi::ResultBuffer<ffi::U8>> blas_ws) {
  if (blas_ws && (*blas_ws)->size_bytes() < tc2_fj_runtime::kCublasWsBytes)
    return ffi::Error::InvalidArgument("Invalid FoldJet command-buffer workspace or mode");
  void* workspace = blas_ws ? (*blas_ws)->typed_data() : nullptr;
  return FwdCommon(stream, true, z, mask, w1, wo, wgo, gi, bi, go, bo_ln, bg_bias, bp_bias, bo_bias, bgo_bias,
                   direction, eps_in, eps_out, add_res,
                   (bf*)out->typed_data(), (bf*)planes->typed_data(), (bf*)tri->typed_data(), (bf*)xn->typed_data(), workspace);
}

static ffi::Error FwdNoSaveImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> z, ffi::Buffer<ffi::U8> mask,
    ffi::Buffer<ffi::BF16> w1, ffi::Buffer<ffi::BF16> wo, ffi::Buffer<ffi::BF16> wgo,
    ffi::Buffer<ffi::F32> gi, ffi::Buffer<ffi::F32> bi,
    ffi::Buffer<ffi::F32> go, ffi::Buffer<ffi::F32> bo_ln,
    ffi::Buffer<ffi::F32> bg_bias, ffi::Buffer<ffi::F32> bp_bias,
    ffi::Buffer<ffi::F32> bo_bias, ffi::Buffer<ffi::F32> bgo_bias,
    int32_t direction, float eps_in, float eps_out, int32_t add_res,
    ffi::ResultBuffer<ffi::BF16> out,
    ffi::ResultBuffer<ffi::BF16> planes_ws,
    ffi::ResultBuffer<ffi::BF16> tri_ws,
    std::optional<ffi::ResultBuffer<ffi::U8>> blas_ws) {
  if (blas_ws && (*blas_ws)->size_bytes() < tc2_fj_runtime::kCublasWsBytes)
    return ffi::Error::InvalidArgument("Invalid FoldJet command-buffer workspace or mode");
  void* workspace = blas_ws ? (*blas_ws)->typed_data() : nullptr;
  return FwdCommon(stream, false, z, mask, w1, wo, wgo, gi, bi, go, bo_ln, bg_bias, bp_bias, bo_bias, bgo_bias,
                   direction, eps_in, eps_out, add_res,
                   (bf*)out->typed_data(), (bf*)planes_ws->typed_data(), (bf*)tri_ws->typed_data(), nullptr, workspace);
}

static ffi::Error BwdDxImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> z, ffi::Buffer<ffi::BF16> dy, ffi::Buffer<ffi::U8> mask,
    ffi::Buffer<ffi::BF16> w1, ffi::Buffer<ffi::BF16> wt5,
    ffi::Buffer<ffi::BF16> wo, ffi::Buffer<ffi::BF16> wgo,
    ffi::Buffer<ffi::F32> gi, ffi::Buffer<ffi::F32> bi,
    ffi::Buffer<ffi::F32> go, ffi::Buffer<ffi::F32> bo_ln,
    ffi::Buffer<ffi::F32> bg_bias, ffi::Buffer<ffi::F32> bp_bias,
    ffi::Buffer<ffi::F32> bo_bias, ffi::Buffer<ffi::F32> bgo_bias,
    ffi::Buffer<ffi::BF16> planes, ffi::Buffer<ffi::BF16> tri, ffi::Buffer<ffi::BF16> xn,
    int32_t direction, int32_t add_res,
    ffi::ResultBuffer<ffi::BF16> dx,
    ffi::ResultBuffer<ffi::BF16> dg_ws,
    ffi::ResultBuffer<ffi::BF16> dt_ws,
    ffi::ResultBuffer<ffi::BF16> dl_ws,
    ffi::ResultBuffer<ffi::BF16> dr_ws,
    ffi::ResultBuffer<ffi::U8> ring_ws,
    ffi::ResultBuffer<ffi::U32> flags_ws,
    std::optional<ffi::ResultBuffer<ffi::U8>> blas_ws) {
  if (blas_ws && (*blas_ws)->size_bytes() < tc2_fj_runtime::kCublasWsBytes)
    return ffi::Error::InvalidArgument("Invalid FoldJet command-buffer workspace or mode");
  void* workspace = blas_ws ? (*blas_ws)->typed_data() : nullptr;
  const int L = (int)z.dimensions()[0];
  const size_t plane_elems = (size_t)128 * (size_t)L * (size_t)L;
  cudaError_t err = tc2_sm90_tm::launch_b1(
      L, (const bf*)z.typed_data(), (const bf*)xn.typed_data(), (const bf*)tri.typed_data(),
      (const bf*)dy.typed_data(), (const bf*)wo.typed_data(), (const bf*)wgo.typed_data(),
      go.typed_data(), bo_ln.typed_data(), bo_bias.typed_data(), bgo_bias.typed_data(),
      mask.typed_data(),
      (bf*)dg_ws->typed_data(), (bf*)dt_ws->typed_data(), stream);
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));

  int dev = 0;
  cudaGetDevice(&dev);
  tc2_fj_runtime::ScopedCublasHandle handle(dev, stream, workspace);
  cublasHandle_t h = handle.get();
  if (!h) return ffi::Error::Internal("FoldJet cuBLAS handle or workspace unavailable");
  const bf* A = (const bf*)planes.typed_data();
  const bf* B = A + plane_elems;
  const bf* dt = (const bf*)dt_ws->typed_data();
  bf* dl = (bf*)dl_ws->typed_data();
  bf* dr = (bf*)dr_ws->typed_data();
  if (direction == 1) {
    // Outgoing: dl = dt @ B (col: B_cm @ dt_cm), dr = dt^T @ A (col: A_cm @ dt_cm^T)
    err = tc2_fj_trimul_sm90::bmm_bf16(h, CUBLAS_OP_N, CUBLAS_OP_N, B, dt, dl, L, 128);
    if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
    err = tc2_fj_trimul_sm90::bmm_bf16(h, CUBLAS_OP_N, CUBLAS_OP_T, A, dt, dr, L, 128);
  } else {
    // Incoming: dl = B @ dt^T (col: dt_cm^T @ B_cm), dr = A @ dt (col: dt_cm @ A_cm)
    err = tc2_fj_trimul_sm90::bmm_bf16(h, CUBLAS_OP_T, CUBLAS_OP_N, dt, B, dl, L, 128);
    if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
    err = tc2_fj_trimul_sm90::bmm_bf16(h, CUBLAS_OP_N, CUBLAS_OP_N, dt, A, dr, L, 128);
  }
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));

  const int clusters_alloc = (int)ring_ws->dimensions()[0];
  err = tc2_sm90_tm::launch_b7(
      L, add_res != 0,
      (const bf*)z.typed_data(), (const bf*)xn.typed_data(),
      (const bf*)w1.typed_data(), (const bf*)wt5.typed_data(),
      dl, dr, (const bf*)dg_ws->typed_data(), (const bf*)dy.typed_data(),
      mask.typed_data(),
      gi.typed_data(), bi.typed_data(),
      bg_bias.typed_data(), bp_bias.typed_data(),
      (bf*)dx->typed_data(),
      ring_ws->typed_data(), flags_ws->typed_data(), clusters_alloc, stream);
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    FjTrimulPackHandler, PackImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    FjTrimulFwdHandler, FwdImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("direction").Attr<float>("eps_in").Attr<float>("eps_out").Attr<int32_t>("add_res")
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .OptionalRet<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    FjTrimulFwdNoSaveHandler, FwdNoSaveImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("direction").Attr<float>("eps_in").Attr<float>("eps_out").Attr<int32_t>("add_res")
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::BF16>>()
        .OptionalRet<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    FjTrimulBwdDxHandler, BwdDxImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Attr<int32_t>("direction").Attr<int32_t>("add_res")
        .Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::U8>>().Ret<ffi::Buffer<ffi::U32>>()
        .OptionalRet<ffi::Buffer<ffi::U8>>());

}  // namespace tc2_fj_trimul_sm90_ffi
#endif
