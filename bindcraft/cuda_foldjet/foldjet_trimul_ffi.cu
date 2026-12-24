// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0 AND MIT
// Zero-PyTorch XLA FFI & C-ABI wrapper around FoldJet Engine's MIT-licensed
// sm_80/sm_120a wide TriangleMultiplication CUDA kernels (Copyright (c) 2026 Sanggeun Park).
// See THIRD_PARTY_LICENSE_FOLDJET_MIT.txt.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>

#include "kernel_runtime.cuh"
#include "scratch_pool.cuh"
#ifdef TC2_SM120
#include "tc2_cublaslt_sm120.cuh"
#endif
#include "vendor/trimul_sm80/wide_k1.cuh"
#include "vendor/trimul_sm80/wide_k3.cuh"
#include "vendor/trimul_sm80/wide_rows.cuh"
#include "vendor/trimul_sm80/wide_bwd.cuh"
#include "vendor/trimul_sm80/wide_k1b.cuh"
#include "vendor/trimul_sm80/contract_tuned_core.cuh"

#ifndef TC2_NO_XLA_FFI
#include "xla/ffi/api/c_api.h"
#include "xla/ffi/api/ffi.h"
namespace ffi = xla::ffi;
#endif

namespace tc2_fj_trimul {

using bf = __nv_bfloat16;

// Per-device cached SM count.
static int get_num_sms(int dev) { return tc2_fj_runtime::sm_count(dev); }

static int get_device() {
  int dev = 0;
  cudaGetDevice(&dev);
  return dev;
}

static inline int rows_per_pass_bf16(int D) {
  const int g = D / 8;
  const int lpr = g < 32 ? g : 32;
  return 8 * (32 / lpr);
}

static inline int gate_bwd_blocks_bf16(int T, int D, int nsm) {
  const int rpp = rows_per_pass_bf16(D);
  return std::max(1, std::min((T + rpp - 1) / rpp, 4 * nsm));
}

static inline int lnin_bwd_blocks_bf16(int T, int D, int nsm) {
  const int rpp = 2 * rows_per_pass_bf16(D);
  return std::max(1, std::min((T + rpp - 1) / rpp, 4 * nsm));
}

// Each grid-stride CTA writes one row of 2*D floats. XLA may have sized
// the two partial buffers on a different device from the one launching.
struct PartialCapacity {
  size_t gate_bytes, lnin_bytes;

  static int blocks(int requested, size_t bytes, int D) {
    return static_cast<int>(std::min<size_t>(requested, bytes / (2 * D * sizeof(float))));
  }
};

// AF2-Multimer biased weight packer (matching FoldJet's wide_rows.cuh layout,
// plus additive projection/gate/output/output-gate biases folded directly into
// vb, eo, eg, and producing contiguous wo_t for fast SM120 cuBLAS dor GEMM).
//
// Inputs:
//   wp [2*Hs, D] bf16 (projection weights transposed to [out, in]; caller swaps halves for incoming!)
//   bp [2*Hs]    bf16 (projection bias; caller swaps halves for incoming!)
//   wg_in [2*Hs, D] bf16 (gate weights transposed to [out, in]; caller swaps halves for incoming!)
//   bg_in [2*Hs]    bf16 (gate bias; caller swaps halves for incoming!)
//   wo [D, Hs]   bf16 (output_projection weights transposed to [out, in])
//   bo [D]       bf16 (output_projection bias)
//   wgo [D, D]   bf16 (gating_linear weights transposed to [out, in])
//   bgo [D]      bf16 (gating_linear bias)
//   gi, bi [D]   fp32 (left_norm_input scale/offset)
//   go, bo_ln [Hs] fp32 (center_norm scale/offset)
__global__ void __launch_bounds__(256) pack_af2_trimul_kernel(
    const bf* __restrict__ wp, const bf* __restrict__ bp,
    const bf* __restrict__ wg_in, const bf* __restrict__ bg_in,
    const bf* __restrict__ wo, const bf* __restrict__ bo,
    const bf* __restrict__ wgo, const bf* __restrict__ bgo,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ go, const float* __restrict__ bo_ln,
    bf* __restrict__ w1, float* __restrict__ vs, float* __restrict__ vb,
    bf* __restrict__ wo3, float* __restrict__ so, float* __restrict__ eo,
    bf* __restrict__ wg3, float* __restrict__ sg, float* __restrict__ eg,
    bf* __restrict__ wdx, bf* __restrict__ wo_t, float* __restrict__ spx,
    int Hs, int D, int Hc) {
  const int item = (int)(blockIdx.x * 8 + (threadIdx.x >> 5));
  const int lane = threadIdx.x & 31;
  if (item < 4 * Hs) {
    // Packed row r = 16*j + i -> plane channel pc = 8*j + (i & 7), gate if i < 8 else proj.
    const int r = item;
    const int j = r >> 4;
    const int i = r & 15;
    const int pc = 8 * j + (i & 7);
    const bool is_gate = (i < 8);
    const bf* src = is_gate ? (wg_in + (size_t)pc * D) : (wp + (size_t)pc * D);
    const float bias_add = __bfloat162float(is_gate ? bg_in[pc] : bp[pc]);
    float s = 0.f, b = 0.f;
    for (int k = lane; k < D; k += 32) {
      const float w = __bfloat162float(src[k]);
      const float h = a100::round_bf16f(0.5f * w * gi[k]);
      w1[(size_t)r * D + k] = __float2bfloat16_rn(h);
      wdx[(size_t)r * D + k] = __float2bfloat16_rn(w);
      s += h;
      b = fmaf(w, bi[k], b);
    }
    s = a100::warp_sum(s);
    b = a100::warp_sum(b);
    if (lane == 0) {
      vs[r] = s;
      vb[r] = 0.5f * (b + bias_add);
    }
  } else if (item < 4 * Hs + D) {
    const int n = item - 4 * Hs;
    const float bias_add = __bfloat162float(bo[n]);
    float s = 0.f, b = 0.f, sx = 0.f;
    for (int k = lane; k < Hc; k += 32) {
      const float w = __bfloat162float(wo[(size_t)n * Hc + k]);
      const float h = a100::round_bf16f(0.5f * w * go[k]);
      wo3[(size_t)n * Hc + k] = __float2bfloat16_rn(h);
      wo_t[(size_t)k * D + n] = __float2bfloat16_rn(w);
      s += h;
      b = fmaf(w, bo_ln[k], b);
      sx = fmaf(w, go[k], sx);
    }
    s = a100::warp_sum(s);
    b = a100::warp_sum(b);
    sx = a100::warp_sum(sx);
    if (lane == 0) {
      so[n] = s;
      eo[n] = 0.5f * (b + bias_add);
      spx[n] = sx;
    }
  } else if (item < 4 * Hs + 2 * D) {
    const int n = item - 4 * Hs - D;
    const float bias_add = __bfloat162float(bgo[n]);
    float s = 0.f, b = 0.f;
    for (int k = lane; k < D; k += 32) {
      const float w = __bfloat162float(wgo[(size_t)n * D + k]);
      const float h = a100::round_bf16f(0.5f * w * gi[k]);
      wg3[(size_t)n * D + k] = __float2bfloat16_rn(h);
      wdx[(size_t)(4 * Hs + n) * D + k] = __float2bfloat16_rn(w);
      s += h;
      b = fmaf(w, bi[k], b);
    }
    s = a100::warp_sum(s);
    b = a100::warp_sum(b);
    if (lane == 0) {
      sg[n] = s;
      eg[n] = 0.5f * (b + bias_add);
    }
  }
}

// Compute epx[n] = 2 * eo[n] on device (tiny kernel, 128 elements)
__global__ void scale2_kernel(const float* __restrict__ in, float* __restrict__ out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = 2.0f * in[i];
}

// Plane contraction: out[c] = op(a[c]) @ op(b[c]), mode 0 NT, 1 TN, 2 NN, 3 TT.
static cudaError_t contract_planes(
    int mode, const bf* a, const bf* b, bf* out, int ch, int L, cudaStream_t stream, int lt_mode,
    cublasHandle_t caller_handle, void* workspace) {
  const int tile_cfg = a100_contract::sm120_tile_for(mode, ch, L);
  if (lt_mode != 2 && tile_cfg >= 0 && (L % 32 == 0)) {
    return a100_contract::run(a, b, out, L, ch, 0, mode, tile_cfg, 0, stream);
  }
  // Fallback: cuBLAS strided batched GEMM (thread-safe per-(dev, stream) handle).
  // Row-major C = opA(A) @ opB(B) <=> col-major C^T = opB_cm(B^T) @ opA_cm(A^T)
  // Backward already owns a lease. Taking it again for a non-tiled length
  // such as 208 would deadlock a stream during graph recording.
  std::optional<tc2_fj_runtime::ScopedCublasHandle> owned;
  if (!caller_handle) {
    owned.emplace(get_device(), stream, workspace);
    caller_handle = owned->get();
  }
  if (!caller_handle) return cudaErrorInitializationError;
  cublasOperation_t opB = (mode == 0 || mode == 3) ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasOperation_t opA = (mode == 1 || mode == 3) ? CUBLAS_OP_T : CUBLAS_OP_N;
  const float alpha = 1.0f, beta = 0.0f;
#ifdef TC2_SM120
  if (lt_mode && tc2_lt::lt_gemm_bf16(opB, opA, L, L, L, ch, b, L, a, L, out, L, stream) == cudaSuccess)
    return cudaSuccess;
#endif
  const long long stride = (long long)L * L;
  cublasStatus_t st = cublasGemmStridedBatchedEx(
      caller_handle, opB, opA, L, L, L,
      &alpha, b, CUDA_R_16BF, L, stride,
      a, CUDA_R_16BF, L, stride,
      &beta, out, CUDA_R_16BF, L, stride,
      ch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  return st == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorLaunchFailure;
}

static cudaError_t gemm_bf16_bf16(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k, const bf* A, int lda, const bf* B, int ldb, bf* C, int ldc,
    cudaStream_t stream, int lt_mode) {
#ifdef TC2_SM120
  if (lt_mode && tc2_lt::lt_gemm_bf16(transa, transb, m, n, k, 1, A, lda, B, ldb, C, ldc, stream) == cudaSuccess)
    return cudaSuccess;
#endif
  const float alpha = 1.0f, beta = 0.0f;
  cublasStatus_t st = cublasGemmEx(
      handle, transa, transb, m, n, k,
      &alpha, A, CUDA_R_16BF, lda,
      B, CUDA_R_16BF, ldb,
      &beta, C, CUDA_R_16BF, ldc,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  return st == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorLaunchFailure;
}

static cudaError_t gemm_tk_f32(
    cublasHandle_t handle, const bf* A, int lda, const bf* B, int ldb,
    float* C, int ldc, int T, int M, int N, float* scratch_partials) {
  // Computes C [M, N] row-major = A^T [M, T] @ B [T, N] in FP32, matching FoldJet's _gemm_tk.
  // Col-major: C^T [N, M] = B^T [N, T] @ A [T, M].
  int splits = 1;
  for (int c : {32, 16, 8, 4, 2}) {
    if (T % c == 0 && T / c >= 256) { splits = c; break; }
  }
  const float alpha = 1.0f, beta = 0.0f;
  if (splits == 1 || scratch_partials == nullptr) {
    cublasStatus_t st = cublasGemmEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_T, N, M, T,
        &alpha, B, CUDA_R_16BF, ldb,
        A, CUDA_R_16BF, lda,
        &beta, C, CUDA_R_32F, ldc,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    return st == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorLaunchFailure;
  }
  const int kc = T / splits;
  cublasStatus_t st = cublasGemmStridedBatchedEx(
      handle, CUBLAS_OP_N, CUBLAS_OP_T, N, M, kc,
      &alpha, B, CUDA_R_16BF, ldb, (long long)kc * ldb,
      A, CUDA_R_16BF, lda, (long long)kc * lda,
      &beta, scratch_partials, CUDA_R_32F, N, (long long)M * N,
      splits, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  if (st != CUBLAS_STATUS_SUCCESS) return cudaErrorLaunchFailure;
  // Reduce splits -> C via colsum_kernel (already compiled from wide_bwd.cuh).
  cudaStream_t stream = nullptr;
  cublasGetStream(handle, &stream);
  a100::colsum_kernel<<<(M * N + 31) / 32, 256, 0, stream>>>(scratch_partials, C, splits, M * N);
  return cudaGetLastError();
}

static cudaError_t launch_trimul_pack(
    const bf* wp, const bf* bp, const bf* wg_in, const bf* bg_in,
    const bf* wo, const bf* bo, const bf* wgo, const bf* bgo,
    const float* gi, const float* bi, const float* go, const float* bo_ln,
    bf* w1, float* vs, float* vb,
    bf* wo3, float* so, float* eo,
    bf* wg3, float* sg, float* eg,
    bf* wdx, bf* wo_t, float* spx, float* eo2,
    int Hs, int D, cudaStream_t stream) {
  const int items = 4 * Hs + 2 * D;
  pack_af2_trimul_kernel<<<(items + 7) / 8, 256, 0, stream>>>(
      wp, bp, wg_in, bg_in, wo, bo, wgo, bgo, gi, bi, go, bo_ln,
      w1, vs, vb, wo3, so, eo, wg3, sg, eg, wdx, wo_t, spx, Hs, D, Hs);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;
  scale2_kernel<<<(D + 255) / 256, 256, 0, stream>>>(eo, eo2, D);
  return cudaGetLastError();
}

// Forward pass for D=128, Hs=128, BF16, square LxL (L % 16 == 0).
// direction: 1=outgoing (A @ B^T), 2=incoming (A^T @ B).
// save_train: if true, writes planes, x, st_in, st_out, ps (and gs if gs != nullptr).
static cudaError_t launch_trimul_fwd(
    const bf* z, const uint8_t* mask,
    const bf* w1, const float* vs, const float* vb,
    const bf* wo3, const float* so, const float* eo,
    const bf* wg3, const float* sg, const float* eg,
    bf* out, bf* planes, bf* x, float* st_in, float* st_out, bf* ps, bf* gs,
    int L, int direction, float eps_in, float eps_out, bool save_train, bool add_res,
    cudaStream_t stream, int lt_mode = 0, void* workspace = nullptr,
    const uint8_t* keep_u8 = nullptr, const float* kr_ptr = nullptr) {
  constexpr int D = 128, Hs = 128, ncol = 4 * Hs;
  const int T = L * L;
  if (!mask || L <= 0 || (L % 16) != 0 || (T % 128) != 0) return cudaErrorInvalidValue;
  if (direction != 1 && direction != 2) return cudaErrorInvalidValue;

  {
    cudaError_t e;
    e = tc2_fj_runtime::set_smem((const void*)a100::k1w_kernel<true, false, true>, a100::K1W_STATS_SMEM, stream);
    if (e != cudaSuccess) return e;
    e = tc2_fj_runtime::set_smem((const void*)a100::k3w_kernel<128, true>, a100::K3wCfg<128>::SMEM_X, stream);
    if (e != cudaSuccess) return e;
#ifdef MWE_SM120
    e = tc2_fj_runtime::set_smem((const void*)a100::k3w_kernel<64, true, 4, false, true>, a100::K3wCfg<64, 4, true>::SMEM_X, stream);
    if (e != cudaSuccess) return e;
#endif
  }

  // 1) K1w with in-loop LayerNorm_in statistics (zero separate stats_rows kernel!)
  a100::K1wParams kp{};
  kp.z = z;
  kp.w1 = w1;
  kp.vs = vs;
  kp.vb = vb;
  kp.st = nullptr;
  kp.stw = reinterpret_cast<float2*>(st_in);
  kp.eps = eps_in;
  kp.mask = mask;
  kp.planes = planes;
  kp.T = T; kp.L = L; kp.D = D; kp.ncol = ncol; kp.tr = 0;
  a100::k1w_kernel<true, false, true><<<(T / 128) * (ncol / 128), 128, a100::K1W_STATS_SMEM, stream>>>(kp);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  // 2) Contraction (NT for outgoing, TN for incoming)
  const bf* a_pl = planes;
  const bf* b_pl = planes + (size_t)Hs * T;
  const int mode = (direction == 1) ? 0 : 1;
  err = contract_planes(mode, a_pl, b_pl, x, Hs, L, stream, lt_mode, nullptr, workspace);
  if (err != cudaSuccess) return err;

  // 3) K3w with fused LayerNorm_out statistics, output projection, gate, residual add
  a100::K3wParams k3p{};
  k3p.mask = mask;
  k3p.x = x;
  k3p.z = z;
  k3p.wo = wo3;
  k3p.wg = wg3;
  k3p.so = so; k3p.eo = eo; k3p.sg = sg; k3p.eg = eg;
  k3p.sto = nullptr;
  k3p.stw = reinterpret_cast<float2*>(st_out);
  k3p.eps = eps_out;
  k3p.no_res = add_res ? 0 : 1;
  k3p.sti = reinterpret_cast<const float2*>(st_in);
  k3p.ds = nullptr;
  k3p.keep_u8 = keep_u8;
  k3p.kr_ptr = kr_ptr;
  k3p.out = out;
  k3p.ps = save_train ? ps : nullptr;
  k3p.gs = (save_train && gs != nullptr) ? gs : nullptr;
  k3p.T = T; k3p.L = L; k3p.D = D; k3p.Hc = Hs;
#ifdef MWE_SM120
  if (!save_train) {
    a100::k3w_kernel<64, true, 4, false, true><<<(T / 128) * 2, a100::K3wCfg<64, 4, true>::NTHR, a100::K3wCfg<64, 4, true>::SMEM_X, stream>>>(k3p);
    return cudaGetLastError();
  }
#endif
  a100::k3w_kernel<128, true><<<(T / 128) * (D / 128), a100::K3wCfg<128>::NTHR, a100::K3wCfg<128>::SMEM_X, stream>>>(k3p);
  return cudaGetLastError();
}

// Input-only (dW-stripped!) backward pass for D=128, Hs=128, BF16.
// Scratch workspace layout provided by caller (sizes in elements):
//   dpr [T, 128] bf16, dcat [T, 640] bf16, dor [128, T] bf16, dt [128, T] bf16,
//   dplanes [256, T] bf16, dxn [T, 128] bf16, s12 [T, 2] f32,
//   part_gb [nb_gb, 256] f32, part_o [T/256, 256] f32, part_i [nb_li, 256] f32
// Optional gs_in: if nullptr, recomputes g' using xn [T, 128] and wg_raw [128, 128] (passed as wdx + 4*Hs*D).
static cudaError_t launch_trimul_bwd_dx(
    const bf* z, const bf* dy, const uint8_t* mask,
    const bf* w1, const float* vs, const float* vb,
    const bf* wdx, const bf* wo_t, const bf* wg3_unscaled,
    const float* gi, const float* bi, const float* go,
    const float* eo2, const float* spx,
    const bf* planes, const bf* x, const float* st_in, const float* st_out,
    const bf* ps, const bf* gs_in,
    bf* dx,
    // scratch
    bf* dpr, bf* dcat, bf* dor, bf* dt, bf* dplanes, bf* dxn,
    float* s12, float* part_gb, float* part_o, float* part_i, PartialCapacity capacity,
    // optional recompute / dW bench buffers (may be nullptr)
    bf* xn_buf, bf* gs_buf, float* dw_out_g, float* dw_out_1, float* dw_partials,
    int L, int direction, bool include_dw, int dxn_mode, bool add_res,
    cudaStream_t stream, int lt_mode = 0, void* workspace = nullptr,
    const uint8_t* keep_u8 = nullptr, const float* kr_ptr = nullptr) {
  constexpr int D = 128, Hs = 128, ncol = 4 * Hs, Kcat = ncol + D;
  const int T = L * L;
  if (!mask || L <= 0 || (L % 16) != 0 || (T % 256) != 0) return cudaErrorInvalidValue;
  if (direction != 1 && direction != 2) return cudaErrorInvalidValue;

  int dev = get_device();
  const int nsm = get_num_sms(dev);
  const int nb_gb = PartialCapacity::blocks(gate_bwd_blocks_bf16(T, D, nsm), capacity.gate_bytes, D);
  const int nb_li = PartialCapacity::blocks(lnin_bwd_blocks_bf16(T, D, nsm), capacity.lnin_bytes, D);
  if (!nb_gb || !nb_li) return cudaErrorInvalidValue;
  tc2_fj_runtime::ScopedCublasHandle ch(dev, stream, workspace);
  cublasHandle_t handle = ch.get();
  if (!handle) return cudaErrorInitializationError;

  {
    cudaError_t e = tc2_fj_runtime::set_smem((const void*)a100::k1wb_kernel, a100::K1WB_SMEM, stream);
    if (e != cudaSuccess) return e;
  }

  // Optional: recompute g' = 0.5 * (LN_in(z) @ W_g^T) if gs_in was not saved.
  const bf* gs = gs_in;
  if (gs == nullptr) {
    if (xn_buf == nullptr || gs_buf == nullptr || wg3_unscaled == nullptr) return cudaErrorInvalidValue;
    a100::ln_apply_kernel<D, a100::Bf16><<<nsm * 8, 256, 0, stream>>>(
        z, reinterpret_cast<const float2*>(st_in), gi, bi, xn_buf, T);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    // Note: wg3_unscaled is 0.5 * W_g (bf16 [D, D]), exact in bf16.
    // Row-major gs [T, D] = xn [T, D] @ (0.5*W_g)^T => col-major gs^T [D, T] = (0.5*W_g)^T [D, D] @ xn^T [D, T]
    err = gemm_bf16_bf16(handle, CUBLAS_OP_T, CUBLAS_OP_N, D, T, D, wg3_unscaled, D, xn_buf, D, gs_buf, D, stream, lt_mode);
    if (err != cudaSuccess) return err;
    gs = gs_buf;
  }

  // 1) gate_bwd -> dpr [T, D], dg -> dcat[:, 4*Hs:], s12 [T, 2]
  a100::gate_bwd_kernel<D, a100::Bf16><<<nb_gb, 256, 0, stream>>>(
      dy, ps, gs, nullptr, spx, eo2, reinterpret_cast<const float2*>(st_out),
      dpr, dcat + ncol, Kcat, reinterpret_cast<float2*>(s12), part_gb, T, mask, L,
      keep_u8, kr_ptr);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  // 2) dor [Hs, T] = W_o^T [Hs, D] @ dpr^T [D, T]
  // Using contiguous wo_t [Hs, D] row-major (col-major [D, Hs] storing W_o):
  // col-major dor^T [T, Hs] = dpr^T^T [T, D] @ W_o [D, Hs]
  err = gemm_bf16_bf16(handle, CUBLAS_OP_T, CUBLAS_OP_N, T, Hs, D, dpr, D, wo_t, D, dor, T, stream, lt_mode);
  if (err != cudaSuccess) return err;

  // 3) lnout_bwd -> dt [Hs, T] (zeroes dt on dead pair entries to block NaN*0 leak in contract_bwd)
  a100::lnout_bwd_kernel<a100::Bf16><<<dim3(T / 256, Hs / a100::LOB_CH), 256, 0, stream>>>(
      dor, x, reinterpret_cast<const float2*>(st_out), reinterpret_cast<const float2*>(s12),
      go, dt, part_o, T, Hs, mask, L);
  err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  // Optional dW bench: G [D, Hs] = dpr^T [D, T] @ x^T [T, Hs] (x is [Hs, T] channel-major!)
  // CM: G^T [Hs, D] = x [Hs, T] @ dpr [T, D] => OP_T on RM(x) [Hs, T], OP_T on RM(dpr) [T, D]
  if (include_dw && dw_out_g != nullptr) {
    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_T, Hs, D, T,
        &alpha, x, CUDA_R_16BF, T,
        dpr, CUDA_R_16BF, D,
        &beta, dw_out_g, CUDA_R_32F, Hs,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) return cudaErrorLaunchFailure;
  }

  // 4) Contraction backward -> dplanes [2*Hs, T]
  const bf* a_pl = planes;
  const bf* b_pl = planes + (size_t)Hs * T;
  bf* da_pl = dplanes;
  bf* db_pl = dplanes + (size_t)Hs * T;
  if (direction == 1) {
    // outgoing: X = A @ B^T => dA = dX @ B (NN), dB = dX^T @ A (TN)
    err = contract_planes(2, dt, b_pl, da_pl, Hs, L, stream, lt_mode, handle, workspace);
    if (err != cudaSuccess) return err;
    err = contract_planes(1, dt, a_pl, db_pl, Hs, L, stream, lt_mode, handle, workspace);
    if (err != cudaSuccess) return err;
  } else {
    // incoming: X = A^T @ B => dA = B @ dX^T (NT), dB = A @ dX (NN)
    err = contract_planes(0, b_pl, dt, da_pl, Hs, L, stream, lt_mode, handle, workspace);
    if (err != cudaSuccess) return err;
    err = contract_planes(2, a_pl, dt, db_pl, Hs, L, stream, lt_mode, handle, workspace);
    if (err != cudaSuccess) return err;
  }

  // 5) k1wb -> dcat[:, :4*Hs]
  a100::K1wbParams bp{};
  bp.z = z; bp.w1 = w1; bp.vs = vs; bp.vb = vb;
  bp.st = reinterpret_cast<const float2*>(st_in);
  bp.mask = mask;
  bp.da = dplanes;
  bp.dpre = dcat;
  bp.T = T; bp.L = L; bp.D = D; bp.ncol = ncol; bp.ldd = Kcat;
  a100::k1wb_kernel<<<(T / 128) * (ncol / 128), 128, a100::K1WB_SMEM, stream>>>(bp);
  err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  // Optional dW bench: dw1 = dcat^T @ xn [640, 128]
  if (include_dw && dw_out_1 != nullptr && xn_buf != nullptr) {
    if (gs_in != nullptr) {
      a100::ln_apply_kernel<D, a100::Bf16><<<nsm * 8, 256, 0, stream>>>(
          z, reinterpret_cast<const float2*>(st_in), gi, bi, xn_buf, T);
    }
    err = gemm_tk_f32(handle, dcat, Kcat, xn_buf, D, dw_out_1, D, T, Kcat, D, dw_partials);
    if (err != cudaSuccess) return err;
  }

  // 6) dxn [T, D] = dcat [T, 640] @ wdx [640, D]
  // dxn_mode: 0=plain NN, 1=b4 strided-batched (FoldJet SM120 tuning)
  if (dxn_mode == 1 && (T % 4 == 0)) {
    const int tc = T / 4;
    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_N, D, tc, Kcat,
        &alpha, wdx, CUDA_R_16BF, D, 0,
        dcat, CUDA_R_16BF, Kcat, (long long)tc * Kcat,
        &beta, dxn, CUDA_R_16BF, D, (long long)tc * D,
        4, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) return cudaErrorLaunchFailure;
  } else {
    err = gemm_bf16_bf16(handle, CUBLAS_OP_N, CUBLAS_OP_N, D, T, Kcat, wdx, D, dcat, Kcat, dxn, D, stream, lt_mode);
    if (err != cudaSuccess) return err;
  }

  // 7) lnin_bwd -> dx [T, D] (includes residual dy + dx_ln when add_res=true)
  a100::lnin_bwd_kernel<D, a100::Bf16><<<nb_li, 256, 0, stream>>>(
      dxn, z, dy, reinterpret_cast<const float2*>(st_in), gi, dx, part_i, T, mask, L, add_res ? 1 : 0);
  return cudaGetLastError();
}

}  // namespace tc2_fj_trimul

// -----------------------------------------------------------------------------
// Plain C ABI (for fast isolated microbenchmarking & ABI tests, zero PyTorch)
// -----------------------------------------------------------------------------
extern "C" {

int tc2_fj_trimul_pack_cabi(
    const void* wp, const void* bp, const void* wg_in, const void* bg_in,
    const void* wo, const void* bo, const void* wgo, const void* bgo,
    const float* gi, const float* bi, const float* go, const float* bo_ln,
    void* w1, float* vs, float* vb,
    void* wo3, float* so, float* eo,
    void* wg3, float* sg, float* eg,
    void* wdx, void* wo_t, float* spx, float* eo2,
    int Hs, int D, void* stream) {
  auto e = tc2_fj_trimul::launch_trimul_pack(
      (const __nv_bfloat16*)wp, (const __nv_bfloat16*)bp,
      (const __nv_bfloat16*)wg_in, (const __nv_bfloat16*)bg_in,
      (const __nv_bfloat16*)wo, (const __nv_bfloat16*)bo,
      (const __nv_bfloat16*)wgo, (const __nv_bfloat16*)bgo,
      gi, bi, go, bo_ln,
      (__nv_bfloat16*)w1, vs, vb,
      (__nv_bfloat16*)wo3, so, eo,
      (__nv_bfloat16*)wg3, sg, eg,
      (__nv_bfloat16*)wdx, (__nv_bfloat16*)wo_t, spx, eo2,
      Hs, D, (cudaStream_t)stream);
  return (int)e;
}

int tc2_fj_trimul_fwd_cabi(
    const void* z, const uint8_t* mask,
    const void* w1, const float* vs, const float* vb,
    const void* wo3, const float* so, const float* eo,
    const void* wg3, const float* sg, const float* eg,
    void* out, void* planes, void* x, float* st_in, float* st_out,
    void* ps, void* gs,
    int L, int direction, float eps_in, float eps_out, int save_train,
    void* stream) {
  auto e = tc2_fj_trimul::launch_trimul_fwd(
      (const __nv_bfloat16*)z, mask,
      (const __nv_bfloat16*)w1, vs, vb,
      (const __nv_bfloat16*)wo3, so, eo,
      (const __nv_bfloat16*)wg3, sg, eg,
      (__nv_bfloat16*)out, (__nv_bfloat16*)planes, (__nv_bfloat16*)x,
      st_in, st_out, (__nv_bfloat16*)ps, (__nv_bfloat16*)gs,
      L, direction, eps_in, eps_out, save_train != 0, true, (cudaStream_t)stream);
  return (int)e;
}

int tc2_fj_trimul_bwd_dx_cabi(
    const void* z, const void* dy, const uint8_t* mask,
    const void* w1, const float* vs, const float* vb,
    const void* wdx, const void* wo_t, const void* wg3_unscaled,
    const float* gi, const float* bi, const float* go,
    const float* eo2, const float* spx,
    const void* planes, const void* x, const float* st_in, const float* st_out,
    const void* ps, const void* gs_in,
    void* dx,
    void* dpr, void* dcat, void* dor, void* dt, void* dplanes, void* dxn,
    float* s12, float* part_gb, float* part_o, float* part_i,
    void* xn_buf, void* gs_buf, float* dw_out_g, float* dw_out_1, float* dw_partials,
    int L, int direction, int include_dw, int dxn_mode,
    void* stream) {
  auto e = tc2_fj_trimul::launch_trimul_bwd_dx(
      (const __nv_bfloat16*)z, (const __nv_bfloat16*)dy, mask,
      (const __nv_bfloat16*)w1, vs, vb,
      (const __nv_bfloat16*)wdx, (const __nv_bfloat16*)wo_t, (const __nv_bfloat16*)wg3_unscaled,
      gi, bi, go, eo2, spx,
      (const __nv_bfloat16*)planes, (const __nv_bfloat16*)x, st_in, st_out,
      (const __nv_bfloat16*)ps, (const __nv_bfloat16*)gs_in,
      (__nv_bfloat16*)dx,
      (__nv_bfloat16*)dpr, (__nv_bfloat16*)dcat, (__nv_bfloat16*)dor,
      (__nv_bfloat16*)dt, (__nv_bfloat16*)dplanes, (__nv_bfloat16*)dxn,
      s12, part_gb, part_o, part_i,
      // The raw C ABI requires caller-sized scratch for the current device.
      {SIZE_MAX, SIZE_MAX},
      (__nv_bfloat16*)xn_buf, (__nv_bfloat16*)gs_buf, dw_out_g, dw_out_1, dw_partials,
      L, direction, include_dw != 0, dxn_mode, true, (cudaStream_t)stream);
  return (int)e;
}

#ifdef TC2_SM120
int tc2_fj_trimul_init_lt() {
  tc2_lt::init_device_lt();
  return 0;
}
#endif  // TC2_SM120

int tc2_fj_trimul_warmup() {
  return tc2_fj_runtime::warm_devices([](int dev) -> cudaError_t {
    auto e = tc2_fj_runtime::load_kernels(
        tc2_fj_trimul::pack_af2_trimul_kernel, tc2_fj_trimul::scale2_kernel,
        a100::ln_apply_kernel<128, a100::Bf16>, a100::gate_bwd_kernel<128, a100::Bf16>,
        a100::lnout_bwd_kernel<a100::Bf16>, a100::lnin_bwd_kernel<128, a100::Bf16>);
    if (e != cudaSuccess) return e;
    e = tc2_fj_runtime::set_smem((const void*)a100::k1w_kernel<true, false, true>, a100::K1W_STATS_SMEM);
    if (e != cudaSuccess) return e;
    e = tc2_fj_runtime::set_smem((const void*)a100::k3w_kernel<128, true>, a100::K3wCfg<128>::SMEM_X);
    if (e != cudaSuccess) return e;
#ifdef MWE_SM120
    e = tc2_fj_runtime::set_smem((const void*)a100::k3w_kernel<64, true, 4, false, true>, a100::K3wCfg<64, 4, true>::SMEM_X);
    if (e != cudaSuccess) return e;
#endif
    e = tc2_fj_runtime::set_smem((const void*)a100::k1wb_kernel, a100::K1WB_SMEM);
    if (e == cudaSuccess) e = a100_contract::preconfigure_sm120();
    if (e == cudaSuccess) e = tc2_fj_runtime::ScopedCublasHandle::warmup(dev);
    return e;
  });
}

int tc2_fj_trimul_num_sms() {
  int dev = 0;
  cudaGetDevice(&dev);
  return tc2_fj_trimul::get_num_sms(dev);
}

int tc2_fj_trimul_gate_bwd_blocks(int T, int D) {
  int dev = 0;
  cudaGetDevice(&dev);
  return tc2_fj_trimul::gate_bwd_blocks_bf16(T, D, tc2_fj_trimul::get_num_sms(dev));
}

int tc2_fj_trimul_lnin_bwd_blocks(int T, int D) {
  int dev = 0;
  cudaGetDevice(&dev);
  return tc2_fj_trimul::lnin_bwd_blocks_bf16(T, D, tc2_fj_trimul::get_num_sms(dev));
}

}  // extern "C"

// -----------------------------------------------------------------------------
// XLA FFI handlers (zero-copy, JAX 0.11+ cuda stream, CUDA-graph compatible)
// -----------------------------------------------------------------------------
#ifndef TC2_NO_XLA_FFI
namespace tc2_fj_trimul_ffi {

using bf = __nv_bfloat16;

static ffi::Error PackImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> wp, ffi::Buffer<ffi::BF16> bp,
    ffi::Buffer<ffi::BF16> wg_in, ffi::Buffer<ffi::BF16> bg_in,
    ffi::Buffer<ffi::BF16> wo, ffi::Buffer<ffi::BF16> bo,
    ffi::Buffer<ffi::BF16> wgo, ffi::Buffer<ffi::BF16> bgo,
    ffi::Buffer<ffi::F32> gi, ffi::Buffer<ffi::F32> bi,
    ffi::Buffer<ffi::F32> go, ffi::Buffer<ffi::F32> bo_ln,
    ffi::ResultBuffer<ffi::BF16> w1, ffi::ResultBuffer<ffi::F32> vs, ffi::ResultBuffer<ffi::F32> vb,
    ffi::ResultBuffer<ffi::BF16> wo3, ffi::ResultBuffer<ffi::F32> so, ffi::ResultBuffer<ffi::F32> eo,
    ffi::ResultBuffer<ffi::BF16> wg3, ffi::ResultBuffer<ffi::F32> sg, ffi::ResultBuffer<ffi::F32> eg,
    ffi::ResultBuffer<ffi::BF16> wdx, ffi::ResultBuffer<ffi::BF16> wo_t,
    ffi::ResultBuffer<ffi::F32> spx, ffi::ResultBuffer<ffi::F32> eo2) {
  const int Hs = (int)wo.dimensions()[1];
  const int D = (int)wo.dimensions()[0];
  auto err = tc2_fj_trimul::launch_trimul_pack(
      (const bf*)wp.typed_data(), (const bf*)bp.typed_data(),
      (const bf*)wg_in.typed_data(), (const bf*)bg_in.typed_data(),
      (const bf*)wo.typed_data(), (const bf*)bo.typed_data(),
      (const bf*)wgo.typed_data(), (const bf*)bgo.typed_data(),
      gi.typed_data(), bi.typed_data(), go.typed_data(), bo_ln.typed_data(),
      (bf*)w1->typed_data(), vs->typed_data(), vb->typed_data(),
      (bf*)wo3->typed_data(), so->typed_data(), eo->typed_data(),
      (bf*)wg3->typed_data(), sg->typed_data(), eg->typed_data(),
      (bf*)wdx->typed_data(), (bf*)wo_t->typed_data(), spx->typed_data(), eo2->typed_data(),
      Hs, D, stream);
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

static ffi::Error FwdImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> z, ffi::Buffer<ffi::U8> mask,
    ffi::Buffer<ffi::BF16> w1, ffi::Buffer<ffi::F32> vs, ffi::Buffer<ffi::F32> vb,
    ffi::Buffer<ffi::BF16> wo3, ffi::Buffer<ffi::F32> so, ffi::Buffer<ffi::F32> eo,
    ffi::Buffer<ffi::BF16> wg3, ffi::Buffer<ffi::F32> sg, ffi::Buffer<ffi::F32> eg,
    int32_t direction, float eps_in, float eps_out, int32_t add_res, int32_t lt_mode,
    ffi::ResultBuffer<ffi::BF16> out,
    ffi::ResultBuffer<ffi::BF16> planes,
    ffi::ResultBuffer<ffi::BF16> x,
    ffi::ResultBuffer<ffi::F32> st_in,
    ffi::ResultBuffer<ffi::F32> st_out,
    ffi::ResultBuffer<ffi::BF16> ps,
    ffi::ResultBuffer<ffi::BF16> gs,
    std::optional<ffi::ResultBuffer<ffi::U8>> blas_ws) {
  if (blas_ws && ((*blas_ws)->size_bytes() < tc2_fj_runtime::kCublasWsBytes || lt_mode))
    return ffi::Error::InvalidArgument("Invalid FoldJet command-buffer workspace or mode");
  void* workspace = blas_ws ? (*blas_ws)->typed_data() : nullptr;
  const int L = (int)z.dimensions()[0];
  auto err = tc2_fj_trimul::launch_trimul_fwd(
      (const bf*)z.typed_data(), mask.typed_data(),
      (const bf*)w1.typed_data(), vs.typed_data(), vb.typed_data(),
      (const bf*)wo3.typed_data(), so.typed_data(), eo.typed_data(),
      (const bf*)wg3.typed_data(), sg.typed_data(), eg.typed_data(),
      (bf*)out->typed_data(), (bf*)planes->typed_data(), (bf*)x->typed_data(),
      st_in->typed_data(), st_out->typed_data(),
      (bf*)ps->typed_data(), (bf*)gs->typed_data(),
      L, (int)direction, eps_in, eps_out, true, add_res != 0, stream, lt_mode, workspace);
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

static ffi::Error FwdNoSaveImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> z, ffi::Buffer<ffi::U8> mask,
    ffi::Buffer<ffi::BF16> w1, ffi::Buffer<ffi::F32> vs, ffi::Buffer<ffi::F32> vb,
    ffi::Buffer<ffi::BF16> wo3, ffi::Buffer<ffi::F32> so, ffi::Buffer<ffi::F32> eo,
    ffi::Buffer<ffi::BF16> wg3, ffi::Buffer<ffi::F32> sg, ffi::Buffer<ffi::F32> eg,
    int32_t direction, float eps_in, float eps_out, int32_t add_res, int32_t lt_mode,
    ffi::ResultBuffer<ffi::BF16> out,
    ffi::ResultBuffer<ffi::BF16> planes_ws,
    ffi::ResultBuffer<ffi::BF16> x_ws,
    ffi::ResultBuffer<ffi::F32> st_in_ws,
    ffi::ResultBuffer<ffi::F32> st_out_ws,
    std::optional<ffi::ResultBuffer<ffi::U8>> blas_ws) {
  if (blas_ws && ((*blas_ws)->size_bytes() < tc2_fj_runtime::kCublasWsBytes || lt_mode))
    return ffi::Error::InvalidArgument("Invalid FoldJet command-buffer workspace or mode");
  void* workspace = blas_ws ? (*blas_ws)->typed_data() : nullptr;
  const int L = (int)z.dimensions()[0];
  auto err = tc2_fj_trimul::launch_trimul_fwd(
      (const bf*)z.typed_data(), mask.typed_data(),
      (const bf*)w1.typed_data(), vs.typed_data(), vb.typed_data(),
      (const bf*)wo3.typed_data(), so.typed_data(), eo.typed_data(),
      (const bf*)wg3.typed_data(), sg.typed_data(), eg.typed_data(),
      (bf*)out->typed_data(), (bf*)planes_ws->typed_data(), (bf*)x_ws->typed_data(),
      st_in_ws->typed_data(), st_out_ws->typed_data(),
      nullptr, nullptr,
      L, (int)direction, eps_in, eps_out, false, add_res != 0, stream, lt_mode, workspace);
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

static ffi::Error BwdDxImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> z, ffi::Buffer<ffi::BF16> dy, ffi::Buffer<ffi::U8> mask,
    ffi::Buffer<ffi::BF16> w1, ffi::Buffer<ffi::F32> vs, ffi::Buffer<ffi::F32> vb,
    ffi::Buffer<ffi::BF16> wdx, ffi::Buffer<ffi::BF16> wo_t,
    ffi::Buffer<ffi::F32> gi, ffi::Buffer<ffi::F32> go,
    ffi::Buffer<ffi::F32> eo2, ffi::Buffer<ffi::F32> spx,
    ffi::Buffer<ffi::BF16> planes, ffi::Buffer<ffi::BF16> x,
    ffi::Buffer<ffi::F32> st_in, ffi::Buffer<ffi::F32> st_out,
    ffi::Buffer<ffi::BF16> ps, ffi::Buffer<ffi::BF16> gs,
    int32_t direction, int32_t dxn_mode, int32_t add_res, int32_t lt_mode,
    ffi::ResultBuffer<ffi::BF16> dx,
    ffi::ResultBuffer<ffi::BF16> dpr, ffi::ResultBuffer<ffi::BF16> dcat,
    ffi::ResultBuffer<ffi::BF16> dor, ffi::ResultBuffer<ffi::BF16> dt,
    ffi::ResultBuffer<ffi::BF16> dplanes, ffi::ResultBuffer<ffi::BF16> dxn,
    ffi::ResultBuffer<ffi::F32> s12,
    ffi::ResultBuffer<ffi::F32> part_gb,
    ffi::ResultBuffer<ffi::F32> part_o,
    ffi::ResultBuffer<ffi::F32> part_i,
    std::optional<ffi::ResultBuffer<ffi::U8>> blas_ws) {
  if (blas_ws && ((*blas_ws)->size_bytes() < tc2_fj_runtime::kCublasWsBytes || lt_mode))
    return ffi::Error::InvalidArgument("Invalid FoldJet command-buffer workspace or mode");
  void* workspace = blas_ws ? (*blas_ws)->typed_data() : nullptr;
  const int L = (int)z.dimensions()[0];
  if (part_o->size_bytes() < static_cast<size_t>(L) * L * sizeof(float))
    return ffi::Error::InvalidArgument("Undersized TriMul output-normalization partials");
  auto err = tc2_fj_trimul::launch_trimul_bwd_dx(
      (const bf*)z.typed_data(), (const bf*)dy.typed_data(), mask.typed_data(),
      (const bf*)w1.typed_data(), vs.typed_data(), vb.typed_data(),
      (const bf*)wdx.typed_data(), (const bf*)wo_t.typed_data(), nullptr,
      gi.typed_data(), nullptr, go.typed_data(), eo2.typed_data(), spx.typed_data(),
      (const bf*)planes.typed_data(), (const bf*)x.typed_data(),
      st_in.typed_data(), st_out.typed_data(),
      (const bf*)ps.typed_data(), (const bf*)gs.typed_data(),
      (bf*)dx->typed_data(),
      (bf*)dpr->typed_data(), (bf*)dcat->typed_data(),
      (bf*)dor->typed_data(), (bf*)dt->typed_data(),
      (bf*)dplanes->typed_data(), (bf*)dxn->typed_data(),
      s12->typed_data(), part_gb->typed_data(),
      part_o->typed_data(), part_i->typed_data(),
      {part_gb->size_bytes(), part_i->size_bytes()},
      nullptr, nullptr, nullptr, nullptr, nullptr,
      L, (int)direction, false, (int)dxn_mode, add_res != 0, stream, lt_mode, workspace);
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

static ffi::Error FwdDropImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> z, ffi::Buffer<ffi::U8> mask,
    ffi::Buffer<ffi::BF16> w1, ffi::Buffer<ffi::F32> vs, ffi::Buffer<ffi::F32> vb,
    ffi::Buffer<ffi::BF16> wo3, ffi::Buffer<ffi::F32> so, ffi::Buffer<ffi::F32> eo,
    ffi::Buffer<ffi::BF16> wg3, ffi::Buffer<ffi::F32> sg, ffi::Buffer<ffi::F32> eg,
    ffi::Buffer<ffi::U8> keep_u8, ffi::Buffer<ffi::F32> kr_ptr,
    int32_t direction, float eps_in, float eps_out, int32_t add_res, int32_t lt_mode,
    ffi::ResultBuffer<ffi::BF16> out,
    ffi::ResultBuffer<ffi::BF16> planes,
    ffi::ResultBuffer<ffi::BF16> x,
    ffi::ResultBuffer<ffi::F32> st_in,
    ffi::ResultBuffer<ffi::F32> st_out,
    ffi::ResultBuffer<ffi::BF16> ps,
    ffi::ResultBuffer<ffi::BF16> gs,
    std::optional<ffi::ResultBuffer<ffi::U8>> blas_ws) {
  if (blas_ws && ((*blas_ws)->size_bytes() < tc2_fj_runtime::kCublasWsBytes || lt_mode))
    return ffi::Error::InvalidArgument("Invalid FoldJet command-buffer workspace or mode");
  void* workspace = blas_ws ? (*blas_ws)->typed_data() : nullptr;
  const int L = (int)z.dimensions()[0];
  auto err = tc2_fj_trimul::launch_trimul_fwd(
      (const bf*)z.typed_data(), mask.typed_data(),
      (const bf*)w1.typed_data(), vs.typed_data(), vb.typed_data(),
      (const bf*)wo3.typed_data(), so.typed_data(), eo.typed_data(),
      (const bf*)wg3.typed_data(), sg.typed_data(), eg.typed_data(),
      (bf*)out->typed_data(), (bf*)planes->typed_data(), (bf*)x->typed_data(),
      st_in->typed_data(), st_out->typed_data(),
      (bf*)ps->typed_data(), (bf*)gs->typed_data(),
      L, (int)direction, eps_in, eps_out, true, add_res != 0, stream, lt_mode, workspace,
      keep_u8.typed_data(), kr_ptr.typed_data());
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

static ffi::Error FwdNoSaveDropImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> z, ffi::Buffer<ffi::U8> mask,
    ffi::Buffer<ffi::BF16> w1, ffi::Buffer<ffi::F32> vs, ffi::Buffer<ffi::F32> vb,
    ffi::Buffer<ffi::BF16> wo3, ffi::Buffer<ffi::F32> so, ffi::Buffer<ffi::F32> eo,
    ffi::Buffer<ffi::BF16> wg3, ffi::Buffer<ffi::F32> sg, ffi::Buffer<ffi::F32> eg,
    ffi::Buffer<ffi::U8> keep_u8, ffi::Buffer<ffi::F32> kr_ptr,
    int32_t direction, float eps_in, float eps_out, int32_t add_res, int32_t lt_mode,
    ffi::ResultBuffer<ffi::BF16> out,
    ffi::ResultBuffer<ffi::BF16> planes_ws,
    ffi::ResultBuffer<ffi::BF16> x_ws,
    ffi::ResultBuffer<ffi::F32> st_in_ws,
    ffi::ResultBuffer<ffi::F32> st_out_ws,
    std::optional<ffi::ResultBuffer<ffi::U8>> blas_ws) {
  if (blas_ws && ((*blas_ws)->size_bytes() < tc2_fj_runtime::kCublasWsBytes || lt_mode))
    return ffi::Error::InvalidArgument("Invalid FoldJet command-buffer workspace or mode");
  void* workspace = blas_ws ? (*blas_ws)->typed_data() : nullptr;
  const int L = (int)z.dimensions()[0];
  auto err = tc2_fj_trimul::launch_trimul_fwd(
      (const bf*)z.typed_data(), mask.typed_data(),
      (const bf*)w1.typed_data(), vs.typed_data(), vb.typed_data(),
      (const bf*)wo3.typed_data(), so.typed_data(), eo.typed_data(),
      (const bf*)wg3.typed_data(), sg.typed_data(), eg.typed_data(),
      (bf*)out->typed_data(), (bf*)planes_ws->typed_data(), (bf*)x_ws->typed_data(),
      st_in_ws->typed_data(), st_out_ws->typed_data(),
      nullptr, nullptr,
      L, (int)direction, eps_in, eps_out, false, add_res != 0, stream, lt_mode, workspace,
      keep_u8.typed_data(), kr_ptr.typed_data());
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

static ffi::Error BwdDxDropImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> z, ffi::Buffer<ffi::BF16> dy, ffi::Buffer<ffi::U8> mask,
    ffi::Buffer<ffi::BF16> w1, ffi::Buffer<ffi::F32> vs, ffi::Buffer<ffi::F32> vb,
    ffi::Buffer<ffi::BF16> wdx, ffi::Buffer<ffi::BF16> wo_t,
    ffi::Buffer<ffi::F32> gi, ffi::Buffer<ffi::F32> go,
    ffi::Buffer<ffi::F32> eo2, ffi::Buffer<ffi::F32> spx,
    ffi::Buffer<ffi::BF16> planes, ffi::Buffer<ffi::BF16> x,
    ffi::Buffer<ffi::F32> st_in, ffi::Buffer<ffi::F32> st_out,
    ffi::Buffer<ffi::BF16> ps, ffi::Buffer<ffi::BF16> gs,
    ffi::Buffer<ffi::U8> keep_u8, ffi::Buffer<ffi::F32> kr_ptr,
    int32_t direction, int32_t dxn_mode, int32_t add_res, int32_t lt_mode,
    ffi::ResultBuffer<ffi::BF16> dx,
    ffi::ResultBuffer<ffi::BF16> dpr, ffi::ResultBuffer<ffi::BF16> dcat,
    ffi::ResultBuffer<ffi::BF16> dor, ffi::ResultBuffer<ffi::BF16> dt,
    ffi::ResultBuffer<ffi::BF16> dplanes, ffi::ResultBuffer<ffi::BF16> dxn,
    ffi::ResultBuffer<ffi::F32> s12,
    ffi::ResultBuffer<ffi::F32> part_gb,
    ffi::ResultBuffer<ffi::F32> part_o,
    ffi::ResultBuffer<ffi::F32> part_i,
    std::optional<ffi::ResultBuffer<ffi::U8>> blas_ws) {
  if (blas_ws && ((*blas_ws)->size_bytes() < tc2_fj_runtime::kCublasWsBytes || lt_mode))
    return ffi::Error::InvalidArgument("Invalid FoldJet command-buffer workspace or mode");
  void* workspace = blas_ws ? (*blas_ws)->typed_data() : nullptr;
  const int L = (int)z.dimensions()[0];
  if (part_o->size_bytes() < static_cast<size_t>(L) * L * sizeof(float))
    return ffi::Error::InvalidArgument("Undersized TriMul output-normalization partials");
  auto err = tc2_fj_trimul::launch_trimul_bwd_dx(
      (const bf*)z.typed_data(), (const bf*)dy.typed_data(), mask.typed_data(),
      (const bf*)w1.typed_data(), vs.typed_data(), vb.typed_data(),
      (const bf*)wdx.typed_data(), (const bf*)wo_t.typed_data(), nullptr,
      gi.typed_data(), nullptr, go.typed_data(), eo2.typed_data(), spx.typed_data(),
      (const bf*)planes.typed_data(), (const bf*)x.typed_data(),
      st_in.typed_data(), st_out.typed_data(),
      (const bf*)ps.typed_data(), (const bf*)gs.typed_data(),
      (bf*)dx->typed_data(),
      (bf*)dpr->typed_data(), (bf*)dcat->typed_data(),
      (bf*)dor->typed_data(), (bf*)dt->typed_data(),
      (bf*)dplanes->typed_data(), (bf*)dxn->typed_data(),
      s12->typed_data(), part_gb->typed_data(),
      part_o->typed_data(), part_i->typed_data(),
      {part_gb->size_bytes(), part_i->size_bytes()},
      nullptr, nullptr, nullptr, nullptr, nullptr,
      L, (int)direction, false, (int)dxn_mode, add_res != 0, stream, lt_mode, workspace,
      keep_u8.typed_data(), kr_ptr.typed_data());
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    FjTrimulFwdDropHandler, FwdDropImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("direction").Attr<float>("eps_in").Attr<float>("eps_out").Attr<int32_t>("add_res").Attr<int32_t>("lt_mode")
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .OptionalRet<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    FjTrimulFwdNoSaveDropHandler, FwdNoSaveDropImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("direction").Attr<float>("eps_in").Attr<float>("eps_out").Attr<int32_t>("add_res").Attr<int32_t>("lt_mode")
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>()
        .OptionalRet<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    FjTrimulBwdDxDropHandler, BwdDxDropImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("direction").Attr<int32_t>("dxn_mode").Attr<int32_t>("add_res").Attr<int32_t>("lt_mode")
        .Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>()
        .OptionalRet<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    FjTrimulPackHandler, PackImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    FjTrimulFwdHandler, FwdImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("direction").Attr<float>("eps_in").Attr<float>("eps_out").Attr<int32_t>("add_res").Attr<int32_t>("lt_mode")
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .OptionalRet<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    FjTrimulFwdNoSaveHandler, FwdNoSaveImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("direction").Attr<float>("eps_in").Attr<float>("eps_out").Attr<int32_t>("add_res").Attr<int32_t>("lt_mode")
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>()
        .OptionalRet<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    FjTrimulBwdDxHandler, BwdDxImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Attr<int32_t>("direction").Attr<int32_t>("dxn_mode").Attr<int32_t>("add_res").Attr<int32_t>("lt_mode")
        .Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>()
        .OptionalRet<ffi::Buffer<ffi::U8>>());

}  // namespace tc2_fj_trimul_ffi
#endif
