// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0 AND MIT
// Zero-PyTorch XLA FFI & C-ABI wrapper around FoldJet Engine's MIT-licensed
// sm_80/sm_120a wide TriangleAttention CUDA kernels (Copyright (c) 2026 Sanggeun Park).
// See THIRD_PARTY_LICENSE_FOLDJET_MIT.txt.
//
// Generalized wide-tile TriangleAttention upgrades:
//   - Generalized BM=64|128 + QTAIL/KTAIL masked tail kernels: native L >= 64, L % 8 == 0
//     (covers 128, 192, 200, 208, 256, 480, 640 without padding bloat!).
//   - Stream-keyed scratch for eager calls and XLA-owned scratch for command buffers.
//   - Thread-safe per-(device, stream) cuBLAS handle pool (fixes stream race).
//   - Fused f1_sm120_guarded_kernel front (LN + QKVGB + any_live + bias_planes,
//     1024 B aligned y [T, 512], zero xh HBM round-trip).
//   - Fused f3_bias_guarded_kernel back (gate + Wo + bo + row_valid + optional
//     residual + optional transpose write, 2x less HBM traffic).
//   - Zero-copy da_mod gate backward (kills dy_rows_kernel 210 MB HBM transpose).
//   - Optional FP32 atomicAdd db_f32 (kills 524 MB dbp write+read + db_reduce).
//   - Optional add_res=0 (returns delta for production dropout=True design).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

#include "kernel_runtime.cuh"
#include "scratch_pool.cuh"
#ifdef TC2_SM120
#include "tc2_cublaslt_sm120.cuh"
#endif
#include "triattn_gen_sm80.cuh"
#include "vendor/triattn_sm80/attn_bwd_dq_sm80.cuh"
#include "vendor/triattn_sm80/attn_bwd_dkv_sm80.cuh"

#ifndef TC2_NO_XLA_FFI
#include "xla/ffi/api/c_api.h"
#include "xla/ffi/api/ffi.h"
namespace ffi = xla::ffi;
#endif

namespace tc2_fj_triattn {

using bf = __nv_bfloat16;
using tc2_fj_runtime::ScratchArena;
using tc2_fj_runtime::ScratchPool;
using tc2_fj_runtime::ScopedCublasHandle;

// Bitmask flags shared between Python, C-ABI, and XLA FFI.
enum TriAttnFlags : int32_t {
  TA_FLAG_FUSE_RESIDUAL = 1 << 0,
  TA_FLAG_USE_F1        = 1 << 1,
  TA_FLAG_USE_F3        = 1 << 2,
  TA_FLAG_DB_ATOMIC     = 1 << 3,
  TA_FLAG_NO_DY_COPY    = 1 << 4,
  TA_FLAG_FORCE_BM64    = 1 << 5,
  TA_FLAG_FORCE_BM128   = 1 << 6,
  TA_FLAG_USE_SPLIT     = 1 << 7,
  TA_FLAG_USE_B3        = 1 << 8,
  TA_FLAG_USE_B1        = 1 << 9,
  TA_FLAG_USE_LT        = 1 << 10,
  TA_FLAG_F1_MT1        = 1 << 14,
  TA_FLAG_F3_NW4        = 1 << 15,
};

static int get_num_sms(int dev) { return tc2_fj_runtime::sm_count(dev); }



static inline int pick_bm_fwd(int L, int32_t flags) {
  if (flags & TA_FLAG_FORCE_BM64) return 64;
  if (flags & TA_FLAG_FORCE_BM128) return 128;
  // Auto: BM=64 gives 0% query waste & higher occupancy at L<=192 when L%128==64.
  if ((L % 128) == 64 && L <= 192) return 64;
  return 128;
}

static inline int pick_bm_bwd(int L, int32_t flags) {
  if (flags & TA_FLAG_FORCE_BM64) return 64;
  if (flags & TA_FLAG_FORCE_BM128) return 128;
  // Auto: Round 1 CUDA-event sweeps proved BM=64 wins backward at L <= 640 on SM120.
  if (L <= 640) return 64;
  return 128;
}

static inline int y_stride(int32_t flags) {
  const bool use_f1 = (flags & TA_FLAG_USE_F1) != 0;
  const bool use_split = (flags & TA_FLAG_USE_SPLIT) != 0;
  return (use_f1 || use_split) ? 512 : 520;
}

static inline int xh_stride(int32_t flags) {
  const bool use_split = (flags & TA_FLAG_USE_SPLIT) != 0;
  return use_split ? 128 : 136;
}

static inline size_t fwd_scratch_bytes(int L, int32_t flags) {
  const size_t T = (size_t)L * L;
  const bool use_f1 = (flags & TA_FLAG_USE_F1) != 0;
  const bool use_f3 = (flags & TA_FLAG_USE_F3) != 0;
  const bool use_split = (flags & TA_FLAG_USE_SPLIT) != 0;
  size_t need = 0;
  if (!use_f1) {
    // xh_ws aliases cleanly with a_ws and yo_ws (sequential lifetimes!).
    const size_t xh_b = T * (size_t)xh_stride(flags) * sizeof(bf);
    const size_t ayo_b = use_f3 ? 0u : (T * 128u * sizeof(bf));
    need += ScratchArena::align256(std::max(xh_b, ayo_b));
    if (!use_f3) need += ScratchArena::align256(T * 128u * sizeof(bf));
    if (use_split) need += ScratchArena::align256(T * 8u * sizeof(bf));
    need += ScratchArena::align256(sizeof(int));  // any_live_ws
  } else if (!use_f3) {
    need += ScratchArena::align256(T * 128u * sizeof(bf));  // a_ws
    need += ScratchArena::align256(T * 128u * sizeof(bf));  // yo_ws
  }
  return need;
}

static inline size_t bwd_scratch_bytes(int L, int32_t flags, bool include_dw, bool has_drop = false) {
  constexpr int H = 4, DHp = 128, ROWS = 4;
  const size_t T = (size_t)L * L;
  const bool db_atomic = (flags & TA_FLAG_DB_ATOMIC) != 0;
  const bool use_b3 = (flags & TA_FLAG_USE_B3) != 0 && !include_dw;
  const bool use_b1 = (flags & TA_FLAG_USE_B1) != 0 && !include_dw;
  const bool no_dy_copy = (((flags & TA_FLAG_NO_DY_COPY) != 0 && !has_drop) || use_b3) && !include_dw;
  const size_t groups = (size_t)((L + ROWS - 1) / ROWS);

  size_t need = 0;
  if (!no_dy_copy) need += ScratchArena::align256(T * 128u * sizeof(bf));  // dy_ws
  // da_ws and dxn have non-overlapping lifetimes -> ALWAYS aliased!
  // When both fused b3_sm120 and b1_sm120 are enabled, neither buffer is materialized.
  if (!(use_b3 && use_b1)) {
    need += ScratchArena::align256(T * (size_t)DHp * sizeof(bf));          // da_ws / dxn
  }
  need += ScratchArena::align256(T * (size_t)(4 * DHp) * sizeof(bf));      // dqkvg
  need += ScratchArena::align256(T * (size_t)DHp * sizeof(bf));            // dov
  need += ScratchArena::align256((size_t)H * T * sizeof(float));           // delta
  need += ScratchArena::align256((size_t)H * T * sizeof(bf));              // bias_t
  if (db_atomic) {
    need += ScratchArena::align256((size_t)H * T * sizeof(float));         // db_f32
  } else {
    need += ScratchArena::align256(groups * (size_t)H * T * sizeof(bf));   // dbp
    need += ScratchArena::align256((size_t)H * T * sizeof(bf));            // db
  }
  if (include_dw) {
    need += ScratchArena::align256(T * (size_t)DHp * sizeof(bf));          // a_ws
  }
  return need;
}

// -----------------------------------------------------------------------------
// Existing AF2 weight packer + f1_channel packer in one launch
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256) pack_af2_triattn_kernel(
    const bf* __restrict__ wq, const bf* __restrict__ wk,
    const bf* __restrict__ wv, const bf* __restrict__ wg,
    const bf* __restrict__ wb, const bf* __restrict__ gb,
    const float* __restrict__ gamma, const float* __restrict__ beta,
    bf* __restrict__ wp_fold, bf* __restrict__ w_plain,
    bf* __restrict__ wp_bare, bf* __restrict__ wb_bare, bf* __restrict__ b_bare,
    int D, int H, int hd) {
  const int DHp = H * 32;
  const int Hpad = ((H + 7) / 8) * 8;
  const int NR = 4 * DHp + Hpad;
  const int row = (int)(blockIdx.x * 8 + (threadIdx.x >> 5));
  const int lane = threadIdx.x & 31;
  if (row >= NR) return;

  const bf* src = nullptr;
  float extra_bias = 0.f;
  int pj = -1;
  if (row < 4 * DHp) {
    pj = row / DHp;
    const int r = row - pj * DHp;
    const int h = r >> 5;
    const int c = r & 31;
    if (h < H && c < hd) {
      const bf* base = (pj == 0) ? wq : (pj == 1) ? wk : (pj == 2) ? wv : wg;
      src = base + (size_t)(h * hd + c) * D;
      if (pj == 3 && gb != nullptr) extra_bias = __bfloat162float(gb[h * hd + c]);
    }
  } else {
    const int h = row - 4 * DHp;
    if (h < H) src = wb + (size_t)h * D;
  }

  float dotb = 0.f;
  for (int c2 = lane; c2 < D / 2; c2 += 32) {
    uint32_t uf = 0u, up = 0u;
    if (src != nullptr) {
      const uint32_t raw = reinterpret_cast<const uint32_t*>(src)[c2];
      const float w0 = a100::bf16lo(raw), w1 = a100::bf16hi(raw);
      const float2 g = reinterpret_cast<const float2*>(gamma)[c2];
      const float2 b = reinterpret_cast<const float2*>(beta)[c2];
      up = raw;
      uf = a100::pack_bf16(w0 * g.x, w1 * g.y);
      dotb = fmaf(w1, b.y, fmaf(w0, b.x, dotb));
    }
    reinterpret_cast<uint32_t*>(wp_fold + (size_t)row * (D + 8))[c2] = uf;
    if (row < 4 * DHp) {
      reinterpret_cast<uint32_t*>(w_plain + (size_t)row * D)[c2] = up;
      if (wp_bare != nullptr) reinterpret_cast<uint32_t*>(wp_bare + (size_t)row * D)[c2] = uf;
    } else if (wb_bare != nullptr) {
      reinterpret_cast<uint32_t*>(wb_bare + (size_t)(row - 4 * DHp) * D)[c2] = uf;
    }
  }
  dotb = a100::warp_sum(dotb) + extra_bias;
  if (lane < 8) {
    const bf hi = __float2bfloat16_rn(dotb);
    const bf lo = __float2bfloat16_rn(dotb - __bfloat162float(hi));
    wp_fold[(size_t)row * (D + 8) + D + lane] = (lane == 0) ? hi : (lane == 1 ? lo : __float2bfloat16_rn(0.f));
    if (lane == 0 && b_bare != nullptr) b_bare[row] = hi;
  }
}

__global__ void __launch_bounds__(256) bias_planes_guarded_kernel(
    const bf* __restrict__ y, const uint8_t* __restrict__ mask,
    bf* __restrict__ bias, int64_t ldy, int col0, int H, int L, int any_key_live) {
  const size_t LL = (size_t)L * L;
  const size_t t = (size_t)blockIdx.x * 256 + threadIdx.x;
  if (t >= LL) return;
  const size_t b = t % L;
  const bool keep = (mask == nullptr) || (mask[b] != 0) || (b == 0 && any_key_live == 0);
  const bf neg = __float2bfloat16_rn(a100::bf16_min_f());
  for (int h = 0; h < H; ++h) {
    bias[(size_t)h * LL + t] = keep ? y[t * ldy + col0 + h] : neg;
  }
}

__global__ void compute_any_live_kernel(const uint8_t* __restrict__ mask, int* __restrict__ any_live, int L) {
  int found = 0;
  for (int i = threadIdx.x; i < L; i += blockDim.x) {
    if (mask[i] != 0) found = 1;
  }
  found = __syncthreads_or(found);
  if (threadIdx.x == 0) *any_live = found;
}

__global__ void __launch_bounds__(256) bias_planes_devguard_kernel(
    const bf* __restrict__ y, const uint8_t* __restrict__ mask,
    const int* __restrict__ any_live, bf* __restrict__ bias,
    int64_t ldy, int col0, int H, int L) {
  const size_t LL = (size_t)L * L;
  const size_t t = (size_t)blockIdx.x * 256 + threadIdx.x;
  if (t >= LL) return;
  const size_t b = t % L;
  const bool keep = (mask == nullptr) || (mask[b] != 0) || (b == 0 && (*any_live == 0));
  const bf neg = __float2bfloat16_rn(a100::bf16_min_f());
  for (int h = 0; h < H; ++h) {
    bias[(size_t)h * LL + t] = keep ? y[t * ldy + col0 + h] : neg;
  }
}

__global__ void __launch_bounds__(256) add_bias_rows_kernel(bf* __restrict__ y, const bf* __restrict__ b, size_t T, int C, int ldy) {
  const size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
  const size_t total = T * (size_t)(C / 8);
  if (idx >= total) return;
  const size_t t = idx / (C / 8);
  const int g = (int)(idx % (C / 8));
  uint4 v = *reinterpret_cast<const uint4*>(y + t * ldy + g * 8);
  uint4 bv = *reinterpret_cast<const uint4*>(b + g * 8);
  v.x = a100::add_bf16x2(v.x, bv.x);
  v.y = a100::add_bf16x2(v.y, bv.y);
  v.z = a100::add_bf16x2(v.z, bv.z);
  v.w = a100::add_bf16x2(v.w, bv.w);
  *reinterpret_cast<uint4*>(y + t * ldy + g * 8) = v;
}

__global__ void __launch_bounds__(512) gate_rows_guarded_kernel(
    const bf* __restrict__ o, const bf* __restrict__ g, const uint8_t* __restrict__ row_valid,
    bf* __restrict__ a, int64_t ldg, size_t T, int DHp, int L) {
  const size_t t = (size_t)blockIdx.x * 8 + threadIdx.y;
  if (t >= T) return;
  const int c = threadIdx.x;
  if (row_valid && (!row_valid[t / L] || !row_valid[t % L])) {
    a100::stg128(a + t * DHp + c * 8, make_uint4(0u, 0u, 0u, 0u));
    return;
  }
  const uint4 ov = a100::ldg128(o + t * DHp + c * 8);
  const uint4 gv = a100::ldg128(g + t * ldg + c * 8);
  a100::stg128(a + t * DHp + c * 8, make_uint4(
      a100::gate_pair(ov.x, gv.x), a100::gate_pair(ov.y, gv.y),
      a100::gate_pair(ov.z, gv.z), a100::gate_pair(ov.w, gv.w)));
}

__global__ void __launch_bounds__(512) out_rows_bias_kernel(
    const bf* __restrict__ y, const bf* __restrict__ bo, const bf* __restrict__ res,
    bf* __restrict__ out, size_t T, int L, int D, int transposed, const uint8_t* row_valid,
    const uint8_t* keep_u8 = nullptr, const float* kr_ptr = nullptr) {
  const size_t t = (size_t)blockIdx.x * 8 + threadIdx.y;
  if (t >= T) return;
  const int c = threadIdx.x;
  const size_t row = a100::module_row(t, L, transposed);
  if (row_valid && (!row_valid[t / L] || !row_valid[t % L])) {
    a100::stg128(out + row * D + c * 8, make_uint4(0u, 0u, 0u, 0u));
    return;
  }
  uint4 yv = a100::ldg128(y + t * D + c * 8);
  if (bo != nullptr) {
    const uint4 bv = a100::ldg128(bo + c * 8);
    yv = make_uint4(a100::add_bf16x2(yv.x, bv.x), a100::add_bf16x2(yv.y, bv.y),
                    a100::add_bf16x2(yv.z, bv.z), a100::add_bf16x2(yv.w, bv.w));
  }
  if (keep_u8 != nullptr && kr_ptr != nullptr) {
    const float inv_kr = 1.0f / __ldg(kr_ptr);
    const size_t bcol = t % (size_t)L;
    const uint2 kv = __ldg(reinterpret_cast<const uint2*>(keep_u8 + bcol * D + c * 8));
    yv = tc2_a100::apply_keep_u8_u4(yv, kv, inv_kr);
  }
  if (res != nullptr) {
    const uint4 rv = a100::ldg128(res + row * D + c * 8);
    yv = make_uint4(
        a100::add_bf16x2(rv.x, yv.x), a100::add_bf16x2(rv.y, yv.y),
        a100::add_bf16x2(rv.z, yv.z), a100::add_bf16x2(rv.w, yv.w));
  }
  a100::stg128(out + row * D + c * 8, yv);
}

__global__ void __launch_bounds__(512) dy_rows_drop_kernel(
    const bf* __restrict__ dout, const uint8_t* __restrict__ keep_u8,
    const float* __restrict__ kr_ptr, const uint8_t* __restrict__ row_valid,
    bf* __restrict__ dy, size_t T, int L, int D, int transposed) {
  const size_t t = (size_t)blockIdx.x * 8 + threadIdx.y;
  if (t >= T) return;
  const int c = threadIdx.x;
  if (row_valid && (!row_valid[t / L] || !row_valid[t % L])) {
    a100::stg128(dy + t * D + c * 8, make_uint4(0u, 0u, 0u, 0u));
    return;
  }
  const size_t row = a100::module_row(t, L, transposed);
  uint4 v = a100::ldg128(dout + row * D + c * 8);
  if (keep_u8 != nullptr && kr_ptr != nullptr) {
    const float inv_kr = 1.0f / __ldg(kr_ptr);
    const size_t bcol = t % (size_t)L;
    const uint2 kv = __ldg(reinterpret_cast<const uint2*>(keep_u8 + bcol * D + c * 8));
    v = tc2_a100::apply_keep_u8_u4(v, kv, inv_kr);
  }
  a100::stg128(dy + t * D + c * 8, v);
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

static cudaError_t gemm_bf16_f32(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k, const bf* A, int lda, const bf* B, int ldb, float* C, int ldc) {
  const float alpha = 1.0f, beta = 0.0f;
  cublasStatus_t st = cublasGemmEx(
      handle, transa, transb, m, n, k,
      &alpha, A, CUDA_R_16BF, lda,
      B, CUDA_R_16BF, ldb,
      &beta, C, CUDA_R_32F, ldc,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  return st == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorLaunchFailure;
}

static cudaError_t launch_triattn_pack(
    const bf* wq, const bf* wk, const bf* wv, const bf* wg,
    const bf* wb, const bf* gb,
    const float* gamma, const float* beta,
    bf* wp_fold, bf* w_plain, bf* wp_bare, bf* wb_bare, bf* b_bare,
    bf* wp_f1, float* bvec_f1, bf* wp_b1,
    cudaStream_t stream) {
  constexpr int D = 128, H = 4, hd = 32, NR = 4 * 128 + 8;
  pack_af2_triattn_kernel<<<(NR + 7) / 8, 256, 0, stream>>>(
      wq, wk, wv, wg, wb, gb, gamma, beta, wp_fold, w_plain, wp_bare, wb_bare, b_bare, D, H, hd);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return e;
  if (wp_f1 != nullptr && bvec_f1 != nullptr) {
    tc2_a100::pack_af2_f1_kernel<<<(NR + 7) / 8, 256, 0, stream>>>(
        wq, wk, wv, wg, wb, gb, gamma, beta, wp_f1, bvec_f1, nullptr);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
  }
  if (wp_b1 != nullptr) {
    tc2_a100::pack_af2_b1_kernel<<<(8 * 128 + 7) / 8, 256, 0, stream>>>(w_plain, wp_b1);
    e = cudaGetLastError();
  }
  return e;
}

// -----------------------------------------------------------------------------
// Dispatch helpers for generalized fwd / dq / dkv
// -----------------------------------------------------------------------------
static cudaError_t dispatch_attn_fwd(const a100::Attn2Params& ap, int L, int bm, cudaStream_t stream, bool warmup = false) {
  const bool qtail64 = (L % 64) != 0 || (L % 4) != 0;
  const bool qtail128 = (L % 128) != 0 || (L % 2) != 0;
  const bool ktail = (L % 32) != 0;
  if (bm == 64) {
    if (!qtail64 && !ktail) {
      using G = tc2_a100::AttnGenCfg<64, 32, 4, 4, 32, 2, false, false>;
      cudaError_t e = tc2_fj_runtime::set_smem((const void*)tc2_a100::attn2_fwd_gen_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      dim3 grid((unsigned)((L + 63) / 64), (unsigned)((L + G::R - 1) / G::R), (unsigned)ap.H);
      tc2_a100::attn2_fwd_gen_kernel<G><<<grid, G::NTHR, G::SMEM, stream>>>(ap);
    } else if (!ktail) {
      using G = tc2_a100::AttnGenCfg<64, 32, 4, 4, 32, 2, true, false>;
      cudaError_t e = tc2_fj_runtime::set_smem((const void*)tc2_a100::attn2_fwd_gen_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      dim3 grid((unsigned)((L + 63) / 64), (unsigned)((L + G::R - 1) / G::R), (unsigned)ap.H);
      tc2_a100::attn2_fwd_gen_kernel<G><<<grid, G::NTHR, G::SMEM, stream>>>(ap);
    } else {
      using G = tc2_a100::AttnGenCfg<64, 32, 4, 4, 32, 2, true, true>;
      cudaError_t e = tc2_fj_runtime::set_smem((const void*)tc2_a100::attn2_fwd_gen_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      dim3 grid((unsigned)((L + 63) / 64), (unsigned)((L + G::R - 1) / G::R), (unsigned)ap.H);
      tc2_a100::attn2_fwd_gen_kernel<G><<<grid, G::NTHR, G::SMEM, stream>>>(ap);
    }
  } else {
    if (!qtail128 && !ktail) {
      // Exact fast path: original FoldJet Attn2Cfg<32, 2, 4, 32, 2, false, 0>
      using G = a100::Attn2Cfg<32, 2, 4, 32, 2, false, 0>;
      cudaError_t e = tc2_fj_runtime::set_smem((const void*)a100::attn2_fwd_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      dim3 grid((unsigned)(L / 128), (unsigned)(L / 2), (unsigned)ap.H);
      a100::attn2_fwd_kernel<G><<<grid, G::NTHR, G::SMEM, stream>>>(ap);
    } else if (!ktail) {
      using G = tc2_a100::AttnGenCfg<128, 32, 2, 4, 32, 2, true, false>;
      cudaError_t e = tc2_fj_runtime::set_smem((const void*)tc2_a100::attn2_fwd_gen_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      dim3 grid((unsigned)((L + 127) / 128), (unsigned)((L + G::R - 1) / G::R), (unsigned)ap.H);
      tc2_a100::attn2_fwd_gen_kernel<G><<<grid, G::NTHR, G::SMEM, stream>>>(ap);
    } else {
      using G = tc2_a100::AttnGenCfg<128, 32, 2, 4, 32, 2, true, true>;
      cudaError_t e = tc2_fj_runtime::set_smem((const void*)tc2_a100::attn2_fwd_gen_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      dim3 grid((unsigned)((L + 127) / 128), (unsigned)((L + G::R - 1) / G::R), (unsigned)ap.H);
      tc2_a100::attn2_fwd_gen_kernel<G><<<grid, G::NTHR, G::SMEM, stream>>>(ap);
    }
  }
  return cudaGetLastError();
}

template <bool DB_ATOMIC>
static cudaError_t dispatch_attn_dq(const tc2_a100::DqGenParams& dqp, int L, int bm, cudaStream_t stream, bool warmup = false) {
  const bool qtail64 = (L % 64) != 0 || (L % 4) != 0;
  const bool qtail128 = (L % 128) != 0 || (L % 4) != 0;
  const bool ktail = (L % 32) != 0;
  if (bm == 64) {
    // NKV=2 keeps SMEM = 49,152 B -> 2 CTAs/SM in SM120 99 KB!
    if (!qtail64 && !ktail) {
      using G = tc2_a100::DqGenCfg<64, 32, 4, 2, 32, 2, false, false, DB_ATOMIC>;
      cudaError_t e = tc2_fj_runtime::set_smem((const void*)tc2_a100::attn2_bwd_dq_gen_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      dim3 grid((unsigned)((L + 63) / 64), (unsigned)((L + 3) / 4), (unsigned)dqp.H);
      tc2_a100::attn2_bwd_dq_gen_kernel<G><<<grid, G::NTHR, G::SMEM, stream>>>(dqp);
    } else if (!ktail) {
      using G = tc2_a100::DqGenCfg<64, 32, 4, 2, 32, 2, true, false, DB_ATOMIC>;
      cudaError_t e = tc2_fj_runtime::set_smem((const void*)tc2_a100::attn2_bwd_dq_gen_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      dim3 grid((unsigned)((L + 63) / 64), (unsigned)((L + 3) / 4), (unsigned)dqp.H);
      tc2_a100::attn2_bwd_dq_gen_kernel<G><<<grid, G::NTHR, G::SMEM, stream>>>(dqp);
    } else {
      using G = tc2_a100::DqGenCfg<64, 32, 4, 2, 32, 2, true, true, DB_ATOMIC>;
      cudaError_t e = tc2_fj_runtime::set_smem((const void*)tc2_a100::attn2_bwd_dq_gen_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      dim3 grid((unsigned)((L + 63) / 64), (unsigned)((L + 3) / 4), (unsigned)dqp.H);
      tc2_a100::attn2_bwd_dq_gen_kernel<G><<<grid, G::NTHR, G::SMEM, stream>>>(dqp);
    }
  } else {
    if (!qtail128 && !ktail && !DB_ATOMIC) {
      using G = a100::Dq2Cfg<32, 4, 3, 32, 1, false>;
      cudaError_t e = tc2_fj_runtime::set_smem((const void*)a100::attn2_bwd_dq_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      a100::Dq2Params orig{};
      orig.q = dqp.q; orig.k = dqp.k; orig.v = dqp.v;
      orig.dov = dqp.dov; orig.bias = dqp.bias; orig.rowmask = nullptr;
      orig.lse = dqp.lse; orig.delta = dqp.delta;
      orig.dq = dqp.dq; orig.dbp = dqp.dbp;
      orig.lq = dqp.lq; orig.lk = dqp.lk; orig.lv = dqp.lv; orig.ld = dqp.ld; orig.ldq = dqp.ldq;
      orig.L = dqp.L; orig.H = dqp.H; orig.ZH = dqp.ZH; orig.scl = dqp.scl; orig.sm_scale = dqp.sm_scale;
      a100::attn2_bwd_dq_kernel<G><<<dim3(L / 128, L / 4, dqp.H), G::NTHR, G::SMEM, stream>>>(orig);
    } else if (!qtail128 && !ktail) {
      using G = tc2_a100::DqGenCfg<128, 32, 4, 3, 32, 1, false, false, DB_ATOMIC>;
      cudaError_t e = tc2_fj_runtime::set_smem((const void*)tc2_a100::attn2_bwd_dq_gen_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      dim3 grid((unsigned)((L + 127) / 128), (unsigned)((L + 3) / 4), (unsigned)dqp.H);
      tc2_a100::attn2_bwd_dq_gen_kernel<G><<<grid, G::NTHR, G::SMEM, stream>>>(dqp);
    } else if (!ktail) {
      using G = tc2_a100::DqGenCfg<128, 32, 4, 3, 32, 1, true, false, DB_ATOMIC>;
      cudaError_t e = tc2_fj_runtime::set_smem((const void*)tc2_a100::attn2_bwd_dq_gen_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      dim3 grid((unsigned)((L + 127) / 128), (unsigned)((L + 3) / 4), (unsigned)dqp.H);
      tc2_a100::attn2_bwd_dq_gen_kernel<G><<<grid, G::NTHR, G::SMEM, stream>>>(dqp);
    } else {
      using G = tc2_a100::DqGenCfg<128, 32, 4, 3, 32, 1, true, true, DB_ATOMIC>;
      cudaError_t e = tc2_fj_runtime::set_smem((const void*)tc2_a100::attn2_bwd_dq_gen_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      dim3 grid((unsigned)((L + 127) / 128), (unsigned)((L + 3) / 4), (unsigned)dqp.H);
      tc2_a100::attn2_bwd_dq_gen_kernel<G><<<grid, G::NTHR, G::SMEM, stream>>>(dqp);
    }
  }
  return cudaGetLastError();
}

static cudaError_t dispatch_attn_dkv(const a100::Dkv2Params& dkcp, int L, int bm, cudaStream_t stream, bool warmup = false) {
  const bool qtail64 = (L % 64) != 0;
  const bool qtail128 = (L % 128) != 0;
  const bool ktail = (L % 32) != 0;
  if (bm == 64) {
    if (!qtail64 && !ktail) {
      using G = tc2_a100::DkvGenCfg<64, 32, 4, 32, 2, false, false>;
      cudaError_t e = tc2_fj_runtime::set_smem((const void*)tc2_a100::attn2_bwd_dkv_gen_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      dim3 grid((unsigned)((L + 63) / 64), (unsigned)L, (unsigned)dkcp.H);
      tc2_a100::attn2_bwd_dkv_gen_kernel<G><<<grid, G::NTHR, G::SMEM, stream>>>(dkcp);
    } else if (!ktail) {
      using G = tc2_a100::DkvGenCfg<64, 32, 4, 32, 2, true, false>;
      cudaError_t e = tc2_fj_runtime::set_smem((const void*)tc2_a100::attn2_bwd_dkv_gen_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      dim3 grid((unsigned)((L + 63) / 64), (unsigned)L, (unsigned)dkcp.H);
      tc2_a100::attn2_bwd_dkv_gen_kernel<G><<<grid, G::NTHR, G::SMEM, stream>>>(dkcp);
    } else {
      using G = tc2_a100::DkvGenCfg<64, 32, 4, 32, 2, true, true>;
      cudaError_t e = tc2_fj_runtime::set_smem((const void*)tc2_a100::attn2_bwd_dkv_gen_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      dim3 grid((unsigned)((L + 63) / 64), (unsigned)L, (unsigned)dkcp.H);
      tc2_a100::attn2_bwd_dkv_gen_kernel<G><<<grid, G::NTHR, G::SMEM, stream>>>(dkcp);
    }
  } else {
    if (!qtail128 && !ktail) {
      using G = a100::Dkv2Cfg<32, 4, 32, 2, false>;
      cudaError_t e = tc2_fj_runtime::set_smem((const void*)a100::attn2_bwd_dkv_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      a100::attn2_bwd_dkv_kernel<G><<<dim3(L / 128, L, dkcp.H), G::NTHR, G::SMEM, stream>>>(dkcp);
    } else if (!ktail) {
      using G = tc2_a100::DkvGenCfg<128, 32, 4, 32, 2, true, false>;
      cudaError_t e = tc2_fj_runtime::set_smem((const void*)tc2_a100::attn2_bwd_dkv_gen_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      dim3 grid((unsigned)((L + 127) / 128), (unsigned)L, (unsigned)dkcp.H);
      tc2_a100::attn2_bwd_dkv_gen_kernel<G><<<grid, G::NTHR, G::SMEM, stream>>>(dkcp);
    } else {
      using G = tc2_a100::DkvGenCfg<128, 32, 4, 32, 2, true, true>;
      cudaError_t e = tc2_fj_runtime::set_smem((const void*)tc2_a100::attn2_bwd_dkv_gen_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      dim3 grid((unsigned)((L + 127) / 128), (unsigned)L, (unsigned)dkcp.H);
      tc2_a100::attn2_bwd_dkv_gen_kernel<G><<<grid, G::NTHR, G::SMEM, stream>>>(dkcp);
    }
  }
  return cudaGetLastError();
}

// -----------------------------------------------------------------------------
// Exercise the real dispatch tables without launching. For each BM these
// lengths select the aligned, Q-tail and Q+K-tail specializations.
extern "C" int tc2_fj_triattn_warmup() {
  return tc2_fj_runtime::warm_devices([](int dev) -> cudaError_t {
    auto err = tc2_fj_runtime::load_kernels(
        pack_af2_triattn_kernel, tc2_a100::pack_af2_f1_kernel, tc2_a100::pack_af2_b1_kernel,
        a100::ln_rows_kernel<128, 0>, a100::ln_rows_kernel<128, 8>, add_bias_rows_kernel,
        compute_any_live_kernel, bias_planes_devguard_kernel, bias_planes_guarded_kernel,
        tc2_a100::f3_bias_guarded_kernel<4, 2, false>, tc2_a100::f3_bias_guarded_kernel<4, 2, true>,
        tc2_a100::f3_bias_guarded_kernel<8, 2, false>, tc2_a100::f3_bias_guarded_kernel<8, 2, true>,
        gate_rows_guarded_kernel, out_rows_bias_kernel, dy_rows_drop_kernel, tc2_a100::b3_sm120_fused_kernel<4>,
        a100::dy_rows_kernel, tc2_a100::gate_bwd_rows_guarded_damod_kernel, a100::db_reduce_kernel,
        tc2_a100::bias_transpose_gen_kernel<true>, tc2_a100::bias_transpose_gen_kernel<false>,
        tc2_a100::b1_sm120_fused_kernel<8, true>, tc2_a100::b1_sm120_fused_kernel<8, false>,
        tc2_a100::ln_bwd_rows_gen_kernel<128, true>, tc2_a100::ln_bwd_rows_gen_kernel<128, false>);
    if (err != cudaSuccess) return err;
    err = tc2_fj_runtime::set_smem((const void*)tc2_a100::f1_sm120_guarded_kernel<2, 2>,
                                   tc2_a100::F1_SM120_SMEM);
    if (err != cudaSuccess) return err;
    err = tc2_fj_runtime::set_smem((const void*)tc2_a100::f1_sm120_guarded_kernel<1, 2>,
                                   tc2_a100::F1_SM120_SMEM);
    if (err != cudaSuccess) return err;
    for (int bm : {64, 128}) {
      for (int L : {128, 96, 72}) {
        err = dispatch_attn_fwd({}, L, bm, nullptr, true);
        if (err == cudaSuccess) err = dispatch_attn_dq<false>({}, L, bm, nullptr, true);
        if (err == cudaSuccess) err = dispatch_attn_dq<true>({}, L, bm, nullptr, true);
        if (err == cudaSuccess) err = dispatch_attn_dkv({}, L, bm, nullptr, true);
        if (err != cudaSuccess) return err;
      }
    }
    return ScopedCublasHandle::warmup(dev);
  });
}

// Forward launch (uses arena scratch!)
// -----------------------------------------------------------------------------
static cudaError_t launch_triattn_fwd(
    const bf* x, const uint8_t* key_mask, const uint8_t* row_valid,
    const bf* wp_fold, const bf* wp_bare, const bf* wb_bare, const bf* b_bare,
    const bf* wp_f1, const float* bvec_f1,
    const bf* bo, const bf* wo,
    bf* out, float* stats, bf* y, bf* bias, bf* o, float* lse,
    void* scratch_ptr,
    int L, int transposed, float eps, bool save_train, int32_t flags,
    cudaStream_t stream, void* workspace = nullptr,
    const uint8_t* keep_u8 = nullptr, const float* kr_ptr = nullptr) {
  constexpr int D = 128, H = 4, DHp = 128, N = 520, hd = 32;
  if (L < 64 || (L % 8) != 0) return cudaErrorInvalidValue;
  if ((keep_u8 == nullptr) != (kr_ptr == nullptr)) return cudaErrorInvalidValue;
  const size_t T = (size_t)L * L;

  const int lt_mode = (flags & TA_FLAG_USE_LT) != 0;
  const bool fuse_res = (flags & TA_FLAG_FUSE_RESIDUAL) != 0;
  const bool use_f1 = (flags & TA_FLAG_USE_F1) != 0;
  const bool use_f3 = (flags & TA_FLAG_USE_F3) != 0;
  const bool use_split = (flags & TA_FLAG_USE_SPLIT) != 0;
  const int y_ld = y_stride(flags);
  const int bm = pick_bm_fwd(L, flags);

  int dev = 0;
  cudaGetDevice(&dev);
  const int nsm = get_num_sms(dev);

  ScratchArena arena(scratch_ptr);
  bf* xh_ws = nullptr;
  bf* a_ws = nullptr;
  bf* yo_ws = nullptr;
  bf* pb_ws = nullptr;
  int* any_live_ws = nullptr;
  if (!use_f1) {
    const size_t xh_b = T * (size_t)xh_stride(flags) * sizeof(bf);
    const size_t ayo_b = use_f3 ? 0u : (T * 128u * sizeof(bf));
    uint8_t* shared = arena.alloc<uint8_t>(std::max(xh_b, ayo_b));
    xh_ws = reinterpret_cast<bf*>(shared);
    if (!use_f3) {
      a_ws = reinterpret_cast<bf*>(shared);
      yo_ws = arena.alloc<bf>(T * 128u);
    }
    if (use_split) pb_ws = arena.alloc<bf>(T * 8u);
    any_live_ws = arena.alloc<int>(1);
  } else if (!use_f3) {
    a_ws = arena.alloc<bf>(T * 128u);
    yo_ws = arena.alloc<bf>(T * 128u);
  }

  cudaError_t err = cudaSuccess;

  // 1-3) Front: LayerNorm + QKVGB + guarded bias planes
  if (use_f1) {
    tc2_a100::F1Sm120Params fp{};
    fp.x = x; fp.wp_f1 = wp_f1; fp.bvec_f1 = bvec_f1;
    fp.mask = key_mask; fp.y = y; fp.bias = bias;
    fp.stats = save_train ? stats : nullptr;
    fp.T = T; fp.L = L; fp.transposed = transposed; fp.eps = eps;
    if (flags & TA_FLAG_F1_MT1) {
      constexpr size_t TOK_PER_CTA = (size_t)tc2_a100::F1_SM120_NW * 16u;
      const unsigned grid_f1 = (unsigned)((T + TOK_PER_CTA - 1) / TOK_PER_CTA);
      err = tc2_fj_runtime::set_smem((const void*)tc2_a100::f1_sm120_guarded_kernel<1, 2>,
                                     tc2_a100::F1_SM120_SMEM, stream);
      if (err != cudaSuccess) return err;
      tc2_a100::f1_sm120_guarded_kernel<1, 2><<<grid_f1, tc2_a100::F1_SM120_NTHR, tc2_a100::F1_SM120_SMEM, stream>>>(fp);
    } else {
      constexpr size_t TOK_PER_CTA = (size_t)tc2_a100::F1_SM120_NW * 32u;
      const unsigned grid_f1 = (unsigned)((T + TOK_PER_CTA - 1) / TOK_PER_CTA);
      err = tc2_fj_runtime::set_smem((const void*)tc2_a100::f1_sm120_guarded_kernel<2, 2>,
                                     tc2_a100::F1_SM120_SMEM, stream);
      if (err != cudaSuccess) return err;
      tc2_a100::f1_sm120_guarded_kernel<2, 2><<<grid_f1, tc2_a100::F1_SM120_NTHR, tc2_a100::F1_SM120_SMEM, stream>>>(fp);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
  } else {
    using S = a100::RowShape<D>;
    const unsigned ln_grid = (unsigned)std::min<int64_t>((T + 8 * S::RPW - 1) / (8 * S::RPW), (int64_t)nsm * 16);
    a100::LnRowsParams lp{};
    lp.x = x; lp.live = row_valid ? row_valid : key_mask; lp.xh = xh_ws; lp.stats = save_train ? stats : nullptr;
    lp.T = T; lp.L = L; lp.transposed = transposed; lp.eps = eps;
    if (use_split) a100::ln_rows_kernel<D, 0><<<ln_grid, 256, 0, stream>>>(lp);
    else a100::ln_rows_kernel<D, 8><<<ln_grid, 256, 0, stream>>>(lp);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    ScopedCublasHandle ch(dev, stream, workspace);
    if (!ch.get()) return cudaErrorInitializationError;
    if (use_split) {
      err = gemm_bf16_bf16(ch.get(), CUBLAS_OP_T, CUBLAS_OP_N, 512, (int)T, D, wp_bare, D, xh_ws, D, y, 512, stream, lt_mode);
      if (err != cudaSuccess) return err;
      add_bias_rows_kernel<<<(unsigned)((T * 64u + 255) / 256), 256, 0, stream>>>(y, b_bare, T, 512, 512);
      err = gemm_bf16_bf16(ch.get(), CUBLAS_OP_T, CUBLAS_OP_N, 8, (int)T, D, wb_bare, D, xh_ws, D, pb_ws, 8, stream, lt_mode);
      if (err != cudaSuccess) return err;
      add_bias_rows_kernel<<<(unsigned)((T + 255) / 256), 256, 0, stream>>>(pb_ws, b_bare + 512, T, 8, 8);
    } else {
      err = gemm_bf16_bf16(ch.get(), CUBLAS_OP_T, CUBLAS_OP_N, N, (int)T, D + 8, wp_fold, D + 8, xh_ws, D + 8, y, N, stream, lt_mode);
      if (err != cudaSuccess) return err;
    }

    if (key_mask != nullptr && any_live_ws != nullptr) {
      compute_any_live_kernel<<<1, 128, 0, stream>>>(key_mask, any_live_ws, L);
      bias_planes_devguard_kernel<<<(unsigned)((T + 255) / 256), 256, 0, stream>>>(
          use_split ? pb_ws : y, key_mask, any_live_ws, bias, use_split ? 8 : N, use_split ? 0 : 4 * DHp, H, L);
    } else {
      bias_planes_guarded_kernel<<<(unsigned)((T + 255) / 256), 256, 0, stream>>>(
          use_split ? pb_ws : y, key_mask, bias, use_split ? 8 : N, use_split ? 0 : 4 * DHp, H, L, 1);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
  }

  // 4) Attention core forward
  a100::Lay ly{y_ld, (long long)L * y_ld, (long long)T * y_ld, 32};
  a100::Lay lo{DHp, (long long)L * DHp, (long long)T * DHp, 32};
  a100::Attn2Params ap{};
  ap.q = y; ap.k = y + DHp; ap.v = y + 2 * DHp;
  ap.bias = bias; ap.rowmask = nullptr;
  ap.out = o; ap.lse = save_train ? lse : nullptr;
  ap.lq = ly; ap.lk = ly; ap.lv = ly; ap.lo = lo;
  ap.L = L; ap.H = H;
  ap.scl = 1.4426950408889634f / std::sqrt((float)hd);
  ap.key_tiles = nullptr;
  err = dispatch_attn_fwd(ap, L, bm, stream);
  if (err != cudaSuccess) return err;

  // 5-7) Back: gate + Wo + bo + optional residual + optional transpose write
  if (use_f3) {
    tc2_a100::F3BiasParams f3p{};
    f3p.o = o; f3p.g = y + 3 * DHp; f3p.wo = wo; f3p.bo = bo;
    f3p.res = fuse_res ? x : nullptr;
    f3p.row_valid = row_valid;
    f3p.out = out; f3p.ldg = y_ld; f3p.ntile = T / 16u;
    f3p.L = L; f3p.transposed = transposed;
    f3p.keep_u8 = keep_u8; f3p.kr_ptr = kr_ptr;
    constexpr int F3_SMEM = 128 * 256 + 128 * 4;
    if ((flags & TA_FLAG_F3_NW4) || L <= 384) {
      const unsigned grid_f3 = (unsigned)std::min<size_t>((f3p.ntile + 3) / 4, (size_t)nsm * 16);
      if (keep_u8 != nullptr) {
        tc2_a100::f3_bias_guarded_kernel<4, 2, true><<<grid_f3, 128, F3_SMEM, stream>>>(f3p);
      } else {
        tc2_a100::f3_bias_guarded_kernel<4, 2, false><<<grid_f3, 128, F3_SMEM, stream>>>(f3p);
      }
    } else {
      const unsigned grid_f3 = (unsigned)std::min<size_t>((f3p.ntile + 7) / 8, (size_t)nsm * 8);
      if (keep_u8 != nullptr) {
        tc2_a100::f3_bias_guarded_kernel<8, 2, true><<<grid_f3, 256, F3_SMEM, stream>>>(f3p);
      } else {
        tc2_a100::f3_bias_guarded_kernel<8, 2, false><<<grid_f3, 256, F3_SMEM, stream>>>(f3p);
      }
    }
    return cudaGetLastError();
  }

  gate_rows_guarded_kernel<<<(unsigned)((T + 7) / 8), dim3(DHp / 8, 8), 0, stream>>>(
      o, y + 3 * DHp, row_valid, a_ws, y_ld, T, DHp, L);
  err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  {
    ScopedCublasHandle ch(dev, stream, workspace);
    if (!ch.get()) return cudaErrorInitializationError;
    err = gemm_bf16_bf16(ch.get(), CUBLAS_OP_T, CUBLAS_OP_N, D, (int)T, DHp, wo, DHp, a_ws, DHp, yo_ws, D, stream, lt_mode);
    if (err != cudaSuccess) return err;
  }

  out_rows_bias_kernel<<<(unsigned)((T + 7) / 8), dim3(D / 8, 8), 0, stream>>>(
      yo_ws, bo, fuse_res ? x : nullptr, out, T, L, D, transposed, row_valid, keep_u8, kr_ptr);
  return cudaGetLastError();
}

// -----------------------------------------------------------------------------
// Backward dX launch (uses arena scratch!)
// -----------------------------------------------------------------------------
static cudaError_t launch_triattn_bwd_dx(
    const bf* x, const bf* dout, const uint8_t* row_valid,
    const bf* w_plain, const bf* wp_b1, const bf* wb, const bf* wo, const float* gamma,
    const bf* y, const bf* bias, const bf* o, const float* lse, const float* stats,
    const bf* xh_opt,
    bf* dpair,
    void* scratch_ptr,
    float* go_dw, float* g_dw, float* gb_dw,
    int L, int transposed, bool include_dw, int32_t flags,
    cudaStream_t stream, void* workspace = nullptr,
    const uint8_t* keep_u8 = nullptr, const float* kr_ptr = nullptr) {
  constexpr int D = 128, H = 4, DHp = 128, hd = 32, ROWS = 4;
  if (L < 64 || (L % 8) != 0) return cudaErrorInvalidValue;
  const size_t T = (size_t)L * L;

  const int lt_mode = (flags & TA_FLAG_USE_LT) != 0;
  const bool fuse_res = (flags & TA_FLAG_FUSE_RESIDUAL) != 0;
  const bool db_atomic = (flags & TA_FLAG_DB_ATOMIC) != 0;
  const bool use_b3 = (flags & TA_FLAG_USE_B3) != 0 && !include_dw;
  const bool use_b1 = (flags & TA_FLAG_USE_B1) != 0 && !include_dw;
  if (use_b1 && !wp_b1) return cudaErrorInvalidValue;
  const bool has_drop = (keep_u8 != nullptr && kr_ptr != nullptr);
  const bool no_dy_copy = (((flags & TA_FLAG_NO_DY_COPY) != 0 && !has_drop) || use_b3) && !include_dw;
  const int y_ld = y_stride(flags);
  const int bm = pick_bm_bwd(L, flags);
  const size_t groups = (size_t)((L + ROWS - 1) / ROWS);

  int dev = 0;
  cudaGetDevice(&dev);
  const int nsm = get_num_sms(dev);

  ScratchArena arena(scratch_ptr);
  bf* dy_ws = no_dy_copy ? nullptr : arena.alloc<bf>(T * 128u);
  bf* da_dxn_ws = (use_b3 && use_b1) ? nullptr : arena.alloc<bf>(T * (size_t)DHp);
  bf* dqkvg = arena.alloc<bf>(T * (size_t)(4 * DHp));
  bf* dov = arena.alloc<bf>(T * (size_t)DHp);
  float* delta = arena.alloc<float>((size_t)H * T);
  bf* bias_t = arena.alloc<bf>((size_t)H * T);
  float* db_f32 = db_atomic ? arena.alloc<float>((size_t)H * T) : nullptr;
  bf* dbp = db_atomic ? nullptr : arena.alloc<bf>(groups * (size_t)H * T);
  bf* db = db_atomic ? nullptr : arena.alloc<bf>((size_t)H * T);
  bf* a_ws = include_dw ? arena.alloc<bf>(T * (size_t)DHp) : nullptr;

  cudaError_t err = cudaSuccess;

  // 1-3) Back-front: da = dout @ wo + gate_bwd + delta
  const bf* dy_in = dout;
  if (use_b3) {
    tc2_a100::B3Sm120Params b3p{};
    b3p.dout = dout; b3p.o = o; b3p.g = y + 3 * DHp; b3p.wo = wo;
    b3p.row_valid = row_valid;
    b3p.dov = dov; b3p.dg = dqkvg + 3 * DHp; b3p.delta = delta;
    b3p.ldg = y_ld; b3p.lddg = 4 * DHp; b3p.ntile = T / 16u;
    b3p.L = L; b3p.transposed = transposed;
    b3p.keep_u8 = keep_u8; b3p.kr_ptr = kr_ptr;
    const unsigned grid_b3 = (unsigned)std::min<size_t>((b3p.ntile + 3) / 4, (size_t)nsm * 16);
    constexpr int B3_SMEM = 128 * 256;
    tc2_a100::b3_sm120_fused_kernel<4><<<grid_b3, 128, B3_SMEM, stream>>>(b3p);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
  } else {
    if (!no_dy_copy && (transposed || has_drop)) {
      if (has_drop) {
        dy_rows_drop_kernel<<<(unsigned)((T + 7) / 8), dim3(D / 8, 8), 0, stream>>>(
            dout, keep_u8, kr_ptr, row_valid, dy_ws, T, L, D, transposed);
      } else {
        a100::DyRowsParams dp{};
        dp.dout = dout; dp.ds = nullptr; dp.dy = dy_ws;
        dp.T = T; dp.L = L; dp.D = D; dp.transposed = 1;
        a100::dy_rows_kernel<<<(unsigned)((T + 7) / 8), dim3(D / 8, 8), 0, stream>>>(dp);
      }
      err = cudaGetLastError();
      if (err != cudaSuccess) return err;
      dy_in = dy_ws;
    }
    {
      ScopedCublasHandle ch(dev, stream, workspace);
      if (!ch.get()) return cudaErrorInitializationError;
      err = gemm_bf16_bf16(ch.get(), CUBLAS_OP_N, CUBLAS_OP_N, DHp, (int)T, D, wo, DHp, dy_in, D, da_dxn_ws, DHp, stream, lt_mode);
      if (err != cudaSuccess) return err;
    }

    // 3) Guarded gate backward (reads da_mod directly if no_dy_copy && transposed!)
    const int da_transposed = (no_dy_copy && transposed) ? 1 : 0;
    tc2_a100::gate_bwd_rows_guarded_damod_kernel<<<(unsigned)((T + 7) / 8), dim3(DHp / 8, 8), H * 8 * sizeof(float), stream>>>(
        da_dxn_ws, o, y + 3 * DHp, row_valid,
        dqkvg + 3 * DHp, dov, include_dw ? a_ws : nullptr, delta,
        y_ld, 4 * DHp, T, DHp, L, H, da_transposed);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    if (include_dw && go_dw != nullptr && a_ws != nullptr) {
      ScopedCublasHandle ch(dev, stream, workspace);
      if (!ch.get()) return cudaErrorInitializationError;
      err = gemm_bf16_f32(ch.get(), CUBLAS_OP_N, CUBLAS_OP_T, DHp, D, (int)T, a_ws, DHp, dy_in, D, go_dw, DHp);
      if (err != cudaSuccess) return err;
    }
  }

  // 4) Attention core backward
  const float sm_scale = 1.0f / std::sqrt((float)hd);
  const float scl = 1.4426950408889634f * sm_scale;
  a100::Lay ly{y_ld, (long long)L * y_ld, (long long)T * y_ld, 32};
  a100::Lay lo{DHp, (long long)L * DHp, (long long)T * DHp, 32};
  a100::Lay ld{4 * DHp, (long long)L * 4 * DHp, (long long)T * 4 * DHp, 32};

  if (db_atomic) {
    err = cudaMemsetAsync(db_f32, 0, (size_t)H * T * sizeof(float), stream);
    if (err != cudaSuccess) return err;
  }

  tc2_a100::DqGenParams dqp{};
  dqp.q = y; dqp.k = y + DHp; dqp.v = y + 2 * DHp;
  dqp.dov = dov; dqp.bias = bias;
  dqp.lse = lse; dqp.delta = delta;
  dqp.dq = dqkvg; dqp.dbp = dbp; dqp.db_f32 = db_f32;
  dqp.lq = ly; dqp.lk = ly; dqp.lv = ly; dqp.ld = lo; dqp.ldq = ld;
  dqp.L = L; dqp.H = H; dqp.ZH = H; dqp.scl = scl; dqp.sm_scale = sm_scale;

  if (db_atomic) err = dispatch_attn_dq<true>(dqp, L, bm, stream);
  else err = dispatch_attn_dq<false>(dqp, L, bm, stream);
  if (err != cudaSuccess) return err;

  if (!db_atomic) {
    const long long plane8 = ((long long)H * (long long)T) / 8;
    a100::db_reduce_kernel<<<(unsigned)((plane8 + 255) / 256), 256, 0, stream>>>(dbp, db, (int)groups, plane8);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
  }

  const dim3 bt_grid((unsigned)((L + 31) / 32), (unsigned)((L + 31) / 32), (unsigned)H);
  if ((L % 32) == 0) tc2_a100::bias_transpose_gen_kernel<true><<<bt_grid, 256, 0, stream>>>(bias, bias_t, L);
  else tc2_a100::bias_transpose_gen_kernel<false><<<bt_grid, 256, 0, stream>>>(bias, bias_t, L);
  err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  a100::Dkv2Params dkcp{};
  dkcp.q = y; dkcp.k = y + DHp; dkcp.v = y + 2 * DHp;
  dkcp.dov = dov; dkcp.bias_t = bias_t; dkcp.rowmask = nullptr;
  dkcp.lse = lse; dkcp.delta = delta;
  dkcp.dk = dqkvg + DHp; dkcp.dv = dqkvg + 2 * DHp;
  dkcp.lq = ly; dkcp.lk = ly; dkcp.lv = ly; dkcp.ld = lo; dkcp.ldk = ld; dkcp.ldv = ld;
  dkcp.L = L; dkcp.H = H; dkcp.scl = scl; dkcp.sm_scale = sm_scale;
  err = dispatch_attn_dkv(dkcp, L, bm, stream);
  if (err != cudaSuccess) return err;

  // 5-6) dxn = dqkvg @ w_plain + db @ wb -> LN_bwd (+ optional residual dout)
  if (use_b1) {
    tc2_a100::B1Sm120Params b1p{};
    b1p.row_valid = row_valid;
    b1p.dqkvg = dqkvg; b1p.wp_b1 = wp_b1;
    b1p.db_bf16 = db; b1p.db_f32 = db_f32;
    b1p.wb = wb; b1p.x = x; b1p.stats = stats;
    b1p.dout_res = fuse_res ? dout : nullptr;
    b1p.gamma = gamma; b1p.dpair = dpair;
    b1p.ntile = T / 16u; b1p.L = L; b1p.transposed = transposed;
    const unsigned grid_b1 = (unsigned)((b1p.ntile + 7) / 8);
    if (db_atomic) {
      tc2_a100::b1_sm120_fused_kernel<8, true><<<grid_b1, 256, tc2_a100::B1_SM120_SMEM, stream>>>(b1p);
    } else {
      tc2_a100::b1_sm120_fused_kernel<8, false><<<grid_b1, 256, tc2_a100::B1_SM120_SMEM, stream>>>(b1p);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
  } else {
    {
      ScopedCublasHandle ch(dev, stream, workspace);
      if (!ch.get()) return cudaErrorInitializationError;
      err = gemm_bf16_bf16(ch.get(), CUBLAS_OP_N, CUBLAS_OP_N, D, (int)T, 4 * DHp, w_plain, D, dqkvg, 4 * DHp, da_dxn_ws, D, stream, lt_mode);
      if (err != cudaSuccess) return err;
    }

    tc2_a100::LnBwdGenParams lbp{};
    lbp.row_valid = row_valid;
    lbp.dxn = da_dxn_ws; lbp.db_bf16 = db; lbp.db_f32 = db_f32;
    lbp.wb = wb; lbp.x = x; lbp.stats = stats;
    lbp.dout_res = fuse_res ? dout : nullptr;
    lbp.gamma = gamma; lbp.dpair = dpair;
    lbp.T = T; lbp.L = L; lbp.H = H; lbp.transposed = transposed;
    using S = a100::RowShape<D>;
    const unsigned ln_grid = (unsigned)std::min<int64_t>((T + 8 * S::RPW - 1) / (8 * S::RPW), (int64_t)nsm * 16);
    if (db_atomic) tc2_a100::ln_bwd_rows_gen_kernel<D, true><<<ln_grid, 256, H * D * sizeof(bf), stream>>>(lbp);
    else tc2_a100::ln_bwd_rows_gen_kernel<D, false><<<ln_grid, 256, H * D * sizeof(bf), stream>>>(lbp);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
  }

  if (include_dw && g_dw != nullptr && xh_opt != nullptr) {
    const bool use_split = (flags & TA_FLAG_USE_SPLIT) != 0;
    const int k_xh = use_split ? D : (D + 8);
    ScopedCublasHandle ch(dev, stream, workspace);
    if (!ch.get()) return cudaErrorInitializationError;
    err = gemm_bf16_f32(ch.get(), CUBLAS_OP_N, CUBLAS_OP_T, k_xh, 4 * DHp, (int)T, xh_opt, k_xh, dqkvg, 4 * DHp, g_dw, k_xh);
    if (err != cudaSuccess) return err;
    if (gb_dw != nullptr && db != nullptr) {
      err = gemm_bf16_f32(ch.get(), CUBLAS_OP_N, CUBLAS_OP_N, k_xh, H, (int)T, xh_opt, k_xh, db, (int)T, gb_dw, k_xh);
      if (err != cudaSuccess) return err;
    }
  }
  return cudaSuccess;
}

}  // namespace tc2_fj_triattn

// -----------------------------------------------------------------------------
// Plain C ABI
// -----------------------------------------------------------------------------
extern "C" {

size_t tc2_fj_triattn_fwd_scratch_bytes(int L, int32_t flags) {
  return tc2_fj_triattn::fwd_scratch_bytes(L, flags);
}

size_t tc2_fj_triattn_bwd_scratch_bytes(int L, int32_t flags, int include_dw) {
  return tc2_fj_triattn::bwd_scratch_bytes(L, flags, include_dw != 0, false);
}

size_t tc2_fj_triattn_bwd_drop_scratch_bytes(int L, int32_t flags, int include_dw) {
  return tc2_fj_triattn::bwd_scratch_bytes(L, flags, include_dw != 0, true);
}

size_t tc2_fj_triattn_pool_bytes() {
  int dev = 0;
  cudaGetDevice(&dev);
  return tc2_fj_runtime::ScratchPool::instance().total_bytes(dev);
}

size_t tc2_fj_triattn_release_pool() {
  int dev = 0;
  cudaGetDevice(&dev);
  return tc2_fj_runtime::ScratchPool::instance().release(dev);
}

int tc2_fj_triattn_pack_cabi(
    const void* wq, const void* wk, const void* wv, const void* wg,
    const void* wb, const void* gb, const float* gamma, const float* beta,
    void* wp_fold, void* w_plain, void* wp_bare, void* wb_bare, void* b_bare,
    void* wp_f1, float* bvec_f1, void* wp_b1, void* stream) {
  auto e = tc2_fj_triattn::launch_triattn_pack(
      (const __nv_bfloat16*)wq, (const __nv_bfloat16*)wk,
      (const __nv_bfloat16*)wv, (const __nv_bfloat16*)wg,
      (const __nv_bfloat16*)wb, (const __nv_bfloat16*)gb,
      gamma, beta,
      (__nv_bfloat16*)wp_fold, (__nv_bfloat16*)w_plain,
      (__nv_bfloat16*)wp_bare, (__nv_bfloat16*)wb_bare, (__nv_bfloat16*)b_bare,
      (__nv_bfloat16*)wp_f1, bvec_f1, (__nv_bfloat16*)wp_b1,
      (cudaStream_t)stream);
  return (int)e;
}

int tc2_fj_triattn_fwd_cabi(
    const void* x, const uint8_t* key_mask, const uint8_t* row_valid,
    const void* wp_fold, const void* wp_bare, const void* wb_bare, const void* b_bare,
    const void* wp_f1, const float* bvec_f1,
    const void* bo, const void* wo,
    void* out, float* stats, void* y, void* bias, void* o, float* lse,
    void* scratch_ptr,
    int L, int transposed, float eps, int save_train, int32_t flags,
    void* stream) {
  tc2_fj_runtime::ScratchPool::Lease lease;
  void* sc = scratch_ptr;
  if (sc == nullptr) {
    int dev = 0;
    cudaGetDevice(&dev);
    size_t need = tc2_fj_triattn::fwd_scratch_bytes(L, flags);
    auto pe = tc2_fj_runtime::ScratchPool::instance().acquire(dev, (cudaStream_t)stream, need, &sc, lease);
    if (pe != cudaSuccess) return (int)pe;
  }
  auto e = tc2_fj_triattn::launch_triattn_fwd(
      (const __nv_bfloat16*)x, key_mask, row_valid,
      (const __nv_bfloat16*)wp_fold, (const __nv_bfloat16*)wp_bare,
      (const __nv_bfloat16*)wb_bare, (const __nv_bfloat16*)b_bare,
      (const __nv_bfloat16*)wp_f1, bvec_f1,
      (const __nv_bfloat16*)bo, (const __nv_bfloat16*)wo,
      (__nv_bfloat16*)out, stats, (__nv_bfloat16*)y,
      (__nv_bfloat16*)bias, (__nv_bfloat16*)o, lse,
      sc,
      L, transposed, eps, save_train != 0, flags, (cudaStream_t)stream);
  return (int)e;
}

int tc2_fj_triattn_bwd_dx_cabi(
    const void* x, const void* dout, const uint8_t* row_valid,
    const void* w_plain, const void* wp_b1, const void* wb, const void* wo, const float* gamma,
    const void* y, const void* bias, const void* o, const float* lse, const float* stats,
    const void* xh_opt,
    void* dpair,
    void* scratch_ptr,
    float* go_dw, float* g_dw, float* gb_dw,
    int L, int transposed, int include_dw, int32_t flags,
    void* stream) {
  if ((flags & tc2_fj_triattn::TA_FLAG_USE_B1) && !include_dw && !wp_b1)
    return (int)cudaErrorInvalidValue;
  tc2_fj_runtime::ScratchPool::Lease lease;
  void* sc = scratch_ptr;
  if (sc == nullptr) {
    int dev = 0;
    cudaGetDevice(&dev);
    size_t need = tc2_fj_triattn::bwd_scratch_bytes(L, flags, include_dw != 0);
    auto pe = tc2_fj_runtime::ScratchPool::instance().acquire(dev, (cudaStream_t)stream, need, &sc, lease);
    if (pe != cudaSuccess) return (int)pe;
  }
  auto e = tc2_fj_triattn::launch_triattn_bwd_dx(
      (const __nv_bfloat16*)x, (const __nv_bfloat16*)dout, row_valid,
      (const __nv_bfloat16*)w_plain, (const __nv_bfloat16*)wp_b1,
      (const __nv_bfloat16*)wb, (const __nv_bfloat16*)wo, gamma,
      (const __nv_bfloat16*)y, (const __nv_bfloat16*)bias,
      (const __nv_bfloat16*)o, lse, stats,
      (const __nv_bfloat16*)xh_opt,
      (__nv_bfloat16*)dpair,
      sc,
      go_dw, g_dw, gb_dw,
      L, transposed, include_dw != 0, flags, (cudaStream_t)stream);
  return (int)e;
}

}  // extern "C"

// -----------------------------------------------------------------------------
// XLA FFI handlers
// -----------------------------------------------------------------------------
#ifndef TC2_NO_XLA_FFI
namespace tc2_fj_triattn_ffi {

using bf = __nv_bfloat16;

static ffi::Error PackImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> wq, ffi::Buffer<ffi::BF16> wk,
    ffi::Buffer<ffi::BF16> wv, ffi::Buffer<ffi::BF16> wg,
    ffi::Buffer<ffi::BF16> wb, ffi::Buffer<ffi::BF16> gb,
    ffi::Buffer<ffi::F32> gamma, ffi::Buffer<ffi::F32> beta,
    ffi::ResultBuffer<ffi::BF16> wp_fold,
    ffi::ResultBuffer<ffi::BF16> w_plain,
    ffi::ResultBuffer<ffi::BF16> wp_bare,
    ffi::ResultBuffer<ffi::BF16> wb_bare,
    ffi::ResultBuffer<ffi::BF16> b_bare,
    ffi::ResultBuffer<ffi::BF16> wp_f1,
    ffi::ResultBuffer<ffi::F32> bvec_f1,
    ffi::ResultBuffer<ffi::BF16> wp_b1) {
  auto err = tc2_fj_triattn::launch_triattn_pack(
      (const bf*)wq.typed_data(), (const bf*)wk.typed_data(),
      (const bf*)wv.typed_data(), (const bf*)wg.typed_data(),
      (const bf*)wb.typed_data(), (const bf*)gb.typed_data(),
      gamma.typed_data(), beta.typed_data(),
      (bf*)wp_fold->typed_data(), (bf*)w_plain->typed_data(),
      (bf*)wp_bare->typed_data(), (bf*)wb_bare->typed_data(),
      (bf*)b_bare->typed_data(),
      (bf*)wp_f1->typed_data(), bvec_f1->typed_data(),
      (bf*)wp_b1->typed_data(), stream);
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

// Pooled Fwd handler (ZERO scratch ResultBuffers!).
static ffi::Error FwdPoolImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> x, ffi::Buffer<ffi::U8> key_mask, ffi::Buffer<ffi::U8> row_valid,
    ffi::Buffer<ffi::BF16> wp_fold, ffi::Buffer<ffi::BF16> wp_bare,
    ffi::Buffer<ffi::BF16> wb_bare, ffi::Buffer<ffi::BF16> b_bare,
    ffi::Buffer<ffi::BF16> wp_f1, ffi::Buffer<ffi::F32> bvec_f1,
    ffi::Buffer<ffi::BF16> bo, ffi::Buffer<ffi::BF16> wo,
    int32_t transposed, float eps, int32_t flags,
    ffi::ResultBuffer<ffi::BF16> out,
    ffi::ResultBuffer<ffi::F32> stats,
    ffi::ResultBuffer<ffi::BF16> y,
    ffi::ResultBuffer<ffi::BF16> bias,
    ffi::ResultBuffer<ffi::BF16> o,
    ffi::ResultBuffer<ffi::F32> lse) {
  const int L = (int)x.dimensions()[0];
  int dev = 0;
  cudaGetDevice(&dev);
  tc2_fj_runtime::ScratchPool::Lease lease;
  void* sc = nullptr;
  const size_t need = tc2_fj_triattn::fwd_scratch_bytes(L, flags);
  auto pe = tc2_fj_runtime::ScratchPool::instance().acquire(dev, stream, need, &sc, lease);
  if (pe != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(pe));
  auto err = tc2_fj_triattn::launch_triattn_fwd(
      (const bf*)x.typed_data(), key_mask.typed_data(), row_valid.typed_data(),
      (const bf*)wp_fold.typed_data(), (const bf*)wp_bare.typed_data(),
      (const bf*)wb_bare.typed_data(), (const bf*)b_bare.typed_data(),
      (const bf*)wp_f1.typed_data(), bvec_f1.typed_data(),
      (const bf*)bo.typed_data(), (const bf*)wo.typed_data(),
      (bf*)out->typed_data(), stats->typed_data(),
      (bf*)y->typed_data(), (bf*)bias->typed_data(),
      (bf*)o->typed_data(), lse->typed_data(),
      sc, L, (int)transposed, eps, true, flags, stream);
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

// Single-flat-arena XLA ResultBuffer Fwd handler (for PREALLOCATE=true/false A/B).
static ffi::Error FwdArenaImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> x, ffi::Buffer<ffi::U8> key_mask, ffi::Buffer<ffi::U8> row_valid,
    ffi::Buffer<ffi::BF16> wp_fold, ffi::Buffer<ffi::BF16> wp_bare,
    ffi::Buffer<ffi::BF16> wb_bare, ffi::Buffer<ffi::BF16> b_bare,
    ffi::Buffer<ffi::BF16> wp_f1, ffi::Buffer<ffi::F32> bvec_f1,
    ffi::Buffer<ffi::BF16> bo, ffi::Buffer<ffi::BF16> wo,
    int32_t transposed, float eps, int32_t flags,
    ffi::ResultBuffer<ffi::BF16> out,
    ffi::ResultBuffer<ffi::F32> stats,
    ffi::ResultBuffer<ffi::BF16> y,
    ffi::ResultBuffer<ffi::BF16> bias,
    ffi::ResultBuffer<ffi::BF16> o,
    ffi::ResultBuffer<ffi::F32> lse,
    ffi::ResultBuffer<ffi::U8> scratch_ws,
    std::optional<ffi::ResultBuffer<ffi::U8>> blas_ws) {
  if (blas_ws && ((*blas_ws)->size_bytes() < tc2_fj_runtime::kCublasWsBytes || (flags & tc2_fj_triattn::TA_FLAG_USE_LT)))
    return ffi::Error::InvalidArgument("Invalid FoldJet command-buffer workspace or mode");
  void* workspace = blas_ws ? (*blas_ws)->typed_data() : nullptr;
  const int L = (int)x.dimensions()[0];
  auto err = tc2_fj_triattn::launch_triattn_fwd(
      (const bf*)x.typed_data(), key_mask.typed_data(), row_valid.typed_data(),
      (const bf*)wp_fold.typed_data(), (const bf*)wp_bare.typed_data(),
      (const bf*)wb_bare.typed_data(), (const bf*)b_bare.typed_data(),
      (const bf*)wp_f1.typed_data(), bvec_f1.typed_data(),
      (const bf*)bo.typed_data(), (const bf*)wo.typed_data(),
      (bf*)out->typed_data(), stats->typed_data(),
      (bf*)y->typed_data(), (bf*)bias->typed_data(),
      (bf*)o->typed_data(), lse->typed_data(),
      (void*)scratch_ws->typed_data(), L, (int)transposed, eps, true, flags, stream, workspace);
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

// Pooled BwdDx handler (ZERO scratch ResultBuffers! Only returns dpair!).
static ffi::Error BwdDxPoolImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> x, ffi::Buffer<ffi::BF16> dout, ffi::Buffer<ffi::U8> row_valid,
    ffi::Buffer<ffi::BF16> w_plain, ffi::Buffer<ffi::BF16> wp_b1, ffi::Buffer<ffi::BF16> wb,
    ffi::Buffer<ffi::BF16> wo, ffi::Buffer<ffi::F32> gamma,
    ffi::Buffer<ffi::BF16> y, ffi::Buffer<ffi::BF16> bias,
    ffi::Buffer<ffi::BF16> o, ffi::Buffer<ffi::F32> lse, ffi::Buffer<ffi::F32> stats,
    int32_t transposed, int32_t flags,
    ffi::ResultBuffer<ffi::BF16> dpair) {
  const int L = (int)x.dimensions()[0];
  int dev = 0;
  cudaGetDevice(&dev);
  tc2_fj_runtime::ScratchPool::Lease lease;
  void* sc = nullptr;
  const size_t need = tc2_fj_triattn::bwd_scratch_bytes(L, flags, false);
  auto pe = tc2_fj_runtime::ScratchPool::instance().acquire(dev, stream, need, &sc, lease);
  if (pe != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(pe));
  auto err = tc2_fj_triattn::launch_triattn_bwd_dx(
      (const bf*)x.typed_data(), (const bf*)dout.typed_data(), row_valid.typed_data(),
      (const bf*)w_plain.typed_data(), (const bf*)wp_b1.typed_data(),
      (const bf*)wb.typed_data(), (const bf*)wo.typed_data(), gamma.typed_data(),
      (const bf*)y.typed_data(), (const bf*)bias.typed_data(),
      (const bf*)o.typed_data(), lse.typed_data(), stats.typed_data(),
      nullptr,
      (bf*)dpair->typed_data(),
      sc, nullptr, nullptr, nullptr,
      L, (int)transposed, false, flags, stream);
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

// Single-flat-arena XLA ResultBuffer BwdDx handler.
static ffi::Error BwdDxArenaImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> x, ffi::Buffer<ffi::BF16> dout, ffi::Buffer<ffi::U8> row_valid,
    ffi::Buffer<ffi::BF16> w_plain, ffi::Buffer<ffi::BF16> wp_b1, ffi::Buffer<ffi::BF16> wb,
    ffi::Buffer<ffi::BF16> wo, ffi::Buffer<ffi::F32> gamma,
    ffi::Buffer<ffi::BF16> y, ffi::Buffer<ffi::BF16> bias,
    ffi::Buffer<ffi::BF16> o, ffi::Buffer<ffi::F32> lse, ffi::Buffer<ffi::F32> stats,
    int32_t transposed, int32_t flags,
    ffi::ResultBuffer<ffi::BF16> dpair,
    ffi::ResultBuffer<ffi::U8> scratch_ws,
    std::optional<ffi::ResultBuffer<ffi::U8>> blas_ws) {
  if (blas_ws && ((*blas_ws)->size_bytes() < tc2_fj_runtime::kCublasWsBytes || (flags & tc2_fj_triattn::TA_FLAG_USE_LT)))
    return ffi::Error::InvalidArgument("Invalid FoldJet command-buffer workspace or mode");
  void* workspace = blas_ws ? (*blas_ws)->typed_data() : nullptr;
  const int L = (int)x.dimensions()[0];
  auto err = tc2_fj_triattn::launch_triattn_bwd_dx(
      (const bf*)x.typed_data(), (const bf*)dout.typed_data(), row_valid.typed_data(),
      (const bf*)w_plain.typed_data(), (const bf*)wp_b1.typed_data(),
      (const bf*)wb.typed_data(), (const bf*)wo.typed_data(), gamma.typed_data(),
      (const bf*)y.typed_data(), (const bf*)bias.typed_data(),
      (const bf*)o.typed_data(), lse.typed_data(), stats.typed_data(),
      nullptr,
      (bf*)dpair->typed_data(),
      (void*)scratch_ws->typed_data(), nullptr, nullptr, nullptr,
      L, (int)transposed, false, flags, stream, workspace);
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

static ffi::Error FwdPoolDropImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> x, ffi::Buffer<ffi::U8> key_mask, ffi::Buffer<ffi::U8> row_valid,
    ffi::Buffer<ffi::BF16> wp_fold, ffi::Buffer<ffi::BF16> wp_bare,
    ffi::Buffer<ffi::BF16> wb_bare, ffi::Buffer<ffi::BF16> b_bare,
    ffi::Buffer<ffi::BF16> wp_f1, ffi::Buffer<ffi::F32> bvec_f1,
    ffi::Buffer<ffi::BF16> bo, ffi::Buffer<ffi::BF16> wo,
    ffi::Buffer<ffi::U8> keep_u8, ffi::Buffer<ffi::F32> kr_ptr,
    int32_t transposed, float eps, int32_t flags,
    ffi::ResultBuffer<ffi::BF16> out,
    ffi::ResultBuffer<ffi::F32> stats,
    ffi::ResultBuffer<ffi::BF16> y,
    ffi::ResultBuffer<ffi::BF16> bias,
    ffi::ResultBuffer<ffi::BF16> o,
    ffi::ResultBuffer<ffi::F32> lse) {
  const int L = (int)x.dimensions()[0];
  int dev = 0;
  cudaGetDevice(&dev);
  tc2_fj_runtime::ScratchPool::Lease lease;
  void* sc = nullptr;
  const size_t need = tc2_fj_triattn::fwd_scratch_bytes(L, flags);
  auto pe = tc2_fj_runtime::ScratchPool::instance().acquire(dev, stream, need, &sc, lease);
  if (pe != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(pe));
  auto err = tc2_fj_triattn::launch_triattn_fwd(
      (const bf*)x.typed_data(), key_mask.typed_data(), row_valid.typed_data(),
      (const bf*)wp_fold.typed_data(), (const bf*)wp_bare.typed_data(),
      (const bf*)wb_bare.typed_data(), (const bf*)b_bare.typed_data(),
      (const bf*)wp_f1.typed_data(), bvec_f1.typed_data(),
      (const bf*)bo.typed_data(), (const bf*)wo.typed_data(),
      (bf*)out->typed_data(), stats->typed_data(),
      (bf*)y->typed_data(), (bf*)bias->typed_data(),
      (bf*)o->typed_data(), lse->typed_data(),
      sc, L, (int)transposed, eps, true, flags, stream, nullptr,
      keep_u8.typed_data(), kr_ptr.typed_data());
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

static ffi::Error FwdArenaDropImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> x, ffi::Buffer<ffi::U8> key_mask, ffi::Buffer<ffi::U8> row_valid,
    ffi::Buffer<ffi::BF16> wp_fold, ffi::Buffer<ffi::BF16> wp_bare,
    ffi::Buffer<ffi::BF16> wb_bare, ffi::Buffer<ffi::BF16> b_bare,
    ffi::Buffer<ffi::BF16> wp_f1, ffi::Buffer<ffi::F32> bvec_f1,
    ffi::Buffer<ffi::BF16> bo, ffi::Buffer<ffi::BF16> wo,
    ffi::Buffer<ffi::U8> keep_u8, ffi::Buffer<ffi::F32> kr_ptr,
    int32_t transposed, float eps, int32_t flags,
    ffi::ResultBuffer<ffi::BF16> out,
    ffi::ResultBuffer<ffi::F32> stats,
    ffi::ResultBuffer<ffi::BF16> y,
    ffi::ResultBuffer<ffi::BF16> bias,
    ffi::ResultBuffer<ffi::BF16> o,
    ffi::ResultBuffer<ffi::F32> lse,
    ffi::ResultBuffer<ffi::U8> scratch_ws,
    std::optional<ffi::ResultBuffer<ffi::U8>> blas_ws) {
  if (blas_ws && ((*blas_ws)->size_bytes() < tc2_fj_runtime::kCublasWsBytes || (flags & tc2_fj_triattn::TA_FLAG_USE_LT)))
    return ffi::Error::InvalidArgument("Invalid FoldJet command-buffer workspace or mode");
  void* workspace = blas_ws ? (*blas_ws)->typed_data() : nullptr;
  const int L = (int)x.dimensions()[0];
  auto err = tc2_fj_triattn::launch_triattn_fwd(
      (const bf*)x.typed_data(), key_mask.typed_data(), row_valid.typed_data(),
      (const bf*)wp_fold.typed_data(), (const bf*)wp_bare.typed_data(),
      (const bf*)wb_bare.typed_data(), (const bf*)b_bare.typed_data(),
      (const bf*)wp_f1.typed_data(), bvec_f1.typed_data(),
      (const bf*)bo.typed_data(), (const bf*)wo.typed_data(),
      (bf*)out->typed_data(), stats->typed_data(),
      (bf*)y->typed_data(), (bf*)bias->typed_data(),
      (bf*)o->typed_data(), lse->typed_data(),
      (void*)scratch_ws->typed_data(), L, (int)transposed, eps, true, flags, stream, workspace,
      keep_u8.typed_data(), kr_ptr.typed_data());
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

static ffi::Error BwdDxPoolDropImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> x, ffi::Buffer<ffi::BF16> dout, ffi::Buffer<ffi::U8> row_valid,
    ffi::Buffer<ffi::BF16> w_plain, ffi::Buffer<ffi::BF16> wp_b1, ffi::Buffer<ffi::BF16> wb,
    ffi::Buffer<ffi::BF16> wo, ffi::Buffer<ffi::F32> gamma,
    ffi::Buffer<ffi::BF16> y, ffi::Buffer<ffi::BF16> bias,
    ffi::Buffer<ffi::BF16> o, ffi::Buffer<ffi::F32> lse, ffi::Buffer<ffi::F32> stats,
    ffi::Buffer<ffi::U8> keep_u8, ffi::Buffer<ffi::F32> kr_ptr,
    int32_t transposed, int32_t flags,
    ffi::ResultBuffer<ffi::BF16> dpair) {
  const int L = (int)x.dimensions()[0];
  int dev = 0;
  cudaGetDevice(&dev);
  tc2_fj_runtime::ScratchPool::Lease lease;
  void* sc = nullptr;
  const size_t need = tc2_fj_triattn::bwd_scratch_bytes(L, flags, false, true);
  auto pe = tc2_fj_runtime::ScratchPool::instance().acquire(dev, stream, need, &sc, lease);
  if (pe != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(pe));
  auto err = tc2_fj_triattn::launch_triattn_bwd_dx(
      (const bf*)x.typed_data(), (const bf*)dout.typed_data(), row_valid.typed_data(),
      (const bf*)w_plain.typed_data(), (const bf*)wp_b1.typed_data(),
      (const bf*)wb.typed_data(), (const bf*)wo.typed_data(), gamma.typed_data(),
      (const bf*)y.typed_data(), (const bf*)bias.typed_data(),
      (const bf*)o.typed_data(), lse.typed_data(), stats.typed_data(),
      nullptr,
      (bf*)dpair->typed_data(),
      sc, nullptr, nullptr, nullptr,
      L, (int)transposed, false, flags, stream, nullptr,
      keep_u8.typed_data(), kr_ptr.typed_data());
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

static ffi::Error BwdDxArenaDropImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> x, ffi::Buffer<ffi::BF16> dout, ffi::Buffer<ffi::U8> row_valid,
    ffi::Buffer<ffi::BF16> w_plain, ffi::Buffer<ffi::BF16> wp_b1, ffi::Buffer<ffi::BF16> wb,
    ffi::Buffer<ffi::BF16> wo, ffi::Buffer<ffi::F32> gamma,
    ffi::Buffer<ffi::BF16> y, ffi::Buffer<ffi::BF16> bias,
    ffi::Buffer<ffi::BF16> o, ffi::Buffer<ffi::F32> lse, ffi::Buffer<ffi::F32> stats,
    ffi::Buffer<ffi::U8> keep_u8, ffi::Buffer<ffi::F32> kr_ptr,
    int32_t transposed, int32_t flags,
    ffi::ResultBuffer<ffi::BF16> dpair,
    ffi::ResultBuffer<ffi::U8> scratch_ws,
    std::optional<ffi::ResultBuffer<ffi::U8>> blas_ws) {
  if (blas_ws && ((*blas_ws)->size_bytes() < tc2_fj_runtime::kCublasWsBytes || (flags & tc2_fj_triattn::TA_FLAG_USE_LT)))
    return ffi::Error::InvalidArgument("Invalid FoldJet command-buffer workspace or mode");
  void* workspace = blas_ws ? (*blas_ws)->typed_data() : nullptr;
  const int L = (int)x.dimensions()[0];
  auto err = tc2_fj_triattn::launch_triattn_bwd_dx(
      (const bf*)x.typed_data(), (const bf*)dout.typed_data(), row_valid.typed_data(),
      (const bf*)w_plain.typed_data(), (const bf*)wp_b1.typed_data(),
      (const bf*)wb.typed_data(), (const bf*)wo.typed_data(), gamma.typed_data(),
      (const bf*)y.typed_data(), (const bf*)bias.typed_data(),
      (const bf*)o.typed_data(), lse.typed_data(), stats.typed_data(),
      nullptr,
      (bf*)dpair->typed_data(),
      (void*)scratch_ws->typed_data(), nullptr, nullptr, nullptr,
      L, (int)transposed, false, flags, stream, workspace,
      keep_u8.typed_data(), kr_ptr.typed_data());
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    FjTriattnFwdDropHandler, FwdPoolDropImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("transposed").Attr<float>("eps").Attr<int32_t>("flags")
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::F32>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    FjTriattnFwdArenaDropHandler, FwdArenaDropImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("transposed").Attr<float>("eps").Attr<int32_t>("flags")
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::U8>>()
        .OptionalRet<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    FjTriattnBwdDxDropHandler, BwdDxPoolDropImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("transposed").Attr<int32_t>("flags")
        .Ret<ffi::Buffer<ffi::BF16>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    FjTriattnBwdDxArenaDropHandler, BwdDxArenaDropImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("transposed").Attr<int32_t>("flags")
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::U8>>()
        .OptionalRet<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    FjTriattnPackHandler, PackImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::BF16>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    FjTriattnFwdHandler, FwdPoolImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Attr<int32_t>("transposed").Attr<float>("eps").Attr<int32_t>("flags")
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::F32>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    FjTriattnFwdArenaHandler, FwdArenaImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Attr<int32_t>("transposed").Attr<float>("eps").Attr<int32_t>("flags")
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::U8>>()
        .OptionalRet<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    FjTriattnBwdDxHandler, BwdDxPoolImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("transposed").Attr<int32_t>("flags")
        .Ret<ffi::Buffer<ffi::BF16>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    FjTriattnBwdDxArenaHandler, BwdDxArenaImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("transposed").Attr<int32_t>("flags")
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::U8>>()
        .OptionalRet<ffi::Buffer<ffi::U8>>());

}  // namespace tc2_fj_triattn_ffi
#endif
