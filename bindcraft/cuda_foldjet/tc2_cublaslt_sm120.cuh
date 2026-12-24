// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
// Thread-safe cached cuBLASLt SM120 BF16 GEMM helper.
#pragma once

#include "scratch_pool.cuh"
#include <cuda.h>
#include <cublas_api.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace tc2_lt {

struct GemmKey {
  int dev;
  int ta;
  int tb;
  int m;
  int n;
  int k;
  int batch;
  int lda;
  int ldb;
  int ldc;
  bool operator==(const GemmKey& o) const {
    return dev == o.dev && ta == o.ta && tb == o.tb &&
           m == o.m && n == o.n && k == o.k && batch == o.batch &&
           lda == o.lda && ldb == o.ldb && ldc == o.ldc;
  }
};

struct GemmKeyHash {
  size_t operator()(const GemmKey& k) const {
    size_t h = (size_t)k.dev * 1315423911u;
    auto mix = [&](int v) {
      h ^= (size_t)v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    mix(k.ta); mix(k.tb);
    mix(k.m); mix(k.n); mix(k.k); mix(k.batch);
    mix(k.lda); mix(k.ldb); mix(k.ldc);
    return h;
  }
};

struct DevCtx {
  cublasLtHandle_t handle = nullptr;
  void* workspace = nullptr;
  size_t ws_bytes = 32ULL << 20;
};

struct CachedPlan {
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t lA = nullptr;
  cublasLtMatrixLayout_t lB = nullptr;
  cublasLtMatrixLayout_t lC = nullptr;
  cublasLtMatmulAlgo_t algo{};
  bool valid = false;
  bool tuned = false;
};

inline std::mutex& ctx_mu() {
  static std::mutex mu;
  return mu;
}

inline DevCtx& get_dev_ctx(int dev) {
  static std::unordered_map<int, DevCtx> ctxs;
  std::lock_guard<std::mutex> lock(ctx_mu());
  auto it = ctxs.find(dev);
  if (it != ctxs.end()) return it->second;
  DevCtx c;
  cublasLtCreate(&c.handle);
  auto res = ctxs.emplace(dev, c);
  return res.first->second;
}

inline int current_dev() {
  int dev = 0;
  cudaGetDevice(&dev);
  return dev;
}

inline bool sm120_device() {
  int major = 0;
  const int dev = current_dev();
  return cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
         major == 12;
}

// Keep Lt workspace disjoint from any enclosing attention scratch lease.
// Each submission gets a local copy of the device handle and workspace pointer.
inline cudaError_t checkout(int dev, cudaStream_t stream, DevCtx& ctx,
                            tc2_fj_runtime::ScratchPool::Lease& lease) {
  static tc2_fj_runtime::ScratchPool workspaces;
  ctx = get_dev_ctx(dev);
  if (!ctx.handle) return cudaErrorLaunchFailure;
  return workspaces.acquire(dev, stream, ctx.ws_bytes, &ctx.workspace, lease);
}

inline bool stream_is_capturing(cudaStream_t stream) {
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &st) != cudaSuccess) return true;
  return st != cudaStreamCaptureStatusNone;
}

inline void init_device_lt() {
  (void)get_dev_ctx(current_dev());
}

inline bool configure_desc(cublasLtMatmulDesc_t desc, cublasOperation_t ta,
                           cublasOperation_t tb) {
  if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) != CUBLAS_STATUS_SUCCESS)
    return false;
  return true;
}

inline CachedPlan& get_plan(
    const GemmKey& key, DevCtx& ctx,
    const void* A, const void* B, void* C,
    cudaStream_t stream, bool allow_tune) {
  static std::mutex mu;
  static std::unordered_map<GemmKey, CachedPlan, GemmKeyHash> cache;
  {
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
  }

  CachedPlan plan;
  cublasLtMatmulPreference_t pref = nullptr;
  auto fail = [&]() -> CachedPlan& {
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (plan.lA) cublasLtMatrixLayoutDestroy(plan.lA);
    if (plan.lB) cublasLtMatrixLayoutDestroy(plan.lB);
    if (plan.lC) cublasLtMatrixLayoutDestroy(plan.lC);
    if (plan.desc) cublasLtMatmulDescDestroy(plan.desc);
    static CachedPlan invalid;
    return invalid;
  };
  if (cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
      !configure_desc(plan.desc, key.ta ? CUBLAS_OP_T : CUBLAS_OP_N, key.tb ? CUBLAS_OP_T : CUBLAS_OP_N))
    return fail();
  const cudaDataType_t ab_type = CUDA_R_16BF;
  const int a_rows = key.ta ? key.k : key.m;
  const int a_cols = key.ta ? key.m : key.k;
  const int b_rows = key.tb ? key.n : key.k;
  const int b_cols = key.tb ? key.k : key.n;
  if (cublasLtMatrixLayoutCreate(&plan.lA, ab_type, a_rows, a_cols, key.lda) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&plan.lB, ab_type, b_rows, b_cols, key.ldb) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&plan.lC, CUDA_R_16BF, key.m, key.n, key.ldc) != CUBLAS_STATUS_SUCCESS)
    return fail();
  if (key.batch > 1) {
    auto set_batch = [&](cublasLtMatrixLayout_t layout, int64_t stride) {
      return cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                               &key.batch, sizeof(key.batch)) == CUBLAS_STATUS_SUCCESS &&
             cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                               &stride, sizeof(stride)) == CUBLAS_STATUS_SUCCESS;
    };
    if (!set_batch(plan.lA, (int64_t)a_rows * a_cols) ||
        !set_batch(plan.lB, (int64_t)b_rows * b_cols) ||
        !set_batch(plan.lC, (int64_t)key.m * key.n)) return fail();
  }

  if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                            &ctx.ws_bytes, sizeof(ctx.ws_bytes)) != CUBLAS_STATUS_SUCCESS)
    return fail();
  cublasLtMatmulHeuristicResult_t heur[16];
  int ret = 0;
  const auto cs = cublasLtMatmulAlgoGetHeuristic(ctx.handle, plan.desc, plan.lA, plan.lB, plan.lC, plan.lC, pref, 16, heur, &ret);
  cublasLtMatmulPreferenceDestroy(pref);
  if (cs == CUBLAS_STATUS_SUCCESS && ret > 0) {
    plan.algo = heur[0].algo;
    plan.valid = true;
    if (allow_tune && ret > 1 && !stream_is_capturing(stream)) {
      const float alpha = 1.0f, beta = 0.0f;
      float best_ms = 1e9f;
      cudaEvent_t ev0 = nullptr, ev1 = nullptr;
      if (cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
        for (int i = 0; i < ret; ++i) {
          if (cublasLtMatmul(ctx.handle, plan.desc, &alpha, A, plan.lA, B, plan.lB, &beta, C, plan.lC, C, plan.lC,
                             &heur[i].algo, ctx.workspace, ctx.ws_bytes, stream) != CUBLAS_STATUS_SUCCESS) {
            continue;
          }
          const int tune_reps = 3;
          cudaEventRecord(ev0, stream);
          for (int r = 0; r < tune_reps; ++r) {
            cublasLtMatmul(ctx.handle, plan.desc, &alpha, A, plan.lA, B, plan.lB, &beta, C, plan.lC, C, plan.lC,
                           &heur[i].algo, ctx.workspace, ctx.ws_bytes, stream);
          }
          cudaEventRecord(ev1, stream);
          if (cudaEventSynchronize(ev1) != cudaSuccess) continue;
          float ms = 0.0f;
          cudaEventElapsedTime(&ms, ev0, ev1);
          if (ms < best_ms) {
            best_ms = ms;
            plan.algo = heur[i].algo;
            plan.tuned = true;
          }
        }
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
      }
    }
  }
  std::lock_guard<std::mutex> lock(mu);
  auto res = cache.emplace(key, plan);
  if (!res.second) {
    // Another thread won the race: destroy our temporary descriptors.
    if (plan.lA) cublasLtMatrixLayoutDestroy(plan.lA);
    if (plan.lB) cublasLtMatrixLayoutDestroy(plan.lB);
    if (plan.lC) cublasLtMatrixLayoutDestroy(plan.lC);
    if (plan.desc) cublasLtMatmulDescDestroy(plan.desc);
  }
  return res.first->second;
}

inline cudaError_t lt_gemm_bf16(
    cublasOperation_t opA, cublasOperation_t opB,
    int m, int n, int k, int batch,
    const __nv_bfloat16* A, int lda,
    const __nv_bfloat16* B, int ldb,
    __nv_bfloat16* C, int ldc,
    cudaStream_t stream) {
  int dev = current_dev();
  if (!sm120_device()) return cudaErrorNotSupported;
  DevCtx ctx;
  tc2_fj_runtime::ScratchPool::Lease lease;
  auto status = checkout(dev, stream, ctx, lease);
  if (status != cudaSuccess) return status;
  GemmKey key{dev, opA == CUBLAS_OP_T ? 1 : 0, opB == CUBLAS_OP_T ? 1 : 0, m, n, k, batch, lda, ldb, ldc};
  CachedPlan& p = get_plan(key, ctx, A, B, C, stream, true);
  if (!p.valid) return cudaErrorLaunchFailure;
  const float alpha = 1.0f, beta = 0.0f;
  cublasStatus_t st = cublasLtMatmul(
      ctx.handle, p.desc, &alpha, A, p.lA, B, p.lB, &beta, C, p.lC, C, p.lC,
      &p.algo, ctx.workspace, ctx.ws_bytes, stream);
  return st == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorLaunchFailure;
}

}  // namespace tc2_lt
