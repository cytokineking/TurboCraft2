// Modified by Ariax Bio (2026) for TurboCraft2 FoldJet integration.
// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0 AND Apache-2.0
// Separate TU for FoldJet sm_90a TriangleMultiplication B1 (dW-stripped!).
#include <cuda.h>
#include <cuda_runtime.h>
#include <cudaTypedefs.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>

#define B1_SAVE_DW 0
#define MASTER_FP32 0
#define SINGLE_DEBUG 0
#define B1_LNI 2
#define B1_VEC 1
#define B1_PK 1

#include "vendor/trimul_sm90/single_output_kernel.cuh"

#include "sm90_runtime.cuh"

namespace tc2_sm90_tm {

static inline int get_num_sms_b1(int dev) {
  return tc2_sm90::sm_count(dev);
}

static inline bool make_b1_map(
    CUtensorMap* out, const void* base,
    uint64_t d0, uint64_t d1, uint64_t stride0_bytes,
    uint32_t b0, uint32_t b1, const char* what) {
  auto fn = tc2_sm90::encoder();
  if (!fn) return false;
  uint64_t gdim[2] = {d0, d1};
  uint64_t gstride[1] = {stride0_bytes};
  uint32_t bdim[2] = {b0, b1};
  uint32_t estride[2] = {1, 1};
  alignas(64) CUtensorMap m{};
  CUresult r = fn(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base),
                  gdim, gstride, bdim, estride,
                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                  CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) {
    fprintf(stderr, "trimul sm90 b1 cuTensorMapEncodeTiled(%s) failed: %d\n", what, (int)r);
    return false;
  }
  *out = m;
  return true;
}

cudaError_t launch_b1(
    int L,
    const __nv_bfloat16* x, const __nv_bfloat16* xn, const __nv_bfloat16* tri,
    const __nv_bfloat16* dy, const __nv_bfloat16* wo, const __nv_bfloat16* wgo,
    const float* go, const float* bo_ln,
    const float* bo_bias, const float* bgo_bias,
    const uint8_t* mask_u8,
    __nv_bfloat16* dg, __nv_bfloat16* dt,
    cudaStream_t stream) {
  if (L <= 0 || (L % 64) != 0) return cudaErrorInvalidValue;
  const int M = L * L;
  Params p{};
  if (!make_b1_map(&p.xn, xn, 128ULL, (uint64_t)M, 256ULL, 64, 64, "b1_xn")) return cudaErrorInvalidValue;
  if (!make_b1_map(&p.tri, tri, (uint64_t)M, 128ULL, (uint64_t)M * 2, 64, 128, "b1_tri")) return cudaErrorInvalidValue;
  if (!make_b1_map(&p.dy, dy, 128ULL, (uint64_t)M, 256ULL, 64, 64, "b1_dy")) return cudaErrorInvalidValue;
  if (!make_b1_map(&p.wp, wo, 128ULL, 128ULL, 256ULL, 64, 64, "b1_wp")) return cudaErrorInvalidValue;
  if (!make_b1_map(&p.wg, wgo, 128ULL, 128ULL, 256ULL, 64, 64, "b1_wg")) return cudaErrorInvalidValue;
  if (!make_b1_map(&p.dg, dg, 128ULL, (uint64_t)M, 256ULL, 64, 64, "b1_dg")) return cudaErrorInvalidValue;
  if (!make_b1_map(&p.dt, dt, (uint64_t)M, 128ULL, (uint64_t)M * 2, 64, 16, "b1_dt")) return cudaErrorInvalidValue;
  p.x = x;
  p.ds = nullptr;
  p.gamma = go;
  p.beta = bo_ln;
  p.y = nullptr;
  p.dwg = nullptr;
  p.dwp = nullptr;
  p.dgamma = nullptr;
  p.dbeta = nullptr;
  p.partial = nullptr;
  p.M = M;
  p.L = L;
  p.bo_bias = bo_bias;
  p.bgo_bias = bgo_bias;
  p.mask_u8 = mask_u8;

  {
    cudaError_t e = tc2_sm90::set_smem(single_b1, SMEM, stream);
    if (e != cudaSuccess) return e;
  }
  int dev = 0;
  cudaGetDevice(&dev);
  const int grid = std::min(M / 64, get_num_sms_b1(dev));
  single_b1<<<grid, 256, SMEM, stream>>>(p);
  return cudaGetLastError();
}

cudaError_t warmup_b1() {
  return tc2_sm90::set_smem(single_b1, SMEM);
}

}  // namespace tc2_sm90_tm
