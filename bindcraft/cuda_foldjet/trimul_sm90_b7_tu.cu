// Modified by Ariax Bio (2026) for TurboCraft2 FoldJet integration.
// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0 AND Apache-2.0
// Separate TU for FoldJet sm_90a TriangleMultiplication B7 (dW-stripped cooperative cluster kernel!).
#include <cuda.h>
#include <cuda_runtime.h>
#include <cudaTypedefs.h>
#include <algorithm>
#include <map>
#include <cstdint>
#include <cstdio>

#define B7_SAVE_DW 0
#define MASTER_FP32 0
#define B7_DEBUG_DXN 0
#define B7_HW_CLUSTER 2
#define B7_MULTICAST 0
#define B7_RING_DEPTH 8
#define B7_TRANSPOSE_PART 1
#define B7_REDUCE_NATIVE 1
#define B7_PRODUCER_REGS 32
#define B7_RING_CHUNK 16384
#define B7_GATEFIRST 0
#define B7_RING_TENSOR 0
#define B7_ROLLING 1
#define B7_LNPREFETCH 0
#define B7_PREFETCH 0
#define B7_CONSUMERS 8
#define B7_REUSE_DP 1

#include "vendor/trimul_sm90/single_b7_joint.cuh"

#include "sm90_runtime.cuh"

namespace tc2_sm90_tm {

static inline bool make_b7_map(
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
                  CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) {
    fprintf(stderr, "trimul sm90 b7 cuTensorMapEncodeTiled(%s) failed: %d\n", what, (int)r);
    return false;
  }
  *out = m;
  return true;
}

static bool ensure_b7_attr(cudaStream_t stream) {
  return tc2_sm90::set_smem(b7_joint, SMEM, stream) == cudaSuccess;
}

static int query_b7_clusters(int dev, cudaStream_t stream, bool strict) {
  static std::mutex mutex;
  static std::map<int, int> cached;
  std::lock_guard<std::mutex> lock(mutex);
  if (cached[dev] > 0) return cached[dev];
  if (!ensure_b7_attr(stream)) return 0;
  int max_hw_clusters = 0;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(GROUP, 1, 1);
  cfg.blockDim = dim3(THREADS, 1, 1);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = B7_HW_CLUSTER;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  cudaError_t err = cudaOccupancyMaxActiveClusters(&max_hw_clusters, b7_joint, &cfg);
  int max_groups = 0;
  if (err == cudaSuccess && max_hw_clusters > 0) {
    const int hw_per_group = GROUP / B7_HW_CLUSTER;  // 16 / 2 = 8
    max_groups = max_hw_clusters / hw_per_group;
  } else {
    if (strict) return 0;
    int nsm = 0;
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    max_groups = std::max(1, (nsm * 2) / GROUP);
  }
  max_groups = std::max(1, std::min(16, max_groups));
  if (err == cudaSuccess && max_hw_clusters > 0) cached[dev] = max_groups;
  return max_groups;
}

int max_b7_clusters(int dev, cudaStream_t stream) {
  return std::max(1, query_b7_clusters(dev, stream, false));
}

cudaError_t warmup_b7() {
  int dev;
  auto err = cudaGetDevice(&dev);
  if (err != cudaSuccess) return err;
  return query_b7_clusters(dev, nullptr, true) > 0 ? cudaSuccess : cudaErrorInvalidConfiguration;
}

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
    uint8_t* ring_ws, unsigned* flags_ws, int clusters_alloc,
    cudaStream_t stream) {
  if (L <= 0 || (L % 64) != 0) return cudaErrorInvalidValue;
  if (!ensure_b7_attr(stream)) return cudaErrorInvalidConfiguration;
  int dev = 0;
  cudaGetDevice(&dev);
  const int M = L * L;
  const int tiles = M / 64;
  int clusters = std::min(clusters_alloc, max_b7_clusters(dev, stream));
  clusters = std::max(1, std::min(clusters, tiles));
  const int count = clusters * GROUP;

  cudaError_t err = cudaMemsetAsync(flags_ws, 0, (size_t)clusters * RINGS * (SOURCES + 2) * sizeof(unsigned), stream);
  if (err != cudaSuccess) return err;

  Params p{};
  if (!make_b7_map(&p.xn, xn, 128ULL, (uint64_t)M, 256ULL, 64, 64, "b7_xn")) return cudaErrorInvalidValue;
  if (!make_b7_map(&p.wp, w1, 128ULL, 512ULL, 256ULL, 64, 64, "b7_w1")) return cudaErrorInvalidValue;
  if (!make_b7_map(&p.dl, dl, (uint64_t)M, 128ULL, (uint64_t)M * 2, 64, 32, "b7_dl")) return cudaErrorInvalidValue;
  if (!make_b7_map(&p.dr, dr, (uint64_t)M, 128ULL, (uint64_t)M * 2, 64, 32, "b7_dr")) return cudaErrorInvalidValue;
  if (!make_b7_map(&p.dg, dg, 128ULL, (uint64_t)M, 256ULL, 64, 64, "b7_dg")) return cudaErrorInvalidValue;
  // wt5 layout: [0]=wl^T, [1]=wlg^T, [2]=wr^T, [3]=wrg^T, [4]=wgo^T (each [128, 128]).
  constexpr size_t kW = 128ULL * 128ULL;
  if (!make_b7_map(&p.wgate, wt5 + 4 * kW, 128ULL, 128ULL, 256ULL, 64, 128, "b7_wgate")) return cudaErrorInvalidValue;
  if (!make_b7_map(&p.x, x, 128ULL, (uint64_t)M, 256ULL, 64, 64, "b7_x")) return cudaErrorInvalidValue;
  if (!make_b7_map(&p.res, dy, 128ULL, (uint64_t)M, 256ULL, 64, 64, "b7_res")) return cudaErrorInvalidValue;
  if (!make_b7_map(&p.dx, dx, 128ULL, (uint64_t)M, 256ULL, 64, 64, "b7_dx")) return cudaErrorInvalidValue;
  if (!make_b7_map(&p.wt[0], wt5 + 1 * kW, 128ULL, 128ULL, 256ULL, 64, 128, "b7_wlg")) return cudaErrorInvalidValue;
  if (!make_b7_map(&p.wt[1], wt5 + 0 * kW, 128ULL, 128ULL, 256ULL, 64, 128, "b7_wl")) return cudaErrorInvalidValue;
  if (!make_b7_map(&p.wt[2], wt5 + 3 * kW, 128ULL, 128ULL, 256ULL, 64, 128, "b7_wrg")) return cudaErrorInvalidValue;
  if (!make_b7_map(&p.wt[3], wt5 + 2 * kW, 128ULL, 128ULL, 256ULL, 64, 128, "b7_wr")) return cudaErrorInvalidValue;
  p.mask = nullptr;
  p.gamma = gi;
  p.beta = bi;
  p.dxptr = dx;
  p.dw = nullptr;
  p.dgam = nullptr;
  p.dbeta = nullptr;
  p.partw = nullptr;
  p.partln = nullptr;
  p.counts = nullptr;
  p.M = M;
  p.tiles = tiles;
  p.ring = ring_ws;
  p.xring = nullptr;
  p.flags = flags_ws;
  p.mask_u8 = mask_u8;
  p.bg_bias = bg_bias;
  p.bp_bias = bp_bias;
  p.bgo_bias = nullptr;
  p.L = L;
  p.add_res = add_res ? 1 : 0;

  void* kargs[] = {&p};
  return cudaLaunchCooperativeKernel((const void*)b7_joint, dim3(count, 1, 1), dim3(THREADS, 1, 1), kargs, SMEM, stream);
}

}  // namespace tc2_sm90_tm
