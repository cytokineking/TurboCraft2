// Modified by Ariax Bio (2026) for TurboCraft2 FoldJet integration.
// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0 AND Apache-2.0
// Separate TU for FoldJet sm_90a TriangleMultiplication K1 + K3 (save_k3).
#include <cuda.h>
#include <cuda_runtime.h>
#include <cudaTypedefs.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>

#define MW_HIDDEN 128
#define MW_SAVE_PG 0
#define MW_PG_METHOD 0
#define XHAT_FP32 -1
#define MW_SAVE_IN 0
#define MW_SAVE_OUT 0
#define MW_STORE_METHOD 0
#define MW_SAVE_STATS_IN 0
#define MW_SAVE_STATS_OUT 0
#define MW_BI 2
#define MW_BJ 64
#define MW_SLOT 8
#define MW_ACC 1
#define TMN_K3_REGS_24_240 1
#define MW_SERIAL 1
#define MW_FUSED 1

#include "vendor/trimul_sm90/save_k3.cuh"

using FjK1Cfg = tmn::K1Cfg<128, 128, false, 1, 64, 4, 2>;
extern "C" __global__ __launch_bounds__(FjK1Cfg::NTHR, FjK1Cfg::MINB)
void tc2_width_k1_save(__grid_constant__ const tmn::K1Params p) {
  tmn::sm90::k1_body<FjK1Cfg, true, 1, false, true>(p);
}
extern "C" __global__ __launch_bounds__(FjK1Cfg::NTHR, FjK1Cfg::MINB)
void tc2_width_k1_nosave(__grid_constant__ const tmn::K1Params p) {
  tmn::sm90::k1_body<FjK1Cfg, true, 1, false, false>(p);
}

#include "sm90_runtime.cuh"

namespace tc2_sm90_tm {

static inline int get_num_sms(int dev) {
  return tc2_sm90::sm_count(dev);
}

template <int R>
static inline bool make_tma_map(
    CUtensorMap* out, const void* base,
    const uint64_t (&dims)[R], const uint64_t (&strides_bytes)[R - 1],
    const uint32_t (&box)[R], const char* what) {
  auto fn = tc2_sm90::encoder();
  if (!fn) return false;
  uint32_t estride[R];
  for (int i = 0; i < R; ++i) estride[i] = 1;
  alignas(64) CUtensorMap m{};
  CUresult r = fn(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, R, const_cast<void*>(base),
                  const_cast<uint64_t*>(dims), const_cast<uint64_t*>(strides_bytes),
                  const_cast<uint32_t*>(box), estride,
                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                  CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) {
    fprintf(stderr, "trimul sm90 cuTensorMapEncodeTiled(%s) failed: %d\n", what, (int)r);
    return false;
  }
  *out = m;
  return true;
}

cudaError_t launch_k1(
    int L, float eps_in, bool emit_xn,
    const __nv_bfloat16* z, const uint8_t* mask_u8,
    const __nv_bfloat16* w1, const float* gi, const float* bi,
    const float* bg_bias, const float* bp_bias,
    __nv_bfloat16* planes, __nv_bfloat16* xn,
    cudaStream_t stream) {
  if (L <= 0 || (L % 64) != 0) return cudaErrorInvalidValue;
  const uint64_t rows = (uint64_t)L;
  const uint64_t D = 128;
  tmn::K1Params p{};
  if (!make_tma_map<3>(&p.tm_z, z, {D, rows, rows}, {D * 2, rows * D * 2}, {64, 64, 1}, "k1_z")) return cudaErrorInvalidValue;
  if (!make_tma_map<2>(&p.tm_w, w1, {D, 512ULL}, {D * 2}, {64, 64}, "k1_w")) return cudaErrorInvalidValue;
  if (!make_tma_map<3>(&p.tm_ab, planes, {rows, rows, 256ULL}, {rows * 2, rows * rows * 2}, {64, 1, 32}, "k1_ab")) return cudaErrorInvalidValue;
  p.mask = reinterpret_cast<const float*>(mask_u8);
  p.gamma = gi;
  p.beta = bi;
  p.ab = planes;
  p.stats = nullptr;
  p.xz = emit_xn ? xn : nullptr;
  p.N = L;
  p.Np = L;
  p.tiles_j = L / 64;
  p.num_tiles = L * p.tiles_j;
  p.vec = ((L % 8) == 0) ? 1 : 0;
  p.ms_i = L;
  p.ms_j = 1;
  p.eps = eps_in;
  p.xs_i = L * 128;
  p.xs_j = 128;
  p.pad0 = 0;
  p.pad1 = 1;  // 1D uint8 token mask mode
  p.rows = 0;
  p.bg_bias = bg_bias;
  p.bp_bias = bp_bias;

  {
    cudaError_t e1 = tc2_sm90::set_smem(tc2_width_k1_save, FjK1Cfg::SMEM, stream);
    if (e1 != cudaSuccess) return e1;
    cudaError_t e2 = tc2_sm90::set_smem(tc2_width_k1_nosave, FjK1Cfg::SMEM, stream);
    if (e2 != cudaSuccess) return e2;
  }
  int dev = 0;
  cudaGetDevice(&dev);
  const int grid = std::min(p.num_tiles, get_num_sms(dev) * FjK1Cfg::MINB);
  if (emit_xn) {
    tc2_width_k1_save<<<grid, FjK1Cfg::NTHR, FjK1Cfg::SMEM, stream>>>(p);
  } else {
    tc2_width_k1_nosave<<<grid, FjK1Cfg::NTHR, FjK1Cfg::SMEM, stream>>>(p);
  }
  return cudaGetLastError();
}

cudaError_t launch_k3(
    int L, float eps_out, bool add_res,
    const __nv_bfloat16* z, const uint8_t* mask_u8, const __nv_bfloat16* tri,
    const __nv_bfloat16* wo, const __nv_bfloat16* wgo,
    const float* gi, const float* bi, const float* go, const float* bo_ln,
    const float* bo_bias, const float* bgo_bias,
    __nv_bfloat16* out,
    cudaStream_t stream) {
  if (L <= 0 || (L % 64) != 0) return cudaErrorInvalidValue;
  const uint64_t rows = (uint64_t)L;
  const uint64_t M = rows * rows;
  tmn::sm90::RecomputeParams tp{};
  tmn::K3Params& base = tp.base;
  if (!make_tma_map<3>(&base.tm_z, z, {128ULL, rows, rows}, {256ULL, rows * 256ULL}, {64, 64, 2}, "k3_z")) return cudaErrorInvalidValue;
  if (!make_tma_map<3>(&base.tm_x, tri, {rows, rows, 128ULL}, {rows * 2, M * 2}, {64, 1, 64}, "k3_x")) return cudaErrorInvalidValue;
  if (!make_tma_map<2>(&base.tm_wg, wgo, {128ULL, 128ULL}, {256ULL}, {64, 32}, "k3_wg")) return cudaErrorInvalidValue;
  if (!make_tma_map<2>(&base.tm_wo, wo, {128ULL, 128ULL}, {256ULL}, {64, 32}, "k3_wo")) return cudaErrorInvalidValue;
  if (!make_tma_map<3>(&base.tm_out, out, {128ULL, rows, rows}, {256ULL, rows * 256ULL}, {64, 16, 1}, "k3_out")) return cudaErrorInvalidValue;
  base.gamma_in = gi;
  base.beta_in = bi;
  base.gamma_out = go;
  base.beta_out = bo_ln;
  base.zres = z;
  base.out = out;
  base.prof = nullptr;
  base.N = L;
  base.Np = L;
  base.tiles_j = L / 64;
  base.num_tiles = (L / 2) * base.tiles_j;
  base.residual = 1;  // Keep 1 so barZ_empty is always released; tp.add_res controls residual add.
  base.pad0 = 0;
  base.eps = eps_out;
  base.pad1 = 0;

  tp.dropscale = nullptr;
  tp.tm_lnin = base.tm_out;
  tp.tm_lnout = base.tm_out;
  tp.lnin = nullptr;
  tp.lnout = nullptr;
  tp.mean_in = nullptr;
  tp.rs_in = nullptr;
  tp.mean_out = nullptr;
  tp.rs_out = nullptr;
  tp.tm_proj = base.tm_out;
  tp.tm_gate = base.tm_out;
  tp.proj = nullptr;
  tp.gate = nullptr;
  tp.rows = 0;
  tp.bo_bias = bo_bias;
  tp.bgo_bias = bgo_bias;
  tp.mask_u8 = mask_u8;
  tp.add_res = add_res ? 1 : 0;

  {
    cudaError_t e = tc2_sm90::set_smem(save_k3, tmn::sm90::Cfg::SMEM, stream);
    if (e != cudaSuccess) return e;
  }
  int dev = 0;
  cudaGetDevice(&dev);
  const int grid = std::min(base.num_tiles, get_num_sms(dev));
  save_k3<<<grid, 384, tmn::sm90::Cfg::SMEM, stream>>>(tp);
  return cudaGetLastError();
}

cudaError_t warmup_k1k3() {
  auto err = tc2_sm90::set_smem(tc2_width_k1_save, FjK1Cfg::SMEM);
  if (err == cudaSuccess) err = tc2_sm90::set_smem(tc2_width_k1_nosave, FjK1Cfg::SMEM);
  if (err == cudaSuccess) err = tc2_sm90::set_smem(save_k3, tmn::sm90::Cfg::SMEM);
  return err;
}

}  // namespace tc2_sm90_tm
