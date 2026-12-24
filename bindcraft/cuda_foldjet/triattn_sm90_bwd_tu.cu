// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0 AND MIT
// Separate translation unit for FoldJet sm_90a TriangleAttention backward core (dK/dV, dQ/dbias).
#define TC2_SM90_NO_TORCH 1
#include "vendor/triattn_sm90/triattn_bwd_sm90.cuh"
#include <algorithm>

#include "sm90_runtime.cuh"

namespace tc2_sm90_ta {

static inline bool use_q8_for(int S) {
  return (TB_Q8 >= 2) || (TB_Q8 == 1 && S >= 512) || ((S % 128) != 0);
}

int slab_count(int B, int N, int H, int S, int dev) {
  const int sms = num_sms(dev);
  if (use_q8_for(S)) {
    const long tiles8 = (long)B * H * (S / q8::BQ);
    const long NG8 = (N + q8::QR - 1) / q8::QR;
    long P8 = 1;
    double best = -1.0;
    for (long pc = 1; pc <= std::min<long>(8, NG8); ++pc) {
      const long nt = tiles8 * pc;
      const long waves = (nt + sms - 1) / sms;
      const double util = (double)nt / (double)(waves * sms);
      if (util > best + 1e-9) {
        best = util;
        P8 = pc;
      }
    }
    return (int)P8;
  }
  const long tiles = (long)B * H * (S / qk::BQ);
  const long NG = (N + qk::QR - 1) / qk::QR;
  return (int)std::max<long>(1, std::min<long>(NG, sms / tiles));
}

__global__ void __launch_bounds__(256) reduce_slabs_kernel(
    const float* __restrict__ slabs, float* __restrict__ dbias, int P, long elems) {
  for (long i = (long)blockIdx.x * 256 + threadIdx.x; i < elems; i += (long)gridDim.x * 256) {
    float s = 0.f;
    for (int p = 0; p < P; ++p) s += slabs[(long)p * elems + i];
    dbias[i] = s;
  }
}

cudaError_t launch_bwd_kv(
    int B, int N, int H, int S, int L_valid, float scale,
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* sbias, const __nv_bfloat16* dout,
    const float* lse, const float* delta,
    __nv_bfloat16* dk, __nv_bfloat16* dv,
    cudaStream_t stream) {
  if (S <= 0 || (S % 64) != 0) return cudaErrorInvalidValue;
  if (L_valid <= 0) L_valid = S;
  const bool use_64 = ((S % 128) != 0);
  const uint64_t rows = (uint64_t)(B * N * S);
  const long ld = (long)(H * D);
  const uint32_t kbox = use_64 ? kv64::BK : kv::BK;
  CUtensorMap qm{}, dm{}, km{}, vm{}, bm{};
  if (!make_map_checked<2>(&qm, q, {(uint64_t)ld, rows}, {(uint64_t)ld}, {32, kv::BQ}, CU_TENSOR_MAP_SWIZZLE_64B, "kv_q")) return cudaErrorInvalidValue;
  if (!make_map_checked<2>(&dm, dout, {(uint64_t)ld, rows}, {(uint64_t)ld}, {32, kv::BQ}, CU_TENSOR_MAP_SWIZZLE_64B, "kv_do")) return cudaErrorInvalidValue;
  if (!make_map_checked<2>(&km, k, {(uint64_t)ld, rows}, {(uint64_t)ld}, {32, kbox}, CU_TENSOR_MAP_SWIZZLE_64B, "kv_k")) return cudaErrorInvalidValue;
  if (!make_map_checked<2>(&vm, v, {(uint64_t)ld, rows}, {(uint64_t)ld}, {32, kbox}, CU_TENSOR_MAP_SWIZZLE_64B, "kv_v")) return cudaErrorInvalidValue;
  if (!make_map_checked<3>(&bm, sbias, {(uint64_t)S, (uint64_t)L_valid, (uint64_t)(B * H)}, {(uint64_t)S, (uint64_t)L_valid * (uint64_t)S}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B, "kv_sbias")) return cudaErrorInvalidValue;

  int dev = 0;
  cudaError_t err = cudaGetDevice(&dev);
  if (err != cudaSuccess) return err;
  err = use_64 ? tc2_sm90::set_smem(triattn_bwd_kv64_sm90, kv64::SMEM, stream)
               : tc2_sm90::set_smem(triattn_bwd_kv_sm90, kv::SMEM, stream);
  if (err != cudaSuccess) return err;

  if (use_64) {
    const long ntasks = (long)B * H * ((N + kv64::KR - 1) / kv64::KR) * (S / kv64::BK);
    const int grid = (int)std::min<long>(ntasks, num_sms(dev));
    triattn_bwd_kv64_sm90<<<grid, kv64::THREADS, kv64::SMEM, stream>>>(
        N, H, S, (int)ntasks, scale * 1.4426950408889634f, scale, qm, dm, km, vm, bm, lse, delta, dk, dv, ld);
  } else {
    const long ntasks = (long)B * H * ((N + kv::KR - 1) / kv::KR) * (S / kv::BK);
    const int grid = (int)std::min<long>(ntasks, num_sms(dev));
    triattn_bwd_kv_sm90<<<grid, kv::THREADS, kv::SMEM, stream>>>(
        N, H, S, (int)ntasks, scale * 1.4426950408889634f, scale, qm, dm, km, vm, bm, lse, delta, dk, dv, ld);
  }
  return cudaGetLastError();
}

cudaError_t launch_bwd_q(
    int B, int N, int H, int S, int L_valid, float scale,
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* sbias, const __nv_bfloat16* dout,
    const float* lse, const float* delta,
    float* slab_ws, float* dbias, __nv_bfloat16* dq, int P_alloc,
    cudaStream_t stream) {
  if (S <= 0 || (S % 64) != 0) return cudaErrorInvalidValue;
  if (L_valid <= 0) L_valid = S;
  int dev = 0;
  if (P_alloc <= 0) return cudaErrorInvalidValue;
  cudaError_t err = cudaGetDevice(&dev);
  if (err != cudaSuccess) return err;
  const int sms = num_sms(dev);
  // XLA can trace on a different SM count. Partition all rows across at
  // most the slabs in the traced workspace, including the single-slab path.
  const int P = std::min(P_alloc, slab_count(B, N, H, S, dev));
  const uint64_t rows = (uint64_t)(B * N * S);
  const long ld = (long)(H * D);
  const long elems = (long)B * H * S * S;
  float* target_slab = (P > 1) ? slab_ws : dbias;
  err = cudaMemsetAsync(target_slab, 0, (size_t)P * (size_t)elems * sizeof(float), stream);
  if (err != cudaSuccess) return err;

  if (use_q8_for(S)) {
    CUtensorMap qm8{}, dm8{}, km8{}, vm8{}, bm8{}, dbm8{};
    if (!make_map_checked<2>(&qm8, q, {(uint64_t)ld, rows}, {(uint64_t)ld}, {32, q8::BQ}, CU_TENSOR_MAP_SWIZZLE_64B, "q8_q")) return cudaErrorInvalidValue;
    if (!make_map_checked<2>(&dm8, dout, {(uint64_t)ld, rows}, {(uint64_t)ld}, {32, q8::BQ}, CU_TENSOR_MAP_SWIZZLE_64B, "q8_do")) return cudaErrorInvalidValue;
    if (!make_map_checked<2>(&km8, k, {(uint64_t)ld, rows}, {(uint64_t)ld}, {32, q8::BK}, CU_TENSOR_MAP_SWIZZLE_64B, "q8_k")) return cudaErrorInvalidValue;
    if (!make_map_checked<2>(&vm8, v, {(uint64_t)ld, rows}, {(uint64_t)ld}, {32, q8::BK}, CU_TENSOR_MAP_SWIZZLE_64B, "q8_v")) return cudaErrorInvalidValue;
    if (!make_map_checked<3>(&bm8, sbias, {(uint64_t)S, (uint64_t)L_valid, (uint64_t)(B * H)}, {(uint64_t)S, (uint64_t)L_valid * (uint64_t)S}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B, "q8_sbias")) return cudaErrorInvalidValue;
    if (!make_map_checked<2>(&dbm8, target_slab, {(uint64_t)S, (uint64_t)(P * B * H * S)}, {(uint64_t)S}, {32, 64}, CU_TENSOR_MAP_SWIZZLE_128B, "q8_dbias", CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4)) return cudaErrorInvalidValue;

    err = tc2_sm90::set_smem(triattn_bwd_q8_sm90, q8::SMEM, stream);
    if (err != cudaSuccess) return err;
    const long nt8 = (long)B * H * (S / q8::BQ) * P;
    triattn_bwd_q8_sm90<<<(int)std::min<long>(nt8, sms), q8::THREADS, q8::SMEM, stream>>>(
        N, H, S, (int)nt8, P, (long)(B * H * S), scale * 1.4426950408889634f, scale,
        qm8, dm8, km8, vm8, bm8, dbm8, lse, delta, dq, ld);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
  } else {
    CUtensorMap qm{}, dm{}, km{}, vm{}, bm{}, dbm{};
    if (!make_map_checked<2>(&qm, q, {(uint64_t)ld, rows}, {(uint64_t)ld}, {32, qk::BQ}, CU_TENSOR_MAP_SWIZZLE_64B, "qk_q")) return cudaErrorInvalidValue;
    if (!make_map_checked<2>(&dm, dout, {(uint64_t)ld, rows}, {(uint64_t)ld}, {32, qk::BQ}, CU_TENSOR_MAP_SWIZZLE_64B, "qk_do")) return cudaErrorInvalidValue;
    if (!make_map_checked<2>(&km, k, {(uint64_t)ld, rows}, {(uint64_t)ld}, {32, qk::BK}, CU_TENSOR_MAP_SWIZZLE_64B, "qk_k")) return cudaErrorInvalidValue;
    if (!make_map_checked<2>(&vm, v, {(uint64_t)ld, rows}, {(uint64_t)ld}, {32, qk::BK}, CU_TENSOR_MAP_SWIZZLE_64B, "qk_v")) return cudaErrorInvalidValue;
    if (!make_map_checked<3>(&bm, sbias, {(uint64_t)S, (uint64_t)L_valid, (uint64_t)(B * H)}, {(uint64_t)S, (uint64_t)L_valid * (uint64_t)S}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B, "qk_sbias")) return cudaErrorInvalidValue;
    if (!make_map_checked<2>(&dbm, target_slab, {(uint64_t)S, (uint64_t)(P * B * H * S)}, {(uint64_t)S}, {32, 64}, CU_TENSOR_MAP_SWIZZLE_128B, "qk_dbias", CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4)) return cudaErrorInvalidValue;

    err = tc2_sm90::set_smem(triattn_bwd_q_sm90, qk::SMEM, stream);
    if (err != cudaSuccess) return err;
    const long nt = (long)B * H * (S / qk::BQ) * P;
    triattn_bwd_q_sm90<<<(int)std::min<long>(nt, sms), qk::THREADS, qk::SMEM, stream>>>(
        N, H, S, (int)nt, P, (long)(B * H * S), scale * 1.4426950408889634f, scale,
        qm, dm, km, vm, bm, dbm, lse, delta, dq, ld);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
  }

  if (P > 1) {
    const int rgrid = (int)std::min<long>((elems + 255) / 256, (long)sms * 8);
    reduce_slabs_kernel<<<rgrid, 256, 0, stream>>>(slab_ws, dbias, P, elems);
    err = cudaGetLastError();
  }
  return err;
}

cudaError_t warmup_bwd() {
  auto err = tc2_fj_runtime::load_kernels(reduce_slabs_kernel);
  if (err == cudaSuccess) err = tc2_sm90::set_smem(triattn_bwd_kv_sm90, kv::SMEM);
  if (err == cudaSuccess) err = tc2_sm90::set_smem(triattn_bwd_kv64_sm90, kv64::SMEM);
  if (err == cudaSuccess) err = tc2_sm90::set_smem(triattn_bwd_q_sm90, qk::SMEM);
  if (err == cudaSuccess) err = tc2_sm90::set_smem(triattn_bwd_q8_sm90, q8::SMEM);
  return err;
}

}  // namespace tc2_sm90_ta
