// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0 AND MIT
// Separate translation unit for FoldJet sm_90a TriangleAttention forward core.
#define TC2_SM90_NO_TORCH 1
#include "vendor/triattn_sm90/triattn_sm90_core.cuh"
#include <algorithm>

#include "sm90_runtime.cuh"

namespace tc2_sm90_ta {

cudaError_t launch_core_fwd(
    int B, int N, int H, int S, int L_valid, float scale,
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* sbias,
    __nv_bfloat16* out, float* lse,
    int* flags_ws, int* sched_ws, int* fix_ws,
    cudaStream_t stream) {
  if (S <= 0 || (S % 64) != 0) return cudaErrorInvalidValue;
  if (L_valid <= 0) L_valid = S;
  const bool use_64 = ((S % 128) != 0);
  const uint32_t qbox = use_64 ? 64u : 128u;
  const uint64_t rows = (uint64_t)(B * N * S);
  const long ld = (long)(H * D);
  CUtensorMap qm{}, km{}, vm{}, bm{};
  if (!make_map_checked<2>(&qm, q, {(uint64_t)ld, rows}, {(uint64_t)ld}, {32, qbox}, CU_TENSOR_MAP_SWIZZLE_64B, "ta_q")) return cudaErrorInvalidValue;
  if (!make_map_checked<2>(&km, k, {(uint64_t)ld, rows}, {(uint64_t)ld}, {32, qbox}, CU_TENSOR_MAP_SWIZZLE_64B, "ta_k")) return cudaErrorInvalidValue;
  if (!make_map_checked<2>(&vm, v, {(uint64_t)ld, rows}, {(uint64_t)ld}, {32, qbox}, CU_TENSOR_MAP_SWIZZLE_64B, "ta_v")) return cudaErrorInvalidValue;
  if (!make_map_checked<3>(&bm, sbias, {(uint64_t)S, (uint64_t)L_valid, (uint64_t)(B * H)}, {(uint64_t)S, (uint64_t)L_valid * (uint64_t)S}, {64, qbox, 1}, CU_TENSOR_MAP_SWIZZLE_128B, "ta_sbias")) return cudaErrorInvalidValue;

  int dev = 0;
  cudaError_t err = cudaGetDevice(&dev);
  if (err != cudaSuccess) return err;
  const int sms = num_sms(dev);
  const float scl = scale * 1.4426950408889634f;
  err = cudaMemsetAsync(flags_ws, 0, 2 * sizeof(int), stream);
  if (err != cudaSuccess) return err;

  if (use_64) {
    err = tc2_sm90::set_smem(triattn_fwd_sm90_64, f64::SMEM, stream);
    if (err != cudaSuccess) return err;
    const long ntasks = (long)B * H * ((N + f64::R - 1) / f64::R) * (S / f64::BM);
    const int grid = (int)std::min<long>(ntasks, sms);
    triattn_fwd_sm90_64<<<grid, f64::THREADS, f64::SMEM, stream>>>(
        N, H, S, L_valid, (int)ntasks, scl, qm, km, vm, bm, out, lse, flags_ws);
    return cudaGetLastError();
  }

  const long ntasks = (long)B * H * ((N + R - 1) / R) * (S / BM);
  const int grid = (int)std::min<long>(ntasks, sms);
  const bool dyn = TA_DYN && !TA_PP && ntasks >= 16L * grid;
  const bool spec = (TA_SPEC == 1) && (S >= TA_SPEC_MINS);
  const bool ord1 = (TA_ORDER == 1) || (TA_ORDER == 2 && S >= TA_ORDER1_MINS);

  if (dyn) {
    err = cudaMemsetAsync(sched_ws, 0, sizeof(int), stream);
    if (err != cudaSuccess) return err;
  }
  if (spec) {
    err = cudaMemsetAsync(fix_ws, 0, sizeof(int), stream);
    if (err != cudaSuccess) return err;
  }

  auto launch = [&](auto kfn, int* sch, int* fx) {
    cudaError_t status = tc2_sm90::set_smem(kfn, SMEM, stream);
    if (status != cudaSuccess) return status;
    kfn<<<grid, THREADS, SMEM, stream>>>(
        N, H, S, (int)ntasks, scl, qm, km, vm, bm, nullptr,
        out, lse, flags_ws, nullptr, nullptr, 0L, sch, fx, L_valid);
    return cudaGetLastError();
  };

  if (spec) {
    err = launch(ord1 ? triattn_fwd_sm90<true, true> : triattn_fwd_sm90<true, false>, dyn ? sched_ws : nullptr, fix_ws);
    if (err != cudaSuccess) return err;
    if (!TA_NOLIST) {
      err = launch(ord1 ? triattn_fwd_sm90<false, true> : triattn_fwd_sm90<false, false>, nullptr, fix_ws);
    }
  } else {
    err = launch(ord1 ? triattn_fwd_sm90<false, true> : triattn_fwd_sm90<false, false>, dyn ? sched_ws : nullptr, nullptr);
  }
  return err;
}

cudaError_t warmup_core() {
  for (auto fn : {triattn_fwd_sm90<false, false>, triattn_fwd_sm90<false, true>,
                  triattn_fwd_sm90<true, false>, triattn_fwd_sm90<true, true>}) {
    auto err = tc2_sm90::set_smem(fn, SMEM);
    if (err != cudaSuccess) return err;
  }
  return tc2_sm90::set_smem(triattn_fwd_sm90_64, f64::SMEM);
}

}  // namespace tc2_sm90_ta
