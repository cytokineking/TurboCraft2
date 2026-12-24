// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0 AND MIT
// Separate translation unit for FoldJet sm_90a TriangleAttention module kernels (front/tail/gate_bwd/head_bwd).
#define TC2_SM90_NO_TORCH 1
#include "vendor/triattn_sm90/triattn_mod_sm90.cuh"
#include <algorithm>

#include "sm90_runtime.cuh"

namespace tc2_sm90_ta {

static inline bool make_pair_map_2d(CUtensorMap* out, const void* ptr, int B, int L, uint32_t br, int trans, const char* what) {
  const uint64_t R = (uint64_t)B * (uint64_t)L * (uint64_t)L;
  if (!trans) {
    return make_map_checked<2>(out, ptr, {(uint64_t)C, R}, {(uint64_t)C}, {64, br}, CU_TENSOR_MAP_SWIZZLE_128B, what);
  }
  return make_map_checked<4>(
      out, ptr,
      {(uint64_t)C, (uint64_t)L, (uint64_t)L, (uint64_t)B},
      {(uint64_t)L * C, (uint64_t)C, (uint64_t)L * L * C},
      {64, br, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B, what);
}

static inline bool make_pair_map_unpad(CUtensorMap* out, const void* ptr, int B, int L, int trans, const char* what) {
  if (!trans) {
    return make_map_checked<3>(
        out, ptr,
        {(uint64_t)C, (uint64_t)L, (uint64_t)(B * L)},
        {(uint64_t)C, (uint64_t)L * C},
        {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B, what);
  }
  return make_map_checked<4>(
      out, ptr,
      {(uint64_t)C, (uint64_t)L, (uint64_t)L, (uint64_t)B},
      {(uint64_t)L * C, (uint64_t)C, (uint64_t)L * L * C},
      {64, 64, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B, what);
}

static inline bool make_spad_map(CUtensorMap* out, const void* ptr, int B, int L, int S_pad, const char* what) {
  return make_map_checked<3>(
      out, ptr,
      {(uint64_t)C, (uint64_t)S_pad, (uint64_t)(B * L)},
      {(uint64_t)C, (uint64_t)S_pad * C},
      {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B, what);
}

cudaError_t launch_front(
    int B, int L, int S_pad, float eps, float inv_scale, int trans,
    const __nv_bfloat16* x, const __nv_bfloat16* w4, const __nv_bfloat16* wb16,
    const float* lnw, const float* lnb,
    const uint8_t* mask_u8, const int* any_live,
    __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v, __nv_bfloat16* g,
    __nv_bfloat16* sbias,
    cudaStream_t stream) {
  if (L <= 0 || S_pad <= 0 || (S_pad % 64) != 0 || S_pad < L) return cudaErrorInvalidValue;
  const bool unpad = ((L % fr::BM) != 0) || (S_pad != L);
  CUtensorMap xm{}, wm{}, wbm{}, qm{}, km{}, vm{}, gm{};
  if (!make_map_checked<2>(&wm, w4, {(uint64_t)C, (uint64_t)(4 * C)}, {(uint64_t)C}, {64, 256}, CU_TENSOR_MAP_SWIZZLE_128B, "fr_w4")) return cudaErrorInvalidValue;
  if (!make_map_checked<2>(&wbm, wb16, {(uint64_t)C, 16ULL}, {(uint64_t)C}, {64, 16}, CU_TENSOR_MAP_SWIZZLE_128B, "fr_wb16")) return cudaErrorInvalidValue;
  if (unpad) {
    if (!make_pair_map_unpad(&xm, x, B, L, trans, "fr_x")) return cudaErrorInvalidValue;
    if (!make_spad_map(&qm, q, B, L, S_pad, "fr_q")) return cudaErrorInvalidValue;
    if (!make_spad_map(&km, k, B, L, S_pad, "fr_k")) return cudaErrorInvalidValue;
    if (!make_spad_map(&vm, v, B, L, S_pad, "fr_v")) return cudaErrorInvalidValue;
    if (!make_spad_map(&gm, g, B, L, S_pad, "fr_g")) return cudaErrorInvalidValue;
  } else {
    const uint64_t R = (uint64_t)B * (uint64_t)L * (uint64_t)L;
    if (!make_pair_map_2d(&xm, x, B, L, 128, trans, "fr_x")) return cudaErrorInvalidValue;
    if (!make_map_checked<2>(&qm, q, {(uint64_t)C, R}, {(uint64_t)C}, {64, 64}, CU_TENSOR_MAP_SWIZZLE_128B, "fr_q")) return cudaErrorInvalidValue;
    if (!make_map_checked<2>(&km, k, {(uint64_t)C, R}, {(uint64_t)C}, {64, 64}, CU_TENSOR_MAP_SWIZZLE_128B, "fr_k")) return cudaErrorInvalidValue;
    if (!make_map_checked<2>(&vm, v, {(uint64_t)C, R}, {(uint64_t)C}, {64, 64}, CU_TENSOR_MAP_SWIZZLE_128B, "fr_v")) return cudaErrorInvalidValue;
    if (!make_map_checked<2>(&gm, g, {(uint64_t)C, R}, {(uint64_t)C}, {64, 64}, CU_TENSOR_MAP_SWIZZLE_128B, "fr_g")) return cudaErrorInvalidValue;
  }

  int dev = 0;
  cudaError_t err = cudaGetDevice(&dev);
  if (err != cudaSuccess) return err;
  auto kfn = unpad ? tri_front_sm90<4, 0, false, true> : tri_front_sm90<4, 0, false, false>;
  err = tc2_sm90::set_smem(kfn, fr::SMEM, stream);
  if (err != cudaSuccess) return err;

  const int nchunks = unpad ? B * L * (S_pad / 64) : 0;
  const int ntiles = unpad ? (nchunks + 1) / 2 : (int)((uint64_t)B * L * L / fr::BM);
  const int grid = std::min(ntiles, num_sms(dev));
  kfn<<<grid, fr::THREADS, fr::SMEM, stream>>>(
      L, ntiles, eps, inv_scale, trans, 0, xm, wm, wbm, lnw, lnb,
      reinterpret_cast<const bool*>(mask_u8), qm, km, vm, gm, sbias,
      nullptr, nullptr, nullptr, nullptr, any_live, S_pad, nchunks);
  return cudaGetLastError();
}

cudaError_t launch_tail(
    int B, int L, int S_pad, int trans, bool add_res,
    const __nv_bfloat16* g, const __nv_bfloat16* o, const __nv_bfloat16* x,
    const __nv_bfloat16* wo, const float* bo_f32, const float* gb_f32,
    const uint8_t* row_valid,
    __nv_bfloat16* out,
    cudaStream_t stream) {
  if (L <= 0 || S_pad <= 0 || (S_pad % 64) != 0 || S_pad < L) return cudaErrorInvalidValue;
  const bool unpad = ((L % tl::BM) != 0) || (S_pad != L);
  CUtensorMap gm{}, om{}, xm{}, wm{}, ym{}, wgm{};
  if (!make_map_checked<2>(&wm, wo, {(uint64_t)C, (uint64_t)C}, {(uint64_t)C}, {64, 128}, CU_TENSOR_MAP_SWIZZLE_128B, "tl_wo")) return cudaErrorInvalidValue;
  wgm = wm;
  if (unpad) {
    if (!make_spad_map(&gm, g, B, L, S_pad, "tl_g")) return cudaErrorInvalidValue;
    if (!make_spad_map(&om, o, B, L, S_pad, "tl_o")) return cudaErrorInvalidValue;
    if (!make_pair_map_unpad(&xm, x, B, L, trans, "tl_x")) return cudaErrorInvalidValue;
    if (!make_pair_map_unpad(&ym, out, B, L, trans, "tl_out")) return cudaErrorInvalidValue;
  } else {
    const uint64_t R = (uint64_t)B * (uint64_t)L * (uint64_t)L;
    if (!make_map_checked<2>(&gm, g, {(uint64_t)C, R}, {(uint64_t)C}, {64, 128}, CU_TENSOR_MAP_SWIZZLE_128B, "tl_g")) return cudaErrorInvalidValue;
    if (!make_map_checked<2>(&om, o, {(uint64_t)C, R}, {(uint64_t)C}, {64, 128}, CU_TENSOR_MAP_SWIZZLE_128B, "tl_o")) return cudaErrorInvalidValue;
    if (!make_pair_map_2d(&xm, x, B, L, 128, trans, "tl_x")) return cudaErrorInvalidValue;
    if (!make_pair_map_2d(&ym, out, B, L, 64, trans, "tl_out")) return cudaErrorInvalidValue;
  }

  int dev = 0;
  cudaError_t err = cudaGetDevice(&dev);
  if (err != cudaSuccess) return err;
  auto kfn = unpad ? (add_res ? tri_tail_sm90<false, true, true> : tri_tail_sm90<false, false, true>)
                   : (add_res ? tri_tail_sm90<false, true, false> : tri_tail_sm90<false, false, false>);
  err = tc2_sm90::set_smem(kfn, tl::Cfg<false>::SMEM, stream);
  if (err != cudaSuccess) return err;

  const int nchunks = unpad ? B * L * (S_pad / 64) : 0;
  const int ntiles = unpad ? (nchunks + 1) / 2 : (int)((uint64_t)B * L * L / tl::BM);
  // The aligned kernel assigns a fixed j block to each CTA.
  const int jb = unpad ? 1 : L / tl::BM;
  const int grid = std::max(jb, (std::min(ntiles, num_sms(dev)) / jb) * jb);
  kfn<<<grid, tl::THREADS, tl::Cfg<false>::SMEM, stream>>>(
      L, ntiles, nullptr, trans ? 1 : 0, bo_f32, gb_f32, gm, om, xm, wm, ym, wgm, nullptr, nullptr, 1e-5f, row_valid, S_pad, nchunks);
  return cudaGetLastError();
}

cudaError_t launch_gate_bwd(
    int B, int L, int S_pad, int trans, bool add_res,
    const __nv_bfloat16* dy, const __nv_bfloat16* g, const __nv_bfloat16* o,
    const __nv_bfloat16* wo, const float* gb_f32, const uint8_t* row_valid,
    __nv_bfloat16* dO, __nv_bfloat16* dG, __nv_bfloat16* seed,
    float* delta,
    cudaStream_t stream) {
  if (L <= 0 || S_pad <= 0 || (S_pad % 64) != 0 || S_pad < L) return cudaErrorInvalidValue;
  const bool unpad = ((L % gb::BM) != 0) || (S_pad != L);
  CUtensorMap ym{}, gm{}, om{}, wm{}, dom{}, dgm{}, sm_{};
  if (!make_map_checked<2>(&wm, wo, {(uint64_t)C, (uint64_t)C}, {(uint64_t)C}, {64, 128}, CU_TENSOR_MAP_SWIZZLE_128B, "gb_wo")) return cudaErrorInvalidValue;
  if (unpad) {
    if (!make_pair_map_unpad(&ym, dy, B, L, trans, "gb_dy")) return cudaErrorInvalidValue;
    if (!make_spad_map(&gm, g, B, L, S_pad, "gb_g")) return cudaErrorInvalidValue;
    if (!make_spad_map(&om, o, B, L, S_pad, "gb_o")) return cudaErrorInvalidValue;
    if (!make_spad_map(&dom, dO, B, L, S_pad, "gb_do")) return cudaErrorInvalidValue;
    if (!make_spad_map(&dgm, dG, B, L, S_pad, "gb_dg")) return cudaErrorInvalidValue;
    if (!make_pair_map_unpad(&sm_, seed, B, L, trans, "gb_seed")) return cudaErrorInvalidValue;
  } else {
    const uint64_t R = (uint64_t)B * (uint64_t)L * (uint64_t)L;
    if (!make_pair_map_2d(&ym, dy, B, L, 128, trans, "gb_dy")) return cudaErrorInvalidValue;
    if (!make_map_checked<2>(&gm, g, {(uint64_t)C, R}, {(uint64_t)C}, {64, 128}, CU_TENSOR_MAP_SWIZZLE_128B, "gb_g")) return cudaErrorInvalidValue;
    if (!make_map_checked<2>(&om, o, {(uint64_t)C, R}, {(uint64_t)C}, {64, 128}, CU_TENSOR_MAP_SWIZZLE_128B, "gb_o")) return cudaErrorInvalidValue;
    if (!make_map_checked<2>(&dom, dO, {(uint64_t)C, R}, {(uint64_t)C}, {64, 64}, CU_TENSOR_MAP_SWIZZLE_128B, "gb_do")) return cudaErrorInvalidValue;
    if (!make_map_checked<2>(&dgm, dG, {(uint64_t)C, R}, {(uint64_t)C}, {64, 64}, CU_TENSOR_MAP_SWIZZLE_128B, "gb_dg")) return cudaErrorInvalidValue;
    if (!make_pair_map_2d(&sm_, seed, B, L, 64, trans, "gb_seed")) return cudaErrorInvalidValue;
  }

  int dev = 0;
  cudaError_t err = cudaGetDevice(&dev);
  if (err != cudaSuccess) return err;
  auto kfn = unpad ? (add_res ? tri_gate_bwd_sm90<false, true, true> : tri_gate_bwd_sm90<false, false, true>)
                   : (add_res ? tri_gate_bwd_sm90<false, true, false> : tri_gate_bwd_sm90<false, false, false>);
  err = tc2_sm90::set_smem(kfn, gb::SMEM, stream);
  if (err != cudaSuccess) return err;

  const int nchunks = unpad ? B * L * (S_pad / 64) : 0;
  const int ntiles = unpad ? (nchunks + 1) / 2 : (int)((uint64_t)B * L * L / gb::BM);
  // The aligned kernel assigns a fixed j block to each CTA.
  const int jb = unpad ? 1 : L / gb::BM;
  const int grid = std::max(jb, (std::min(ntiles, num_sms(dev)) / jb) * jb);
  kfn<<<grid, gb::THREADS, gb::SMEM, stream>>>(
      L, ntiles, nullptr, trans ? 1 : 0, ym, gm, om, wm, dom, dgm, sm_, delta, nullptr, gb_f32, row_valid, S_pad, nchunks);
  return cudaGetLastError();
}

cudaError_t launch_head_bwd(
    int B, int L, int S_pad, float eps, int trans, bool add_res,
    const __nv_bfloat16* dq, const __nv_bfloat16* dk, const __nv_bfloat16* dv, const __nv_bfloat16* dg,
    const float* dbias, const __nv_bfloat16* x, const __nv_bfloat16* w4,
    const float* wb_f32, const float* lnw_f32, const uint8_t* row_valid,
    __nv_bfloat16* dpair,
    cudaStream_t stream) {
  if (L <= 0 || S_pad <= 0 || (S_pad % 64) != 0 || S_pad < L) return cudaErrorInvalidValue;
  const bool unpad = ((L % hb::BM) != 0) || (S_pad != L);
  CUtensorMap m0{}, m1{}, m2{}, m3{}, xm{}, wm{}, pm{};
  if (!make_map_checked<2>(&wm, w4, {(uint64_t)C, (uint64_t)(4 * C)}, {(uint64_t)C}, {64, 256}, CU_TENSOR_MAP_SWIZZLE_128B, "hb_w4")) return cudaErrorInvalidValue;
  if (unpad) {
    if (!make_spad_map(&m0, dq, B, L, S_pad, "hb_dq")) return cudaErrorInvalidValue;
    if (!make_spad_map(&m1, dk, B, L, S_pad, "hb_dk")) return cudaErrorInvalidValue;
    if (!make_spad_map(&m2, dv, B, L, S_pad, "hb_dv")) return cudaErrorInvalidValue;
    if (!make_spad_map(&m3, dg, B, L, S_pad, "hb_dg")) return cudaErrorInvalidValue;
    if (!make_pair_map_unpad(&xm, x, B, L, trans, "hb_x")) return cudaErrorInvalidValue;
    if (!make_pair_map_unpad(&pm, dpair, B, L, trans, "hb_dpair")) return cudaErrorInvalidValue;
  } else {
    const uint64_t R = (uint64_t)B * (uint64_t)L * (uint64_t)L;
    if (!make_map_checked<2>(&m0, dq, {(uint64_t)C, R}, {(uint64_t)C}, {64, 128}, CU_TENSOR_MAP_SWIZZLE_128B, "hb_dq")) return cudaErrorInvalidValue;
    if (!make_map_checked<2>(&m1, dk, {(uint64_t)C, R}, {(uint64_t)C}, {64, 128}, CU_TENSOR_MAP_SWIZZLE_128B, "hb_dk")) return cudaErrorInvalidValue;
    if (!make_map_checked<2>(&m2, dv, {(uint64_t)C, R}, {(uint64_t)C}, {64, 128}, CU_TENSOR_MAP_SWIZZLE_128B, "hb_dv")) return cudaErrorInvalidValue;
    if (!make_map_checked<2>(&m3, dg, {(uint64_t)C, R}, {(uint64_t)C}, {64, 128}, CU_TENSOR_MAP_SWIZZLE_128B, "hb_dg")) return cudaErrorInvalidValue;
    if (!make_pair_map_2d(&xm, x, B, L, 128, trans, "hb_x")) return cudaErrorInvalidValue;
    if (!make_pair_map_2d(&pm, dpair, B, L, 64, trans, "hb_dpair")) return cudaErrorInvalidValue;
  }

  int dev = 0;
  cudaError_t err = cudaGetDevice(&dev);
  if (err != cudaSuccess) return err;
  auto kfn = unpad ? (add_res ? tri_head_bwd_sm90<true, true> : tri_head_bwd_sm90<false, true>)
                   : (add_res ? tri_head_bwd_sm90<true, false> : tri_head_bwd_sm90<false, false>);
  err = tc2_sm90::set_smem(kfn, hb::SMEM, stream);
  if (err != cudaSuccess) return err;

  const int nchunks = unpad ? B * L * (S_pad / 64) : 0;
  const int ntiles = unpad ? (nchunks + 1) / 2 : (int)((uint64_t)B * L * L / hb::BM);
  const int grid = std::min(ntiles, num_sms(dev));
  kfn<<<grid, hb::THREADS, hb::SMEM, stream>>>(
      L, ntiles, eps, trans ? 1 : 0, m0, m1, m2, m3, xm, wm, pm, dbias, wb_f32, lnw_f32, row_valid, S_pad, nchunks);
  return cudaGetLastError();
}

cudaError_t warmup_mod() {
  for (auto fn : {tri_front_sm90<4, 0, false, false>, tri_front_sm90<4, 0, false, true>}) {
    auto err = tc2_sm90::set_smem(fn, fr::SMEM);
    if (err != cudaSuccess) return err;
  }
  for (auto fn : {tri_tail_sm90<false, false, false>, tri_tail_sm90<false, true, false>,
                  tri_tail_sm90<false, false, true>, tri_tail_sm90<false, true, true>}) {
    auto err = tc2_sm90::set_smem(fn, tl::Cfg<false>::SMEM);
    if (err != cudaSuccess) return err;
  }
  for (auto fn : {tri_gate_bwd_sm90<false, false, false>, tri_gate_bwd_sm90<false, true, false>,
                  tri_gate_bwd_sm90<false, false, true>, tri_gate_bwd_sm90<false, true, true>}) {
    auto err = tc2_sm90::set_smem(fn, gb::SMEM);
    if (err != cudaSuccess) return err;
  }
  for (auto fn : {tri_head_bwd_sm90<false, false>, tri_head_bwd_sm90<true, false>,
                  tri_head_bwd_sm90<false, true>, tri_head_bwd_sm90<true, true>}) {
    auto err = tc2_sm90::set_smem(fn, hb::SMEM);
    if (err != cudaSuccess) return err;
  }
  return cudaSuccess;
}

}  // namespace tc2_sm90_ta
