// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0 AND MIT
// Generalized SM80/SM120 TriangleAttention kernels derived from FoldJet Engine
// (MIT, Copyright (c) 2026 Sanggeun Park). See THIRD_PARTY_LICENSE_FOLDJET_MIT.txt.
//
// Enhancements over vendor/triattn_sm80/:
//   1. Template BM = 64 (4 warps, 128 thr, 2-3 CTAs/SM) or BM = 128 (8 warps, 256 thr).
//   2. Compile-time QTAIL / KTAIL masked tail support for ANY L >= 64, L % 8 == 0
//      (zero overhead on exact-tile lengths like 192 @ BM=64, 256/640 @ BM=128;
//      zero key-masking overhead at L=480 since 480 % 32 == 0).
//   3. Optional FP32 atomicAdd bias gradient (`DB_ATOMIC=true`) into L2-resident
//      [H, L, L] float buffer, eliminating the 524 MB `dbp` write+read at N=640.
//   4. Fused SM120-safe `f1_sm120_guarded_kernel` (64 KB-class double-buffered weights,
//      fits in SM120 99 KB opt-in smem): LayerNorm + QKVGB + any_live + bias_planes
//      in ONE launch with power-of-2 1024 B aligned y [T, 512].
//   5. Fused `f3_bias_guarded_kernel`: gate + Wo GEMM + output_b + row_valid guard
//      + optional residual + optional transpose write in ONE launch (arbitrary L % 4 == 0).
//   6. Zero-copy `gate_bwd_rows_guarded_da_mod_kernel` (reads da directly in module frame,
//      eliminating the 210 MB `dy_rows_kernel` copy in dX-only backward).
#pragma once

#include "vendor/triattn_sm80/rows_sm80.cuh"
#include "vendor/triattn_sm80/attn2_fwd_sm80.cuh"
#include "vendor/triattn_sm80/attn2_bwd_sm80.cuh"

namespace tc2_a100 {

using namespace a100;
using bf = __nv_bfloat16;

// -----------------------------------------------------------------------------
// Generalized Forward Attention (BM = 64 | 128, QTAIL, KTAIL)
// -----------------------------------------------------------------------------
template <int BM_, int HD_, int R_, int NKV_, int BN_, int MINB_, bool QTAIL_, bool KTAIL_>
struct AttnGenCfg {
  using T = Hd<HD_>;
  static constexpr int BM = BM_, HD = HD_, R = R_, NKV = NKV_, BN = BN_, MINB = MINB_;
  static constexpr int NTHR = 2 * BM_;  // 16 queries per warp -> 128 (BM=64) or 256 (BM=128)
  static constexpr bool QTAIL = QTAIL_, KTAIL = KTAIL_;
  static_assert(BM == 64 || BM == 128, "BM must be 64 or 128");
  static_assert(BN == 32, "BN must be 32");
  static constexpr int NT = BN / 8;
  static constexpr int KB = BN / 16;
  static constexpr int Q_BYTES = BM * HD * 2;
  static constexpr int KV_BYTES = 2 * BN * HD * 2;
  static constexpr int B_BYTES = BM * BN * 2;
  static constexpr int OFF_Q = 0;
  static constexpr int OFF_KV = OFF_Q + R * Q_BYTES;
  static constexpr int OFF_B = OFF_KV + NKV * KV_BYTES;
  static constexpr int SMEM = OFF_B + 2 * B_BYTES;
};

template <class G>
struct KVGenLoader {
  static constexpr int BM = G::BM, BN = G::BN, R = G::R, NKV = G::NKV;
  static constexpr int NTHR = G::NTHR, BI = (BM * (BN / 8) + NTHR - 1) / NTHR;
  static constexpr int GR = Hd<G::HD>::GR;
  static constexpr int KVG = 2 * BN * GR;
  static constexpr int KVN = (KVG + NTHR - 1) / NTHR;

  uint32_t kv_dst[KVN], b_dst[BI];
  const bf *kv_src[KVN], *b_src[BI];
  long long kv_tok[KVN], kv_row[KVN];
  int kv_token[KVN], b_row[BI], b_col[BI];
  bool kv_ok[KVN], b_ok[BI];
  int row0_, qt_, L_;

  template <class P>
  DEVI KVGenLoader(const P& p, int z, int row0, int h, int qt, int tid)
      : row0_(row0), qt_(qt), L_(p.L) {
#pragma unroll
    for (int i = 0; i < KVN; ++i) {
      const int c = tid + NTHR * i;
      kv_ok[i] = c < KVG;
      const int which = c / (BN * GR), w = c - which * BN * GR;
      const int token = w / GR, g = w % GR;
      kv_token[i] = token;
      kv_dst[i] = which * (G::KV_BYTES / 2) + Hd<G::HD>::swz(token, g);
      const Lay& l = which ? p.lv : p.lk;
      kv_tok[i] = l.tok;
      kv_row[i] = l.row;
      kv_src[i] = (which ? p.v : p.k) + z * l.z + row0 * l.row + token * l.tok + h * l.head + g * 8;
    }
#pragma unroll
    for (int i = 0; i < BI; ++i) {
      const int c = tid + NTHR * i;
      const int row = c / (BN / 8), gg = c % (BN / 8);
      b_ok[i] = c < BM * (BN / 8);
      b_row[i] = row;
      b_col[i] = gg * 8;
      b_dst[i] = bias_off2<BN>(row, gg);
      b_src[i] = p.bias + ((long long)(z * p.H + h) * p.L + qt * BM + row) * p.L + gg * 8;
    }
  }

  DEVI void issue(uint32_t sbase, int s, int NS) const {
    if (s < NS) {
      const int j = s / R, r = s - j * R, st = s % NKV;
      const bool r_live = !G::QTAIL || (row0_ + r < L_);
#pragma unroll
      for (int i = 0; i < KVN; ++i) {
        if (kv_ok[i]) {
          const bool k_live = !G::KTAIL || (j * BN + kv_token[i] < L_);
          const uint32_t nbytes = (r_live && k_live) ? 16u : 0u;
          // Clamp pointer to valid token if zero-filling so no out-of-bounds address is ever dereferenced.
          const bf* src = (r_live && k_live)
                              ? (kv_src[i] + (long long)r * kv_row[i] + (long long)j * BN * kv_tok[i])
                              : kv_src[i];
          cp_async16(sbase + G::OFF_KV + st * G::KV_BYTES + kv_dst[i], src, nbytes);
        }
      }
      if (r == 0) {
#pragma unroll
        for (int i = 0; i < BI; ++i) {
          if (b_ok[i]) {
            const bool qr_live = !G::QTAIL || (qt_ * BM + b_row[i] < L_);
            const bool kc_live = !G::KTAIL || (j * BN + b_col[i] < L_);
            const uint32_t nbytes = (qr_live && kc_live) ? 16u : 0u;
            const bf* src = (qr_live && kc_live) ? (b_src[i] + j * BN) : b_src[i];
            cp_async16(sbase + G::OFF_B + (j & 1) * G::B_BYTES + b_dst[i], src, nbytes);
          }
        }
      }
    }
    cp_async_commit();
  }
};

template <class G, bool MK>
DEVI void fwd_step_gen(
    const Attn2Params& p, uint32_t qaddr, uint32_t kbase, uint32_t bm,
    int lane, int warp, const float (&b2)[G::NT][4],
    float (&acc)[Hd<G::HD>::NTV][4], float (&m)[2], float (&l)[2]) {
  constexpr int HD = G::HD, NT = G::NT, KB = G::KB, KS = Hd<HD>::KS, NTV = Hd<HD>::NTV;
  using T = Hd<HD>;
  const int qrow = warp * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
  uint32_t qa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) ldsm_x4(qa[ks], qaddr + T::swz(qrow, 2 * ks + (lane >> 4)));
  float sacc[NT][4];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) sacc[nt][0] = sacc[nt][1] = sacc[nt][2] = sacc[nt][3] = 0.f;
#pragma unroll
  for (int pp = 0; pp < KB; ++pp)
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      uint32_t kb[4];
      ldsm_x4(kb, kbase + T::swz(16 * pp + 8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
      mma16816(sacc[2 * pp], qa[ks], kb[0], kb[1]);
      mma16816(sacc[2 * pp + 1], qa[ks], kb[2], kb[3]);
    }
  float mx[2] = {-INFINITY, -INFINITY};
  [[maybe_unused]] const uint32_t sh = bm >> (2 * (lane & 3));
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    sacc[nt][0] = fmaf(sacc[nt][0], p.scl, b2[nt][0]);
    sacc[nt][1] = fmaf(sacc[nt][1], p.scl, b2[nt][1]);
    sacc[nt][2] = fmaf(sacc[nt][2], p.scl, b2[nt][2]);
    sacc[nt][3] = fmaf(sacc[nt][3], p.scl, b2[nt][3]);
    if constexpr (MK) {
      const bool k0 = ((sh >> (8 * nt)) & 1u) != 0, k1 = ((sh >> (8 * nt + 1)) & 1u) != 0;
      sacc[nt][0] = k0 ? sacc[nt][0] : -INFINITY;
      sacc[nt][2] = k0 ? sacc[nt][2] : -INFINITY;
      sacc[nt][1] = k1 ? sacc[nt][1] : -INFINITY;
      sacc[nt][3] = k1 ? sacc[nt][3] : -INFINITY;
    }
    mx[0] = fmaxf(mx[0], fmaxf(sacc[nt][0], sacc[nt][1]));
    mx[1] = fmaxf(mx[1], fmaxf(sacc[nt][2], sacc[nt][3]));
  }
  float mu[2], alpha[2];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 1));
    mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 2));
    const float mnew = fmaxf(m[hh], mx[hh]);
    mu[hh] = mnew == -INFINITY ? 0.f : mnew;
    alpha[hh] = ex2f2(m[hh] - mu[hh]);
    m[hh] = mnew;
  }
  uint32_t pa[KB][4];
  float rs[2] = {0.f, 0.f};
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const float p0 = ex2f2(sacc[nt][0] - mu[0]), p1 = ex2f2(sacc[nt][1] - mu[0]);
    const float p2 = ex2f2(sacc[nt][2] - mu[1]), p3 = ex2f2(sacc[nt][3] - mu[1]);
    rs[0] += p0 + p1;
    rs[1] += p2 + p3;
    pa[nt >> 1][(nt & 1) * 2] = pack_bf16(p0, p1);
    pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(p2, p3);
  }
  l[0] = fmaf(l[0], alpha[0], rs[0]);
  l[1] = fmaf(l[1], alpha[1], rs[1]);
#pragma unroll
  for (int nt = 0; nt < NTV; ++nt) {
    acc[nt][0] *= alpha[0]; acc[nt][1] *= alpha[0];
    acc[nt][2] *= alpha[1]; acc[nt][3] *= alpha[1];
  }
  const uint32_t vbase = kbase + G::KV_BYTES / 2;
#pragma unroll
  for (int c = 0; c < KB; ++c)
#pragma unroll
    for (int np = 0; np < NTV / 2; ++np) {
      uint32_t vb[4];
      ldsm_x4_t(vb, vbase + T::swz(16 * c + 8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4)));
      mma16816(acc[2 * np], pa[c], vb[0], vb[1]);
      mma16816(acc[2 * np + 1], pa[c], vb[2], vb[3]);
    }
}

template <class G>
__global__ void __launch_bounds__(G::NTHR, G::MINB) attn2_fwd_gen_kernel(const Attn2Params p) {
  constexpr int BM = G::BM, HD = G::HD, R = G::R, NKV = G::NKV, BN = G::BN, NT = G::NT;
  constexpr int NTHR = G::NTHR, NTV = Hd<HD>::NTV, GR = Hd<HD>::GR;
  using T = Hd<HD>;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sbase = smem_u32(smem_raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int L = p.L, NJ = (L + BN - 1) / BN, NS = R * NJ;
  const int qt = blockIdx.x, row0 = blockIdx.y * R;
  const int h = blockIdx.z % p.H, z = blockIdx.z / p.H;

  const KVGenLoader<G> loader(p, z, row0, h, qt, tid);
  auto issue = [&](int s) { loader.issue(sbase, s, NS); };
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const bool r_live = !G::QTAIL || (row0 + r < L);
#pragma unroll
    for (int i = 0; i < (BM * GR + NTHR - 1) / NTHR; ++i) {
      const int c = tid + NTHR * i;
      if (c < BM * GR) {
        const int token = c / GR, g = c % GR;
        const bool q_live = !G::QTAIL || (qt * BM + token < L);
        const uint32_t nbytes = (r_live && q_live) ? 16u : 0u;
        const bf* src = (r_live && q_live)
                            ? (p.q + z * p.lq.z + (row0 + r) * p.lq.row + (qt * BM + token) * p.lq.tok + h * p.lq.head + g * 8)
                            : p.q;
        cp_async16(sbase + G::OFF_Q + r * G::Q_BYTES + T::swz(token, g), src, nbytes);
      }
    }
  }
#pragma unroll
  for (int s = 0; s < NKV - 1; ++s) issue(s);

  float acc[R][NTV][4], m[R][2], l[R][2], b2[NT][4];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    m[r][0] = m[r][1] = -INFINITY;
    l[r][0] = l[r][1] = 0.f;
#pragma unroll
    for (int i = 0; i < NTV; ++i) acc[r][i][0] = acc[r][i][1] = acc[r][i][2] = acc[r][i][3] = 0.f;
  }

  for (int j = 0; j < NJ; ++j) {
    const bool tail_k = G::KTAIL && (j == NJ - 1) && ((L - j * BN) < BN);
    const uint32_t kbm = tail_k ? ((1u << (L - j * BN)) - 1u) : ALL_KEYS;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int s = j * R + r, st = s % NKV;
      cp_async_wait<NKV - 2>();
      __syncthreads();
      issue(s + NKV - 1);
      if (r == 0) {
        const uint32_t bb = sbase + G::OFF_B + (j & 1) * G::B_BYTES;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const uint32_t u = lds32(bb + bias_off2<BN>(warp * 16 + (lane >> 2) + 8 * hh, nt) + (lane & 3) * 4);
            b2[nt][2 * hh] = bf16lo(u) * T2_L2E;
            b2[nt][2 * hh + 1] = bf16hi(u) * T2_L2E;
          }
      }
      const uint32_t qaddr = sbase + G::OFF_Q + r * G::Q_BYTES;
      const uint32_t kbase = sbase + G::OFF_KV + st * G::KV_BYTES;
      if constexpr (G::KTAIL) {
        if (tail_k) fwd_step_gen<G, true>(p, qaddr, kbase, kbm, lane, warp, b2, acc[r], m[r], l[r]);
        else fwd_step_gen<G, false>(p, qaddr, kbase, ALL_KEYS, lane, warp, b2, acc[r], m[r], l[r]);
      } else {
        fwd_step_gen<G, false>(p, qaddr, kbase, ALL_KEYS, lane, warp, b2, acc[r], m[r], l[r]);
      }
    }
  }

#pragma unroll
  for (int r = 0; r < R; ++r) {
    if (G::QTAIL && row0 + r >= L) continue;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      float lt = l[r][hh];
      lt += __shfl_xor_sync(0xffffffffu, lt, 1);
      lt += __shfl_xor_sync(0xffffffffu, lt, 2);
      const int query = qt * BM + warp * 16 + (lane >> 2) + 8 * hh;
      if (G::QTAIL && query >= L) continue;
      const float inv = lt > 0.f ? 1.f / lt : 1.f;
      bf* orow = p.out + z * p.lo.z + (row0 + r) * p.lo.row + (long long)query * p.lo.tok + h * p.lo.head;
#pragma unroll
      for (int nt = 0; nt < NTV; ++nt) {
        stg32(orow + 8 * nt + 2 * (lane & 3), pack_bf16(acc[r][nt][2 * hh] * inv, acc[r][nt][2 * hh + 1] * inv));
      }
      if (p.lse != nullptr && (lane & 3) == 0) {
        const float mm = m[r][hh] == -INFINITY ? -1e38f : m[r][hh];
        p.lse[((long long)(z * p.H + h) * L + (row0 + r)) * L + query] = mm + log2f(lt > 0.f ? lt : 1.f);
      }
    }
  }
}

// -----------------------------------------------------------------------------
// Generalized Backward dQ (+ optional FP32 atomicAdd db_f32!)
// -----------------------------------------------------------------------------
struct DqGenParams {
  const bf *q, *k, *v, *dov, *bias;
  const float *lse, *delta;
  bf* dq;
  bf* dbp;         // used when DB_ATOMIC == false
  float* db_f32;   // [H, L, L] fp32, used when DB_ATOMIC == true
  Lay lq, lk, lv, ld, ldq;
  int L, H, ZH;
  float scl, sm_scale;
};

template <int BM_, int HD_, int R_, int NKV_, int BN_, int MINB_, bool QTAIL_, bool KTAIL_, bool DB_ATOMIC_>
struct DqGenCfg {
  using T = Hd<HD_>;
  static constexpr int BM = BM_, HD = HD_, R = R_, NKV = NKV_, BN = BN_, MINB = MINB_;
  static constexpr int NTHR = 2 * BM_;
  static constexpr bool QTAIL = QTAIL_, KTAIL = KTAIL_, DB_ATOMIC = DB_ATOMIC_;
  static_assert(BM == 64 || BM == 128, "BM");
  static_assert(BN == 32, "BN");
  static constexpr int NT = BN / 8, KB = BN / 16;
  static constexpr int Q_BYTES = BM * HD * 2;
  static constexpr int KV_BYTES = 2 * BN * HD * 2;
  static constexpr int B_BYTES = BM * BN * 2;
  static constexpr int OFF_Q = 0;
  static constexpr int OFF_DO = OFF_Q + R * Q_BYTES;
  static constexpr int OFF_KV = OFF_DO + R * Q_BYTES;
  static constexpr int OFF_B = OFF_KV + NKV * KV_BYTES;
  static constexpr int SMEM = OFF_B + 2 * B_BYTES;
};

template <class G, bool MK>
DEVI void dq_step_gen(
    const DqGenParams& p, uint32_t qaddr, uint32_t daddr, uint32_t kbase, uint32_t bm,
    int lane, int warp, const float (&b2)[G::NT][4], const float (&lsev)[2],
    const float (&dlt)[2], float (&acc)[Hd<G::HD>::NTV][4], float (&dbacc)[G::NT][4]) {
  constexpr int HD = G::HD, NT = G::NT, KB = G::KB, KS = Hd<HD>::KS, NTV = Hd<HD>::NTV;
  using T = Hd<HD>;
  const int qrow = warp * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
  const uint32_t vbase = kbase + G::KV_BYTES / 2;
  uint32_t qa[KS][4], da[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    ldsm_x4(qa[ks], qaddr + T::swz(qrow, 2 * ks + (lane >> 4)));
    ldsm_x4(da[ks], daddr + T::swz(qrow, 2 * ks + (lane >> 4)));
  }
  float sacc[NT][4], dpacc[NT][4];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    sacc[nt][0] = sacc[nt][1] = sacc[nt][2] = sacc[nt][3] = 0.f;
    dpacc[nt][0] = dpacc[nt][1] = dpacc[nt][2] = dpacc[nt][3] = 0.f;
  }
#pragma unroll
  for (int pp = 0; pp < KB; ++pp)
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      uint32_t kb[4], vb[4];
      ldsm_x4(kb, kbase + T::swz(16 * pp + 8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
      ldsm_x4(vb, vbase + T::swz(16 * pp + 8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
      mma16816(sacc[2 * pp], qa[ks], kb[0], kb[1]);
      mma16816(sacc[2 * pp + 1], qa[ks], kb[2], kb[3]);
      mma16816(dpacc[2 * pp], da[ks], vb[0], vb[1]);
      mma16816(dpacc[2 * pp + 1], da[ks], vb[2], vb[3]);
    }
  [[maybe_unused]] const uint32_t sh = bm >> (2 * (lane & 3));
  uint32_t pa[KB][4];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      float pv = ex2f2(fmaf(sacc[nt][e], p.scl, b2[nt][e]) - lsev[e >> 1]);
      if constexpr (MK) pv = ((sh >> (8 * nt + (e & 1))) & 1u) != 0 ? pv : 0.f;
      const float dsv = pv * (dpacc[nt][e] - dlt[e >> 1]);
      dpacc[nt][e] = dsv;
      dbacc[nt][e] += dsv;
    }
    pa[nt >> 1][(nt & 1) * 2] = pack_bf16(dpacc[nt][0], dpacc[nt][1]);
    pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(dpacc[nt][2], dpacc[nt][3]);
  }
#pragma unroll
  for (int c = 0; c < KB; ++c)
#pragma unroll
    for (int np = 0; np < NTV / 2; ++np) {
      uint32_t kb[4];
      ldsm_x4_t(kb, kbase + T::swz(16 * c + 8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4)));
      mma16816(acc[2 * np], pa[c], kb[0], kb[1]);
      mma16816(acc[2 * np + 1], pa[c], kb[2], kb[3]);
    }
}

template <class G>
__global__ void __launch_bounds__(G::NTHR, G::MINB) attn2_bwd_dq_gen_kernel(const DqGenParams p) {
  constexpr int BM = G::BM, HD = G::HD, R = G::R, NKV = G::NKV, BN = G::BN, NT = G::NT;
  constexpr int NTHR = G::NTHR, NTV = Hd<HD>::NTV, GR = Hd<HD>::GR;
  using T = Hd<HD>;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sbase = smem_u32(smem_raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, q4 = lane & 3;
  const int L = p.L, NJ = (L + BN - 1) / BN, NS = R * NJ;
  const int qt = blockIdx.x, gi = blockIdx.y, row0 = gi * R;
  const int h = blockIdx.z % p.H, z = blockIdx.z / p.H;

  const KVGenLoader<G> loader(p, z, row0, h, qt, tid);
  auto issue = [&](int s) { loader.issue(sbase, s, NS); };
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const bool r_live = !G::QTAIL || (row0 + r < L);
#pragma unroll
    for (int i = 0; i < (BM * GR + NTHR - 1) / NTHR; ++i) {
      const int c = tid + NTHR * i;
      if (c < BM * GR) {
        const int token = c / GR, g = c % GR;
        const bool q_live = !G::QTAIL || (qt * BM + token < L);
        const uint32_t nbytes = (r_live && q_live) ? 16u : 0u;
        const long long tq = (long long)(qt * BM + token);
        const bf* q_src = (r_live && q_live) ? (p.q + z * p.lq.z + (row0 + r) * p.lq.row + tq * p.lq.tok + h * p.lq.head + g * 8) : p.q;
        const bf* d_src = (r_live && q_live) ? (p.dov + z * p.ld.z + (row0 + r) * p.ld.row + tq * p.ld.tok + h * p.ld.head + g * 8) : p.dov;
        cp_async16(sbase + G::OFF_Q + r * G::Q_BYTES + T::swz(token, g), q_src, nbytes);
        cp_async16(sbase + G::OFF_DO + r * G::Q_BYTES + T::swz(token, g), d_src, nbytes);
      }
    }
  }
#pragma unroll
  for (int s = 0; s < NKV - 1; ++s) issue(s);

  float acc[R][NTV][4], lsev[R][2], dlt[R][2], b2[NT][4], dbacc[NT][4];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const bool r_live = !G::QTAIL || (row0 + r < L);
#pragma unroll
    for (int i = 0; i < NTV; ++i) acc[r][i][0] = acc[r][i][1] = acc[r][i][2] = acc[r][i][3] = 0.f;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int q_idx = qt * BM + warp * 16 + g8 + 8 * hh;
      if (!G::QTAIL || (r_live && q_idx < L)) {
        const long long at = ((long long)(z * p.H + h) * L + (row0 + r)) * L + q_idx;
        lsev[r][hh] = p.lse[at];
        dlt[r][hh] = p.delta[at];
      } else {
        lsev[r][hh] = 0.f;
        dlt[r][hh] = 0.f;
      }
    }
  }

  for (int j = 0; j < NJ; ++j) {
    const bool tail_k = G::KTAIL && (j == NJ - 1) && ((L - j * BN) < BN);
    const uint32_t kbm = tail_k ? ((1u << (L - j * BN)) - 1u) : ALL_KEYS;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int s = j * R + r, st = s % NKV;
      cp_async_wait<NKV - 2>();
      __syncthreads();
      issue(s + NKV - 1);
      if (r == 0) {
        const uint32_t bb = sbase + G::OFF_B + (j & 1) * G::B_BYTES;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const uint32_t u = lds32(bb + bias_off2<BN>(warp * 16 + (lane >> 2) + 8 * hh, nt) + (lane & 3) * 4);
            b2[nt][2 * hh] = bf16lo(u) * T2_L2E;
            b2[nt][2 * hh + 1] = bf16hi(u) * T2_L2E;
          }
          dbacc[nt][0] = dbacc[nt][1] = dbacc[nt][2] = dbacc[nt][3] = 0.f;
        }
      }
      const bool r_live = !G::QTAIL || (row0 + r < L);
      const uint32_t qaddr = sbase + G::OFF_Q + r * G::Q_BYTES;
      const uint32_t daddr = sbase + G::OFF_DO + r * G::Q_BYTES;
      const uint32_t kbase = sbase + G::OFF_KV + st * G::KV_BYTES;
      if (r_live) {
        if constexpr (G::KTAIL) {
          if (tail_k) dq_step_gen<G, true>(p, qaddr, daddr, kbase, kbm, lane, warp, b2, lsev[r], dlt[r], acc[r], dbacc);
          else dq_step_gen<G, false>(p, qaddr, daddr, kbase, ALL_KEYS, lane, warp, b2, lsev[r], dlt[r], acc[r], dbacc);
        } else {
          dq_step_gen<G, false>(p, qaddr, daddr, kbase, ALL_KEYS, lane, warp, b2, lsev[r], dlt[r], acc[r], dbacc);
        }
      }
      if (r == R - 1) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int q_idx = qt * BM + warp * 16 + g8 + 8 * hh;
          if (G::QTAIL && q_idx >= L) continue;
          if constexpr (G::DB_ATOMIC) {
            const long long row = ((long long)(z * p.H + h) * L + q_idx) * L + j * BN;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
              const int col = j * BN + 8 * nt + 2 * q4;
              if (!G::KTAIL || col < L) {
                const float v0 = dbacc[nt][2 * hh], v1 = dbacc[nt][2 * hh + 1];
                if (v0 != 0.f) atomicAdd(p.db_f32 + row + 8 * nt + 2 * q4, v0);
                if (v1 != 0.f && (!G::KTAIL || col + 1 < L)) atomicAdd(p.db_f32 + row + 8 * nt + 2 * q4 + 1, v1);
              }
            }
          } else {
            const long long row = (((long long)gi * p.ZH + (z * p.H + h)) * L + q_idx) * L + j * BN;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
              const int col = j * BN + 8 * nt + 2 * q4;
              if (!G::KTAIL || col < L) {
                stg32(p.dbp + row + 8 * nt + 2 * q4, pack_bf16(dbacc[nt][2 * hh], dbacc[nt][2 * hh + 1]));
              }
            }
          }
        }
      }
    }
  }

#pragma unroll
  for (int r = 0; r < R; ++r) {
    if (G::QTAIL && row0 + r >= L) continue;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int q_idx = qt * BM + warp * 16 + g8 + 8 * hh;
      if (G::QTAIL && q_idx >= L) continue;
      bf* drow = p.dq + z * p.ldq.z + (row0 + r) * p.ldq.row + (long long)q_idx * p.ldq.tok + h * p.ldq.head;
#pragma unroll
      for (int nt = 0; nt < NTV; ++nt) {
        stg32(drow + 8 * nt + 2 * q4, pack_bf16(acc[r][nt][2 * hh] * p.sm_scale, acc[r][nt][2 * hh + 1] * p.sm_scale));
      }
    }
  }
}

// -----------------------------------------------------------------------------
// Generalized Backward dK/dV (BM = 64 | 128, QTAIL, KTAIL)
// -----------------------------------------------------------------------------
template <int BM_, int HD_, int NST_, int BN_, int MINB_, bool QTAIL_, bool KTAIL_>
struct DkvGenCfg {
  using T = Hd<HD_>;
  static constexpr int BM = BM_, HD = HD_, NST = NST_, BN = BN_, MINB = MINB_;
  static constexpr int NTHR = 2 * BM_;
  static constexpr bool QTAIL = QTAIL_, KTAIL = KTAIL_;
  static_assert(BM == 64 || BM == 128, "BM");
  static_assert(BN == 32, "BN");
  static constexpr int NT = BN / 8, KB = BN / 16;
  static constexpr int KV_BYTES = BM * HD * 2;
  static constexpr int QD_BYTES = BN * HD * 2;
  static constexpr int ROWT_BYTES = 2 * BN * 4;
  static constexpr int BT_BYTES = BM * BN * 2;
  static constexpr int STAGE = 2 * QD_BYTES + ROWT_BYTES + BT_BYTES;
  static constexpr int OFF_K = 0, OFF_V = KV_BYTES, OFF_STAGE = 2 * KV_BYTES;
  static constexpr int SMEM = OFF_STAGE + NST * STAGE;
};

template <class G>
struct QdGenLoader {
  static constexpr int BM = G::BM, BN = G::BN, NTHR = G::NTHR, HALF = NTHR / 2;
  static constexpr int BI = (BM * (BN / 8) + NTHR - 1) / NTHR;
  static constexpr int GR = Hd<G::HD>::GR, QG = BN * GR;
  static constexpr int QN = (QG + HALF - 1) / HALF;

  uint32_t qd_dst[QN], rt_dst, b_dst[BI];
  const bf *qd_src[QN], *b_src[BI];
  const float* rt_src;
  long long qd_tok;
  int qd_token[QN], rt_c, b_krow[BI], b_col[BI];
  bool is_q, qd_ok[QN], b_ok[BI];
  int tid, kt_, L_;

  DEVI QdGenLoader(const Dkv2Params& p, long long plane, int row, int z, int kt, int h, int L, int tid_)
      : tid(tid_), kt_(kt), L_(L) {
    is_q = tid < HALF;
    const Lay& l = is_q ? p.lq : p.ld;
    qd_tok = l.tok;
    const int lt = tid < HALF ? tid : (tid - HALF);
#pragma unroll
    for (int i = 0; i < QN; ++i) {
      const int c = lt + HALF * i;
      qd_ok[i] = c < QG;
      const int token = c / GR, g = c % GR;
      qd_token[i] = token;
      qd_dst[i] = (is_q ? 0 : G::QD_BYTES) + Hd<G::HD>::swz(token, g);
      qd_src[i] = (is_q ? p.q : p.dov) + z * l.z + row * l.row + token * l.tok + h * l.head + g * 8;
    }
    const int which = (tid >> 3) & 1, cc = tid & 7;
    rt_c = cc * 4;
    rt_src = (which ? p.delta : p.lse) + (plane + row) * L + cc * 4;
    rt_dst = 2 * G::QD_BYTES + which * (BN * 4) + cc * 16;
#pragma unroll
    for (int i = 0; i < BI; ++i) {
      const int cb = tid + NTHR * i;
      const int krow = cb / (BN / 8), gg = cb % (BN / 8);
      b_ok[i] = cb < BM * (BN / 8);
      b_krow[i] = krow;
      b_col[i] = gg * 8;
      b_dst[i] = 2 * G::QD_BYTES + G::ROWT_BYTES + bias_off2<BN>(krow, gg);
      b_src[i] = p.bias_t + (plane + kt * BM + krow) * L + gg * 8;
    }
  }

  DEVI void issue(uint32_t sbase, int s, int NJ) const {
    if (s < NJ) {
      const uint32_t st = sbase + G::OFF_STAGE + (s % G::NST) * G::STAGE;
#pragma unroll
      for (int i = 0; i < QN; ++i) {
        if (qd_ok[i]) {
          const bool q_live = !G::QTAIL || (s * BN + qd_token[i] < L_);
          const uint32_t nbytes = q_live ? 16u : 0u;
          const bf* src = q_live ? (qd_src[i] + (long long)(s * BN) * qd_tok) : qd_src[i];
          cp_async16(st + qd_dst[i], src, nbytes);
        }
      }
      if (tid < 16) {
        // L % 8 == 0 guarantees s * BN + rt_c + 4 <= L whenever s * BN + rt_c < L.
        const bool q_live = !G::QTAIL || (s * BN + rt_c < L_);
        const uint32_t nbytes = q_live ? 16u : 0u;
        const float* src = q_live ? (rt_src + s * BN) : rt_src;
        cp_async16(st + rt_dst, src, nbytes);
      }
#pragma unroll
      for (int i = 0; i < BI; ++i) {
        if (b_ok[i]) {
          const bool k_live = !(G::QTAIL || G::KTAIL) || (kt_ * BM + b_krow[i] < L_);
          const bool q_live = !G::QTAIL || (s * BN + b_col[i] < L_);
          const uint32_t nbytes = (k_live && q_live) ? 16u : 0u;
          const bf* src = (k_live && q_live) ? (b_src[i] + s * BN) : b_src[i];
          cp_async16(st + b_dst[i], src, nbytes);
        }
      }
    }
    cp_async_commit();
  }
};

template <class G>
__global__ void __launch_bounds__(G::NTHR, G::MINB) attn2_bwd_dkv_gen_kernel(const Dkv2Params p) {
  constexpr int BM = G::BM, HD = G::HD, NST = G::NST, BN = G::BN, NT = G::NT, KB = G::KB;
  constexpr int NTHR = G::NTHR, KS = Hd<HD>::KS, NTV = Hd<HD>::NTV, GR = Hd<HD>::GR;
  using T = Hd<HD>;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sbase = smem_u32(smem_raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, q4 = lane & 3;
  const int L = p.L, NJ = (L + BN - 1) / BN;
  const int kt = blockIdx.x, row = blockIdx.y;
  const int h = blockIdx.z % p.H, z = blockIdx.z / p.H;
  const long long plane = (long long)(z * p.H + h) * L;

  const QdGenLoader<G> loader(p, plane, row, z, kt, h, L, tid);
  auto issue = [&](int s) { loader.issue(sbase, s, NJ); };
#pragma unroll
  for (int i = 0; i < (BM * GR + NTHR - 1) / NTHR; ++i) {
    const int c = tid + NTHR * i;
    if (c < BM * GR) {
      const int token = c / GR, g = c % GR;
      const bool k_live = !(G::QTAIL || G::KTAIL) || (kt * BM + token < L);
      const uint32_t nbytes = k_live ? 16u : 0u;
      const long long tk = (long long)(kt * BM + token);
      const bf* k_src = k_live ? (p.k + z * p.lk.z + row * p.lk.row + tk * p.lk.tok + h * p.lk.head + g * 8) : p.k;
      const bf* v_src = k_live ? (p.v + z * p.lv.z + row * p.lv.row + tk * p.lv.tok + h * p.lv.head + g * 8) : p.v;
      cp_async16(sbase + G::OFF_K + T::swz(token, g), k_src, nbytes);
      cp_async16(sbase + G::OFF_V + T::swz(token, g), v_src, nbytes);
    }
  }
#pragma unroll
  for (int s = 0; s < NST - 1; ++s) issue(s);

  float dkacc[NTV][4], dvacc[NTV][4];
#pragma unroll
  for (int i = 0; i < NTV; ++i) {
    dkacc[i][0] = dkacc[i][1] = dkacc[i][2] = dkacc[i][3] = 0.f;
    dvacc[i][0] = dvacc[i][1] = dvacc[i][2] = dvacc[i][3] = 0.f;
  }

  const int krow = warp * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
  uint32_t kf[KS][4], vf[KS][4];
  cp_async_wait<NST - 2>();
  __syncthreads();
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    ldsm_x4(kf[ks], sbase + G::OFF_K + T::swz(krow, 2 * ks + (lane >> 4)));
    ldsm_x4(vf[ks], sbase + G::OFF_V + T::swz(krow, 2 * ks + (lane >> 4)));
  }

  for (int s = 0; s < NJ; ++s) {
    cp_async_wait<NST - 2>();
    __syncthreads();
    issue(s + NST - 1);
    const uint32_t st = sbase + G::OFF_STAGE + (s % NST) * G::STAGE;
    const uint32_t qbase = st, dobase = st + G::QD_BYTES, rowt = st + 2 * G::QD_BYTES;
    const uint32_t btile = st + 2 * G::QD_BYTES + G::ROWT_BYTES;
    float sacc[NT][4], dpacc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      sacc[nt][0] = sacc[nt][1] = sacc[nt][2] = sacc[nt][3] = 0.f;
      dpacc[nt][0] = dpacc[nt][1] = dpacc[nt][2] = dpacc[nt][3] = 0.f;
    }
#pragma unroll
    for (int pp = 0; pp < KB; ++pp)
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        uint32_t qb[4], ob[4];
        ldsm_x4(qb, qbase + T::swz(16 * pp + 8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
        ldsm_x4(ob, dobase + T::swz(16 * pp + 8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
        mma16816(sacc[2 * pp], kf[ks], qb[0], qb[1]);
        mma16816(sacc[2 * pp + 1], kf[ks], qb[2], qb[3]);
        mma16816(dpacc[2 * pp], vf[ks], ob[0], ob[1]);
        mma16816(dpacc[2 * pp + 1], vf[ks], ob[2], ob[3]);
      }
    const bool tail_q = G::QTAIL && (s == NJ - 1) && ((L - s * BN) < BN);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const float2 lq = *reinterpret_cast<const float2*>(smem_raw + (rowt - sbase) + (8 * nt + 2 * q4) * 4);
      const int qcol0 = s * BN + 8 * nt + 2 * q4;
      const bool live0 = !tail_q || (qcol0 < L);
      const bool live1 = !tail_q || (qcol0 + 1 < L);
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const uint32_t u = lds32(btile + bias_off2<BN>(warp * 16 + g8 + 8 * hh, nt) + q4 * 4);
        sacc[nt][2 * hh] = live0 ? ex2f2(fmaf(sacc[nt][2 * hh], p.scl, bf16lo(u) * T2_L2E) - lq.x) : 0.f;
        sacc[nt][2 * hh + 1] = live1 ? ex2f2(fmaf(sacc[nt][2 * hh + 1], p.scl, bf16hi(u) * T2_L2E) - lq.y) : 0.f;
      }
    }
    uint32_t pa[KB][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      pa[nt >> 1][(nt & 1) * 2] = pack_bf16(sacc[nt][0], sacc[nt][1]);
      pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(sacc[nt][2], sacc[nt][3]);
    }
#pragma unroll
    for (int c = 0; c < KB; ++c)
#pragma unroll
      for (int np = 0; np < NTV / 2; ++np) {
        uint32_t ob[4];
        ldsm_x4_t(ob, dobase + T::swz(16 * c + 8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4)));
        mma16816(dvacc[2 * np], pa[c], ob[0], ob[1]);
        mma16816(dvacc[2 * np + 1], pa[c], ob[2], ob[3]);
      }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const float2 dq2 = *reinterpret_cast<const float2*>(smem_raw + (rowt - sbase) + BN * 4 + (8 * nt + 2 * q4) * 4);
      sacc[nt][0] *= dpacc[nt][0] - dq2.x;
      sacc[nt][1] *= dpacc[nt][1] - dq2.y;
      sacc[nt][2] *= dpacc[nt][2] - dq2.x;
      sacc[nt][3] *= dpacc[nt][3] - dq2.y;
      pa[nt >> 1][(nt & 1) * 2] = pack_bf16(sacc[nt][0], sacc[nt][1]);
      pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(sacc[nt][2], sacc[nt][3]);
    }
#pragma unroll
    for (int c = 0; c < KB; ++c)
#pragma unroll
      for (int np = 0; np < NTV / 2; ++np) {
        uint32_t qb[4];
        ldsm_x4_t(qb, qbase + T::swz(16 * c + 8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4)));
        mma16816(dkacc[2 * np], pa[c], qb[0], qb[1]);
        mma16816(dkacc[2 * np + 1], pa[c], qb[2], qb[3]);
      }
  }

#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int k_idx = kt * BM + warp * 16 + g8 + 8 * hh;
    if ((G::QTAIL || G::KTAIL) && k_idx >= L) continue;
    bf* dkr = p.dk + z * p.ldk.z + row * p.ldk.row + (long long)k_idx * p.ldk.tok + h * p.ldk.head;
    bf* dvr = p.dv + z * p.ldv.z + row * p.ldv.row + (long long)k_idx * p.ldv.tok + h * p.ldv.head;
#pragma unroll
    for (int nt = 0; nt < NTV; ++nt) {
      stg32(dkr + 8 * nt + 2 * q4, pack_bf16(dkacc[nt][2 * hh] * p.sm_scale, dkacc[nt][2 * hh + 1] * p.sm_scale));
      stg32(dvr + 8 * nt + 2 * q4, pack_bf16(dvacc[nt][2 * hh], dvacc[nt][2 * hh + 1]));
    }
  }
}

// -----------------------------------------------------------------------------
// Bounds-checked bias transpose (32x32 tiles)
// -----------------------------------------------------------------------------
template <bool EXACT_32>
__global__ void __launch_bounds__(256) bias_transpose_gen_kernel(
    const bf* __restrict__ bias, bf* __restrict__ bias_t, int L) {
  __shared__ bf tile[32][34];
  const long long base = (long long)blockIdx.z * L * L;
  const int j0 = blockIdx.y * 32, k0 = blockIdx.x * 32;
  const int tx = threadIdx.x & 31, ty = threadIdx.x >> 5;
#pragma unroll
  for (int i = ty; i < 32; i += 8) {
    if (EXACT_32 || (j0 + i < L && k0 + tx < L)) {
      tile[i][tx] = bias[base + (long long)(j0 + i) * L + k0 + tx];
    }
  }
  __syncthreads();
#pragma unroll
  for (int i = ty; i < 32; i += 8) {
    if (EXACT_32 || (k0 + i < L && j0 + tx < L)) {
      bias_t[base + (long long)(k0 + i) * L + j0 + tx] = tile[tx][i];
    }
  }
}

// -----------------------------------------------------------------------------
// Fused f1_sm120_guarded_kernel: LayerNorm + QKVGB + any_live + bias_planes
// Fits in SM120 99 KB opt-in smem by double-buffering 64-row weight chunks (32 KB + 2 KB bias).
// Outputs 1024-byte power-of-2 aligned y [T, 512], bias [4, L, L], stats [T, 2].
// -----------------------------------------------------------------------------
struct F1Sm120Params {
  const bf* x;
  const bf* wp_f1;      // [520, 128] W*gamma in f1_channel order
  const float* bvec_f1; // [520] W*beta + gating_b (fp32)
  const uint8_t* mask;  // [L] key mask (nullable)
  bf* y;                // [T, 512]
  bf* bias;             // [4, L, L]
  float* stats;         // [T, 2]
  size_t T;
  int L, transposed;
  float eps;
};

static constexpr int F1_SM120_NW = 8;
static constexpr int F1_SM120_NTHR = F1_SM120_NW * 32;  // 256 threads
// 2 buffers x 64 rows x 256 B = 32,768 B; + 520 floats = 2,080 B -> 34,848 B (2 CTAs/SM on SM120!)
static constexpr int F1_SM120_WCHUNK_BYTES = 64 * 256;
static constexpr int F1_SM120_SMEM = 2 * F1_SM120_WCHUNK_BYTES + 520 * 4;

// Each warp handles MT tiles of 16 tokens. MT=1 limits register pressure
// to one tile per warp. MT=2 reuses the same weights over 256 tokens per CTA.
template <int MT = 2, int MINB = 2>
__global__ void __launch_bounds__(F1_SM120_NTHR, MINB) f1_sm120_guarded_kernel(const F1Sm120Params p) {
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sb = smem_u32(smem_raw);
  float* bv = reinterpret_cast<float*>(smem_raw + 2 * F1_SM120_WCHUNK_BYTES);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, q4 = lane & 3;

  // Check if any key in mask[0..L-1] is live (CTA-wide ballot, zero host sync, no separate kernel!).
  int any_live = 1;
  if (p.mask != nullptr) {
    int found = 0;
    for (int i = tid; i < p.L; i += F1_SM120_NTHR) {
      if (__ldg(p.mask + i) != 0) found = 1;
    }
    any_live = __syncthreads_or(found);
  }
  for (int i = tid; i < 520; i += F1_SM120_NTHR) bv[i] = p.bvec_f1[i];

  // Preload block 0 (rows 0..63) into buffer 0.
  auto issue_wchunk = [&](int blk, int buf) {
    const int row0 = blk * 64;
    const int nrows = (blk == 8) ? 8 : 64;
    const uint32_t dst = sb + (uint32_t)buf * F1_SM120_WCHUNK_BYTES;
    const int tot = nrows * 16;
    for (int i = tid; i < tot; i += F1_SM120_NTHR) {
      cp_async16(dst + f1_woff(i >> 4, i & 15), p.wp_f1 + (size_t)(row0 + (i >> 4)) * 128 + (i & 15) * 8);
    }
    cp_async_commit();
  };

  issue_wchunk(0, 0);

  const unsigned L = (unsigned)p.L;
  const size_t LL = (size_t)L * L;
  constexpr size_t TOK_PER_CTA = (size_t)F1_SM120_NW * (MT * 16);
  const size_t ntiles = (p.T + TOK_PER_CTA - 1) / TOK_PER_CTA;

  uint32_t wb[4];
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) wb[kb] = f1_woff(g8, 4 * kb + q4);

  const size_t cta_idx = (size_t)blockIdx.x;
  if (cta_idx >= ntiles) return;
  const size_t t0 = cta_idx * TOK_PER_CTA + (size_t)warp * (MT * 16);

  // Load x and compute LayerNorm in registers while block 0 weights stream in.
  uint4 xr[MT][2][4];
  unsigned row_a[MT][2], row_b[MT][2];
  size_t tok_id[MT][2];
  bool valid_tok[MT][2];
  bool keep[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const size_t tok = t0 + (size_t)mt * 16 + g8 + 8 * hh;
      tok_id[mt][hh] = tok;
      const bool v = tok < p.T;
      valid_tok[mt][hh] = v;
      const unsigned arow = v ? (unsigned)(tok / L) : 0u;
      const unsigned bcol = v ? (unsigned)(tok - (size_t)arow * L) : 0u;
      row_a[mt][hh] = arow;
      row_b[mt][hh] = bcol;
      const size_t src = p.transposed ? ((size_t)bcol * L + arow) : (v ? tok : 0);
      keep[mt][hh] = (p.mask == nullptr) || (__ldg(p.mask + bcol) != 0) || (bcol == 0 && any_live == 0);
      // A dummy key keeps the softmax finite, but its input is still padding.
      const bool load_x = v && (!p.mask || (p.mask[arow] && p.mask[bcol]));
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        xr[mt][hh][kb] = load_x ? ldg128(p.x + src * 128 + 32 * kb + 8 * q4) : make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }

  uint32_t a[MT][8][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      float s = 0.f;
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const uint4 u = xr[mt][hh][kb];
        s += (bf16lo(u.x) + bf16hi(u.x)) + (bf16lo(u.y) + bf16hi(u.y)) + (bf16lo(u.z) + bf16hi(u.z)) + (bf16lo(u.w) + bf16hi(u.w));
      }
      const float mean = quad_sum(s) * (1.f / 128.f);
      float v = 0.f;
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const uint4 u = xr[mt][hh][kb];
        float d;
        d = bf16lo(u.x) - mean; v = fmaf(d, d, v); d = bf16hi(u.x) - mean; v = fmaf(d, d, v);
        d = bf16lo(u.y) - mean; v = fmaf(d, d, v); d = bf16hi(u.y) - mean; v = fmaf(d, d, v);
        d = bf16lo(u.z) - mean; v = fmaf(d, d, v); d = bf16hi(u.z) - mean; v = fmaf(d, d, v);
        d = bf16lo(u.w) - mean; v = fmaf(d, d, v); d = bf16hi(u.w) - mean; v = fmaf(d, d, v);
      }
      const float rstd = rsqrtf(quad_sum(v) * (1.f / 128.f) + p.eps);
      if (p.stats != nullptr && q4 == 0 && valid_tok[mt][hh]) {
        *reinterpret_cast<float2*>(p.stats + 2 * tok_id[mt][hh]) = make_float2(mean, rstd);
      }
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const uint4 u = xr[mt][hh][kb];
        a[mt][2 * kb][hh] = pack_bf16((bf16lo(u.x) - mean) * rstd, (bf16hi(u.x) - mean) * rstd);
        a[mt][2 * kb][2 + hh] = pack_bf16((bf16lo(u.y) - mean) * rstd, (bf16hi(u.y) - mean) * rstd);
        a[mt][2 * kb + 1][hh] = pack_bf16((bf16lo(u.z) - mean) * rstd, (bf16hi(u.z) - mean) * rstd);
        a[mt][2 * kb + 1][2 + hh] = pack_bf16((bf16lo(u.w) - mean) * rstd, (bf16hi(u.w) - mean) * rstd);
      }
    }
  }

  // Loop 8 blocks of 64 output channels (q | k | v | g), double-buffered.
#pragma unroll 1
  for (int blk = 0; blk < 8; ++blk) {
    const int buf = blk & 1;
    cp_async_wait<0>();
    __syncthreads();
    issue_wchunk(blk + 1, buf ^ 1);
    const uint32_t wbase = sb + (uint32_t)buf * F1_SM120_WCHUNK_BYTES;

    float acc[MT][8][4];
#pragma unroll
    for (int og = 0; og < 2; ++og) {
      const float4 b0 = *reinterpret_cast<const float4*>(bv + 64 * blk + 32 * og + 8 * q4);
      const float4 b1 = *reinterpret_cast<const float4*>(bv + 64 * blk + 32 * og + 8 * q4 + 4);
      const float bb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          acc[mt][4 * og + j][0] = acc[mt][4 * og + j][2] = bb[2 * j];
          acc[mt][4 * og + j][1] = acc[mt][4 * og + j][3] = bb[2 * j + 1];
        }
    }
    uint4 bn = lds128_ro(wbase + wb[0]);
#pragma unroll
    for (int kb = 0; kb < 4; ++kb)
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const uint4 bc = bn;
        if (kb * 8 + nt < 31) {
          bn = lds128_ro(wbase + wb[(kb * 8 + nt + 1) >> 3] + ((kb * 8 + nt + 1) & 7) * 8 * 256);
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma16816(acc[mt][nt], a[mt][2 * kb], bc.x, bc.y);
          mma16816(acc[mt][nt], a[mt][2 * kb + 1], bc.z, bc.w);
        }
      }
#pragma unroll
    for (int og = 0; og < 2; ++og)
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          if (valid_tok[mt][hh]) {
            uint4 v;
            v.x = pack_bf16(acc[mt][4 * og][2 * hh], acc[mt][4 * og][2 * hh + 1]);
            v.y = pack_bf16(acc[mt][4 * og + 1][2 * hh], acc[mt][4 * og + 1][2 * hh + 1]);
            v.z = pack_bf16(acc[mt][4 * og + 2][2 * hh], acc[mt][4 * og + 2][2 * hh + 1]);
            v.w = pack_bf16(acc[mt][4 * og + 3][2 * hh], acc[mt][4 * og + 3][2 * hh + 1]);
            stg128(p.y + tok_id[mt][hh] * 512 + 64 * blk + 32 * og + 8 * q4, v);
          }
        }
  }

  // Block 8: 4 bias heads in buffer 0 (8 & 1 == 0)
  {
    cp_async_wait<0>();
    __syncthreads();
    const uint32_t wbase = sb;  // buffer 0
    float acc[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      acc[mt][0] = acc[mt][2] = bv[512 + 2 * q4];
      acc[mt][1] = acc[mt][3] = bv[512 + 2 * q4 + 1];
    }
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const uint4 b = lds128_ro(wbase + wb[kb]);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma16816(acc[mt], a[mt][2 * kb], b.x, b.y);
        mma16816(acc[mt], a[mt][2 * kb + 1], b.z, b.w);
      }
    }
    if (q4 < 2) {
      const bf neg = __float2bfloat16_rn(bf16_min_f());
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh)
          if (valid_tok[mt][hh]) {
            const size_t rem = (size_t)row_a[mt][hh] * L + row_b[mt][hh];
            const bool kp = keep[mt][hh];
            p.bias[(size_t)(2 * q4) * LL + rem] = kp ? __float2bfloat16_rn(acc[mt][2 * hh]) : neg;
            p.bias[(size_t)(2 * q4 + 1) * LL + rem] = kp ? __float2bfloat16_rn(acc[mt][2 * hh + 1]) : neg;
          }
    }
  }
}

// Pack AF2 weights into f1_channel order (W*gamma [520,128], fp32 bvec [520] with gating_b folded!)
// AND w_plain [512,128] for backward dxn.
__global__ void __launch_bounds__(256) pack_af2_f1_kernel(
    const bf* __restrict__ wq, const bf* __restrict__ wk,
    const bf* __restrict__ wv, const bf* __restrict__ wg,
    const bf* __restrict__ wb, const bf* __restrict__ gb,
    const float* __restrict__ gamma, const float* __restrict__ beta,
    bf* __restrict__ wp_f1, float* __restrict__ bvec_f1,
    bf* __restrict__ w_plain) {
  const int s = (int)(blockIdx.x * 8 + (threadIdx.x >> 5));
  const int lane = threadIdx.x & 31;
  if (s >= 520) return;
  const int c = (s < 512) ? f1_channel(s) : ((s < 516) ? s : -1);
  const bf* src = nullptr;
  float extra = 0.f;
  if (c >= 0) {
    if (c < 512) {
      const int pj = c >> 7;
      const int o = c & 127;
      src = ((pj == 0) ? wq : (pj == 1) ? wk : (pj == 2) ? wv : wg) + (size_t)o * 128;
      if (pj == 3 && gb != nullptr) extra = __bfloat162float(gb[o]);
    } else {
      src = wb + (size_t)(c - 512) * 128;
    }
  }
  const uint2 raw = (src != nullptr) ? *reinterpret_cast<const uint2*>(src + lane * 4) : make_uint2(0u, 0u);
  const float w0 = bf16lo(raw.x), w1 = bf16hi(raw.x), w2 = bf16lo(raw.y), w3 = bf16hi(raw.y);
  const float4 g = *reinterpret_cast<const float4*>(gamma + lane * 4);
  const float4 b = *reinterpret_cast<const float4*>(beta + lane * 4);
  const uint2 packed = make_uint2(pack_bf16(w0 * g.x, w1 * g.y), pack_bf16(w2 * g.z, w3 * g.w));
  *reinterpret_cast<uint2*>(wp_f1 + (size_t)s * 128 + lane * 4) = packed;
  if (c >= 0 && c < 512 && w_plain != nullptr) {
    *reinterpret_cast<uint2*>(w_plain + (size_t)c * 128 + lane * 4) = raw;
  }
  const float dotb = warp_sum(fmaf(w3, b.w, fmaf(w2, b.z, fmaf(w1, b.y, w0 * b.x)))) + extra;
  if (lane == 0) bvec_f1[(c >= 0) ? c : s] = dotb;
}

// -----------------------------------------------------------------------------
// Fused f3_bias_guarded_kernel: gate + Wo GEMM + output_b + row_valid guard
// + optional dropout, residual and transposed write.
// Works for ANY L % 4 == 0 (handles row-boundary wrapping when L % 16 != 0!).
// -----------------------------------------------------------------------------
DEVI uint4 apply_keep_u8_u4(uint4 v, uint2 k, float inv_kr) {
  auto scale_pair = [&](uint32_t w, uint32_t kb) -> uint32_t {
    const float lo = (kb & 0xffu) ? (bf16lo(w) * inv_kr) : 0.f;
    const float hi = (kb & 0xff00u) ? (bf16hi(w) * inv_kr) : 0.f;
    return pack_bf16(lo, hi);
  };
  return make_uint4(
      scale_pair(v.x, k.x), scale_pair(v.y, k.x >> 16),
      scale_pair(v.z, k.y), scale_pair(v.w, k.y >> 16));
}

struct F3BiasParams {
  const bf* o;                // [T, 128]
  const bf* g;                // [T, ldg]
  const bf* wo;               // [128, 128] (output_w transposed to [out, in])
  const bf* bo;               // [128] (output_b, nullable)
  const bf* res;              // [T, 128] (nullable: nullptr -> output delta only!)
  const uint8_t* row_valid;   // [L] (nullable)
  bf* out;                    // [T, 128]
  long long ldg;
  size_t ntile;               // T / 16 (works for any L % 4 == 0)
  int L, transposed;
  const uint8_t* keep_u8 = nullptr;  // [L, 128] Bernoulli keep mask (module bcast dim squeezed)
  const float* kr_ptr = nullptr;     // [1] f32 keep_rate when keep_u8 != nullptr
};

template <int NW, int MINB, bool DROP>
__global__ void __launch_bounds__(NW * 32, MINB) f3_bias_guarded_kernel(const F3BiasParams p) {
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sb = smem_u32(smem_raw);
  float* bo_s = reinterpret_cast<float*>(smem_raw + 128 * 256);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, q4 = lane & 3;

  for (int i = tid; i < 128 * 16; i += NW * 32) {
    cp_async16(sb + f1_woff(i >> 4, i & 15), p.wo + (size_t)f1_channel(i >> 4) * 128 + (i & 15) * 8);
  }
  if (tid < 128) {
    bo_s[tid] = (p.bo != nullptr) ? __bfloat162float(p.bo[tid]) : 0.f;
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  const unsigned L = (unsigned)p.L;
  uint32_t wb[4];
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) wb[kb] = sb + f1_woff(g8, 4 * kb + q4);

  float inv_kr = 1.0f;
  if constexpr (DROP) inv_kr = 1.0f / __ldg(p.kr_ptr);
  for (size_t tile = (size_t)blockIdx.x * NW + warp; tile < p.ntile; tile += (size_t)gridDim.x * NW) {
    const size_t t0 = tile * 16;
    size_t drow[2];
    bool rlive[2];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const size_t tk = t0 + g8 + 8 * hh;
      const unsigned arow = (unsigned)(tk / L);
      const unsigned bcol = (unsigned)(tk % L);
      drow[hh] = p.transposed ? ((size_t)bcol * L + arow) : tk;
      rlive[hh] = (p.row_valid == nullptr) || (__ldg(p.row_valid + arow) != 0 && __ldg(p.row_valid + bcol) != 0);
    }

    // Gate one row-half at a time so (o, g) need not live across the MMA loop.
    uint32_t a[8][4];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const size_t tok = t0 + g8 + 8 * hh;
      if (rlive[hh]) {
        uint4 ov[4], gv[4];
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
          ov[kb] = ldg128(p.o + tok * 128 + 32 * kb + 8 * q4);
          gv[kb] = ldg128(p.g + tok * p.ldg + 32 * kb + 8 * q4);
        }
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
          a[2 * kb][hh] = gate_pair(ov[kb].x, gv[kb].x);
          a[2 * kb][2 + hh] = gate_pair(ov[kb].y, gv[kb].y);
          a[2 * kb + 1][hh] = gate_pair(ov[kb].z, gv[kb].z);
          a[2 * kb + 1][2 + hh] = gate_pair(ov[kb].w, gv[kb].w);
        }
      } else {
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
          a[2 * kb][hh] = 0u;
          a[2 * kb][2 + hh] = 0u;
          a[2 * kb + 1][hh] = 0u;
          a[2 * kb + 1][2 + hh] = 0u;
        }
      }
    }

    float acc[16][4];
#pragma unroll
    for (int og = 0; og < 4; ++og) {
      const float4 b0 = *reinterpret_cast<const float4*>(bo_s + 32 * og + 8 * q4);
      const float4 b1 = *reinterpret_cast<const float4*>(bo_s + 32 * og + 8 * q4 + 4);
      acc[4 * og + 0][0] = acc[4 * og + 0][2] = b0.x;
      acc[4 * og + 0][1] = acc[4 * og + 0][3] = b0.y;
      acc[4 * og + 1][0] = acc[4 * og + 1][2] = b0.z;
      acc[4 * og + 1][1] = acc[4 * og + 1][3] = b0.w;
      acc[4 * og + 2][0] = acc[4 * og + 2][2] = b1.x;
      acc[4 * og + 2][1] = acc[4 * og + 2][3] = b1.y;
      acc[4 * og + 3][0] = acc[4 * og + 3][2] = b1.z;
      acc[4 * og + 3][1] = acc[4 * og + 3][3] = b1.w;
    }
    uint4 bn = lds128_ro(wb[0]);
#pragma unroll
    for (int kb = 0; kb < 4; ++kb)
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        const uint4 bc = bn;
        if (kb * 16 + nt < 63) {
          bn = lds128_ro(wb[(kb * 16 + nt + 1) >> 4] + ((kb * 16 + nt + 1) & 15) * 8 * 256);
        }
        mma16816(acc[nt], a[2 * kb], bc.x, bc.y);
        mma16816(acc[nt], a[2 * kb + 1], bc.z, bc.w);
      }

#pragma unroll
    for (int og = 0; og < 4; ++og)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        uint4 v;
        if (rlive[hh]) {
          v.x = pack_bf16(acc[4 * og + 0][2 * hh], acc[4 * og + 0][2 * hh + 1]);
          v.y = pack_bf16(acc[4 * og + 1][2 * hh], acc[4 * og + 1][2 * hh + 1]);
          v.z = pack_bf16(acc[4 * og + 2][2 * hh], acc[4 * og + 2][2 * hh + 1]);
          v.w = pack_bf16(acc[4 * og + 3][2 * hh], acc[4 * og + 3][2 * hh + 1]);
          if constexpr (DROP) {
            // The keep index is the attention column even for transposed output.
            const size_t tk = t0 + g8 + 8 * hh;
            const uint2 keep = __ldg(reinterpret_cast<const uint2*>(
                p.keep_u8 + (tk % L) * 128 + 32 * og + 8 * q4));
            v = apply_keep_u8_u4(v, keep, inv_kr);
          }
          if (p.res != nullptr) {
            const uint4 r = ldg128(p.res + drow[hh] * 128 + 32 * og + 8 * q4);
            v.x = add_bf16x2(r.x, v.x);
            v.y = add_bf16x2(r.y, v.y);
            v.z = add_bf16x2(r.z, v.z);
            v.w = add_bf16x2(r.w, v.w);
          }
        } else {
          v = make_uint4(0u, 0u, 0u, 0u);
        }
        stg128(p.out + drow[hh] * 128 + 32 * og + 8 * q4, v);
      }
  }
}

// -----------------------------------------------------------------------------
// Gate backward reading `da` directly in module frame (kills dy_rows_kernel + dy_ws!)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(512) gate_bwd_rows_guarded_damod_kernel(
    const bf* __restrict__ da_mod, const bf* __restrict__ o, const bf* __restrict__ g,
    const uint8_t* __restrict__ row_valid,
    bf* __restrict__ dg, bf* __restrict__ dov, bf* __restrict__ a_out, float* __restrict__ delta,
    int64_t ldg, int64_t lddg, size_t T, int DHp, int L, int H, int transposed) {
  extern __shared__ float sdelta[];
  const size_t t = (size_t)blockIdx.x * 8 + threadIdx.y;
  const int c = threadIdx.x;
  const bool valid = t < T;
  const size_t tt = valid ? t : 0;
  const unsigned arow = valid ? (unsigned)(tt / L) : 0u;
  const unsigned bcol = valid ? (unsigned)(tt - (size_t)arow * L) : 0u;
  const bool row_live = valid && (row_valid == nullptr || (__ldg(row_valid + arow) != 0 && __ldg(row_valid + bcol) != 0));
  uint32_t d_o[4] = {0u, 0u, 0u, 0u}, d_g[4] = {0u, 0u, 0u, 0u}, av[4] = {0u, 0u, 0u, 0u};
  float dl = 0.f;
  if (row_live) {
    const size_t da_row = transposed ? module_row(tt, (unsigned)L, 1) : tt;
    const uint4 du = ldg128(da_mod + da_row * DHp + c * 8);
    const uint4 ou = ldg128(o + tt * DHp + c * 8);
    const uint4 gu = ldg128(g + tt * ldg + c * 8);
    const uint32_t dw[4] = {du.x, du.y, du.z, du.w};
    const uint32_t ow[4] = {ou.x, ou.y, ou.z, ou.w};
    const uint32_t gw[4] = {gu.x, gu.y, gu.z, gu.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float da0 = bf16lo(dw[j]), da1 = bf16hi(dw[j]);
      const float o0 = bf16lo(ow[j]), o1 = bf16hi(ow[j]);
      const float s0 = sigmoid(bf16lo(gw[j])), s1 = sigmoid(bf16hi(gw[j]));
      d_o[j] = pack_bf16(da0 * s0, da1 * s1);
      d_g[j] = pack_bf16(da0 * o0 * (s0 * (1.f - s0)), da1 * o1 * (s1 * (1.f - s1)));
      if (a_out != nullptr) av[j] = pack_bf16(o0 * s0, o1 * s1);
      dl = fmaf(o0, bf16lo(d_o[j]), fmaf(o1, bf16hi(d_o[j]), dl));
    }
  }
  if (valid) {
    stg128(dov + t * DHp + c * 8, make_uint4(d_o[0], d_o[1], d_o[2], d_o[3]));
    stg128(dg + t * lddg + c * 8, make_uint4(d_g[0], d_g[1], d_g[2], d_g[3]));
    if (a_out != nullptr) stg128(a_out + t * DHp + c * 8, make_uint4(av[0], av[1], av[2], av[3]));
  }
  if (delta != nullptr) {
    dl = quad_sum(dl);
    if ((c & 3) == 0) sdelta[(c >> 2) * 8 + threadIdx.y] = dl;
    __syncthreads();
    const int n = H * 8;
    const int lin = threadIdx.y * blockDim.x + threadIdx.x;
    if (lin < n) {
      const int h = lin >> 3, k = lin & 7;
      const size_t tk = (size_t)blockIdx.x * 8 + k;
      if (tk < T) delta[(size_t)h * T + tk] = sdelta[h * 8 + k];
    }
  }
}

// -----------------------------------------------------------------------------
// LN backward supporting optional FP32 db_f32 and optional residual add (dout != nullptr)
// -----------------------------------------------------------------------------
struct LnBwdGenParams {
  const uint8_t* row_valid;
  const bf* dxn;
  const bf* db_bf16;
  const float* db_f32;
  const bf* wb;
  const bf* x;
  const float* stats;
  const bf* dout_res;   // nullable: nullptr when fuse_residual == false (returns d(delta) only)
  const float* gamma;
  bf* dpair;
  size_t T;
  int L, H, transposed;
};

template <int D, bool DB_F32>
__global__ void __launch_bounds__(256) ln_bwd_rows_gen_kernel(const LnBwdGenParams p) {
  using S = RowShape<D>;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  bf* wbs = reinterpret_cast<bf*>(smem_raw);
  for (int i = threadIdx.x; i < p.H * D / 8; i += 256) {
    reinterpret_cast<uint4*>(wbs)[i] = reinterpret_cast<const uint4*>(p.wb)[i];
  }
  __syncthreads();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, sub = lane / S::TPR, tl = lane - sub * S::TPR;
  const size_t LL = (size_t)p.L * p.L;
  for (size_t grp = (size_t)blockIdx.x * 8 + warp;; grp += (size_t)gridDim.x * 8) {
    const size_t t = (size_t)grp * S::RPW + sub;
    if ((size_t)grp * S::RPW >= p.T) break;
    const bool valid = t < p.T;
    const size_t tt = valid ? t : 0, row = module_row(tt, p.L, p.transposed), rem = tt;
    uint4 xv[S::CPT], dv[S::CPT];
#pragma unroll
    for (int i = 0; i < S::CPT; ++i) {
      const int ch = tl + i * S::TPR;
      const bool ok = ch < S::NCH;
      xv[i] = ok ? ldg128(p.x + row * D + ch * 8) : make_uint4(0u, 0u, 0u, 0u);
      dv[i] = ok ? ldg128(p.dxn + tt * D + ch * 8) : make_uint4(0u, 0u, 0u, 0u);
    }
    const float2 st = *reinterpret_cast<const float2*>(p.stats + 2 * tt);
    const float mean = st.x, rstd = st.y;
    float dbh[16];
#pragma unroll
    for (int h = 0; h < 16; ++h) {
      if (h < p.H) {
        dbh[h] = DB_F32 ? p.db_f32[(size_t)h * LL + rem] : __bfloat162float(p.db_bf16[(size_t)h * LL + rem]);
      } else {
        dbh[h] = 0.f;
      }
    }
    float dxh[S::CPT][8], xh[S::CPT][8];
    float s1 = 0.f, s2 = 0.f;
#pragma unroll
    for (int i = 0; i < S::CPT; ++i) {
      const int ch = tl + i * S::TPR;
      const bool ok = ch < S::NCH;
      const uint32_t dw[4] = {dv[i].x, dv[i].y, dv[i].z, dv[i].w};
      const uint32_t xw[4] = {xv[i].x, xv[i].y, xv[i].z, xv[i].w};
      float d[8], gm[8];
      const float4 g0 = ok ? *reinterpret_cast<const float4*>(p.gamma + ch * 8) : make_float4(0.f, 0.f, 0.f, 0.f);
      const float4 g1 = ok ? *reinterpret_cast<const float4*>(p.gamma + ch * 8 + 4) : make_float4(0.f, 0.f, 0.f, 0.f);
      gm[0] = g0.x; gm[1] = g0.y; gm[2] = g0.z; gm[3] = g0.w;
      gm[4] = g1.x; gm[5] = g1.y; gm[6] = g1.z; gm[7] = g1.w;
#pragma unroll
      for (int j = 0; j < 4; ++j) { d[2 * j] = bf16lo(dw[j]); d[2 * j + 1] = bf16hi(dw[j]); }
      if (ok) {
#pragma unroll
        for (int h = 0; h < 16; ++h) {
          if (h < p.H) {
            const uint4 wv = *reinterpret_cast<const uint4*>(wbs + h * D + ch * 8);
            const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              d[2 * j] = fmaf(dbh[h], bf16lo(ww[j]), d[2 * j]);
              d[2 * j + 1] = fmaf(dbh[h], bf16hi(ww[j]), d[2 * j + 1]);
            }
          }
        }
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        xh[i][2 * j] = (bf16lo(xw[j]) - mean) * rstd;
        xh[i][2 * j + 1] = (bf16hi(xw[j]) - mean) * rstd;
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        dxh[i][e] = ok ? d[e] * gm[e] : 0.f;
        s1 += dxh[i][e];
        s2 = fmaf(dxh[i][e], ok ? xh[i][e] : 0.f, s2);
      }
    }
    const float m1 = group_sum(s1, S::TPR) * (1.f / D), m2 = group_sum(s2, S::TPR) * (1.f / D);
    if (!valid) continue;
#pragma unroll
    for (int i = 0; i < S::CPT; ++i) {
      const int ch = tl + i * S::TPR;
      if (ch >= S::NCH) continue;
      uint32_t r[4];
      if (p.dout_res != nullptr) {
        const uint4 ou = ldg128(p.dout_res + row * D + ch * 8);
        const uint32_t ow[4] = {ou.x, ou.y, ou.z, ou.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          r[j] = add_bf16x2(ow[j], pack_bf16(
              rstd * (dxh[i][2 * j] - m1 - xh[i][2 * j] * m2),
              rstd * (dxh[i][2 * j + 1] - m1 - xh[i][2 * j + 1] * m2)));
        }
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          r[j] = pack_bf16(
              rstd * (dxh[i][2 * j] - m1 - xh[i][2 * j] * m2),
              rstd * (dxh[i][2 * j + 1] - m1 - xh[i][2 * j + 1] * m2));
        }
      }
      const bool live = !p.row_valid || (p.row_valid[t / p.L] && p.row_valid[t % p.L]);
      stg128(p.dpair + row * D + ch * 8,
             live ? make_uint4(r[0], r[1], r[2], r[3]) : make_uint4(0u, 0u, 0u, 0u));
    }
  }
}

}  // namespace tc2_a100

// -----------------------------------------------------------------------------
// Fused backward kernels b3_sm120 & b1_sm120
// -----------------------------------------------------------------------------
namespace tc2_a100 {

DEVI uint32_t b1_woff(uint32_t row, uint32_t chunk) {
  // 128-byte rows (64 bf16 = 8 chunks of 16 B): standard 8-row XOR swizzle.
  return row * 128u + ((chunk ^ (row & 7u)) << 4);
}

// Pack w_plain [512, 128] into 8 tiles of [128, 64] bf16 with f1_channel row order
// for double-buffered b1_sm120_fused_kernel (zero runtime transpose).
__global__ void __launch_bounds__(256) pack_af2_b1_kernel(
    const bf* __restrict__ w_plain, bf* __restrict__ wp_b1) {
  // 8 blocks * 128 rows = 1024 warps (or 128 blocks * 8 warps/block)
  const int row_lin = (int)(blockIdx.x * 8 + (threadIdx.x >> 5));
  const int lane = threadIdx.x & 31;
  if (row_lin >= 8 * 128) return;
  const int blk = row_lin >> 7;
  const int s = row_lin & 127;
  const int d = f1_channel(s);
  for (int kl = lane; kl < 64; kl += 32) {
    wp_b1[(size_t)row_lin * 64 + kl] = w_plain[(size_t)(blk * 64 + kl) * 128 + d];
  }
}

// Fused b3_sm120_fused_kernel:
//   da = dout[mod_row] @ wo  +  gate_bwd  +  delta (zero shared-mem quad_sum!)
// Eliminates da_mod (210 MB HBM write+read @ N=640), cublasGemmEx(da), and dy_rows.
struct B3Sm120Params {
  const bf* dout;             // [T, 128] in module frame
  const bf* o;                // [T, 128] in starting frame
  const bf* g;                // [T, ldg] in starting frame
  const bf* wo;               // [128, 128] [out, in]
  const uint8_t* row_valid;   // [L] nullable
  bf* dov;                    // [T, 128]
  bf* dg;                     // [T, lddg]
  float* delta;               // [4, T]
  long long ldg, lddg;
  size_t ntile;               // T / 16 (any L % 4 == 0)
  int L, transposed;
  const uint8_t* keep_u8 = nullptr;  // [L, 128] Bernoulli keep mask or nullptr
  const float* kr_ptr = nullptr;     // [1] f32 keep_rate when keep_u8 != nullptr
};

template <int NW_ = 4>
__global__ void __launch_bounds__(NW_ * 32, 2) b3_sm120_fused_kernel(const B3Sm120Params p) {
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sb = smem_u32(smem_raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, q4 = lane & 3;

  // Transpose wo [out=128, in=128] into wb3 [s=f1_channel(in), out] in smem (32 KB, once per CTA).
  // f1_channel is an involution (swaps bit pairs 1..2 and 3..4).
  for (int i = tid; i < 128 * 16; i += NW_ * 32) {
    const int k_out = i >> 4;
    const int cg = i & 15;
    const uint4 wv = ldg128(p.wo + (size_t)k_out * 128 + cg * 8);
    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int c0 = cg * 8 + 2 * e;
      const uint32_t s0 = (uint32_t)f1_channel(c0);
      const uint32_t s1 = (uint32_t)f1_channel(c0 + 1);
      const uint32_t dst0 = s0 * 256u + (((k_out >> 3) ^ ((s0 & 1u) << 2)) << 4) + (uint32_t)((k_out & 7) * 2);
      const uint32_t dst1 = s1 * 256u + (((k_out >> 3) ^ ((s1 & 1u) << 2)) << 4) + (uint32_t)((k_out & 7) * 2);
      const uint16_t lo = (uint16_t)(ww[e] & 0xffffu);
      const uint16_t hi = (uint16_t)(ww[e] >> 16);
      asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(sb + dst0), "h"(lo) : "memory");
      asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(sb + dst1), "h"(hi) : "memory");
    }
  }
  __syncthreads();

  const unsigned L = (unsigned)p.L;
  const size_t T = p.ntile * 16u;
  uint32_t wb[4];
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) wb[kb] = sb + f1_woff(g8, 4 * kb + q4);

  const float inv_kr = (p.keep_u8 != nullptr && p.kr_ptr != nullptr) ? (1.0f / __ldg(p.kr_ptr)) : 1.0f;
  for (size_t tile = (size_t)blockIdx.x * NW_ + warp; tile < p.ntile; tile += (size_t)gridDim.x * NW_) {
    const size_t t0 = tile * 16u;
    size_t drow[2];
    unsigned bcol_hh[2];
    bool rlive[2];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const size_t tk = t0 + g8 + 8 * hh;
      const unsigned arow = (unsigned)(tk / L);
      const unsigned bcol = (unsigned)(tk - (size_t)arow * L);
      bcol_hh[hh] = bcol;
      drow[hh] = p.transposed ? ((size_t)bcol * L + arow) : tk;
      rlive[hh] = (p.row_valid == nullptr) || (__ldg(p.row_valid + arow) != 0 && __ldg(p.row_valid + bcol) != 0);
    }

    uint32_t a[8][4];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        uint4 dv = rlive[hh] ? ldg128(p.dout + drow[hh] * 128 + 32 * kb + 8 * q4) : make_uint4(0u, 0u, 0u, 0u);
        if (rlive[hh] && p.keep_u8 != nullptr) {
          const uint2 kv = __ldg(reinterpret_cast<const uint2*>(p.keep_u8 + (size_t)bcol_hh[hh] * 128 + 32 * kb + 8 * q4));
          dv = apply_keep_u8_u4(dv, kv, inv_kr);
        }
        a[2 * kb][hh] = dv.x;     a[2 * kb][2 + hh] = dv.y;
        a[2 * kb + 1][hh] = dv.z; a[2 * kb + 1][2 + hh] = dv.w;
      }
    }

    float acc[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;

    uint4 bn = lds128_ro(wb[0]);
#pragma unroll
    for (int kb = 0; kb < 4; ++kb)
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        const uint4 bc = bn;
        if (kb * 16 + nt < 63) {
          bn = lds128_ro(wb[(kb * 16 + nt + 1) >> 4] + ((kb * 16 + nt + 1) & 15) * 8 * 256);
        }
        mma16816(acc[nt], a[2 * kb], bc.x, bc.y);
        mma16816(acc[nt], a[2 * kb + 1], bc.z, bc.w);
      }

    // Fused gate_bwd + delta! Each og (0..3) is EXACTLY one 32-ch attention head!
#pragma unroll
    for (int og = 0; og < 4; ++og) {
      float dl[2] = {0.f, 0.f};
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const size_t tok = t0 + g8 + 8 * hh;
        uint32_t d_o[4] = {0u, 0u, 0u, 0u}, d_g[4] = {0u, 0u, 0u, 0u};
        if (rlive[hh]) {
          const uint4 ou = ldg128(p.o + tok * 128 + 32 * og + 8 * q4);
          const uint4 gu = ldg128(p.g + tok * p.ldg + 32 * og + 8 * q4);
          const uint32_t ow[4] = {ou.x, ou.y, ou.z, ou.w};
          const uint32_t gw[4] = {gu.x, gu.y, gu.z, gu.w};
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float da0 = acc[4 * og + j][2 * hh];
            const float da1 = acc[4 * og + j][2 * hh + 1];
            const float o0 = bf16lo(ow[j]), o1 = bf16hi(ow[j]);
            const float s0 = sigmoid(bf16lo(gw[j])), s1 = sigmoid(bf16hi(gw[j]));
            d_o[j] = pack_bf16(da0 * s0, da1 * s1);
            d_g[j] = pack_bf16(da0 * o0 * (s0 * (1.f - s0)), da1 * o1 * (s1 * (1.f - s1)));
            dl[hh] = fmaf(o0, bf16lo(d_o[j]), fmaf(o1, bf16hi(d_o[j]), dl[hh]));
          }
        }
        stg128(p.dov + tok * 128 + 32 * og + 8 * q4, make_uint4(d_o[0], d_o[1], d_o[2], d_o[3]));
        stg128(p.dg + tok * p.lddg + 32 * og + 8 * q4, make_uint4(d_g[0], d_g[1], d_g[2], d_g[3]));
        if (p.delta != nullptr) {
          const float dsum = quad_sum(dl[hh]);
          if (q4 == 0) p.delta[(size_t)og * T + tok] = dsum;
        }
      }
    }
  }
}

// Fused b1_sm120_fused_kernel:
//   dxn = dqkvg @ w_plain + db @ wb -> LN_bwd -> (+ dout_res) -> dpair[mod_row]
// Double-buffers 128x64 tiles of w_plain^T (2 * 16 KB = 32 KB + 1.5 KB wb/gamma = 34 KB smem!).
// Eliminates dxn (210 MB HBM round-trip @ N=640), cublasGemmEx(dxn), and da_dxn_ws!
struct B1Sm120Params {
  const uint8_t* row_valid;
  const bf* dqkvg;       // [T, 512]
  const bf* wp_b1;       // [8, 128, 64] (from pack_af2_b1_kernel)
  const bf* db_bf16;     // [4, L, L] nullable
  const float* db_f32;   // [4, L, L] nullable
  const bf* wb;          // [4, 128]
  const bf* x;           // [T, 128] in module frame
  const float* stats;    // [T, 2]
  const bf* dout_res;    // [T, 128] in module frame (nullable)
  const float* gamma;    // [128]
  bf* dpair;             // [T, 128] in module frame
  size_t ntile;          // T / 16 (any L % 4 == 0)
  int L, transposed;
};

static constexpr int B1_SM120_TILE_BYTES = 128 * 128;  // 16 KB (128 rows x 64 bf16)
static constexpr int B1_SM120_SMEM = 2 * B1_SM120_TILE_BYTES + 4 * 128 * 2 + 128 * 4;  // 34,304 B

template <int NW_ = 8, bool DB_F32 = true>
__global__ void __launch_bounds__(NW_ * 32, 2) b1_sm120_fused_kernel(const B1Sm120Params p) {
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sb = smem_u32(smem_raw);
  bf* wbs = reinterpret_cast<bf*>(smem_raw + 2 * B1_SM120_TILE_BYTES);
  float* gs = reinterpret_cast<float*>(smem_raw + 2 * B1_SM120_TILE_BYTES + 4 * 128 * 2);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, q4 = lane & 3;

  for (int i = tid; i < 4 * 128 / 8; i += NW_ * 32) {
    reinterpret_cast<uint4*>(wbs)[i] = ldg128(p.wb + i * 8);
  }
  if (tid < 128) gs[tid] = p.gamma[tid];

  auto issue_b1 = [&](int blk, int buf) {
    if (blk < 8) {
      const uint32_t dst = sb + (uint32_t)buf * B1_SM120_TILE_BYTES;
      const bf* src = p.wp_b1 + (size_t)blk * 128 * 64;
      for (int i = tid; i < 128 * 8; i += NW_ * 32) {
        cp_async16(dst + b1_woff(i >> 3, i & 7), src + (size_t)(i >> 3) * 64 + (i & 7) * 8);
      }
    }
    cp_async_commit();
  };

  issue_b1(0, 0);
  cp_async_wait<0>();
  __syncthreads();

  const unsigned L = (unsigned)p.L;
  const size_t LL = (size_t)L * L;
  uint32_t wb[2];
#pragma unroll
  for (int kb = 0; kb < 2; ++kb) wb[kb] = b1_woff(g8, 4 * kb + q4);

  const size_t cta_base = (size_t)blockIdx.x * NW_ + warp;
  const bool valid_warp = (cta_base < p.ntile);

  const size_t t0 = valid_warp ? (cta_base * 16u) : 0u;
  size_t drow[2], tok_id[2];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const size_t tk = valid_warp ? (t0 + g8 + 8 * hh) : 0u;
    tok_id[hh] = tk;
    const unsigned arow = (unsigned)(tk / L);
    const unsigned bcol = (unsigned)(tk - (size_t)arow * L);
    drow[hh] = p.transposed ? ((size_t)bcol * L + arow) : tk;
  }

  float acc[16][4];
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;

  // All warps execute every __syncthreads() in lockstep; tail warps skip global I/O.
#pragma unroll 1
  for (int blk = 0; blk < 8; ++blk) {
    const int buf = blk & 1;
    if (blk > 0) {
      cp_async_wait<0>();
      __syncthreads();
    }
    issue_b1(blk + 1, buf ^ 1);
    const uint32_t wbase = sb + (uint32_t)buf * B1_SM120_TILE_BYTES;

    uint32_t a[4][4];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        const uint4 u = valid_warp
                            ? ldg128(p.dqkvg + tok_id[hh] * 512 + 64 * blk + 32 * kb + 8 * q4)
                            : make_uint4(0u, 0u, 0u, 0u);
        a[2 * kb][hh] = u.x;     a[2 * kb][2 + hh] = u.y;
        a[2 * kb + 1][hh] = u.z; a[2 * kb + 1][2 + hh] = u.w;
      }
    }
    uint4 bn = lds128_ro(wbase + wb[0]);
#pragma unroll
    for (int kb = 0; kb < 2; ++kb)
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        const uint4 bc = bn;
        if (kb * 16 + nt < 31) {
          bn = lds128_ro(wbase + wb[(kb * 16 + nt + 1) >> 4] + ((kb * 16 + nt + 1) & 15) * 8 * 128);
        }
        mma16816(acc[nt], a[2 * kb], bc.x, bc.y);
        mma16816(acc[nt], a[2 * kb + 1], bc.z, bc.w);
      }
    if (blk == 7) cp_async_wait<0>();
  }

  if (!valid_warp) return;

  // Fused db @ wb + LN_bwd + optional residual + optional transpose write!
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const size_t tk = tok_id[hh];
    const float2 st = *reinterpret_cast<const float2*>(p.stats + 2 * tk);
    const float mean = st.x, rstd = st.y;
    float dbh[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      dbh[h] = DB_F32 ? p.db_f32[(size_t)h * LL + tk] : __bfloat162float(p.db_bf16[(size_t)h * LL + tk]);
    }
    float dxh[4][8], xh[4][8];
    float s1 = 0.f, s2 = 0.f;
#pragma unroll
    for (int og = 0; og < 4; ++og) {
      const uint4 xv = ldg128(p.x + drow[hh] * 128 + 32 * og + 8 * q4);
      const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
      const float4 g0 = *reinterpret_cast<const float4*>(gs + 32 * og + 8 * q4);
      const float4 g1 = *reinterpret_cast<const float4*>(gs + 32 * og + 8 * q4 + 4);
      const float gm[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
      float d[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        d[2 * j] = acc[4 * og + j][2 * hh];
        d[2 * j + 1] = acc[4 * og + j][2 * hh + 1];
      }
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const uint4 wv = *reinterpret_cast<const uint4*>(wbs + h * 128 + 32 * og + 8 * q4);
        const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          d[2 * j] = fmaf(dbh[h], bf16lo(ww[j]), d[2 * j]);
          d[2 * j + 1] = fmaf(dbh[h], bf16hi(ww[j]), d[2 * j + 1]);
        }
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        xh[og][2 * j] = (bf16lo(xw[j]) - mean) * rstd;
        xh[og][2 * j + 1] = (bf16hi(xw[j]) - mean) * rstd;
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        dxh[og][e] = d[e] * gm[e];
        s1 += dxh[og][e];
        s2 = fmaf(dxh[og][e], xh[og][e], s2);
      }
    }
    const float m1 = quad_sum(s1) * (1.f / 128.f);
    const float m2 = quad_sum(s2) * (1.f / 128.f);
#pragma unroll
    for (int og = 0; og < 4; ++og) {
      uint32_t r[4];
      if (p.dout_res != nullptr) {
        const uint4 ou = ldg128(p.dout_res + drow[hh] * 128 + 32 * og + 8 * q4);
        const uint32_t ow[4] = {ou.x, ou.y, ou.z, ou.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          r[j] = add_bf16x2(ow[j], pack_bf16(
              rstd * (dxh[og][2 * j] - m1 - xh[og][2 * j] * m2),
              rstd * (dxh[og][2 * j + 1] - m1 - xh[og][2 * j + 1] * m2)));
        }
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          r[j] = pack_bf16(
              rstd * (dxh[og][2 * j] - m1 - xh[og][2 * j] * m2),
              rstd * (dxh[og][2 * j + 1] - m1 - xh[og][2 * j + 1] * m2));
        }
      }
      const bool live = !p.row_valid || (p.row_valid[tk / L] && p.row_valid[tk % L]);
      stg128(p.dpair + drow[hh] * 128 + 32 * og + 8 * q4,
             live ? make_uint4(r[0], r[1], r[2], r[3]) : make_uint4(0u, 0u, 0u, 0u));
    }
  }
}

}  // namespace tc2_a100
