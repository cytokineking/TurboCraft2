# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
"""Track T2 regression tests: CUDA kernel jax.vmap parallelism, HLO check, and zero cross-lane leakage."""
from __future__ import annotations

import math
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bindcraft import _accel_cuda, _pallas_cuda, _pallas_transition_cuda as pt, _pallas_trimul
from tests.conftest import cos_sim


def _hlo_while_count(compiled) -> int:
    return len(re.findall(r"\bwhile\(", compiled.as_text()))


@pytest.mark.parametrize("n_res,c_mid", [(16, 16), (19, 8)])
def test_pallas_trimul_vmap_zero_leak_and_t1_parity(n_res: int, c_mid: int) -> None:
    """Verify fused TriMul prologue (divisible + tail) matches T=1 and isolates slot-0 NaN under vmap."""
    use_interp = not _accel_cuda.is_cuda_backend()
    t_lanes = 4
    c2 = 2 * c_mid
    rng = np.random.default_rng(700 + n_res)
    pg = jnp.asarray(rng.standard_normal((t_lanes, 2 * c2, n_res, n_res)) * 0.25, jnp.bfloat16)
    bp = jnp.asarray(rng.standard_normal((c2,)) * 0.15, jnp.bfloat16)
    bg = jnp.asarray(rng.standard_normal((c2,)) * 0.15 + 0.5, jnp.bfloat16)
    mask_np = np.ones((t_lanes, n_res, n_res), np.float32)
    for slot in range(t_lanes):
        mask_np[slot, n_res - (slot + 1) :, :] = 0.0
    mk = jnp.asarray(mask_np, jnp.bfloat16)
    cot = jnp.asarray(rng.standard_normal((t_lanes, c2, n_res, n_res)) * 0.2, jnp.float32)

    def _single(pgi, mki, wi):
        y = _pallas_trimul.fused_trimul_gate_mask(pgi, bp, bg, mki, interpret=use_interp)
        return jnp.sum(y.astype(jnp.float32) * wi), y

    f_b = jax.jit(jax.vmap(jax.value_and_grad(_single, argnums=0, has_aux=True)))
    f_1 = jax.jit(jax.value_and_grad(_single, argnums=0, has_aux=True))
    comp_b = f_b.lower(pg, mk, cot).compile()
    if not use_interp:
        assert _hlo_while_count(comp_b) == 0
    (lb, yb), gb = comp_b(pg, mk, cot)
    for slot in range(t_lanes):
        (l1, y1), g1 = f_1(pg[slot], mk[slot], cot[slot])
        assert abs(float(lb[slot]) - float(l1)) <= 1e-4 * (1.0 + abs(float(l1)))
        assert cos_sim(yb[slot], y1) > 0.99999
        assert cos_sim(gb[slot], g1) > 0.99999

    pg_nan = pg.at[0].set(jnp.full_like(pg[0], jnp.nan))
    (ln, yn), gn = comp_b(pg_nan, mk, cot)
    assert not bool(jnp.isfinite(ln[0]))
    for slot in range(1, t_lanes):
        assert bool(jnp.isfinite(ln[slot]))
        assert np.array_equal(np.asarray(yn[slot], np.float32), np.asarray(yb[slot], np.float32))
        assert np.array_equal(np.asarray(gn[slot], np.float32), np.asarray(gb[slot], np.float32))


def test_pallas_layernorm_and_transition_vmap_zero_leak_and_t1_parity() -> None:
    """Verify Pallas BF16 LayerNorm and PairTransition match T=1 and isolate slot-0 NaN under vmap."""
    use_interp = not _accel_cuda.is_cuda_backend()
    t_lanes, m_rows, c_dim, h_dim = 4, 32, 64, 128
    rng = np.random.default_rng(911)
    x = jnp.asarray(rng.standard_normal((t_lanes, m_rows, c_dim)) * 0.4, jnp.bfloat16)
    scale = jnp.asarray(1.0 + rng.standard_normal((c_dim,)) * 0.1, jnp.float32)
    offset = jnp.asarray(rng.standard_normal((c_dim,)) * 0.05, jnp.float32)
    w1 = jnp.asarray(rng.standard_normal((c_dim, h_dim)) * (1.0 / math.sqrt(c_dim)), jnp.bfloat16)
    b1 = jnp.asarray(rng.standard_normal((h_dim,)) * 0.02, jnp.bfloat16)
    w2 = jnp.asarray(rng.standard_normal((h_dim, c_dim)) * (1.0 / math.sqrt(h_dim)), jnp.bfloat16)
    b2 = jnp.asarray(rng.standard_normal((c_dim,)) * 0.02, jnp.bfloat16)
    cot = jnp.asarray(rng.standard_normal((t_lanes, m_rows, c_dim)) * 0.25, jnp.float32)

    def _ln_s(xi, wi):
        y = _pallas_cuda.pallas_layernorm_bf16(xi, scale, offset, eps=1e-5, interpret=use_interp)
        return jnp.sum(y.astype(jnp.float32) * wi), y

    def _pt_s(xi, wi):
        y = pt.pallas_transition_bf16(xi, scale, offset, w1, b1, w2, b2, eps=1e-5, interpret=use_interp)
        return jnp.sum(y.astype(jnp.float32) * wi), y

    for name, fn in (("ln", _ln_s), ("pt", _pt_s)):
        fb = jax.jit(jax.vmap(jax.value_and_grad(fn, argnums=0, has_aux=True)))
        f1 = jax.jit(jax.value_and_grad(fn, argnums=0, has_aux=True))
        comp_b = fb.lower(x, cot).compile()
        if not use_interp:
            assert _hlo_while_count(comp_b) == 0
        (lb, yb), gb = comp_b(x, cot)
        for slot in range(t_lanes):
            (l1, y1), g1 = f1(x[slot], cot[slot])
            assert abs(float(lb[slot]) - float(l1)) <= 1e-3 * (1.0 + abs(float(l1)))
            assert cos_sim(yb[slot], y1) > 0.9999
            assert cos_sim(gb[slot], g1) > 0.9999
        x_nan = x.at[0].set(jnp.full_like(x[0], jnp.nan))
        (ln, yn), gn = comp_b(x_nan, cot)
        # pallas_transition_bf16 intentionally masks NaN > 0.0 -> False (y=b2) in forward,
        # while backward dx still propagates NaN from rstd/xhat.
        if name == "ln":
            assert not bool(jnp.isfinite(ln[0]))
        assert not bool(jnp.all(jnp.isfinite(gn[0])))
        for slot in range(1, t_lanes):
            assert bool(jnp.isfinite(ln[slot]))
            assert bool(jnp.all(jnp.isfinite(yn[slot])))
            assert bool(jnp.all(jnp.isfinite(gn[slot])))
            assert cos_sim(gn[slot], gb[slot]) > 0.99999


@pytest.mark.cuda
@pytest.mark.skipif(not _accel_cuda.is_cuda_backend(), reason="requires live NVIDIA CUDA GPU")
def test_cueq_tri_attn_vmap_parallel_hlo_parity_and_nan_isolation() -> None:
    """Verify cuEquivariance triangle_attention runs with zero HLO while-loops, T=1 parity, and NaN isolation."""
    if not _accel_cuda.cueq_tri_attn_available():
        pytest.skip("cuEquivariance CUDA triangle_attention unavailable")
    import cuequivariance_jax as cuex

    dev_key = _accel_cuda._active_cuda_device_key()
    pad_kv8 = bool(_accel_cuda._CUEQ_ACTIVE_PAD_KV8.get(dev_key, False))
    t_lanes, s_len, n_heads, d_head = 4, 64, 4, 32
    scale = float(d_head) ** (-0.5)
    rng = np.random.default_rng(2026)
    q = jnp.asarray(rng.standard_normal((t_lanes, s_len, n_heads, s_len, d_head)) * 0.2, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((t_lanes, s_len, n_heads, s_len, d_head)) * 0.2, jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((t_lanes, s_len, n_heads, s_len, d_head)) * 0.2, jnp.bfloat16)
    b = jnp.asarray(rng.standard_normal((t_lanes, 1, n_heads, s_len, s_len)) * 0.1, jnp.bfloat16)
    mask_np = np.ones((t_lanes, s_len, 1, 1, s_len), dtype=bool)
    for slot in range(t_lanes):
        cut = s_len - (slot + 1) * 4
        mask_np[slot, cut:, :, :, :] = False
        mask_np[slot, :, :, :, cut:] = False
    mask = jnp.asarray(mask_np)
    cot = jnp.asarray(rng.standard_normal((t_lanes, s_len, n_heads, s_len, d_head)) * 0.1, jnp.float32)

    def _single(qi, ki, vi, bi, mi, wi):
        o = _accel_cuda._cueq_triangle_attention_guarded(
            cuex, qi[None], ki[None], vi[None], bi[None], mi[None], scale=scale, pad_kv8=pad_kv8
        )[0]
        return jnp.sum(o.astype(jnp.float32) * wi), o

    fb = jax.jit(jax.vmap(jax.value_and_grad(_single, argnums=(0, 1, 2, 3), has_aux=True)))
    f1 = jax.jit(jax.value_and_grad(_single, argnums=(0, 1, 2, 3), has_aux=True))
    comp_b = fb.lower(q, k, v, b, mask, cot).compile()
    hlo_text = comp_b.as_text()
    assert _hlo_while_count(comp_b) == 0
    assert hlo_text.count('custom_call_target="triangle_attention_cuda_fwd"') == 1
    assert hlo_text.count('custom_call_target="triangle_attention_cuda_bwd"') == 1

    (lb, ob), gb = comp_b(q, k, v, b, mask, cot)
    for slot in range(t_lanes):
        (l1, o1), g1 = f1(q[slot], k[slot], v[slot], b[slot], mask[slot], cot[slot])
        assert abs(float(lb[slot]) - float(l1)) <= 1e-4 * (1.0 + abs(float(l1)))
        assert float(np.max(np.abs(np.asarray(ob[slot], np.float32) - np.asarray(o1, np.float32)))) == 0.0
        for gi_b, gi_1 in zip(gb, g1):
            assert cos_sim(gi_b[slot], gi_1) > 0.99999

    q_nan = q.at[0].set(jnp.full_like(q[0], jnp.nan))
    (ln, on), gn = comp_b(q_nan, k, v, b, mask, cot)
    assert not bool(jnp.isfinite(ln[0]))
    for slot in range(1, t_lanes):
        assert bool(jnp.isfinite(ln[slot]))
        assert bool(jnp.all(jnp.isfinite(on[slot])))
        assert all(bool(jnp.all(jnp.isfinite(g[slot]))) for g in gn)
        assert float(np.max(np.abs(np.asarray(on[slot], np.float32) - np.asarray(ob[slot], np.float32)))) == 0.0
