# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
"""Cloud TPU Pallas Mosaic TriangleAttention, LayerNorm, boolean hard-mask, and selective remat tests."""
from __future__ import annotations

import haiku as hk
import jax
import jax.numpy as jnp
import ml_collections
import numpy as np
import pytest

from bindcraft import _accel_tpu, _pallas_tpu, _pallas_tpu_ops
from bindcraft.af import accel
from bindcraft.af.alphafold.model import config as af_config, modules, prng
from tests.conftest import cos_sim


def _numpy_tri_attn_ref_bwd(q, k, v, tri_bias, seq_mask, do, scale):
    q64, k64, v64 = (np.asarray(x, np.float64) for x in (q, k, v))
    b64, do64 = np.asarray(tri_bias, np.float64), np.asarray(do, np.float64)
    m = np.asarray(seq_mask, bool)
    if m.ndim == 3:
        m = m[:, 0, :]
    has_valid = np.any(m, axis=-1)
    safe_m = np.where(has_valid[:, None], m, True)
    do64 = np.where(has_valid[:, None, None, None], do64, 0.0)
    logits = np.einsum("bhds,bhdt->bhst", q64, k64) * float(scale) + b64[None, :, :, :]
    logits = np.where(safe_m[:, None, None, :], logits, -1e9)
    exp = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    p = np.where(has_valid[:, None, None, None], exp / np.sum(exp, axis=-1, keepdims=True), 0.0)
    out = np.einsum("bhst,bhdt->bhds", p, v64)
    dv = np.einsum("bhds,bhst->bhdt", do64, p)
    dp = np.einsum("bhds,bhdt->bhst", do64, v64)
    delta = np.sum(do64 * out, axis=2, keepdims=True)
    ds = p * (dp - np.swapaxes(delta, 2, 3))
    return (
        out.astype(np.float32),
        (np.einsum("bhdt,bhst->bhds", k64, ds) * float(scale)).astype(np.float32),
        (np.einsum("bhds,bhst->bhdt", q64, ds) * float(scale)).astype(np.float32),
        dv.astype(np.float32),
        np.sum(ds, axis=0).astype(np.float32),
    )


def _clear_tri_caches():
    for fn_name in ("_make_all_h_1pass_op", "_make_per_head_1pass_op", "_make_tiled_3pass_op"):
        fn = getattr(_pallas_tpu, fn_name, None)
        if fn is not None and hasattr(fn, "cache_clear"):
            fn.cache_clear()


def _setup_interpret(monkeypatch) -> bool:
    on_tpu = jax.default_backend().lower() == "tpu"
    if not on_tpu:
        from jax.experimental import pallas as pl
        orig = pl.pallas_call
        monkeypatch.setattr(pl, "pallas_call", lambda *a, **kw: orig(*a, **{**kw, "interpret": True}))
        monkeypatch.setattr(_pallas_tpu, "_is_tpu", lambda: True)
    _clear_tri_caches()
    return on_tpu


def _mock_tpu(monkeypatch):
    monkeypatch.setattr(_accel_tpu, "is_tpu_backend", lambda: True)
    monkeypatch.setattr(_accel_tpu, "tpu_tri_attn_available", lambda *a, **kw: False)
    monkeypatch.setattr(_pallas_tpu_ops, "_is_tpu_backend", lambda: False)
    for k in ("BC2_FAST_KERNELS", "BC2_TPU_LN_IMPL", "BC2_TPU_LN_FAST_VARIANCE", "BC2_TPU_TRI_ATTN_IMPL", "BC2_TPU_ROLE_POLICY"):
        monkeypatch.delenv(k, raising=False)


def _clamped_fast_var_ln_ref(z, sc, of, eps: float = 1e-5):
    zf = z.astype(jnp.float32)
    m = jnp.mean(zf, axis=-1, keepdims=True)
    raw_v = jnp.mean(zf * zf, axis=-1, keepdims=True) - m * m
    return ((zf - m) * jax.lax.rsqrt(jnp.where(raw_v > 0.0, raw_v, 0.0) + eps) * sc + of).astype(jnp.bfloat16)


def test_extreme_neg2e9_and_two_key_extreme_offset_all_four_modes(monkeypatch):
    _setup_interpret(monkeypatch)
    b_dim, h_dim, d_dim, s_dim = 16, 4, 32, 160
    q = jnp.zeros((b_dim, h_dim, d_dim, s_dim), jnp.bfloat16)
    k = jnp.zeros((b_dim, h_dim, d_dim, s_dim), jnp.bfloat16)
    do = jnp.ones((b_dim, h_dim, d_dim, s_dim), jnp.bfloat16)
    sc = float(d_dim) ** (-0.5)

    # Single valid key with -2e9 valid logit, valid V=0, masked V=1 -> exact 0 output & zero masked grads
    v_np = np.ones((b_dim, h_dim, d_dim, s_dim), np.float32); v_np[:, :, :, 130] = 0.0
    sm_np = np.zeros((b_dim, s_dim), bool); sm_np[:, 130] = True
    tb_neg = jnp.full((h_dim, s_dim, s_dim), -2e9, jnp.float32)
    for impl in ("bchunk", "pallas_all_h", "pallas_per_head", "pallas_tiled"):
        o, vjp_fn = jax.vjp(lambda qq, kk, vv, bb: _pallas_tpu.tpu_triangle_attention_bhds(qq, kk, vv, bb, jnp.asarray(sm_np), scale=sc, impl=impl, block_size=128), q, k, jnp.asarray(v_np, jnp.bfloat16), tb_neg)
        dq, dk, dv, db = vjp_fn(do)
        assert float(jnp.max(jnp.abs(o.astype(jnp.float32)))) == 0.0
        assert all(bool(jnp.all(jnp.isfinite(g))) for g in (dq, dk, dv, db))
        dv_m = np.array(dv.astype(jnp.float32)); dv_m[:, :, :, 130] = 0.0
        db_m = np.array(db.astype(jnp.float32)); db_m[:, :, 130] = 0.0
        assert float(np.max(np.abs(dv_m))) == 0.0 and float(np.max(np.abs(db_m))) == 0.0

    # Two valid keys across tiles with -2e9 and +1e8 offsets -> exact dV=80, dBias=[-128, +128]
    v2 = np.ones((b_dim, h_dim, d_dim, s_dim), np.float32); v2[:, :, :, 1] = 0.0; v2[:, :, :, 130] = 1.0
    sm2 = np.zeros((b_dim, s_dim), bool); sm2[:, [1, 130]] = True
    for offset in (-2e9, 1e8):
        tb = jnp.full((h_dim, s_dim, s_dim), offset, jnp.float32)
        for impl in ("bchunk", "pallas_all_h", "pallas_per_head", "pallas_tiled"):
            o, vjp_fn = jax.vjp(lambda qq, kk, vv, bb: _pallas_tpu.tpu_triangle_attention_bhds(qq, kk, vv, bb, jnp.asarray(sm2), scale=sc, impl=impl, block_size=128), q, k, jnp.asarray(v2, jnp.bfloat16), tb)
            dq, dk, dv, db = vjp_fn(do)
            np.testing.assert_allclose(np.asarray(o.astype(jnp.float32)), 0.5, atol=1e-4)
            np.testing.assert_array_equal(np.asarray(dq.astype(jnp.float32)), 0.0)
            np.testing.assert_array_equal(np.asarray(dk.astype(jnp.float32)), 0.0)
            np.testing.assert_allclose(np.asarray(dv.astype(jnp.float32))[:, :, :, 1], 80.0, atol=1e-3)
            np.testing.assert_allclose(np.asarray(db.astype(jnp.float32))[:, :, 1], -128.0, atol=1e-3)
            np.testing.assert_allclose(np.asarray(db.astype(jnp.float32))[:, :, 130], 128.0, atol=1e-3)


def test_tiled_3pass_block256_and_bchunk_overflow_dead_row(monkeypatch):
    _setup_interpret(monkeypatch)
    rng = np.random.default_rng(777)
    b_dim, h_dim, d_dim, s_dim = 16, 2, 16, 384
    q, k, v = (rng.standard_normal((b_dim, h_dim, d_dim, s_dim)).astype(np.float32) for _ in range(3))
    tb = rng.standard_normal((h_dim, s_dim, s_dim)).astype(np.float32)
    do = rng.standard_normal((b_dim, h_dim, d_dim, s_dim)).astype(np.float32)
    sm = np.zeros((b_dim, s_dim), bool)
    sm[:6, :300] = True; sm[:6, 128:136] = False
    sm[6:8, 256:300] = True; sm[8:10, :100] = True; sm[10:12, :120] = True
    sc = float(d_dim) ** (-0.5)
    ro, rdq, rdk, rdv, rdb = _numpy_tri_attn_ref_bwd(q, k, v, tb, sm, do, sc)
    o, vjp_fn = jax.vjp(lambda qq, kk, vv, bb: _pallas_tpu.tpu_triangle_attention_bhds(qq, kk, vv, bb, jnp.asarray(sm), scale=sc, impl="pallas_tiled", block_size=256), jnp.asarray(q, jnp.bfloat16), jnp.asarray(k, jnp.bfloat16), jnp.asarray(v, jnp.bfloat16), jnp.asarray(tb, jnp.float32))
    dq, dk, dv, db = vjp_fn(jnp.asarray(do, jnp.bfloat16))
    assert float(np.max(np.abs(np.asarray(o.astype(jnp.float32))[12:]))) == 0.0
    assert float(np.max(np.abs(np.asarray(dq.astype(jnp.float32))[12:]))) == 0.0
    assert float(np.max(np.abs(np.asarray(o.astype(jnp.float32)) - ro))) <= 5e-2
    assert _pallas_tpu._grad_metrics_ok(np.asarray(dq, np.float32), rdq) and _pallas_tpu._grad_metrics_ok(np.asarray(db, np.float32), rdb)

    # Overflow dead-row counterexample (1e20 Q/K, 1e30 V) -> exact 0 out & finite grads
    qo = jnp.zeros((2, 2, 4, 4), jnp.float32).at[1].set(1e20)
    ko = jnp.zeros((2, 2, 4, 4), jnp.float32).at[1].set(1e20).at[0, :, :, 3].set(1e20)
    vo = jnp.ones((2, 2, 4, 4), jnp.float32).at[1].set(1e30).at[0, :, :, 3].set(1e30)
    smo = jnp.array([[[True, True, False, False]], [[False, False, False, False]]], jnp.float32)
    oo, vjpo = jax.vjp(lambda a, b, c, d: _pallas_tpu._bchunk_attention_bhds(a, b, c, d, smo, scale=0.5, block_b=2), qo, ko, vo, jnp.zeros((2, 4, 4)))
    dqo, dko, dvo, dbo = vjpo(jnp.ones((2, 2, 4, 4)))
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in (oo, dqo, dko, dvo, dbo))
    assert float(jnp.max(jnp.abs(oo[1]))) == 0.0 and float(jnp.max(jnp.abs(dbo[:, :, 2:]))) == 0.0


@pytest.mark.parametrize("impl", ["pallas_all_h", "pallas_per_head", "pallas_tiled"])
def test_tri_attn_constant_v_do_zero_sum_and_non_pow2_s192(monkeypatch, impl):
    on_tpu = _setup_interpret(monkeypatch)
    B, H, D, S = 2, 4, 32, 192
    bs = 128 if impl == "pallas_tiled" else None
    q = jnp.zeros((B, H, D, S), jnp.bfloat16)
    k = jnp.zeros((B, H, D, S), jnp.bfloat16).at[:, :, 0, 0].set(jnp.bfloat16(1.0))
    v = jnp.ones((B, H, D, S), jnp.bfloat16)
    tb = jnp.zeros((H, S, S), jnp.float32)
    sm = jnp.ones((B, S), jnp.float32)
    fn = jax.jit(jax.grad(lambda a, b, c, d: jnp.sum(_pallas_tpu.tpu_triangle_attention_bhds(a, b, c, d, sm, impl=impl, block_size=bs).astype(jnp.float32)), argnums=(0, 1, 2, 3))) if on_tpu else jax.grad(lambda a, b, c, d: jnp.sum(_pallas_tpu.tpu_triangle_attention_bhds(a, b, c, d, sm, impl=impl, block_size=bs).astype(jnp.float32)), argnums=(0, 1, 2, 3))
    try:
        dq, dk, dv, dtb = fn(q, k, v, tb)
    finally:
        _clear_tri_caches()
    assert float(jnp.max(jnp.abs(dtb))) < 1e-5 and float(jnp.max(jnp.abs(dq))) < 1e-4 and float(jnp.max(jnp.abs(dk))) < 1e-4 and float(jnp.max(jnp.abs(dv))) > 0.5


def test_pallas_ln_clamped_vjp_and_boolean_hard_mask(monkeypatch):
    _mock_tpu(monkeypatch)
    monkeypatch.setattr(_pallas_tpu_ops, "_PALLAS_INTERPRET_OVERRIDE", True)
    row = np.full((16, 64, 384), 210.0, np.float32); row[:, :, 0] = 209.0
    x, s, o = jnp.asarray(row, jnp.bfloat16), jnp.ones((384,), jnp.float32), jnp.zeros((384,), jnp.float32)
    cot_np = np.zeros((16, 64, 384), np.float32); cot_np[:, :, 0] = 1.0
    cot = jnp.asarray(cot_np, jnp.bfloat16)
    yr, vr = jax.vjp(lambda z, sc, of: _clamped_fast_var_ln_ref(z, sc, of), x, s, o)
    yp, vp = jax.vjp(lambda z, sc, of: _pallas_tpu_ops.pallas_layernorm_bf16(z, sc, of, interpret=True, use_fast_variance=True), x, s, o)
    assert np.allclose(np.asarray(yp, np.float32), np.asarray(yr, np.float32), rtol=1e-2, atol=1e-2)
    assert np.allclose(np.asarray(vp(cot)[0], np.float32), np.asarray(vr(cot)[0], np.float32), rtol=1e-2, atol=1e-2)
    assert float(vp(cot)[0][0, 0, 0]) > 300.0

    # Boolean hard mask preserved when dispatching to TPU triangle attention
    captured = {}
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    monkeypatch.setattr(_accel_tpu, "tpu_tri_attn_available", lambda *a, **kw: True)
    monkeypatch.setattr(_accel_tpu._pallas_tpu, "tpu_triangle_attention_bhds", lambda q, k, v, tb, mask, **kw: (captured.__setitem__("mask", np.asarray(mask)), jnp.zeros_like(q))[1])
    cfg = ml_collections.ConfigDict({"num_head": 4, "gating": True, "key_dim": 64, "value_dim": 64})
    gc = ml_collections.ConfigDict({"bfloat16": True, "bfloat16_output": False, "dropout_rate": 0.0, "use_remat": False, "subbatch_size": None, "zero_init": True, "deterministic": True, "fast_kernels": True, "attention_backend": "pallas", "attention_chunk_size": 256})
    bm = np.zeros((16, 1, 1, 16), bool); bm[:10, :, :, :12] = True
    t = hk.without_apply_rng(hk.transform(lambda inp, bi, nbi: modules.Attention(cfg, gc, output_dim=64, name="triangle_attention_starting_node")(inp, inp, bi, nbi)))
    with accel.fast_kernels_context(True):
        p = t.init(jax.random.PRNGKey(5), jnp.zeros((16, 16, 64), jnp.bfloat16), jnp.asarray(bm), jnp.zeros((4, 16, 16)))
        t.apply(p, jnp.zeros((16, 16, 64), jnp.bfloat16), jnp.asarray(bm), jnp.zeros((4, 16, 16)))
    assert captured["mask"].dtype == np.bool_ and np.array_equal(captured["mask"], bm[:, 0, 0, :])


def test_tpu_remat_policies_fwd_bwd_parity_and_vmap():
    def _build(model_name, policy_name, num_layers=2):
        cfg = af_config.model_config(model_name)
        gc = cfg.model.global_config
        gc.use_remat = gc.bfloat16 = gc.fast_kernels = gc.deterministic = True
        gc.subbatch_size, gc.attention_backend, gc.tpu_remat_policy = None, "pallas", policy_name
        evo_cfg = cfg.model.embeddings_and_evoformer.evoformer

        def _fn(msa, pair, mm, pm):
            it = modules.EvoformerIteration(evo_cfg, gc, is_extra_msa=False, name="evoformer_iteration")
            def _step(x):
                act, s = x
                s, sub = s.split()
                return (it(act, {"msa": mm, "pair": pm}, safe_key=sub, use_dropout=False), s)

            out, _ = modules._run_evoformer_layer_stack(num_layers, _step, ({"msa": msa, "pair": pair}, prng.SafeKey(jax.random.PRNGKey(0))), gc)
            return jnp.sum(out["pair"].astype(jnp.float32)) + jnp.sum(out["msa"].astype(jnp.float32))

        return hk.without_apply_rng(hk.transform(_fn))

    rng = np.random.default_rng(42)
    msa = jnp.asarray(rng.standard_normal((2, 16, 256)), jnp.bfloat16)
    pair = jnp.asarray(rng.standard_normal((16, 16, 128)), jnp.bfloat16)
    mm, pm = jnp.ones((2, 16), jnp.bfloat16), jnp.ones((16, 16), jnp.bfloat16)
    tr_ref = _build("model_1_multimer_v3", "block", 2)
    params = tr_ref.init(jax.random.PRNGKey(1), msa, pair, mm, pm)
    vr, (gmr, gpr) = jax.value_and_grad(lambda m, p: tr_ref.apply(params, m, p, mm, pm), argnums=(0, 1))(msa, pair)
    tr_sp = _build("model_1_multimer_v3", "save_pallas", 2)
    vs, (gms, gps) = jax.value_and_grad(lambda m, p: tr_sp.apply(params, m, p, mm, pm), argnums=(0, 1))(msa, pair)
    assert abs(float(vs) - float(vr)) < 1e-4
    np.testing.assert_allclose(np.asarray(gms, np.float32), np.asarray(gmr, np.float32), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(gps, np.float32), np.asarray(gpr, np.float32), atol=1e-5, rtol=1e-5)

    # Also verify batched vmap parity for save_pallas vs block remat
    msa_b = jnp.stack([msa, msa * jnp.bfloat16(0.5)], axis=0)
    pair_b = jnp.stack([pair, pair * jnp.bfloat16(0.5)], axis=0)
    v_vr, (g_vmr, g_vpr) = jax.value_and_grad(lambda mb, pb: jnp.sum(jax.vmap(lambda m, p: tr_ref.apply(params, m, p, mm, pm))(mb, pb)), argnums=(0, 1))(msa_b, pair_b)
    v_vs, (g_vms, g_vps) = jax.value_and_grad(lambda mb, pb: jnp.sum(jax.vmap(lambda m, p: tr_sp.apply(params, m, p, mm, pm))(mb, pb)), argnums=(0, 1))(msa_b, pair_b)
    assert abs(float(v_vs) - float(v_vr)) < 1e-4
    np.testing.assert_allclose(np.asarray(g_vms, np.float32), np.asarray(g_vmr, np.float32), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(g_vps, np.float32), np.asarray(g_vpr, np.float32), atol=1e-5, rtol=1e-5)


@pytest.mark.tpu
@pytest.mark.skipif(jax.default_backend().lower() != "tpu", reason="requires live Cloud TPU backend")
def test_live_tpu_tri_attn_and_mosaic_ln():
    rng = np.random.default_rng(123)
    for impl, b, h, d, s, rl in (("pallas_all_h", 96, 4, 32, 96, 70), ("pallas_tiled", 64, 4, 32, 179, 140), ("bchunk", 96, 4, 32, 96, 70)):
        q, k, v = (rng.standard_normal((b, h, d, s)).astype(np.float32) for _ in range(3))
        tb, do = rng.standard_normal((h, s, s)).astype(np.float32), rng.standard_normal((b, h, d, s)).astype(np.float32)
        sm = np.zeros((b, s), bool); sm[:rl, :rl] = True
        ro, rdq, _, _, rdb = _numpy_tri_attn_ref_bwd(q, k, v, tb, sm, do, float(d) ** (-0.5))
        o, dq, _, _, db = jax.jit(lambda q0, k0, v0, b0, m0, d0: (lambda res: (res[0],) + res[1](d0))(jax.vjp(lambda qq, kk, vv, bb: _pallas_tpu.tpu_triangle_attention_bhds(qq, kk, vv, bb, m0, scale=float(d) ** (-0.5), impl=impl), q0, k0, v0, b0)))(jnp.asarray(q, jnp.bfloat16), jnp.asarray(k, jnp.bfloat16), jnp.asarray(v, jnp.bfloat16), jnp.asarray(tb, jnp.bfloat16), jnp.asarray(sm), jnp.asarray(do, jnp.bfloat16))
        assert float(np.max(np.abs(np.asarray(o, np.float32) - ro))) <= 5e-2
        assert cos_sim(dq, rdq) > 0.995 and cos_sim(db, rdb) > 0.995
    assert _pallas_tpu_ops.tpu_layernorm_selftest_ok(use_fast_variance=False) is True
    assert _pallas_tpu_ops.tpu_layernorm_selftest_ok(use_fast_variance=True) is True
