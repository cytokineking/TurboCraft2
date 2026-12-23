# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
"""CUDA kernel numerical parity, BF16 weight residency, selective remat, SM90 TriAttn, and kv_perm tests."""
from __future__ import annotations

import copy
import functools
import math

import haiku as hk
import jax
import jax.numpy as jnp
import ml_collections
import numpy as np
import pytest

from bindcraft import _accel_cuda, _apple, _pallas_cuda, _pallas_transition_cuda as pt, _pallas_trimul
from bindcraft.af import accel
from bindcraft.af.alphafold.model import common_modules, config as af_config, data as af_data, modules, prng, remat_policy, utils as af_utils
from bindcraft.model_weights import alphafold_parameter_file, alphafold_parameters
from tests.conftest import assert_zero_cross_lane_leakage, cos_sim

EXPECTED_PER_MODEL_SAVED_BYTES = 180_774_912


def _make_pt_inputs(m: int, c: int, h: int, seed: int = 0, *, ln_dtype=jnp.float32):
    rng = np.random.default_rng(seed)
    return (
        jnp.asarray(rng.standard_normal((m, c)) * 0.5, jnp.bfloat16),
        jnp.asarray(1.0 + rng.standard_normal((c,)) * 0.1, ln_dtype),
        jnp.asarray(rng.standard_normal((c,)) * 0.05, ln_dtype),
        jnp.asarray(rng.standard_normal((c, h)) * (1.0 / math.sqrt(c)), jnp.bfloat16),
        jnp.asarray(rng.standard_normal((h,)) * 0.05, jnp.bfloat16),
        jnp.asarray(rng.standard_normal((h, c)) * (1.0 / math.sqrt(h)), jnp.bfloat16),
        jnp.asarray(rng.standard_normal((c,)) * 0.05, jnp.bfloat16),
        jnp.asarray(rng.standard_normal((m, c)) * 0.5, jnp.float32),
    )


def _mock_cuda(monkeypatch, *, cc=(9, 0), vram_gib=70.19):
    monkeypatch.setattr(_apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(_accel_cuda, "is_cuda_backend", lambda: True)
    monkeypatch.setattr(_accel_cuda, "cuda_compute_capability", lambda: cc)
    monkeypatch.setattr(_accel_cuda, "effective_cuda_vram_gib", lambda: vram_gib)


def _stock_ln_ref(x, scale, offset, eps=1e-5):
    xf = x.astype(jnp.float32)
    y = (xf - jnp.mean(xf, axis=-1, keepdims=True)) * jax.lax.rsqrt(jnp.var(xf, axis=-1, keepdims=True) + np.float32(eps))
    bcast = (1,) * (x.ndim - 1) + (int(x.shape[-1]),)
    if scale is not None:
        y = y * scale.astype(jnp.float32).reshape(bcast)
    if offset is not None:
        y = y + offset.astype(jnp.float32).reshape(bcast)
    return y.astype(jnp.bfloat16)


def _ref_trimul_gate_mask_fp32(pg_t, b_p, b_g, mask):
    p, g = jnp.split(pg_t, 2, axis=0)
    b_shape = (-1,) + (1,) * (pg_t.ndim - 1)
    return ((p.astype(jnp.float32) + b_p.reshape(b_shape).astype(jnp.float32)) * jax.nn.sigmoid(g.astype(jnp.float32) + b_g.reshape(b_shape).astype(jnp.float32)) * mask.reshape((1, *pg_t.shape[1:])).astype(jnp.float32)).astype(jnp.bfloat16)


def test_evoformer_forward_bit_exact_with_bf16_resident_weights():
    cfg = ml_collections.ConfigDict({
        "msa_row_attention_with_pair_bias": {"dropout_rate": 0.0, "gating": True, "num_head": 2, "orientation": "per_row", "shared_dropout": True},
        "msa_column_attention": {"dropout_rate": 0.0, "gating": True, "num_head": 2, "orientation": "per_column", "shared_dropout": True},
        "msa_transition": {"dropout_rate": 0.0, "num_intermediate_factor": 2, "orientation": "per_row", "shared_dropout": True},
        "outer_product_mean": {"first": True, "chunk_size": 16, "dropout_rate": 0.0, "num_outer_channel": 4, "orientation": "per_row", "shared_dropout": True},
        "triangle_attention_starting_node": {"dropout_rate": 0.0, "gating": True, "num_head": 2, "orientation": "per_row", "shared_dropout": True},
        "triangle_attention_ending_node": {"dropout_rate": 0.0, "gating": True, "num_head": 2, "orientation": "per_column", "shared_dropout": True},
        "triangle_multiplication_outgoing": {"dropout_rate": 0.0, "equation": "ikc,jkc->ijc", "num_intermediate_channel": 8, "orientation": "per_row", "shared_dropout": True, "fuse_projection_weights": True},
        "triangle_multiplication_incoming": {"dropout_rate": 0.0, "equation": "kjc,kic->ijc", "num_intermediate_channel": 8, "orientation": "per_row", "shared_dropout": True, "fuse_projection_weights": True},
        "pair_transition": {"dropout_rate": 0.0, "num_intermediate_factor": 2, "orientation": "per_row", "shared_dropout": True},
    })
    gc = ml_collections.ConfigDict({"bfloat16": True, "bfloat16_output": False, "subbatch_size": None, "use_remat": False, "zero_init": False, "fast_kernels": False})

    def _run_evo(activations, masks):
        with hk.experimental.name_scope("alphafold/alphafold_iteration/evoformer"):
            with af_utils.bfloat16_context():
                return modules.EvoformerIteration(cfg, gc, is_extra_msa=False, name="evoformer_iteration")(activations, masks, use_dropout=jnp.array(False))

    tr = hk.transform(_run_evo)
    rng = np.random.default_rng(7)
    acts = {"msa": jnp.asarray(rng.standard_normal((3, 5, 8)) * 0.2, jnp.bfloat16), "pair": jnp.asarray(rng.standard_normal((5, 5, 8)) * 0.2, jnp.bfloat16)}
    masks = {"msa": jnp.ones((3, 5), jnp.bfloat16), "pair": jnp.ones((5, 5), jnp.bfloat16)}
    fp32_params = tr.init(jax.random.PRNGKey(0), acts, masks)
    bf16_params, saved = af_utils.convert_evoformer_weights_to_bfloat16({s: dict(m) for s, m in fp32_params.items()})
    assert saved > 0
    out_fp32, out_bf16 = tr.apply(fp32_params, jax.random.PRNGKey(1), acts, masks), tr.apply(bf16_params, jax.random.PRNGKey(1), acts, masks)
    for k in ("msa", "pair"):
        assert np.array_equal(np.asarray(out_fp32[k].view(jnp.uint16)), np.asarray(out_bf16[k].view(jnp.uint16)))


def test_real_cached_af2_weights_if_present():
    params_dir = alphafold_parameters(download=False)
    if not params_dir or alphafold_parameter_file(params_dir, "model_1_multimer_v3") is None:
        pytest.skip("model_1_multimer_v3 not present in local AF2 cache")
    fp32 = af_data.get_model_haiku_params("model_1_multimer_v3", params_dir, fuse=True, bf16_residency=False)
    bf16 = af_data.get_model_haiku_params("model_1_multimer_v3", params_dir, fuse=True, bf16_residency=True)
    saved = 0
    for s in fp32:
        for n in fp32[s]:
            if af_utils.is_bf16_resident_param(s, n, fp32[s][n]):
                assert bf16[s][n].dtype == jnp.bfloat16
                saved += int(fp32[s][n].nbytes) - int(bf16[s][n].nbytes)
            else:
                assert bf16[s][n].dtype == fp32[s][n].dtype
    assert saved == EXPECTED_PER_MODEL_SAVED_BYTES


def test_pair_transition_bf16_boundary_mask_and_parity():
    m, c, h = 32, 64, 64
    x_np = np.full((m, c), -1.0, dtype=np.float32)
    x_np[:, : c // 2] = 1.0
    w1_np = np.zeros((c, h), dtype=np.float32)
    w1_np[0, 0] = w1_np[32, 0] = 1.0
    w1_np[0, 2] = np.float32(2.0 ** -126)
    w1_np[0, 3] = np.float32(-(2.0 ** -126))
    w1_np[0, 4] = 1.0
    w1_np[32, 4] = np.float32(1.0 - 2.0 ** -8)
    w1_np[0, 5] = np.float32(1.0 - 2.0 ** -8)
    w1_np[32, 5] = w1_np[0, 6] = 1.0
    x, s, o = jnp.asarray(x_np, jnp.bfloat16), jnp.ones((c,), jnp.float32), jnp.zeros((c,), jnp.float32)
    w1 = jnp.asarray(w1_np, jnp.bfloat16)
    b1 = jnp.zeros((h,), jnp.bfloat16).at[1].set(jnp.bfloat16(-0.0)).at[7].set(jnp.bfloat16(float("nan")))
    w2, b2 = jnp.ones((h, c), jnp.bfloat16), jnp.zeros((c,), jnp.bfloat16)
    use_interp = not _accel_cuda.is_cuda_backend()
    cfg = pt.TransitionKernelConfig(block_m=32, block_h=64, num_warps=4, num_stages=2, masked=False)
    y_k, mask_u32 = pt._pallas_transition_fwd_impl(x, s, o, w1, b1, w2, b2, eps=1e-5, save_mask=True, cfg=cfg, interpret=use_interp)
    y_ref, mask_ref = pt.reference_pair_transition_bf16(x, s, o, w1, b1, w2, b2, eps=1e-5)
    assert np.array_equal(np.asarray(mask_u32), np.asarray(mask_ref))
    assert list(np.asarray(pt.unpack_relu_mask_lsb(mask_u32, h), bool)[0, :8]) == [False, False, True, False, True, False, True, False]
    assert bool(jnp.all(jnp.isfinite(y_k))) and np.allclose(np.asarray(y_k, np.float32), np.asarray(y_ref, np.float32), atol=1e-3)

    grads = jax.grad(lambda a, sc, of, _w1, _b1, _w2, _b2: jnp.sum(pt.pallas_transition_bf16(a, sc, of, _w1, _b1, _w2, _b2, interpret=use_interp).astype(jnp.float32)), argnums=tuple(range(7)))(x, s, o, w1, b1, w2, b2)
    db1 = np.asarray(grads[4], np.float32)
    assert all(db1[col] == 0.0 for col in (0, 1, 3, 5, 7))
    assert all(db1[col] != 0.0 for col in (2, 4, 6))

    x2, s2, o2, w1_2, b1_2, w2_2, b2_2, cot = _make_pt_inputs(32, 64, 128, seed=101)
    (_, yg), gg = jax.value_and_grad(lambda *a: (jnp.sum(pt.pallas_transition_bf16(*a, interpret=use_interp).astype(jnp.float32) * cot), pt.pallas_transition_bf16(*a, interpret=use_interp)), argnums=tuple(range(7)), has_aux=True)(x2, s2, o2, w1_2, b1_2, w2_2, b2_2)
    (_, yr), gr = jax.value_and_grad(lambda *a: (jnp.sum(pt.reference_pair_transition_bf16(*a)[0].astype(jnp.float32) * cot), pt.reference_pair_transition_bf16(*a)[0]), argnums=tuple(range(7)), has_aux=True)(x2, s2, o2, w1_2, b1_2, w2_2, b2_2)
    assert cos_sim(yg, yr) > 0.9999
    for a, b in zip(gg, gr):
        assert cos_sim(a, b) > 0.999


@pytest.mark.parametrize("shape", [(32, 64), (17, 128), (3, 7, 256)])
@pytest.mark.parametrize("create_scale,create_offset", [(True, True), (False, False)])
def test_pallas_layernorm_parity_and_constant_rows(monkeypatch, shape, create_scale, create_offset):
    _mock_cuda(monkeypatch)
    monkeypatch.setenv("BC2_CUDA_LN_IMPL", "pallas")
    c = shape[-1]
    rng = np.random.default_rng(1000 + c + len(shape) * 13)
    x_j = jnp.asarray(rng.standard_normal(shape) * 1.5 + 0.3, jnp.bfloat16)
    cot_j = jnp.asarray(rng.standard_normal(shape) * 0.5, jnp.float32)
    t = hk.without_apply_rng(hk.transform(lambda inp: common_modules.LayerNorm(axis=[-1], create_scale=create_scale, create_offset=create_offset, eps=1e-5, name="ln")(inp)))
    with accel.fast_kernels_context(False):
        params = t.init(jax.random.PRNGKey(0), x_j)
    if create_scale:
        params["ln"]["scale"] = jnp.asarray(rng.standard_normal((c,)) * 0.7 + 1.0, jnp.float32)
    if create_offset:
        params["ln"]["offset"] = jnp.asarray(rng.standard_normal((c,)) * 0.4, jnp.float32)

    def _run(fk):
        def _l(inp, p):
            with accel.fast_kernels_context(fk):
                y = t.apply(p, inp)
            return jnp.sum(y.astype(jnp.float32) * cot_j), y
        return jax.jit(jax.value_and_grad(_l, argnums=(0, 1), has_aux=True))(x_j, params)

    (_, yr), (gxr, gpr) = _run(False)
    (_, yf), (gxf, gpf) = _run(True)
    assert cos_sim(yf, yr) > 0.9999 and cos_sim(gxf, gxr) > 0.9999
    if create_scale:
        assert cos_sim(gpf["ln"]["scale"], gpr["ln"]["scale"]) > 0.99999

    if shape == (32, 64):
        rows = np.concatenate([np.full((4, 64), 1e4, np.float32) + 1e-3 * rng.standard_normal((4, 64)), np.zeros((3, 64), np.float32), np.full((2, 64), -1e4, np.float32)])
        xj, sc, of = jnp.asarray(rows, jnp.bfloat16), jnp.ones((64,), jnp.float32), jnp.asarray(rng.standard_normal((64,)) * 0.3, jnp.float32)
        yp = _pallas_cuda.pallas_layernorm_bf16(xj, sc, of, eps=1e-5, interpret=True)
        yr2 = _stock_ln_ref(xj, sc, of, eps=1e-5)
        assert bool(jnp.all(jnp.isfinite(yp))) and cos_sim(yp, yr2) > 0.9999


@pytest.mark.parametrize("n,c_mid,use_2d", [(16, 16, False), (19, 8, True)])
def test_pallas_trimul_interpret_parity_vmap_and_bool_mask(n, c_mid, use_2d):
    rng = np.random.default_rng(500 + n + c_mid)
    c2 = 2 * c_mid
    spatial = (n * n,) if use_2d else (n, n)
    pg = jnp.asarray(rng.standard_normal((2 * c2, *spatial)) * 0.35, jnp.bfloat16)
    bp, bg = jnp.asarray(rng.standard_normal((c2,)) * 0.25, jnp.bfloat16), jnp.asarray(rng.standard_normal((c2,)) * 0.25 + 0.5, jnp.bfloat16)
    mask_np = np.ones((n, n), np.float32)
    mask_np[n - 3 :, :] = mask_np[:, n - 2 :] = 0.0
    mk = jnp.asarray(mask_np.reshape(spatial), jnp.bfloat16)
    cot = jnp.asarray(rng.standard_normal((c2, *spatial)) * 0.3, jnp.float32)
    op = lambda a, b, g, m: _pallas_trimul.fused_trimul_gate_mask(a, b, g, m, interpret=True)

    (_, yp), gp = jax.jit(jax.value_and_grad(lambda a, b, g, m: (jnp.sum(op(a, b, g, m).astype(jnp.float32) * cot), op(a, b, g, m)), argnums=(0, 1, 2, 3), has_aux=True))(pg, bp, bg, mk)
    (_, yr), gr = jax.jit(jax.value_and_grad(lambda a, b, g, m: (jnp.sum(_ref_trimul_gate_mask_fp32(a, b, g, m).astype(jnp.float32) * cot), _ref_trimul_gate_mask_fp32(a, b, g, m)), argnums=(0, 1, 2, 3), has_aux=True))(pg, bp, bg, mk)
    assert float(jnp.max(jnp.abs(yp.astype(jnp.float32) - yr.astype(jnp.float32)))) == 0.0
    assert float(jnp.max(jnp.abs(gp[0].astype(jnp.float32) - gr[0].astype(jnp.float32)))) == 0.0
    assert cos_sim(gp[1], gr[1]) > 0.9999 and cos_sim(gp[2], gr[2]) > 0.9999
    gb = jax.jit(jax.grad(lambda a, b, g: jnp.sum(op(a, b, g, mk > 0).astype(jnp.float32) * cot), argnums=(0, 1, 2)))(pg, bp, bg)
    assert float(jnp.max(jnp.abs(gb[0].astype(jnp.float32) - gp[0].astype(jnp.float32)))) == 0.0


@pytest.mark.parametrize("d_head", [32, 16])
def test_guarded_sm90_fwd_bwd_parity_and_dead_row_isolation(d_head):
    rng = np.random.default_rng(100 + d_head)
    bsz, s_len, n_heads, n_valid = 6, 24, 4, 4
    scale = float(d_head) ** (-0.5)
    q = jnp.asarray(rng.standard_normal((bsz, s_len, n_heads, d_head)) * 0.25, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((bsz, s_len, n_heads, d_head)) * 0.25, jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((bsz, s_len, n_heads, d_head)) * 0.25, jnp.bfloat16)
    b = jnp.asarray(rng.standard_normal((1, n_heads, s_len, s_len)) * 0.15, jnp.bfloat16)
    mask_np = np.zeros((bsz, s_len), bool)
    mask_np[0, :], mask_np[1, : s_len - 5], mask_np[2, : s_len - 9], mask_np[3, :1] = True, True, True, True
    mask_j = jnp.asarray(mask_np)
    w_np = rng.standard_normal((bsz, s_len, n_heads, d_head)).astype(np.float32) * 0.5
    w_live = jnp.asarray(np.where(np.arange(bsz)[:, None, None, None] < n_valid, w_np, 0.0), jnp.float32)

    def _loss(qq, kk, vv, bb, cot):
        out = _accel_cuda._cudnn_sm90_triangle_attention_guarded(qq, kk, vv, bb, mask_j, scale=scale, implementation="xla")
        return jnp.sum(out.astype(jnp.float32) * cot), out

    (lv, out), (dq, dk, dv, db) = jax.jit(jax.value_and_grad(_loss, argnums=(0, 1, 2, 3), has_aux=True))(q, k, v, b, jnp.asarray(w_np))
    (_, _), (dql, dkl, dvl, dbl) = jax.jit(jax.value_and_grad(_loss, argnums=(0, 1, 2, 3), has_aux=True))(q, k, v, b, w_live)
    assert all(float(np.max(np.abs(np.asarray(x[n_valid:], np.float32)))) == 0.0 for x in (out, dq, dk, dv))
    assert all(float(np.max(np.abs(np.asarray(a - c, np.float32)))) == 0.0 for a, c in ((db, dbl), (dq, dql), (dk, dkl), (dv, dvl)))
    ref_y, ref_o, (rq, rk, rv, rb) = _accel_cuda._numpy_tri_attn_ref(
        np.transpose(np.asarray(q, np.float32), (0, 2, 1, 3)),
        np.transpose(np.asarray(k, np.float32), (0, 2, 1, 3)),
        np.transpose(np.asarray(v, np.float32), (0, 2, 1, 3)),
        np.asarray(b, np.float32), mask_np[:, None, None, :], scale=scale, w_loss=np.transpose(w_np, (0, 2, 1, 3)),
    )
    assert abs(float(lv) - ref_y) <= max(2e-2, 5e-2 * abs(ref_y))
    assert cos_sim(np.transpose(np.asarray(out, np.float32), (0, 2, 1, 3)), ref_o) > 0.999
    assert cos_sim(np.transpose(np.asarray(dq, np.float32), (0, 2, 1, 3)), rq) > 0.998
    assert cos_sim(np.asarray(db, np.float32), rb) > 0.998


def test_kv_perm_3part_vmap_zero_leak_isolation(monkeypatch):
    _mock_cuda(monkeypatch, cc=(9, 0), vram_gib=70.19)
    monkeypatch.setenv("BC2_CUDA_SM90_CUDNN_TRI_ATTN", "1")
    _accel_cuda._make_sm90_cudnn_tri_attn_op.cache_clear()
    t_lanes, bsz, s_len, n_heads, d_head = 3, 4, 16, 4, 16
    scale = float(d_head) ** (-0.5)
    rng = np.random.default_rng(2027)
    q = jnp.asarray(rng.standard_normal((t_lanes, bsz, s_len, n_heads, d_head)) * 0.25, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((t_lanes, bsz, s_len, n_heads, d_head)) * 0.25, jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((t_lanes, bsz, s_len, n_heads, d_head)) * 0.25, jnp.bfloat16)
    b = jnp.asarray(rng.standard_normal((t_lanes, 1, n_heads, s_len, s_len)) * 0.15, jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((t_lanes, bsz, s_len, n_heads, d_head)) * 0.4, jnp.float32)
    m_lanes = np.zeros((t_lanes, s_len), bool)
    m_lanes[0] = np.array([1] * 4 + [0] * 3 + [1] * 7 + [0] * 2, bool)
    m_lanes[1] = np.array([0] * 2 + [1] * 6 + [0] * 4 + [1] * 4, bool)
    perms = jnp.asarray(np.stack([_accel_cuda.analyze_prefix_or_kv_perm(m_lanes[0])[2], _accel_cuda.analyze_prefix_or_kv_perm(m_lanes[1])[2], np.arange(s_len, dtype=np.int32)]), jnp.int32)
    masks = jnp.asarray((m_lanes[:, :, None] & m_lanes[:, None, :])[:, :bsz, :])

    def _lane(qi, ki, vi, bi, mi, pi):
        return _accel_cuda._cudnn_sm90_triangle_attention_guarded(
            qi, jnp.take(ki, pi, axis=1, unique_indices=True), jnp.take(vi, pi, axis=1, unique_indices=True),
            jnp.take(bi, pi, axis=-1, unique_indices=True), jnp.take(mi, pi, axis=1), scale=scale, implementation="xla",
        )

    def _bfwd(inp):
        return jax.vmap(_lane)(*inp[:6])

    def _bgrad(inp):
        out = _bfwd(inp)
        qq, kk, vv, bb, mm, pp, ww = inp
        gs = jax.grad(lambda q_, k_, v_, b_: jnp.sum(_bfwd((q_, k_, v_, b_, mm, pp, ww)).astype(jnp.float32) * ww), argnums=(0, 1, 2, 3))(qq, kk, vv, bb)
        return out, (*gs, jnp.zeros_like(mm, jnp.float32), jnp.zeros_like(pp, jnp.float32), jnp.zeros_like(ww))

    res = assert_zero_cross_lane_leakage(_bgrad, (q, k, v, b, masks, perms, w), batched_fwd_fn=_bfwd)
    assert res["other_lane_ct"] == 0.0
    out, (dq, dk, dv, db, _, _, _) = _bgrad((q, k, v, b, masks, perms, w))
    assert all(float(np.max(np.abs(np.asarray(x[2], np.float32)))) == 0.0 for x in (out, dq, dk, dv, db))
    # Verify lane-0 kv_perm compacted output & gradients match uncompacted FP64 reference on gapped mask.
    _, ref_o0, (rq0, _, _, rb0) = _accel_cuda._numpy_tri_attn_ref(
        np.transpose(np.asarray(q[0], np.float32), (0, 2, 1, 3)),
        np.transpose(np.asarray(k[0], np.float32), (0, 2, 1, 3)),
        np.transpose(np.asarray(v[0], np.float32), (0, 2, 1, 3)),
        np.asarray(b[0], np.float32), np.asarray(masks[0], bool)[:, None, None, :], scale=scale,
        w_loss=np.transpose(np.asarray(w[0], np.float32), (0, 2, 1, 3)),
    )
    assert cos_sim(np.transpose(np.asarray(out[0], np.float32), (0, 2, 1, 3)), ref_o0) > 0.999
    assert cos_sim(np.transpose(np.asarray(dq[0], np.float32), (0, 2, 1, 3)), rq0) > 0.998
    assert cos_sim(np.asarray(db[0], np.float32), rb0) > 0.998


@pytest.mark.parametrize("multimer", [False, True])
def test_selective_remat_forward_and_gradient_parity_all_modes(multimer):
    cfg = copy.deepcopy(af_config.model_config("model_1_multimer_v3" if multimer else "model_1_ptm"))
    gc = cfg.model.global_config
    gc.use_remat, gc.fast_kernels, gc.bfloat16, gc.bfloat16_output, gc.subbatch_size, gc.zero_init, gc.use_dgram, gc.validation_mode = True, True, False, False, None, False, False, False
    ec = cfg.model.embeddings_and_evoformer
    ec.evoformer_num_block, ec.extra_msa_stack_num_block, ec.msa_channel, ec.pair_channel, ec.seq_channel, ec.extra_msa_channel = 6, 2, 16, 16, 16, 12
    ec.template.enabled = ec.recycle_features = False
    evo = ec.evoformer
    evo.msa_row_attention_with_pair_bias.num_head = evo.msa_column_attention.num_head = evo.triangle_attention_starting_node.num_head = evo.triangle_attention_ending_node.num_head = 2
    evo.msa_transition.num_intermediate_factor = evo.pair_transition.num_intermediate_factor = 2
    evo.outer_product_mean.num_outer_channel = 8
    evo.triangle_multiplication_outgoing.num_intermediate_channel = evo.triangle_multiplication_incoming.num_intermediate_channel = 16

    def _build(mode, tail=None):
        def _fwd(msa, pair, mm, pm, use_dropout=False):
            it = modules.EvoformerIteration(ec.evoformer, gc, is_extra_msa=False, name="evoformer_iteration")
            sk = prng.SafeKey(jax.random.PRNGKey(123))

            def _step(x):
                act, s = x
                s, sub = s.split()
                return (it(activations=act, masks={"msa": mm, "pair": pm}, safe_key=sub, use_dropout=use_dropout), s)

            mo, zo, _ = remat_policy.run_evoformer_stack(_step, ec.evoformer_num_block, msa, pair, sk, global_config=gc, mode_override=mode, tail_blocks_override=tail)
            return mo, zo
        return hk.transform(_fwd)

    rng = np.random.default_rng(19 if not multimer else 23)
    msa, pair = jnp.asarray(rng.standard_normal((3, 8, 16)), jnp.float32), jnp.asarray(rng.standard_normal((8, 8, 16)), jnp.float32)
    mm, pm = jnp.ones((3, 8), jnp.float32), jnp.ones((8, 8), jnp.float32)
    wm, wp = jnp.asarray(rng.standard_normal(msa.shape), jnp.float32), jnp.asarray(rng.standard_normal(pair.shape), jnp.float32)
    ref = _build("full")
    params = ref.init(jax.random.PRNGKey(0), msa, pair, mm, pm)
    key = jax.random.PRNGKey(99)

    def _loss(r, p, m, z):
        mo, zo = r.apply(p, key, m, z, mm, pm, use_dropout=True)
        return jnp.mean(mo * wm) + jnp.mean(zo * wp), (mo, zo)

    (_, (mr, zr)), (gpr, gmr, gzr) = jax.value_and_grad(functools.partial(_loss, ref), argnums=(0, 1, 2), has_aux=True)(params, msa, pair)
    tol = 2.5e-4 if jax.devices()[0].platform == "gpu" else 1e-5
    for mode, tail in (("save_cueq_attn", 6), ("split", 3), ("submod", 3), ("nested_submod", None)):
        (_, (mo, zo)), (gp, gm, gz) = jax.value_and_grad(functools.partial(_loss, _build(mode, tail)), argnums=(0, 1, 2), has_aux=True)(params, msa, pair)
        assert float(jnp.max(jnp.abs(mo - mr))) < tol and float(jnp.max(jnp.abs(zo - zr))) < tol
        assert float(jnp.max(jnp.abs(gm - gmr))) < tol and float(jnp.max(jnp.abs(gz - gzr))) < tol
        for a, b in zip(jax.tree_util.tree_leaves(gp), jax.tree_util.tree_leaves(gpr)):
            assert float(jnp.max(jnp.abs(a - b))) < tol


@pytest.mark.cuda
@pytest.mark.skipif(not _accel_cuda.is_cuda_backend(), reason="requires live NVIDIA CUDA GPU")
def test_cuda_live_pt_and_trimul_selftest_and_vmap():
    assert pt.cuda_fused_transition_selftest_ok() is True
    _pallas_trimul.clear_selftest_cache()
    assert _pallas_trimul.pallas_trimul_selftest_ok() is True
    x, s, o, w1, b1, w2, b2, _ = _make_pt_inputs(192 * 192, 128, 512, seed=192)
    yg = jax.jit(lambda *a: pt.pallas_transition_bf16(*a, interpret=False))(x, s, o, w1, b1, w2, b2)
    yr = jax.jit(lambda *a: pt.reference_pair_transition_bf16(*a)[0])(x, s, o, w1, b1, w2, b2)
    assert cos_sim(yg, yr) > 0.999
