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

            # CPU has no CUDA budget. Give this tiny parity fixture enough
            # space so split/submod are exercised instead of falling back.
            mo, zo, _ = remat_policy.run_evoformer_stack(
                _step, ec.evoformer_num_block, msa, pair, sk, global_config=gc,
                mode_override=mode, tail_blocks_override=tail, vram_gib=24.0,
            )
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

    # Verify FoldJet-aware selective remat modes + stride2 + save_pair_only + prevent_cse=False.
    def _build_opts(mode, tail=None, prevent_cse=True):
        def _fwd(msa, pair, mm, pm, use_dropout=False):
            it = modules.EvoformerIteration(ec.evoformer, gc, is_extra_msa=False, name="evoformer_iteration")
            sk = prng.SafeKey(jax.random.PRNGKey(123))

            def _step(x):
                act, s = x
                s, sub = s.split()
                return (it(activations=act, masks={"msa": mm, "pair": pm}, safe_key=sub, use_dropout=use_dropout), s)

            mo, zo, _ = remat_policy.run_evoformer_stack(
                _step, ec.evoformer_num_block, msa, pair, sk,
                global_config=gc, mode_override=mode, tail_blocks_override=tail,
                prevent_cse_override=prevent_cse, vram_safe_override=False,
            )
            return mo, zo
        return hk.transform(_fwd)

    new_modes = (
        ("foldjet_triattn", None, True),
        ("foldjet_trimul", None, True),
        ("foldjet_all", None, True),
        ("foldjet_all_pair", None, True),
        ("foldjet_stride2", None, False),
        ("foldjet_triattn_stride2", None, False),
        ("layer_stride2", None, False),
        ("save_pair_only", None, False),
        ("full", None, False),
        ("save_cueq_attn", 6, False),
        ("submod", 3, False),
        ("foldjet_all", 3, False),
    )
    for mode, tail, cse in new_modes:
        (_, (mo, zo)), (gp, gm, gz) = jax.value_and_grad(functools.partial(_loss, _build_opts(mode, tail, cse)), argnums=(0, 1, 2), has_aux=True)(params, msa, pair)
        assert float(jnp.max(jnp.abs(mo - mr))) < tol and float(jnp.max(jnp.abs(zo - zr))) < tol
        assert float(jnp.max(jnp.abs(gm - gmr))) < tol and float(jnp.max(jnp.abs(gz - gzr))) < tol
        for a, b in zip(jax.tree_util.tree_leaves(gp), jax.tree_util.tree_leaves(gpr)):
            assert float(jnp.max(jnp.abs(a - b))) < tol


def test_alternating_layer_stack_matches_stock_even_and_odd():
    from bindcraft.af.alphafold.model import layer_stack

    for count in (4, 5):
        def _build(use_alt):
            def _fwd(x):
                def _step(z, sk):
                    sk, sub = sk.split()
                    w = hk.get_parameter("w", (8, 8), jnp.float32, init=hk.initializers.RandomNormal(0.2))
                    b = hk.get_parameter("b", (8,), jnp.float32, init=hk.initializers.Constant(0.0))
                    keep = jax.random.bernoulli(sub.get(), 0.7, z.shape).astype(z.dtype)
                    return (jnp.tanh(z @ w + b) * keep, sk)
                sk0 = prng.SafeKey(jax.random.PRNGKey(7))
                if use_alt:
                    fn = layer_stack.alternating_layer_stack(
                        count,
                        even_wrapper=functools.partial(hk.remat, prevent_cse=False),
                        odd_wrapper=functools.partial(hk.remat, prevent_cse=True),
                        name="alt_test",
                    )(_step)
                else:
                    fn = layer_stack.layer_stack(count, name="alt_test")(_step)
                out, _ = fn(x, sk0)
                return out
            return hk.transform(_fwd)

        x0 = jnp.linspace(-0.5, 0.5, 8, dtype=jnp.float32)
        stock = _build(False)
        alt = _build(True)
        params = stock.init(jax.random.PRNGKey(11), x0)
        alt_params = alt.init(jax.random.PRNGKey(11), x0)
        assert jax.tree_util.tree_structure(params) == jax.tree_util.tree_structure(alt_params)
        for p1, p2 in zip(jax.tree_util.tree_leaves(params), jax.tree_util.tree_leaves(alt_params)):
            assert p1.shape == p2.shape and np.allclose(np.asarray(p1), np.asarray(p2), atol=1e-6)

        key = jax.random.PRNGKey(42)
        def _loss(mod, p, x):
            return jnp.sum(mod.apply(p, key, x) ** 2)

        v_s, (gp_s, gx_s) = jax.value_and_grad(functools.partial(_loss, stock), argnums=(0, 1))(params, x0)
        v_a, (gp_a, gx_a) = jax.value_and_grad(functools.partial(_loss, alt), argnums=(0, 1))(params, x0)
        assert float(jnp.abs(v_s - v_a)) < 1e-6
        assert float(jnp.max(jnp.abs(gx_s - gx_a))) < 1e-6
        for g1, g2 in zip(jax.tree_util.tree_leaves(gp_s), jax.tree_util.tree_leaves(gp_a)):
            assert float(jnp.max(jnp.abs(g1 - g2))) < 1e-6


def test_foldjet_selective_remat_ffi_matching_and_no_replay():
    import types
    from jax.extend import core
    from jax.interpreters import mlir

    def _make_mock_ffi_prim(name):
        p = core.Primitive(name)
        p.multiple_results = True
        p.def_impl(lambda x: (jnp.sin(x), jnp.cos(x), x * 9.0))  # (out, live_res, dead_scratch)
        p.def_abstract_eval(lambda av: (av, av, av))
        mlir.register_lowering(p, mlir.lower_fun(lambda x: (jnp.sin(x), jnp.cos(x), x * 9.0), multiple_results=True))
        return p

    tm_p = _make_mock_ffi_prim("tc2_fj_trimul_fwd")
    ta_p = _make_mock_ffi_prim("tc2_fj_triattn_fwd")

    def _wrap_custom_vjp(prim):
        @jax.custom_vjp
        def op(x):
            return prim.bind(x)[0]
        def fwd(x):
            out, r1, _scratch = prim.bind(x)
            return out, (x, r1)
        def bwd(res, dy):
            x, r1 = res
            return (dy * (r1 + x),)
        op.defvjp(fwd, bwd)
        return op

    tm_op = _wrap_custom_vjp(tm_p)
    ta_op = _wrap_custom_vjp(ta_p)

    def _ffi_prim(target):
        return types.SimpleNamespace(name="ffi_call"), {"target_name": target}

    # Direct ffi_call target matching check (must match fwd, never bwd/pack).
    assert remat_policy.cuda_save_foldjet_triattn_policy(*(_ffi_prim("tc2_fj_triattn_fwd")[0],), **_ffi_prim("tc2_fj_triattn_fwd")[1])
    assert not remat_policy.cuda_save_foldjet_triattn_policy(*(_ffi_prim("tc2_fj_triattn_bwd_dx")[0],), **_ffi_prim("tc2_fj_triattn_bwd_dx")[1])
    assert not remat_policy.cuda_save_foldjet_triattn_policy(*(_ffi_prim("tc2_fj_trimul_fwd")[0],), **_ffi_prim("tc2_fj_trimul_fwd")[1])
    assert remat_policy.cuda_save_foldjet_trimul_policy(*(_ffi_prim("tc2_fj_trimul_fwd")[0],), **_ffi_prim("tc2_fj_trimul_fwd")[1])
    assert not remat_policy.cuda_save_foldjet_trimul_policy(*(_ffi_prim("tc2_fj_trimul_pack")[0],), **_ffi_prim("tc2_fj_trimul_pack")[1])
    assert remat_policy.cuda_save_foldjet_all_policy(*(_ffi_prim("tc2_fj_triattn_fwd")[0],), **_ffi_prim("tc2_fj_triattn_fwd")[1])
    assert remat_policy.cuda_save_foldjet_all_policy(*(_ffi_prim("tc2_fj_trimul_fwd")[0],), **_ffi_prim("tc2_fj_trimul_fwd")[1])

    def _remat_replay_ops(pol):
        def body(carry, _):
            def layer(x):
                h = tm_op(jnp.exp(x))
                y = ta_op(h)
                return jnp.sinh(y)
            return jax.remat(layer, policy=pol, prevent_cse=False)(carry), None
        def loss(x):
            xf, _ = jax.lax.scan(body, x, None, length=4)
            return jnp.sum(xf)
        jp = jax.make_jaxpr(jax.grad(loss))(jnp.linspace(0.1, 0.5, 8, dtype=jnp.float32))
        replay = []
        scan_outs = None
        for eq in jp.jaxpr.eqns:
            if eq.primitive.name == "scan":
                sub = eq.params["jaxpr"].jaxpr
                if scan_outs is None:
                    scan_outs = len(sub.outvars)
                for se in sub.eqns:
                    if se.primitive.name == "remat2":
                        replay = [e.primitive.name for e in se.params["jaxpr"].eqns]
        return replay, scan_outs

    r_full, o_full = _remat_replay_ops(jax.checkpoint_policies.nothing_saveable)
    assert "tc2_fj_trimul_fwd" in r_full and "tc2_fj_triattn_fwd" in r_full
    r_ta, o_ta = _remat_replay_ops(remat_policy.cuda_save_foldjet_triattn_policy)
    assert "tc2_fj_triattn_fwd" not in r_ta and "tc2_fj_trimul_fwd" in r_ta
    r_tm, o_tm = _remat_replay_ops(remat_policy.cuda_save_foldjet_trimul_policy)
    assert "tc2_fj_trimul_fwd" not in r_tm and "tc2_fj_triattn_fwd" in r_tm
    r_all, o_all = _remat_replay_ops(remat_policy.cuda_save_foldjet_all_policy)
    assert "tc2_fj_trimul_fwd" not in r_all and "tc2_fj_triattn_fwd" not in r_all
    assert o_full < o_ta <= o_all and o_full < o_tm <= o_all
    # Dead scratch outputs must never inflate saved scan outputs:
    # 6 = carry_in + carry_out + 2 ops * (out + live_res); saving scratch would yield 8.
    assert o_all == 6


def test_foldjet_remat_vram_auto_gating():
    # RTX 5090 effective worker budget (eff = 0.75 * 31.84 = 23.88 GiB, SM120) with both FoldJet ops active.
    d179 = remat_policy.describe_remat_policy(
        192, 48, mode_override="foldjet_all", vram_gib=23.88,
        compute_capability=(12, 0), foldjet_trimul_active=True, foldjet_triattn_active=True,
    )
    assert d179["effective_mode"] == "foldjet_all" and not d179["vram_downgraded"]

    d244_ta = remat_policy.describe_remat_policy(
        256, 48, mode_override="foldjet_triattn", vram_gib=23.88,
        compute_capability=(12, 0), foldjet_trimul_active=True, foldjet_triattn_active=True,
    )
    assert d244_ta["effective_mode"] == "foldjet_triattn" and not d244_ta["vram_downgraded"]

    d244_all = remat_policy.describe_remat_policy(
        256, 48, mode_override="foldjet_all", vram_gib=23.88,
        compute_capability=(12, 0), foldjet_trimul_active=True, foldjet_triattn_active=True,
    )
    assert d244_all["effective_mode"] == "foldjet_stride2" and d244_all["vram_downgraded"]

    d457 = remat_policy.describe_remat_policy(
        464, 48, mode_override="foldjet_all", vram_gib=23.88,
        compute_capability=(12, 0), foldjet_trimul_active=True, foldjet_triattn_active=True,
    )
    assert d457["effective_mode"] == "full" and d457["vram_downgraded"]

    d617 = remat_policy.describe_remat_policy(
        624, 48, mode_override="foldjet_all", vram_gib=23.88,
        compute_capability=(12, 0), foldjet_trimul_active=True, foldjet_triattn_active=True,
    )
    assert d617["effective_mode"] == "full" and d617["vram_downgraded"]

    # A full tail can exceed the worker budget even when a short split fits.
    for mode in ("split", "submod", "save_pair_only"):
        for budget in (0.0, 10.0):
            desc = remat_policy.describe_remat_policy(
                464, 48, mode_override=mode, tail_blocks_override=48, vram_gib=budget)
            assert desc["effective_mode"] == "full" and desc["vram_downgraded"]
    short = remat_policy.describe_remat_policy(
        464, 48, mode_override="split", tail_blocks_override=2, vram_gib=10.0)
    assert short["effective_mode"] == "split" and short["tail_blocks"] == 2

    # Explicit vram_safe_override=False bypasses downgrade.
    d617_raw = remat_policy.describe_remat_policy(
        624, 48, mode_override="foldjet_all", vram_gib=23.88, vram_safe_override=False,
        compute_capability=(12, 0), foldjet_trimul_active=True, foldjet_triattn_active=True,
    )
    assert d617_raw["effective_mode"] == "foldjet_all" and not d617_raw["vram_downgraded"]

    # H100 (80 GiB, eff=60.0, SM90) has lower per-call bytes and larger budget.
    d457_h100_ta = remat_policy.describe_remat_policy(
        464, 48, mode_override="foldjet_triattn", vram_gib=60.0,
        compute_capability=(9, 0), foldjet_trimul_active=True, foldjet_triattn_active=True,
    )
    assert d457_h100_ta["effective_mode"] == "foldjet_triattn" and not d457_h100_ta["vram_downgraded"]

    # validation_mode=True strictly disables selective remat.
    d_val = remat_policy.describe_remat_policy(
        192, 48, mode_override="foldjet_all", vram_gib=60.0, validation_mode=True,
        compute_capability=(9, 0), foldjet_trimul_active=True, foldjet_triattn_active=True,
    )
    assert d_val["effective_mode"] == "full" and not d_val["save_foldjet"]


def test_remat_env_alias_conflict_and_cache_identity(monkeypatch):
    from bindcraft import af2

    for k in (
        "BC2_CUDA_REMAT_MODE",
        "BC2_CUDA_REMAT_POLICY",
        "BC2_CUDA_REMAT_TAIL_BLOCKS",
        "BC2_CUDA_REMAT_PREVENT_CSE",
        "BC2_CUDA_REMAT_VRAM_SAFE",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(_accel_cuda, "is_cuda_backend", lambda: True)

    assert remat_policy.read_remat_mode_env() == ("", None)
    d0 = remat_policy.describe_remat_policy(n_res=256)
    assert d0["mode"] == "full" and d0["env_source"] == "default" and d0["prevent_cse"] is False

    monkeypatch.setenv("BC2_CUDA_REMAT_POLICY", "save_cueq_attn")
    monkeypatch.setenv("BC2_CUDA_REMAT_TAIL_BLOCKS", "24")
    assert remat_policy.read_remat_mode_env() == ("save_cueq_attn", "BC2_CUDA_REMAT_POLICY")
    da = remat_policy.describe_remat_policy(n_res=256)
    assert da["mode"] == "save_cueq_attn" and da["tail_blocks"] == 24 and da["rematted_blocks"] == 24 and da["env_source"] == "BC2_CUDA_REMAT_POLICY"

    stub = object.__new__(af2.AlphaFoldDesignModel)
    stub.use_remat = True
    stub._cuda_kernel_env_identity = lambda: ()
    id_alias = stub._grad_remat_identity()

    monkeypatch.delenv("BC2_CUDA_REMAT_POLICY")
    monkeypatch.setenv("BC2_CUDA_REMAT_MODE", "save_cueq_attn")
    assert remat_policy.read_remat_mode_env() == ("save_cueq_attn", "BC2_CUDA_REMAT_MODE")
    assert id_alias == stub._grad_remat_identity()

    monkeypatch.setenv("BC2_CUDA_REMAT_POLICY", "submod")
    with pytest.warns(RuntimeWarning, match="Conflicting BC2_CUDA_REMAT_MODE"):
        assert remat_policy.read_remat_mode_env() == ("save_cueq_attn", "BC2_CUDA_REMAT_MODE")

    monkeypatch.delenv("BC2_CUDA_REMAT_POLICY")
    monkeypatch.setenv("BC2_CUDA_REMAT_TAIL_BLOCKS", "48")
    id_t48 = stub._grad_remat_identity()
    monkeypatch.setenv("BC2_CUDA_REMAT_PREVENT_CSE", "1")
    id_cse = stub._grad_remat_identity()
    monkeypatch.setenv("BC2_CUDA_REMAT_VRAM_SAFE", "0")
    id_novs = stub._grad_remat_identity()
    assert id_alias != id_t48 and id_t48 != id_cse and id_cse != id_novs
    d_nc = remat_policy.describe_remat_policy(n_res=256)
    assert d_nc["prevent_cse"] is True and d_nc["tail_blocks"] == 48 and d_nc["rematted_blocks"] == 0 and d_nc["vram_safe"] is False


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


@pytest.mark.parametrize("cc,bucket", [((8, 0), 32), ((8, 6), 32), ((8, 9), 32),
                                        ((9, 0), 8), ((12, 0), 16), ((12, 1), 16)])
def test_cuda_campaign_defaults_and_explicit_overrides(monkeypatch, cc, bucket):
    from bindcraft import af2, trajectory
    from bindcraft.cuda_foldjet import foldjet_ops as fj

    _mock_cuda(monkeypatch, cc=cc)
    for name in ("BC2_CUDA_AF2_LENGTH_BUCKET", "BC2_CUDA_ASYNC_STEP", "BC2_CUDA_REMAT_MODE",
                 "BC2_CUDA_FOLDJET_TRIMUL", "BC2_CUDA_FOLDJET_TRIATTN", "BC2_CUDA_FOLDJET_CMDBUF",
                 "BC2_CUDA_FOLDJET_FUSED_DROPOUT"):
        monkeypatch.delenv(name, raising=False)
    verified = bucket != 32
    assert af2.af2_length_bucket({}) == bucket
    expected_varlen = 32 if cc == (9, 0) else bucket
    assert af2.af2_length_bucket({"binder_lengths": [60, 90]}) == expected_varlen
    assert af2.af2_length_bucket({"mutate_positions": "A52-57(5-7),A100-114(3-25)"}) == expected_varlen
    assert af2.af2_length_bucket({"length_bucket_size": 32}) == af2.campaign_length_bucket({}) == 32
    assert _accel_cuda.foldjet_trimul_enabled() == _accel_cuda.foldjet_triattn_enabled() == verified
    assert fj.foldjet_cmd_buffer_enabled() == verified
    assert fj.trimul_min_l() == (240 if cc == (9, 0) else 0)
    assert fj.foldjet_fused_dropout_enabled() == (cc[0] == 12)
    assert trajectory.cuda_async_step_enabled()
    assert remat_policy.resolve_remat_mode(use_remat=True, n_res=256) == "full"
    assert remat_policy.resolve_remat_mode(use_remat=True, n_res=464) == ("layer_stride2" if cc == (9, 0) else "full")

    monkeypatch.setenv("BC2_CUDA_AF2_LENGTH_BUCKET", "8")
    assert af2.af2_length_bucket({}) == 8
    assert af2.af2_length_bucket({"binder_lengths": [60, 90]}) == 8
    for name in ("TRIMUL", "TRIATTN", "CMDBUF"):
        monkeypatch.setenv("BC2_CUDA_FOLDJET_" + name, "0" if verified else "1")
    assert _accel_cuda.foldjet_trimul_enabled() == _accel_cuda.foldjet_triattn_enabled() == (not verified)
    assert fj.foldjet_cmd_buffer_enabled() != verified
    monkeypatch.setenv("BC2_CUDA_ASYNC_STEP", "0")
    assert not trajectory.cuda_async_step_enabled()


def test_hopper_remat_boundaries_and_headroom(monkeypatch):
    _mock_cuda(monkeypatch)
    for n, expected in [(200, "full"), (208, "full"), (320, "full"), (321, "layer_stride2"),
                        (599, "layer_stride2"), (600, "full")]:
        policy = remat_policy.describe_remat_policy(n)
        assert policy["effective_mode"] == expected
        assert remat_policy.resolve_remat_mode(use_remat=True, n_res=n, vram_gib=5) == "full"
    monkeypatch.setenv("BC2_CUDA_REMAT_MODE", "full")
    assert remat_policy.resolve_remat_mode(use_remat=True, n_res=464) == "full"


def test_blackwell_fusion_follows_effective_split_and_t12_switches(monkeypatch):
    from bindcraft.cuda_foldjet import foldjet_ops as fj

    _mock_cuda(monkeypatch, cc=(12, 0))
    flags = fj.triattn_flags()
    required = (fj.TA_FLAG_USE_F1 | fj.TA_FLAG_F1_MT1 | fj.TA_FLAG_USE_F3 | fj.TA_FLAG_USE_B1
                | fj.TA_FLAG_USE_B3 | fj.TA_FLAG_NO_DY_COPY | fj.TA_FLAG_DB_ATOMIC)
    assert flags & required == required
    assert not flags & (fj.TA_FLAG_F3_NW4 | fj.TA_FLAG_USE_SPLIT | fj.TA_FLAG_USE_LT)
    monkeypatch.setenv("BC2_CUDA_REMAT_MODE", "split")
    assert not fj.foldjet_fused_dropout_enabled()
    # A forced full-remat retry must restore the fast dropout path.
    with remat_policy.inner_remat_context("none"):
        assert fj.foldjet_fused_dropout_enabled()
    with remat_policy.inner_remat_context("none", split=True):
        assert not fj.foldjet_fused_dropout_enabled()
        monkeypatch.setenv("BC2_CUDA_FOLDJET_FUSED_DROPOUT", "1")
        assert fj.foldjet_fused_dropout_enabled()
    assert not _accel_cuda.opm_fast_enabled()
    assert _accel_cuda.fast_ipa_ijh_mode() == "einsum"
    for key, enabled in [("MSACOL2_OPT", _accel_cuda.msacol2_opt_enabled),
                         ("MSAROW_FUSED_BIAS", _accel_cuda.msarow_fused_bias_enabled),
                         ("FAST_IPA", _accel_cuda.fast_ipa_enabled),
                         ("REC0_BB_ONLY", _accel_cuda.rec0_bb_only_enabled)]:
        assert enabled()
        monkeypatch.setenv("BC2_CUDA_" + key, "0")
        assert not enabled()
