# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
"""CPU unit tests for T12 single-seq collapses, fused MSARow pair bias, fast OPM, fast IPA, and rec0 BB-only."""
from __future__ import annotations

import os
from unittest import mock

import haiku as hk
import jax
import jax.numpy as jnp
import ml_collections
import numpy as np
import pytest

from bindcraft import _accel_cuda, _apple, _pallas_pair_bias
from bindcraft.af import accel
from bindcraft.af.alphafold.model import folding_multimer, geometry, modules
from bindcraft.af2 import AlphaFoldDesignModel
from tests.conftest import cos_sim


def _mock_cuda(monkeypatch):
    monkeypatch.setattr(_apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(_accel_cuda, "is_cuda_backend", lambda: True)


def _gc(bfloat16=False, fast_kernels=True, intermediate_recycle=False):
    return ml_collections.ConfigDict({
        "bfloat16": bfloat16,
        "bfloat16_output": False,
        "subbatch_size": None,
        "use_remat": False,
        "zero_init": False,
        "fast_kernels": fast_kernels,
        "attention_backend": "stock",
        "intermediate_recycle": intermediate_recycle,
    })


def test_cuda_kernel_env_identity_tracks_t12_flags():
    keys = [
        "BC2_CUDA_SINGLE_SEQ_OPT",
        "BC2_CUDA_MSACOL2_OPT",
        "BC2_CUDA_MSAROW_FUSED_BIAS",
        "BC2_CUDA_OPM_FAST",
        "BC2_CUDA_REC0_BB_ONLY",
        "BC2_CUDA_FAST_IPA",
    ]
    with mock.patch.dict(os.environ, {k: "0" for k in keys + ["BC2_CUDA_FAST_IPA_IJH_MODE"]}, clear=False):
        base = AlphaFoldDesignModel._cuda_kernel_env_identity()
        for k in keys:
            with mock.patch.dict(os.environ, {k: "1"}, clear=False):
                assert AlphaFoldDesignModel._cuda_kernel_env_identity() != base, f"{k} missing from cache key"
        with mock.patch.dict(os.environ, {"BC2_CUDA_FAST_IPA_IJH_MODE": "matmul"}, clear=False):
            assert AlphaFoldDesignModel._cuda_kernel_env_identity() != base


@pytest.mark.parametrize("n,c,h", [(16, 128, 8), (19, 128, 8), (12, 64, 4)])
def test_pallas_pair_ln_proj_bhs_parity(n, c, h):
    rng = np.random.default_rng(100 + n + c + h)
    x = jnp.asarray(rng.standard_normal((n, n, c)) * 0.8 + 0.2, jnp.bfloat16)
    scale = jnp.asarray(1.0 + rng.standard_normal((c,)) * 0.3, jnp.float32)
    offset = jnp.asarray(rng.standard_normal((c,)) * 0.2, jnp.float32)
    w = jnp.asarray(rng.standard_normal((c, h)) * (1.0 / np.sqrt(c)), jnp.bfloat16)
    cot = jnp.asarray(rng.standard_normal((h, n, n)) * 0.5, jnp.float32)

    def _loss_p(xx, sc, of, ww):
        y = _pallas_pair_bias.pallas_fused_pair_ln_proj_bhs(xx, sc, of, ww, eps=1e-5, interpret=True)
        return jnp.sum(y.astype(jnp.float32) * cot), y

    def _loss_r(xx, sc, of, ww):
        y = _pallas_pair_bias._reference_pair_ln_proj_bhs(xx.reshape((n * n, c)), sc, of, ww, eps=1e-5).reshape((h, n, n))
        return jnp.sum(y.astype(jnp.float32) * cot), y

    (_, yp), gp = jax.jit(jax.value_and_grad(_loss_p, argnums=(0, 1, 2, 3), has_aux=True))(x, scale, offset, w)
    (_, yr), gr = jax.jit(jax.value_and_grad(_loss_r, argnums=(0, 1, 2, 3), has_aux=True))(x, scale, offset, w)

    assert yp.shape == (h, n, n) and yp.dtype == jnp.bfloat16
    assert cos_sim(yp, yr) > 0.99999
    for idx, (a, b) in enumerate(zip(gp, gr)):
        assert bool(jnp.all(jnp.isfinite(a)))
        assert cos_sim(a, b) > 0.9999, f"arg {idx} grad_cos={cos_sim(a, b)}"


@pytest.mark.parametrize("gating", [True, False])
@pytest.mark.parametrize("kd_eq_vd", [True, False])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_msacol_nseq2_collapse_parity_all_mask_cases(monkeypatch, gating, kd_eq_vd, dtype):
    _mock_cuda(monkeypatch)
    c_m = 32
    cfg = ml_collections.ConfigDict({
        "dropout_rate": 0.0,
        "gating": gating,
        "num_head": 4,
        "orientation": "per_column",
        "shared_dropout": True,
        "key_dim": 32 if kd_eq_vd else 16,
        "value_dim": 32,
    })
    rng = np.random.default_rng(77 + int(gating) + 2 * int(kd_eq_vd))
    n_res = 12
    msa = jnp.asarray(rng.standard_normal((2, n_res, c_m)) * 0.5, dtype)
    # Exercise all 4 binary mask combos: (1,1), (1,0), (0,1), (0,0)
    mask_np = np.array([
        [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1],
        [1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0],
    ], dtype=np.float32)
    mask = jnp.asarray(mask_np, dtype)
    cot = jnp.asarray(rng.standard_normal((2, n_res, c_m)) * 0.4, jnp.float32)

    def _build(fk):
        return hk.without_apply_rng(hk.transform(
            lambda x, m: modules.MSAColumnAttention(cfg, _gc(bfloat16=(dtype == jnp.bfloat16), fast_kernels=fk))(x, m)
        ))

    ref_t = _build(False)
    opt_t = _build(True)
    with mock.patch.dict(os.environ, {"BC2_CUDA_MSACOL2_OPT": "0"}):
        params = ref_t.init(jax.random.PRNGKey(0), msa, mask)

    with mock.patch.dict(os.environ, {"BC2_CUDA_MSACOL2_OPT": "0"}), accel.fast_kernels_context(False):
        (_, yr), (gxr, gpr) = jax.jit(jax.value_and_grad(
            lambda x, p: (jnp.sum(ref_t.apply(p, x, mask).astype(jnp.float32) * cot), ref_t.apply(p, x, mask)),
            argnums=(0, 1), has_aux=True,
        ))(msa, params)
    with mock.patch.dict(os.environ, {"BC2_CUDA_MSACOL2_OPT": "1"}), accel.fast_kernels_context(True):
        (_, yo), (gxo, gpo) = jax.jit(jax.value_and_grad(
            lambda x, p: (jnp.sum(opt_t.apply(p, x, mask).astype(jnp.float32) * cot), opt_t.apply(p, x, mask)),
            argnums=(0, 1), has_aux=True,
        ))(msa, params)

    assert set(jax.tree_util.tree_leaves(jax.tree_util.tree_map(lambda a, b: a.shape == b.shape, gpo, gpr))) == {True}
    fwd_tol = 0.99999 if dtype == jnp.float32 else 0.9995
    assert cos_sim(yo, yr) > fwd_tol
    assert cos_sim(gxo, gxr) > fwd_tol
    for (p1, p2) in zip(jax.tree_util.tree_leaves(gpo), jax.tree_util.tree_leaves(gpr)):
        if float(jnp.linalg.norm(p2)) > 0:
            assert cos_sim(p1, p2) > fwd_tol


def test_single_seq_opt_keeps_opm_independent(monkeypatch):
    monkeypatch.delenv("BC2_CUDA_OPM_FAST", raising=False)
    monkeypatch.setenv("BC2_CUDA_SINGLE_SEQ_OPT", "1")
    assert not _accel_cuda.opm_fast_enabled()
    monkeypatch.setenv("BC2_CUDA_SINGLE_SEQ_OPT", "0")
    monkeypatch.setenv("BC2_CUDA_OPM_FAST", "1")
    assert _accel_cuda.opm_fast_enabled()


def test_msacol2_masked_template_is_inert(monkeypatch):
    """Each residue has a live row and a masked row, in both orientations."""
    monkeypatch.setenv("BC2_CUDA_MSACOL2_OPT", "1")
    cfg = ml_collections.ConfigDict({
        "gating": True, "num_head": 8, "orientation": "per_column",
    })
    rng = np.random.default_rng(127)
    msa = jnp.asarray(rng.standard_normal((2, 16, 256)), jnp.bfloat16)
    mask = jnp.arange(16)[None, :] % 2 == jnp.arange(2)[:, None]
    layer = hk.without_apply_rng(hk.transform(
        lambda x, m: modules.MSAColumnAttention(cfg, _gc(bfloat16=True))(x, m.astype(x.dtype))
    ))

    def loss(params, x, m):
        y = layer.apply(params, x, m)
        live = jnp.where(m[..., None], y, 0)
        return live.sum(dtype=jnp.float32), live

    evaluate = jax.jit(jax.value_and_grad(loss, argnums=(0, 1), has_aux=True))
    with accel.fast_kernels_context(True):
        params = layer.init(jax.random.PRNGKey(0), msa, mask)
        (_, baseline), _ = evaluate(params, msa, mask)
        perturbation = jnp.asarray(rng.standard_normal(msa.shape), msa.dtype)
        for replacement in (perturbation, jnp.nan):
            x = jnp.where(mask[..., None], msa, replacement)
            (_, live), (dp, dx) = evaluate(params, x, mask)
            assert bool(jnp.all(jnp.isfinite(live)))
            np.testing.assert_array_equal(live[mask], baseline[mask])
            assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(dp))
            np.testing.assert_array_equal(dx[~mask], 0)


@pytest.mark.parametrize("c_z", [64, 32], ids=["fused", "unsupported_width_fallback"])
def test_msarow_fused_bias_parity(monkeypatch, c_z):
    _mock_cuda(monkeypatch)
    c_m, n_res = 32, 16
    cfg = ml_collections.ConfigDict({
        "dropout_rate": 0.0,
        "gating": True,
        "num_head": 4,
        "orientation": "per_row",
        "shared_dropout": True,
    })
    rng = np.random.default_rng(2026)
    msa = jnp.asarray(rng.standard_normal((2, n_res, c_m)) * 0.4, jnp.bfloat16)
    pair = jnp.asarray(rng.standard_normal((n_res, n_res, c_z)) * 0.5, jnp.bfloat16)
    mask = jnp.ones((2, n_res), jnp.bfloat16).at[:, -3:].set(0.0)
    cot = jnp.asarray(rng.standard_normal((2, n_res, c_m)) * 0.4, jnp.float32)

    def _build(fk):
        return hk.without_apply_rng(hk.transform(
            lambda m, p: modules.MSARowAttentionWithPairBias(cfg, _gc(bfloat16=True, fast_kernels=fk))(m, mask, p)
        ))

    ref_t, opt_t = _build(False), _build(True)
    with mock.patch.dict(os.environ, {"BC2_CUDA_MSAROW_FUSED_BIAS": "0"}):
        params = ref_t.init(jax.random.PRNGKey(0), msa, pair)
    with mock.patch.dict(os.environ, {"BC2_CUDA_MSAROW_FUSED_BIAS": "0"}), accel.fast_kernels_context(False):
        (_, yr), (gmr, gpr, _) = jax.jit(jax.value_and_grad(
            lambda m, p, pr: (jnp.sum(ref_t.apply(pr, m, p).astype(jnp.float32) * cot), ref_t.apply(pr, m, p)),
            argnums=(0, 1, 2), has_aux=True,
        ))(msa, pair, params)
    with mock.patch.dict(os.environ, {"BC2_CUDA_MSAROW_FUSED_BIAS": "1"}), accel.fast_kernels_context(True):
        (_, yo), (gmo, gpo, _) = jax.jit(jax.value_and_grad(
            lambda m, p, pr: (jnp.sum(opt_t.apply(pr, m, p).astype(jnp.float32) * cot), opt_t.apply(pr, m, p)),
            argnums=(0, 1, 2), has_aux=True,
        ))(msa, pair, params)

    assert cos_sim(yo, yr) > 0.9999
    assert cos_sim(gmo, gmr) > 0.9999
    assert cos_sim(gpo, gpr) > 0.999


@pytest.mark.parametrize("n_seq", [1, 2, 4])
def test_opm_fast_parity_and_hoisted_norm(monkeypatch, n_seq):
    _mock_cuda(monkeypatch)
    # fast_opm_forward also checks JAX's platform before entering the bilinear path.
    monkeypatch.setattr(jax, "default_backend", lambda: "cuda")
    c_m, c_z, co, n_res = 32, 16, 8, 12
    cfg = ml_collections.ConfigDict({
        "chunk_size": 16, "dropout_rate": 0.0, "first": True,
        "num_outer_channel": co, "orientation": "per_row", "shared_dropout": True,
    })
    rng = np.random.default_rng(300 + n_seq)
    msa = jnp.asarray(rng.standard_normal((n_seq, n_res, c_m)) * 0.5, jnp.float32)
    mask = jnp.ones((n_seq, n_res), jnp.float32).at[:, -2:].set(0.0)
    if n_seq >= 2:
        mask = mask.at[1, -5:].set(0.0)
    mm_f = mask.astype(jnp.float32)
    inv_norm = jnp.float32(1.0) / (jnp.float32(1e-3) + jnp.einsum("si,sj->ij", mm_f, mm_f)[..., None])
    cot = jnp.asarray(rng.standard_normal((n_res, n_res, c_z)) * 0.3, jnp.float32)

    def _build(fk, use_inv):
        return hk.without_apply_rng(hk.transform(
            lambda x, m: modules.OuterProductMean(cfg, _gc(bfloat16=False, fast_kernels=fk), c_z)(
                x, m, opm_inv_norm=inv_norm if use_inv else None
            )
        ))

    ref_t, opt_t = _build(False, False), _build(True, True)
    with mock.patch.dict(os.environ, {"BC2_CUDA_OPM_FAST": "0"}):
        params = ref_t.init(jax.random.PRNGKey(0), msa, mask)
    with mock.patch.dict(os.environ, {"BC2_CUDA_OPM_FAST": "0"}), accel.fast_kernels_context(False):
        (_, yr), (gxr, gpr) = jax.jit(jax.value_and_grad(
            lambda x, p: (jnp.sum(ref_t.apply(p, x, mask) * cot), ref_t.apply(p, x, mask)),
            argnums=(0, 1), has_aux=True,
        ))(msa, params)
    with mock.patch.dict(os.environ, {"BC2_CUDA_OPM_FAST": "1"}), accel.fast_kernels_context(True):
        (_, yo), (gxo, gpo) = jax.jit(jax.value_and_grad(
            lambda x, p: (jnp.sum(opt_t.apply(p, x, mask) * cot), opt_t.apply(p, x, mask)),
            argnums=(0, 1), has_aux=True,
        ))(msa, params)

    assert cos_sim(yo, yr) > 0.999999
    assert cos_sim(gxo, gxr) > 0.999999
    for a, b in zip(jax.tree_util.tree_leaves(gpo), jax.tree_util.tree_leaves(gpr)):
        if float(jnp.linalg.norm(b)) > 1e-5:
            assert cos_sim(a, b) > 0.99999, f"cos={cos_sim(a, b)} ref_norm={float(jnp.linalg.norm(b))}"
        else:
            # Shift-invariant (attention_2d bias) or saturated-softmax (coord_scale=25) near-zero grad.
            assert float(jnp.max(jnp.abs(a - b))) < 1e-5


@pytest.mark.parametrize("ijh_mode", ["einsum", "matmul"])
@pytest.mark.parametrize("coord_scale", [0.25, 1.0, 25.0])
def test_fast_ipa_exact_parity(monkeypatch, ijh_mode, coord_scale):
    _mock_cuda(monkeypatch)
    n_res, c_1d, c_2d = 16, 32, 16
    cfg = ml_collections.ConfigDict({
        "num_channel": c_1d,
        "num_head": 4,
        "num_point_qk": 4,
        "num_point_v": 8,
        "num_scalar_qk": 8,
        "num_scalar_v": 8,
    })
    rng = np.random.default_rng(420 + int(coord_scale))
    x1 = jnp.asarray(rng.standard_normal((n_res, c_1d)) * 0.4, jnp.float32)
    x2 = jnp.asarray(rng.standard_normal((n_res, n_res, c_2d)) * 0.4, jnp.float32)
    mask = jnp.ones((n_res, 1), jnp.float32).at[-3:].set(0.0)
    quat = jnp.asarray(rng.standard_normal((n_res, 4)), jnp.float32)
    rot = geometry.Rot3Array.from_quaternion(quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3], normalize=True)
    trans = geometry.Vec3Array.from_array(jnp.asarray(rng.standard_normal((n_res, 3)) * coord_scale, jnp.float32))
    rigid = geometry.Rigid3Array(rot, trans)
    cot = jnp.asarray(rng.standard_normal((n_res, c_1d)) * 0.3, jnp.float32)

    def _build(fk):
        return hk.without_apply_rng(hk.transform(
            lambda a1, a2, r: folding_multimer.InvariantPointAttention(cfg, _gc(bfloat16=False, fast_kernels=fk))(
                a1, a2, mask, r
            )
        ))

    ref_t, opt_t = _build(False), _build(True)
    with mock.patch.dict(os.environ, {"BC2_CUDA_FAST_IPA": "0"}):
        params = ref_t.init(jax.random.PRNGKey(0), x1, x2, rigid)

    with mock.patch.dict(os.environ, {"BC2_CUDA_FAST_IPA": "0"}):
        (_, yr), (g1r, g2r, gpr) = jax.jit(jax.value_and_grad(
            lambda a1, a2, p: (jnp.sum(ref_t.apply(p, a1, a2, rigid) * cot), ref_t.apply(p, a1, a2, rigid)),
            argnums=(0, 1, 2), has_aux=True,
        ))(x1, x2, params)
    with mock.patch.dict(os.environ, {"BC2_CUDA_FAST_IPA": "1", "BC2_CUDA_FAST_IPA_IJH_MODE": ijh_mode}):
        (_, yo), (g1o, g2o, gpo) = jax.jit(jax.value_and_grad(
            lambda a1, a2, p: (jnp.sum(opt_t.apply(p, a1, a2, rigid) * cot), opt_t.apply(p, a1, a2, rigid)),
            argnums=(0, 1, 2), has_aux=True,
        ))(x1, x2, params)

    assert cos_sim(yo, yr) > 0.99999
    assert cos_sim(g1o, g1r) > 0.99999
    assert cos_sim(g2o, g2r) > 0.99999
    for a, b in zip(jax.tree_util.tree_leaves(gpo), jax.tree_util.tree_leaves(gpr)):
        if float(jnp.linalg.norm(b)) > 1e-5:
            assert cos_sim(a, b) > 0.99999, f"cos={cos_sim(a, b)} ref_norm={float(jnp.linalg.norm(b))}"
        else:
            # Shift-invariant (attention_2d bias) or saturated-softmax (coord_scale=25) near-zero grad.
            assert float(jnp.max(jnp.abs(a - b))) < 1e-5


def test_rec0_bb_only_exact_ncacb_parity(monkeypatch):
    _mock_cuda(monkeypatch)
    n_res = 10
    sm_cfg = ml_collections.ConfigDict({
        "dropout": 0.0,
        "num_channel": 16,
        "num_head": 2,
        "num_layer": 2,
        "num_layer_in_transition": 2,
        "num_point_qk": 2,
        "num_point_v": 4,
        "num_scalar_qk": 4,
        "num_scalar_v": 4,
        "position_scale": 20.0,
        "sidechain": {"num_channel": 16, "num_residual_block": 1},
    })
    rng = np.random.default_rng(999)
    # Include ALA(0), GLY(7), TRP(18), and UNK(20)
    aatype = jnp.asarray([0, 7, 18, 20, 1, 2, 3, 4, 7, 0], dtype=jnp.int32)
    seq_mask = jnp.asarray([1, 1, 1, 1, 1, 1, 1, 1, 0, 0], dtype=jnp.float32)
    reps = {
        "single": jnp.asarray(rng.standard_normal((n_res, 16)) * 0.3, jnp.float32),
        "pair": jnp.asarray(rng.standard_normal((n_res, n_res, 8)) * 0.3, jnp.float32),
    }
    batch = {"aatype": aatype, "seq_mask": seq_mask, "use_dropout": jnp.asarray(False)}

    def _build(inter):
        return hk.without_apply_rng(hk.transform(
            lambda r, b: folding_multimer.StructureModule(
                sm_cfg, _gc(bfloat16=False, fast_kernels=True, intermediate_recycle=inter)
            )(r, b)
        ))

    full_t, bb_t = _build(False), _build(True)
    with mock.patch.dict(os.environ, {"BC2_CUDA_REC0_BB_ONLY": "0"}):
        params = full_t.init(jax.random.PRNGKey(0), reps, batch)
        out_full = full_t.apply(params, reps, batch)
    with mock.patch.dict(os.environ, {"BC2_CUDA_REC0_BB_ONLY": "1"}):
        out_bb = bb_t.apply(params, reps, batch)

    # N=0, CA=1, C=2, CB=3 must match identically, including GLY/UNK/masked!
    pos_full = np.asarray(out_full["final_atom_positions"])[:, :4, :]
    pos_bb = np.asarray(out_bb["final_atom_positions"])[:, :4, :]
    assert np.allclose(pos_bb, pos_full, atol=1e-5)
    pb_full = np.asarray(modules.pseudo_beta_fn(aatype, out_full["final_atom_positions"], None))
    pb_bb = np.asarray(modules.pseudo_beta_fn(aatype, out_bb["final_atom_positions"], None))
    assert np.allclose(pb_bb, pb_full, atol=1e-5)
