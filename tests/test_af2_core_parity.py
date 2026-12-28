# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Core AlphaFold2 numerical parity, chain-break indexing, recycle, and sharding invariants."""
from __future__ import annotations

import copy
import functools
import os
from types import SimpleNamespace

import haiku as hk
import jax
import jax.numpy as jnp
import ml_collections
import numpy as np
import pytest

from tests.conftest import cos_sim


def _has_rng_ops(hlo_text: str) -> bool:
    return any(tok in hlo_text for tok in ("rng(", "threefry", "philox", "random_uniform", "rng-bit-generator"))


def _count_bernoulli_calls(hlo_text: str) -> int:
    return sum("to_apply=_bernoulli" in line for line in hlo_text.splitlines())


def test_no_shadowed_public_api_names():
    from bindcraft import package_modules, selfcheck

    assert selfcheck.shadowed_api_names() == ()
    assert all(not mod.startswith("_") for mod in package_modules())


def test_design_hash_invariant_across_fast_kernels():
    from bindcraft.design_identity import design_hash
    from bindcraft.settings import load_settings

    base = load_settings({"targets": [{"name": "t", "target_path": "dummy.pdb"}]})
    drawn = {"binder_length": 70, "attention_backend": "cudnn", "design_models": ["model_1_multimer_v3"]}
    assert design_hash({**base, "fast_kernels": True}, drawn)[0] == design_hash({**base, "fast_kernels": False}, drawn)[0]


@pytest.mark.parametrize("seq_len", [19, 32, 33])
@pytest.mark.parametrize("d_head", [16, 32])
def test_attention_padded_and_dead_rows_nonzero_cotangent(seq_len, d_head):
    from bindcraft.af import accel
    from bindcraft.af.alphafold.model import modules

    rng = np.random.default_rng(100 + seq_len * 7 + d_head)
    batch, num_head = 32, 4
    c_in = num_head * d_head
    q_np = rng.standard_normal((batch, seq_len, c_in)).astype(np.float32) * 0.25
    nb_np = rng.standard_normal((num_head, seq_len, seq_len)).astype(np.float32) * 0.1
    mask_np = np.ones((batch, 1, 1, seq_len), dtype=np.float32)
    mask_np[1, :, :, seq_len - 5 :] = 0.0
    mask_np[batch - 4 :, :, :, :] = 0.0
    bias_np = 1e9 * (mask_np - 1.0)
    cot_np = rng.standard_normal((batch, seq_len, c_in)).astype(np.float32) * 0.3

    def _run(fk: bool, params=None):
        cfg = ml_collections.ConfigDict({"num_head": num_head, "gating": True})
        gc = ml_collections.ConfigDict({
            "zero_init": False,
            "attention_backend": accel.supported_attention_backend("auto") if fk else "stock",
            "attention_chunk_size": 256,
            "fast_kernels": fk,
        })
        t = hk.without_apply_rng(hk.transform(lambda x, b, nb: modules.Attention(cfg, gc, output_dim=c_in)(x, x, b, nonbatched_bias=nb)))
        x_j, b_j, nb_j, cot_j = jnp.asarray(q_np, jnp.bfloat16), jnp.asarray(bias_np, jnp.float32), jnp.asarray(nb_np, jnp.bfloat16), jnp.asarray(cot_np, jnp.float32)
        with accel.fast_kernels_context(fk):
            if params is None:
                params = t.init(jax.random.PRNGKey(42), x_j, b_j, nb_j)

            def loss_fn(x, nb, p):
                with accel.fast_kernels_context(fk):
                    y = t.apply(p, x, b_j, nb)
                return jnp.sum(y.astype(jnp.float32) * cot_j), y

            (_, out), (gx, gnb, gp) = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1, 2), has_aux=True))(x_j, nb_j, params)
        return params, out, gx, gnb, gp

    params, out_ref, gx_ref, gnb_ref, _ = _run(False)
    _, out_fast, gx_fast, gnb_fast, gp_fast = _run(True, params=params)
    assert bool(jnp.all(jnp.isfinite(out_fast))) and bool(jnp.all(jnp.isfinite(gx_fast))) and bool(jnp.all(jnp.isfinite(gnb_fast)))
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree_util.tree_leaves(gp_fast))
    live = slice(0, batch - 4)
    assert float(np.max(np.abs(np.asarray(out_fast[live], np.float32) - np.asarray(out_ref[live], np.float32)))) < 5e-2
    assert cos_sim(gx_fast[live], gx_ref[live]) > 0.99
    assert cos_sim(gnb_fast, gnb_ref) > 0.95


def test_global_attention_with_live_extra_msa():
    from bindcraft.af import accel
    from bindcraft.af.alphafold.model import modules

    rng = np.random.default_rng(2026)
    n_seq, n_res, c_m = 8, 24, 64
    q_np = rng.standard_normal((n_res, n_seq, c_m)).astype(np.float32) * 0.25
    mask_np = np.ones((n_res, n_seq, 1), dtype=np.float32)
    mask_np[:, 5:, :] = 0.0
    bias_np = (1e9 * (mask_np.reshape(n_res, 1, 1, n_seq) - 1.0)).astype(np.float32)
    cot_np = rng.standard_normal((n_res, n_seq, c_m)).astype(np.float32) * 0.2

    def _run(fk: bool, params=None):
        cfg = ml_collections.ConfigDict({"num_head": 4, "gating": True})
        gc = ml_collections.ConfigDict({
            "zero_init": False,
            "attention_backend": accel.supported_attention_backend("auto") if fk else "stock",
            "attention_chunk_size": 256,
            "fast_kernels": fk,
        })
        t = hk.without_apply_rng(hk.transform(lambda q, qm, b: modules.GlobalAttention(cfg, gc, output_dim=c_m)(q, q, qm, b)))
        q_j, qm_j, b_j, cot_j = jnp.asarray(q_np, jnp.bfloat16), jnp.asarray(mask_np, jnp.bfloat16), jnp.asarray(bias_np, jnp.float32), jnp.asarray(cot_np, jnp.float32)
        with accel.fast_kernels_context(fk):
            if params is None:
                params = t.init(jax.random.PRNGKey(11), q_j, qm_j, b_j)

            def loss_fn(q, p):
                with accel.fast_kernels_context(fk):
                    y = t.apply(p, q, qm_j, b_j)
                return jnp.sum(y.astype(jnp.float32) * cot_j), y

            (_, out), (gq, _) = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True))(q_j, params)
        return params, out, gq

    params, out_ref, gq_ref = _run(False)
    _, out_fast, gq_fast = _run(True, params=params)
    assert float(np.max(np.abs(np.asarray(out_fast, np.float32) - np.asarray(out_ref, np.float32)))) < 1e-4
    assert cos_sim(gq_fast, gq_ref) > 0.9999


@pytest.mark.parametrize("equation", ["ikc,jkc->ijc", "kjc,kic->ijc"])
@pytest.mark.parametrize("fuse_weights,c_mid", [(False, 64), (True, 128)])
def test_triangle_multiplication_parity(equation, fuse_weights, c_mid):
    from bindcraft.af import accel
    from bindcraft.af.alphafold.model import modules

    rng = np.random.default_rng(7)
    n, c_in = 33, 128
    act_np = rng.standard_normal((n, n, c_in)).astype(np.float32) * 0.2
    mask_np = np.ones((n, n), dtype=np.float32)
    mask_np[29:, :] = 0.0
    mask_np[:, 29:] = 0.0
    cot_np = rng.standard_normal((n, n, c_in)).astype(np.float32) * 0.2

    def _run(fk: bool, params=None):
        cfg = ml_collections.ConfigDict({"equation": equation, "num_intermediate_channel": c_mid, "fuse_projection_weights": fuse_weights})
        gc = ml_collections.ConfigDict({"zero_init": False, "use_cueq": False, "fast_kernels": fk})
        t = hk.without_apply_rng(hk.transform(lambda x, m: modules.TriangleMultiplication(cfg, gc)(x, m)))
        x_j, m_j, cot_j = jnp.asarray(act_np, jnp.bfloat16), jnp.asarray(mask_np, jnp.bfloat16), jnp.asarray(cot_np, jnp.float32)
        with accel.fast_kernels_context(fk):
            if params is None:
                params = t.init(jax.random.PRNGKey(0), x_j, m_j)

            def loss_fn(x, p):
                with accel.fast_kernels_context(fk):
                    y = t.apply(p, x, m_j)
                return jnp.sum(y.astype(jnp.float32) * cot_j), y

            (_, out), (gx, _) = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True))(x_j, params)
        return params, out, gx

    params, out_ref, gx_ref = _run(False)
    _, out_fast, gx_fast = _run(True, params=params)
    assert bool(jnp.all(jnp.isfinite(out_fast))) and bool(jnp.all(jnp.isfinite(gx_fast)))
    assert float(np.max(np.abs(np.asarray(out_fast, np.float32) - np.asarray(out_ref, np.float32)))) < 5e-2
    assert cos_sim(gx_fast, gx_ref) > 0.995


@pytest.mark.parametrize("n_seq", [1, 4])
@pytest.mark.parametrize("mask_kind", ["float", "bool", "zero"])
def test_outer_product_mean_shallow_parity(n_seq, mask_kind):
    from bindcraft.af import accel
    from bindcraft.af.alphafold.model import modules

    rng = np.random.default_rng(13 + n_seq)
    n_res, c_m, c_z = 33, 64, 32
    act_np = rng.standard_normal((n_seq, n_res, c_m)).astype(np.float32) * 0.2
    mask_np = np.zeros((n_seq, n_res), np.float32) if mask_kind == "zero" else np.ones((n_seq, n_res), np.float32)
    if mask_kind != "zero":
        mask_np[:, 29:] = 0.0
    cot_np = rng.standard_normal((n_res, n_res, c_z)).astype(np.float32) * 0.2

    def _run(fk: bool, params=None):
        cfg = ml_collections.ConfigDict({"num_outer_channel": 16, "chunk_size": 16})
        gc = ml_collections.ConfigDict({"zero_init": False, "fast_kernels": fk})
        t = hk.without_apply_rng(hk.transform(lambda x, m: modules.OuterProductMean(cfg, gc, num_output_channel=c_z)(x, m)))
        x_j = jnp.asarray(act_np, jnp.bfloat16)
        m_j = jnp.asarray(mask_np > 0.5) if mask_kind == "bool" else jnp.asarray(mask_np, jnp.bfloat16)
        cot_j = jnp.asarray(cot_np, jnp.float32)
        with accel.fast_kernels_context(fk):
            if params is None:
                params = t.init(jax.random.PRNGKey(3), x_j, m_j)

            def loss_fn(x, p):
                with accel.fast_kernels_context(fk):
                    y = t.apply(p, x, m_j)
                return jnp.sum(y.astype(jnp.float32) * cot_j), y

            (_, out), (gx, _) = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True))(x_j, params)
        return params, out, gx

    params, out_ref, gx_ref = _run(False)
    _, out_fast, gx_fast = _run(True, params=params)
    assert bool(jnp.all(jnp.isfinite(out_fast))) and bool(jnp.all(jnp.isfinite(gx_fast)))
    assert float(np.max(np.abs(np.asarray(out_fast, np.float32) - np.asarray(out_ref, np.float32)))) < 5e-2
    assert cos_sim(out_fast, out_ref) > 0.999
    if mask_kind != "zero":
        assert cos_sim(gx_fast, gx_ref) > 0.995


@pytest.mark.parametrize("model_name", ["model_1_ptm", "model_1_multimer_v3"])
@pytest.mark.parametrize("multiple_chains,target_padding", [(False, 0), (True, 8)])
def test_monomer_input_indices_preserve_chain_gaps_across_padding(monkeypatch, model_name, multiple_chains, target_padding):
    from bindcraft import af2
    from bindcraft.loss import DesignLoss, plddt_loss
    from bindcraft.protein import Protein, ResidueFlags

    captures = []

    def _capture(indices, mask):
        captures.append((np.asarray(indices).copy(), np.asarray(mask).astype(bool)))

    def _runner(config, **kw):
        def _apply(params, key, inputs):
            jax.debug.callback(_capture, inputs["residue_index"], inputs["seq_mask"])
            length = inputs["aatype"].shape[0]
            return {
                "structure_module": {"final_atom_positions": jnp.zeros((length, 37, 3)), "final_atom_mask": jnp.ones((length, 37))},
                "predicted_lddt": {"logits": inputs["target_feat"][:, :1] * jnp.linspace(-2, 2, 50)},
            }
        return SimpleNamespace(config=config, apply=_apply)

    monkeypatch.setattr(af2.af_model, "RunModel", _runner)
    monkeypatch.setattr(af2.af_data, "get_model_haiku_params", lambda **kw: {})
    model = af2.AlphaFoldDesignModel(model_name, data_dir="fixture-only", num_recycle=0, dropout=False, length_bucket_size=4, target_pad_length=target_padding, attention_backend="chunked", subbatch_size=None)
    binder = Protein.empty(5, jax.random.PRNGKey(1)).replace(residue_index=jnp.asarray([3, 4, 9, 10, 11]))
    target = Protein.empty(4, jax.random.PRNGKey(2)).replace(residue_index=jnp.asarray([101, 102, 109, 110]), flags=jnp.full((4,), int(ResidueFlags.SEQUENCE), dtype=jnp.uint8))
    complex_ = {"binder": binder, **({"target_complex": target} if multiple_chains else {})}
    states = {"complex": complex_}
    losses = {"plddt_probe": DesignLoss(functools.partial(plddt_loss, prediction_state="complex", chain="binder"), 1.0, frozenset({"complex"}))}
    kw = dict(model=model_name, softmax_weight=1.0, one_hot_weight=0.0, temperature=1.0, logit_scale=2.0)

    fwd = model.predict(states, **kw)
    jax.block_until_ready(fwd["complex"].metrics)
    jax.effects_barrier()
    f_idx, f_mask = captures.pop()
    _, grads, loss = model.sequence_gradients(states, losses, **kw)
    jax.block_until_ready((grads, loss))
    jax.effects_barrier()
    g_idx, g_mask = captures.pop()
    expected = [0, 1, 6, 7, 8, 58, 59, 66, 67] if (model_name == "model_1_ptm" and multiple_chains) else ([3, 4, 9, 10, 11] + ([101, 102, 109, 110] if multiple_chains else []))
    np.testing.assert_array_equal(f_idx[f_mask], expected)
    np.testing.assert_array_equal(g_idx[g_mask], expected)
    assert len(f_idx) % 4 == 0 and (g_mask == 0).sum() >= 3

    # Three-chain padding preserves later chain breaks
    three = jax.jit(lambda x, m: af2.monomer_chain_break_indices((4, 4, 4), x, m))(
        jnp.asarray([10, 15, 16, 17, 80, 87, 88, 89, 100, 103, 104, 105]),
        jnp.asarray([1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0]),
    )
    np.testing.assert_array_equal(np.asarray(three)[[0, 1, 4, 5, 8, 9]], [0, 5, 55, 62, 112, 115])


def test_sharded_apply_aliasing_and_gradient_parity():
    from bindcraft.af.alphafold.model import mapping

    seen_same, seen_cross = [], []
    t_self = hk.transform(lambda x, b: mapping.inference_subbatch(lambda q, m, bb: (seen_same.append(q is m), (q + m) * 0.5 + bb[:, 0, :, :1])[1], 8, [x, x, b], [], low_memory=True))
    t_cross = hk.transform(lambda q, m: mapping.inference_subbatch(lambda a, b: (seen_cross.append(a is b), a + b)[1], 4, [q, m], [], low_memory=True))
    rng = jax.random.PRNGKey(0)
    x = jax.random.normal(rng, (20, 6, 4), jnp.float32)
    out_s = jax.jit(t_self.apply)(t_self.init(rng, x, jnp.zeros((20, 1, 1, 6))), rng, x, jnp.zeros((20, 1, 1, 6)))
    assert seen_same and all(seen_same)
    np.testing.assert_allclose(np.asarray(out_s), np.asarray(x), atol=1e-6)
    q, m = jnp.ones((10, 4)), jnp.ones((10, 4))
    out_c = jax.jit(t_cross.apply)(t_cross.init(rng, q, m), rng, q, m)
    assert seen_cross and not any(seen_cross)
    np.testing.assert_allclose(np.asarray(out_c), 2.0, atol=1e-6)

    def _fn(a, b, w):
        return jnp.sum(a * w, axis=-1, keepdims=True) + 0.3 * b

    for n in (16, 20):
        ts = hk.transform(lambda xx, ww: mapping.inference_subbatch(_fn, 8, [xx, xx], [ww], low_memory=True))
        tf = hk.transform(lambda xx, ww: mapping.inference_subbatch(_fn, 8, [xx, xx], [ww], low_memory=False))
        xx = jax.random.normal(rng, (n, 5), jnp.float32)
        ww = jax.random.normal(jax.random.PRNGKey(4), (1, 5), jnp.float32)
        ps, pf = ts.init(rng, xx, ww), tf.init(rng, xx, ww)
        vs, gs = jax.jit(jax.value_and_grad(lambda z: jnp.sum(ts.apply(ps, rng, z, ww) ** 2)))(xx)
        vf, gf = jax.jit(jax.value_and_grad(lambda z: jnp.sum(tf.apply(pf, rng, z, ww) ** 2)))(xx)
        np.testing.assert_allclose(float(vs), float(vf), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.asarray(gs), np.asarray(gf), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("opm_first,empty_extra_msa", [(False, False), (True, True)])
def test_evoformer_deterministic_zero_rng_and_active_dropout_parity(monkeypatch, opm_first, empty_extra_msa):
    from bindcraft.af.alphafold.model import config as af_config, modules, prng

    rng = np.random.default_rng(100 + int(opm_first) * 10 + int(empty_extra_msa))
    n_seq, n_res, c_m, c_z = 2, 6, 8, 8
    msa_j = jnp.asarray(rng.standard_normal((n_seq, n_res, c_m)).astype(np.float32) * 0.2)
    pair_j = jnp.asarray(rng.standard_normal((n_res, n_res, c_z)).astype(np.float32) * 0.2)
    msa_mask_j = jnp.zeros((n_seq, n_res)) if empty_extra_msa else jnp.ones((n_seq, n_res))
    pair_mask_j = jnp.ones((n_res, n_res))
    cfg = copy.deepcopy(af_config.CONFIG_MULTIMER.model.embeddings_and_evoformer.evoformer if opm_first else af_config.CONFIG.model.embeddings_and_evoformer.evoformer)
    cfg.msa_row_attention_with_pair_bias.num_head = cfg.msa_column_attention.num_head = cfg.triangle_attention_starting_node.num_head = cfg.triangle_attention_ending_node.num_head = 2
    cfg.msa_transition.num_intermediate_factor = cfg.pair_transition.num_intermediate_factor = 2
    cfg.outer_product_mean.num_outer_channel = 4
    cfg.outer_product_mean.chunk_size = cfg.triangle_multiplication_outgoing.num_intermediate_channel = cfg.triangle_multiplication_incoming.num_intermediate_channel = 8
    cfg.outer_product_mean.first = opm_first

    def _build(det: bool, empty: bool):
        gc = ml_collections.ConfigDict({
            "bfloat16": False, "bfloat16_output": False, "multimer_mode": False, "subbatch_size": None,
            "use_remat": False, "zero_init": False, "fast_kernels": False, "attention_backend": "stock",
            "use_cueq": False, "validation_mode": False, "empty_extra_msa": empty, "deterministic": det,
        })
        return hk.transform(lambda m, p, mm, pm, d: modules.EvoformerIteration(cfg, gc, is_extra_msa=empty_extra_msa)(activations={"msa": m, "pair": p}, masks={"msa": mm, "pair": pm}, use_dropout=d))

    params = copy.deepcopy(_build(False, False).init(jax.random.PRNGKey(0), msa_j, pair_j, msa_mask_j, pair_mask_j, jnp.asarray(False)))
    for k_mod, mp in params.items():
        if "outer_product_mean" in k_mod and "output_b" in mp:
            mp["output_b"] = jnp.linspace(-0.02, 0.03, c_z, dtype=jnp.float32)

    t_dyn, t_det = _build(False, empty_extra_msa), _build(True, empty_extra_msa)
    key = jax.random.PRNGKey(42)
    real_skip = prng.should_skip_dropout
    monkeypatch.setattr(prng, "should_skip_dropout", lambda *_a, **_kw: False)
    jit_stock = jax.jit(lambda *a: t_dyn.apply(*a))
    hlo_stock = jit_stock.lower(params, key, msa_j, pair_j, msa_mask_j, pair_mask_j, jnp.asarray(True)).as_text("hlo")
    out_sf = jit_stock(params, key, msa_j, pair_j, msa_mask_j, pair_mask_j, jnp.asarray(False))
    out_st = jit_stock(params, key, msa_j, pair_j, msa_mask_j, pair_mask_j, jnp.asarray(True))

    monkeypatch.setattr(prng, "should_skip_dropout", real_skip)
    jit_det = jax.jit(lambda *a: t_det.apply(*a))
    hlo_det = jit_det.lower(params, key, msa_j, pair_j, msa_mask_j, pair_mask_j, jnp.asarray(True)).as_text("hlo")
    assert not _has_rng_ops(hlo_det)
    out_det = jit_det(params, key, msa_j, pair_j, msa_mask_j, pair_mask_j, jnp.asarray(True))
    np.testing.assert_allclose(np.asarray(out_det["msa"]), np.asarray(out_sf["msa"]), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(out_det["pair"]), np.asarray(out_sf["pair"]), rtol=1e-5, atol=1e-5)
    jit_dyn = jax.jit(lambda *a: t_dyn.apply(*a))
    out_dt = jit_dyn(params, key, msa_j, pair_j, msa_mask_j, pair_mask_j, jnp.asarray(True))
    np.testing.assert_allclose(np.asarray(out_dt["pair"]), np.asarray(out_st["pair"]), rtol=1e-5, atol=1e-5)
    assert _count_bernoulli_calls(jit_dyn.lower(params, key, msa_j, pair_j, msa_mask_j, pair_mask_j, jnp.asarray(True)).as_text("hlo")) < _count_bernoulli_calls(hlo_stock)


@pytest.mark.parametrize("use_bf16,bf16_output", [(False, False), (True, True)])
def test_scan_recycles_and_zero_jvp_tracers_in_intermediate_recycles(use_bf16, bf16_output):
    from bindcraft.af2 import recycled_alphafold_outputs

    length = 8
    rep_dt = jnp.bfloat16 if (use_bf16 and bf16_output) else jnp.float32
    cfg = SimpleNamespace(model=SimpleNamespace(global_config=SimpleNamespace(bfloat16=use_bf16, bfloat16_output=bf16_output, use_dgram=False)))
    inter_ad, final_ad = [], []

    def _ad_count(tree) -> int:
        return sum(1 for x in jax.tree_util.tree_leaves(tree) if "JVPTracer" in type(x).__name__ or "LinearizeTracer" in type(x).__name__)

    def _mk(scale: float, tracker: list[int] | None):
        def _apply(params, key, batch):
            if tracker is not None:
                tracker.append(_ad_count((params, batch)))
            noise = jax.random.normal(key, (length, 4), dtype=jnp.float32) * 0.05
            pm = batch["prev"]["prev_msa_first_row"].astype(jnp.float32)
            pp = batch["prev"]["prev_pair"].astype(jnp.float32)
            px = batch["prev"]["prev_pos"].astype(jnp.float32)
            nm = (pm * 0.7 + noise + params["w"]).astype(rep_dt)
            npair = (pp * 0.5 + nm[:, None, :].astype(jnp.float32) * 0.25).astype(rep_dt)
            nx = px * 0.6 + scale * nm[:, None, :3].astype(jnp.float32)
            return {"prev": {"prev_msa_first_row": nm, "prev_pair": npair, "prev_pos": nx}, "structure_module": {"final_atom_positions": nx, "final_atom_mask": jnp.ones((length, 2))}}
        return SimpleNamespace(config=cfg, apply=_apply)

    params = {"w": jnp.linspace(-0.2, 0.2, length * 4, dtype=jnp.float32).reshape(length, 4)}
    inputs = {"prev": {"prev_msa_first_row": jnp.zeros((length, 4)), "prev_pair": jnp.zeros((length, length, 4)), "prev_pos": jnp.zeros((length, 2, 3))}}
    key = jax.random.PRNGKey(42)
    r_i, r_f = _mk(0.5, inter_ad), _mk(1.0, final_ad)
    out_u = jax.jit(lambda p: recycled_alphafold_outputs(r_f, p, key, inputs, num_recycle=2, recycle_runner=r_i, scan_recycles=False))(params)
    out_s = jax.jit(lambda p: recycled_alphafold_outputs(r_f, p, key, inputs, num_recycle=2, recycle_runner=r_i, scan_recycles=True))(params)
    tol = 5e-3 if (use_bf16 and bf16_output) else 1e-6
    np.testing.assert_allclose(np.asarray(out_s["structure_module"]["final_atom_positions"], np.float32), np.asarray(out_u["structure_module"]["final_atom_positions"], np.float32), rtol=0.0 if use_bf16 else 1e-6, atol=tol)

    inter_ad.clear(); final_ad.clear()
    vu, gu = jax.jit(jax.value_and_grad(lambda w: jnp.sum(recycled_alphafold_outputs(r_f, {"w": w}, key, inputs, num_recycle=2, recycle_runner=r_i, scan_recycles=False)["structure_module"]["final_atom_positions"].astype(jnp.float32) ** 2)))(params["w"])
    assert inter_ad == [0, 0] and len(final_ad) == 1 and final_ad[0] > 0
    vs, gs = jax.jit(jax.value_and_grad(lambda w: jnp.sum(recycled_alphafold_outputs(r_f, {"w": w}, key, inputs, num_recycle=2, recycle_runner=r_i, scan_recycles=True)["structure_module"]["final_atom_positions"].astype(jnp.float32) ** 2)))(params["w"])
    np.testing.assert_allclose(float(vs), float(vu), rtol=1e-2 if use_bf16 else 1e-5, atol=2e-2 if use_bf16 else 1e-5)
    np.testing.assert_allclose(np.asarray(gs, np.float32), np.asarray(gu, np.float32), rtol=1e-2 if use_bf16 else 1e-5, atol=2e-2 if use_bf16 else 1e-5)


@pytest.mark.slow
def test_structure_module_final_sidechain_and_ipa_hoist_parity(monkeypatch):
    from bindcraft.af.alphafold.model import folding_multimer

    # Isolate hoisting from fast IPA's separately tested FP32 reassociation on Metal.
    monkeypatch.setenv("TC2_METAL_FAST_IPA", "0")
    N, C_s, C_z = 8, 32, 16
    sm_cfg = ml_collections.ConfigDict({
        "num_layer": 3, "num_channel": C_s, "num_head": 4, "num_scalar_qk": 4, "num_point_qk": 2,
        "num_scalar_v": 4, "num_point_v": 2, "num_layer_in_transition": 2, "dropout": 0.0, "position_scale": 10.0,
        "sidechain": {"num_channel": 16, "num_residual_block": 1, "atom_clamp_distance": 10.0, "length_scale": 10.0},
    })
    gc_ref = ml_collections.ConfigDict({"zero_init": False, "bfloat16": False, "deterministic": True, "fast_kernels": False})
    gc_fast = ml_collections.ConfigDict({"zero_init": False, "bfloat16": False, "deterministic": True, "fast_kernels": True})
    t_ref = hk.transform(lambda r, b: folding_multimer.StructureModule(sm_cfg, gc_ref)(r, b))
    t_fast = hk.transform(lambda r, b: folding_multimer.StructureModule(sm_cfg, gc_fast)(r, b))
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(123), 3)
    reps = {"single": jax.random.normal(k1, (N, C_s), jnp.float32), "pair": jax.random.normal(k2, (N, N, C_z), jnp.float32)}
    batch = {"seq_mask": jnp.ones((N,), jnp.float32), "aatype": jnp.arange(N, dtype=jnp.int32) % 20, "use_dropout": False}
    params = t_ref.init(k3, reps, batch)
    with jax.default_matmul_precision("highest"):
        out_r, out_f = t_ref.apply(params, k3, reps, batch), t_fast.apply(params, k3, reps, batch)
        for key in ("final_atom_positions", "traj", "act"):
            np.testing.assert_allclose(np.asarray(out_r[key]), np.asarray(out_f[key]), atol=1e-5)
        gr = jax.grad(lambda r: jnp.sum(t_ref.apply(params, k3, r, batch)["final_atom_positions"]))(reps)
        gf = jax.grad(lambda r: jnp.sum(t_fast.apply(params, k3, r, batch)["final_atom_positions"]))(reps)
        np.testing.assert_allclose(np.asarray(gr["single"]), np.asarray(gf["single"]), rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(np.asarray(gr["pair"]), np.asarray(gf["pair"]), rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("model_name", ["model_1_multimer_v3", "model_1_ptm"])
def test_extra_msa_short_circuit_and_head_pruning_parity(model_name):
    params_dir = os.environ.get("BINDCRAFT_AF2_PARAMS", "")
    if not params_dir or not os.path.isdir(params_dir):
        pytest.skip("BINDCRAFT_AF2_PARAMS not set")
    from bindcraft.af.alphafold.model import config as af_config, data as af_data, model as af_model
    from bindcraft.af2 import alphafold_input_features, recycled_alphafold_outputs
    from bindcraft.protein import Protein, real_residue_weights

    params = af_data.get_model_haiku_params(model_name=model_name, data_dir=params_dir, fuse=True, bf16_residency=False)
    p = Protein.empty(32, jax.random.PRNGKey(5))
    feats = alphafold_input_features(p.sequence, p.sequence, p.atoms, p.atom_mask, p.residue_index, jnp.zeros((32,), jnp.int32), real_residue_weights(p.flags), p.flags, jnp.asarray(False))

    def _mk(empty: bool, prune: bool, inter: bool = False):
        cfg = copy.deepcopy(af_config.model_config(model_name))
        cfg.model.global_config.use_dgram = cfg.model.global_config.use_cueq = cfg.model.global_config.fast_kernels = False
        cfg.model.global_config.use_remat, cfg.model.global_config.bfloat16 = True, False
        cfg.model.global_config.subbatch_size, cfg.model.global_config.attention_backend = None, "stock"
        cfg.model.global_config.empty_extra_msa, cfg.model.num_recycle = empty, 0
        if prune and "masked_msa" in cfg.model.heads:
            cfg.model.heads.masked_msa.weight = 0.0
        if inter:
            for h in ("distogram", "predicted_lddt", "predicted_aligned_error", "experimentally_resolved"):
                if h in cfg.model.heads:
                    cfg.model.heads[h].weight = 0.0
        return af_model.RunModel(cfg, params=None, use_multimer="multimer" in model_name)

    key = jax.random.PRNGKey(99)
    with jax.default_matmul_precision("highest"):
        out_s = recycled_alphafold_outputs(_mk(False, False), params, key, feats, num_recycle=1)
        out_o = recycled_alphafold_outputs(_mk(True, True), params, key, feats, num_recycle=1, recycle_runner=_mk(True, True, True))
    assert float(np.max(np.abs(np.asarray(out_s["structure_module"]["final_atom_positions"], np.float32) - np.asarray(out_o["structure_module"]["final_atom_positions"], np.float32)))) < 1e-3
    assert float(np.max(np.abs(np.asarray(out_s["predicted_lddt"]["logits"], np.float32) - np.asarray(out_o["predicted_lddt"]["logits"], np.float32)))) < 1e-3


@pytest.mark.parametrize("model_name", ["model_1_multimer_v3", "model_1_ptm"])
def test_full_af2_padded_gradient_parity(model_name):
    params_dir = os.environ.get("BINDCRAFT_AF2_PARAMS", "")
    if not params_dir or not os.path.isdir(params_dir):
        pytest.skip("BINDCRAFT_AF2_PARAMS not set")
    from pathlib import Path
    from bindcraft.af import accel
    from bindcraft.af.alphafold.model import config as af_config, data as af_data, model as af_model
    from bindcraft.af2 import alphafold_input_features, monomer_chain_break_indices, padded_prediction_length, prepare_design_sequence_features, residue_chain_ids
    from bindcraft.protein import Protein, ResidueFlags, real_residue_weights
    from bindcraft.protein_preparation import initialize_design_trajectory
    from bindcraft.settings import build_design_settings, read_settings

    repo_root = Path(__file__).resolve().parents[1]
    ds = build_design_settings(read_settings(repo_root / "examples" / "pdl1.json", {"binder_lengths": [64, 64]}))
    init_states, _, _ = initialize_design_trajectory(ds, jax.random.PRNGKey(0))
    st_name = next(iter(init_states))
    target = init_states[st_name][f"target_{st_name}"]
    binder_len = 31
    b_src = Protein(target.sequence[:binder_len], target.atoms[:binder_len], target.atom_mask[:binder_len], target.flags[:binder_len], target.residue_index[:binder_len])
    binder = b_src.replace(sequence=(b_src.sequence.astype(jnp.float32) * 1.5).astype(jnp.float16), atoms=jnp.zeros_like(b_src.atoms), atom_mask=jnp.zeros_like(b_src.atom_mask), flags=jnp.full((binder_len,), int(ResidueFlags.DESIGN), dtype=jnp.uint8))
    b_pad = binder.padded_to(padded_prediction_length(len(binder), 32))
    seq = jnp.concatenate([b_pad.sequence, target.sequence], 0)
    atoms = jnp.concatenate([b_pad.atoms, target.atoms], 0)
    atom_mask = jnp.concatenate([b_pad.atom_mask, target.atom_mask], 0)
    flags = jnp.concatenate([b_pad.flags, target.flags], 0)
    res_idx = jnp.concatenate([b_pad.residue_index, target.residue_index], 0)
    chain_lengths = (len(b_pad), len(target))
    asym_id = residue_chain_ids(chain_lengths)
    seq_mask = real_residue_weights(flags)
    if "multimer" not in model_name:
        res_idx = monomer_chain_break_indices(chain_lengths, res_idx, seq_mask)
    params = af_data.get_model_haiku_params(model_name=model_name, data_dir=params_dir, fuse=True)
    single_w = jnp.asarray(np.random.default_rng(77).standard_normal((len(seq), 384)) * 0.01, jnp.float32) * seq_mask[:, None]
    active_attn = accel.supported_attention_backend("auto")

    def _evo(fk: bool):
        cfg = copy.deepcopy(af_config.model_config(model_name))
        cfg.model.global_config.use_dgram = cfg.model.global_config.use_cueq = False
        cfg.model.global_config.use_remat = cfg.model.global_config.bfloat16 = True
        cfg.model.global_config.subbatch_size = None
        cfg.model.global_config.attention_backend = active_attn if fk else "stock"
        cfg.model.global_config.fast_kernels = cfg.model.global_config.empty_extra_msa = fk
        cfg.model.num_recycle = 0
        runner = af_model.RunModel(cfg, params=None, return_representations=True, use_multimer="multimer" in model_name)

        def _fn(s):
            sf, sp = prepare_design_sequence_features(s, flags, jnp.asarray(1.0), jnp.asarray(0.0), jnp.asarray(1.0), jnp.asarray(2.0))
            out = runner.apply(params, jax.random.PRNGKey(0), alphafold_input_features(sf, sp, atoms, atom_mask, res_idx, asym_id, seq_mask, flags, jnp.asarray(False)))
            return jnp.sum(out["representations"]["single"].astype(jnp.float32) * single_w), out["representations"]["single"]

        (_, srep), grad = jax.jit(jax.value_and_grad(_fn, has_aux=True))(seq)
        return np.asarray(srep[:binder_len], np.float32), np.asarray(grad[:binder_len], np.float32), np.asarray(grad[binder_len : len(b_pad)], np.float32)

    s_ref, g_ref, _ = _evo(False)
    s_fast, g_fast, g_pad = _evo(True)
    assert np.all(np.isfinite(g_fast)) and float(np.max(np.abs(g_pad))) == 0.0
    assert float(np.linalg.norm(s_fast - s_ref) / (np.linalg.norm(s_ref) + 1e-8)) < 2e-2
    assert cos_sim(g_fast, g_ref) > 0.94
