# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
# Governed by the Ariax Bio Source-Available License 1.0 (see LICENSE).
"""Unit tests for Wave 2 Lane W2-A:
  1. W2-A1: Dead-dropout bypass on zero-rate modules and static dropout-off validation.
  2. W2-A2: TriMul PG4 post-transpose projection bias (zero [N*N, 4*C] pre-transpose broadcast/add,
     zero backward pad( ops, and forward+VJP parity for fused/unfused & outgoing/incoming).
"""
from __future__ import annotations

import copy
import re
from types import SimpleNamespace

import haiku as hk
import jax
import jax.numpy as jnp
import ml_collections
import numpy as np
import pytest

from bindcraft import _accel_cuda, _apple, af2
from bindcraft.af import accel
from bindcraft.af.alphafold.model import (
    config as af_config,
    folding,
    folding_multimer,
    geometry,
    modules,
    modules_multimer,
    prng,
    quat_affine,
    utils as af_utils,
)
from bindcraft.protein import ATOM_INDEX, Protein, ResidueFlags


def _has_rng_ops(hlo_text: str) -> bool:
    low = hlo_text.lower()
    return ("threefry" in low) or ("bernoulli" in low) or ("rng-bit-generator" in low)


def _count_bernoulli_calls(hlo_text: str) -> int:
    return sum("to_apply=_bernoulli" in line for line in hlo_text.splitlines())


def _tiny_evoformer_config(*, opm_first: bool = False, extra_msa: bool = False) -> ml_collections.ConfigDict:
    cfg = copy.deepcopy(
        af_config.CONFIG_MULTIMER.model.embeddings_and_evoformer.evoformer
        if opm_first
        else af_config.CONFIG.model.embeddings_and_evoformer.evoformer
    )
    cfg.msa_row_attention_with_pair_bias.num_head = 2
    cfg.msa_column_attention.num_head = 2
    cfg.msa_transition.num_intermediate_factor = 2
    cfg.outer_product_mean.num_outer_channel = 4
    cfg.outer_product_mean.chunk_size = 8
    cfg.pair_transition.num_intermediate_factor = 2
    cfg.triangle_attention_starting_node.num_head = 2
    cfg.triangle_attention_ending_node.num_head = 2
    cfg.triangle_multiplication_outgoing.num_intermediate_channel = 8
    cfg.triangle_multiplication_incoming.num_intermediate_channel = 8
    cfg.outer_product_mean.first = opm_first
    return cfg


def _tiny_global_config(*, deterministic: bool = False, empty_extra_msa: bool = False) -> ml_collections.ConfigDict:
    return ml_collections.ConfigDict({
        "bfloat16": False,
        "bfloat16_output": False,
        "multimer_mode": False,
        "subbatch_size": None,
        "use_remat": False,
        "zero_init": False,
        "fast_kernels": False,
        "attention_backend": "stock",
        "use_cueq": False,
        "validation_mode": False,
        "empty_extra_msa": empty_extra_msa,
        "deterministic": deterministic,
    })


def _make_protein(length: int, *, design: bool, seed: int = 0) -> Protein:
    key = jax.random.PRNGKey(seed)
    flag = int(ResidueFlags.DESIGN) if design else int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE)
    atoms = jax.random.normal(key, (length, len(ATOM_INDEX), 3), dtype=jnp.float32).astype(jnp.float16)
    atom_mask = jnp.ones((length, len(ATOM_INDEX)), dtype=bool)
    seq = jax.random.normal(jax.random.fold_in(key, 1), (length, 20), dtype=jnp.float32).astype(jnp.float16) * 0.05
    return Protein(
        sequence=seq,
        atoms=atoms,
        atom_mask=atom_mask,
        flags=jnp.full((length,), flag, dtype=jnp.uint8),
        residue_index=jnp.arange(1, length + 1, dtype=jnp.int32),
    )


# ---------------------------------------------------------------------------
# W2-A1: Zero-rate dead-dropout bypass & static dropout-off validation
# ---------------------------------------------------------------------------


def test_dropout_wrapper_zero_rate_emits_zero_rng_ops_even_with_traced_use_dropout_true(monkeypatch):
    """dropout_wrapper with dropout_rate=0.0 emits zero threefry/bernoulli even when use_dropout=jnp.asarray(True)."""
    monkeypatch.delenv("BC2_SKIP_DEAD_DROPOUT", raising=False)

    class _ScaleModule:
        def __init__(self, rate: float):
            self.config = ml_collections.ConfigDict({
                "dropout_rate": rate,
                "shared_dropout": True,
                "orientation": "per_row",
            })

        def __call__(self, act, mask):
            return act * 0.5 + mask[..., None] * 0.1

    gc_dyn = _tiny_global_config(deterministic=False)
    gc_det = _tiny_global_config(deterministic=True)
    x = jnp.linspace(-1.0, 1.0, 4 * 6 * 8, dtype=jnp.bfloat16).reshape(4, 6, 8)
    mask = jnp.ones((4, 6), dtype=jnp.bfloat16)
    key = jax.random.PRNGKey(7)

    # Zero-rate module with traced use_dropout=jnp.asarray(True) -> ZERO RNG ops in HLO!
    mod_zero = _ScaleModule(0.0)
    fn_zero = jax.jit(
        lambda a, m, k, ud: modules.dropout_wrapper(mod_zero, a, m, prng.SafeKey(k), gc_dyn, ud)
    )
    hlo_zero = fn_zero.lower(x, mask, key, jnp.asarray(True)).as_text("hlo")
    assert not _has_rng_ops(hlo_zero), f"Unexpected RNG op in zero-rate dropout_wrapper HLO:\n{hlo_zero}"

    # Positive control: BC2_SKIP_DEAD_DROPOUT=0 restores stock RNG emission on zero-rate module
    monkeypatch.setenv("BC2_SKIP_DEAD_DROPOUT", "0")
    fn_zero_stock = jax.jit(
        lambda a, m, k, ud: modules.dropout_wrapper(mod_zero, a, m, prng.SafeKey(k), gc_dyn, ud)
    )
    hlo_zero_stock = fn_zero_stock.lower(x, mask, key, jnp.asarray(True)).as_text("hlo")
    assert _has_rng_ops(hlo_zero_stock), "Positive control: stock path should emit RNG ops"
    out_stock = fn_zero_stock(x, mask, key, jnp.asarray(True))
    monkeypatch.delenv("BC2_SKIP_DEAD_DROPOUT", raising=False)
    out_bypass = fn_zero(x, mask, key, jnp.asarray(True))
    assert out_bypass.dtype == out_stock.dtype == jnp.bfloat16
    np.testing.assert_array_equal(np.asarray(out_bypass), np.asarray(out_stock))

    # Nonzero-rate module with static Python/NumPy False or gc.deterministic=True -> ZERO RNG ops!
    mod_active = _ScaleModule(0.25)
    for static_false in (False, np.bool_(False)):
        fn_static = jax.jit(
            lambda a, m, k, _ud=static_false: modules.dropout_wrapper(mod_active, a, m, prng.SafeKey(k), gc_dyn, _ud)
        )
        hlo_static = fn_static.lower(x, mask, key).as_text("hlo")
        assert not _has_rng_ops(hlo_static), f"Unexpected RNG op for static use_dropout={static_false!r}"

    fn_det = jax.jit(
        lambda a, m, k, ud: modules.dropout_wrapper(mod_active, a, m, prng.SafeKey(k), gc_det, ud)
    )
    hlo_det = fn_det.lower(x, mask, key, jnp.asarray(True)).as_text("hlo")
    assert not _has_rng_ops(hlo_det), f"Unexpected RNG op for gc.deterministic=True:\n{hlo_det}"

    # Traced jnp.asarray(False) must NEVER raise ConcretizationTypeError!
    fn_traced = jax.jit(
        lambda a, m, k, ud: modules.dropout_wrapper(mod_active, a, m, prng.SafeKey(k), gc_dyn, ud)
    )
    out_traced_false = fn_traced(x, mask, key, jnp.asarray(False))
    out_det = fn_det(x, mask, key, jnp.asarray(False))
    np.testing.assert_array_equal(np.asarray(out_traced_false), np.asarray(out_det))


@pytest.mark.parametrize("opm_first", [False, True])
@pytest.mark.parametrize("is_extra_msa,empty_extra_msa", [(False, False), (True, False), (True, True)])
def test_evoformer_iteration_deterministic_zero_rng_and_active_same_seed_exact_parity(
    monkeypatch, opm_first: bool, is_extra_msa: bool, empty_extra_msa: bool
):
    """EvoformerIteration: gc.deterministic=True emits 0 RNG ops & matches stock dropout=False;
    active dropout=True produces bit-identical output vs stock (exact PRNG slot parity)."""
    rng = np.random.default_rng(100 + int(opm_first) * 10 + int(is_extra_msa) * 2 + int(empty_extra_msa))
    n_seq, n_res, c_m, c_z = 2, 6, 8, 8
    msa_j = jnp.asarray(rng.standard_normal((n_seq, n_res, c_m)).astype(np.float32) * 0.2)
    pair_j = jnp.asarray(rng.standard_normal((n_res, n_res, c_z)).astype(np.float32) * 0.2)
    msa_mask_j = (
        jnp.zeros((n_seq, n_res), dtype=jnp.float32)
        if empty_extra_msa
        else jnp.ones((n_seq, n_res), dtype=jnp.float32)
    )
    pair_mask_j = jnp.ones((n_res, n_res), dtype=jnp.float32)

    cfg = _tiny_evoformer_config(opm_first=opm_first, extra_msa=is_extra_msa)

    def _build(deterministic: bool, empty_extra: bool):
        gc = _tiny_global_config(deterministic=deterministic, empty_extra_msa=empty_extra)

        def fwd(msa, pair, msa_mask, pair_mask, use_dropout):
            return modules.EvoformerIteration(cfg, gc, is_extra_msa=is_extra_msa)(
                activations={"msa": msa, "pair": pair},
                masks={"msa": msa_mask, "pair": pair_mask},
                use_dropout=use_dropout,
            )

        return hk.transform(fwd)

    t_init = _build(deterministic=False, empty_extra=False)
    params = t_init.init(jax.random.PRNGKey(0), msa_j, pair_j, msa_mask_j, pair_mask_j, jnp.asarray(False))
    # Give outer_product_mean.output_b a nonzero bias to verify empty_extra_msa preserves output_b / 1e-3!
    params = copy.deepcopy(params)
    for mod_name, mod_params in params.items():
        if "outer_product_mean" in mod_name and "output_b" in mod_params:
            mod_params["output_b"] = jnp.linspace(-0.02, 0.03, c_z, dtype=jnp.float32)

    t_dyn = _build(deterministic=False, empty_extra=empty_extra_msa)
    t_det = _build(deterministic=True, empty_extra=empty_extra_msa)
    apply_key = jax.random.PRNGKey(42)

    # 1. Stock baseline with BC2_SKIP_DEAD_DROPOUT=0 (distinct lambda to prevent JAX lu.cache reuse)
    monkeypatch.setenv("BC2_SKIP_DEAD_DROPOUT", "0")
    jit_stock = jax.jit(lambda *a: t_dyn.apply(*a))
    hlo_stock_true = jit_stock.lower(params, apply_key, msa_j, pair_j, msa_mask_j, pair_mask_j, jnp.asarray(True)).as_text("hlo")
    out_stock_false_eager = t_dyn.apply(params, apply_key, msa_j, pair_j, msa_mask_j, pair_mask_j, jnp.asarray(False))
    out_stock_true_eager = t_dyn.apply(params, apply_key, msa_j, pair_j, msa_mask_j, pair_mask_j, jnp.asarray(True))
    out_stock_false = jit_stock(params, apply_key, msa_j, pair_j, msa_mask_j, pair_mask_j, jnp.asarray(False))
    out_stock_true = jit_stock(params, apply_key, msa_j, pair_j, msa_mask_j, pair_mask_j, jnp.asarray(True))

    # 2. W2-A1 enabled: gc.deterministic=True -> ZERO RNG ops in HLO & exact match with stock dropout=False
    monkeypatch.delenv("BC2_SKIP_DEAD_DROPOUT", raising=False)
    jit_det = jax.jit(lambda *a: t_det.apply(*a))
    hlo_det = jit_det.lower(params, apply_key, msa_j, pair_j, msa_mask_j, pair_mask_j, jnp.asarray(True)).as_text("hlo")
    assert not _has_rng_ops(hlo_det), f"Expected 0 RNG ops in deterministic EvoformerIteration HLO:\n{hlo_det}"
    out_det_eager = t_det.apply(params, apply_key, msa_j, pair_j, msa_mask_j, pair_mask_j, jnp.asarray(True))
    np.testing.assert_array_equal(np.asarray(out_det_eager["msa"]), np.asarray(out_stock_false_eager["msa"]))
    np.testing.assert_array_equal(np.asarray(out_det_eager["pair"]), np.asarray(out_stock_false_eager["pair"]))
    out_det = jit_det(params, apply_key, msa_j, pair_j, msa_mask_j, pair_mask_j, jnp.asarray(True))
    # Under XLA JIT, removing dead dropout allows FMA fusion into the residual add (<= 2 FP32 ULP).
    np.testing.assert_allclose(np.asarray(out_det["msa"]), np.asarray(out_stock_false["msa"]), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(out_det["pair"]), np.asarray(out_stock_false["pair"]), rtol=1e-5, atol=1e-5)

    # Verify empty_extra_msa still preserves the output_b / 1e-3 residual (i.e. didn't skip OPM residual!)
    if empty_extra_msa:
        t_full_ref = _build(deterministic=True, empty_extra=False)
        out_full_ref = jax.jit(lambda *a: t_full_ref.apply(*a))(params, apply_key, msa_j, pair_j, msa_mask_j, pair_mask_j, jnp.asarray(False))
        np.testing.assert_allclose(np.asarray(out_det["pair"]), np.asarray(out_full_ref["pair"]), rtol=1e-5, atol=1e-5)

    # 3. W2-A1 enabled: gc.deterministic=False + active dropout=True -> EXACT bit-identical same-seed parity!
    jit_dyn = jax.jit(lambda *a: t_dyn.apply(*a))
    hlo_dyn_true = jit_dyn.lower(params, apply_key, msa_j, pair_j, msa_mask_j, pair_mask_j, jnp.asarray(True)).as_text("hlo")
    out_dyn_true_eager = t_dyn.apply(params, apply_key, msa_j, pair_j, msa_mask_j, pair_mask_j, jnp.asarray(True))
    out_dyn_true = jit_dyn(params, apply_key, msa_j, pair_j, msa_mask_j, pair_mask_j, jnp.asarray(True))
    # Confirm active dropout actually perturbed outputs (non-vacuous PRNG check!)
    assert not np.array_equal(np.asarray(out_dyn_true_eager["pair"]), np.asarray(out_stock_false_eager["pair"]))
    # Exact bit-identical same-seed parity vs stock in eager (exact PRNG slot consumption) & FMA-level in JIT!
    np.testing.assert_array_equal(np.asarray(out_dyn_true_eager["msa"]), np.asarray(out_stock_true_eager["msa"]))
    np.testing.assert_array_equal(np.asarray(out_dyn_true_eager["pair"]), np.asarray(out_stock_true_eager["pair"]))
    np.testing.assert_allclose(np.asarray(out_dyn_true["msa"]), np.asarray(out_stock_true["msa"]), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(out_dyn_true["pair"]), np.asarray(out_stock_true["pair"]), rtol=1e-5, atol=1e-5)
    # Zero-rate modules were bypassed -> exact expected drop in bernoulli calls (9->5 full, 6->4 empty_extra_msa)!
    expected_stock_b = 6 if empty_extra_msa else 9
    expected_opt_b = 4 if empty_extra_msa else 5
    assert _count_bernoulli_calls(hlo_stock_true) == expected_stock_b
    assert _count_bernoulli_calls(hlo_dyn_true) == expected_opt_b


@pytest.mark.parametrize("multimer_fold", [False, True])
def test_folding_and_template_deterministic_zero_rng_and_active_parity(monkeypatch, multimer_fold: bool):
    """folding/folding_multimer FoldIteration and Template stacks emit 0 RNG ops when deterministic=True
    and match stock bit-identically under active dropout=True."""
    rng = np.random.default_rng(200 + int(multimer_fold))
    n_res, c_s, c_z = 6, 16, 8
    act_1d = jnp.asarray(rng.standard_normal((n_res, c_s)).astype(np.float32) * 0.2)
    act_2d = jnp.asarray(rng.standard_normal((n_res, n_res, c_z)).astype(np.float32) * 0.2)
    seq_mask = jnp.ones((n_res, 1), dtype=jnp.float32)
    aatype = jnp.zeros((n_res,), dtype=jnp.int32)

    sm_cfg = copy.deepcopy(
        af_config.CONFIG_MULTIMER.model.heads.structure_module
        if multimer_fold
        else af_config.CONFIG.model.heads.structure_module
    )
    sm_cfg.num_channel = c_s
    sm_cfg.num_head = 2
    sm_cfg.num_scalar_qk = 4
    sm_cfg.num_scalar_v = 4
    sm_cfg.num_point_qk = 2
    sm_cfg.num_point_v = 2
    sm_cfg.sidechain.num_channel = 8
    sm_cfg.sidechain.num_residual_block = 1

    def _build_fold(deterministic: bool):
        gc = _tiny_global_config(deterministic=deterministic)

        def fwd(s, z, ud):
            if multimer_fold:
                acts = {"act": s, "rigid": geometry.Rigid3Array.identity((n_res,))}
                new_acts, _ = folding_multimer.FoldIteration(sm_cfg, gc)(
                    acts,
                    aatype=aatype,
                    sequence_mask=seq_mask,
                    update_rigid=True,
                    initial_act=s,
                    use_dropout=ud,
                    static_feat_2d=z,
                )
                return new_acts["act"]
            else:
                acts = {"act": s, "affine": quat_affine.QuatAffine.from_tensor(
                    jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), (n_res, 7))
                ).to_tensor()}
                new_acts, _ = folding.FoldIteration(sm_cfg, gc)(
                    acts,
                    sequence_mask=seq_mask,
                    update_affine=True,
                    initial_act=s,
                    use_dropout=ud,
                    static_feat_2d=z,
                    aatype=aatype,
                )
                return new_acts["act"]

        return hk.transform(fwd)

    t_dyn = _build_fold(False)
    t_det = _build_fold(True)
    params = t_dyn.init(jax.random.PRNGKey(1), act_1d, act_2d, jnp.asarray(False))
    key = jax.random.PRNGKey(99)

    monkeypatch.setenv("BC2_SKIP_DEAD_DROPOUT", "0")
    out_stock_false_eager = t_dyn.apply(params, key, act_1d, act_2d, jnp.asarray(False))
    out_stock_true_eager = t_dyn.apply(params, key, act_1d, act_2d, jnp.asarray(True))
    out_stock_false = jax.jit(lambda *a: t_dyn.apply(*a))(params, key, act_1d, act_2d, jnp.asarray(False))
    out_stock_true = jax.jit(lambda *a: t_dyn.apply(*a))(params, key, act_1d, act_2d, jnp.asarray(True))

    monkeypatch.delenv("BC2_SKIP_DEAD_DROPOUT", raising=False)
    jit_det = jax.jit(lambda *a: t_det.apply(*a))
    hlo_det = jit_det.lower(params, key, act_1d, act_2d, jnp.asarray(True)).as_text("hlo")
    assert not _has_rng_ops(hlo_det), f"Expected 0 RNG ops in deterministic FoldIteration:\n{hlo_det}"
    out_det_eager = t_det.apply(params, key, act_1d, act_2d, jnp.asarray(True))
    np.testing.assert_array_equal(np.asarray(out_det_eager), np.asarray(out_stock_false_eager))
    out_det = jit_det(params, key, act_1d, act_2d, jnp.asarray(True))
    np.testing.assert_allclose(np.asarray(out_det), np.asarray(out_stock_false), rtol=1e-5, atol=1e-5)

    out_dyn_true_eager = t_dyn.apply(params, key, act_1d, act_2d, jnp.asarray(True))
    out_dyn_true = jax.jit(lambda *a: t_dyn.apply(*a))(params, key, act_1d, act_2d, jnp.asarray(True))
    assert not np.array_equal(np.asarray(out_dyn_true_eager), np.asarray(out_stock_false_eager))
    np.testing.assert_array_equal(np.asarray(out_dyn_true_eager), np.asarray(out_stock_true_eager))
    np.testing.assert_array_equal(np.asarray(out_dyn_true), np.asarray(out_stock_true))

    # Also check TemplatePairStack (monomer) & TemplateEmbeddingIteration (multimer) deterministic=True -> 0 RNG ops
    tpl_cfg = copy.deepcopy(
        af_config.CONFIG_MULTIMER.model.embeddings_and_evoformer.template.template_pair_stack
        if multimer_fold
        else af_config.CONFIG.model.embeddings_and_evoformer.template.template_pair_stack
    )
    tpl_cfg.num_block = 2
    tpl_cfg.triangle_attention_starting_node.num_head = 2
    tpl_cfg.triangle_attention_starting_node.key_dim = 8
    tpl_cfg.triangle_attention_starting_node.value_dim = 8
    tpl_cfg.triangle_attention_ending_node.num_head = 2
    tpl_cfg.triangle_attention_ending_node.key_dim = 8
    tpl_cfg.triangle_attention_ending_node.value_dim = 8
    tpl_cfg.triangle_multiplication_outgoing.num_intermediate_channel = 8
    tpl_cfg.triangle_multiplication_incoming.num_intermediate_channel = 8
    pair_mask = jnp.ones((n_res, n_res), dtype=jnp.float32)

    def _build_tpl(deterministic: bool):
        gc = _tiny_global_config(deterministic=deterministic)

        def fwd(z, m, ud):
            if multimer_fold:
                return modules_multimer.TemplateEmbeddingIteration(tpl_cfg, gc)(z, m, use_dropout=ud)
            return modules.TemplatePairStack(tpl_cfg, gc)(z, m, use_dropout=ud)

        return hk.transform(fwd)

    tt_dyn = _build_tpl(False)
    tt_det = _build_tpl(True)
    tp = tt_dyn.init(jax.random.PRNGKey(2), act_2d, pair_mask, jnp.asarray(False))
    hlo_tpl_det = jax.jit(lambda *a: tt_det.apply(*a)).lower(tp, key, act_2d, pair_mask, jnp.asarray(True)).as_text("hlo")
    assert not _has_rng_ops(hlo_tpl_det), f"Expected 0 RNG ops in deterministic Template stack:\n{hlo_tpl_det}"

    monkeypatch.setenv("BC2_SKIP_DEAD_DROPOUT", "0")
    hlo_tpl_stock = jax.jit(lambda *a: tt_dyn.apply(*a)).lower(tp, key, act_2d, pair_mask, jnp.asarray(True)).as_text("hlo")
    tpl_stock_true_eager = tt_dyn.apply(tp, key, act_2d, pair_mask, jnp.asarray(True))
    monkeypatch.delenv("BC2_SKIP_DEAD_DROPOUT", raising=False)
    hlo_tpl_opt = jax.jit(lambda *a: tt_dyn.apply(*a)).lower(tp, key, act_2d, pair_mask, jnp.asarray(True)).as_text("hlo")
    tpl_dyn_true_eager = tt_dyn.apply(tp, key, act_2d, pair_mask, jnp.asarray(True))
    np.testing.assert_array_equal(np.asarray(tpl_dyn_true_eager), np.asarray(tpl_stock_true_eager))
    # pair_transition has dropout_rate=0.0 -> 5->4 bernoulli calls per block!
    assert _count_bernoulli_calls(hlo_tpl_stock) == 5
    assert _count_bernoulli_calls(hlo_tpl_opt) == 4


def test_alphafold_design_model_static_no_dropout_cache_keys_and_zero_design_recompile(monkeypatch):
    """Validation model sets deterministic=True on main + recycle runners when dropout=False,
    separates explicit dropout=True into distinct cache/exec keys with deterministic=False,
    respects fast_kernels and BC2_SKIP_DEAD_DROPOUT, and design model stays dynamic (0 recompile on True->False)."""
    monkeypatch.delenv("BC2_SKIP_DEAD_DROPOUT", raising=False)

    created_configs: list[tuple[bool, bool, bool]] = []  # (validation_mode, intermediate_remat_off, deterministic)
    apply_log: list[tuple[bool, bool]] = []  # (runner_deterministic, is_recycle_style)

    def _mock_run_model(config, **kwargs):
        gc = config.model.global_config
        det = bool(gc.get("deterministic", False))
        created_configs.append((bool(gc.validation_mode), bool(gc.use_remat), det))

        def apply(params, key, inputs):
            apply_log.append((det, bool(inputs["use_dropout"].shape == ())))
            length = int(inputs["aatype"].shape[0])
            # Encode runner deterministic flag & dynamic use_dropout into output so tests can observe both!
            flag_val = jnp.where(det, 10.0, jnp.where(inputs["use_dropout"], 2.0, 1.0))
            pos = jnp.full((length, len(ATOM_INDEX), 3), flag_val, dtype=jnp.float32)
            return {
                "structure_module": {
                    "final_atom_positions": pos,
                    "final_atom_mask": jnp.ones((length, len(ATOM_INDEX)), dtype=jnp.float32),
                },
                "predicted_lddt": {"logits": jnp.zeros((length, 50), dtype=jnp.float32)},
                "prev": {
                    "prev_msa_first_row": jnp.zeros((length, 256), dtype=jnp.float32),
                    "prev_pair": jnp.zeros((length, length, 128), dtype=jnp.float32),
                    "prev_pos": pos,
                },
            }

        return SimpleNamespace(config=config, apply=apply)

    monkeypatch.setattr(af2.af_model, "RunModel", _mock_run_model)
    monkeypatch.setattr(af2.af_data, "get_model_haiku_params", lambda **kwargs: {})

    states = {"complex": {"binder": _make_protein(8, design=True, seed=3)}}

    # 1. Validation model (is_validation=True, dropout=False, fast_kernels=True, num_recycle=2):
    val_model = af2.AlphaFoldDesignModel(
        "model_1_multimer_v3",
        data_dir="fixture-only",
        num_recycle=2,
        dropout=False,
        length_bucket_size=8,
        attention_backend="chunked",
        subbatch_size=None,
        fast_kernels=True,
        is_validation=True,
    )
    fam = val_model.model_families["model_1_multimer_v3"]
    r_val_main = val_model._alphafold_runner(fam, None, intermediate_recycle=False)
    r_val_rec = val_model._alphafold_runner(fam, None, intermediate_recycle=True)
    assert bool(r_val_main.config.model.global_config.deterministic) is True
    assert bool(r_val_rec.config.model.global_config.deterministic) is True

    # Default predict (dropout=False) uses static_no_dropout=True on BOTH main and recycle runners
    apply_log.clear()
    out_val_off = val_model.predict(states, model="model_1_multimer_v3")
    assert float(out_val_off["complex"].protein_complex["binder"].atoms[0, 0, 0]) == pytest.approx(10.0)
    assert len(apply_log) >= 2 and all(det for det, _ in apply_log)
    assert len(val_model.prediction_compile_cache.compiled_functions) == 1
    assert len(val_model.prediction_executables.compiled_functions) == 1
    assert val_model.has_in_memory_prediction_shape("model_1_multimer_v3", 8) is True
    assert val_model.has_in_memory_prediction_shape("model_1_multimer_v3", 8, dropout=True) is False

    # Explicit predict(..., dropout=True) on validation model MUST NOT reuse deterministic=True runner!
    apply_log.clear()
    out_val_on = val_model.predict(states, model="model_1_multimer_v3", dropout=True)
    assert float(out_val_on["complex"].protein_complex["binder"].atoms[0, 0, 0]) == pytest.approx(2.0)
    assert len(apply_log) >= 2 and all(not det for det, _ in apply_log)
    assert len(val_model.prediction_compile_cache.compiled_functions) == 2
    assert len(val_model.prediction_executables.compiled_functions) == 2
    assert val_model.has_in_memory_prediction_shape("model_1_multimer_v3", 8, dropout=True) is True

    # Mutating val_model.dropout = True hits the non-deterministic cached executable (zero third compile!)
    val_model.dropout = True
    out_val_mut = val_model.predict(states, model="model_1_multimer_v3")
    assert float(out_val_mut["complex"].protein_complex["binder"].atoms[0, 0, 0]) == pytest.approx(2.0)
    assert len(val_model.prediction_compile_cache.compiled_functions) == 2
    assert len(val_model.prediction_executables.compiled_functions) == 2
    val_model.dropout = False

    # Verify BOTH main and recycle runners exist for static_no_dropout=False with deterministic=False
    r_val_main_dyn = val_model._alphafold_runner(fam, None, intermediate_recycle=False, static_no_dropout=False)
    r_val_rec_dyn = val_model._alphafold_runner(fam, None, intermediate_recycle=True, static_no_dropout=False)
    assert bool(r_val_main_dyn.config.model.global_config.deterministic) is False
    assert bool(r_val_rec_dyn.config.model.global_config.deterministic) is False
    assert r_val_main_dyn is not r_val_main
    assert r_val_rec_dyn is not r_val_rec

    # 2. Validation model with fast_kernels=False keeps deterministic=False
    val_slow = af2.AlphaFoldDesignModel(
        "model_1_multimer_v3",
        data_dir="fixture-only",
        num_recycle=1,
        dropout=False,
        length_bucket_size=8,
        attention_backend="chunked",
        subbatch_size=None,
        fast_kernels=False,
        is_validation=True,
    )
    assert bool(val_slow._alphafold_runner(fam, None).config.model.global_config.deterministic) is False
    assert bool(val_slow._alphafold_runner(fam, None, intermediate_recycle=True).config.model.global_config.deterministic) is False

    # 3. Escape hatch BC2_SKIP_DEAD_DROPOUT=0 / "false" disables static_no_dropout even on fast validation model
    for off_val in ("0", "false"):
        monkeypatch.setenv("BC2_SKIP_DEAD_DROPOUT", off_val)
        val_disabled = af2.AlphaFoldDesignModel(
            "model_1_multimer_v3",
            data_dir="fixture-only",
            num_recycle=1,
            dropout=False,
            length_bucket_size=8,
            attention_backend="chunked",
            subbatch_size=None,
            fast_kernels=True,
            is_validation=True,
        )
        assert bool(val_disabled._alphafold_runner(fam, None).config.model.global_config.deterministic) is False
        assert bool(val_disabled._alphafold_runner(fam, None, intermediate_recycle=True).config.model.global_config.deterministic) is False
    monkeypatch.delenv("BC2_SKIP_DEAD_DROPOUT", raising=False)

    # 4. Design model (is_validation=False) stays dynamic across dropout=True -> False (ZERO recompile!)
    design_model = af2.AlphaFoldDesignModel(
        "model_1_multimer_v3",
        data_dir="fixture-only",
        num_recycle=1,
        dropout=True,
        length_bucket_size=8,
        attention_backend="chunked",
        subbatch_size=None,
        fast_kernels=True,
        is_validation=False,
    )
    assert bool(design_model._alphafold_runner(fam, None).config.model.global_config.deterministic) is False
    assert bool(design_model._alphafold_runner(fam, None, intermediate_recycle=True).config.model.global_config.deterministic) is False

    out_des_true = design_model.predict(states, model="model_1_multimer_v3")
    assert float(out_des_true["complex"].protein_complex["binder"].atoms[0, 0, 0]) == pytest.approx(2.0)
    assert len(design_model.prediction_compile_cache.compiled_functions) == 1
    assert len(design_model.prediction_executables.compiled_functions) == 1

    # Mutate design_model.dropout True -> False (just like trajectory.py does!) -> ZERO recompile!
    design_model.dropout = False
    out_des_false = design_model.predict(states, model="model_1_multimer_v3")
    assert float(out_des_false["complex"].protein_complex["binder"].atoms[0, 0, 0]) == pytest.approx(1.0)
    assert len(design_model.prediction_compile_cache.compiled_functions) == 1
    assert len(design_model.prediction_executables.compiled_functions) == 1
    assert bool(design_model._alphafold_runner(fam, None).config.model.global_config.deterministic) is False


# ---------------------------------------------------------------------------
# W2-A2: TriMul PG4 post-transpose projection bias
# ---------------------------------------------------------------------------


def _cos_sim(a, b) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    if denom == 0.0:
        return 1.0 if np.allclose(af, bf) else 0.0
    return float(np.dot(af, bf) / denom)


def _find_packed_pg4_dot_name(hlo_text: str, n2: int, four_c: int) -> str | None:
    pat = re.compile(rf"^\s*([\w.\-]+)\s*=\s*(?:bf16|f16|f32)\[{n2},{four_c}\]\{{[^}}]+\}}\s+dot\(")
    for line in hlo_text.splitlines():
        m = pat.match(line)
        if m:
            return m.group(1)
    return None


@pytest.mark.parametrize("fuse_projection_weights", [True, False])
@pytest.mark.parametrize("equation", ["ikc,jkc->ijc", "kjc,kic->ijc"])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
def test_cuda_tri_mul_post_bias_hlo_zero_pad_and_vjp_parity(
    monkeypatch, fuse_projection_weights: bool, equation: str, dtype
):
    """cuda_tri_mul_forward post-transpose bias eliminates [N*N, 4*C] broadcast/add before transpose,
    keeps 0 pad( ops in backward HLO, preserves dtype, and matches stock fwd + activation/param VJP."""
    monkeypatch.setattr(_apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(_accel_cuda, "is_cuda_backend", lambda: True)
    monkeypatch.setenv("BC2_CUDA_TRI_MUL_IMPL", "pg4")
    monkeypatch.delenv("BC2_CUDA_TRI_MUL", raising=False)
    monkeypatch.delenv("BC2_CUDA_TRIMUL_POST_BIAS", raising=False)

    called = []
    orig_cuda_tm = _accel_cuda.cuda_tri_mul_forward

    def _spy_cuda_tm(tm_module, left_act, left_mask):
        out = orig_cuda_tm(tm_module, left_act, left_mask)
        assert out is not None
        called.append(True)
        return out

    monkeypatch.setattr(_accel_cuda, "cuda_tri_mul_forward", _spy_cuda_tm)

    rng = np.random.default_rng(
        500 + int(fuse_projection_weights) * 31 + (17 if equation.startswith("ikc") else 29) + (0 if dtype == jnp.bfloat16 else 7)
    )
    n, c_in, c_mid = 16, 32, 24
    # Strictly asymmetric pair input to catch any outgoing/incoming or transpose swap bugs!
    x_np = rng.standard_normal((n, n, c_in)).astype(np.float32) * 0.25
    x_np += np.linspace(-0.4, 0.4, n, dtype=np.float32)[:, None, None]
    x_np -= np.linspace(-0.2, 0.5, n, dtype=np.float32)[None, :, None]
    assert not np.allclose(x_np, np.transpose(x_np, (1, 0, 2)))

    # Partial mask: full dead rows+cols in bf16 (AF2 padding contract); partial non-all-zero mask in f16
    # (in f16, all-zero rows cause stock & fast LayerNorm backward rsqrt(0 + 1e-5)^3 > 65504 to overflow).
    mask_np = np.ones((n, n), dtype=np.float32)
    if dtype == jnp.bfloat16:
        mask_np[-3:, :] = 0.0
        mask_np[:, -3:] = 0.0
    else:
        mask_np[-3:, 4:10] = 0.0
        mask_np[4:10, -3:] = 0.0
    mask_np[2, 5:8] = 0.0
    cot_np = rng.standard_normal((n, n, c_in)).astype(np.float32) * 0.3

    cfg = ml_collections.ConfigDict({
        "equation": equation,
        "fuse_projection_weights": fuse_projection_weights,
        "num_intermediate_channel": c_mid,
    })

    def _build_fn(fast_kernels: bool):
        gc = ml_collections.ConfigDict({
            "zero_init": False,
            "fast_kernels": fast_kernels,
            "use_cueq": False,
            "validation_mode": False,
        })

        def fwd(act, mask):
            if dtype == jnp.bfloat16:
                with af_utils.bfloat16_context():
                    return modules.TriangleMultiplication(cfg, gc)(act, mask)
            return modules.TriangleMultiplication(cfg, gc)(act, mask)

        return hk.without_apply_rng(hk.transform(fwd))

    t_ref = _build_fn(False)
    t_fast = _build_fn(True)

    x_j = jnp.asarray(x_np, dtype=dtype)
    m_j = jnp.asarray(mask_np, dtype=dtype)
    cot_j = jnp.asarray(cot_np, dtype=jnp.float32)

    with accel.fast_kernels_context(False):
        params = t_ref.init(jax.random.PRNGKey(13), x_j, m_j)

    # Populate distinct nonzero biases on every projection/gate linear so any [LP, RP, LG, RG]
    # packing or bias-broadcast mismatch fails parity immediately!
    params = copy.deepcopy(params)
    for mod_name, mod_params in params.items():
        if "bias" in mod_params and any(
            tok in mod_name for tok in ("projection", "gate", "left_projection", "right_projection", "left_gate", "right_gate")
        ):
            b_arr = mod_params["bias"]
            mod_params["bias"] = jnp.asarray(rng.standard_normal(b_arr.shape) * 0.35, dtype=b_arr.dtype)

    # 1. Forward HLO inspection: post-bias (default) must NOT add [N*N, 4*C] broadcast to packed dot_general!
    n2 = n * n
    four_c = 4 * c_mid
    dt_str = "bf16" if dtype == jnp.bfloat16 else "f16"

    def _fwd_post(a, p):
        with accel.fast_kernels_context(True):
            return t_fast.apply(p, a, m_j)

    hlo_fwd_post = jax.jit(_fwd_post).lower(x_j, params).as_text("hlo")
    assert called, "cuda_tri_mul_forward was not dispatched!"
    dot_name_post = _find_packed_pg4_dot_name(hlo_fwd_post, n2, four_c)
    assert dot_name_post is not None, f"Packed [{n2},{four_c}] dot_general not found in HLO:\n{hlo_fwd_post}"
    assert f"{dt_str}[{n2},{four_c}]" + "{1,0} broadcast(" not in hlo_fwd_post, (
        f"Unexpected [{n2},{four_c}] bias broadcast in post-bias HLO:\n{hlo_fwd_post}"
    )
    assert f"add({dot_name_post}," not in hlo_fwd_post and f", {dot_name_post})" not in "\n".join(
        line for line in hlo_fwd_post.splitlines() if " add(" in line
    ), f"Packed dot_general {dot_name_post} must not be added to bias before transpose:\n{hlo_fwd_post}"
    # Verify reshape(dot_general) -> transpose(..., dimensions={2,0,1}) directly follows dot_general!
    reshape_match = re.search(
        rf"^\s*([\w.\-]+)\s*=\s*{dt_str}\[{n},{n},{four_c}\]\{{[^}}]+\}}\s+reshape\({re.escape(dot_name_post)}\)",
        hlo_fwd_post,
        re.MULTILINE,
    )
    assert reshape_match is not None, f"Expected direct reshape({dot_name_post}) in post-bias HLO:\n{hlo_fwd_post}"
    reshape_name = reshape_match.group(1)
    transpose_match = re.search(
        rf"^\s*[\w.\-]+\s*=\s*{dt_str}\[{four_c},{n},{n}\]\{{[^}}]+\}}\s+transpose\({re.escape(reshape_name)}\),\s*dimensions=\{{2,0,1\}}",
        hlo_fwd_post,
        re.MULTILINE,
    )
    assert transpose_match is not None, f"Expected direct transpose({reshape_name}) in post-bias HLO:\n{hlo_fwd_post}"
    # Verify batched triangle contraction preserves exact operand dtype (bf16 / f16)
    assert re.search(
        rf"{dt_str}\[{c_mid},{n},{n}\]\{{[^}}]+\}}\s+dot\(",
        hlo_fwd_post,
    ) is not None, f"Expected {dt_str}[{c_mid},{n},{n}] batched dot in post-bias HLO:\n{hlo_fwd_post}"

    # Positive control: BC2_CUDA_TRIMUL_POST_BIAS=0 restores pre-bias [N*N, 4*C] broadcast + add before reshape!
    monkeypatch.setenv("BC2_CUDA_TRIMUL_POST_BIAS", "0")

    def _fwd_pre(a, p):
        with accel.fast_kernels_context(True):
            return t_fast.apply(p, a, m_j)

    hlo_fwd_pre = jax.jit(_fwd_pre).lower(x_j, params).as_text("hlo")
    dot_name_pre = _find_packed_pg4_dot_name(hlo_fwd_pre, n2, four_c)
    assert dot_name_pre is not None
    assert f"{dt_str}[{n2},{four_c}]" + "{1,0} broadcast(" in hlo_fwd_pre
    assert f"add({dot_name_pre}," in hlo_fwd_pre

    def _loss_pre(a, p):
        with accel.fast_kernels_context(True):
            y = t_fast.apply(p, a, m_j)
        return jnp.sum(y.astype(jnp.float32) * cot_j), y

    (_, out_pre), (gx_pre, gp_pre) = jax.jit(jax.value_and_grad(_loss_pre, argnums=(0, 1), has_aux=True))(x_j, params)

    # Restore default post-bias path for full backward HLO & VJP parity checks
    monkeypatch.delenv("BC2_CUDA_TRIMUL_POST_BIAS", raising=False)

    def _loss_ref(a, p):
        with accel.fast_kernels_context(False):
            y = t_ref.apply(p, a, m_j)
        return jnp.sum(y.astype(jnp.float32) * cot_j), y

    def _loss_post(a, p):
        with accel.fast_kernels_context(True):
            y = t_fast.apply(p, a, m_j)
        return jnp.sum(y.astype(jnp.float32) * cot_j), y

    grad_post_jit = jax.jit(jax.value_and_grad(_loss_post, argnums=(0, 1), has_aux=True))
    hlo_bwd_post = grad_post_jit.lower(x_j, params).as_text("hlo")
    assert hlo_bwd_post.count("pad(") == 0, f"Unexpected pad( in post-bias TriMul bwd HLO:\n{hlo_bwd_post}"

    (_, out_ref), (gx_ref, gp_ref) = jax.jit(jax.value_and_grad(_loss_ref, argnums=(0, 1), has_aux=True))(x_j, params)
    (_, out_post), (gx_post, gp_post) = grad_post_jit(x_j, params)

    assert out_post.dtype == out_pre.dtype == out_ref.dtype == dtype
    assert bool(jnp.all(jnp.isfinite(out_post)))
    assert bool(jnp.all(jnp.isfinite(gx_post)))

    # Parity vs stock TriangleMultiplication (fwd + act VJP + every param VJP leaf)
    tol = 2.5e-2 if dtype == jnp.bfloat16 else 5e-3
    max_diff_ref = float(np.max(np.abs(np.asarray(out_post, np.float32) - np.asarray(out_ref, np.float32))))
    assert max_diff_ref < tol, f"TriMul post-bias vs stock max diff {max_diff_ref:.4e}"
    assert _cos_sim(gx_post, gx_ref) > 0.999

    ref_leaves = jax.tree_util.tree_leaves(gp_ref)
    post_leaves = jax.tree_util.tree_leaves(gp_post)
    pre_leaves = jax.tree_util.tree_leaves(gp_pre)
    assert len(ref_leaves) == len(post_leaves) == len(pre_leaves)
    pre_cos_thresh = 0.999 if dtype == jnp.bfloat16 else 0.9995
    for rl, pl, prel in zip(ref_leaves, post_leaves, pre_leaves):
        assert bool(jnp.all(jnp.isfinite(pl)))
        assert _cos_sim(pl, rl) > 0.998
        assert _cos_sim(pl, prel) > pre_cos_thresh

    # Exact parity vs pre-bias PG4 ablation path (identical arithmetic in bf16/f16!)
    np.testing.assert_allclose(
        np.asarray(out_post, np.float32),
        np.asarray(out_pre, np.float32),
        rtol=1e-2 if dtype == jnp.bfloat16 else 1e-3,
        atol=1e-2 if dtype == jnp.bfloat16 else 1e-3,
    )
    assert _cos_sim(gx_post, gx_pre) > 0.9999


def test_disk_cache_shape_marker_tracks_w2_a_env_flags(monkeypatch, tmp_path):
    """Disk cache shape markers distinguish BC2_SKIP_DEAD_DROPOUT and BC2_CUDA_TRIMUL_POST_BIAS toggles."""
    monkeypatch.setattr(_apple, "is_metal_backend", lambda: False)
    monkeypatch.setenv("JAX_COMPILATION_CACHE_DIR", str(tmp_path))

    monkeypatch.delenv("BC2_SKIP_DEAD_DROPOUT", raising=False)
    monkeypatch.delenv("BC2_CUDA_TRIMUL_POST_BIAS", raising=False)
    m_default = af2._disk_cache_shape_marker_path(("predict", 192))

    monkeypatch.setenv("BC2_SKIP_DEAD_DROPOUT", "0")
    m_no_drop_skip = af2._disk_cache_shape_marker_path(("predict", 192))
    monkeypatch.delenv("BC2_SKIP_DEAD_DROPOUT", raising=False)

    monkeypatch.setenv("BC2_CUDA_TRIMUL_POST_BIAS", "0")
    m_pre_bias = af2._disk_cache_shape_marker_path(("predict", 192))

    assert m_default is not None
    assert m_default != m_no_drop_skip
    assert m_default != m_pre_bias


def test_should_skip_dropout_tight_static_zero_predicate(monkeypatch):
    """Dead-dropout guard: only static scalar 0.0 / static bools skip; negative, None, and traced values do NOT skip."""
    monkeypatch.delenv("BC2_SKIP_DEAD_DROPOUT", raising=False)
    gc = SimpleNamespace(deterministic=False)

    assert prng.should_skip_dropout(0.0, gc, jnp.asarray(True)) is True
    assert prng.should_skip_dropout(np.float32(0.0), gc, jnp.asarray(True)) is True
    assert prng.should_skip_dropout(0, gc, jnp.asarray(True)) is True
    # Negative rate, None, bool, and traced rate must NOT skip statically
    assert prng.should_skip_dropout(-0.1, gc, jnp.asarray(True)) is False
    assert prng.should_skip_dropout(None, gc, jnp.asarray(True)) is False
    assert prng.should_skip_dropout(False, gc, jnp.asarray(True)) is False

    # Traced rate & traced deterministic must not raise TracerBoolConversionError
    @jax.jit
    def _traced_check(r, det, ud):
        gc_tr = SimpleNamespace(deterministic=det)
        assert prng.should_skip_dropout(r, gc_tr, ud) is False
        return r

    _ = _traced_check(jnp.asarray(0.0), jnp.asarray(True), jnp.asarray(False))


def test_trimul_unified_cueq_policy_through_real_haiku_module(monkeypatch):
    """Unified cuEq TriMul policy: N=127/128 boundary, explicit pg4 precedence, and val_cueq grad exclusion hold across BOTH paths."""
    from bindcraft.af.alphafold.model import modules as af_modules

    cueq_calls = []

    def _spy_cueq(self, left_act, left_mask):
        cueq_calls.append((int(left_act.shape[0]), bool(self.global_config.get("validation_mode", False))))
        return jnp.zeros_like(left_act)

    monkeypatch.setattr(_apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(_accel_cuda, "is_cuda_backend", lambda: True)
    monkeypatch.setattr(accel, "cueq_tri_mul_available", lambda require_bwd=False: True)
    monkeypatch.setattr(af_modules.TriangleMultiplication, "_cueq_triangle_multiplication", _spy_cueq)

    def _run_module(n: int, *, fast_kernels: bool, use_cueq: bool, validation_mode: bool):
        cueq_calls.clear()
        cfg = SimpleNamespace(
            equation="ikc,jkc->ijc",
            num_intermediate_channel=16,
            fuse_projection_weights=True,
        )
        class _GC(dict):
            def __getattr__(self, k):
                return self[k]

        gc = _GC(
            fast_kernels=fast_kernels,
            use_cueq=use_cueq,
            validation_mode=validation_mode,
            zero_init=True,
        )

        def _fn(x, m):
            return af_modules.TriangleMultiplication(cfg, gc, name="tm")(x, m)

        t = hk.without_apply_rng(hk.transform(_fn))
        x = jax.ShapeDtypeStruct((n, n, 16), jnp.bfloat16)
        m = jax.ShapeDtypeStruct((n, n), jnp.float32)
        with accel.fast_kernels_context(fast_kernels):
            jax.eval_shape(t.init, jax.random.PRNGKey(0), x, m)
        return list(cueq_calls)

    # 1. N=127 NEVER dispatches cuEq even with use_cueq=True on EITHER fast_kernels=True or fast_kernels=False!
    monkeypatch.delenv("BC2_CUDA_TRI_MUL_IMPL", raising=False)
    assert _run_module(127, fast_kernels=True, use_cueq=True, validation_mode=False) == []
    assert _run_module(127, fast_kernels=False, use_cueq=True, validation_mode=False) == []

    # 2. N=128 with unset env and use_cueq=True dispatches cuEq on both paths
    assert _run_module(128, fast_kernels=True, use_cueq=True, validation_mode=False) == [(128, False)]
    assert _run_module(128, fast_kernels=False, use_cueq=True, validation_mode=False) == [(128, False)]

    # 3. Explicit BC2_CUDA_TRI_MUL_IMPL=pg4 overrides use_cueq=True on BOTH paths!
    monkeypatch.setenv("BC2_CUDA_TRI_MUL_IMPL", "pg4")
    assert _run_module(128, fast_kernels=True, use_cueq=True, validation_mode=False) == []
    assert _run_module(128, fast_kernels=False, use_cueq=True, validation_mode=False) == []

    # 4. BC2_CUDA_TRI_MUL_IMPL=val_cueq is strictly validation-only even if use_cueq=True!
    monkeypatch.setenv("BC2_CUDA_TRI_MUL_IMPL", "val_cueq")
    assert _run_module(128, fast_kernels=True, use_cueq=True, validation_mode=False) == []
    assert _run_module(128, fast_kernels=False, use_cueq=True, validation_mode=False) == []
    assert _run_module(128, fast_kernels=True, use_cueq=False, validation_mode=True) == [(128, True)]
    assert _run_module(127, fast_kernels=True, use_cueq=True, validation_mode=True) == []
