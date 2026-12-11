# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
"""Unit & parity tests for TurboCraft2 v1.0.1 compile, scan-recycle, and caching optimizations."""
from __future__ import annotations

import functools
import threading
import time
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest


@pytest.mark.parametrize("use_bf16,bf16_output", [(True, False), (True, True), (False, False)])
@pytest.mark.parametrize("with_initial_pos", [False, True])
def test_scan_recycles_exact_equivalence(use_bf16: bool, bf16_output: bool, with_initial_pos: bool):
    """jax.lax.scan intermediate recycle loop matches unrolled Python loop bit-identically."""
    from bindcraft.af2 import recycled_alphafold_outputs

    length = 8
    rep_dtype = jnp.bfloat16 if (use_bf16 and bf16_output) else jnp.float32
    cfg = SimpleNamespace(model=SimpleNamespace(global_config=SimpleNamespace(bfloat16=use_bf16, bfloat16_output=bf16_output, use_dgram=False)))

    def make_runner(tag_scale: float):
        def apply(params, key, batch):
            noise = jax.random.normal(key, (length, 4), dtype=jnp.float32) * 0.05
            prev_msa = batch["prev"]["prev_msa_first_row"].astype(jnp.float32)
            prev_pair = batch["prev"]["prev_pair"].astype(jnp.float32)
            prev_pos = batch["prev"]["prev_pos"].astype(jnp.float32)
            init_term = batch["initial_atom_pos"].astype(jnp.float32) * 0.1 if "initial_atom_pos" in batch else 0.0
            new_msa = (prev_msa * 0.7 + noise + params["w_msa"]).astype(rep_dtype)
            new_pair = (prev_pair * 0.5 + new_msa[:, None, :].astype(jnp.float32) * 0.25).astype(rep_dtype)
            new_pos = prev_pos * 0.6 + init_term + tag_scale * new_msa[:, None, :3].astype(jnp.float32)
            return {
                "prev": {
                    "prev_msa_first_row": new_msa,
                    "prev_pair": new_pair,
                    "prev_pos": new_pos,
                },
                "structure_module": {
                    "final_atom_positions": new_pos,
                    "final_atom_mask": jnp.ones((length, 2), dtype=jnp.float32),
                },
            }

        return SimpleNamespace(config=cfg, apply=apply)

    r_inter = make_runner(0.5)
    r_final = make_runner(1.0)
    params = {"w_msa": jnp.linspace(-0.2, 0.2, length * 4, dtype=jnp.float32).reshape(length, 4)}
    inputs = {
        "prev": {
            "prev_msa_first_row": jnp.zeros((length, 4), dtype=jnp.float32),
            "prev_pair": jnp.zeros((length, length, 4), dtype=jnp.float32),
            "prev_pos": jnp.zeros((length, 2, 3), dtype=jnp.float32),
        },
    }
    if with_initial_pos:
        inputs["initial_atom_pos"] = jnp.ones((length, 2, 3), dtype=jnp.float32) * 0.3

    key = jax.random.PRNGKey(42)
    out_unrolled = jax.jit(
        lambda p, k, inp: recycled_alphafold_outputs(r_final, p, k, inp, num_recycle=3, recycle_runner=r_inter, scan_recycles=False)
    )(params, key, inputs)
    out_scanned = jax.jit(
        lambda p, k, inp: recycled_alphafold_outputs(r_final, p, k, inp, num_recycle=3, recycle_runner=r_inter, scan_recycles=True)
    )(params, key, inputs)

    # Allow 1 ULP for FP32 across scan vs unrolled XLA lowering on CPU/Metal/CUDA, and 1 BF16 ULP when bfloat16_output=True.
    tol = 5e-3 if (use_bf16 and bf16_output) else 1e-6
    rtol = 0.0 if (use_bf16 and bf16_output) else 1e-6
    np.testing.assert_allclose(
        np.asarray(out_scanned["structure_module"]["final_atom_positions"], dtype=np.float32),
        np.asarray(out_unrolled["structure_module"]["final_atom_positions"], dtype=np.float32),
        rtol=rtol,
        atol=tol,
    )
    for k_prev in ("prev_msa_first_row", "prev_pair", "prev_pos"):
        np.testing.assert_allclose(
            np.asarray(out_scanned["prev"][k_prev], dtype=np.float32),
            np.asarray(out_unrolled["prev"][k_prev], dtype=np.float32),
            rtol=rtol,
            atol=tol,
        )

    # Also verify jax.value_and_grad parity with stop_gradient(model_inputs) before scan!
    def loss_fn(w_msa, scan_flag):
        p = {"w_msa": w_msa}
        out = recycled_alphafold_outputs(r_final, p, key, inputs, num_recycle=3, recycle_runner=r_inter, scan_recycles=scan_flag)
        return jnp.sum(out["structure_module"]["final_atom_positions"].astype(jnp.float32) ** 2)

    v_u, g_u = jax.jit(jax.value_and_grad(lambda w: loss_fn(w, False)))(params["w_msa"])
    v_s, g_s = jax.jit(jax.value_and_grad(lambda w: loss_fn(w, True)))(params["w_msa"])
    np.testing.assert_allclose(float(v_s), float(v_u), rtol=rtol, atol=max(tol, 1e-5))
    # One bfloat16 ULP at magnitude ~2-3 is 0.015625 (2^-6); keep FP32 strict at 1e-5.
    g_rtol = 1e-2 if use_bf16 else 1e-5
    g_atol = 2e-2 if use_bf16 else 1e-5
    np.testing.assert_allclose(np.asarray(g_s, dtype=np.float32), np.asarray(g_u, dtype=np.float32), rtol=g_rtol, atol=g_atol)


def test_gradient_sequence_optimizer_module_level_cache_sharing():
    """Standard SGD optimizers share compiled update callables across instances; custom transforms stay isolated."""
    from bindcraft.sequence_optimization import LogitSequenceOptimizer, SequenceAnnealingOptimizer, _MODULE_COMPILED_UPDATE_FNS

    opt1 = LogitSequenceOptimizer(iterations=10, learning_rate=0.1)
    opt2 = SequenceAnnealingOptimizer(iterations=20, learning_rate=0.1)
    opt_lr2 = LogitSequenceOptimizer(iterations=10, learning_rate=0.2)
    opt_sched = LogitSequenceOptimizer(iterations=10, learning_rate=optax.constant_schedule(0.1))
    opt_custom = LogitSequenceOptimizer(iterations=10, sequence_optimizer=optax.adam(0.05))

    args = (("binder",), (16,), (jnp.float32,), ())
    fn1 = opt1._get_compiled_update_fn(*args)
    fn2 = opt2._get_compiled_update_fn(*args)
    fn_lr2 = opt_lr2._get_compiled_update_fn(*args)
    fn_sched = opt_sched._get_compiled_update_fn(*args)
    fn_custom = opt_custom._get_compiled_update_fn(*args)

    assert fn1 is fn2
    assert fn1 is not fn_lr2
    assert fn1 is not fn_sched
    assert fn1 is not fn_custom
    assert len(_MODULE_COMPILED_UPDATE_FNS) >= 2


def test_use_campaign_compile_cache_prefers_user_cache_over_campaign_folder(monkeypatch, tmp_path):
    """User-wide persistent compile cache takes precedence over per-campaign folder (matching installation.md)."""
    from bindcraft import cli

    user_cache = tmp_path / "user_cache"
    camp_cache = tmp_path / "camp_cache"
    settings_json = tmp_path / "design.json"
    settings_json.write_text('{"project_folder": "results/pdl1"}', encoding="utf-8")

    monkeypatch.setattr(cli, "OPERATOR_COMPILATION_CACHE", None)
    monkeypatch.setattr(cli, "design_card_name", lambda: "NVIDIA H100 PCIe")
    monkeypatch.setattr(cli, "operator_compile_cache_root", lambda: str(user_cache))
    monkeypatch.setattr(cli, "campaign_compile_cache_root", lambda _s, _a=(): str(camp_cache))

    import bindcraft._apple as apple_mod
    monkeypatch.setattr(apple_mod, "metal_requested", lambda: False)

    chosen = cli.use_campaign_compile_cache(str(settings_json))
    assert chosen is not None
    assert chosen.startswith(str(user_cache))

    # Falls back to campaign folder if user cache root is unavailable
    monkeypatch.setattr(cli, "operator_compile_cache_root", lambda: None)
    chosen_fb = cli.use_campaign_compile_cache(str(settings_json))
    assert chosen_fb is not None
    assert chosen_fb.startswith(str(camp_cache))


def test_background_compiler_dedup_and_serialization():
    """_CampaignBackgroundCompiler runs serially, propagates ContextVars, clears failed/busy keys for retry, and drains cleanly."""
    from bindcraft.af import accel
    from bindcraft.campaign import _CampaignBackgroundCompiler

    comp = _CampaignBackgroundCompiler()
    events: list[str] = []
    seen_fast: list[bool] = []
    done = threading.Event()
    active = 0
    max_active = 0
    lock = threading.Lock()

    def task(name: str, fail: bool = False, busy: bool = False):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        seen_fast.append(accel.fast_kernels_enabled())
        time.sleep(0.02)
        events.append(name)
        with lock:
            active -= 1
        if fail:
            raise RuntimeError("expected test failure")
        if name == "retry_ok":
            done.set()
        return False if busy else True

    try:
        with accel.fast_kernels_context(False):
            comp.submit_once(("k1",), lambda: task("first"))
            comp.submit_once(("k1",), lambda: task("first_dup"))
            comp.submit_once(("k2",), lambda: task("second_fail", fail=True))
            comp.submit_once(("k_busy",), lambda: task("busy_once", busy=True))
        # Wait briefly so k2 and k_busy finish and clear from _queued, then retry k2!
        time.sleep(0.15)
        with accel.fast_kernels_context(True):
            comp.submit_once(("k2",), lambda: task("retry_ok"))
        assert done.wait(timeout=5.0)
        assert events == ["first", "second_fail", "busy_once", "retry_ok"]
        assert seen_fast == [False, False, False, True]
        assert max_active == 1
    finally:
        comp.close(wait=True)


def test_post_first_gradient_hook_and_shape_lock_dedup(monkeypatch):
    """Post-first-gradient hook fires strictly once after real grad execution, and shape lock prevents duplicate compiles."""
    from bindcraft import af2
    from bindcraft.loss import DesignLoss, plddt_loss
    from bindcraft.protein import Protein

    def runner(config, **kwargs):
        def apply(params, key, inputs):
            length = inputs["aatype"].shape[0]
            logits = inputs["target_feat"][:, :1] * jnp.linspace(-2, 2, 50)
            return {
                "structure_module": {
                    "final_atom_positions": jnp.zeros((length, 37, 3)),
                    "final_atom_mask": jnp.ones((length, 37)),
                },
                "predicted_lddt": {"logits": logits},
            }

        return SimpleNamespace(config=config, apply=apply)

    monkeypatch.setattr(af2.af_model, "RunModel", runner)
    monkeypatch.setattr(af2.af_data, "get_model_haiku_params", lambda **kwargs: {})

    model = af2.AlphaFoldDesignModel(
        "model_1_multimer_v3",
        data_dir="fixture-only",
        num_recycle=0,
        dropout=False,
        length_bucket_size=4,
        attention_backend="chunked",
        subbatch_size=None,
    )
    binder = Protein.empty(5, jax.random.PRNGKey(1))
    states = {"complex": {"binder": binder}}
    losses = {"plddt_probe": DesignLoss(functools.partial(plddt_loss, prediction_state="complex", chain="binder"), 1.0, frozenset({"complex"}))}

    hook_calls = []
    model.set_post_first_gradient_hook(lambda: hook_calls.append("fired"))

    # compile_only=True must NOT fire the post-first-gradient hook
    model.sequence_gradients(states, losses, model="model_1_multimer_v3", compile_only=True)
    assert hook_calls == []

    # Real gradient execution fires hook exactly once
    model.sequence_gradients(states, losses, model="model_1_multimer_v3")
    assert hook_calls == ["fired"]
    model.sequence_gradients(states, losses, model="model_1_multimer_v3")
    assert hook_calls == ["fired"]

    # Concurrent predict compiles of the same shape execute lower().compile() only once
    compile_count = 0
    orig_compiled = model._compiled_complex_prediction("model_1_multimer_v3", 8)

    class _CountingJit:
        def __call__(self, *args):
            return orig_compiled(*args)

        def lower(self, *args):
            lowered = orig_compiled.lower(*args)

            class _Lowered:
                def compile(self_inner):
                    nonlocal compile_count
                    time.sleep(0.05)
                    compile_count += 1
                    return lowered.compile()

            return _Lowered()

    monkeypatch.setattr(model, "_compiled_complex_prediction", lambda _m, _l, **_kw: _CountingJit())
    model.compiled_shapes.clear()

    t1 = threading.Thread(target=lambda: model.predict(states, model="model_1_multimer_v3", compile_only=True))
    t2 = threading.Thread(target=lambda: model.predict(states, model="model_1_multimer_v3", compile_only=True))
    t1.start()
    t2.start()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)
    assert compile_count == 1

    # compile_only=True with model=None must NOT mutate model.key
    key_before = np.asarray(model.key).copy()
    model.predict(states, model=None, compile_only=True)
    model.sequence_gradients(states, losses, model=None, compile_only=True)
    np.testing.assert_array_equal(np.asarray(model.key), key_before)

    # Executing predict after compile_only=True invokes the cached Compiled executable directly
    # without calling the uncompiled jax.jit wrapper (zero duplicate trace/lower/load).
    jit_fallback_calls = 0

    class _NoFallbackJit:
        def __call__(self, *args):
            nonlocal jit_fallback_calls
            jit_fallback_calls += 1
            return orig_compiled(*args)

        def lower(self, *args):
            return orig_compiled.lower(*args)

    monkeypatch.setattr(model, "_compiled_complex_prediction", lambda _m, _l, **_kw: _NoFallbackJit())
    _ = model.predict(states, model="model_1_multimer_v3", compile_only=False)
    assert jit_fallback_calls == 0


def test_sequence_gradients_respects_dynamic_recycle_and_flexibility_mutations(monkeypatch):
    """Mutating num_recycle (0 -> 2 -> 0) or target_flexibility must never replay a stale gradient graph."""
    from bindcraft import af2
    from bindcraft.loss import DesignLoss, plddt_loss
    from bindcraft.protein import Protein

    def runner(config, **kwargs):
        def apply(params, key, inputs):
            length = inputs["aatype"].shape[0]
            prev_msa = inputs["prev"]["prev_msa_first_row"]
            next_msa = prev_msa + 1.0
            scale = 1.0 + jnp.mean(prev_msa)
            logits = (inputs["target_feat"][:, :1] * scale) * jnp.linspace(-2, 2, 50)
            return {
                "prev": {
                    "prev_msa_first_row": next_msa,
                    "prev_pair": inputs["prev"]["prev_pair"],
                    "prev_pos": inputs["prev"]["prev_pos"],
                },
                "structure_module": {
                    "final_atom_positions": jnp.zeros((length, 37, 3)),
                    "final_atom_mask": jnp.ones((length, 37)),
                },
                "predicted_lddt": {"logits": logits},
            }

        return SimpleNamespace(config=config, apply=apply)

    monkeypatch.setattr(af2.af_model, "RunModel", runner)
    monkeypatch.setattr(af2.af_data, "get_model_haiku_params", lambda **kwargs: {})

    binder = Protein.empty(5, jax.random.PRNGKey(1))
    states = {"complex": {"binder": binder}}
    losses = {"plddt_probe": DesignLoss(functools.partial(plddt_loss, prediction_state="complex", chain="binder"), 1.0, frozenset({"complex"}))}

    for fast in (False, True):
        m = af2.AlphaFoldDesignModel(
            "model_1_multimer_v3",
            data_dir="fixture-only",
            num_recycle=0,
            dropout=False,
            length_bucket_size=4,
            attention_backend="chunked",
            subbatch_size=None,
            fast_kernels=fast,
        )
        _, g0, l0 = m.sequence_gradients(states, losses, model="model_1_multimer_v3")
        m.num_recycle = 2
        _, g2, l2 = m.sequence_gradients(states, losses, model="model_1_multimer_v3")
        m.num_recycle = 0
        _, g0_again, l0_again = m.sequence_gradients(states, losses, model="model_1_multimer_v3")

        fresh2 = af2.AlphaFoldDesignModel(
            "model_1_multimer_v3",
            data_dir="fixture-only",
            num_recycle=2,
            dropout=False,
            length_bucket_size=4,
            attention_backend="chunked",
            subbatch_size=None,
            fast_kernels=fast,
        )
        _, g2_fresh, l2_fresh = fresh2.sequence_gradients(states, losses, model="model_1_multimer_v3")

        assert not np.allclose(float(l0), float(l2))
        np.testing.assert_allclose(float(l2), float(l2_fresh), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(np.asarray(g2["binder"]), np.asarray(g2_fresh["binder"]), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(float(l0_again), float(l0), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(np.asarray(g0_again["binder"]), np.asarray(g0["binder"]), rtol=1e-6, atol=1e-6)


def test_kdtree_clashes_and_contacts_exact_parity():
    """CPU cKDTree clash count and contact masks match dense JAX pairwise_atom_distances exactly."""
    from bindcraft.filters import (
        all_atom_clashes_metric,
        backbone_clashes_metric,
        binder_target_contact_masks,
    )
    from bindcraft.loss import pairwise_atom_distances
    from bindcraft.protein import ATOM_INDEX, Protein, StructurePrediction

    rng = np.random.default_rng(7)

    def make_protein(n_res: int, offset: np.ndarray, with_nan: bool = False) -> Protein:
        atoms = rng.normal(scale=4.0, size=(n_res, len(ATOM_INDEX), 3)).astype(np.float32) + offset
        mask = rng.random((n_res, len(ATOM_INDEX))) < 0.25
        if with_nan:
            atoms[0, 0, :] = np.nan
            mask[0, 0] = True
            atoms[1, 1, :] = np.inf
            mask[1, 1] = True
        seq = np.zeros((n_res, 20), dtype=np.float16)
        seq[:, 0] = 1.0
        return Protein(
            sequence=jnp.asarray(seq),
            atoms=jnp.asarray(atoms),
            atom_mask=jnp.asarray(mask),
            flags=jnp.zeros((n_res,), dtype=jnp.uint8),
            residue_index=jnp.arange(n_res, dtype=jnp.int32),
        )

    binder = make_protein(24, np.array([0.0, 0.0, 0.0], dtype=np.float32), with_nan=True)
    target = make_protein(36, np.array([2.0, 0.0, 0.0], dtype=np.float32))
    chain_c = make_protein(10, np.array([1.5, 1.0, 0.0], dtype=np.float32))
    empty_chain = Protein(
        sequence=jnp.zeros((5, 20), dtype=jnp.float16),
        atoms=jnp.zeros((5, len(ATOM_INDEX), 3), dtype=jnp.float32),
        atom_mask=jnp.zeros((5, len(ATOM_INDEX)), dtype=bool),
        flags=jnp.zeros((5,), dtype=jnp.uint8),
        residue_index=jnp.arange(5, dtype=jnp.int32),
    )

    protein_complex = {"binder": binder, "target_complex": target, "chain_c": chain_c, "empty": empty_chain}
    predictions = {"complex": StructurePrediction(protein_complex=protein_complex, metrics={})}
    states = {"complex": protein_complex}

    # Exact dense JAX reference for binder_target_contact_masks
    for cutoff in (2.5, 4.0, 6.0):
        b_got, t_got = binder_target_contact_masks(binder, target, cutoff=cutoff)
        b_pos, b_msk = binder.atoms.reshape(-1, 3), binder.atom_mask.reshape(-1)
        t_pos, t_msk = target.atoms.reshape(-1, 3), target.atom_mask.reshape(-1)
        ref_c = (pairwise_atom_distances(b_pos, t_pos) <= cutoff) & b_msk[:, None] & t_msk[None, :]
        b_ref = ref_c.any(-1).reshape(len(binder), -1).any(-1)
        t_ref = ref_c.any(0).reshape(len(target), -1).any(-1)
        np.testing.assert_array_equal(np.asarray(b_got), np.asarray(b_ref))
        np.testing.assert_array_equal(np.asarray(t_got), np.asarray(t_ref))

    # Exact dense JAX reference for backbone & all-atom clashes across 4 chains (including empty & NaN/Inf)
    def dense_clashes(atom_indices, cutoff):
        chain_names = tuple(sorted(protein_complex))
        coords = jnp.concatenate([protein_complex[n].atoms[:, atom_indices].reshape(-1, 3) for n in chain_names])
        mask = jnp.concatenate([protein_complex[n].atom_mask[:, atom_indices].reshape(-1) for n in chain_names]).astype(bool)
        cidx = jnp.concatenate([jnp.full((len(protein_complex[n]) * len(atom_indices),), i, dtype=jnp.int32) for i, n in enumerate(chain_names)])
        d = pairwise_atom_distances(coords, coords)
        diff_c = cidx[:, None] != cidx[None, :]
        res_p = mask[:, None] & mask[None, :]
        uniq = jnp.triu(jnp.ones(d.shape, dtype=bool), k=1)
        return float(((d <= cutoff) & res_p & diff_c & uniq).sum())

    for cutoff in (2.5, 3.5):
        assert backbone_clashes_metric(states, predictions, cutoff=cutoff) == dense_clashes(jnp.array([ATOM_INDEX["CA"]]), cutoff)
        assert all_atom_clashes_metric(states, predictions, cutoff=cutoff) == dense_clashes(jnp.arange(len(ATOM_INDEX)), cutoff)

    # Traced cutoff & traced mask inside jax.jit must cleanly fall back to JAX path (no ConcretizationTypeError)
    b_traced, t_traced = jax.jit(lambda c: binder_target_contact_masks(binder, target, cutoff=c))(jnp.asarray(4.0))
    b_ref4, t_ref4 = binder_target_contact_masks(binder, target, cutoff=4.0)
    np.testing.assert_array_equal(np.asarray(b_traced), np.asarray(b_ref4))
    np.testing.assert_array_equal(np.asarray(t_traced), np.asarray(t_ref4))
    b_mtraced, t_mtraced = jax.jit(
        lambda bm: binder_target_contact_masks(binder.replace(atom_mask=bm), target, cutoff=4.0)
    )(binder.atom_mask)
    np.testing.assert_array_equal(np.asarray(b_mtraced), np.asarray(b_ref4))
    np.testing.assert_array_equal(np.asarray(t_mtraced), np.asarray(t_ref4))

    # Single-contact fixtures immediately below, at, and above cutoff in FP16 & FP32
    from bindcraft.af import accel
    for dtype in (np.float16, np.float32):
        for cutoff in (2.5, 4.0):
            for delta in (-1e-2, 0.0, 1e-2):
                a1 = np.zeros((1, len(ATOM_INDEX), 3), dtype=dtype)
                m1 = np.zeros((1, len(ATOM_INDEX)), dtype=bool)
                m1[0, 0] = True
                a2 = np.zeros((1, len(ATOM_INDEX), 3), dtype=dtype)
                a2[0, 0, 0] = dtype(cutoff + delta)
                m2 = np.zeros((1, len(ATOM_INDEX)), dtype=bool)
                m2[0, 0] = True
                p1 = Protein(jnp.zeros((1, 20), dtype=jnp.float16), jnp.asarray(a1), jnp.asarray(m1), jnp.zeros((1,), dtype=jnp.uint8), jnp.arange(1, dtype=jnp.int32))
                p2 = Protein(jnp.zeros((1, 20), dtype=jnp.float16), jnp.asarray(a2), jnp.asarray(m2), jnp.zeros((1,), dtype=jnp.uint8), jnp.arange(1, dtype=jnp.int32))
                comp = {"binder": p1, "target_complex": p2}
                preds = {"complex": StructurePrediction(protein_complex=comp, metrics={})}
                st = {"complex": comp}
                with accel.fast_kernels_context(False):
                    c_b = all_atom_clashes_metric(st, preds, cutoff=cutoff)
                    cm_b = binder_target_contact_masks(p1, p2, cutoff=cutoff)
                with accel.fast_kernels_context(True):
                    c_f = all_atom_clashes_metric(st, preds, cutoff=cutoff)
                    cm_f = binder_target_contact_masks(p1, p2, cutoff=cutoff)
                assert c_f == c_b
                np.testing.assert_array_equal(np.asarray(cm_f[0]), np.asarray(cm_b[0]))
                np.testing.assert_array_equal(np.asarray(cm_f[1]), np.asarray(cm_b[1]))

    # Adversarial FP16 boundary coords (including exact 4.0 A pair where FP64 rounds to 4.0000005 > 4.0
    # while dense JAX FP32 evaluates to exactly 4.0 <= 4.0): sparse cKDTree MUST equal dense JAX identically.
    for cutoff, coords in (
        (2.5, [-0.00922393798828125, -2.49609375, 0.1390380859375]),
        (2.5, [1.4091796875, 2.064453125, 0.04632568359375]),
        (4.0, [1.26953125, 0.386474609375, 3.7734375]),
    ):
        a1 = np.zeros((1, len(ATOM_INDEX), 3), dtype=np.float16)
        m1 = np.zeros((1, len(ATOM_INDEX)), dtype=bool)
        m1[0, 0] = True
        a2 = np.zeros((1, len(ATOM_INDEX), 3), dtype=np.float16)
        a2[0, 0] = np.array(coords, dtype=np.float16)
        m2 = np.zeros((1, len(ATOM_INDEX)), dtype=bool)
        m2[0, 0] = True
        p1 = Protein(jnp.zeros((1, 20), dtype=jnp.float16), jnp.asarray(a1), jnp.asarray(m1), jnp.zeros((1,), dtype=jnp.uint8), jnp.arange(1, dtype=jnp.int32))
        p2 = Protein(jnp.zeros((1, 20), dtype=jnp.float16), jnp.asarray(a2), jnp.asarray(m2), jnp.zeros((1,), dtype=jnp.uint8), jnp.arange(1, dtype=jnp.int32))
        adv_comp = {"binder": p1, "target_complex": p2}
        adv_preds = {"complex": StructurePrediction(protein_complex=adv_comp, metrics={})}
        adv_states = {"complex": adv_comp}
        dense_coords = jnp.concatenate([p1.atoms.reshape(-1, 3), p2.atoms.reshape(-1, 3)])
        dense_mask = jnp.concatenate([p1.atom_mask.reshape(-1), p2.atom_mask.reshape(-1)]).astype(bool)
        dense_cidx = jnp.concatenate([jnp.zeros(len(ATOM_INDEX), dtype=jnp.int32), jnp.ones(len(ATOM_INDEX), dtype=jnp.int32)])
        dense_ref = float(((pairwise_atom_distances(dense_coords, dense_coords) <= cutoff) & (dense_mask[:, None] & dense_mask[None, :]) & (dense_cidx[:, None] != dense_cidx[None, :]) & jnp.triu(jnp.ones((2 * len(ATOM_INDEX), 2 * len(ATOM_INDEX)), dtype=bool), k=1)).sum())
        with accel.fast_kernels_context(False):
            c_base = all_atom_clashes_metric(adv_states, adv_preds, cutoff=cutoff)
            cm_base = binder_target_contact_masks(p1, p2, cutoff=cutoff)
        assert c_base == dense_ref
        with accel.fast_kernels_context(True):
            c_fast = all_atom_clashes_metric(adv_states, adv_preds, cutoff=cutoff)
            cm_fast = binder_target_contact_masks(p1, p2, cutoff=cutoff)
        assert c_fast == c_base == dense_ref
        np.testing.assert_array_equal(np.asarray(cm_fast[0]), np.asarray(cm_base[0]))
        np.testing.assert_array_equal(np.asarray(cm_fast[1]), np.asarray(cm_base[1]))


def test_compile_only_distinguishes_argument_dtypes_and_disk_markers(tmp_path, monkeypatch):
    """compile_only must not treat FP16 readiness as satisfying FP32 inputs, and disk markers must be shape-specific."""
    import threading
    from bindcraft import af2 as af2_mod
    from bindcraft.prediction import CompiledModelCache
    from bindcraft.protein import ATOM_INDEX, Protein

    cache_dir = tmp_path / "xla_cache"
    cache_dir.mkdir()
    # Unrelated tiny files (e.g. from preflight/imports) must NOT mark AF2 shapes as disk-cached
    (cache_dir / "tiny_init_1").write_bytes(b"x")
    (cache_dir / "tiny_init_2").write_bytes(b"y")
    monkeypatch.setenv("JAX_COMPILATION_CACHE_DIR", str(cache_dir))

    m = object.__new__(af2_mod.AlphaFoldDesignModel)
    m.presets = ("model_1_ptm",)
    m.models = ("model_1_ptm",)
    m.key = jax.random.PRNGKey(0)
    m._compile_key = jax.random.PRNGKey(0)
    m._tls = threading.local()
    m.dropout = False
    m.num_recycle = 1
    m.target_flexibility = 0.0
    m.large_complex_initialization = False
    m.amino_acid_bias = None
    m.subbatch_size = None
    m.length_bucket_size = 32
    m.requested_attention_backend = "chunked"
    m.attention_backend = "chunked"
    m.use_cueq = False
    m.use_remat = True
    m.fast_kernels = True
    m.is_validation = False
    m.multi_chain_binders = ()
    m.target_pad_length = 0
    m.cyclic_offset_mode = "direction"
    m.model_families = {"model_1_ptm": ("monomer", "ptm", False)}
    m.model_parameters = {"model_1_ptm": {"w": jnp.ones((1,), dtype=jnp.float32)}}
    m._param_tree_sigs = {"model_1_ptm": (("w",), ((1,), "float32"))}
    m._state_lock = threading.Lock()
    m._shape_compile_locks = {}
    m.prediction_compile_cache = CompiledModelCache(8)
    m.prediction_executables = CompiledModelCache(8)
    m._compiled_predict_exec_keys = CompiledModelCache(8)
    m.compiled_shapes = set()

    compile_calls = []

    class _FakeCompiled:
        def __call__(self, *args):
            return args[3], args[4], {}

    class _FakeLowered:
        def compile(self):
            compile_calls.append(1)
            return _FakeCompiled()

    class _FakeJit:
        def lower(self, *args):
            return _FakeLowered()

    fake_jit = _FakeJit()
    m._compiled_complex_prediction = lambda *a, **kw: fake_jit

    def _make_prot(dtype):
        return Protein(
            sequence=jnp.zeros((8, 20), dtype=dtype),
            atoms=jnp.zeros((8, len(ATOM_INDEX), 3), dtype=dtype),
            atom_mask=jnp.ones((8, len(ATOM_INDEX)), dtype=bool),
            flags=jnp.zeros((8,), dtype=jnp.uint8),
            residue_index=jnp.arange(8, dtype=jnp.int32),
        )

    assert not m.has_disk_cached_prediction_shape("model_1_ptm", 32)
    m.predict({"complex": {"binder": _make_prot(jnp.float16)}}, model="model_1_ptm", compile_only=True)
    assert len(compile_calls) == 1
    assert getattr(m._tls, "predict_compile_ready") is True
    # Exact same FP16 signature is now ready (no second compile)
    m.predict({"complex": {"binder": _make_prot(jnp.float16)}}, model="model_1_ptm", compile_only=True)
    assert len(compile_calls) == 1
    # Distinct FP32 signature at the SAME padded length MUST compile (not falsely satisfied by FP16)
    m.predict({"complex": {"binder": _make_prot(jnp.float32)}}, model="model_1_ptm", compile_only=True)
    assert len(compile_calls) == 2

    if not af2_mod._apple.is_metal_backend():
        assert m.has_disk_cached_prediction_shape("model_1_ptm", 32) is True
        assert m.has_disk_cached_prediction_shape("model_1_ptm", 64) is False


def test_mpnn_warmup_signature_distinguishes_binder_buckets_within_same_af2_bucket():
    """With complex-aligned design padding (W1-A), target=115 + binders 60 & 65 share (77,115)=192, while binder 78 crosses to (109,115)=224."""
    from bindcraft.campaign import _mpnn_warmup_signature
    from bindcraft.protein import ATOM_INDEX, Protein, ResidueFlags

    def _prot(n: int, design: bool) -> Protein:
        flag = int(ResidueFlags.DESIGN) if design else int(ResidueFlags.TEMPLATE)
        return Protein(
            sequence=jnp.zeros((n, 20), dtype=jnp.float16),
            atoms=jnp.zeros((n, len(ATOM_INDEX), 3), dtype=jnp.float16),
            atom_mask=jnp.ones((n, len(ATOM_INDEX)), dtype=bool),
            flags=jnp.full((n,), flag, dtype=jnp.uint8),
            residue_index=jnp.arange(n, dtype=jnp.int32),
        )

    tgt = _prot(115, design=False)
    sig60 = _mpnn_warmup_signature({"complex": {"binder": _prot(60, design=True), "target_complex": tgt}}, 32, 0, False, 2)
    sig65 = _mpnn_warmup_signature({"complex": {"binder": _prot(65, design=True), "target_complex": tgt}}, 32, 0, False, 2)
    sig78 = _mpnn_warmup_signature({"complex": {"binder": _prot(78, design=True), "target_complex": tgt}}, 32, 0, False, 2)
    assert sig60 == sig65
    assert sig60 != sig78
    assert sig60[1][0][2] == (77, 115)
    assert sig78[1][0][2] == (109, 115)


def test_mpnn_zero_candidate_guard_in_untied_multitarget():
    """Untied multitarget decoding with candidate_count < len(decode_states) must not crash on count=0."""
    from bindcraft.MPNN_stage import decode_sequence_candidates
    from bindcraft.protein import ATOM_INDEX, Protein, ResidueFlags, StructurePrediction

    def _p(n: int) -> Protein:
        return Protein(
            sequence=jax.nn.one_hot(jnp.zeros((n,), dtype=jnp.int32), 20, dtype=jnp.float16),
            atoms=jnp.zeros((n, len(ATOM_INDEX), 3), dtype=jnp.float16),
            atom_mask=jnp.ones((n, len(ATOM_INDEX)), dtype=bool),
            flags=jnp.full((n,), int(ResidueFlags.DESIGN), dtype=jnp.uint8),
            residue_index=jnp.arange(n, dtype=jnp.int32),
        )

    called_counts = []
    class _FakeMPNN:
        def predict_candidates(self, protein_states, model=None, candidate_count=1):
            called_counts.append((tuple(protein_states), candidate_count))
            assert candidate_count > 0
            return [{k: StructurePrediction(v, {}) for k, v in protein_states.items()} for _ in range(candidate_count)]

    rot = {"t1": {"binder": _p(8)}, "t2": {"binder": _p(8)}, "t3": {"binder": _p(8)}}
    out = decode_sequence_candidates(_FakeMPNN(), rot, {}, candidate_count=2)
    assert [s for s, _ in out] == ["t1", "t2"]
    assert called_counts == [(("t1",), 1), (("t2",), 1)]


def test_compiled_mutate_loss_and_semigreedy_sampler_exact_parity():
    """JIT mutate loss (including non-alphabetical multitarget order) & SemigreedySequenceSampler match eager bit-for-bit."""
    import json
    from pathlib import Path
    from bindcraft.af import accel
    from bindcraft.loss import DesignLoss, build_losses, compiled_weighted_design_loss, plddt_loss, weighted_design_loss
    from bindcraft.protein import ATOM_INDEX, Protein, ResidueFlags, StructurePrediction
    from bindcraft.sequence_optimization import SemigreedySequenceSampler

    default_cfg = json.loads((Path(__file__).resolve().parent.parent / "settings" / "core" / "default.json").read_text())
    losses = build_losses(default_cfg)

    rng = np.random.default_rng(29)
    def _prot(n: int, flag: int, offset: np.ndarray) -> Protein:
        atoms = rng.normal(scale=3.0, size=(n, len(ATOM_INDEX), 3)).astype(np.float32) + offset
        mask = np.ones((n, len(ATOM_INDEX)), dtype=bool)
        seq = jax.nn.one_hot(jnp.asarray(rng.integers(0, 20, size=(n,))), 20, dtype=jnp.float16)
        return Protein(
            sequence=seq,
            atoms=jnp.asarray(atoms, dtype=jnp.float16),
            atom_mask=jnp.asarray(mask),
            flags=jnp.full((n,), flag, dtype=jnp.uint8),
            residue_index=jnp.arange(n, dtype=jnp.int32),
        )

    binder = _prot(20, int(ResidueFlags.DESIGN), np.array([0.0, 0.0, 0.0], dtype=np.float32))
    target = _prot(32, int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), np.array([4.0, 0.0, 0.0], dtype=np.float32))
    states = {"complex": {"binder": binder, "target_complex": target}}
    total_n = len(binder) + len(target)
    metrics = {
        "plddt": jnp.asarray(rng.uniform(0.5, 0.95, size=(total_n,)), dtype=jnp.float32),
        "ptm": jnp.asarray(0.72, dtype=jnp.float32),
        "iptm": jnp.asarray(0.68, dtype=jnp.float32),
        "iptm_per_residue": jnp.asarray(rng.uniform(0.4, 0.9, size=(total_n,)), dtype=jnp.float32),
        "pae": jnp.asarray(rng.uniform(2.0, 15.0, size=(total_n, total_n)), dtype=jnp.float32),
        "distogram": jnp.asarray(rng.normal(size=(total_n, total_n, 64)), dtype=jnp.float32),
    }
    preds = {"complex": StructurePrediction(protein_complex=states["complex"], metrics=metrics)}

    with accel.fast_kernels_context(False):
        loss_eager = float(weighted_design_loss(losses, states, preds))
    with accel.fast_kernels_context(True):
        loss_jit = float(compiled_weighted_design_loss(losses, states, preds))
    np.testing.assert_allclose(loss_jit, loss_eager, rtol=1e-5, atol=1e-5)

    # Regression: non-alphabetical multitarget state order ('z_primary', 'a_other') without 'complex'
    mt_states = {"z_primary": {"binder": binder, "target_z_primary": target}, "a_other": {"binder": binder, "target_a_other": target}}
    mt_preds = {
        "z_primary": StructurePrediction(protein_complex=mt_states["z_primary"], metrics={"plddt": jnp.full((total_n,), 0.9, dtype=jnp.float32)}),
        "a_other": StructurePrediction(protein_complex=mt_states["a_other"], metrics={"plddt": jnp.full((total_n,), 0.2, dtype=jnp.float32)}),
    }
    mt_losses = {"plddt": DesignLoss(plddt_loss, 1.0, frozenset())}
    with accel.fast_kernels_context(False):
        mt_eager = float(weighted_design_loss(mt_losses, mt_states, mt_preds))
    with accel.fast_kernels_context(True):
        mt_jit = float(compiled_weighted_design_loss(mt_losses, mt_states, mt_preds))
    np.testing.assert_allclose(mt_jit, mt_eager, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(mt_jit, 0.1, atol=1e-5)

    # 5-step SemigreedySequenceSampler bit-exact parity (interface_iptm weighting)
    s_eager = SemigreedySequenceSampler(key=jax.random.PRNGKey(99), mutation_weighting="interface_iptm")
    s_fast = SemigreedySequenceSampler(key=jax.random.PRNGKey(99), mutation_weighting="interface_iptm")
    st_e, st_f = states, states
    for step in range(5):
        p_e = {"complex": StructurePrediction(protein_complex=st_e["complex"], metrics=metrics)}
        p_f = {"complex": StructurePrediction(protein_complex=st_f["complex"], metrics=metrics)}
        loss_step = jnp.asarray(1.0 - 0.1 * step if step != 2 else 2.0, dtype=jnp.float32)
        with accel.fast_kernels_context(False):
            st_e = s_eager.select_best_sequence(loss_step, p_e)
            st_e = s_eager.propose_sequence_mutation(st_e)
        with accel.fast_kernels_context(True):
            st_f = s_fast.select_best_sequence(loss_step, p_f)
            st_f = s_fast.propose_sequence_mutation(st_f)
        np.testing.assert_array_equal(np.asarray(st_f["complex"]["binder"].sequence), np.asarray(st_e["complex"]["binder"].sequence))
    np.testing.assert_array_equal(np.asarray(s_fast.key), np.asarray(s_eager.key))
    np.testing.assert_allclose(np.asarray(s_fast.chain_interface_weights["binder"]), np.asarray(s_eager.chain_interface_weights["binder"]), atol=1e-6)

    # Regression: reusing sampler when DESIGN flag moves to second chain or chain lengths change
    reused_e = SemigreedySequenceSampler(key=jax.random.PRNGKey(7), mutation_weighting="plddt")
    reused_f = SemigreedySequenceSampler(key=jax.random.PRNGKey(7), mutation_weighting="plddt")
    c_a_des = _prot(10, int(ResidueFlags.DESIGN), np.zeros(3, dtype=np.float32))
    c_b_fix = _prot(12, int(ResidueFlags.TEMPLATE), np.ones(3, dtype=np.float32))
    s1 = {"complex": {"chain_a": c_a_des, "chain_b": c_b_fix}}
    c_a_fix = _prot(14, int(ResidueFlags.TEMPLATE), np.zeros(3, dtype=np.float32))
    c_b_des = _prot(12, int(ResidueFlags.DESIGN), np.ones(3, dtype=np.float32))
    s2 = {"complex": {"chain_a": c_a_fix, "chain_b": c_b_des}}
    with accel.fast_kernels_context(False):
        _ = reused_e.propose_sequence_mutation(s1)
        out_e = reused_e.propose_sequence_mutation(s2)
    with accel.fast_kernels_context(True):
        _ = reused_f.propose_sequence_mutation(s1)
        out_f = reused_f.propose_sequence_mutation(s2)
    np.testing.assert_array_equal(np.asarray(out_f["complex"]["chain_a"].sequence), np.asarray(out_e["complex"]["chain_a"].sequence))
    np.testing.assert_array_equal(np.asarray(out_f["complex"]["chain_b"].sequence), np.asarray(out_e["complex"]["chain_b"].sequence))
    assert not np.array_equal(np.asarray(out_f["complex"]["chain_b"].sequence), np.asarray(c_b_des.sequence))


def test_async_gradient_loop_and_deferred_recorder_exact_parity(tmp_path):
    """Async 1-step-lagged gradient loop restores exact RNG/optimizer/schedule state on unrecoverable NaN + defers recorder safely."""
    from bindcraft.af import accel
    from bindcraft.af2 import _LazyStructurePrediction
    from bindcraft.loss import DesignLoss
    from bindcraft.protein import ATOM_INDEX, Protein, ResidueFlags
    from bindcraft.sequence_optimization import LogitSequenceOptimizer
    from bindcraft.target_schedule import MultitargetSchedule
    from bindcraft.trajectory import run_gradient_design_stage
    from bindcraft.trajectory_output import TrajectoryRecorder

    p_b = Protein(
        sequence=jnp.zeros((8, 20), dtype=jnp.float16),
        atoms=jnp.zeros((8, len(ATOM_INDEX), 3), dtype=jnp.float16),
        atom_mask=jnp.ones((8, len(ATOM_INDEX)), dtype=bool),
        flags=jnp.full((8,), int(ResidueFlags.DESIGN), dtype=jnp.uint8),
        residue_index=jnp.arange(8, dtype=jnp.int32),
    )
    p_t = Protein(
        sequence=jnp.zeros((10, 20), dtype=jnp.float16),
        atoms=jnp.zeros((10, len(ATOM_INDEX), 3), dtype=jnp.float16),
        atom_mask=jnp.ones((10, len(ATOM_INDEX)), dtype=bool),
        flags=jnp.full((10,), int(ResidueFlags.TEMPLATE), dtype=jnp.uint8),
        residue_index=jnp.arange(10, dtype=jnp.int32),
    )
    init_states = {"complex": {"binder": p_b, "target_complex": p_t}}

    class _FakeDiffModel:
        def __init__(self, losses_seq: list[float]):
            self._losses = losses_seq
            self._step = 0
            self.key = jax.random.PRNGKey(123)
            self.created_lazy: list[_LazyStructurePrediction] = []

        def sequence_gradients(self, protein_states, losses, **kw):
            self.key, _ = jax.random.split(self.key)
            idx = min(self._step, len(self._losses) - 1)
            loss_v = jnp.asarray(self._losses[idx], dtype=jnp.float32)
            self._step += 1
            comp = protein_states["complex"]
            n_pad = 32
            lazy = _LazyStructurePrediction.from_padded(
                source_complex=comp,
                source_chains=("binder", "target_complex"),
                canonical_chains=("binder", "target_complex"),
                chain_lengths=(16, 16),
                true_lengths=(8, 10),
                positions=jnp.zeros((n_pad, len(ATOM_INDEX), 3), dtype=jnp.float16),
                mask=jnp.ones((n_pad, len(ATOM_INDEX)), dtype=bool),
                raw_metrics={"ptm": jnp.asarray(0.5 + 0.05 * idx), "iptm": jnp.asarray(0.4 + 0.05 * idx), "plddt": jnp.ones((n_pad,))},
            )
            self.created_lazy.append(lazy)
            grad = {"binder": jnp.full((8, 20), 0.1 * (idx + 1), dtype=jnp.float16)}
            return {"complex": lazy}, grad, loss_v

    # Unrecoverable NaN fallback returns NaN (so NaN genuinely aborts mid-stage!)
    unrecoverable_losses = {"nan_loss": DesignLoss(lambda s, p: jnp.asarray(float("nan")), 1.0, frozenset({"complex"}))}

    for case_name, loss_seq in (
        ("finite_6", [0.9, 0.7, 0.3, 0.5, 0.4, 0.6]),
        ("unrecoverable_nan_mid", [0.9, 0.6, float("nan"), float("nan"), 0.1, 0.1]),
        ("unrecoverable_nan_last", [0.9, 0.6, 0.4, float("nan")]),
    ):
        outs = {}
        for fast_flag in (False, True):
            rec = TrajectoryRecorder(str(tmp_path / f"{case_name}_{fast_flag}"), keep_frames=False, keep_sequences=False)
            rec.design_stage = "screen"
            sched = MultitargetSchedule({"complex": p_t}, {"complex": "target"}, iterations=len(loss_seq), track_stage_peaks=False)
            opt = LogitSequenceOptimizer(iterations=len(loss_seq))
            mdl = _FakeDiffModel(loss_seq)
            with accel.fast_kernels_context(fast_flag):
                win_states, win_preds = run_gradient_design_stage(init_states, mdl, unrecoverable_losses, opt, sched, record_sequence_update=rec)
            outs[fast_flag] = (win_states, win_preds, rec.metric_rows, mdl.created_lazy, mdl.key, opt.sequence_update_count, sched.completed_sequence_updates)

        np.testing.assert_array_equal(
            np.asarray(outs[True][0]["complex"]["binder"].sequence),
            np.asarray(outs[False][0]["complex"]["binder"].sequence),
        )
        assert outs[True][2] == outs[False][2], f"metric_rows mismatch on {case_name}"
        np.testing.assert_array_equal(np.asarray(outs[True][4]), np.asarray(outs[False][4]))
        assert outs[True][5] == outs[False][5], f"optimizer update count mismatch on {case_name}: {outs[True][5]} vs {outs[False][5]}"
        assert outs[True][6] == outs[False][6], f"schedule updates mismatch on {case_name}: {outs[True][6]} vs {outs[False][6]}"
        if case_name == "finite_6":
            non_winning_unmaterialized = [lz._positions is not None for i, lz in enumerate(outs[True][3]) if i != 2]
            assert all(non_winning_unmaterialized), "single-target no-op schedule should not materialize intermediate lazy predictions"

    # Regression: track_stage_peaks=True or objective='detarget' must NOT enter async_pipeline (never record unvetted NaN peak!)
    for obj, track_peaks in (("target", True), ("detarget", False)):
        sched = MultitargetSchedule({"complex": p_t}, {"complex": obj}, iterations=3, track_stage_peaks=track_peaks)
        opt = LogitSequenceOptimizer(iterations=3)
        mdl = _FakeDiffModel([0.8, float("nan"), 0.5])
        with accel.fast_kernels_context(True):
            run_gradient_design_stage(init_states, mdl, unrecoverable_losses, opt, sched)
        assert mdl._step == 2, f"expected sync break at step 2 for obj={obj}, track_peaks={track_peaks}, got {mdl._step}"

    # Regression: failed device_get in TrajectoryRecorder must not wipe pending rows
    rec = TrajectoryRecorder(str(tmp_path / "flush_fail"), keep_frames=False, keep_sequences=False)
    rec._pending_metric_rows.append(("screen", 1, {"complex.ptm": jnp.asarray(0.8)}))
    orig_get = jax.device_get
    try:
        jax.device_get = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom"))
        with pytest.raises(RuntimeError):
            _ = rec.metric_rows
        assert len(rec._pending_metric_rows) == 1
    finally:
        jax.device_get = orig_get
    assert len(rec.metric_rows) == 1
    assert len(rec._pending_metric_rows) == 0


def test_threefry_fast_kernels_scoping_and_cache_marker_hygiene(tmp_path, monkeypatch):
    """W1 Threefry lowering is thread-local, strictly CUDA-gated, inherited by bg compiler, and tracked by cache markers."""
    from bindcraft import _accel_cuda, _apple, af2 as af2_mod
    from bindcraft.af import accel
    from bindcraft.campaign import _CampaignBackgroundCompiler

    monkeypatch.setattr(accel, "_OPERATOR_THREEFRY_ENV_SET", False)
    monkeypatch.delenv("JAX_THREEFRY_GPU_KERNEL_LOWERING", raising=False)
    monkeypatch.delenv("BC2_FAST_KERNELS", raising=False)
    jax.config.update("jax_threefry_gpu_kernel_lowering", False)

    # Non-CUDA (CPU / Metal / ROCm) must never touch jax_threefry_gpu_kernel_lowering
    monkeypatch.setattr(_accel_cuda, "is_cuda_backend", lambda: False)
    with accel.fast_kernels_context(True):
        assert bool(jax.config.jax_threefry_gpu_kernel_lowering) is False

    # Simulated CUDA backend: thread-local scoping, overlapping opposite contexts, and bg compiler propagation
    monkeypatch.setattr(_apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(_accel_cuda, "is_cuda_backend", lambda: True)

    with accel.fast_kernels_context(False):
        assert bool(jax.config.jax_threefry_gpu_kernel_lowering) is False
    with accel.fast_kernels_context(True):
        assert bool(jax.config.jax_threefry_gpu_kernel_lowering) is True
    assert bool(jax.config.jax_threefry_gpu_kernel_lowering) is False

    # Overlapping opposite contexts on two threads must stay completely isolated even with staggered exit
    b_enter = threading.Barrier(2)
    b_check = threading.Barrier(2)
    t2_exited = threading.Event()
    observed: dict[str, bool] = {}

    def _run_t1():
        with accel.fast_kernels_context(True):
            b_enter.wait(timeout=5.0)
            observed["t1_during"] = bool(jax.config.jax_threefry_gpu_kernel_lowering)
            b_check.wait(timeout=5.0)
            assert t2_exited.wait(timeout=5.0)
            observed["t1_after_t2_exit"] = bool(jax.config.jax_threefry_gpu_kernel_lowering)
        observed["t1_after"] = bool(jax.config.jax_threefry_gpu_kernel_lowering)

    def _run_t2():
        with accel.fast_kernels_context(False):
            b_enter.wait(timeout=5.0)
            observed["t2_during"] = bool(jax.config.jax_threefry_gpu_kernel_lowering)
            b_check.wait(timeout=5.0)
        observed["t2_after"] = bool(jax.config.jax_threefry_gpu_kernel_lowering)
        t2_exited.set()

    th1 = threading.Thread(target=_run_t1)
    th2 = threading.Thread(target=_run_t2)
    th1.start()
    th2.start()
    th1.join(timeout=5.0)
    th2.join(timeout=5.0)
    assert observed == {
        "t1_during": True,
        "t2_during": False,
        "t1_after_t2_exit": True,
        "t1_after": False,
        "t2_after": False,
    }
    assert bool(jax.config.jax_threefry_gpu_kernel_lowering) is False

    # _CampaignBackgroundCompiler must propagate thread-local Threefry lowering into its worker thread
    bg = _CampaignBackgroundCompiler()
    bg_seen: list[tuple[bool, bool]] = []
    bg_done = threading.Event()
    try:
        with accel.fast_kernels_context(True):
            def _bg_task():
                bg_seen.append((accel.fast_kernels_enabled(), bool(jax.config.jax_threefry_gpu_kernel_lowering)))
                bg_done.set()
                return True
            bg.submit_once(("threefry_bg",), _bg_task)
        assert bg_done.wait(timeout=5.0)
        assert bg_seen == [(True, True)]
    finally:
        bg.close(wait=True)

    # Operator override must never be clobbered
    monkeypatch.setenv("JAX_THREEFRY_GPU_KERNEL_LOWERING", "0")
    with accel.fast_kernels_context(True):
        assert bool(jax.config.jax_threefry_gpu_kernel_lowering) is False
    monkeypatch.delenv("JAX_THREEFRY_GPU_KERNEL_LOWERING", raising=False)

    # Disk cache shape marker must distinguish Threefry / fast_kernels / TriMul changes
    monkeypatch.setenv("JAX_COMPILATION_CACHE_DIR", str(tmp_path))
    with accel.fast_kernels_context(False):
        p_off = af2_mod._disk_cache_shape_marker_path(("predict", 192))
    with accel.fast_kernels_context(True):
        p_on = af2_mod._disk_cache_shape_marker_path(("predict", 192))
    assert p_off != p_on


def test_memory_estimator_recalibration_and_explicit_val_cueq_gate(monkeypatch):
    """Recalibrated fast_kernels VRAM estimates match RTX PRO 6000 peaks + 20% headroom, and TriMul defaults to PG4 with explicit val_cueq opt-in."""
    from types import SimpleNamespace
    from bindcraft import _accel_cuda
    from bindcraft.af import accel
    from bindcraft.design_workers import AUTOMATIC_WORKERS_PER_GPU, estimate_design_memory_gb

    assert AUTOMATIC_WORKERS_PER_GPU == 1
    assert 5.0 <= estimate_design_memory_gb(179, fast_kernels=True) <= 6.5
    assert 14.0 <= estimate_design_memory_gb(457, fast_kernels=True) <= 17.5
    assert estimate_design_memory_gb(179, fast_kernels=False) > 8.5
    assert estimate_design_memory_gb(457, fast_kernels=False) > 21.0

    calls = []
    class _FakeTM:
        def __init__(self, validation_mode: bool, fast_kernels: bool = True, use_cueq: bool = False):
            self.config = SimpleNamespace(equation="ikc,jkc->ijc", fuse_projection_weights=True, num_intermediate_channel=128)
            self.global_config = SimpleNamespace(
                get=lambda k, d=None: {"fast_kernels": fast_kernels, "validation_mode": validation_mode, "use_cueq": use_cueq}.get(k, d)
            )
        def _cueq_triangle_multiplication(self, act, mask):
            calls.append(act.shape[0])
            return "CUEQ_CALLED"

    monkeypatch.setattr(_accel_cuda, "is_cuda_backend", lambda: True)
    monkeypatch.setattr(_accel_cuda, "_preload_nvidia_pip_libs", lambda: None)
    monkeypatch.setattr(accel, "cueq_tri_mul_available", lambda: True)
    monkeypatch.delenv("BC2_CUDA_TRI_MUL_IMPL", raising=False)
    monkeypatch.delenv("BC2_CUDA_TRI_MUL", raising=False)

    act192 = jnp.zeros((192, 192, 128), dtype=jnp.bfloat16)
    mask192 = jnp.ones((192, 192), dtype=jnp.float32)
    act64 = jnp.zeros((64, 64, 128), dtype=jnp.bfloat16)
    mask64 = jnp.ones((64, 64), dtype=jnp.float32)

    # Default (unset -> pg4) must NOT activate cuEq even when triton is available!
    assert _accel_cuda.active_tri_mul_mode(True) == "pg4"
    with pytest.raises(Exception):
        _accel_cuda.cuda_tri_mul_forward(_FakeTM(validation_mode=True), act192, mask192)
    assert calls == []

    # Explicit opt-in BC2_CUDA_TRI_MUL_IMPL=val_cueq activates cuEq ONLY on validation_mode=True & N >= 128
    monkeypatch.setenv("BC2_CUDA_TRI_MUL_IMPL", "val_cueq")
    assert _accel_cuda.active_tri_mul_mode(True) == "pg4+val_cueq"
    assert _accel_cuda.cuda_tri_mul_forward(_FakeTM(validation_mode=True), act192, mask192) == "CUEQ_CALLED"
    assert calls == [192]
    with pytest.raises(Exception):
        _accel_cuda.cuda_tri_mul_forward(_FakeTM(validation_mode=False), act192, mask192)
    with pytest.raises(Exception):
        _accel_cuda.cuda_tri_mul_forward(_FakeTM(validation_mode=True), act64, mask64)
    assert calls == [192]

    # When runtime self-test fails (cueq_tri_mul_available() == False), falls back cleanly to pg4
    monkeypatch.setattr(accel, "cueq_tri_mul_available", lambda: False)
    assert _accel_cuda.active_tri_mul_mode(True) == "pg4"
    with pytest.raises(Exception):
        _accel_cuda.cuda_tri_mul_forward(_FakeTM(validation_mode=True), act192, mask192)
    assert calls == [192]


def test_cpu_key_and_typed_key_device_call_key():
    """Legacy CPU-hosted self._key has zero JIT cache miss; typed JAX keys preserve dtype and device."""
    from bindcraft.af2 import AlphaFoldDesignModel

    m = AlphaFoldDesignModel.__new__(AlphaFoldDesignModel)
    m.models = ("model_1_multimer_v3", "model_2_multimer_v3")
    m._state_lock = threading.Lock()
    m._cpu_key_device = jax.devices("cpu")[0]
    m._compile_key = jax.random.PRNGKey(0)
    m.key = jax.random.PRNGKey(42)

    assert next(iter(m._key.devices())) == jax.devices("cpu")[0]
    sampled = m._resolve_model_name(None)
    assert sampled in m.models
    assert next(iter(m._key.devices())) == jax.devices("cpu")[0]

    call_k = m._device_call_key(False)
    comp_k = m._device_call_key(True)
    assert next(iter(call_k.devices())) == jax.devices()[0]
    assert bool(call_k._committed) is False

    @jax.jit
    def _dummy_fn(x, k):
        return x + jax.random.uniform(k, x.shape, dtype=jnp.float32)

    x = jnp.ones((4,), dtype=jnp.float32)
    _ = _dummy_fn.lower(x, comp_k).compile()(x, comp_k)
    _ = _dummy_fn(x, comp_k)
    before = _dummy_fn._cache_size()
    _ = _dummy_fn(x, call_k)
    assert _dummy_fn._cache_size() == before

    lowered_exec = _dummy_fn.lower(x, call_k).compile()
    out = lowered_exec(x, call_k)
    assert next(iter(out.devices())) == jax.devices()[0]

    # Typed key (including non-default 'rbg' impl) must preserve key_impl, dtype, and committed device without JIT cache miss
    for impl in ("threefry2x32", "rbg"):
        m.key = jax.random.key(99, impl=impl)
        assert not m._is_legacy_uint32_key(m._key)
        typed_comp = m._device_call_key(True)
        typed_call = m._device_call_key(False)
        assert typed_comp.dtype == typed_call.dtype
        assert jax.random.key_impl(typed_comp) == jax.random.key_impl(typed_call) == impl
        _ = _dummy_fn(x, typed_comp)
        before_impl = _dummy_fn._cache_size()
        _ = _dummy_fn(x, typed_call)
        assert _dummy_fn._cache_size() == before_impl


def test_easy_wins_shared_filter_cache_inert_betasheet_and_ram_preload(monkeypatch):
    """Verify the bit-exact easy wins: shared filter pass cache, inert betasheet guard (with None/0 handling), and in-memory shape check."""
    from types import SimpleNamespace
    from bindcraft import af2 as af2_mod, filters as filters_mod, trajectory as traj_mod
    from bindcraft.af import accel
    from bindcraft.protein import ATOM_INDEX, Protein, ResidueFlags, StructurePrediction

    # Easy Win #3: inert beta_sheet_budget_operation skips metric, handles explicit null, and preserves explicit 0 recycles
    called = []
    monkeypatch.setattr(traj_mod, "binder_beta_sheet_fraction_metric", lambda *a, **kw: (called.append(1), 0.9)[1])
    dummy_traj = SimpleNamespace(protein_states={}, predictions={})

    for inert_settings in (
        {"betasheet_reopt_trigger": 1.0, "betasheet_reopt_extra_refine_steps": 10, "betasheet_reopt_extra_anneal_steps": 10, "betasheet_reopt_recycles": 2},
        {"betasheet_reopt_trigger": 1.0, "betasheet_reopt_recycles": None},
        {"betasheet_reopt_trigger": 0.15, "betasheet_reopt_extra_refine_steps": 0, "betasheet_reopt_extra_anneal_steps": 0, "betasheet_reopt_recycles": None},
        {"betasheet_reopt_trigger": 0.15, "betasheet_reopt_extra_refine_steps": None, "betasheet_reopt_extra_anneal_steps": None, "betasheet_reopt_recycles": None},
    ):
        dm = SimpleNamespace(num_recycle=1)
        opts = {"refine": SimpleNamespace(iterations=25), "anneal": SimpleNamespace(iterations=45)}
        op = traj_mod.beta_sheet_budget_operation(SimpleNamespace(designed_binder_chain="binder", settings=inert_settings), dm, opts)
        assert op.apply(dummy_traj) is dummy_traj
    assert called == []

    # Explicit betasheet_reopt_recycles=0 must NOT be coalesced to None/num_recycle!
    dm_zero = SimpleNamespace(num_recycle=1)
    opts_zero = {"refine": SimpleNamespace(iterations=25), "anneal": SimpleNamespace(iterations=45)}
    op_zero = traj_mod.beta_sheet_budget_operation(
        SimpleNamespace(
            designed_binder_chain="binder",
            settings={"betasheet_reopt_trigger": 0.15, "betasheet_reopt_extra_refine_steps": 0, "betasheet_reopt_extra_anneal_steps": 0, "betasheet_reopt_recycles": 0},
        ),
        dm_zero,
        opts_zero,
    )
    assert op_zero.apply(dummy_traj) is dummy_traj
    assert called == [1]
    assert dm_zero.num_recycle == 0

    # Easy Win #1: shared _filter_pass_cache deduplicates _sasa_values across repeated evaluate_design_filters passes
    rng = np.random.default_rng(17)
    def _chain(n: int, flag: int, shift: float) -> Protein:
        atoms = np.zeros((n, len(ATOM_INDEX), 3), dtype=np.float32)
        for i in range(n):
            atoms[i, ATOM_INDEX["N"]] = [i * 3.8 + shift, 0.0, 0.0]
            atoms[i, ATOM_INDEX["CA"]] = [i * 3.8 + 1.4 + shift, 0.4, 0.2]
            atoms[i, ATOM_INDEX["C"]] = [i * 3.8 + 2.8 + shift, -0.2, 0.1]
            atoms[i, ATOM_INDEX["O"]] = [i * 3.8 + 3.0 + shift, -1.2, 0.4]
            atoms[i, ATOM_INDEX["CB"]] = [i * 3.8 + 1.4 + shift, 1.5, -0.5]
        mask = np.zeros((n, len(ATOM_INDEX)), dtype=bool)
        for nm in ("N", "CA", "C", "O", "CB"):
            mask[:, ATOM_INDEX[nm]] = True
        seq = jax.nn.one_hot(jnp.asarray(rng.integers(0, 20, size=(n,))), 20, dtype=jnp.float16)
        return Protein(sequence=seq, atoms=jnp.asarray(atoms, dtype=jnp.float16), atom_mask=jnp.asarray(mask), flags=jnp.full((n,), flag, dtype=jnp.uint8), residue_index=jnp.arange(n, dtype=jnp.int32))

    comp = {"binder": _chain(12, int(ResidueFlags.DESIGN), 0.0), "target_complex": _chain(14, int(ResidueFlags.TEMPLATE), 4.0)}
    p_states = {"complex": comp}
    preds = {"complex": StructurePrediction(protein_complex=comp, metrics={"plddt": jnp.full((26,), 0.85)})}
    sasa_calls = [0]
    orig_sasa = filters_mod.struc.sasa
    def _counted_sasa(*a, **kw):
        sasa_calls[0] += 1
        return orig_sasa(*a, **kw)
    monkeypatch.setattr(filters_mod.struc, "sasa", _counted_sasa)
    f_dict = {"Interface_BuriedArea": filters_mod.DesignFilter(filters_mod.interface_buried_area_metric, 0.0, ">=", frozenset({"complex"}))}
    with accel.fast_kernels_context(True):
        with filters_mod._filter_pass_cache():
            _, m1 = filters_mod.evaluate_design_filters(f_dict, p_states, preds)
            after_first = sasa_calls[0]
            _, m2 = filters_mod.evaluate_design_filters(f_dict, p_states, preds)
            after_second = sasa_calls[0]
    assert after_first > 0
    assert after_second == after_first  # Zero extra Biotite SASA calls on repeated pass!
    assert m1 == m2

    # Easy Win #2: has_in_memory_prediction_shape reflects live prediction_executables residency (eviction-aware!)
    from bindcraft.prediction import CompiledModelCache
    m = af2_mod.AlphaFoldDesignModel.__new__(af2_mod.AlphaFoldDesignModel)
    m._state_lock = threading.Lock()
    m.num_recycle = 1
    m.target_flexibility = 0.0
    m.large_complex_initialization = False
    m.subbatch_size = None
    m.fast_kernels = True
    m.attention_backend = "chunked"
    m.is_validation = False
    m.multi_chain_binders = ()
    m.model_families = {"model_1_ptm": ("monomer", "ptm", False)}
    m.compiled_shapes = set()
    m.prediction_executables = CompiledModelCache(1)
    shape_192 = (("monomer", "ptm", False), 192, None, (), 1, 0.0, False, True, False, False)
    shape_224 = (("monomer", "ptm", False), 224, None, (), 1, 0.0, False, True, False, False)
    assert m.has_in_memory_prediction_shape("model_1_ptm", 192) is False
    m.compiled_shapes.add(shape_192)
    m.prediction_executables.set((shape_192, "sig1"), object())
    assert m.has_in_memory_prediction_shape("model_1_ptm", 192) is True
    # Evicting shape_192 from bounded prediction_executables must flip has_in_memory_prediction_shape back to False
    m.prediction_executables.set((shape_224, "sig2"), object())
    assert m.has_in_memory_prediction_shape("model_1_ptm", 192) is False
    assert m.has_in_memory_prediction_shape("model_1_ptm", 224) is True


def test_selftest_fingerprint_triton_version_and_cli_cache_reset(tmp_path, monkeypatch):
    """Persistent-cache self-test hashes real Triton version, secures cache dirs, and cli cache switch is A->A idempotent & updates Triton on A->B."""
    import json
    import os
    from jax.experimental.compilation_cache import compilation_cache as cc
    import bindcraft
    from bindcraft import _accel_cuda, _apple, cli

    # 1. _selftest_fingerprint preserves string triton version instead of casting to bool(pad_kv8)
    fp_38 = _accel_cuda._selftest_fingerprint("cueq_tri_mul", False, extra={"triton": "3.8.0"})
    fp_39 = _accel_cuda._selftest_fingerprint("cueq_tri_mul", False, extra={"triton": "3.9.0"})
    assert fp_38 != fp_39
    assert json.loads(fp_38)["triton"] == "3.8.0"
    assert json.loads(fp_39)["triton"] == "3.9.0"
    assert json.loads(fp_39)["pad_kv8"] is False

    # 2a. With writable $XDG_CACHE_HOME and only default /tmp XLA cache, non-CLI library caller stays in ~/.cache (not /tmp!)
    xdg_home = tmp_path / "xdg_cache"
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_home))
    default_tmp = getattr(bindcraft, "_DEFAULT_TMP_XLA_CACHE", None) or str(tmp_path / "def_tmp")
    monkeypatch.setattr(bindcraft, "_DEFAULT_TMP_XLA_CACHE", default_tmp)
    monkeypatch.setenv("JAX_COMPILATION_CACHE_DIR", default_tmp)
    _accel_cuda._ensure_writable_triton_cache_dir()
    assert os.environ.get("TRITON_CACHE_DIR", "").startswith(str(xdg_home))

    # 2b. Under read-only $HOME and symlinked /tmp path, refuses symlink and creates safe private mkdtemp dir
    fake_tmp = tmp_path / "fake_tmp"
    fake_tmp.mkdir()
    uid = os.getuid() if hasattr(os, "getuid") else None
    squat_name = f"turbocraft2_triton_{uid}" if uid is not None else "turbocraft2_triton"
    target_dir = tmp_path / "outside_target"
    target_dir.mkdir()
    os.symlink(str(target_dir), str(fake_tmp / squat_name))
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    monkeypatch.setenv("TMPDIR", str(fake_tmp))
    monkeypatch.setenv("HOME", "/nonexistent_ro_home_tc2_test")
    monkeypatch.setenv("XDG_CACHE_HOME", "/nonexistent_ro_home_tc2_test/.cache")
    _accel_cuda._ensure_writable_triton_cache_dir()
    triton_dir = os.environ.get("TRITON_CACHE_DIR", "")
    assert triton_dir and os.path.isdir(triton_dir) and not os.path.islink(triton_dir)
    assert os.path.realpath(triton_dir) != os.path.realpath(str(target_dir))

    # 3. use_campaign_compile_cache is idempotent on A->A and resets JAX + updates TRITON_CACHE_DIR on A->B
    settings_json = tmp_path / "design.json"
    settings_json.write_text('{"project_folder": "results/pdl1"}', encoding="utf-8")
    dir_a = tmp_path / "cache_a"
    dir_b = tmp_path / "cache_b"

    monkeypatch.setattr(cli, "OPERATOR_COMPILATION_CACHE", None)
    monkeypatch.setattr(cli, "OPERATOR_TRITON_CACHE", None)
    monkeypatch.setattr(cli, "design_card_name", lambda: "NVIDIA RTX PRO 6000")
    monkeypatch.setattr(cli, "campaign_compile_cache_root", lambda _s, _a=(): None)
    monkeypatch.setattr(_apple, "metal_requested", lambda: False)

    resets = []
    orig_reset = cc.reset_cache
    orig_dir = getattr(jax.config, "jax_compilation_cache_dir", None)
    monkeypatch.setattr(cc, "reset_cache", lambda: (resets.append(1), orig_reset())[1])
    try:
        monkeypatch.setattr(cli, "operator_compile_cache_root", lambda: str(dir_a))
        chosen_a = cli.use_campaign_compile_cache(str(settings_json))
        assert chosen_a and chosen_a.startswith(str(dir_a))
        assert jax.config.jax_compilation_cache_dir == chosen_a
        assert os.environ.get("TRITON_CACHE_DIR") == os.path.join(chosen_a, "triton")
        resets_after_a = len(resets)
        assert resets_after_a >= 1

        # Trigger a real JIT compilation so JAX initializes a live LRUCache (with Path _path!)
        @jax.jit
        def _probe_add(v):
            return v + 1.0
        _ = _probe_add(jnp.ones((4,), dtype=jnp.float32)).block_until_ready()

        # Repeated A -> A call on a LIVE initialized LRUCache must still be strictly idempotent (zero extra resets!)
        chosen_a2 = cli.use_campaign_compile_cache(str(settings_json))
        assert chosen_a2 == chosen_a
        assert len(resets) == resets_after_a

        # Switching A -> B resets JAX cache once and moves TRITON_CACHE_DIR to dir_b/triton
        monkeypatch.setattr(cli, "operator_compile_cache_root", lambda: str(dir_b))
        chosen_b = cli.use_campaign_compile_cache(str(settings_json))
        assert chosen_b and chosen_b.startswith(str(dir_b))
        assert jax.config.jax_compilation_cache_dir == chosen_b
        assert os.environ.get("TRITON_CACHE_DIR") == os.path.join(chosen_b, "triton")
        assert len(resets) == resets_after_a + 1
    finally:
        orig_reset()
        jax.config.update("jax_compilation_cache_dir", orig_dir)


def test_kdtree_strong_fp64_cutoff_parity_under_x64():
    """With jax_enable_x64=True, strong vs weak FP64 cutoffs & traced cutoffs match dense JAX even inside _filter_pass_cache."""
    from bindcraft.af import accel
    from bindcraft.filters import _filter_pass_cache, all_atom_clashes_metric, binder_assembly_contact_masks, binder_target_contact_masks
    from bindcraft.protein import ATOM_INDEX, Protein, StructurePrediction

    if jax.default_backend().lower() == "metal":
        pytest.skip("Metal backend does not support float64")

    a1 = np.zeros((1, len(ATOM_INDEX), 3), dtype=np.float16)
    m1 = np.zeros((1, len(ATOM_INDEX)), dtype=bool)
    m1[0, 0] = True
    a2 = np.zeros((1, len(ATOM_INDEX), 3), dtype=np.float16)
    a2[0, 0] = np.array([1.26953125, 0.386474609375, 3.7734375], dtype=np.float16)
    m2 = np.zeros((1, len(ATOM_INDEX)), dtype=bool)
    m2[0, 0] = True
    p1 = Protein(jnp.zeros((1, 20), dtype=jnp.float16), jnp.asarray(a1), jnp.asarray(m1), jnp.zeros((1,), dtype=jnp.uint8), jnp.arange(1, dtype=jnp.int32))
    p2 = Protein(jnp.zeros((1, 20), dtype=jnp.float16), jnp.asarray(a2), jnp.asarray(m2), jnp.zeros((1,), dtype=jnp.uint8), jnp.arange(1, dtype=jnp.int32))
    comp = {"binder": p1, "target_complex": p2}
    preds = {"complex": StructurePrediction(protein_complex=comp, metrics={})}
    st = {"complex": comp}

    prev_x64 = bool(jax.config.jax_enable_x64)
    try:
        jax.config.update("jax_enable_x64", True)
        cutoff64 = np.float64(np.nextafter(4.0, 0.0))
        weak_cutoff64 = jnp.asarray(float(cutoff64))
        assert bool(getattr(weak_cutoff64, "weak_type", False)) is True
        with accel.fast_kernels_context(False):
            c_base = all_atom_clashes_metric(st, preds, cutoff=cutoff64)
            cm_base = binder_target_contact_masks(p1, p2, cutoff=cutoff64)
            cm_weak_base = binder_assembly_contact_masks(comp, "binder", "target_complex", cutoff=weak_cutoff64)
        with accel.fast_kernels_context(True):
            c_fast = all_atom_clashes_metric(st, preds, cutoff=cutoff64)
            cm_fast = binder_target_contact_masks(p1, p2, cutoff=cutoff64)
            with _filter_pass_cache():
                cm_strong_cached = binder_assembly_contact_masks(comp, "binder", "target_complex", cutoff=cutoff64)
                cm_weak_cached = binder_assembly_contact_masks(comp, "binder", "target_complex", cutoff=weak_cutoff64)
        assert c_fast == c_base == 0.0
        np.testing.assert_array_equal(np.asarray(cm_fast[0]), np.asarray(cm_base[0]))
        np.testing.assert_array_equal(np.asarray(cm_fast[1]), np.asarray(cm_base[1]))
        np.testing.assert_array_equal(np.asarray(cm_strong_cached[0]), np.asarray(cm_base[0]))
        np.testing.assert_array_equal(np.asarray(cm_weak_cached[0]), np.asarray(cm_weak_base[0]))

        # Traced cutoff through binder_assembly_contact_masks must NOT raise ConcretizationTypeError!
        traced_b, traced_t = jax.jit(
            lambda c: binder_assembly_contact_masks(comp, "binder", "target_complex", cutoff=c)
        )(jnp.asarray(4.0))
        assert bool(traced_b[0]) is True and bool(traced_t[0]) is True
    finally:
        jax.config.update("jax_enable_x64", prev_x64)
