# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
"""Tests for Lane L3: background compilation of existing 32-aa ProteinMPNN signatures."""
from __future__ import annotations

import inspect
from pathlib import Path
import threading
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bindcraft import _accel_cuda, campaign
from bindcraft.protein import ATOM_INDEX, BINDER_ALONE, Protein, ResidueFlags
from bindcraft.proteinmpnn import ProteinMPNNSequenceModel

_REPO_ROOT = Path(__file__).resolve().parent.parent
_MPNN_WEIGHTS_DIR = str(_REPO_ROOT / "bindcraft" / "weights" / "proteinmpnn" / "weights_neutral")


def _make_protein(rng: np.random.Generator, n: int, flag: int, shift: np.ndarray) -> Protein:
    atoms = np.zeros((n, len(ATOM_INDEX), 3), dtype=np.float32)
    for i in range(n):
        base = shift + np.array([i * 1.6, np.sin(i * 0.7) * 2.5, np.cos(i * 0.7) * 2.5], dtype=np.float32)
        atoms[i, ATOM_INDEX["N"]] = base
        atoms[i, ATOM_INDEX["CA"]] = base + np.array([1.2, 0.4, 0.2], dtype=np.float32)
        atoms[i, ATOM_INDEX["C"]] = base + np.array([2.4, -0.2, 0.1], dtype=np.float32)
        atoms[i, ATOM_INDEX["O"]] = base + np.array([2.7, -1.2, 0.4], dtype=np.float32)
        atoms[i, ATOM_INDEX["CB"]] = base + np.array([1.3, 1.5, -0.5], dtype=np.float32)
    mask = np.zeros((n, len(ATOM_INDEX)), dtype=bool)
    for nm in ("N", "CA", "C", "O", "CB"):
        mask[:, ATOM_INDEX[nm]] = True
    seq_idx = rng.integers(0, 20, size=(n,))
    seq = jax.nn.one_hot(jnp.asarray(seq_idx), 20, dtype=jnp.float16)
    return Protein(
        sequence=seq,
        atoms=jnp.asarray(atoms, dtype=jnp.float16),
        atom_mask=jnp.asarray(mask),
        flags=jnp.full((n,), flag, dtype=jnp.uint8),
        residue_index=jnp.arange(1, n + 1, dtype=jnp.int32),
    )


def _make_single_target_state(seed: int, binder_len: int, target_len: int = 40) -> dict[str, dict[str, Protein]]:
    rng = np.random.default_rng(seed)
    binder = _make_protein(rng, binder_len, int(ResidueFlags.DESIGN), np.zeros(3, dtype=np.float32))
    target = _make_protein(rng, target_len, int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), np.array([5.0, 1.0, 0.0], dtype=np.float32))
    return {"complex": {"binder": binder, "target_complex": target}}


def _install_apply_trace_counter(mpnn: ProteinMPNNSequenceModel) -> list[int]:
    """Count Python traces of mpnn_sampler.apply (only increments on JIT trace miss)."""
    counts = [0]
    orig_apply = mpnn.mpnn_sampler.apply

    def _counting_apply(*args, **kwargs):
        counts[0] += 1
        return orig_apply(*args, **kwargs)

    mpnn.mpnn_sampler = mpnn.mpnn_sampler._replace(apply=_counting_apply)
    return counts


def _assert_candidates_bit_exact(ref: list[dict], cand: list[dict]) -> None:
    assert len(ref) == len(cand)
    for r_item, c_item in zip(ref, cand):
        assert set(r_item) == set(c_item)
        for state_name in r_item:
            r_pred, c_pred = r_item[state_name], c_item[state_name]
            assert set(r_pred.protein_complex) == set(c_pred.protein_complex)
            for cname in r_pred.protein_complex:
                np.testing.assert_array_equal(
                    np.asarray(r_pred.protein_complex[cname].sequence),
                    np.asarray(c_pred.protein_complex[cname].sequence),
                )
            for mname in r_pred.metrics:
                np.testing.assert_array_equal(
                    np.asarray(r_pred.metrics[mname]),
                    np.asarray(c_pred.metrics[mname]),
                )


def test_compile_only_preserves_key_zero_retrace_and_bit_exact_seeded_outputs():
    """compile_candidates never mutates self.key, eliminates foreground retrace, and is bit-exact."""
    states = _make_single_target_state(seed=7, binder_len=24, target_len=36)
    seed_key = jax.random.PRNGKey(1234)

    ref_model = ProteinMPNNSequenceModel(data_dir=_MPNN_WEIGHTS_DIR, key=seed_key, variant="negative")
    cand_model = ProteinMPNNSequenceModel(data_dir=_MPNN_WEIGHTS_DIR, key=seed_key, variant="negative")
    traces = _install_apply_trace_counter(cand_model)

    key_before = np.asarray(cand_model.key).copy()
    assert cand_model.compile_candidates(states, candidate_count=4) is True
    # Zero RNG key mutation during compile-only
    np.testing.assert_array_equal(np.asarray(cand_model.key), key_before)
    assert traces[0] == 1

    # Second compile_candidates for the same signature is an immediate cache hit (no re-lower)
    assert cand_model.compile_candidates(states, candidate_count=4) is True
    assert traces[0] == 1

    ref_out = ref_model.predict_candidates(states, candidate_count=4)
    cand_out = cand_model.predict_candidates(states, candidate_count=4)

    # Foreground predict_candidates hit the precompiled signature with zero re-trace!
    assert traces[0] == 1
    _assert_candidates_bit_exact(ref_out, cand_out)
    np.testing.assert_array_equal(np.asarray(ref_model.key), np.asarray(cand_model.key))


def test_tied_multitarget_compile_only_zero_retrace_and_bit_exact_parity():
    """compile_tied_candidates matches float32 separated atoms, tied groups, and batch size exactly."""
    rng = np.random.default_rng(19)
    binder = _make_protein(rng, 22, int(ResidueFlags.DESIGN), np.zeros(3, dtype=np.float32))
    t_a = _make_protein(rng, 30, int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), np.array([5.0, 0.0, 0.0], dtype=np.float32))
    t_b = _make_protein(rng, 38, int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), np.array([0.0, 5.0, 0.0], dtype=np.float32))
    states = {
        "state_a": {"binder": binder, "target_state_a": t_a},
        "state_b": {"binder": binder, "target_state_b": t_b},
    }
    seed_key = jax.random.PRNGKey(99)

    ref_model = ProteinMPNNSequenceModel(data_dir=_MPNN_WEIGHTS_DIR, key=seed_key, variant="negative", target_pad_length=64)
    cand_model = ProteinMPNNSequenceModel(data_dir=_MPNN_WEIGHTS_DIR, key=seed_key, variant="negative", target_pad_length=64)
    traces = _install_apply_trace_counter(cand_model)

    key_before = np.asarray(cand_model.key).copy()
    assert cand_model.compile_tied_candidates(states, candidate_count=3) is True
    np.testing.assert_array_equal(np.asarray(cand_model.key), key_before)
    assert traces[0] == 1

    ref_out = ref_model.predict_tied_candidates(states, candidate_count=3)
    cand_out = cand_model.predict_tied_candidates(states, candidate_count=3)

    assert traces[0] == 1
    _assert_candidates_bit_exact(ref_out, cand_out)
    np.testing.assert_array_equal(np.asarray(ref_model.key), np.asarray(cand_model.key))


def test_symmetric_oligomer_and_untied_multitarget_signature_matching():
    """Symmetric multi-chain binders and untied multi-target per-state counts hit compiled cache cleanly."""
    rng = np.random.default_rng(31)
    b0 = _make_protein(rng, 20, int(ResidueFlags.DESIGN), np.zeros(3, dtype=np.float32))
    b1 = _make_protein(rng, 20, int(ResidueFlags.DESIGN), np.array([0.0, 0.0, 4.0], dtype=np.float32))
    t = _make_protein(rng, 34, int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), np.array([5.0, 1.0, 0.0], dtype=np.float32))
    dimer_states = {"complex": {"binder_0": b0, "binder_1": b1, "target_complex": t}}
    mcb = (("binder_0", "binder_1"),)
    seed_key = jax.random.PRNGKey(77)

    ref_dimer = ProteinMPNNSequenceModel(data_dir=_MPNN_WEIGHTS_DIR, key=seed_key, variant="negative", multi_chain_binders=mcb)
    cand_dimer = ProteinMPNNSequenceModel(data_dir=_MPNN_WEIGHTS_DIR, key=seed_key, variant="negative", multi_chain_binders=mcb)
    traces_dimer = _install_apply_trace_counter(cand_dimer)

    assert cand_dimer.compile_candidates(dimer_states, candidate_count=2) is True
    assert traces_dimer[0] == 1
    ref_out = ref_dimer.predict_candidates(dimer_states, candidate_count=2)
    cand_out = cand_dimer.predict_candidates(dimer_states, candidate_count=2)
    assert traces_dimer[0] == 1
    _assert_candidates_bit_exact(ref_out, cand_out)

    # Untied multi-target with 5 candidates -> 3 for state_a, 2 for state_b (distinct batch sizes)
    b = _make_protein(rng, 22, int(ResidueFlags.DESIGN), np.zeros(3, dtype=np.float32))
    ta = _make_protein(rng, 30, int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), np.array([5.0, 0.0, 0.0], dtype=np.float32))
    tb = _make_protein(rng, 38, int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), np.array([0.0, 5.0, 0.0], dtype=np.float32))
    ref_ut = ProteinMPNNSequenceModel(data_dir=_MPNN_WEIGHTS_DIR, key=seed_key, variant="negative")
    cand_ut = ProteinMPNNSequenceModel(data_dir=_MPNN_WEIGHTS_DIR, key=seed_key, variant="negative")
    traces_ut = _install_apply_trace_counter(cand_ut)

    assert cand_ut.compile_candidates({"state_a": {"binder": b, "target_a": ta}}, candidate_count=3) is True
    assert cand_ut.compile_candidates({"state_b": {"binder": b, "target_b": tb}}, candidate_count=2) is True
    assert traces_ut[0] == 2

    ref_a = ref_ut.predict_candidates({"state_a": {"binder": b, "target_a": ta}}, candidate_count=3)
    ref_b = ref_ut.predict_candidates({"state_b": {"binder": b, "target_b": tb}}, candidate_count=2)
    cand_a = cand_ut.predict_candidates({"state_a": {"binder": b, "target_a": ta}}, candidate_count=3)
    cand_b = cand_ut.predict_candidates({"state_b": {"binder": b, "target_b": tb}}, candidate_count=2)
    assert traces_ut[0] == 2
    _assert_candidates_bit_exact(ref_a, cand_a)
    _assert_candidates_bit_exact(ref_b, cand_b)


def test_bg_compiler_thread_safety_and_cache_eviction():
    """Concurrent background compile via _CampaignBackgroundCompiler and cache eviction stay thread-safe."""
    states_s1 = _make_single_target_state(seed=101, binder_len=20, target_len=36)  # total 56 -> 64
    states_s2 = _make_single_target_state(seed=102, binder_len=40, target_len=36)  # total 76 -> 96
    seed_key = jax.random.PRNGKey(555)

    ref_model = ProteinMPNNSequenceModel(data_dir=_MPNN_WEIGHTS_DIR, key=seed_key, variant="negative", max_cache_size=1)
    cand_model = ProteinMPNNSequenceModel(data_dir=_MPNN_WEIGHTS_DIR, key=seed_key, variant="negative", max_cache_size=1)

    bg = campaign._CampaignBackgroundCompiler()
    try:
        bg.submit_once(("mpnn_s1",), lambda: cand_model.compile_candidates(states_s1, candidate_count=2, compile_blocking=False))
        bg.wait_idle()
        key_after_bg = np.asarray(cand_model.key).copy()
        np.testing.assert_array_equal(key_after_bg, np.asarray(seed_key))

        # Evict s1 by compiling s2 (max_cache_size=1); _compiled_signatures must prune stale s1 entry!
        bg.submit_once(("mpnn_s2",), lambda: cand_model.compile_candidates(states_s2, candidate_count=2, compile_blocking=False))
        bg.wait_idle()
        assert len(cand_model.prediction_compile_cache.compiled_functions) == 1
        assert len(cand_model._compiled_signatures) == 1

        # Re-compiling s1 works cleanly after eviction and matches reference bit-for-bit
        assert cand_model.compile_candidates(states_s1, candidate_count=2) is True
        ref_out = ref_model.predict_candidates(states_s1, candidate_count=2)
        cand_out = cand_model.predict_candidates(states_s1, candidate_count=2)
        _assert_candidates_bit_exact(ref_out, cand_out)
    finally:
        bg.close(wait=True)


def test_bg_scheduler_mpnn_priority_vram_dedup_and_modes(monkeypatch):
    """_make_bg_scheduler orders MPNN after design_predict & before val_predict, respects VRAM/modes/dedup."""
    monkeypatch.setenv("BC2_BG_COMPILE", "1")
    monkeypatch.setattr(campaign._apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(_accel_cuda, "is_cuda_backend", lambda: True)
    monkeypatch.setattr(_accel_cuda, "effective_cuda_vram_gib", lambda: 24.0)

    rng = np.random.default_rng(88)
    t115 = _make_protein(rng, 115, int(ResidueFlags.TEMPLATE), np.zeros(3, dtype=np.float32))
    t100 = _make_protein(rng, 100, int(ResidueFlags.TEMPLATE), np.zeros(3, dtype=np.float32))
    t110 = _make_protein(rng, 110, int(ResidueFlags.TEMPLATE), np.zeros(3, dtype=np.float32))
    t_det = _make_protein(rng, 115, int(ResidueFlags.TEMPLATE), np.zeros(3, dtype=np.float32))

    fake_af = SimpleNamespace(
        length_bucket_size=32,
        target_pad_length=0,
        model_families={"model_1_multimer_v3": ("multimer",)},
        has_in_memory_prediction_shape=lambda *a, **kw: False,
    )
    fake_val = SimpleNamespace(
        model_families={"model_3_multimer_v3": ("multimer",)},
        has_in_memory_prediction_shape=lambda *a, **kw: False,
    )

    mpnn_calls: list[tuple] = []

    class _SpyMPNN:
        length_bucket_size = 32
        target_pad_length = 0
        def compile_candidates(self, states, candidate_count=1, compile_blocking=True):
            mpnn_calls.append(("untied", tuple(states), candidate_count, compile_blocking))
            return True
        def compile_tied_candidates(self, states, candidate_count=1, compile_blocking=True):
            mpnn_calls.append(("tied", tuple(states), candidate_count, compile_blocking))
            return True

    spy_mpnn = _SpyMPNN()
    submitted: list[tuple[tuple, object]] = []

    class _CapBG:
        def __init__(self):
            self.seen = set()
        def submit_once(self, task_key, fn):
            if task_key in self.seen:
                return
            self.seen.add(task_key)
            submitted.append((task_key, fn))

    bg = _CapBG()
    ds = SimpleNamespace(
        binder=SimpleNamespace(copies=1),
        filters={},
        binder_shapes=(),
        prepared_states=(SimpleNamespace(name="hPDL1", objective="target", crop_length_bounds=None),),
        settings={"sequence_candidates": 10},
    )
    key = jax.random.PRNGKey(0)

    # 1. Priority ordering: design_predict -> mpnn_predict -> val_predict
    sched = campaign._make_bg_scheduler(
        bg_compiler=bg,
        alphafold_model=fake_af,
        validation_model=fake_val,
        validation_models=("model_3_multimer_v3",),
        design_settings=ds,
        key=key,
        trajectory_random_key=jax.random.fold_in(key, 1),
        trajectory_seed=0,
        trajectory_targets={"hPDL1": t115},
        drawn_binder_length=74,
        trajectory_length=96,
        next_length_bucket=None,
        next_trajectory_number=2,
        design_reps=("model_1_multimer_v3",),
        design_cfg=(1, 0.0, False),
        val_cfg=(3, 0.0, False),
        compiled_length_buckets=set(),
        compiled_buckets_lock=threading.Lock(),
        binder_chain_lengths=(74,),
        mpnn_model=spy_mpnn,
    )
    sched()
    kinds = [tk[0] for tk, _ in submitted]
    assert kinds == ["design_predict", "mpnn_predict", "val_predict"]

    # 2. Varlen dedup: T2 (63 + 115 -> (77, 115)) matches T1 (74 + 115 -> (77, 115)); T4 (94 + 115 -> (109, 115)) is new!
    sched_t2 = campaign._make_bg_scheduler(
        bg_compiler=bg,
        alphafold_model=fake_af,
        validation_model=None,
        validation_models=(),
        design_settings=ds,
        key=key,
        trajectory_random_key=jax.random.fold_in(key, 2),
        trajectory_seed=0,
        trajectory_targets={"hPDL1": t115},
        drawn_binder_length=63,
        trajectory_length=64,
        next_length_bucket=None,
        next_trajectory_number=3,
        design_reps=("model_1_multimer_v3",),
        design_cfg=(1, 0.0, False),
        val_cfg=None,
        compiled_length_buckets=set(),
        compiled_buckets_lock=threading.Lock(),
        binder_chain_lengths=(63,),
        mpnn_model=spy_mpnn,
    )
    sched_t2()
    assert sum(1 for tk, _ in submitted if tk[0] == "mpnn_predict") == 1

    sched_t4 = campaign._make_bg_scheduler(
        bg_compiler=bg,
        alphafold_model=fake_af,
        validation_model=None,
        validation_models=(),
        design_settings=ds,
        key=key,
        trajectory_random_key=jax.random.fold_in(key, 4),
        trajectory_seed=0,
        trajectory_targets={"hPDL1": t115},
        drawn_binder_length=94,
        trajectory_length=96,
        next_length_bucket=None,
        next_trajectory_number=5,
        design_reps=("model_1_multimer_v3",),
        design_cfg=(1, 0.0, False),
        val_cfg=None,
        compiled_length_buckets=set(),
        compiled_buckets_lock=threading.Lock(),
        binder_chain_lengths=(94,),
        mpnn_model=spy_mpnn,
    )
    sched_t4()
    assert sum(1 for tk, _ in submitted if tk[0] == "mpnn_predict") == 2

    # 3. Cropped target changing split within the same 192-aa total bucket produces a distinct MPNN key!
    bg_crop = _CapBG()
    for b_len, targ in ((80, t100), (70, t110)):
        campaign._make_bg_scheduler(
            bg_compiler=bg_crop,
            alphafold_model=fake_af,
            validation_model=None,
            validation_models=(),
            design_settings=ds,
            key=key,
            trajectory_random_key=jax.random.fold_in(key, 1),
            trajectory_seed=0,
            trajectory_targets={"hPDL1": targ},
            drawn_binder_length=b_len,
            trajectory_length=96,
            next_length_bucket=None,
            next_trajectory_number=2,
            design_reps=("model_1_multimer_v3",),
            design_cfg=(1, 0.0, False),
            val_cfg=None,
            compiled_length_buckets=set(),
            compiled_buckets_lock=threading.Lock(),
            binder_chain_lengths=(b_len,),
            mpnn_model=spy_mpnn,
        )()
    assert sum(1 for tk in bg_crop.seen if tk[0] == "mpnn_predict") == 2

    # 4. Detarget exclusion + tied vs untied multi-target mode execution
    b_dummy = _make_protein(rng, 64, int(ResidueFlags.DESIGN), np.zeros(3, dtype=np.float32))
    monkeypatch.setattr(
        campaign,
        "initialize_design_trajectory",
        lambda ds_arg, k_arg, targets_arg=None: (
            {
                **{tn: {"binder": b_dummy, f"target_{tn}": tp} for tn, tp in targets_arg.items()},
                BINDER_ALONE: {"binder": b_dummy},
            },
            (),
            {},
        ),
    )

    # 4a. 1 positive target + 1 detarget -> untied on positive target only!
    ds_det = SimpleNamespace(
        binder=SimpleNamespace(copies=1),
        filters={},
        binder_shapes=(),
        prepared_states=(
            SimpleNamespace(name="pos", objective="target", crop_length_bounds=None),
            SimpleNamespace(name="neg", objective="detarget", crop_length_bounds=None),
        ),
        settings={"sequence_candidates": 6, "multitarget_tied_redesign": True},
    )
    bg_det = _CapBG()
    submitted.clear()
    mpnn_calls.clear()
    campaign._make_bg_scheduler(
        bg_compiler=bg_det,
        alphafold_model=fake_af,
        validation_model=None,
        validation_models=(),
        design_settings=ds_det,
        key=key,
        trajectory_random_key=jax.random.fold_in(key, 1),
        trajectory_seed=0,
        trajectory_targets={"pos": t115, "neg": t_det},
        drawn_binder_length=64,
        trajectory_length=64,
        next_length_bucket=None,
        next_trajectory_number=2,
        design_reps=("model_1_multimer_v3",),
        design_cfg=(1, 0.0, False),
        val_cfg=None,
        compiled_length_buckets=set(),
        compiled_buckets_lock=threading.Lock(),
        binder_chain_lengths=(64,),
        mpnn_model=spy_mpnn,
    )()
    mpnn_fn = next(fn for tk, fn in submitted if tk[0] == "mpnn_predict")
    assert mpnn_fn() is True
    assert mpnn_calls == [("untied", ("pos",), 6, False)]

    # 4b. 2 positive targets, tied=True -> compile_tied_candidates with candidate_count=5
    ds_tied = SimpleNamespace(
        binder=SimpleNamespace(copies=1),
        filters={},
        binder_shapes=(),
        prepared_states=(
            SimpleNamespace(name="pos_a", objective="target", crop_length_bounds=None),
            SimpleNamespace(name="pos_b", objective="target", crop_length_bounds=None),
        ),
        settings={"sequence_candidates": 5, "multitarget_tied_redesign": True},
    )
    bg_tied = _CapBG()
    submitted.clear()
    mpnn_calls.clear()
    campaign._make_bg_scheduler(
        bg_compiler=bg_tied,
        alphafold_model=fake_af,
        validation_model=None,
        validation_models=(),
        design_settings=ds_tied,
        key=key,
        trajectory_random_key=jax.random.fold_in(key, 1),
        trajectory_seed=0,
        trajectory_targets={"pos_a": t100, "pos_b": t110},
        drawn_binder_length=64,
        trajectory_length=64,
        next_length_bucket=None,
        next_trajectory_number=2,
        design_reps=("model_1_multimer_v3",),
        design_cfg=(1, 0.0, False),
        val_cfg=None,
        compiled_length_buckets=set(),
        compiled_buckets_lock=threading.Lock(),
        binder_chain_lengths=(64,),
        mpnn_model=spy_mpnn,
    )()
    mpnn_fn = next(fn for tk, fn in submitted if tk[0] == "mpnn_predict")
    assert mpnn_fn() is True
    assert mpnn_calls == [("tied", ("pos_a", "pos_b"), 5, False)]

    # 4c. 2 positive targets, tied=False -> untied rotation counts (3, 2)
    ds_untied = SimpleNamespace(
        binder=SimpleNamespace(copies=1),
        filters={},
        binder_shapes=(),
        prepared_states=ds_tied.prepared_states,
        settings={"sequence_candidates": 5, "multitarget_tied_redesign": False},
    )
    bg_ut = _CapBG()
    submitted.clear()
    mpnn_calls.clear()
    campaign._make_bg_scheduler(
        bg_compiler=bg_ut,
        alphafold_model=fake_af,
        validation_model=None,
        validation_models=(),
        design_settings=ds_untied,
        key=key,
        trajectory_random_key=jax.random.fold_in(key, 1),
        trajectory_seed=0,
        trajectory_targets={"pos_a": t100, "pos_b": t110},
        drawn_binder_length=64,
        trajectory_length=64,
        next_length_bucket=None,
        next_trajectory_number=2,
        design_reps=("model_1_multimer_v3",),
        design_cfg=(1, 0.0, False),
        val_cfg=None,
        compiled_length_buckets=set(),
        compiled_buckets_lock=threading.Lock(),
        binder_chain_lengths=(64,),
        mpnn_model=spy_mpnn,
    )()
    mpnn_fn = next(fn for tk, fn in submitted if tk[0] == "mpnn_predict")
    assert mpnn_fn() is True
    assert mpnn_calls == [("untied", ("pos_a",), 3, False), ("untied", ("pos_b",), 2, False)]

    # 5. VRAM gate blocks tied 2-target (64+64+100+110 -> 352 aa > 320) at 11.99 GiB!
    monkeypatch.setattr(_accel_cuda, "effective_cuda_vram_gib", lambda: 11.99)
    bg_low = _CapBG()
    submitted.clear()
    campaign._make_bg_scheduler(
        bg_compiler=bg_low,
        alphafold_model=fake_af,
        validation_model=None,
        validation_models=(),
        design_settings=ds_tied,
        key=key,
        trajectory_random_key=jax.random.fold_in(key, 1),
        trajectory_seed=0,
        trajectory_targets={"pos_a": t100, "pos_b": t110},
        drawn_binder_length=64,
        trajectory_length=64,
        next_length_bucket=None,
        next_trajectory_number=2,
        design_reps=("model_1_multimer_v3",),
        design_cfg=(1, 0.0, False),
        val_cfg=None,
        compiled_length_buckets=set(),
        compiled_buckets_lock=threading.Lock(),
        binder_chain_lengths=(64,),
        mpnn_model=spy_mpnn,
    )()
    assert not any(tk[0] == "mpnn_predict" for tk, _ in submitted)

    # 6. Retry semantics: compile_blocking=False returning False discards task_key for future retry
    monkeypatch.setattr(_accel_cuda, "effective_cuda_vram_gib", lambda: 24.0)

    class _BusyMPNN:
        length_bucket_size = 32
        target_pad_length = 0
        def compile_candidates(self, states, candidate_count=1, compile_blocking=True):
            return False

    bg_real = campaign._CampaignBackgroundCompiler()
    try:
        campaign._make_bg_scheduler(
            bg_compiler=bg_real,
            alphafold_model=SimpleNamespace(
                length_bucket_size=32,
                target_pad_length=0,
                model_families={"model_1_multimer_v3": ("multimer",)},
                has_in_memory_prediction_shape=lambda *a, **kw: True,
            ),
            validation_model=None,
            validation_models=(),
            design_settings=ds,
            key=key,
            trajectory_random_key=jax.random.fold_in(key, 1),
            trajectory_seed=0,
            trajectory_targets={"hPDL1": t115},
            drawn_binder_length=64,
            trajectory_length=64,
            next_length_bucket=None,
            next_trajectory_number=2,
            design_reps=("model_1_multimer_v3",),
            design_cfg=(1, 0.0, False),
            val_cfg=None,
            compiled_length_buckets=set(),
            compiled_buckets_lock=threading.Lock(),
            binder_chain_lengths=(64,),
            mpnn_model=_BusyMPNN(),
        )()
        bg_real.wait_idle()
        assert not any(tk[0] == "mpnn_predict" for tk in bg_real._queued)
    finally:
        bg_real.close(wait=True)

    # 7. Eviction re-queue semantics: completed mpnn_predict task_key is discarded from _queued
    # so LRU eviction in prediction_compile_cache allows clean background recompilation
    class _DoneMPNN:
        length_bucket_size = 32
        target_pad_length = 0
        def __init__(self):
            self.calls = 0
        def compile_candidates(self, states, candidate_count=1, compile_blocking=True):
            self.calls += 1
            return True

    done_mpnn = _DoneMPNN()
    bg_evict = campaign._CampaignBackgroundCompiler()
    try:
        for traj_n in (1, 2):
            campaign._make_bg_scheduler(
                bg_compiler=bg_evict,
                alphafold_model=SimpleNamespace(
                    length_bucket_size=32,
                    target_pad_length=0,
                    model_families={"model_1_multimer_v3": ("multimer",)},
                    has_in_memory_prediction_shape=lambda *a, **kw: True,
                ),
                validation_model=None,
                validation_models=(),
                design_settings=ds,
                key=key,
                trajectory_random_key=jax.random.fold_in(key, traj_n),
                trajectory_seed=0,
                trajectory_targets={"hPDL1": t115},
                drawn_binder_length=64,
                trajectory_length=64,
                next_length_bucket=None,
                next_trajectory_number=traj_n + 1,
                design_reps=("model_1_multimer_v3",),
                design_cfg=(1, 0.0, False),
                val_cfg=None,
                compiled_length_buckets=set(),
                compiled_buckets_lock=threading.Lock(),
                binder_chain_lengths=(64,),
                mpnn_model=done_mpnn,
            )()
            bg_evict.wait_idle()
        assert done_mpnn.calls == 2
        assert not any(tk[0] == "mpnn_predict" for tk in bg_evict._queued)
    finally:
        bg_evict.close(wait=True)

    # 8. Fully held single-chain peptide matches precompiled padding layout without retrace
    held_model = ProteinMPNNSequenceModel(_MPNN_WEIGHTS_DIR, length_bucket_size=32, key=jax.random.PRNGKey(17))
    traces = _install_apply_trace_counter(held_model)
    pep_states = _make_single_target_state(seed=41, binder_len=7, target_len=115)
    pep_held_states = {
        "complex": {
            "binder": pep_states["complex"]["binder"].replace(flags=jnp.zeros_like(pep_states["complex"]["binder"].flags)),
            "target_complex": pep_states["complex"]["target_complex"],
        }
    }
    assert held_model.compile_candidates(pep_states, candidate_count=2)
    assert traces[0] == 1
    cache_keys_before = set(held_model.prediction_compile_cache.compiled_functions.keys())
    held_preds = held_model.predict_candidates(pep_held_states, candidate_count=2)
    assert traces[0] == 1
    assert set(held_model.prediction_compile_cache.compiled_functions.keys()) == cache_keys_before
    assert len(held_preds) == 2
    for pred in held_preds:
        np.testing.assert_array_equal(
            np.asarray(pred["complex"].protein_complex["binder"].sequence).argmax(-1),
            np.asarray(pep_held_states["complex"]["binder"].sequence).argmax(-1),
        )

    # 9. Source-order wiring check in run_campaign_arm
    arm_src = inspect.getsource(campaign.run_campaign_arm)
    assert "mpnn_model=mpnn_model" in arm_src
    assert arm_src.index("bg_compiler.wait_idle()") < arm_src.index("prediction_model.key = trajectory_random_key")
