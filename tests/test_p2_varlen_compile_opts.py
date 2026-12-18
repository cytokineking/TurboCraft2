# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
"""Lookahead, VRAM admission, bucket sizing, and background-drain tests for Track P2."""
from __future__ import annotations

from pathlib import Path
import threading
import time
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest


def _make_protein(rng: np.random.Generator, n: int, flag: int, shift: np.ndarray):
    from bindcraft.protein import ATOM_INDEX, Protein

    atoms = np.zeros((n, len(ATOM_INDEX), 3), dtype=np.float32)
    for i in range(n):
        base = shift + np.array([i * 1.6, np.sin(i * 0.7) * 2.5, np.cos(i * 0.7) * 2.5], dtype=np.float32)
        atoms[i, ATOM_INDEX["N"]] = base + np.array([0.0, 0.0, 0.0], dtype=np.float32)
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


def _make_complex_fixture(seed: int, binder_len: int, target_len: int = 115):
    from bindcraft.protein import BINDER_ALONE, ResidueFlags, StructurePrediction

    rng = np.random.default_rng(seed)
    binder = _make_protein(rng, binder_len, int(ResidueFlags.DESIGN | ResidueFlags.CONTACT), np.array([0.0, 0.0, 0.0], dtype=np.float32))
    target_flags = np.full((target_len,), int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), dtype=np.uint8)
    target_flags[:10] |= np.uint8(ResidueFlags.HOTSPOT)
    target_flags[20:25] |= np.uint8(ResidueFlags.COLDSPOT)
    target = _make_protein(rng, target_len, int(ResidueFlags.TEMPLATE), np.array([4.0, 1.0, 0.0], dtype=np.float32))
    target = target.replace(flags=jnp.asarray(target_flags))
    binder_alone = _make_protein(rng, binder_len, int(ResidueFlags.DESIGN), np.array([0.5, 0.2, -0.3], dtype=np.float32))
    comp = {"binder": binder, "target_complex": target}
    total = binder_len + target_len
    metrics = {
        "plddt": jnp.asarray(rng.uniform(0.55, 0.95, size=(total,)), dtype=jnp.float32),
        "ptm": jnp.asarray(0.76, dtype=jnp.float32),
        "iptm": jnp.asarray(0.71, dtype=jnp.float32),
        "iptm_per_residue": jnp.asarray(rng.uniform(0.45, 0.92, size=(total,)), dtype=jnp.float32),
        "pae": jnp.asarray(rng.uniform(1.5, 16.0, size=(total, total)), dtype=jnp.float32),
        "distogram": jnp.asarray(rng.normal(size=(total, total, 64)), dtype=jnp.float32),
    }
    states = {"complex": comp, BINDER_ALONE: {"binder": binder_alone}}
    preds = {
        "complex": StructurePrediction(protein_complex=comp, metrics=metrics),
        BINDER_ALONE: StructurePrediction(
            protein_complex={"binder": binder_alone},
            metrics={"plddt": jnp.asarray(rng.uniform(0.6, 0.95, size=(binder_len,)), dtype=jnp.float32)},
        ),
    }
    return states, preds


def test_p1_1_and_p1_2_future_bucket_vram_guard_and_bg_wait_idle(monkeypatch):
    """P1-1 & P1-2: Future-bucket VRAM admission uses max(current, future) padded size; unknown VRAM fails closed; wait_idle drains BG."""
    from bindcraft import _accel_cuda, campaign, protein, protein_preparation
    from bindcraft.settings import build_design_settings, read_settings

    repo_root = Path(__file__).resolve().parent.parent
    cfg = read_settings(str(repo_root / "examples" / "pdl1.json"), {"binder_lengths": [60, 100]})
    ds = build_design_settings(cfg)
    key = jax.random.PRNGKey(0)
    ref_buckets = []
    for t in range(1, 7):
        drawn, targets = protein_preparation.sampled_trajectory_values(ds, jax.random.fold_in(key, t))
        ref_buckets.append(campaign._grad_length_bucket_key(int(drawn["binder_length"]), targets, 32))

    # Assert trajectory_length_bucket NEVER calls Protein.empty for non-scaffold campaigns
    monkeypatch.setattr(protein.Protein, "empty", staticmethod(lambda *a, **kw: pytest.fail("Protein.empty must not be called")))
    known_targets = protein_preparation.prepare_targets(ds, 0)
    for idx, t in enumerate(range(1, 7)):
        got = campaign.trajectory_length_bucket(ds, key, t, target_pad_length=0, known_targets=known_targets)
        assert got == ref_buckets[idx]

    monkeypatch.setenv("BC2_BG_COMPILE", "1")
    monkeypatch.setattr(campaign._apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(_accel_cuda, "is_cuda_backend", lambda: True)

    # Unknown VRAM (0.0) fails closed unless forced
    monkeypatch.setattr(_accel_cuda, "effective_cuda_vram_gib", lambda: 0.0)
    assert campaign._background_compile_allowed(192) is False
    assert campaign._background_compile_allowed(192, include_next_bucket=True) is False

    # Nominal 16 GB card at 0.75 cap (~11.99 GiB): forward <=320 allowed (+0..2 MiB), next_bucket (+4 GiB) blocked!
    monkeypatch.setattr(_accel_cuda, "effective_cuda_vram_gib", lambda: 11.99)
    assert campaign._background_compile_allowed(192) is True
    assert campaign._background_compile_allowed(320) is True
    assert campaign._background_compile_allowed(321) is False
    assert campaign._background_compile_allowed(192, include_next_bucket=True) is False
    assert campaign._background_compile_allowed(224, include_next_bucket=True) is False
    assert campaign._background_compile_allowed(320, include_next_bucket=True) is False
    assert campaign._background_compile_allowed(352, include_next_bucket=True) is False
    assert campaign._background_compile_allowed(457) is False

    # 24 GB card at 0.75 cap (~17.6 GiB): allowed medium forward & <=320 next_bucket, blocked 352 next_bucket
    monkeypatch.setattr(_accel_cuda, "effective_cuda_vram_gib", lambda: 17.6)
    assert campaign._background_compile_allowed(457) is True
    assert campaign._background_compile_allowed(320, include_next_bucket=True) is True
    assert campaign._background_compile_allowed(352, include_next_bucket=True) is False
    assert campaign._background_compile_allowed(700) is False

    # 48+ GB card (~30 GiB): allowed 321..640 next_bucket, blocked >640 until >=40 GiB
    monkeypatch.setattr(_accel_cuda, "effective_cuda_vram_gib", lambda: 30.0)
    assert campaign._background_compile_allowed(640, include_next_bucket=True) is True
    assert campaign._background_compile_allowed(641, include_next_bucket=True) is False
    monkeypatch.setattr(_accel_cuda, "effective_cuda_vram_gib", lambda: 40.0)
    assert campaign._background_compile_allowed(700, include_next_bucket=True) is True

    # P1-A (R2): Multi-copy per-chain padding matches af2.padded_prediction_complex exactly
    from bindcraft.af2 import padded_prediction_complex
    rng_mc = np.random.default_rng(700)
    for copies, plen, tlen, expected in ((2, 65, 96, 288), (3, 33, 115, 320), (3, 65, 50, 352)):
        t_prot = _make_protein(rng_mc, tlen, int(protein.ResidueFlags.TEMPLATE), np.zeros(3, dtype=np.float32))
        b_prot = _make_protein(rng_mc, plen, int(protein.ResidueFlags.DESIGN), np.zeros(3, dtype=np.float32))
        bk = campaign._grad_length_bucket_key(plen * copies, {"complex": t_prot}, 32, binder_copies=copies)
        actual_comp = {f"binder_{i}": b_prot for i in range(copies)}
        actual_comp["target_complex"] = t_prot
        actual_total = sum(len(p) for p in padded_prediction_complex(actual_comp, 32).values())
        assert campaign._bucket_key_max_residues(bk) == actual_total == expected

    # P1-A (R2): val_crop_flank is added BEFORE bucket rounding & target_pad_len uses max(len(p), target_pad_len)
    monkeypatch.setattr(_accel_cuda, "effective_cuda_vram_gib", lambda: 11.99)
    submitted_val = []

    class _FakeBGVal:
        def submit_once(self, task_key, fn):
            submitted_val.append(task_key)

    t224 = _make_protein(rng_mc, 224, int(protein.ResidueFlags.TEMPLATE), np.zeros(3, dtype=np.float32))
    # bucket_size=48, binder=64, target=224 -> 288 aligned (<=320 forward allowed),
    # with val_crop_flank=10 -> 64 + (224 + 20) = 308 -> rounds to 336 (>320 -> val_predict blocked at 11.99 GiB!)
    fake_ds_flank = SimpleNamespace(
        binder=SimpleNamespace(copies=1),
        filters={},
        binder_shapes=(),
        prepared_states=(SimpleNamespace(crop_length_bounds=(200, 240)),),
        settings={"validation_crop_flank": 10},
    )
    fake_af_48 = SimpleNamespace(
        length_bucket_size=48,
        target_pad_length=150,  # smaller than len(t224)=224 -> must use max(224, 150) = 224!
        model_families={"model_1_multimer_v3": ("multimer",)},
        has_in_memory_prediction_shape=lambda *a, **kw: False,
    )
    fake_val_48 = SimpleNamespace(
        model_families={"model_3_multimer_v3": ("multimer",)},
        has_in_memory_prediction_shape=lambda *a, **kw: False,
    )
    sched_flank = campaign._make_bg_scheduler(
        bg_compiler=_FakeBGVal(),
        alphafold_model=fake_af_48,
        validation_model=fake_val_48,
        validation_models=("model_3_multimer_v3",),
        design_settings=fake_ds_flank,
        key=key,
        trajectory_random_key=jax.random.fold_in(key, 1),
        trajectory_seed=0,
        trajectory_targets={"complex": t224},
        drawn_binder_length=64,
        trajectory_length=96,
        next_length_bucket=None,
        next_trajectory_number=2,
        design_reps=("model_1_multimer_v3",),
        design_cfg=(1, 0.0, False),
        val_cfg=(3, 0.0, False),
        compiled_length_buckets=set(),
        compiled_buckets_lock=threading.Lock(),
    )
    sched_flank()
    design_tasks = [tk for tk in submitted_val if tk[0] == "design_predict"]
    val_tasks = [tk for tk in submitted_val if tk[0] == "val_predict"]
    assert len(design_tasks) == 1 and design_tasks[0][1] == (288,)
    assert len(val_tasks) == 0, f"Expected val_predict (336 aa) blocked at 11.99 GiB, got {val_tasks}"

    # P1-1 exact Astra counterexample: current 64+115 (192) + future 224+115 (352) or 544+115 (672) rejected at 12 GiB & 17.6 GiB!
    monkeypatch.setattr(_accel_cuda, "effective_cuda_vram_gib", lambda: 17.6)
    submitted_tasks = []

    class _FakeBG:
        def submit_once(self, task_key, fn):
            submitted_tasks.append(task_key[0])

    fake_af = SimpleNamespace(
        length_bucket_size=32,
        target_pad_length=0,
        model_families={"model_1_multimer_v3": ("multimer",)},
        has_in_memory_prediction_shape=lambda *a, **kw: True,
    )
    for future_binder, expected_padded in ((224, 352), (544, 672)):
        submitted_tasks.clear()
        fut_bucket = campaign._grad_length_bucket_key(future_binder, known_targets, 32)
        assert campaign._bucket_key_max_residues(fut_bucket) == expected_padded
        sched = campaign._make_bg_scheduler(
            bg_compiler=_FakeBG(),
            alphafold_model=fake_af,
            validation_model=None,
            validation_models=(),
            design_settings=ds,
            key=key,
            trajectory_random_key=jax.random.fold_in(key, 1),
            trajectory_seed=0,
            trajectory_targets=known_targets,
            drawn_binder_length=64,
            trajectory_length=64,
            next_length_bucket=fut_bucket,
            next_trajectory_number=2,
            design_reps=("model_1_multimer_v3",),
            design_cfg=(1, 0.0, False),
            val_cfg=None,
            compiled_length_buckets=set(),
            compiled_buckets_lock=threading.Lock(),
        )
        sched()
        assert "next_bucket" not in submitted_tasks

    # P1-2 & P1-B: wait_idle() blocks until completion, handles failures/retries cleanly, and runs before model config mutation
    bg = campaign._CampaignBackgroundCompiler()
    done_flag = threading.Event()
    retry_attempts = []
    try:
        def _slow_task():
            time.sleep(0.08)
            done_flag.set()
            return True

        bg.submit_once(("test_idle",), _slow_task)
        assert not done_flag.is_set()
        bg.wait_idle()
        assert done_flag.is_set()

        # Failing task (exception) must NOT raise in wait_idle() and must be retryable
        def _fail_once():
            retry_attempts.append("fail")
            raise RuntimeError("transient bg failure")

        bg.submit_once(("test_retry",), _fail_once)
        bg.wait_idle()
        assert retry_attempts == ["fail"]

        def _succeed_second():
            retry_attempts.append("ok")
            return True

        bg.submit_once(("test_retry",), _succeed_second)
        bg.wait_idle()
        assert retry_attempts == ["fail", "ok"]
    finally:
        bg.close(wait=True)

    # P1-B source-order check: wait_idle() in run_campaign_arm precedes desperate_prediction_pools & apply_desperation_settings
    import inspect
    arm_src = inspect.getsource(campaign.run_campaign_arm)
    idx_wait = arm_src.index("bg_compiler.wait_idle()")
    idx_pools = arm_src.index("desperate_prediction_pools(")
    idx_desp = arm_src.index("apply_desperation_settings(")
    assert idx_wait < idx_pools < idx_desp


def test_r3_p1_3_and_p1_4_asymmetric_scaffold_and_bg_drain(monkeypatch):
    """Gate 1B R3 P1-3 & P1-4: asymmetric multi-chain bucket sizing, cropped-only flank, loop wait_idle, and predict_compile_ready retry."""
    from bindcraft import _accel_cuda, campaign
    from bindcraft.af2 import padded_prediction_complex

    # P1-3: Asymmetric multi-chain binder (65+33) with copies==1 matches af2.padded_prediction_complex (352, not 320)
    a3 = _make_complex_fixture(1, 65, 192)[0]["complex"]
    b3 = _make_complex_fixture(2, 33, 192)[0]["complex"]
    comp_asym = {"binder_0": a3["binder"], "binder_1": b3["binder"], "target_complex": a3["target_complex"]}
    key_asym = campaign._grad_length_bucket_key(98, {"complex": comp_asym["target_complex"]}, 32, binder_copies=1, binder_chain_lengths=(65, 33))
    actual_asym = sum(len(p) for p in padded_prediction_complex(comp_asym, 32).values())
    assert campaign._bucket_key_max_residues(key_asym) == actual_asym == 352

    # P1-3: Mixed cropped & uncropped targets add val_crop_flank ONLY to the cropped state, and v_skip_key uses val_predict_lens
    monkeypatch.setenv("BC2_BG_COMPILE", "1")
    monkeypatch.setattr(campaign._apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(_accel_cuda, "is_cuda_backend", lambda: True)
    monkeypatch.setattr(_accel_cuda, "effective_cuda_vram_gib", lambda: 12.0)

    rng = np.random.default_rng(710)
    from bindcraft.protein import ResidueFlags
    t_crop = _make_protein(rng, 128, int(ResidueFlags.TEMPLATE), np.zeros(3, dtype=np.float32))
    t_fixed = _make_protein(rng, 256, int(ResidueFlags.TEMPLATE), np.zeros(3, dtype=np.float32))
    ds_mixed = SimpleNamespace(
        binder=SimpleNamespace(copies=1),
        filters={},
        binder_shapes=(),
        prepared_states=(
            SimpleNamespace(name="cropped_idr", crop_length_bounds=(100, 140)),
            SimpleNamespace(name="fixed_rec", crop_length_bounds=None),
        ),
        settings={"validation_crop_flank": 10},
    )
    submitted_mixed = []

    class _CapBG:
        def submit_once(self, task_key, fn):
            submitted_mixed.append((task_key, fn))

    fake_af = SimpleNamespace(
        length_bucket_size=32,
        target_pad_length=256,
        model_families={"model_1_multimer_v3": ("multimer",)},
        has_in_memory_prediction_shape=lambda *a, **kw: True,
    )
    fake_val = SimpleNamespace(
        model_families={"model_3_multimer_v3": ("multimer",)},
        has_in_memory_prediction_shape=lambda *a, **kw: False,
    )
    sched_mixed = campaign._make_bg_scheduler(
        bg_compiler=_CapBG(),
        alphafold_model=fake_af,
        validation_model=fake_val,
        validation_models=("model_3_multimer_v3",),
        design_settings=ds_mixed,
        key=jax.random.PRNGKey(0),
        trajectory_random_key=jax.random.PRNGKey(1),
        trajectory_seed=0,
        trajectory_targets={"cropped_idr": t_crop, "fixed_rec": t_fixed},
        drawn_binder_length=64,
        trajectory_length=64,
        next_length_bucket=None,
        next_trajectory_number=2,
        design_reps=("model_1_multimer_v3",),
        design_cfg=(1, 0.0, False),
        val_cfg=(3, 0.0, False),
        compiled_length_buckets=set(),
        compiled_buckets_lock=threading.Lock(),
    )
    sched_mixed()
    # Both states fit in 64 + 256 = 320 (<= 320 -> allowed at 12 GiB!), NOT 352!
    val_entries = [tk for tk, _ in submitted_mixed if tk[0] == "val_predict"]
    assert len(val_entries) == 1 and val_entries[0][1] == (320, 320)

    # P1-4: wait_idle() drains tasks submitted concurrently while waiting
    bg = campaign._CampaignBackgroundCompiler()
    release_a = threading.Event()
    release_b = threading.Event()
    finished_b = threading.Event()
    snapshot = threading.Event()

    class _Witness:
        def __init__(self, f):
            self.f = f
        def done(self):
            return self.f.done()
        def result(self):
            snapshot.set()
            return self.f.result()

    try:
        bg.submit_once(("a",), lambda: release_a.wait(5))
        bg._pending[0] = _Witness(bg._pending[0])
        t = threading.Thread(target=bg.wait_idle)
        t.start()
        assert snapshot.wait(2)

        def _second():
            release_b.wait(5)
            finished_b.set()
            return True

        bg.submit_once(("b",), _second)
        release_a.set()
        t.join(0.15)
        assert t.is_alive(), "wait_idle() must continue waiting for concurrently queued task b"
        release_b.set()
        t.join(2)
        assert not t.is_alive() and finished_b.is_set()
    finally:
        release_a.set()
        release_b.set()
        bg.close(wait=True)

    # P1-4: _compile_next() does NOT mark bucket compiled or permanently queued when predict_compile_ready=False
    monkeypatch.setattr(_accel_cuda, "effective_cuda_vram_gib", lambda: 24.0)
    monkeypatch.setattr(campaign, "initialize_design_trajectory", lambda *a, **kw: ({"complex": a3}, (), {}))
    fake_af_retry = SimpleNamespace(
        length_bucket_size=32,
        target_pad_length=0,
        model_families={"model_1_multimer_v3": ("multimer",)},
        has_in_memory_prediction_shape=lambda *a, **kw: True,
        _tls=SimpleNamespace(grad_compile_ready=True, predict_compile_ready=False),
        sequence_gradients=lambda *a, **kw: None,
        predict=lambda *a, **kw: None,
    )
    compiled_buckets = set()
    bg_retry = campaign._CampaignBackgroundCompiler()
    try:
        fut_key = campaign._grad_length_bucket_key(94, {"complex": t_crop}, 32)
        sched_r = campaign._make_bg_scheduler(
            bg_compiler=bg_retry,
            alphafold_model=fake_af_retry,
            validation_model=None,
            validation_models=(),
            design_settings=SimpleNamespace(binder=SimpleNamespace(copies=1), filters={}, binder_shapes=(), prepared_states=(), settings={}),
            key=jax.random.PRNGKey(0),
            trajectory_random_key=jax.random.PRNGKey(1),
            trajectory_seed=0,
            trajectory_targets={"complex": t_crop},
            drawn_binder_length=64,
            trajectory_length=64,
            next_length_bucket=fut_key,
            next_trajectory_number=2,
            design_reps=("model_1_multimer_v3",),
            design_cfg=(1, 0.0, False),
            val_cfg=None,
            compiled_length_buckets=compiled_buckets,
            compiled_buckets_lock=threading.Lock(),
        )
        sched_r()
        bg_retry.wait_idle()
        assert fut_key not in compiled_buckets
        assert ("next_bucket", fut_key, (1, 0.0, False)) not in bg_retry._queued
    finally:
        bg_retry.close(wait=True)


def test_gate2_p1_2_asymmetric_multichain_scaffold_bucket_and_bg_vram(monkeypatch):
    """Gate 2 P1-2: Asymmetric multi-chain scaffold (copies=1) uses per-chain padded lengths for T1 key & BG admission."""
    from bindcraft import _accel_cuda, campaign, protein, protein_preparation

    rng = np.random.default_rng(930)
    b_a = _make_protein(rng, 65, int(protein.ResidueFlags.DESIGN), np.zeros(3, dtype=np.float32))
    b_b = _make_protein(rng, 33, int(protein.ResidueFlags.DESIGN), np.zeros(3, dtype=np.float32))
    t192 = _make_protein(rng, 192, int(protein.ResidueFlags.TEMPLATE), np.zeros(3, dtype=np.float32))
    fake_ds = SimpleNamespace(
        binder=SimpleNamespace(copies=1, scaffold="fake_fab.cif"),
        filters={},
        binder_shapes=(),
        prepared_states=(),
        settings={"length_bucket": 32},
    )
    monkeypatch.setattr(protein_preparation, "prepare_binder_chains", lambda ds, k: {"heavy": b_a, "light": b_b})
    monkeypatch.setattr(campaign, "crops_a_disordered_target", lambda ds: False)

    key = jax.random.PRNGKey(0)
    traj_key = jax.random.fold_in(key, 1)
    chain_lens = campaign._trajectory_binder_chain_lengths(fake_ds, traj_key, 98)
    assert chain_lens == (65, 33)

    t1_key = campaign._grad_length_bucket_key(
        98, {"complex": t192}, 32, target_pad_length=0, binder_copies=1, binder_chain_lengths=chain_lens
    )
    traj_bucket_key = campaign.trajectory_length_bucket(
        fake_ds, key, 1, target_pad_length=0, known_targets={"complex": t192}
    )
    # Gradient pads per-chain: 65 -> 96, 33 -> 64 => binder_base = 160; 160 + 192 = 352!
    assert t1_key == traj_bucket_key == (160, 2, (("complex", 192, 352),))

    # Forward predict with target_pad_length=0 pads whole complex (65 + 33 + 192 = 290 -> 320),
    # matching AlphaFoldDesignModel._predict_complex! With target_pad_length=192, it pads per-chain (352).
    from bindcraft.af2 import AlphaFoldDesignModel
    assert AlphaFoldDesignModel.predicted_length_for_chains(chain_lens, 192, bucket_size=32, target_pad_length=0) == 320
    assert AlphaFoldDesignModel.predicted_length_for_chains(chain_lens, 192, bucket_size=32, target_pad_length=192) == 352

    # When target_pad_length=192 (352 aa predict), 11.99 GiB blocks BG design_predict while 17.6 GiB admits it.
    monkeypatch.setenv("BC2_BG_COMPILE", "1")
    monkeypatch.setattr(campaign._apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(_accel_cuda, "is_cuda_backend", lambda: True)
    monkeypatch.setattr(_accel_cuda, "effective_cuda_vram_gib", lambda: 11.99)
    submitted = []

    class _SpyBG:
        def submit_once(self, task_key, fn):
            submitted.append(task_key)

    fake_af_tpad = SimpleNamespace(
        length_bucket_size=32,
        target_pad_length=192,
        model_families={"model_1_multimer_v3": ("multimer",)},
        has_in_memory_prediction_shape=lambda *a, **kw: False,
    )
    sched = campaign._make_bg_scheduler(
        bg_compiler=_SpyBG(),
        alphafold_model=fake_af_tpad,
        validation_model=None,
        validation_models=(),
        design_settings=fake_ds,
        key=key,
        trajectory_random_key=traj_key,
        trajectory_seed=0,
        trajectory_targets={"complex": t192},
        drawn_binder_length=98,
        trajectory_length=128,
        next_length_bucket=None,
        next_trajectory_number=2,
        design_reps=("model_1_multimer_v3",),
        design_cfg=(1, 0.0, False),
        val_cfg=None,
        compiled_length_buckets=set(),
        compiled_buckets_lock=threading.Lock(),
        binder_chain_lengths=chain_lens,
    )
    sched()
    assert submitted == [], f"Expected 352-aa asymmetric scaffold BG blocked at 11.99 GiB, got {submitted}"

    # At 17.6 GiB (24 GB), 352 aa IS admitted with exact predict_complex_lens=(352,)!
    monkeypatch.setattr(_accel_cuda, "effective_cuda_vram_gib", lambda: 17.6)
    sched()
    assert len(submitted) == 1 and submitted[0][0] == "design_predict" and submitted[0][1] == (352,)

    # And with target_pad_length=0, predict_complex_lens is exact whole-complex 320 (allowed even at 11.99 GiB)!
    submitted.clear()
    monkeypatch.setattr(_accel_cuda, "effective_cuda_vram_gib", lambda: 11.99)
    fake_af_nopad = SimpleNamespace(
        length_bucket_size=32,
        target_pad_length=0,
        model_families={"model_1_multimer_v3": ("multimer",)},
        has_in_memory_prediction_shape=lambda *a, **kw: False,
    )
    campaign._make_bg_scheduler(
        bg_compiler=_SpyBG(),
        alphafold_model=fake_af_nopad,
        validation_model=None,
        validation_models=(),
        design_settings=fake_ds,
        key=key,
        trajectory_random_key=traj_key,
        trajectory_seed=0,
        trajectory_targets={"complex": t192},
        drawn_binder_length=98,
        trajectory_length=128,
        next_length_bucket=None,
        next_trajectory_number=2,
        design_reps=("model_1_multimer_v3",),
        design_cfg=(1, 0.0, False),
        val_cfg=None,
        compiled_length_buckets=set(),
        compiled_buckets_lock=threading.Lock(),
        binder_chain_lengths=chain_lens,
    )()
    assert len(submitted) == 1 and submitted[0][0] == "design_predict" and submitted[0][1] == (320,)
