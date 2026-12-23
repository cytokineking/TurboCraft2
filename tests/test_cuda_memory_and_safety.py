# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
"""CUDA memory budget policy, OOM ladder, finite-grad guard, rollback, and sequence-opt parity tests."""
from __future__ import annotations

import builtins
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from bindcraft import _accel_cuda as cuda, trajectory as traj_mod
from bindcraft.af import accel
from bindcraft.protein import AMINO_ACIDS, ATOM_INDEX, Protein, ResidueFlags, StructurePrediction
from bindcraft.target_schedule import FixedTargetSchedule
from bindcraft.sequence_optimization import (
    LogitSequenceOptimizer,
    SemigreedySequenceSampler,
    normalize_sequence_gradient,
)
from bindcraft import sequence_optimization as seq_opt_mod
from tests.conftest import assert_zero_cross_lane_leakage, make_protein

GIB = 1024**3


@pytest.fixture
def clean_cuda_policy(monkeypatch):
    for var in (
        "BC2_CUDA_MAX_UNCHUNKED_LEN",
        "BC2_CUDA_MAX_UNCHUNKED_INF_LEN",
        "BC2_CUDA_MAX_UNCHUNKED_LEN_BY_MEM",
        "BC2_CUDA_ASYNC_RELEASE_THRESHOLD_MIB",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(cuda, "cuda_default_mempool_reserved_bytes", lambda: 0)


@pytest.fixture
def allocator(monkeypatch):
    stats = {"bytes_limit": 0, "bytes_in_use": 0}
    monkeypatch.setattr(cuda.jax, "devices", lambda: [SimpleNamespace(memory_stats=lambda: stats)])
    monkeypatch.setattr(cuda, "is_cuda_backend", lambda: True)
    return stats


def _snap(tree):
    return jax.tree_util.tree_map(lambda x: np.asarray(x).copy() if hasattr(x, "shape") else x, tree)


def _assert_trees_eq(a, b):
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    assert len(la) == len(lb)
    for x, y in zip(la, lb):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def _assert_all_finite(tree):
    for x in jax.tree_util.tree_leaves(tree):
        if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.inexact):
            assert bool(jnp.all(jnp.isfinite(x)))


class _RecCallback:
    is_async_scalar_only = True

    def __init__(self):
        self.steps: list[int] = []

    def __call__(self, step_num: int, _preds) -> None:
        self.steps.append(step_num)


class _FakeAsyncModel:
    def __init__(self, *, losses, bad_grad_steps=None, iptms=None, seed=7, seq_len=6):
        self.losses = losses
        self.bad_grad_steps = bad_grad_steps or {}
        self.iptms = iptms
        self.key = jax.random.PRNGKey(seed)
        self.seq_len = seq_len
        self.calls = 0
        self.keys_after_call: list[np.ndarray] = []
        self.opt_state_at_call: list[tuple | None] = []
        self.seq_at_call: list[np.ndarray] = []
        self.opt_ref = None

    def sequence_gradients(self, active_states, _losses, **kwargs):
        idx = self.calls
        self.calls += 1
        self.key, _ = jax.random.split(self.key)
        self.keys_after_call.append(np.asarray(self.key).copy())
        self.seq_at_call.append(np.asarray(active_states["complex"]["binder"].sequence).copy())
        self.opt_state_at_call.append(_snap(self.opt_ref.optimizer_state) if (self.opt_ref is not None and self.opt_ref.optimizer_state is not None) else None)
        grad = jnp.full((self.seq_len, len(AMINO_ACIDS)), 0.15 + 0.05 * idx, jnp.float32)
        if idx in self.bad_grad_steps:
            grad = grad.at[1, 3].set(self.bad_grad_steps[idx])
        loss_val = jnp.asarray(self.losses[min(idx, len(self.losses) - 1)], jnp.float32)
        iptm_val = 0.5 if self.iptms is None else self.iptms[min(idx, len(self.iptms) - 1)]
        pred = SimpleNamespace(protein_complex=active_states["complex"], metrics={"iptm": jnp.asarray(iptm_val, jnp.float32)})
        return {"complex": pred}, {"binder": grad}, loss_val


def test_worker_memory_budget_and_fit_limit(clean_cuda_policy, monkeypatch, allocator):
    from bindcraft import af2, design_workers

    monkeypatch.setattr(af2._apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(af2.jax, "devices", lambda: [SimpleNamespace(memory_stats=lambda: allocator)])
    monkeypatch.setattr(design_workers, "visible_design_gpus", lambda: ["GPU-0"])
    allocator["bytes_limit"] = 0
    allocator["bytes_in_use"] = int(2.6 * GIB)
    monkeypatch.setattr(design_workers, "design_gpu_memory_gb", lambda: {"GPU-0": (6.9, 16.0)})
    assert af2.worker_memory_budget_bytes() / GIB == pytest.approx(9.5, abs=0.05)

    monkeypatch.setattr(af2, "worker_memory_budget_bytes", lambda: 1000)
    monkeypatch.setattr(af2, "resident_design_bytes", lambda: 200)
    mem = SimpleNamespace(temp_size_in_bytes=560, argument_size_in_bytes=30, output_size_in_bytes=10)
    exe = SimpleNamespace(memory_analysis=lambda: mem)
    assert af2.executable_fits(exe)
    mem.temp_size_in_bytes += 1
    assert not af2.executable_fits(exe)


def test_budget_invariant_to_cached_cuda_async_mempool_reserved_bytes(clean_cuda_policy, monkeypatch, allocator):
    from bindcraft import af2, design_workers

    monkeypatch.setattr(af2._apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(af2.jax, "devices", lambda: [SimpleNamespace(memory_stats=lambda: allocator)])
    monkeypatch.setattr(design_workers, "visible_design_gpus", lambda: ["GPU-0"])
    allocator["bytes_limit"] = 0
    allocator["bytes_in_use"] = int(2.4 * GIB)
    monkeypatch.setattr(cuda, "cuda_default_mempool_reserved_bytes", lambda: int(9.0 * GIB))
    monkeypatch.setattr(cuda.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="6656, 16384\n", returncode=0))
    monkeypatch.setattr(design_workers, "design_gpu_memory_gb", lambda: {"GPU-0": (6.5, 16.0)})
    assert cuda.effective_cuda_vram_gib() == pytest.approx(12.0, abs=0.05)
    assert af2.worker_memory_budget_bytes() / GIB == pytest.approx(12.0, abs=0.05)


def test_predict_oom_steps_down_subbatch_ladder_and_remembers(clean_cuda_policy, monkeypatch):
    from bindcraft import af2

    monkeypatch.setattr(af2._apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(cuda, "is_cuda_backend", lambda: True)
    monkeypatch.setattr(cuda, "cueq_tri_attn_available", lambda: True)
    monkeypatch.setattr(cuda, "recommended_cuda_unchunked_max_len", lambda *a, **kw: 768)
    monkeypatch.setattr(af2.af_data, "get_model_haiku_params", lambda **kw: {"p": jnp.zeros((1,))})
    monkeypatch.setattr(af2.af_model, "RunModel", lambda cfg, params=None, use_multimer=False: SimpleNamespace(config=cfg))

    model = af2.AlphaFoldDesignModel(
        "model_1_multimer_v3", data_dir="fixture-only", num_recycle=0, dropout=False,
        length_bucket_size=32, attention_backend="cudnn", subbatch_size="auto", is_validation=True,
    )
    attempted = []

    def _fake_pred(m, padded_len, *, subbatch_size="auto", **kw):
        def _run(*args):
            attempted.append(subbatch_size)
            if subbatch_size in (None, 256):
                raise RuntimeError("RESOURCE_EXHAUSTED: simulated predict OOM")
            n = int(args[2].shape[0])
            return jnp.zeros((n, 37, 3), jnp.float16), jnp.ones((n, 37), bool), {"plddt": jnp.full((n,), 0.9, jnp.float32)}
        return SimpleNamespace(lower=lambda *a: SimpleNamespace(compile=lambda: _run), __call__=lambda self, *a: _run(*a))

    monkeypatch.setattr(model, "_compiled_complex_prediction", _fake_pred)
    prot = make_protein(32, flags=int(ResidueFlags.DESIGN), seq_dtype=np.float32, atom_dtype=np.float32)
    out = model.predict({"complex": {"B": prot}}, model="model_1_multimer_v3")
    assert attempted == [None, 256, 128] and model.last_subbatch_size == 128
    assert float(jnp.mean(out["complex"].metrics["plddt"])) == pytest.approx(0.9)
    attempted.clear()
    model.predict({"complex": {"B": prot}}, model="model_1_multimer_v3")
    assert attempted == [128]


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_finite_grad_guard_preserves_sequences_and_adam_moments(monkeypatch, bad_value: float):
    monkeypatch.setenv("BC2_FINITE_GRAD_GUARD", "1")
    binder = make_protein(6, flags=int(ResidueFlags.DESIGN), seed=1, seq_dtype=np.float32, atom_dtype=np.float32)
    target = make_protein(4, flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), seed=2, seq_dtype=np.float32, atom_dtype=np.float32)
    states = {"complex": {"binder": binder, "target_0": target}}
    opt = LogitSequenceOptimizer(iterations=10, sequence_optimizer=optax.adam(1e-2), start_softmax_weight=0.0, end_softmax_weight=1.0)
    g0 = jnp.full((6, len(AMINO_ACIDS)), 0.25, jnp.float32)
    with accel.fast_kernels_context(True):
        s1 = opt.update_sequence(states, {"binder": [g0]})
    assert bool(opt.last_update_valid) is True
    seq1, state1 = np.asarray(s1["complex"]["binder"].sequence).copy(), _snap(opt.optimizer_state)

    orig_dg = jax.device_get
    syncs: list[str] = []
    with monkeypatch.context() as mp:
        mp.setattr(jax, "device_get", lambda *a, **kw: (syncs.append("dg"), orig_dg(*a, **kw))[1])
        mp.setitem(seq_opt_mod.__dict__, "bool", lambda x: (syncs.append("b") if isinstance(x, jax.Array) else None, builtins.bool(x))[1])
        mp.setitem(seq_opt_mod.__dict__, "float", lambda x: (syncs.append("f") if isinstance(x, jax.Array) else None, builtins.float(x))[1])
        with accel.fast_kernels_context(True):
            s_bad = opt.update_sequence(s1, {"binder": [g0.at[2, 7].set(bad_value)]})
    assert syncs == [] and bool(opt.last_update_valid) is False
    np.testing.assert_array_equal(np.asarray(s_bad["complex"]["binder"].sequence), seq1)
    _assert_trees_eq(opt.optimizer_state, state1)
    _assert_all_finite(opt.optimizer_state)

    # Masked NaN on non-designed residue is ignored; float16 overflow is rejected
    b_mix = binder.replace(flags=binder.flags.at[4:].set(jnp.uint8(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE)))
    opt2 = LogitSequenceOptimizer(iterations=5, sequence_optimizer=optax.adam(1e-2))
    with accel.fast_kernels_context(True):
        opt2.update_sequence({"complex": {"binder": b_mix}}, {"binder": [jnp.full((6, len(AMINO_ACIDS)), 0.1).at[5, 3].set(jnp.nan)]})
    assert bool(opt2.last_update_valid) is True
    b_f16 = make_protein(4, flags=int(ResidueFlags.DESIGN), seed=5, seq_dtype=np.float16, atom_dtype=np.float16)
    b_f16 = b_f16.replace(sequence=jnp.full((4, len(AMINO_ACIDS)), 65500.0, jnp.float16))
    opt3 = LogitSequenceOptimizer(iterations=5, learning_rate=100.0)
    with accel.fast_kernels_context(True):
        opt3.update_sequence({"complex": {"binder": b_f16}}, {"binder": [-jnp.ones((4, len(AMINO_ACIDS)), jnp.float32)]})
    assert bool(opt3.last_update_valid) is False


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
def test_async_midstage_nan_grad_rollback_matches_sync_and_coalesces_d2h(monkeypatch, bad_value: float):
    monkeypatch.setenv("BC2_FINITE_GRAD_GUARD", "1")
    binder = make_protein(6, flags=int(ResidueFlags.DESIGN), seed=21, seq_dtype=np.float32, atom_dtype=np.float32)
    init_states = {"complex": {"binder": binder}}
    results = {}
    for fast_on in (False, True):
        opt = LogitSequenceOptimizer(iterations=4, sequence_optimizer=optax.adam(1e-2))
        sched = FixedTargetSchedule(4)
        rec = _RecCallback()
        model = _FakeAsyncModel(losses=[1.0, 0.8, 0.6, 0.4], bad_grad_steps={1: bad_value}, iptms=[0.1] * 4, seed=42)
        model.opt_ref = opt
        ee: dict = {}
        with accel.fast_kernels_context(fast_on):
            win_states, _ = traj_mod.run_gradient_design_stage(init_states, model, {}, opt, sched, record_sequence_update=rec, early_exit_checkpoints=((2, 0.9),), early_exit_outcome=ee)
        assert not ee.get("triggered") and opt.sequence_update_count == 1 and rec.steps == [1]
        assert int(opt.optimizer_state[0].count) == 1
        np.testing.assert_array_equal(np.asarray(model.key), model.keys_after_call[1])
        _assert_trees_eq(opt.optimizer_state, model.opt_state_at_call[1])
        results[fast_on] = (np.asarray(win_states["complex"]["binder"].sequence), np.asarray(model.key))
    np.testing.assert_allclose(results[True][0], results[False][0], rtol=1e-6, atol=1e-7)
    np.testing.assert_array_equal(results[True][1], results[False][1])

    # Coalesced single (loss, update_valid) D2H transfer per step on async pipeline
    orig_dg, pairs = jax.device_get, {"n": 0, "all": 0}
    monkeypatch.setattr(jax, "device_get", lambda x: (pairs.__setitem__("all", pairs["all"] + 1), pairs.__setitem__("n", pairs["n"] + int(isinstance(x, tuple) and len(x) == 2)), orig_dg(x))[2])
    monkeypatch.setitem(traj_mod.__dict__, "float", lambda x: (_ for _ in ()).throw(AssertionError("scalar float sync")) if isinstance(x, jax.Array) else builtins.float(x))
    monkeypatch.setitem(traj_mod.__dict__, "bool", lambda x: (_ for _ in ()).throw(AssertionError("scalar bool sync")) if isinstance(x, jax.Array) else builtins.bool(x))
    opt_c, sched_c, rec_c = LogitSequenceOptimizer(iterations=4, sequence_optimizer=optax.adam(1e-2)), FixedTargetSchedule(4), _RecCallback()
    with accel.fast_kernels_context(True):
        traj_mod.run_gradient_design_stage(init_states, _FakeAsyncModel(losses=[1.0, 0.9, 0.8, 0.7], seed=123), {}, opt_c, sched_c, record_sequence_update=rec_c)
    assert pairs == {"n": 4, "all": 4} and rec_c.steps == [1, 2, 3, 4]


def test_normalize_sequence_gradient_raw_couples_vs_vmap_isolates():
    rng = np.random.default_rng(53)
    grads = jnp.asarray(rng.standard_normal((3, 10, 20)).astype(np.float32) * 0.5)
    raw_fwd = normalize_sequence_gradient
    with pytest.raises(AssertionError, match="leak|mismatch|cotangent"):
        assert_zero_cross_lane_leakage(lambda g: (raw_fwd(g), jax.grad(lambda x: jnp.sum(raw_fwd(x) * 0.25))(g)), grads, batched_fwd_fn=raw_fwd)
    vm = jax.vmap(normalize_sequence_gradient)
    res = assert_zero_cross_lane_leakage(lambda g: (vm(g), jax.grad(lambda x: jnp.sum(vm(x) * 0.25))(g)), grads, batched_fwd_fn=vm)
    assert res == {"lane0_out_diff": 0.0, "lane0_grad_diff": 0.0, "perm_out_diff": 0.0, "perm_grad_diff": 0.0, "other_lane_ct": 0.0}
    grads_dead = grads.at[2].set(0.0)
    assert bool(jnp.all(jnp.isfinite(jax.grad(lambda x: jnp.sum(vm(x) * 0.25))(grads_dead)[:2])))


def test_kdtree_clashes_contacts_and_semigreedy_sampler_parity():
    from bindcraft.filters import all_atom_clashes_metric, backbone_clashes_metric, binder_target_contact_masks
    from bindcraft.loss import build_losses, compiled_weighted_design_loss, pairwise_atom_distances, weighted_design_loss

    rng = np.random.default_rng(7)

    def _p(n: int, off: np.ndarray, with_nan: bool = False):
        atoms = rng.normal(scale=4.0, size=(n, len(ATOM_INDEX), 3)).astype(np.float32) + off
        mask = rng.random((n, len(ATOM_INDEX))) < 0.25
        if with_nan:
            atoms[0, 0], mask[0, 0] = np.nan, True
            atoms[1, 1], mask[1, 1] = np.inf, True
        return Protein(jnp.eye(20, dtype=jnp.float16)[np.zeros(n, int)], jnp.asarray(atoms), jnp.asarray(mask), jnp.zeros((n,), jnp.uint8), jnp.arange(n, dtype=jnp.int32))

    b, t = _p(24, np.zeros(3, np.float32), True), _p(36, np.array([2.0, 0.0, 0.0], np.float32))
    b_got, t_got = binder_target_contact_masks(b, t, cutoff=4.0)
    ref_c = (pairwise_atom_distances(b.atoms.reshape(-1, 3), t.atoms.reshape(-1, 3)) <= 4.0) & b.atom_mask.reshape(-1)[:, None] & t.atom_mask.reshape(-1)[None, :]
    np.testing.assert_array_equal(np.asarray(b_got), np.asarray(ref_c.any(-1).reshape(len(b), -1).any(-1)))
    np.testing.assert_array_equal(np.asarray(t_got), np.asarray(ref_c.any(0).reshape(len(t), -1).any(-1)))
    comp = {"binder": b, "target_complex": t}
    st, pr = {"complex": comp}, {"complex": StructurePrediction(comp, {})}
    with accel.fast_kernels_context(False):
        bb_r, aa_r = backbone_clashes_metric(st, pr, cutoff=3.5), all_atom_clashes_metric(st, pr, cutoff=3.5)
    with accel.fast_kernels_context(True):
        assert backbone_clashes_metric(st, pr, cutoff=3.5) == bb_r and all_atom_clashes_metric(st, pr, cutoff=3.5) == aa_r

    # Compiled mutate loss & 5-step semigreedy sampler parity
    default_cfg = json.loads((Path(__file__).resolve().parent.parent / "settings" / "core" / "default.json").read_text())
    losses = build_losses(default_cfg)
    bm = make_protein(20, flags=int(ResidueFlags.DESIGN), seed=1)
    tm = make_protein(32, flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), seed=2)
    m_st = {"complex": {"binder": bm, "target_complex": tm}}
    tot = 52
    metrics = {
        "plddt": jnp.asarray(rng.uniform(0.5, 0.95, (tot,)), jnp.float32), "ptm": jnp.asarray(0.72, jnp.float32),
        "iptm": jnp.asarray(0.68, jnp.float32), "iptm_per_residue": jnp.asarray(rng.uniform(0.4, 0.9, (tot,)), jnp.float32),
        "pae": jnp.asarray(rng.uniform(2.0, 15.0, (tot, tot)), jnp.float32), "distogram": jnp.asarray(rng.normal(size=(tot, tot, 64)), jnp.float32),
    }
    m_pr = {"complex": StructurePrediction(m_st["complex"], metrics)}
    with accel.fast_kernels_context(False):
        l_e = float(weighted_design_loss(losses, m_st, m_pr))
    with accel.fast_kernels_context(True):
        l_j = float(compiled_weighted_design_loss(losses, m_st, m_pr))
    np.testing.assert_allclose(l_j, l_e, rtol=1e-5, atol=1e-5)

    se, sf = SemigreedySequenceSampler(key=jax.random.PRNGKey(99), mutation_weighting="interface_iptm"), SemigreedySequenceSampler(key=jax.random.PRNGKey(99), mutation_weighting="interface_iptm")
    st_e = st_f = m_st
    for step in range(5):
        ls = jnp.asarray(1.0 - 0.1 * step if step != 2 else 2.0, jnp.float32)
        with accel.fast_kernels_context(False):
            st_e = se.propose_sequence_mutation(se.select_best_sequence(ls, {"complex": StructurePrediction(st_e["complex"], metrics)}))
        with accel.fast_kernels_context(True):
            st_f = sf.propose_sequence_mutation(sf.select_best_sequence(ls, {"complex": StructurePrediction(st_f["complex"], metrics)}))
        np.testing.assert_array_equal(np.asarray(st_f["complex"]["binder"].sequence), np.asarray(st_e["complex"]["binder"].sequence))
    np.testing.assert_array_equal(np.asarray(sf.key), np.asarray(se.key))
