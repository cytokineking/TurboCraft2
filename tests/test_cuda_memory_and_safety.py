# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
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

from bindcraft._engine import cuda as cuda_engine
from bindcraft.af import cuda_fallback
from bindcraft import _gpu_memory as cuda, trajectory as traj_mod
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
    monkeypatch.setattr(cuda, "target_device", lambda: SimpleNamespace(memory_stats=lambda: stats))
    monkeypatch.setattr(cuda_engine, "is_cuda_backend", lambda: True)
    monkeypatch.setattr(cuda_engine, "cuda_compute_capability", lambda: (8, 0))
    monkeypatch.setattr(cuda_engine, "native_trunk_enabled", lambda: False)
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

    monkeypatch.setattr(af2.metal_engine, "is_metal_backend", lambda: False)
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

    monkeypatch.setattr(af2.metal_engine, "is_metal_backend", lambda: False)
    monkeypatch.setattr(af2.jax, "devices", lambda: [SimpleNamespace(memory_stats=lambda: allocator)])
    monkeypatch.setattr(design_workers, "visible_design_gpus", lambda: ["GPU-0"])
    allocator["bytes_limit"] = 0
    allocator["bytes_in_use"] = int(2.4 * GIB)
    monkeypatch.setattr(cuda, "cuda_default_mempool_reserved_bytes", lambda: int(9.0 * GIB))
    monkeypatch.setattr(cuda, "_query_nvidia_smi_rows", lambda *a, **kw: [("6656", "16384")])
    monkeypatch.setattr(design_workers, "design_gpu_memory_gb", lambda: {"GPU-0": (6.5, 16.0)})
    assert cuda.effective_cuda_vram_gib() == pytest.approx(12.0, abs=0.05)
    assert af2.worker_memory_budget_bytes() / GIB == pytest.approx(12.0, abs=0.05)


def test_predict_oom_steps_down_subbatch_ladder_and_remembers(clean_cuda_policy, monkeypatch):
    from bindcraft import af2

    monkeypatch.setattr(af2.metal_engine, "is_metal_backend", lambda: False)
    monkeypatch.setattr(cuda_engine, "is_cuda_backend", lambda: True)
    monkeypatch.setattr(cuda_engine, "cuda_compute_capability", lambda: (8, 0))
    monkeypatch.setattr(cuda_engine, "native_trunk_enabled", lambda: False)
    monkeypatch.setattr(cuda, "is_cuda_backend", lambda: True)
    monkeypatch.setattr(cuda_fallback, "cueq_tri_attn_available", lambda: True)
    monkeypatch.setattr(cuda_fallback, "recommended_cuda_unchunked_max_len", lambda *a, **kw: 768)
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


def test_fit_widest_shard_cuda_oom_two_tier_reclaim(monkeypatch):
    """Verify Tier-1 (cf-af2/async pool) and Tier-2 (epoch-safe ext-tape) compile-OOM recovery."""
    import threading
    from collections import OrderedDict
    from bindcraft import _cfaf2_validator, _gpu_memory, af2 as af2_mod
    from bindcraft._engine import cuda as cuda_engine

    class _FakeExec:
        def memory_analysis(self):
            return None

        def as_text(self):
            return ""

    class _FakeLowered:
        def __init__(self, should_oom):
            self._should_oom = should_oom

        def compile(self):
            if self._should_oom():
                raise RuntimeError("Out of memory: FULL_EVO tape plan infeasible (status=3, est_bytes=5899660288, preset=1)")
            return _FakeExec()

    class _FakeJit:
        def __init__(self, should_oom):
            self._should_oom = should_oom

        def lower(self, *args):
            return _FakeLowered(self._should_oom)

    def _make_model(oom_count_box):
        m = af2_mod.AlphaFoldDesignModel.__new__(af2_mod.AlphaFoldDesignModel)
        m._state_lock = threading.RLock()
        m._tls = threading.local()
        m.fast_kernels = True
        m.use_remat = True
        m.attention_backend = "cudnn"
        m.requested_attention_backend = "cudnn"
        m.subbatch_size = "auto"
        m.model_families = {"model_1_multimer_v3": "multimer"}
        m._param_tree_bytes = {"model_1_multimer_v3": 1e8}
        m.tpu_kernel_config = ()
        m.gradient_compile_cache = af2_mod._GradientCompileCache(4, on_evict=m._invalidate_grad_compile_key)
        m.gradient_compile_cache.set("stale_key", object())
        m._compiled_grad_exec_keys = af2_mod.CompiledModelCache(8)
        m._compiled_grad_exec_keys.set(("stale_key", "s", "a"), object())
        m._grad_fence_tokens = {("stale_key", "a"): (object(), 1)}
        m.executed_lengths = {("stale_key", "a")}
        m._prepared_grad_dispatches = OrderedDict({("k",): type("P", (), {"grad_compile_key": "stale_key"})()})
        m._prepared_native_calls = OrderedDict()
        m.shape_attention_backend = {"s": "cudnn"}
        m.shape_subbatch_size = {"s": None}
        m._shape_tri_attn_override = {}
        m._shape_tpu_remat_override = {}
        m.subbatch_ladder = lambda _n, _b: (None,)
        m._effective_tpu_remat_policy = lambda _o=None: "auto"
        m._retry_cuda_full_remat = lambda _m, _s: False

        def _fake_compiled(*_a, **_kw):
            def _should_oom():
                if oom_count_box[0] > 0:
                    oom_count_box[0] -= 1
                    return True
                return False
            return _FakeJit(_should_oom)

        m._compiled_sequence_gradients = _fake_compiled
        return m

    monkeypatch.setattr(cuda_engine, "is_cuda_backend", lambda: True)
    monkeypatch.setattr(af2_mod.metal_engine, "is_metal_backend", lambda: False)
    monkeypatch.setattr(af2_mod, "_default_backend_is_tpu_fail_closed", lambda: False)
    monkeypatch.setattr(af2_mod, "_fits_monkeypatched", lambda: False)

    # Case 1: Tier-1 idle cf-af2 shutdown recovers WITHOUT releasing ext tape or clearing grad cache.
    events = {"cfaf2": 0, "ext_release": 0, "jax_clear": 0}
    monkeypatch.setattr(_cfaf2_validator, "shutdown_all_servers", lambda: (events.__setitem__("cfaf2", events["cfaf2"] + 1) or 2))
    monkeypatch.setattr(_gpu_memory, "cuda_default_mempool_reserved_bytes", lambda: 0)
    monkeypatch.setattr(_gpu_memory, "trim_cuda_async_mempool", lambda _n=0: True)
    monkeypatch.setattr(cuda_engine, "external_tape_mapped_bytes", lambda: 23 << 30)
    monkeypatch.setattr(cuda_engine, "release_external_tape_pool", lambda: (events.__setitem__("ext_release", events["ext_release"] + 1) or True))
    monkeypatch.setattr(af2_mod.jax, "clear_caches", lambda: events.__setitem__("jax_clear", events["jax_clear"] + 1))

    m1 = _make_model([1])
    _, rec1 = m1._fit_widest_shard("model_1_multimer_v3", (), (), {}, (), ("sig",), "cudnn", 288, 288, allow_ext_tape_release=True)
    assert events == {"cfaf2": 1, "ext_release": 0, "jax_clear": 0}
    assert "stale_key" in m1.gradient_compile_cache.compiled_functions
    assert any(ev.get("event") == "compile_oom_cuda_idle_reclaim" for ev in rec1.fallback_history)

    # Case 2: Tier-2 releases ext tape & clears stale grad caches when Tier-1 frees nothing.
    events2 = {"ext_release": 0, "jax_clear": 0}
    monkeypatch.setattr(_cfaf2_validator, "shutdown_all_servers", lambda: 0)
    monkeypatch.setattr(cuda_engine, "release_external_tape_pool", lambda: (events2.__setitem__("ext_release", events2["ext_release"] + 1) or True))
    monkeypatch.setattr(af2_mod.jax, "clear_caches", lambda: events2.__setitem__("jax_clear", events2["jax_clear"] + 1))

    m2 = _make_model([1])
    _, rec2 = m2._fit_widest_shard("model_1_multimer_v3", (), (), {}, (), ("sig",), "cudnn", 288, 288, allow_ext_tape_release=True)
    assert events2 == {"ext_release": 1, "jax_clear": 1}
    assert len(m2.gradient_compile_cache.compiled_functions) == 0
    assert len(m2._compiled_grad_exec_keys.compiled_functions) == 0
    assert len(m2.executed_lengths) == 0
    assert any(ev.get("event") == "compile_oom_cuda_ext_tape_reclaim" for ev in rec2.fallback_history)

    # Case 3: Background compile (allow_ext_tape_release=False) MUST NOT shut down cf-af2,
    # release ext tape, or clear cache.
    events3 = {"cfaf2": 0, "ext_release": 0}
    monkeypatch.setattr(_cfaf2_validator, "shutdown_all_servers", lambda: (events3.__setitem__("cfaf2", events3["cfaf2"] + 1) or 2))
    monkeypatch.setattr(cuda_engine, "release_external_tape_pool", lambda: (events3.__setitem__("ext_release", events3["ext_release"] + 1) or True))
    m3 = _make_model([5])
    with pytest.raises(RuntimeError, match="ran out of memory"):
        m3._fit_widest_shard("model_1_multimer_v3", (), (), {}, (), ("sig",), "cudnn", 288, 288, allow_ext_tape_release=False)
    assert events3 == {"cfaf2": 0, "ext_release": 0}
    assert "stale_key" in m3.gradient_compile_cache.compiled_functions

    # Verify effective_cuda_vram_gib() adds back our own mapped ext_tape bytes (never mistaken for a co-tenant).
    monkeypatch.setattr(_gpu_memory, "is_cuda_backend", lambda: True)
    monkeypatch.setattr(_gpu_memory, "target_device", lambda: type("D", (), {"local_hardware_id": 0, "memory_stats": lambda self: {"bytes_limit": 0, "bytes_in_use": 3 << 30}})())
    monkeypatch.setattr(_gpu_memory, "cuda_default_mempool_reserved_bytes", lambda: 4 << 30)
    monkeypatch.setattr(_gpu_memory, "external_tape_mapped_bytes", lambda: 22 << 30)
    monkeypatch.setattr(_gpu_memory, "_query_nvidia_smi_rows", lambda *_a, **_kw: [["4096", "32768"]])
    monkeypatch.delenv("XLA_PYTHON_CLIENT_MEM_FRACTION", raising=False)
    monkeypatch.delenv("XLA_CLIENT_MEM_FRACTION", raising=False)
    assert _gpu_memory.effective_cuda_vram_gib() == pytest.approx(24.0, abs=0.05)


def test_fit_widest_shard_native_cuda_trunk_optimizations(monkeypatch):
    """Native CUDA trunk collapses ladder, reclaims idle VRAM without recompile, skips chunked at L<=256, and resets prev_estimate_bytes after ext-tape release."""
    import threading
    from collections import OrderedDict
    from bindcraft import _cfaf2_validator, _gpu_memory, af2 as af2_mod
    from bindcraft._engine import cuda as cuda_engine

    class _FakeExec:
        def __init__(self, temp_bytes: int):
            self._temp_bytes = temp_bytes

        def memory_analysis(self):
            return SimpleNamespace(temp_size_in_bytes=self._temp_bytes, argument_size_in_bytes=0, output_size_in_bytes=0)

        def as_text(self):
            return ""

    def _make_model(compile_fn, *, native_eligible: bool, ladder=(None, 256, 128, 64, 32)):
        m = af2_mod.AlphaFoldDesignModel.__new__(af2_mod.AlphaFoldDesignModel)
        m._state_lock = threading.RLock()
        m._tls = threading.local()
        m.fast_kernels = True
        m.use_remat = True
        m.attention_backend = "cudnn"
        m.requested_attention_backend = "cudnn"
        m.subbatch_size = "auto"
        m.model_families = {"model_1_multimer_v3": ("multimer",)}
        m._param_tree_bytes = {"model_1_multimer_v3": 1e8}
        m.tpu_kernel_config = ()
        m.gradient_compile_cache = af2_mod._GradientCompileCache(4, on_evict=m._invalidate_grad_compile_key)
        m._compiled_grad_exec_keys = af2_mod.CompiledModelCache(8)
        m._grad_fence_tokens = {}
        m.executed_lengths = set()
        m._prepared_grad_dispatches = OrderedDict()
        m._prepared_native_calls = OrderedDict()
        m.shape_attention_backend = {}
        m.shape_subbatch_size = {}
        m._shape_tri_attn_override = {}
        m._shape_tpu_remat_override = {}
        m.subbatch_ladder = lambda _n, _b: ladder
        m._effective_tpu_remat_policy = lambda _o=None: "auto"
        m._retry_cuda_full_remat = lambda _m, _s: False
        m._native_trunk_model_eligible = lambda *_a, **_kw: (native_eligible, 48, "ok" if native_eligible else "off")
        m._compiled_sequence_gradients = compile_fn
        return m

    monkeypatch.setattr(cuda_engine, "is_cuda_backend", lambda: True)
    monkeypatch.setattr(af2_mod.metal_engine, "is_metal_backend", lambda: False)
    monkeypatch.setattr(af2_mod, "_default_backend_is_tpu_fail_closed", lambda: False)
    monkeypatch.setattr(af2_mod, "_fits_monkeypatched", lambda: False)

    # Case 1: Native CUDA trunk collapses ladder, shuts down cf-af2 + trims on budget rejection, and re-admits ALREADY-compiled executable with zero recompile.
    state = {"compiles": [], "cfaf2": 0, "trims": 0, "admit_calls": 0}

    def _compile_case1(_m, _cs, _rs, _l, backend, sb, **_kw):
        def _do_compile():
            state["compiles"].append((backend, sb))
            return _FakeExec(8 << 30)
        return SimpleNamespace(lower=lambda *_a: SimpleNamespace(compile=_do_compile))

    def _make_adm(status: str, est: int, budget: int, reason: str):
        return af2_mod.AdmissionDecision(
            status=status,
            metric="claimed_bytes",
            estimate_bytes=est,
            budget_bytes=budget,
            threshold_bytes=budget,
            reported_peak_bytes=None,
            claimed_bytes=est,
            io_floor_bytes=0,
            peak_plausible=None,
            overlap_bytes=0,
            extra_resident_bytes=0,
            headroom_bytes=budget - est,
            reason=reason,
        )

    def _fake_admit_case1(_exe, **_kw):
        state["admit_calls"] += 1
        fits = state["admit_calls"] >= 2
        adm = _make_adm(
            "admitted" if fits else "rejected_over_budget",
            8 << 30,
            (10 << 30) if fits else (6 << 30),
            "ok" if fits else "over_budget",
        )
        return adm, fits

    monkeypatch.setattr(af2_mod, "_admit_executable", _fake_admit_case1)
    monkeypatch.setattr(_cfaf2_validator, "shutdown_all_servers", lambda: (state.__setitem__("cfaf2", state["cfaf2"] + 1) or 1))
    monkeypatch.setattr(_gpu_memory, "cuda_default_mempool_reserved_bytes", lambda: 0)
    monkeypatch.setattr(_gpu_memory, "trim_cuda_async_mempool", lambda _n=0: (state.__setitem__("trims", state["trims"] + 1) or True))

    m1 = _make_model(_compile_case1, native_eligible=True)
    _, rec1 = m1._fit_widest_shard("model_1_multimer_v3", (), (), {}, (), ("sig",), "cudnn", 256, 256, allow_ext_tape_release=True)
    assert state["compiles"] == [("cudnn", None)]  # collapsed ladder, zero recompile
    assert state["cfaf2"] == 1 and state["trims"] == 1 and state["admit_calls"] == 2
    assert rec1.admission_status == "admitted"
    events1 = [ev.get("event") for ev in rec1.fallback_history]
    assert "memory_budget_cuda_idle_reclaim" in events1
    assert "selected_after_idle_reclaim" in events1

    # Case 2: Native CUDA trunk at L=256 with allow_ext_tape_release=False must NOT shut down cf-af2 and must NOT recurse to 'chunked'.
    state2 = {"compiles": [], "cfaf2": 0, "trims": 0}

    def _compile_case2(_m, _cs, _rs, _l, backend, sb, **_kw):
        def _do_compile():
            state2["compiles"].append((backend, sb))
            return _FakeExec(12 << 30)
        return SimpleNamespace(lower=lambda *_a: SimpleNamespace(compile=_do_compile))

    def _fake_admit_always_reject(_exe, **_kw):
        adm = _make_adm("rejected_over_budget", 12 << 30, 8 << 30, "over_budget")
        return adm, False

    monkeypatch.setattr(af2_mod, "_admit_executable", _fake_admit_always_reject)
    monkeypatch.setattr(_cfaf2_validator, "shutdown_all_servers", lambda: (state2.__setitem__("cfaf2", state2["cfaf2"] + 1) or 2))
    monkeypatch.setattr(_gpu_memory, "trim_cuda_async_mempool", lambda _n=0: (state2.__setitem__("trims", state2["trims"] + 1) or True))

    m2 = _make_model(_compile_case2, native_eligible=True)
    _, rec2 = m2._fit_widest_shard("model_1_multimer_v3", (), (), {}, (), ("sig",), "cudnn", 256, 256, allow_ext_tape_release=False)
    assert state2["compiles"] == [("cudnn", None)]
    assert state2["cfaf2"] == 0 and state2["trims"] == 1
    assert rec2.executed_attention_backend == "cudnn"
    assert rec2.admission_status == "rejected_over_budget"
    events2 = [ev.get("event") for ev in rec2.fallback_history]
    assert "selected_best_over_budget_native_trunk" in events2
    assert "fallback_to_chunked" not in events2

    # Case 3: prev_estimate_bytes is reset alongside best_compiled after release_external_tape_pool().
    state3 = {"compiles": [], "oomed_once": False}

    def _compile_case3(_m, _cs, _rs, _l, backend, sb, **_kw):
        def _do_compile():
            state3["compiles"].append((backend, sb))
            if sb == 256 and not state3["oomed_once"]:
                state3["oomed_once"] = True
                raise RuntimeError("Out of memory: simulated ext-tape pressure")
            est = (10 << 30) if sb is None else ((12 << 30) if sb == 256 else (6 << 30))
            return _FakeExec(est)
        return SimpleNamespace(lower=lambda *_a: SimpleNamespace(compile=_do_compile))

    def _fake_admit_case3(exe, **_kw):
        est = exe._temp_bytes
        fits = est <= (8 << 30)
        return _make_adm("admitted" if fits else "rejected_over_budget", est, 8 << 30, "ok" if fits else "over_budget"), fits

    monkeypatch.setattr(af2_mod, "_admit_executable", _fake_admit_case3)
    monkeypatch.setattr(_cfaf2_validator, "shutdown_all_servers", lambda: 0)
    monkeypatch.setattr(cuda_engine, "external_tape_mapped_bytes", lambda: 16 << 30)
    monkeypatch.setattr(cuda_engine, "release_external_tape_pool", lambda: True)
    monkeypatch.setattr(af2_mod.jax, "clear_caches", lambda: None)

    m3 = _make_model(_compile_case3, native_eligible=False, ladder=(None, 256, 128))
    _, rec3 = m3._fit_widest_shard("model_1_multimer_v3", (), (), {}, (), ("sig",), "cudnn", 384, 384, allow_ext_tape_release=True)
    # sb=None rejected (10 GiB), sb=256 OOMs -> ext-tape release resets prev_estimate_bytes -> sb=256 retry (12 GiB) MUST NOT short-circuit sb=128.
    assert state3["compiles"] == [("cudnn", None), ("cudnn", 256), ("cudnn", 256), ("cudnn", 128)]
    assert rec3.executed_subbatch_size == 128
    assert rec3.admission_status == "admitted"
    assert not any(ev.get("event") == "subbatch_short_circuit_flat_estimate" for ev in rec3.fallback_history)
