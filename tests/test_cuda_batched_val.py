# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
"""CUDA vmap batched validation: cascade compaction, template grouping, OOM ladder, isolation, and compile dedup."""
from __future__ import annotations

import threading
import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bindcraft import MPNN_stage, _cuda_batched_val
from bindcraft.af import accel
from bindcraft.af2 import align_prediction_to_target_template
from bindcraft.filters import build_filters, design_stage_filters
from bindcraft.protein import ATOM_INDEX, BINDER_ALONE, Protein, ResidueFlags
from bindcraft.settings import BinderDesignSettings, BinderSettings, PreparedTargetState, TargetSettings
from tests.conftest import make_chain

_REAL_BUILD_VMAPPED = _cuda_batched_val.build_vmapped_predict_fn


def _clone_chain(chain: Protein) -> Protein:
    return Protein(
        sequence=jnp.array(np.array(chain.sequence, copy=True)),
        atoms=jnp.array(np.array(chain.atoms, copy=True)),
        atom_mask=jnp.array(np.array(chain.atom_mask, copy=True)),
        flags=jnp.array(np.array(chain.flags, copy=True)),
        residue_index=jnp.array(np.array(chain.residue_index, copy=True)),
    )


def _make_fixture(*, sequence_candidates=4, kept_sequences=4):
    binder = make_chain(10, (0, 0, 0), flags=int(ResidueFlags.DESIGN), aa_idx=0)
    target = make_chain(12, (0, 3.2, 0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), aa_idx=4)
    fc = {
        "Unbound_Binder_pLDDT": {"threshold": 0.8, "higher": True},
        "pTM": {"threshold": 0.55, "higher": True},
        "i_pTM": {"threshold": 0.7, "higher": True},
        "i_pAE": {"threshold": 0.35, "higher": False},
        "Backbone_Clashes": {"threshold": 0, "higher": False},
        "Interface_Residues": {"threshold": 7, "higher": True},
        "Binder_RMSD": {"threshold": 3.5, "higher": False},
    }
    settings = {
        "min_iptm_final": 0.7, "min_plddt_final": 0.7,
        "sequence_candidates": sequence_candidates, "kept_sequences": kept_sequences,
        "enough_passing_sequences": 0, "save_failed_refolds": False, "save_binder_monomers": False,
        "losses": {"plddt_loss": {"params": {"prediction_state": "complex", "chain": "binder"}}},
        "filters": fc,
    }
    ds = BinderDesignSettings(
        targets=[TargetSettings("pdl1", None, "A")], binder=BinderSettings(lengths=(10, 10)),
        settings=settings, filters=build_filters(fc, binder_chain="binder"),
        prepared_states=(PreparedTargetState("pdl1", "pdl1", None, "target", 1.0, "target_pdl1"),),
        binder_chains=("binder",), designed_binder_chain="binder",
    )
    return ds, {"binder": binder, "target_pdl1": target}, target


class _FakeAlphaFoldPredictor:
    def __init__(self, *, models=("model_1_ptm", "model_2_ptm"), metrics=None, fast_kernels=True, dropout=False, exec_fail_widths=(), non_oom_fail_width=None, on_lower_compile=None, use_state_lock=False):
        self.model_families = {m: ("monomer", m) for m in models}
        self.model_parameters = {m: jnp.asarray(1.0 + 0.1 * i, jnp.float32) for i, m in enumerate(models)}
        self._param_tree_sigs = {m: ("leaf", (((), "float32"),)) for m in models}
        self.num_recycle, self.target_flexibility, self.large_complex_initialization = 0, 0.0, False
        self.fast_kernels, self.is_validation, self.dropout = fast_kernels, True, dropout
        self.length_bucket_size, self.target_pad_length, self.multi_chain_binders = 16, 0, ()
        self.subbatch_size, self.attention_backend, self.cyclic_offset_mode = None, "stock", False
        self.key = jax.random.PRNGKey(42)
        self._state_lock = threading.Lock() if use_state_lock else None
        self.metrics = metrics or {}
        self.exec_fail_widths = set(exec_fail_widths)
        self.non_oom_fail_width = non_oom_fail_width
        self.on_lower_compile = on_lower_compile
        self.serial_calls, self.compiled_calls, self.vmapped_batch_widths = [], [], []

    def _static_no_dropout(self, dropout=None):
        return bool(self.fast_kernels and self.is_validation and not (self.dropout if dropout is None else bool(dropout)))

    def _device_call_key(self, compile_only):
        return jax.random.PRNGKey(0) if compile_only else self.key

    def _compiled_complex_prediction(self, model, padded_length, **kw):
        self.compiled_calls.append((model, padded_length))
        in_jit_align = bool(self.fast_kernels)
        plddt_t, ptm_t, iptm_t, pae_t = np.full((2, 20), 0.9, np.float32), np.full((2, 20), 0.8, np.float32), np.full((2, 20), 0.85, np.float32), np.full((2, 20), 4.0, np.float32)
        for (m, aa, is_c), cfg in self.metrics.items():
            if m == model:
                ci = int(is_c)
                plddt_t[ci, aa % 20] = cfg.get("plddt", 0.9)
                ptm_t[ci, aa % 20] = cfg.get("ptm", 0.8)
                iptm_t[ci, aa % 20] = cfg.get("iptm", 0.85)
                pae_t[ci, aa % 20] = cfg.get("pae", 4.0)
        pl_j, pt_j, ip_j, pa_j = map(jnp.asarray, (plddt_t, ptm_t, iptm_t, pae_t))

        def _fn(params, key, sequence, atoms, atom_mask, residue_index, asym_id, entity_id, interface_asym_id, seq_mask, flags, dropout, sw, ohw, temp, ls):
            aa0 = jnp.argmax(sequence[0].astype(jnp.float32))
            is_c = (jnp.max(asym_id * seq_mask.astype(asym_id.dtype)) > 0).astype(jnp.int32)
            jit_k = (jax.random.uniform(key, (), jnp.float32) - 0.5) * 1e-4
            pos = (atoms.astype(jnp.float32) + jnp.mean(sequence.astype(jnp.float32), axis=-1, keepdims=True)[:, :, None] * 0.01 * params + jit_k).astype(jnp.float16)
            mask = atom_mask.astype(bool)
            if in_jit_align:
                pos = align_prediction_to_target_template(pos, mask, atoms, atom_mask, flags)
            n = sequence.shape[0]
            return pos, mask, {"plddt": jnp.where(seq_mask > 0, pl_j[is_c, aa0], 0.0), "ptm": pt_j[is_c, aa0], "iptm": ip_j[is_c, aa0], "pae": jnp.full((n, n), pa_j[is_c, aa0], jnp.float32)}

        return jax.jit(_fn)

    def _predict_complex(self, comp, model, sw, ohw, temp, ls, compile_only=False, compile_blocking=True, dropout=None):
        names = tuple(sorted(comp))
        self.serial_calls.append((model, len(names), int(jnp.argmax(comp[names[0]].sequence[0]))))
        return _cuda_batched_val._predict_single_complex_fallback(self, comp, model, sw, ohw, temp, ls, dropout=dropout, key=self._device_call_key(compile_only))

    def predict(self, protein_states, model=None):
        return {st: self._predict_complex(c, model, 1.0, 1.0, 0.01, 2.0) for st, c in protein_states.items()}


def _install_spy(monkeypatch, pred: _FakeAlphaFoldPredictor):
    def _spy(fn, *, batch_dynamic_scalars=False):
        vm = _REAL_BUILD_VMAPPED(fn, batch_dynamic_scalars=batch_dynamic_scalars)

        class _W:
            def lower(self, *args):
                bs = int(args[2].shape[0])
                low = vm.lower(*args)

                def _compile():
                    if pred.on_lower_compile is not None:
                        pred.on_lower_compile(bs)
                    comp = low.compile()

                    def _run(*rargs):
                        w = int(rargs[2].shape[0])
                        pred.vmapped_batch_widths.append(w)
                        if pred.non_oom_fail_width == w:
                            raise ValueError(f"synthetic non-OOM error at batch_size={w}")
                        if w in pred.exec_fail_widths:
                            raise RuntimeError(f"CUDA_ERROR_OUT_OF_MEMORY: execute OOM at batch_size={w}")
                        return comp(*rargs)

                    return _run

                return type("_L", (), {"compile": staticmethod(_compile)})()

            def __call__(self, *args):
                pred.vmapped_batch_widths.append(int(args[2].shape[0]))
                return vm(*args)

        return _W()

    monkeypatch.setattr(_cuda_batched_val, "build_vmapped_predict_fn", _spy)


def test_cascade_parity_survivor_compaction(monkeypatch):
    ds, _, target = _make_fixture(sequence_candidates=6, kept_sequences=6)
    models = ("model_1_ptm", "model_2_ptm")
    spec = {
        ("model_1_ptm", 1, True): {"plddt": 0.90, "ptm": 0.80, "iptm": 0.81, "pae": 4.0},
        ("model_1_ptm", 1, False): {"plddt": 0.91},
        ("model_2_ptm", 1, True): {"plddt": 0.90, "ptm": 0.80, "iptm": 0.83, "pae": 4.0},
        ("model_2_ptm", 1, False): {"plddt": 0.92},
        ("model_1_ptm", 2, True): {"plddt": 0.90, "ptm": 0.80, "iptm": 0.40, "pae": 4.0},
        ("model_1_ptm", 3, True): {"plddt": 0.90, "ptm": 0.80, "iptm": 0.85, "pae": 24.8},
        ("model_1_ptm", 4, True): {"plddt": 0.94, "ptm": 0.90, "iptm": 0.95, "pae": 2.5},
        ("model_1_ptm", 4, False): {"plddt": 0.95},
        ("model_2_ptm", 4, True): {"plddt": 0.93, "ptm": 0.89, "iptm": 0.93, "pae": 3.0},
        ("model_2_ptm", 4, False): {"plddt": 0.94},
        ("model_1_ptm", 5, True): {"plddt": 0.90, "ptm": 0.80, "iptm": 0.82, "pae": 4.0},
        ("model_1_ptm", 5, False): {"plddt": 0.50},
        ("model_1_ptm", 6, True): {"plddt": 0.90, "ptm": 0.80, "iptm": 0.84, "pae": 4.0},
        ("model_1_ptm", 6, False): {"plddt": 0.91},
        ("model_2_ptm", 6, True): {"plddt": 0.90, "ptm": 0.80, "iptm": 0.42, "pae": 4.0},
    }
    cand_states = [{"pdl1": {"binder": make_chain(10, (0, 0, 0), flags=int(ResidueFlags.DESIGN), aa_idx=aa), "target_pdl1": _clone_chain(target)}, BINDER_ALONE: {"binder": make_chain(10, (0, 0, 0), flags=int(ResidueFlags.DESIGN), aa_idx=aa)}} for aa in range(1, 7)]
    cand_filters = [design_stage_filters(ds, ps, "final", campaign_filters=ds.filters) for ps in cand_states]
    ps, pb = _FakeAlphaFoldPredictor(models=models, metrics=spec), _FakeAlphaFoldPredictor(models=models, metrics=spec)
    _install_spy(monkeypatch, pb)
    with accel.fast_kernels_context(True):
        serial = [MPNN_stage.predict_validation_ensemble(ps, st, models, sf, primary_state="pdl1") for st, sf in zip(cand_states, cand_filters)]
        batched, counts = _cuda_batched_val.predict_validation_ensembles_batched(pb, cand_states, models, cand_filters, primary_state="pdl1", batch_width=4)
    assert counts == [4, 1, 1, 4, 2, 3] and pb.serial_calls == []
    for se, be in zip(serial, batched):
        assert be.failed_confidence == se.failed_confidence and be.out_of_reach == se.out_of_reach
        for st in se.predictions:
            for ch in se.predictions[st].protein_complex:
                np.testing.assert_array_equal(np.asarray(be.predictions[st].protein_complex[ch].atoms), np.asarray(se.predictions[st].protein_complex[ch].atoms))


def test_template_content_grouping_and_oom_downgrade_ladder(monkeypatch):
    _, _, target_a = _make_fixture()
    target_b = make_chain(12, (0, 5.0, 0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), aa_idx=4)
    target_c = target_a.replace(atom_mask=target_a.atom_mask.at[0, ATOM_INDEX["CB"]].set(False))
    complexes = [
        {"binder": make_chain(10, (0, 0, 0), flags=int(ResidueFlags.DESIGN), aa_idx=1), "target_pdl1": target_a},
        {"binder": make_chain(10, (0, 0, 0), flags=int(ResidueFlags.DESIGN), aa_idx=2), "target_pdl1": target_b},
        {"binder": make_chain(10, (0, 0, 0), flags=int(ResidueFlags.DESIGN), aa_idx=3), "target_pdl1": _clone_chain(target_a)},
        {"binder": make_chain(10, (0, 0, 0), flags=int(ResidueFlags.DESIGN), aa_idx=4), "target_pdl1": target_c},
    ]
    pg = _FakeAlphaFoldPredictor(models=("model_1_ptm",))
    _install_spy(monkeypatch, pg)
    with accel.fast_kernels_context(True):
        out_g = _cuda_batched_val.batched_predict_candidates(pg, complexes, "model_1_ptm", state_key="pdl1", batch_size=4)
        ref_g = [pg._predict_complex(c, "model_1_ptm", 1.0, 1.0, 0.01, 2.0) for c in complexes]
    assert pg.vmapped_batch_widths == [4] and len(pg.serial_calls) == 2 + 4
    for bp, sp in zip(out_g, ref_g):
        np.testing.assert_array_equal(np.asarray(bp.protein_complex["binder"].atoms), np.asarray(sp.protein_complex["binder"].atoms))

    # OOM downgrade 4 -> 2 -> serial and non-OOM propagation
    cands = [{"binder": make_chain(10, (0, 0, 0), flags=int(ResidueFlags.DESIGN), aa_idx=aa), "target_pdl1": target_a} for aa in range(1, 8)]
    trims: list[int] = []
    monkeypatch.setattr(_cuda_batched_val, "_best_effort_trim_cuda_pool", lambda: trims.append(1))
    p_oom = _FakeAlphaFoldPredictor(models=("model_1_ptm",), exec_fail_widths={4, 2})
    _install_spy(monkeypatch, p_oom)
    with accel.fast_kernels_context(True):
        _cuda_batched_val.batched_predict_candidates(p_oom, cands, "model_1_ptm", state_key="pdl1", batch_size=4)
    assert len(trims) == 2 and p_oom.vmapped_batch_widths == [4, 2] and len(p_oom.serial_calls) == 7

    p_err = _FakeAlphaFoldPredictor(models=("model_1_ptm",), non_oom_fail_width=4)
    _install_spy(monkeypatch, p_err)
    with pytest.raises(ValueError, match="synthetic non-OOM error"):
        with accel.fast_kernels_context(True):
            _cuda_batched_val.batched_predict_candidates(p_err, cands[:4], "model_1_ptm", state_key="pdl1", batch_size=4)


def test_cross_lane_isolation_and_rbg_serial_fallback(monkeypatch):
    rng = np.random.default_rng(7)
    n_res, n_feat, bs = 12, 8, 4
    params = {"w": jnp.asarray(rng.standard_normal((20, n_feat)) * 0.3, jnp.float32)}
    keys = jnp.stack([jax.random.PRNGKey(100 + i) for i in range(bs)])
    seqs = jnp.asarray(rng.uniform(0.0, 1.0, (bs, n_res, 20)), jnp.float32)
    rest = (
        jnp.asarray(rng.standard_normal((n_res, 37, 3)) * 0.5, jnp.float32), jnp.ones((n_res, 37), bool),
        jnp.arange(n_res, dtype=jnp.int32), jnp.zeros((n_res,), jnp.int32), jnp.zeros((n_res,), jnp.int32),
        jnp.zeros((n_res,), jnp.int32), jnp.asarray([1.0] * 9 + [0.0] * 3, jnp.float32), jnp.zeros((n_res,), jnp.uint8),
        jnp.asarray(False), jnp.asarray(1.0), jnp.asarray(1.0), jnp.asarray(0.01), jnp.asarray(2.0),
    )

    def _pfn(p, k, sq, atoms, am, ri, ai, ei, iai, sm, fl, dr, sw, ohw, tmp, ls):
        proj = sq @ p["w"]
        logits = (proj @ proj.T) / jnp.sqrt(float(p["w"].shape[1]))
        vc, vr = sm[None, :] > 0, sm[:, None] > 0
        safe = jnp.where(jnp.any(vc, axis=-1, keepdims=True) & vr, vc, jnp.arange(sq.shape[0])[None, :] == 0)
        feat = jnp.where(vr, jax.nn.softmax(jnp.where(safe, logits, -1e9), axis=-1) @ proj, 0.0)
        noise = jax.random.normal(k, feat.shape, jnp.float32) * 1e-3 * vr
        return atoms + jnp.sum(feat + noise, axis=-1, keepdims=True)[:, :, None] * 0.05, am, {"plddt": jnp.where(sm > 0, jax.nn.sigmoid(jnp.mean(feat, axis=-1)), 0.0)}

    vm = _cuda_batched_val.build_vmapped_predict_fn(jax.jit(_pfn))
    base_pos, _, base_m = vm(params, keys, seqs, *rest)
    pert_pos, _, _ = vm(params, keys.at[1].set(jax.random.PRNGKey(9999)), seqs.at[1].set(seqs[1] * 1.7 + 0.5), *rest)
    for lane in (0, 2, 3):
        np.testing.assert_array_equal(np.asarray(pert_pos[lane]), np.asarray(base_pos[lane]))
    cot = jnp.zeros_like(base_pos).at[2].set(jnp.asarray(rng.standard_normal(base_pos.shape[1:]), jnp.float32))
    grad = jax.grad(lambda s: jnp.sum(vm(params, keys, s, *rest)[0] * cot))(seqs)
    assert float(jnp.max(jnp.abs(grad[2]))) > 0.0
    for lane in (0, 1, 3):
        np.testing.assert_array_equal(np.asarray(grad[lane]), 0.0)

    # Explicit rbg/unsafe_rbg keys must bypass vmap
    _, _, target = _make_fixture()
    cpx = [{"binder": make_chain(10, (0, 0, 0), flags=int(ResidueFlags.DESIGN), aa_idx=i), "target_pdl1": target} for i in (1, 2)]

    class _DropPred(_FakeAlphaFoldPredictor):
        def _compiled_complex_prediction(self, model, padded_length, **kw):
            return jax.jit(lambda p, k, s, a, am, *r: (a.astype(jnp.float32) + jax.random.bernoulli(k, 0.5, a.shape[:2]).astype(jnp.float32)[:, :, None] * 0.5, am.astype(bool), {"plddt": jnp.asarray(0.8)}))

    for impl in ("rbg", "unsafe_rbg"):
        dp = _DropPred(models=("model_1_ptm",), dropout=True)
        _install_spy(monkeypatch, dp)
        k0a, k0b, k1a = jax.random.key(11, impl=impl), jax.random.key(97, impl=impl), jax.random.key(23, impl=impl)
        with accel.fast_kernels_context(True):
            o1 = _cuda_batched_val.batched_predict_candidates(dp, cpx, "model_1_ptm", state_key="pdl1", batch_size=2, keys=[k0a, k1a])
            o2 = _cuda_batched_val.batched_predict_candidates(dp, cpx, "model_1_ptm", state_key="pdl1", batch_size=2, keys=[k0b, k1a])
        assert dp.vmapped_batch_widths == []
        np.testing.assert_array_equal(np.asarray(o1[1].protein_complex["binder"].atoms), np.asarray(o2[1].protein_complex["binder"].atoms))


def test_concurrent_bg_and_fg_compile_dedup_lock(monkeypatch):
    entered, release, fg_done = threading.Event(), threading.Event(), threading.Event()
    bg_res, fg_res, nb_res = [], [], []
    model = _FakeAlphaFoldPredictor(models=("model_1_multimer_v3",), on_lower_compile=lambda _bs: (entered.set(), release.wait(timeout=5.0)))
    _install_spy(monkeypatch, model)
    c0 = {"binder": make_chain(20, (0, 0, 0), flags=int(ResidueFlags.DESIGN), aa_idx=1)}
    c1 = {"binder": make_chain(20, (0, 0, 0), flags=int(ResidueFlags.DESIGN), aa_idx=2)}

    t_bg = threading.Thread(target=lambda: bg_res.append(_cuda_batched_val.compile_batched_prediction(model, c0, "model_1_multimer_v3", 4, compile_blocking=False)))
    t_fg = threading.Thread(target=lambda: (fg_res.append(_cuda_batched_val.batched_predict_candidates(model, [c0, c1], "model_1_multimer_v3", state_key=BINDER_ALONE, batch_size=4)), fg_done.set()))
    with accel.fast_kernels_context(True):
        t_bg.start()
        assert entered.wait(timeout=5.0)
        nb_res.append(_cuda_batched_val.compile_batched_prediction(model, c0, "model_1_multimer_v3", 4, compile_blocking=False))
        t_fg.start()
        time.sleep(0.08)
        assert not fg_done.is_set()
        release.set()
        t_bg.join(timeout=5.0)
        t_fg.join(timeout=5.0)
    assert nb_res == [False] and bg_res == [True] and len(fg_res) == 1 and len(model.compiled_calls) == 1
