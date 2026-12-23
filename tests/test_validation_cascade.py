# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
"""State-cascaded validation early exit, MPNN cascade planning, and empirical early-exit policy locks."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from bindcraft import MPNN_stage, trajectory as traj_mod
from bindcraft.MPNN_stage import (
    _evaluable_filters,
    ensemble_mean_predictions,
    predict_validation_ensemble,
    redesign_and_validate_binders,
)
from bindcraft.af import accel
from bindcraft.design_identity import design_setting_values, hash_values
from bindcraft.early_exit import (
    DEFAULT_EARLY_EXIT_MODE,
    EARLY_EXIT_POLICY_VERSION,
    MODALITY_POLICIES,
    detect_modality_family,
    evaluate_policy_shadow,
    resolve_early_exit_plan,
)
from bindcraft.filters import build_filters, design_stage_filters, evaluate_design_filters
from bindcraft.protein import BINDER_ALONE, ResidueFlags, StructurePrediction
from bindcraft.settings import BinderDesignSettings, BinderSettings, PreparedTargetState, TargetSettings, load_settings
from bindcraft.trajectory import run_gradient_design_stage
from tests.conftest import make_chain


def _resolve_ee(settings, **kwargs):
    plan = resolve_early_exit_plan(settings, **kwargs)
    return plan.active_policy, (plan.effective_mode if plan.effective_mode != "bypassed" else plan.bypass_reason)


def _vhh_settings(**overrides):
    return load_settings({"modality": "VHH", "targets": [{"name": "pdl1_igv", "target_path": "dummy.pdb", "chains": "A"}], **overrides})


def _make_metrics(comp, *, plddt=0.90, ptm=0.80, iptm=0.85, pae=4.0):
    n = sum(len(c) for c in comp.values())
    return {"plddt": jnp.full((n,), plddt, jnp.float32), "ptm": jnp.asarray(ptm, jnp.float32), "iptm": jnp.asarray(iptm, jnp.float32), "pae": jnp.full((n, n), pae, jnp.float32)}


def _make_fixture(filter_cfg: dict | None = None, *, min_plddt_final=0.7, min_iptm_final=0.7):
    fc = filter_cfg if filter_cfg is not None else {
        "Unbound_Binder_pLDDT": {"threshold": 0.8, "higher": True},
        "pTM": {"threshold": 0.55, "higher": True},
        "i_pTM": {"threshold": 0.7, "higher": True},
        "i_pAE": {"threshold": 0.35, "higher": False},
        "Backbone_Clashes": {"threshold": 0, "higher": False},
        "Interface_Residues": {"threshold": 7, "higher": True},
        "Binder_RMSD": {"threshold": 3.5, "higher": False},
    }
    binder = make_chain(10, (0, 0, 0), flags=int(ResidueFlags.DESIGN), aa_idx=0)
    target = make_chain(12, (0, 3.2, 0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), aa_idx=4)
    states = {"pdl1": {"binder": binder, "target_pdl1": target}, BINDER_ALONE: {"binder": binder}}
    settings = {
        "min_iptm_final": min_iptm_final, "min_plddt_final": min_plddt_final,
        "sequence_candidates": 1, "kept_sequences": 1, "enough_passing_sequences": 1,
        "save_failed_refolds": True, "save_binder_monomers": True,
        "losses": {"plddt_loss": {"params": {"prediction_state": "complex", "chain": "binder"}}},
        "filters": fc,
    }
    ds = BinderDesignSettings(
        targets=[TargetSettings("pdl1", None, "A")], binder=BinderSettings(lengths=(10, 10)),
        settings=settings, filters=build_filters(fc, binder_chain="binder"),
        prepared_states=(PreparedTargetState("pdl1", "pdl1", None, "target", 1.0, "target_pdl1"),),
        binder_chains=("binder",), designed_binder_chain="binder",
    )
    return ds, states, design_stage_filters(ds, states, "final", campaign_filters=ds.filters)


class _RecordingPredictor:
    def __init__(self, spec):
        self.spec = spec
        self.calls: list[tuple[str | None, tuple[str, ...]]] = []

    def predict(self, protein_states, model=None):
        self.calls.append((model, tuple(protein_states.keys())))
        return {s: StructurePrediction(c, _make_metrics(c, **self.spec[(model, s)])) for s, c in protein_states.items()}


class _FixedMPNN:
    def __init__(self, aa_choices=(1, 2, 3)):
        self._aa = list(aa_choices)
        self._i = 0

    def predict_candidates(self, protein_states, model=None, candidate_count=1):
        out = []
        for _ in range(candidate_count):
            aa = self._aa[self._i % len(self._aa)]
            self._i += 1
            out.append({
                s: StructurePrediction({**c, "binder": c["binder"].replace(sequence=jax.nn.one_hot(jnp.full((len(c["binder"]),), aa, jnp.int32), 20, dtype=jnp.float16))}, {})
                for s, c in protein_states.items()
            })
        return out

    def predict_tied_candidates(self, protein_states, candidate_count=1):
        return self.predict_candidates(protein_states, candidate_count=candidate_count)


def test_build_cascade_plan_strict_vs_relaxed_and_fast_off():
    _, states, sf_strict = _make_fixture()
    c_state, p_conf, p_oor, r_conf, r_oor, _ = MPNN_stage._build_cascade_plan(states, sf_strict, primary_state="pdl1", fast_on=True)
    assert c_state == "pdl1" and set(p_conf) == {"pLDDT", "pTM", "i_pTM"} and set(p_oor) == {"i_pAE"}
    assert set(r_conf) == {"Unbound_Binder_pLDDT"} and r_oor == {}

    c_off, p_conf_off, p_oor_off, _, _, _ = MPNN_stage._build_cascade_plan(states, sf_strict, primary_state="pdl1", fast_on=False)
    assert c_off is None and p_conf_off == {} and p_oor_off == {}

    relaxed = {
        "Unbound_Binder_pLDDT": {"threshold": 0.0, "higher": True},
        "pTM": {"threshold": 0.0, "higher": True},
        "i_pTM": {"threshold": 0.0, "higher": True},
        "i_pAE": {"threshold": float("inf"), "higher": False},
        "Backbone_Clashes": {"threshold": 9999, "higher": False},
        "Interface_Residues": {"threshold": 0, "higher": True},
        "Binder_RMSD": {"threshold": 999, "higher": False},
    }
    _, states, sf_rel = _make_fixture(relaxed, min_plddt_final=0.0, min_iptm_final=0.0)
    assert MPNN_stage._build_cascade_plan(states, sf_rel, primary_state="pdl1", fast_on=True)[0] is None


def test_best_reachable_ensemble_jax_arrays_never_sync_to_host(monkeypatch):
    pc = {"binder": make_chain(4, (0, 0, 0), flags=int(ResidueFlags.DESIGN))}
    real_float = float

    class _ForbidJaxFloat(real_float):
        def __new__(cls, x=0.0):
            if isinstance(x, jax.Array):
                raise AssertionError("forced D2H sync")
            return real_float(x)

    monkeypatch.setattr(MPNN_stage, "float", _ForbidJaxFloat, raising=False)
    out = MPNN_stage.best_reachable_ensemble(
        {"m1": {"pdl1": StructurePrediction(pc, {"ptm": jnp.asarray(0.40, jnp.float32), "iptm": jnp.asarray(0.30, jnp.float32), "pae": jnp.asarray(12.0, jnp.float32)})}},
        model_count=2, higher=True, metric_names={"ptm", "iptm", "pae"},
    )
    assert isinstance(out["pdl1"].metrics["ptm"], jax.Array)
    assert np.asarray(out["pdl1"].metrics["ptm"]) == np.float32(0.70)
    assert np.asarray(out["pdl1"].metrics["iptm"]) == np.float32(0.65)
    assert np.asarray(out["pdl1"].metrics["pae"]) == np.float32(12.0)
    traced = jax.jit(lambda x: MPNN_stage.best_reachable_ensemble({"m1": {"pdl1": StructurePrediction(pc, {"ptm": x})}}, model_count=3, higher=True, metric_names={"ptm"})["pdl1"].metrics["ptm"])(jnp.asarray(0.40, jnp.float32))
    traced_ref = jax.jit(lambda x: (x + 2.0) / 3.0)(jnp.asarray(0.40, jnp.float32))
    np.testing.assert_array_equal(np.asarray(traced), np.asarray(traced_ref))


def test_state_cascade_early_exit_and_partial_coverage(tmp_path):
    ds, states, sf = _make_fixture()
    models = ("model_1_ptm", "model_2_ptm")
    # Confidence failure on primary state skips binder_alone and model_2
    p_fail = _RecordingPredictor({
        ("model_1_ptm", "pdl1"): {"plddt": 0.90, "ptm": 0.80, "iptm": 0.45, "pae": 4.0},
        ("model_1_ptm", BINDER_ALONE): {"plddt": 0.92},
        ("model_2_ptm", "pdl1"): {"plddt": 0.90, "ptm": 0.80, "iptm": 0.85, "pae": 4.0},
        ("model_2_ptm", BINDER_ALONE): {"plddt": 0.92},
    })
    with accel.fast_kernels_context(True):
        ens = predict_validation_ensemble(p_fail, states, models, sf)
    assert p_fail.calls == [("model_1_ptm", ("pdl1",))] and ens.failed_confidence == ["i_pTM"]
    mean_preds = ensemble_mean_predictions(states, ens.model_predictions)
    f_res, _ = evaluate_design_filters(_evaluable_filters(sf, set(mean_preds), states), {k: v for k, v in states.items() if k in mean_preds}, mean_preds)
    assert f_res == ["i_pTM"]

    # Partial state coverage on model 2 exits decisively on i_pAE and omits monomer-only metrics from CSV
    p_part = _RecordingPredictor({
        ("model_1_ptm", "pdl1"): {"plddt": 0.90, "ptm": 0.80, "iptm": 0.85, "pae": 6.2},
        ("model_1_ptm", BINDER_ALONE): {"plddt": 0.92},
        ("model_2_ptm", "pdl1"): {"plddt": 0.90, "ptm": 0.80, "iptm": 0.85, "pae": 18.6},
        ("model_2_ptm", BINDER_ALONE): {"plddt": 0.92},
    })
    csv_path = str(tmp_path / "partial.csv")
    with accel.fast_kernels_context(True):
        kept = redesign_and_validate_binders(
            states["pdl1"], p_part, _FixedMPNN([2]), ds, models, binder="binder", target="target_pdl1",
            prediction_state="pdl1", target_states={"pdl1": states["pdl1"]}, predicted_states={"pdl1": states["pdl1"]}, candidates_csv=csv_path,
        )
    assert kept == [] and p_part.calls == [("model_1_ptm", ("pdl1",)), ("model_1_ptm", (BINDER_ALONE,)), ("model_2_ptm", ("pdl1",))]
    with open(csv_path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert rows[0]["failed_filters"] == "i_pAE" and rows[0].get("Unbound_Binder_pLDDT", "") == "" and rows[0].get("Binder_RMSD", "") == ""


def test_passing_candidate_bitwise_identical_to_baseline(tmp_path):
    ds, states, sf = _make_fixture()
    models = ("model_1_ptm", "model_2_ptm")
    spec = {
        ("model_1_ptm", "pdl1"): {"plddt": 0.91, "ptm": 0.82, "iptm": 0.86, "pae": 3.5},
        ("model_1_ptm", BINDER_ALONE): {"plddt": 0.93},
        ("model_2_ptm", "pdl1"): {"plddt": 0.89, "ptm": 0.80, "iptm": 0.84, "pae": 4.5},
        ("model_2_ptm", BINDER_ALONE): {"plddt": 0.91},
    }
    p_base, p_fast = _RecordingPredictor(spec), _RecordingPredictor(spec)
    with accel.fast_kernels_context(False):
        ens_base = predict_validation_ensemble(p_base, states, models, sf)
    with accel.fast_kernels_context(True):
        ens_fast = predict_validation_ensemble(p_fast, states, models, sf)
    assert p_base.calls == [("model_1_ptm", ("pdl1", BINDER_ALONE)), ("model_2_ptm", ("pdl1", BINDER_ALONE))]
    assert p_fast.calls == [("model_1_ptm", ("pdl1",)), ("model_1_ptm", (BINDER_ALONE,)), ("model_2_ptm", ("pdl1",)), ("model_2_ptm", (BINDER_ALONE,))]
    for st in ens_base.predictions:
        for mname in ens_base.predictions[st].metrics:
            np.testing.assert_array_equal(np.asarray(ens_fast.predictions[st].metrics[mname]), np.asarray(ens_base.predictions[st].metrics[mname]))


def test_early_exit_identity_hash_eligibility_and_ledger_lock():
    s_default = _vhh_settings()
    h0 = hash_values(design_setting_values(s_default))
    for mode in ("off", "shadow", "safe", "balanced"):
        assert hash_values(design_setting_values(_vhh_settings(early_exit=mode))) == h0
    assert _resolve_ee(load_settings({"core": "benchmark", "modality": "VHH", "targets": [{"name": "p", "target_path": "d.pdb", "chains": "A"}]})) == (None, "off")
    assert _resolve_ee(_vhh_settings(desperation=True, hard_target=True, early_exit="balanced"), desperation_rung=1)[0] is not None
    assert _resolve_ee(_vhh_settings(desperation=True, early_exit="balanced"), desperation_rung=2)[0] is None
    assert _resolve_ee(_vhh_settings(autotune=True), active_autotune=True)[0] is None
    for mod in ("VHH", "scFv", "Fab", "ARP", "binder", "peptide", "cyclic_peptide"):
        sm = load_settings({"modality": mod, "targets": [{"name": "t", "target_path": "x.pdb", "chains": "A"}], "early_exit": "safe"})
        assert _resolve_ee(sm)[0] is not None and detect_modality_family(sm)
    for mod in ("large_binder", "fold_switch", "homo_oligomer", "induced_fit", "multidomain"):
        sm = load_settings({"modality": mod, "targets": [{"name": "t", "target_path": "x.pdb", "chains": "A"}], "early_exit": "balanced"})
        assert _resolve_ee(sm)[0] is None

    # Binder safe pLDDT-guarded boundary gates & shadow failure precedence
    b_safe = _resolve_ee(load_settings({"modality": "binder", "targets": [{"name": "t", "target_path": "x.pdb", "chains": "A"}], "early_exit": "safe"}))[0]
    assert b_safe.evaluate_screen_gate({"i_pTM": 0.15, "pLDDT": 0.65}) is not None
    assert b_safe.evaluate_screen_gate({"i_pTM": 0.10, "pLDDT": 0.77}) is None
    assert b_safe.evaluate_screen_gate({"i_pTM": 0.10, "pLDDT": float("nan")}) is None
    b_bal = dict(resolve_early_exit_plan(load_settings({"modality": "binder", "targets": [{"name": "t", "target_path": "x.pdb", "chains": "A"}], "early_exit": "shadow"})).shadow_policies)["balanced"]
    assert evaluate_policy_shadow(b_bal, {}, {"i_pTM": 0.12, "pLDDT": 0.55}, None, stock_screen_passed=False, stock_refine_passed=False)["triggered"] is False
    assert evaluate_policy_shadow(b_bal, {}, {"i_pTM": 0.25, "pLDDT": 0.72}, {"i_pTM": 0.30, "pLDDT": 0.70}, stock_screen_passed=True, stock_refine_passed=True)["triggered"] is True

    # Frozen v1 ledger matches MODALITY_POLICIES
    data = json.loads((Path(__file__).resolve().parent.parent / "benchmarks" / "ledger" / "supplemental" / "early_exit_v1.json").read_text(encoding="utf-8"))
    assert data["policy_version"] == EARLY_EXIT_POLICY_VERSION and data["default_mode"] == DEFAULT_EARLY_EXIT_MODE
    for group in ("fixed_scaffolds", "peptides", "binder"):
        g = data["frozen_v1_policies"][group]
        for fam in g["families"]:
            for mode in ("safe", "balanced"):
                rt, spec = MODALITY_POLICIES[(fam, mode)], g[mode]
                assert list(rt.expected_all_rounds) == g["expected_all_rounds"]
                assert [list(x) for x in rt.screen_checkpoints] == spec.get("screen_checkpoints", [])
                assert rt.refine_max_sr_threshold == spec.get("refine_max_sr_threshold")
                assert rt.refine_max_sr_max_plddt == spec.get("refine_max_sr_max_plddt")


def test_gradient_stage_early_exit_async_sync_parity_and_fail_open(monkeypatch):
    class _FakeSched:
        def __init__(self, n):
            self.total_steps, self.completed_sequence_updates, self.merged_target_gradients = n, 0, False
        def is_complete(self, _p): return self.completed_sequence_updates >= self.total_steps
        def select_protein_states(self, s, _p): return s
        def should_update_sequence(self, _s, _p, _g): return True
        def record_sequence_update(self): self.completed_sequence_updates += 1

    class _FakeOpt:
        def __init__(self):
            self.sequence_update_count = self.optimizer_state = 0
        def sequence_parameters(self): return (0.5, 0.0, 1.0, 1.0)
        def update_sequence(self, states, _g):
            self.sequence_update_count += 1; self.optimizer_state += 1
            return {"complex": {"binder": states["complex"]["binder"] + 1}}

    class _FakeModel:
        def __init__(self, iptms, losses):
            self.iptms, self.losses, self.calls, self.key = iptms, losses, 0, jax.random.PRNGKey(0)
        def sequence_gradients(self, states, losses, **_kw):
            i = self.calls; self.calls += 1
            pred = type("_P", (), {"metrics": {"iptm": jnp.asarray(self.iptms[min(i, len(self.iptms) - 1)], jnp.float32)}, "materialize": lambda s: s})()
            return {"complex": pred}, {"binder": jnp.asarray(1.0)}, jnp.asarray(self.losses[min(i, len(self.losses) - 1)], jnp.float32)

    monkeypatch.setattr(traj_mod, "FixedTargetSchedule", _FakeSched)
    monkeypatch.setattr(traj_mod, "transfer_binder_sequences", lambda _s, u: u)
    monkeypatch.setattr(traj_mod, "losses_for_active_states", lambda l, _s: l)

    for fast_on, expected_calls in ((False, 20), (True, 21)):
        monkeypatch.setattr(accel, "fast_kernels_enabled", lambda v=fast_on: v)
        out_ee = {}
        m = _FakeModel([0.12] * 50, [1.0] * 50)
        run_gradient_design_stage({"complex": {"binder": 0}}, m, {}, _FakeOpt(), _FakeSched(50), early_exit_checkpoints=((20, 0.18), (32, 0.45)), early_exit_outcome=out_ee)
        assert out_ee.get("triggered") is True and out_ee["checkpoint"] == 20 and m.calls == expected_calls

    # Partial NaN fails open
    iptms_nan = [0.10] * 50; iptms_nan[4] = float("nan")
    out_nan = {}
    m_nan = _FakeModel(iptms_nan, [1.0] * 50)
    run_gradient_design_stage({"complex": {"binder": 0}}, m_nan, {}, _FakeOpt(), _FakeSched(50), early_exit_checkpoints=((20, 0.18), (32, 0.45)), early_exit_outcome=out_nan)
    assert not out_nan.get("triggered") and m_nan.calls == 50
