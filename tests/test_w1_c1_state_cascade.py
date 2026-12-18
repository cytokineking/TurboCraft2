# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
"""Unit tests for Wave 1 lane W1-C1: State-Cascaded Validation Early Exit."""
from __future__ import annotations

import csv
import functools
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bindcraft.MPNN_stage import (
    ValidationEnsemble,
    _evaluable_filters,
    ensemble_mean_predictions,
    per_model_design_scores,
    predict_validation_ensemble,
    redesign_and_validate_binders,
    write_refolded_candidate,
)
from bindcraft.af import accel
from bindcraft.filters import (
    DesignFilter,
    build_filters,
    design_sequence_report,
    design_stage_filters,
    evaluate_design_filters,
)
from bindcraft.protein import (
    ATOM_INDEX,
    BINDER_ALONE,
    Protein,
    ResidueFlags,
    StructurePrediction,
)
from bindcraft.settings import (
    BinderDesignSettings,
    BinderSettings,
    PreparedTargetState,
    TargetSettings,
)


def _make_chain(
    length: int,
    origin: tuple[float, float, float],
    *,
    flags: int,
    aa_idx: int = 0,
    spacing: float = 3.8,
) -> Protein:
    """Create a well-formed synthetic chain with resolved N/CA/C/O/CB atoms and no self-clashes."""
    ox, oy, oz = origin
    atoms = np.zeros((length, len(ATOM_INDEX), 3), dtype=np.float32)
    mask = np.zeros((length, len(ATOM_INDEX)), dtype=bool)
    for i in range(length):
        cx = ox + i * spacing
        atoms[i, ATOM_INDEX["N"]] = [cx - 1.2, oy, oz]
        atoms[i, ATOM_INDEX["CA"]] = [cx, oy, oz]
        atoms[i, ATOM_INDEX["C"]] = [cx + 1.2, oy, oz]
        atoms[i, ATOM_INDEX["O"]] = [cx + 1.2, oy + 1.2, oz]
        atoms[i, ATOM_INDEX["CB"]] = [cx, oy - 1.5, oz]
        for atom_name in ("N", "CA", "C", "O", "CB"):
            mask[i, ATOM_INDEX[atom_name]] = True
    seq = np.zeros((length, 20), dtype=np.float16)
    seq[:, aa_idx % 20] = 1.0
    return Protein(
        sequence=jnp.asarray(seq),
        atoms=jnp.asarray(atoms, dtype=jnp.float16),
        atom_mask=jnp.asarray(mask),
        flags=jnp.full((length,), flags, dtype=jnp.uint8),
        residue_index=jnp.arange(length, dtype=jnp.int32),
    )


def _make_complex_metrics(
    protein_complex: dict[str, Protein],
    *,
    plddt: float,
    ptm: float = 0.80,
    iptm: float = 0.85,
    pae: float = 4.0,
) -> dict[str, jnp.ndarray]:
    n_total = sum(len(chain) for chain in protein_complex.values())
    return {
        "plddt": jnp.full((n_total,), plddt, dtype=jnp.float32),
        "ptm": jnp.asarray(ptm, dtype=jnp.float32),
        "iptm": jnp.asarray(iptm, dtype=jnp.float32),
        "pae": jnp.full((n_total, n_total), pae, dtype=jnp.float32),
    }


def _make_single_target_fixture(
    target_name: str = "pdl1",
    *,
    include_binder_rmsd: bool = True,
) -> tuple[BinderDesignSettings, dict[str, dict[str, Protein]], dict[str, DesignFilter]]:
    binder = _make_chain(10, (0.0, 0.0, 0.0), flags=int(ResidueFlags.DESIGN), aa_idx=0)
    # Place target 3.2 A away in Y so CA-CA distance is >2.5 A (0 backbone clashes)
    # and heavy-atom distances are <= 4.0 A (all 10 binder residues in contact).
    target = _make_chain(12, (0.0, 3.2, 0.0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), aa_idx=4)
    protein_states = {
        target_name: {"binder": binder, f"target_{target_name}": target},
        BINDER_ALONE: {"binder": binder},
    }
    filter_cfg = {
        "Unbound_Binder_pLDDT": {"threshold": 0.8, "higher": True},
        "pTM": {"threshold": 0.55, "higher": True},
        "i_pTM": {"threshold": 0.7, "higher": True},
        "i_pAE": {"threshold": 0.35, "higher": False},
        "Backbone_Clashes": {"threshold": 0, "higher": False},
        "Interface_Residues": {"threshold": 7, "higher": True},
    }
    if include_binder_rmsd:
        filter_cfg["Binder_RMSD"] = {"threshold": 3.5, "higher": False}
    settings = {
        "min_iptm_final": 0.7,
        "min_plddt_final": 0.7,
        "sequence_candidates": 1,
        "kept_sequences": 1,
        "enough_passing_sequences": 1,
        "save_failed_refolds": True,
        "save_binder_monomers": True,
        "losses": {"plddt_loss": {"params": {"prediction_state": "complex", "chain": "binder"}}},
        "filters": filter_cfg,
    }
    built_filters = build_filters(filter_cfg, binder_chain="binder")
    design_settings = BinderDesignSettings(
        targets=[TargetSettings(target_name, None, "A")],
        binder=BinderSettings(lengths=(10, 10)),
        settings=settings,
        filters=built_filters,
        prepared_states=(
            PreparedTargetState(
                name=target_name,
                source_target=target_name,
                path=None,
                objective="target",
                weight=1.0,
                target_chain=f"target_{target_name}",
            ),
        ),
        binder_chains=("binder",),
        designed_binder_chain="binder",
    )
    stage_filters = design_stage_filters(
        design_settings,
        protein_states,
        "final",
        campaign_filters=design_settings.filters,
    )
    return design_settings, protein_states, stage_filters


class _RecordingPredictor:
    """Mock ProteinPredictor recording every (model, tuple(state_names)) call."""

    def __init__(self, spec_by_model_and_state: dict[tuple[str, str], dict]):
        self.spec = spec_by_model_and_state
        self.calls: list[tuple[str | None, tuple[str, ...]]] = []

    def predict(self, protein_states, model: str | None = None):
        self.calls.append((model, tuple(protein_states.keys())))
        out = {}
        for state_name, protein_complex in protein_states.items():
            cfg = self.spec[(model, state_name)]
            pred_complex = cfg.get("protein_complex", protein_complex)
            metrics = _make_complex_metrics(
                pred_complex,
                plddt=cfg.get("plddt", 0.90),
                ptm=cfg.get("ptm", 0.80),
                iptm=cfg.get("iptm", 0.85),
                pae=cfg.get("pae", 4.0),
            )
            out[state_name] = StructurePrediction(protein_complex=pred_complex, metrics=metrics)
        return out


class _FixedMPNN:
    """Mock MPNN predictor returning deterministic distinct binder sequences."""

    def __init__(self, sequences_aa: list[int] | None = None):
        self._aa_choices = sequences_aa or [1, 2, 3]
        self._idx = 0

    def predict_candidates(self, protein_states, model=None, candidate_count=1):
        results = []
        for _ in range(candidate_count):
            aa = self._aa_choices[self._idx % len(self._aa_choices)]
            self._idx += 1
            pred = {}
            for state_name, comp in protein_states.items():
                updated = dict(comp)
                binder = comp["binder"]
                seq = jax.nn.one_hot(jnp.full((len(binder),), aa, dtype=jnp.int32), 20, dtype=jnp.float16)
                updated["binder"] = binder.replace(sequence=seq)
                pred[state_name] = StructurePrediction(protein_complex=updated, metrics={})
            results.append(pred)
        return results

    def predict_tied_candidates(self, protein_states, candidate_count=1):
        return self.predict_candidates(protein_states, candidate_count=candidate_count)


def _assert_ensembles_bitwise_equal(lhs: ValidationEnsemble, rhs: ValidationEnsemble) -> None:
    assert lhs.failed_confidence == rhs.failed_confidence
    assert list(lhs.predictions.keys()) == list(rhs.predictions.keys())
    for state in lhs.predictions:
        assert list(lhs.predictions[state].protein_complex.keys()) == list(rhs.predictions[state].protein_complex.keys())
        for chain in lhs.predictions[state].protein_complex:
            np.testing.assert_array_equal(
                np.asarray(lhs.predictions[state].protein_complex[chain].atoms),
                np.asarray(rhs.predictions[state].protein_complex[chain].atoms),
            )
            np.testing.assert_array_equal(
                np.asarray(lhs.predictions[state].protein_complex[chain].sequence),
                np.asarray(rhs.predictions[state].protein_complex[chain].sequence),
            )
        assert set(lhs.predictions[state].metrics.keys()) == set(rhs.predictions[state].metrics.keys())
        for mname in lhs.predictions[state].metrics:
            np.testing.assert_array_equal(
                np.asarray(lhs.predictions[state].metrics[mname]),
                np.asarray(rhs.predictions[state].metrics[mname]),
            )
    assert list(lhs.model_predictions.keys()) == list(rhs.model_predictions.keys())
    for model_name in lhs.model_predictions:
        assert list(lhs.model_predictions[model_name].keys()) == list(rhs.model_predictions[model_name].keys())
        for state in lhs.model_predictions[model_name]:
            for mname in lhs.model_predictions[model_name][state].metrics:
                np.testing.assert_array_equal(
                    np.asarray(lhs.model_predictions[model_name][state].metrics[mname]),
                    np.asarray(rhs.model_predictions[model_name][state].metrics[mname]),
                )


def test_evaluable_filters_state_attribution_and_reference_state():
    """_evaluable_filters respects required_states, reference_state (Binder_RMSD/Induced_Fit), Target_pLDDT, and opaque filters."""
    _, protein_states, stage_filters = _make_single_target_fixture("pdl1", include_binder_rmsd=True)
    # Add Induced_Fit_* and Target_pLDDT and an opaque lambda filter
    extra_built = build_filters(
        {
            "Induced_Fit_RMSD": {"threshold": 1.0, "higher": True},
            "Induced_Fit_Interface_RMSD": {"threshold": 2.0, "higher": True},
            "Induced_Fit_TM": {"threshold": 0.85, "higher": False},
            "Target_pLDDT": {"threshold": 0.7, "higher": True},
        },
        binder_chain="binder",
    )
    all_filters = {
        **stage_filters,
        **extra_built,
        "Opaque_Custom": DesignFilter(lambda s, p: float(p[BINDER_ALONE].metrics["ptm"]), 0.5, True, frozenset()),
        "Opaque_With_Req_No_Deps": DesignFilter(lambda s, p: float(p[BINDER_ALONE].metrics["ptm"]), 0.5, True, frozenset({"pdl1"})),
    }

    on_primary = _evaluable_filters(all_filters, {"pdl1"}, protein_states)
    assert {"i_pTM", "pLDDT", "pTM", "i_pAE", "Backbone_Clashes", "Interface_Residues", "Target_pLDDT"} <= set(on_primary)
    # Filters depending on BINDER_ALONE (either via prediction_state or reference_state) or opaque lambdas MUST be excluded!
    assert "Unbound_Binder_pLDDT" not in on_primary
    assert "Binder_RMSD" not in on_primary
    assert "Induced_Fit_RMSD" not in on_primary
    assert "Induced_Fit_Interface_RMSD" not in on_primary
    assert "Induced_Fit_TM" not in on_primary
    assert "Opaque_Custom" not in on_primary
    assert "Opaque_With_Req_No_Deps" not in on_primary

    # Even without passing all_states, 2-arg call excludes BINDER_ALONE & reference_state filters safely
    on_primary_2arg = _evaluable_filters(all_filters, {"pdl1"})
    assert "Unbound_Binder_pLDDT" not in on_primary_2arg
    assert "Binder_RMSD" not in on_primary_2arg
    assert "Induced_Fit_RMSD" not in on_primary_2arg
    assert "Opaque_Custom" not in on_primary_2arg
    assert "Opaque_With_Req_No_Deps" not in on_primary_2arg
    assert "i_pTM" in on_primary_2arg
    assert "Target_pLDDT" in on_primary_2arg

    # Once both states are present, every filter (including Binder_RMSD, Induced_Fit_*, and Opaque_Custom) is evaluable
    on_all = _evaluable_filters(all_filters, {"pdl1", BINDER_ALONE}, protein_states)
    assert set(on_all) == set(all_filters)

    # Astra P2 #6: Manually constructed unattributed filter stays conservative through design_stage_filters,
    # and reads_unbound_binder tolerates unregistered custom filter names.
    from bindcraft.filters import reads_unbound_binder
    ds, _, _ = _make_single_target_fixture("pdl1", include_binder_rmsd=False)
    custom_manual = {"Custom_Multi": DesignFilter(lambda s, p, prediction_state="complex": float(p[BINDER_ALONE].metrics["plddt"].mean()), 0.5, True, frozenset())}
    assert reads_unbound_binder("Custom_Multi", custom_manual["Custom_Multi"]) is False
    staged_custom = design_stage_filters(ds, protein_states, "final", campaign_filters=custom_manual)
    assert "Custom_Multi" not in _evaluable_filters(staged_custom, {"pdl1"}, protein_states)
    assert "Custom_Multi" in _evaluable_filters(staged_custom, {"pdl1", BINDER_ALONE}, protein_states)


def test_1_primary_fails_confidence_skips_binder_alone_and_model2(tmp_path):
    """Test 1: Primary fails confidence_filters on model_1 -> BINDER_ALONE & model_2 never predicted; downstream has 0 KeyError."""
    design_settings, protein_states, stage_filters = _make_single_target_fixture("pdl1")
    models = ("model_1_ptm", "model_2_ptm")
    predictor = _RecordingPredictor(
        {
            ("model_1_ptm", "pdl1"): {"plddt": 0.90, "ptm": 0.80, "iptm": 0.45, "pae": 4.0},
            ("model_1_ptm", BINDER_ALONE): {"plddt": 0.92},
            ("model_2_ptm", "pdl1"): {"plddt": 0.90, "ptm": 0.80, "iptm": 0.85, "pae": 4.0},
            ("model_2_ptm", BINDER_ALONE): {"plddt": 0.92},
        }
    )

    with accel.fast_kernels_context(True):
        ensemble = predict_validation_ensemble(predictor, protein_states, models, stage_filters)

    # Strictly one prediction call: primary on model_1 only!
    assert predictor.calls == [("model_1_ptm", ("pdl1",))]
    assert ensemble.failed_confidence == ["i_pTM"]
    assert list(ensemble.predictions.keys()) == ["pdl1"]
    assert BINDER_ALONE not in ensemble.predictions
    assert list(ensemble.model_predictions.keys()) == ["model_1_ptm"]

    # Direct downstream calls succeed without KeyError
    mean_preds = ensemble_mean_predictions(protein_states, ensemble.model_predictions)
    assert list(mean_preds.keys()) == ["pdl1"]
    eval_filters = _evaluable_filters(stage_filters, set(mean_preds), protein_states)
    eval_states = {k: v for k, v in protein_states.items() if k in mean_preds}
    filter_res, metrics = evaluate_design_filters(eval_filters, eval_states, mean_preds)
    assert filter_res == ["i_pTM"]
    assert metrics["i_pTM"] == pytest.approx(0.45)
    assert "Unbound_Binder_pLDDT" not in metrics
    assert "Binder_RMSD" not in metrics
    seq_rep = design_sequence_report(mean_preds, prediction_state="pdl1", binder="binder", target="target_pdl1")
    assert len(seq_rep["Binder_Sequence"]) == 10
    per_model = per_model_design_scores(stage_filters, protein_states, ensemble.model_predictions, "pdl1", "binder", "target_pdl1")
    assert "model_1_ptm" in per_model and per_model["model_1_ptm"]["i_pTM"] == pytest.approx(0.45)
    written = write_refolded_candidate(
        str(tmp_path / "refold"),
        "cand1",
        mean_preds,
        "pdl1",
        ensemble.failed_confidence,
        design_settings.settings,
        design_settings=design_settings,
        protein_states=protein_states,
    )
    assert written is not None and Path(written).exists()
    assert not (tmp_path / "refold" / "BinderMonomer" / "cand1_monomer.cif").exists()

    # Full redesign_and_validate_binders pipeline with candidates_csv & project_folder succeeds with 0 KeyError
    predictor2 = _RecordingPredictor(predictor.spec)
    csv_path = str(tmp_path / "candidates.csv")
    project_folder = str(tmp_path / "proj")
    with accel.fast_kernels_context(True):
        kept = redesign_and_validate_binders(
            protein_states["pdl1"],
            predictor2,
            _FixedMPNN(),
            design_settings,
            models,
            binder="binder",
            target="target_pdl1",
            prediction_state="pdl1",
            target_states={"pdl1": protein_states["pdl1"]},
            predicted_states={"pdl1": protein_states["pdl1"]},
            candidates_csv=csv_path,
            project_folder=project_folder,
        )
    assert kept == []
    assert predictor2.calls == [("model_1_ptm", ("pdl1",))]
    with open(csv_path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["outcome"] == "rejected"
    assert rows[0]["failed_filters"] == "i_pTM"
    assert "not measured" not in rows[0]["failed_filters"]


def test_2_primary_fails_checks_out_of_reach_skips_binder_alone_and_model2(tmp_path):
    """Test 2: Primary passes confidence_filters on model_1 but fails checks_out_of_reach -> BINDER_ALONE & model_2 skipped."""
    design_settings, protein_states, stage_filters = _make_single_target_fixture("pdl1")
    models = ("model_1_ptm", "model_2_ptm")
    # i_pAE normalizes PAE by 31.0 (pae/31.0). Setting pae=24.8 -> i_pAE = 0.80.
    # Best reachable over 2 models with model_2 pae=0 is (0.80 + 0.0) / 2 = 0.40 > 0.35 (out of reach!),
    # while all confidence filters (pLDDT=0.90, pTM=0.80, i_pTM=0.85) pass!
    predictor = _RecordingPredictor(
        {
            ("model_1_ptm", "pdl1"): {"plddt": 0.90, "ptm": 0.80, "iptm": 0.85, "pae": 24.8},
            ("model_1_ptm", BINDER_ALONE): {"plddt": 0.92},
            ("model_2_ptm", "pdl1"): {"plddt": 0.90, "ptm": 0.80, "iptm": 0.85, "pae": 2.0},
            ("model_2_ptm", BINDER_ALONE): {"plddt": 0.92},
        }
    )

    with accel.fast_kernels_context(True):
        ensemble = predict_validation_ensemble(predictor, protein_states, models, stage_filters)

    assert predictor.calls == [("model_1_ptm", ("pdl1",))]
    assert ensemble.failed_confidence == []
    assert list(ensemble.predictions.keys()) == ["pdl1"]
    assert BINDER_ALONE not in ensemble.predictions

    # Verify full redesign_and_validate_binders rejects cleanly on i_pAE without bogus not-measured errors
    predictor_full = _RecordingPredictor(predictor.spec)
    csv_path = str(tmp_path / "candidates_oor.csv")
    with accel.fast_kernels_context(True):
        kept = redesign_and_validate_binders(
            protein_states["pdl1"],
            predictor_full,
            _FixedMPNN(),
            design_settings,
            models,
            binder="binder",
            target="target_pdl1",
            prediction_state="pdl1",
            target_states={"pdl1": protein_states["pdl1"]},
            predicted_states={"pdl1": protein_states["pdl1"]},
            candidates_csv=csv_path,
        )
    assert kept == []
    assert predictor_full.calls == [("model_1_ptm", ("pdl1",))]
    with open(csv_path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["outcome"] == "rejected"
    assert rows[0]["failed_filters"] == "i_pAE"

    # Also test 3-model mixed-state early exit: model_1 passes & folds BINDER_ALONE,
    # model_2 pushes i_pAE out of reach -> skips BINDER_ALONE on model_2 and skips model_3 entirely!
    models_3 = ("model_1_ptm", "model_2_ptm", "model_3_ptm")
    # pae=18.6 -> i_pAE = 0.60. After model_1: best=(0.60+0+0)/3=0.20 <= 0.35 (reachable!).
    # After model_2: best=(0.60+0.60+0)/3=0.40 > 0.35 (out of reach!).
    predictor_3 = _RecordingPredictor(
        {
            ("model_1_ptm", "pdl1"): {"plddt": 0.90, "ptm": 0.80, "iptm": 0.85, "pae": 18.6},
            ("model_1_ptm", BINDER_ALONE): {"plddt": 0.92},
            ("model_2_ptm", "pdl1"): {"plddt": 0.90, "ptm": 0.80, "iptm": 0.85, "pae": 18.6},
            ("model_2_ptm", BINDER_ALONE): {"plddt": 0.92},
            ("model_3_ptm", "pdl1"): {"plddt": 0.90, "ptm": 0.80, "iptm": 0.85, "pae": 1.0},
            ("model_3_ptm", BINDER_ALONE): {"plddt": 0.92},
        }
    )
    with accel.fast_kernels_context(True):
        ens_3 = predict_validation_ensemble(predictor_3, protein_states, models_3, stage_filters)
    assert predictor_3.calls == [
        ("model_1_ptm", ("pdl1",)),
        ("model_1_ptm", (BINDER_ALONE,)),
        ("model_2_ptm", ("pdl1",)),
    ]
    assert set(ens_3.predictions.keys()) == {"pdl1", BINDER_ALONE}
    res_3, metrics_3 = evaluate_design_filters(stage_filters, protein_states, ens_3.predictions)
    assert res_3 == ["i_pAE"]
    assert metrics_3["i_pAE"] == pytest.approx(0.60, abs=1e-5)


def test_3_passing_candidate_bitwise_identical_to_baseline(tmp_path):
    """Test 3: Passing candidate folds ALL states across ALL models, bitwise-identical to BC2_FAST_KERNELS=0 baseline."""
    binder = _make_chain(10, (0.0, 0.0, 0.0), flags=int(ResidueFlags.DESIGN), aa_idx=0)
    target_a = _make_chain(12, (0.0, 3.2, 0.0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), aa_idx=4)
    target_b = _make_chain(11, (0.0, 3.3, 0.0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), aa_idx=7)
    protein_states = {
        "target_a": {"binder": binder, "target_target_a": target_a},
        "target_b": {"binder": binder, "target_target_b": target_b},
        BINDER_ALONE: {"binder": binder},
    }
    filter_cfg = {
        "Unbound_Binder_pLDDT": {"threshold": 0.8, "higher": True},
        "pTM": {"threshold": 0.55, "higher": True},
        "i_pTM": {"threshold": 0.7, "higher": True},
        "i_pAE": {"threshold": 0.35, "higher": False},
        "Backbone_Clashes": {"threshold": 0, "higher": False},
        "Interface_Residues": {"threshold": 7, "higher": True},
        "Binder_RMSD": {"threshold": 3.5, "higher": False},
    }
    settings = {
        "min_iptm_final": 0.7,
        "min_plddt_final": 0.7,
        "sequence_candidates": 1,
        "kept_sequences": 1,
        "enough_passing_sequences": 1,
        "save_failed_refolds": True,
        "save_binder_monomers": True,
        "losses": {"plddt_loss": {"params": {"prediction_state": "complex", "chain": "binder"}}},
        "filters": filter_cfg,
    }
    design_settings = BinderDesignSettings(
        targets=[TargetSettings("target_a", None, "A"), TargetSettings("target_b", None, "A")],
        binder=BinderSettings(lengths=(10, 10)),
        settings=settings,
        filters=build_filters(filter_cfg, binder_chain="binder"),
        prepared_states=(
            PreparedTargetState("target_a", "target_a", None, "target", 1.0, "target_target_a"),
            PreparedTargetState("target_b", "target_b", None, "target", 1.0, "target_target_b"),
        ),
        binder_chains=("binder",),
        designed_binder_chain="binder",
    )
    stage_filters = design_stage_filters(design_settings, protein_states, "final", campaign_filters=design_settings.filters)
    models = ("model_1_ptm", "model_2_ptm")
    spec = {
        ("model_1_ptm", "target_a"): {"plddt": 0.91, "ptm": 0.82, "iptm": 0.86, "pae": 3.5},
        ("model_1_ptm", "target_b"): {"plddt": 0.88, "ptm": 0.79, "iptm": 0.81, "pae": 4.2},
        ("model_1_ptm", BINDER_ALONE): {"plddt": 0.93},
        ("model_2_ptm", "target_a"): {"plddt": 0.89, "ptm": 0.80, "iptm": 0.84, "pae": 4.5},
        ("model_2_ptm", "target_b"): {"plddt": 0.87, "ptm": 0.77, "iptm": 0.79, "pae": 5.0},
        ("model_2_ptm", BINDER_ALONE): {"plddt": 0.91},
    }

    pred_legacy = _RecordingPredictor(spec)
    pred_fast = _RecordingPredictor(spec)
    with accel.fast_kernels_context(False):
        ens_legacy = predict_validation_ensemble(pred_legacy, protein_states, models, stage_filters)
    with accel.fast_kernels_context(True):
        ens_fast = predict_validation_ensemble(pred_fast, protein_states, models, stage_filters)

    assert pred_legacy.calls == [
        ("model_1_ptm", ("target_a", "target_b", BINDER_ALONE)),
        ("model_2_ptm", ("target_a", "target_b", BINDER_ALONE)),
    ]
    assert pred_fast.calls == [
        ("model_1_ptm", ("target_a",)),
        ("model_1_ptm", ("target_b", BINDER_ALONE)),
        ("model_2_ptm", ("target_a",)),
        ("model_2_ptm", ("target_b", BINDER_ALONE)),
    ]
    _assert_ensembles_bitwise_equal(ens_fast, ens_legacy)

    # Full redesign_and_validate_binders accepted outcome parity
    r_pred_legacy = _RecordingPredictor(spec)
    r_pred_fast = _RecordingPredictor(spec)
    target_only = {"target_a": protein_states["target_a"], "target_b": protein_states["target_b"]}
    with accel.fast_kernels_context(False):
        kept_legacy = redesign_and_validate_binders(
            protein_states["target_a"],
            r_pred_legacy,
            _FixedMPNN([3]),
            design_settings,
            models,
            binder="binder",
            target="target_target_a",
            prediction_state="target_a",
            target_states=target_only,
            predicted_states=target_only,
            candidates_csv=str(tmp_path / "legacy.csv"),
            project_folder=str(tmp_path / "proj_legacy"),
        )
    with accel.fast_kernels_context(True):
        kept_fast = redesign_and_validate_binders(
            protein_states["target_a"],
            r_pred_fast,
            _FixedMPNN([3]),
            design_settings,
            models,
            binder="binder",
            target="target_target_a",
            prediction_state="target_a",
            target_states=target_only,
            predicted_states=target_only,
            candidates_csv=str(tmp_path / "fast.csv"),
            project_folder=str(tmp_path / "proj_fast"),
        )
    assert len(kept_legacy) == len(kept_fast) == 1
    assert kept_fast[0].candidate_number == kept_legacy[0].candidate_number == 1
    assert kept_fast[0].metrics == kept_legacy[0].metrics
    assert kept_fast[0].model_metrics == kept_legacy[0].model_metrics


def test_4_multitarget_detarget_and_binder_alone_ordering_and_attribution(tmp_path):
    """Test 4: Multi-target + detarget + BINDER_ALONE non-standard ordering & filter attribution work without KeyError."""
    binder = _make_chain(10, (0.0, 0.0, 0.0), flags=int(ResidueFlags.DESIGN), aa_idx=0)
    t1 = _make_chain(12, (0.0, 3.2, 0.0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), aa_idx=4)
    t2 = _make_chain(12, (0.0, 3.3, 0.0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), aa_idx=5)
    # Detarget placed far away (20 A) -> 0 interface residues
    dt = _make_chain(12, (0.0, 20.0, 0.0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), aa_idx=6)

    # Deliberately put BINDER_ALONE and detarget BEFORE the positive targets!
    protein_states = {
        BINDER_ALONE: {"binder": binder},
        "off_target": {"binder": binder, "target_off_target": dt},
        "on_target_1": {"binder": binder, "target_on_target_1": t1},
        "on_target_2": {"binder": binder, "target_on_target_2": t2},
    }
    filter_cfg = {
        "Unbound_Binder_pLDDT": {"threshold": 0.8, "higher": True},
        "pTM": {"threshold": 0.55, "higher": True},
        "i_pTM": {"threshold": 0.7, "higher": True},
        "i_pAE": {"threshold": 0.35, "higher": False},
        "Interface_Residues": {"threshold": 7, "higher": True},
        "Interface_Residues_detarget": {"threshold": 2, "higher": False},
        "Binder_RMSD": {"threshold": 3.5, "higher": False},
    }
    settings = {
        "min_iptm_final": 0.7,
        "min_plddt_final": 0.7,
        "max_detarget_iptm_final": 0.3,
        "sequence_candidates": 1,
        "kept_sequences": 1,
        "enough_passing_sequences": 1,
        "save_failed_refolds": True,
        "save_binder_monomers": True,
        "losses": {"plddt_loss": {"params": {"prediction_state": "complex", "chain": "binder"}}},
        "filters": filter_cfg,
    }
    design_settings = BinderDesignSettings(
        targets=[
            TargetSettings("off_target", None, "A", weight=-1.0),
            TargetSettings("on_target_1", None, "A", weight=1.0),
            TargetSettings("on_target_2", None, "A", weight=1.0),
        ],
        binder=BinderSettings(lengths=(10, 10)),
        settings=settings,
        filters=build_filters(filter_cfg, binder_chain="binder"),
        prepared_states=(
            PreparedTargetState("off_target", "off_target", None, "detarget", -1.0, "target_off_target"),
            PreparedTargetState("on_target_1", "on_target_1", None, "target", 1.0, "target_on_target_1"),
            PreparedTargetState("on_target_2", "on_target_2", None, "target", 1.0, "target_on_target_2"),
        ),
        binder_chains=("binder",),
        designed_binder_chain="binder",
    )
    stage_filters = design_stage_filters(design_settings, protein_states, "final", campaign_filters=design_settings.filters)
    models = ("model_1_ptm", "model_2_ptm")

    # 4a: Primary positive target ('on_target_1') fails confidence -> must be chosen FIRST over BINDER_ALONE & off_target!
    spec_primary_fail = {
        ("model_1_ptm", "on_target_1"): {"plddt": 0.90, "ptm": 0.80, "iptm": 0.40, "pae": 4.0},
        ("model_1_ptm", "on_target_2"): {"plddt": 0.90, "ptm": 0.80, "iptm": 0.85, "pae": 4.0},
        ("model_1_ptm", "off_target"): {"plddt": 0.90, "ptm": 0.80, "iptm": 0.15, "pae": 25.0},
        ("model_1_ptm", BINDER_ALONE): {"plddt": 0.92},
        ("model_2_ptm", "on_target_1"): {"plddt": 0.90, "ptm": 0.80, "iptm": 0.85, "pae": 4.0},
        ("model_2_ptm", "on_target_2"): {"plddt": 0.90, "ptm": 0.80, "iptm": 0.85, "pae": 4.0},
        ("model_2_ptm", "off_target"): {"plddt": 0.90, "ptm": 0.80, "iptm": 0.15, "pae": 25.0},
        ("model_2_ptm", BINDER_ALONE): {"plddt": 0.92},
    }
    pred_4a = _RecordingPredictor(spec_primary_fail)
    with accel.fast_kernels_context(True):
        ens_4a = predict_validation_ensemble(pred_4a, protein_states, models, stage_filters)
    assert pred_4a.calls == [("model_1_ptm", ("on_target_1",))]
    assert ens_4a.failed_confidence == ["i_pTM.on_target_1"]
    assert list(ens_4a.predictions.keys()) == ["on_target_1"]

    # Full pipeline with detarget + multitarget + candidates_csv (target_ordered_row) + refold files -> 0 KeyError
    pred_4a_full = _RecordingPredictor(spec_primary_fail)
    csv_4a = str(tmp_path / "mt_fail.csv")
    with accel.fast_kernels_context(True):
        kept_4a = redesign_and_validate_binders(
            protein_states["on_target_1"],
            pred_4a_full,
            _FixedMPNN(),
            design_settings,
            models,
            binder="binder",
            target="target_on_target_1",
            prediction_state="on_target_1",
            target_states={k: v for k, v in protein_states.items() if k != BINDER_ALONE},
            predicted_states={"on_target_1": protein_states["on_target_1"], "on_target_2": protein_states["on_target_2"]},
            candidates_csv=csv_4a,
            project_folder=str(tmp_path / "proj_4a"),
        )
    assert kept_4a == []
    assert pred_4a_full.calls == [("model_1_ptm", ("on_target_1",))]
    with open(csv_4a, newline="") as fh:
        rows_4a = list(csv.DictReader(fh))
    assert len(rows_4a) == 1
    assert rows_4a[0]["outcome"] == "rejected"
    assert rows_4a[0]["failed_filters"] == "i_pTM.on_target_1"

    # 4b: Primary passes, remaining states run in exact preserved relative order, detarget fails i_pTM.off_target!
    spec_detarget_fail = dict(spec_primary_fail)
    spec_detarget_fail[("model_1_ptm", "on_target_1")] = {"plddt": 0.90, "ptm": 0.80, "iptm": 0.86, "pae": 4.0}
    spec_detarget_fail[("model_1_ptm", "off_target")] = {"plddt": 0.90, "ptm": 0.80, "iptm": 0.65, "pae": 10.0}
    pred_4b = _RecordingPredictor(spec_detarget_fail)
    with accel.fast_kernels_context(True):
        ens_4b = predict_validation_ensemble(pred_4b, protein_states, models, stage_filters)
    assert pred_4b.calls == [
        ("model_1_ptm", ("on_target_1",)),
        ("model_1_ptm", (BINDER_ALONE, "off_target", "on_target_2")),
    ]
    assert ens_4b.failed_confidence == ["i_pTM.off_target"]
    # Merged state order matches original protein_states order!
    assert list(ens_4b.model_predictions["model_1_ptm"].keys()) == list(protein_states.keys())
    assert list(ens_4b.predictions.keys()) == list(protein_states.keys())

    # 4c: All states pass -> bitwise identical vs BC2_FAST_KERNELS=0
    spec_all_pass = dict(spec_detarget_fail)
    spec_all_pass[("model_1_ptm", "off_target")] = {"plddt": 0.90, "ptm": 0.80, "iptm": 0.12, "pae": 25.0}
    pred_4c_legacy = _RecordingPredictor(spec_all_pass)
    pred_4c_fast = _RecordingPredictor(spec_all_pass)
    with accel.fast_kernels_context(False):
        ens_4c_legacy = predict_validation_ensemble(pred_4c_legacy, protein_states, models, stage_filters)
    with accel.fast_kernels_context(True):
        ens_4c_fast = predict_validation_ensemble(pred_4c_fast, protein_states, models, stage_filters)
    _assert_ensembles_bitwise_equal(ens_4c_fast, ens_4c_legacy)


def test_5_fast_kernels_disabled_predicts_all_states_together(monkeypatch):
    """Test 5: BC2_FAST_KERNELS=0 disables state cascading and predicts all states in a single call (legacy parity)."""
    _, protein_states, stage_filters = _make_single_target_fixture("pdl1")
    models = ("model_1_ptm", "model_2_ptm")
    spec_fail_conf = {
        ("model_1_ptm", "pdl1"): {"plddt": 0.90, "ptm": 0.80, "iptm": 0.45, "pae": 4.0},
        ("model_1_ptm", BINDER_ALONE): {"plddt": 0.92},
        ("model_2_ptm", "pdl1"): {"plddt": 0.90, "ptm": 0.80, "iptm": 0.85, "pae": 4.0},
        ("model_2_ptm", BINDER_ALONE): {"plddt": 0.92},
    }
    spec_fail_oor = {
        ("model_1_ptm", "pdl1"): {"plddt": 0.90, "ptm": 0.80, "iptm": 0.85, "pae": 24.8},
        ("model_1_ptm", BINDER_ALONE): {"plddt": 0.92},
        ("model_2_ptm", "pdl1"): {"plddt": 0.90, "ptm": 0.80, "iptm": 0.85, "pae": 2.0},
        ("model_2_ptm", BINDER_ALONE): {"plddt": 0.92},
    }

    monkeypatch.setenv("BC2_FAST_KERNELS", "0")
    assert accel.fast_kernels_enabled() is False

    pred_conf = _RecordingPredictor(spec_fail_conf)
    ens_conf = predict_validation_ensemble(pred_conf, protein_states, models, stage_filters)
    assert pred_conf.calls == [("model_1_ptm", ("pdl1", BINDER_ALONE))]
    assert list(ens_conf.predictions.keys()) == ["pdl1", BINDER_ALONE]
    assert ens_conf.failed_confidence == ["i_pTM"]

    pred_oor = _RecordingPredictor(spec_fail_oor)
    ens_oor = predict_validation_ensemble(pred_oor, protein_states, models, stage_filters)
    assert pred_oor.calls == [("model_1_ptm", ("pdl1", BINDER_ALONE))]
    assert list(ens_oor.predictions.keys()) == ["pdl1", BINDER_ALONE]
    assert ens_oor.failed_confidence == []


def test_alphafold_predict_split_state_rng_and_output_invariance(monkeypatch):
    """Splitting AlphaFoldDesignModel.predict({s1, s2}, model=m) into two calls preserves RNG key and outputs bit-for-bit."""
    from bindcraft import af2

    def fake_runner(config, **kwargs):
        def apply(params, key, inputs):
            length = inputs["aatype"].shape[0]
            noise = jax.random.normal(key, (length, 37, 3), dtype=jnp.float32) * 0.1
            logits = jnp.broadcast_to(jnp.linspace(-1.0, 2.0, 50, dtype=jnp.float32), (length, 50))
            return {
                "structure_module": {
                    "final_atom_positions": inputs["all_atom_positions"] + noise,
                    "final_atom_mask": inputs["all_atom_mask"],
                },
                "predicted_lddt": {"logits": logits},
            }

        return SimpleNamespace(config=config, apply=apply)

    monkeypatch.setattr(af2.af_model, "RunModel", fake_runner)
    monkeypatch.setattr(af2.af_data, "get_model_haiku_params", lambda **kwargs: {})

    _, protein_states, _ = _make_single_target_fixture("pdl1")
    model_joint = af2.AlphaFoldDesignModel(
        "model_1_ptm",
        data_dir="fixture-only",
        key=jax.random.PRNGKey(77),
        num_recycle=0,
        dropout=False,
        length_bucket_size=16,
        attention_backend="chunked",
        subbatch_size=None,
        fast_kernels=True,
    )
    model_split = af2.AlphaFoldDesignModel(
        "model_1_ptm",
        data_dir="fixture-only",
        key=jax.random.PRNGKey(77),
        num_recycle=0,
        dropout=False,
        length_bucket_size=16,
        attention_backend="chunked",
        subbatch_size=None,
        fast_kernels=True,
    )

    key_before = np.asarray(model_joint.key).copy()
    joint_out = model_joint.predict(protein_states, model="model_1_ptm")
    split_out = {
        **model_split.predict({"pdl1": protein_states["pdl1"]}, model="model_1_ptm"),
        **model_split.predict({BINDER_ALONE: protein_states[BINDER_ALONE]}, model="model_1_ptm"),
    }

    np.testing.assert_array_equal(np.asarray(model_joint.key), key_before)
    np.testing.assert_array_equal(np.asarray(model_split.key), key_before)
    for state_name in protein_states:
        for chain_name in protein_states[state_name]:
            np.testing.assert_array_equal(
                np.asarray(split_out[state_name].protein_complex[chain_name].atoms),
                np.asarray(joint_out[state_name].protein_complex[chain_name].atoms),
            )
        for metric_name in joint_out[state_name].metrics:
            np.testing.assert_array_equal(
                np.asarray(split_out[state_name].metrics[metric_name]),
                np.asarray(joint_out[state_name].metrics[metric_name]),
            )


def test_c1_higher_is_better_ipae_does_not_false_reject(tmp_path):
    """State-cascade filter direction: i_pAE >= 0.5 (higher=True) with both models at 0.8 must keep 1 under cascade on and off."""
    design_settings, protein_states, _ = _make_single_target_fixture("pdl1", include_binder_rmsd=False)
    filter_cfg = dict(design_settings.settings["filters"])
    filter_cfg["i_pAE"] = {"threshold": 0.5, "higher": True}
    settings = {**design_settings.settings, "filters": filter_cfg}
    design_settings = BinderDesignSettings(
        targets=design_settings.targets,
        binder=design_settings.binder,
        settings=settings,
        filters=build_filters(filter_cfg, binder_chain="binder"),
        prepared_states=design_settings.prepared_states,
        binder_chains=design_settings.binder_chains,
        designed_binder_chain=design_settings.designed_binder_chain,
    )
    models = ("model_1_ptm", "model_2_ptm")
    # pae = 24.8 -> normalized i_pAE = 24.8 / 31.0 = 0.80 >= 0.50 on both models!
    spec = {
        ("model_1_ptm", "pdl1"): {"plddt": 0.90, "ptm": 0.80, "iptm": 0.85, "pae": 24.8},
        ("model_1_ptm", BINDER_ALONE): {"plddt": 0.92},
        ("model_2_ptm", "pdl1"): {"plddt": 0.90, "ptm": 0.80, "iptm": 0.85, "pae": 24.8},
        ("model_2_ptm", BINDER_ALONE): {"plddt": 0.92},
    }
    pred_off = _RecordingPredictor(spec)
    pred_on = _RecordingPredictor(spec)
    with accel.fast_kernels_context(False):
        kept_off = redesign_and_validate_binders(
            protein_states["pdl1"],
            pred_off,
            _FixedMPNN([1]),
            design_settings,
            models,
            binder="binder",
            target="target_pdl1",
            prediction_state="pdl1",
            target_states={"pdl1": protein_states["pdl1"]},
            predicted_states={"pdl1": protein_states["pdl1"]},
            candidates_csv=str(tmp_path / "ipae_off.csv"),
        )
    with accel.fast_kernels_context(True):
        kept_on = redesign_and_validate_binders(
            protein_states["pdl1"],
            pred_on,
            _FixedMPNN([1]),
            design_settings,
            models,
            binder="binder",
            target="target_pdl1",
            prediction_state="pdl1",
            target_states={"pdl1": protein_states["pdl1"]},
            predicted_states={"pdl1": protein_states["pdl1"]},
            candidates_csv=str(tmp_path / "ipae_on.csv"),
        )
    assert len(kept_off) == 1
    assert len(kept_on) == 1
    assert kept_on[0].metrics == kept_off[0].metrics
    assert kept_on[0].model_metrics == kept_off[0].model_metrics


def test_c1_partial_model_state_coverage_never_accepts_or_pollutes_csv(tmp_path):
    """Partial state coverage: Model 1 folds {pdl1, binder_alone}, model 2 exits on pdl1 -> decisive failure logged, monomer metric omitted, never accepted."""
    design_settings, protein_states, _ = _make_single_target_fixture("pdl1", include_binder_rmsd=True)
    models = ("model_1_ptm", "model_2_ptm")
    # Model 1 passes pdl1 (i_pAE=0.20) & binder_alone (plddt=0.92);
    # Model 2 has pdl1 i_pAE = 0.60 -> 2-model mean = 0.40 > 0.35 (out_of_reach on model 2 before folding binder_alone!).
    spec = {
        ("model_1_ptm", "pdl1"): {"plddt": 0.90, "ptm": 0.80, "iptm": 0.85, "pae": 6.2},
        ("model_1_ptm", BINDER_ALONE): {"plddt": 0.92},
        ("model_2_ptm", "pdl1"): {"plddt": 0.90, "ptm": 0.80, "iptm": 0.85, "pae": 18.6},
        ("model_2_ptm", BINDER_ALONE): {"plddt": 0.92},
    }
    pred = _RecordingPredictor(spec)
    csv_path = str(tmp_path / "partial_cov.csv")
    with accel.fast_kernels_context(True):
        kept = redesign_and_validate_binders(
            protein_states["pdl1"],
            pred,
            _FixedMPNN([2]),
            design_settings,
            models,
            binder="binder",
            target="target_pdl1",
            prediction_state="pdl1",
            target_states={"pdl1": protein_states["pdl1"]},
            predicted_states={"pdl1": protein_states["pdl1"]},
            candidates_csv=csv_path,
        )
    assert kept == []
    assert pred.calls == [
        ("model_1_ptm", ("pdl1",)),
        ("model_1_ptm", (BINDER_ALONE,)),
        ("model_2_ptm", ("pdl1",)),
    ]
    with open(csv_path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["outcome"] == "rejected"
    assert rows[0]["failed_filters"] == "i_pAE"
    # Monomer-dependent metrics only had 1-of-2 models and must NOT be emitted as 2-model means
    assert rows[0].get("Unbound_Binder_pLDDT", "") == ""
    assert rows[0].get("Binder_RMSD", "") == ""


def test_c1_per_target_readings_and_write_refolded_resolve_state(tmp_path):
    """Partial target CSV parsing and state resolution: per_target_readings preserves target name on partial ';' rows; write_refolded_candidate resolves 'complex'."""
    from bindcraft.campaign_output import TARGET_NAME_COLUMN, per_target_readings

    row = {TARGET_NAME_COLUMN: "on_target_1;on_target_2", "i_pTM": "0.4;"}
    assert per_target_readings(row, "i_pTM") == {"on_target_1": pytest.approx(0.4)}
    row_second = {TARGET_NAME_COLUMN: "on_target_1;on_target_2", "i_pTM": ";0.75"}
    assert per_target_readings(row_second, "i_pTM") == {"on_target_2": pytest.approx(0.75)}
    row_both = {TARGET_NAME_COLUMN: "on_target_1;on_target_2", "i_pTM": "0.4;0.8"}
    assert per_target_readings(row_both, "i_pTM") == {"on_target_1": pytest.approx(0.4), "on_target_2": pytest.approx(0.8)}

    design_settings, protein_states, _ = _make_single_target_fixture("target_a")
    preds = {
        "target_a": StructurePrediction(
            protein_complex=protein_states["target_a"],
            metrics=_make_complex_metrics(protein_states["target_a"], plddt=0.90),
        ),
    }
    # Passing default prediction_state="complex" when predictions only has "target_a" must resolve without KeyError
    written = write_refolded_candidate(
        str(tmp_path / "refold_resolved"),
        "cand_resolved",
        preds,
        "complex",
        [],
        design_settings.settings,
        design_settings=design_settings,
        protein_states={"target_a": protein_states["target_a"]},
    )
    assert written is not None and Path(written).exists()


def test_c1_mixed_pass_and_reject_replay_parity(tmp_path):
    """Replay mixed candidates (early reject, late reject, passing, passing) under cascade on/off -> identical accepted IDs, order, metrics."""
    design_settings, protein_states, _ = _make_single_target_fixture("pdl1", include_binder_rmsd=True)
    settings = {
        **design_settings.settings,
        "sequence_candidates": 4,
        "kept_sequences": 2,
        "enough_passing_sequences": 2,
    }
    design_settings = BinderDesignSettings(
        targets=design_settings.targets,
        binder=design_settings.binder,
        settings=settings,
        filters=design_settings.filters,
        prepared_states=design_settings.prepared_states,
        binder_chains=design_settings.binder_chains,
        designed_binder_chain=design_settings.designed_binder_chain,
    )
    models = ("model_1_ptm", "model_2_ptm")
    # Sequence-keyed mock: aa=1 fails conf immediately, aa=2 fails late on model 2 i_pAE, aa=3 passes (iptm 0.80), aa=4 passes (iptm 0.90)
    by_aa = {
        1: {("model_1_ptm", "pdl1"): {"iptm": 0.40, "pae": 4.0}, ("model_1_ptm", BINDER_ALONE): {"plddt": 0.90}, ("model_2_ptm", "pdl1"): {"iptm": 0.80, "pae": 4.0}, ("model_2_ptm", BINDER_ALONE): {"plddt": 0.90}},
        2: {("model_1_ptm", "pdl1"): {"iptm": 0.85, "pae": 6.2}, ("model_1_ptm", BINDER_ALONE): {"plddt": 0.90}, ("model_2_ptm", "pdl1"): {"iptm": 0.85, "pae": 18.6}, ("model_2_ptm", BINDER_ALONE): {"plddt": 0.90}},
        3: {("model_1_ptm", "pdl1"): {"iptm": 0.80, "pae": 4.0}, ("model_1_ptm", BINDER_ALONE): {"plddt": 0.91}, ("model_2_ptm", "pdl1"): {"iptm": 0.82, "pae": 4.2}, ("model_2_ptm", BINDER_ALONE): {"plddt": 0.90}},
        4: {("model_1_ptm", "pdl1"): {"iptm": 0.90, "pae": 3.0}, ("model_1_ptm", BINDER_ALONE): {"plddt": 0.93}, ("model_2_ptm", "pdl1"): {"iptm": 0.92, "pae": 3.2}, ("model_2_ptm", BINDER_ALONE): {"plddt": 0.94}},
    }

    class _SeqPredictor:
        def __init__(self):
            self.calls = []

        def predict(self, pstates, model=None):
            self.calls.append((model, tuple(pstates.keys())))
            out = {}
            for sname, comp in pstates.items():
                aa = int(jnp.argmax(comp["binder"].sequence[0]))
                cfg = by_aa[aa][(model, sname)]
                metrics = _make_complex_metrics(comp, plddt=cfg.get("plddt", 0.90), ptm=cfg.get("ptm", 0.80), iptm=cfg.get("iptm", 0.85), pae=cfg.get("pae", 4.0))
                out[sname] = StructurePrediction(protein_complex=comp, metrics=metrics)
            return out

    p_off = _SeqPredictor()
    p_on = _SeqPredictor()
    with accel.fast_kernels_context(False):
        kept_off = redesign_and_validate_binders(
            protein_states["pdl1"], p_off, _FixedMPNN([1, 2, 3, 4]), design_settings, models,
            binder="binder", target="target_pdl1", prediction_state="pdl1",
            target_states={"pdl1": protein_states["pdl1"]}, predicted_states={"pdl1": protein_states["pdl1"]},
            candidates_csv=str(tmp_path / "replay_off.csv"), project_folder=str(tmp_path / "proj_off"),
        )
    with accel.fast_kernels_context(True):
        kept_on = redesign_and_validate_binders(
            protein_states["pdl1"], p_on, _FixedMPNN([1, 2, 3, 4]), design_settings, models,
            binder="binder", target="target_pdl1", prediction_state="pdl1",
            target_states={"pdl1": protein_states["pdl1"]}, predicted_states={"pdl1": protein_states["pdl1"]},
            candidates_csv=str(tmp_path / "replay_on.csv"), project_folder=str(tmp_path / "proj_on"),
        )
    assert [c.candidate_number for c in kept_on] == [c.candidate_number for c in kept_off] == [4, 3]
    for c_on, c_off in zip(kept_on, kept_off):
        assert c_on.metrics == c_off.metrics
        assert c_on.model_metrics == c_off.model_metrics
    # Cascade saved binder_alone folds on candidates 1 (model 1) and 2 (model 2)
    monomer_off = sum(1 for _, states in p_off.calls if BINDER_ALONE in states)
    monomer_on = sum(1 for _, states in p_on.calls if BINDER_ALONE in states)
    assert monomer_off == 7  # cand1: m1; cand2: m1+m2; cand3: m1+m2; cand4: m1+m2
    assert monomer_on == 5   # skipped cand1 m1 AND cand2 m2!
