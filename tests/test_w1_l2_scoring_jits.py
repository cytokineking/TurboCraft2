# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
"""Unit and parity tests for Wave 1 Lane L2: isolated foreground scoring & gather JITs."""
from __future__ import annotations

from collections.abc import Mapping
import functools
import pickle
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from bindcraft.af2 import _LazyMetricsDict, real_residue_positions
from bindcraft.filters import (
    DesignFilter,
    anchored_interface_tm_scores,
    interface_pae_directions,
    interface_pdae_metric,
    ipae_metric,
    iptm_metric,
    plddt_metric,
    ptm_metric,
    residue_confidence_tracks,
    tm_score_distance_scale,
)
from bindcraft.loss import (
    binder_copy_chains,
    chain_atom_coordinates,
    chain_residue_slices,
    pairwise_atom_distances,
    resolve_prediction_state,
    resolve_target_chain,
)
from bindcraft.MPNN_stage import (
    DESIGN_ONLY_METRICS,
    REACHABLE_CONFIDENCE_BOUNDS,
    best_reachable_ensemble,
    checks_out_of_reach,
)
from bindcraft.protein import ATOM_INDEX, BINDER_ALONE, Protein, ResidueFlags, StructurePrediction


def _make_protein(coords_ca: np.ndarray, resolved_ca: np.ndarray | None = None, flags: int = 0) -> Protein:
    n = len(coords_ca)
    atoms = np.zeros((n, 37, 3), dtype=np.float32)
    atom_mask = np.zeros((n, 37), dtype=bool)
    ca = ATOM_INDEX["CA"]
    atoms[:, ca, :] = coords_ca.astype(np.float32)
    if resolved_ca is None:
        atom_mask[:, ca] = True
    else:
        atom_mask[:, ca] = resolved_ca.astype(bool)
    return Protein(
        sequence=jnp.zeros((n, 20), dtype=jnp.float32),
        atoms=jnp.asarray(atoms),
        atom_mask=jnp.asarray(atom_mask),
        residue_index=jnp.arange(n, dtype=jnp.int32),
        flags=jnp.full((n,), flags, dtype=jnp.uint8),
    )


def _ref_anchored_interface_tm_scores(pae: jnp.ndarray, contact: jnp.ndarray) -> jnp.ndarray:
    partner_counts = contact.sum(-1).astype(jnp.float32)
    tm_scores = 1.0 / (1.0 + (pae / tm_score_distance_scale(partner_counts)[:, None]) ** 2)
    return jnp.where(contact, tm_scores, 0.0).sum(-1) / jnp.maximum(partner_counts, 1.0)


def _ref_interface_pae_directions(predictions, prediction_state, binder, target, cutoff):
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    if "pae" not in predictions[prediction_state].metrics:
        return None
    protein_complex = predictions[prediction_state].protein_complex
    target = resolve_target_chain(protein_complex, target, prediction_state)
    binder_chains = binder_copy_chains(protein_complex, binder)
    target_ca_coordinates, target_resolved_ca = chain_atom_coordinates(protein_complex[target])
    binder_ca = [chain_atom_coordinates(protein_complex[name]) for name in binder_chains]
    contact = jnp.concatenate(
        [
            (pairwise_atom_distances(coordinates, target_ca_coordinates) <= cutoff)
            & (resolved[:, None] * target_resolved_ca[None, :] > 0)
            for coordinates, resolved in binder_ca
        ]
    )
    if not bool(contact.any()):
        return None
    chain_slices = chain_residue_slices(protein_complex)
    interface_pae = jnp.concatenate(
        [predictions[prediction_state].metrics["pae"][chain_slices[name], chain_slices[target]] for name in binder_chains]
    )
    return ((interface_pae, contact), (interface_pae.T, contact.T))


def _ref_residue_confidence_tracks(predictions, prediction_state="complex", binder="binder", target="target", cutoff=8.0):
    state = resolve_prediction_state(predictions, prediction_state)
    metrics = predictions[state].metrics
    tracks = {}
    if "plddt" in metrics:
        tracks["pLDDT"] = np.asarray(metrics["plddt"], dtype=np.float32) * 100.0
    if "pae" in metrics:
        tracks["PAE_mean"] = np.asarray(metrics["pae"], dtype=np.float32).mean(-1)
    protein_complex = predictions[state].protein_complex
    directions = (
        _ref_interface_pae_directions(predictions, prediction_state, binder, target, cutoff)
        if binder in protein_complex and len(protein_complex) > 1
        else None
    )
    if directions is not None:
        chain_slices = chain_residue_slices(protein_complex)
        interface = np.full(sum(len(protein) for protein in protein_complex.values()), np.nan, dtype=np.float32)
        for chains, (pae, contact) in zip(
            (binder_copy_chains(protein_complex, binder), (resolve_target_chain(protein_complex, target, state),)),
            directions,
        ):
            anchored = np.asarray(_ref_anchored_interface_tm_scores(pae, contact), dtype=np.float32)
            scored, written = np.where(np.asarray(contact).sum(-1) > 0, anchored, np.nan), 0
            for chain in chains:
                interface[chain_slices[chain]] = scored[written : written + len(protein_complex[chain])]
                written += len(protein_complex[chain])
        tracks["i_pDAE"] = interface
    return tracks


def _ref_interface_pdae_metric(predictions, prediction_state="complex", binder="binder", target="target", cutoff=8.0):
    directions = _ref_interface_pae_directions(predictions, prediction_state, binder, target, cutoff)
    return None if directions is None else float(max(_ref_anchored_interface_tm_scores(pae, contact).max() for pae, contact in directions))


class _SpyMetrics(Mapping):
    """Mapping that records accessed keys and fails if forbidden keys are read."""

    def __init__(self, data: dict, forbidden: set[str] | None = None):
        self._data = dict(data)
        self._forbidden = set(forbidden or ())
        self.accessed: list[str] = []

    def __getitem__(self, key: str):
        if key in self._forbidden:
            raise AssertionError(f"Unexpected access to unused metric {key!r}")
        self.accessed.append(key)
        return self._data[key]

    def __contains__(self, key: object) -> bool:
        return key in self._data

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)


# ---------------------------------------------------------------------------
# 1. filters.py: anchored_interface_tm_scores / interface_pdae_metric / tracks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("binder_len,target_len,seed", [(63, 115, 1), (74, 115, 2), (94, 48, 3)])
def test_anchored_interface_tm_scores_and_pdae_single_chain_parity(binder_len, target_len, seed):
    rng = np.random.default_rng(seed)
    b_coords = rng.normal(0.0, 6.0, size=(binder_len, 3)).astype(np.float32)
    t_coords = rng.normal(4.0, 6.0, size=(target_len, 3)).astype(np.float32)
    b_res = rng.random(binder_len) > 0.1
    t_res = rng.random(target_len) > 0.1
    protein_complex = {
        "binder": _make_protein(b_coords, b_res, flags=int(ResidueFlags.DESIGN)),
        "target": _make_protein(t_coords, t_res, flags=int(ResidueFlags.TEMPLATE)),
    }
    n_total = binder_len + target_len
    pae = jnp.asarray(rng.uniform(0.5, 25.0, size=(n_total, n_total)).astype(np.float32))
    plddt = jnp.asarray(rng.uniform(0.4, 0.99, size=(n_total,)).astype(np.float32))
    predictions = {"complex": StructurePrediction(protein_complex=protein_complex, metrics={"pae": pae, "plddt": plddt})}

    # Direct anchored_interface_tm_scores parity
    directions = interface_pae_directions(predictions, "complex", "binder", "target", 8.0)
    ref_directions = _ref_interface_pae_directions(predictions, "complex", "binder", "target", 8.0)
    assert directions is not None and ref_directions is not None
    for (p, c), (rp, rc) in zip(directions, ref_directions):
        np.testing.assert_array_equal(np.asarray(c), np.asarray(rc))
        np.testing.assert_allclose(np.asarray(p), np.asarray(rp), atol=1e-6, rtol=0)
        got_tm = np.asarray(anchored_interface_tm_scores(p, c))
        ref_tm = np.asarray(_ref_anchored_interface_tm_scores(rp, rc))
        np.testing.assert_allclose(got_tm, ref_tm, atol=1e-6, rtol=0)

    # interface_pdae_metric parity
    got_score = interface_pdae_metric({}, predictions, "complex", "binder", "target", 8.0)
    ref_score = _ref_interface_pdae_metric(predictions, "complex", "binder", "target", 8.0)
    assert got_score is not None and ref_score is not None
    assert abs(got_score - ref_score) <= 1e-6

    # residue_confidence_tracks parity (including NaN positions)
    got_tracks = residue_confidence_tracks(predictions, "complex", "binder", "target", 8.0)
    ref_tracks = _ref_residue_confidence_tracks(predictions, "complex", "binder", "target", 8.0)
    assert set(got_tracks.keys()) == set(ref_tracks.keys())
    for key in ref_tracks:
        np.testing.assert_allclose(got_tracks[key], ref_tracks[key], atol=1e-6, rtol=0, equal_nan=True)


def test_interface_pdae_zero_contact_and_unresolved_returns_none():
    # Far apart coordinates => zero contacts
    b_coords = np.zeros((20, 3), dtype=np.float32)
    t_coords = np.full((30, 3), 100.0, dtype=np.float32)
    protein_complex = {
        "binder": _make_protein(b_coords, flags=int(ResidueFlags.DESIGN)),
        "target": _make_protein(t_coords, flags=int(ResidueFlags.TEMPLATE)),
    }
    pae = jnp.ones((50, 50), dtype=jnp.float32) * 5.0
    plddt = jnp.ones((50,), dtype=jnp.float32) * 0.9
    predictions = {"complex": StructurePrediction(protein_complex=protein_complex, metrics={"pae": pae, "plddt": plddt})}

    assert interface_pae_directions(predictions, "complex", "binder", "target", 8.0) is None
    assert interface_pdae_metric({}, predictions, "complex", "binder", "target", 8.0) is None
    tracks = residue_confidence_tracks(predictions, "complex", "binder", "target", 8.0)
    assert "i_pDAE" not in tracks
    assert "pLDDT" in tracks and "PAE_mean" in tracks

    # Close coordinates but unresolved CA atoms => zero contacts => None
    protein_complex_unres = {
        "binder": _make_protein(b_coords, resolved_ca=np.zeros(20, dtype=bool)),
        "target": _make_protein(b_coords[:30] if len(b_coords) >= 30 else np.zeros((30, 3), dtype=np.float32)),
    }
    preds_unres = {"complex": StructurePrediction(protein_complex=protein_complex_unres, metrics={"pae": pae})}
    assert interface_pdae_metric({}, preds_unres, "complex", "binder", "target", 8.0) is None

    # Missing PAE => None
    preds_no_pae = {"complex": StructurePrediction(protein_complex=protein_complex, metrics={"plddt": plddt})}
    assert interface_pdae_metric({}, preds_no_pae, "complex", "binder", "target", 8.0) is None


def test_interface_pdae_multichain_binder_parity():
    rng = np.random.default_rng(42)
    b1 = _make_protein(rng.normal(0.0, 5.0, size=(24, 3)), flags=int(ResidueFlags.DESIGN))
    b2 = _make_protein(rng.normal(2.0, 5.0, size=(24, 3)), flags=int(ResidueFlags.DESIGN))
    tgt = _make_protein(rng.normal(3.0, 5.0, size=(50, 3)), flags=int(ResidueFlags.TEMPLATE))
    protein_complex = {"binder": b1, "binder_2": b2, "target": tgt}
    n_total = 24 + 24 + 50
    pae = jnp.asarray(rng.uniform(0.2, 20.0, size=(n_total, n_total)).astype(np.float32))
    plddt = jnp.asarray(rng.uniform(0.5, 0.95, size=(n_total,)).astype(np.float32))
    predictions = {"complex": StructurePrediction(protein_complex=protein_complex, metrics={"pae": pae, "plddt": plddt})}

    got_score = interface_pdae_metric({}, predictions, "complex", "binder", "target", 8.0)
    ref_score = _ref_interface_pdae_metric(predictions, "complex", "binder", "target", 8.0)
    assert got_score is not None and ref_score is not None
    assert abs(got_score - ref_score) <= 1e-6

    got_tracks = residue_confidence_tracks(predictions, "complex", "binder", "target", 8.0)
    ref_tracks = _ref_residue_confidence_tracks(predictions, "complex", "binder", "target", 8.0)
    assert set(got_tracks.keys()) == set(ref_tracks.keys())
    for key in ref_tracks:
        np.testing.assert_allclose(got_tracks[key], ref_tracks[key], atol=1e-6, rtol=0, equal_nan=True)


# ---------------------------------------------------------------------------
# 2. af2.py: _LazyMetricsDict._trim_value 1D / 2D / 3D gather JITs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "chain_lengths,true_lengths",
    [
        ((96, 115), (74, 115)),
        ((64, 115), (63, 115)),
        ((96, 115), (94, 115)),
        ((32, 32, 64), (21, 25, 50)),
        ((64, 115), (64, 115)),  # no trim needed
    ],
)
def test_lazy_metrics_dict_gather_parity(chain_lengths, true_lengths):
    rng = np.random.default_rng(7)
    total_pad = sum(chain_lengths)
    raw = {
        "ptm": jnp.asarray(0.77, dtype=jnp.float32),
        "iptm": jnp.asarray(0.66, dtype=jnp.float32),
        "plddt": jnp.asarray(rng.uniform(0.0, 1.0, size=(total_pad,)).astype(np.float32)),
        "pae": jnp.asarray(rng.uniform(0.0, 31.0, size=(total_pad, total_pad)).astype(np.float32)),
        "distogram": jnp.asarray(rng.normal(size=(total_pad, total_pad, 64)).astype(np.float32)),
    }
    lazy = _LazyMetricsDict(raw, chain_lengths, true_lengths)
    positions = real_residue_positions(chain_lengths, true_lengths)

    # Scalar metrics do not trigger trimming
    scalars = lazy.scalar_metrics()
    assert set(scalars.keys()) == {"ptm", "iptm"}
    assert lazy._real_positions is None

    for key, raw_val in raw.items():
        got = np.asarray(lazy[key])
        if raw_val.ndim == 0:
            expected = np.asarray(raw_val)
        elif raw_val.ndim == 1:
            expected = np.asarray(raw_val)[np.asarray(positions)]
        else:
            pos_np = np.asarray(positions)
            expected = np.asarray(raw_val)[pos_np[:, None], pos_np[None, :]]
        assert got.shape == expected.shape
        np.testing.assert_allclose(got, expected, atol=1e-6, rtol=0)

    # Pickle round-trip still materializes cleanly
    unpickled = pickle.loads(pickle.dumps(lazy))
    assert isinstance(unpickled, dict)
    assert set(unpickled.keys()) == set(raw.keys())


# ---------------------------------------------------------------------------
# 3. MPNN_stage.py: best_reachable_ensemble & checks_out_of_reach
# ---------------------------------------------------------------------------


def _ref_best_reachable_ensemble(model_predictions, model_count, higher):
    folded = list(model_predictions.values())
    if not folded:
        return {}
    predictions = {}
    for name in folded[0]:
        state_outputs = [model_outputs[name] for model_outputs in folded if name in model_outputs]
        metrics = {}
        for metric_name in {m for output in state_outputs for m in output.metrics} - DESIGN_ONLY_METRICS:
            values = [output.metrics[metric_name] for output in state_outputs if metric_name in output.metrics]
            bounds = REACHABLE_CONFIDENCE_BOUNDS.get(metric_name)
            proved_bound = (bounds[1] if higher else bounds[0]) if bounds else None
            best = proved_bound if proved_bound is not None else (sum(values) / len(values))
            metrics[metric_name] = (sum(values) + (model_count - len(values)) * best) / model_count
        predictions[name] = StructurePrediction(protein_complex=state_outputs[0].protein_complex, metrics=metrics)
    return predictions


def test_best_reachable_ensemble_parity_and_metric_filtering():
    rng = np.random.default_rng(123)
    b = _make_protein(rng.normal(0.0, 4.0, size=(30, 3)), flags=int(ResidueFlags.DESIGN))
    t = _make_protein(rng.normal(2.0, 4.0, size=(50, 3)), flags=int(ResidueFlags.TEMPLATE))
    complex_state = {"binder": b, "target": t}
    mono_state = {"binder": b}

    m1_complex = StructurePrediction(
        protein_complex=complex_state,
        metrics={
            "plddt": jnp.asarray(rng.uniform(0.5, 0.95, size=(80,)).astype(np.float32)),
            "ptm": jnp.asarray(0.71, dtype=jnp.float32),
            "iptm": jnp.asarray(0.64, dtype=jnp.float32),
            "pae": jnp.asarray(rng.uniform(1.0, 25.0, size=(80, 80)).astype(np.float32)),
            "distogram": jnp.zeros((80, 80, 64), dtype=jnp.float32),
        },
    )
    m2_complex = StructurePrediction(
        protein_complex=complex_state,
        metrics={
            "plddt": jnp.asarray(rng.uniform(0.5, 0.95, size=(80,)).astype(np.float32)),
            "ptm": jnp.asarray(0.78, dtype=jnp.float32),
            "iptm": jnp.asarray(0.69, dtype=jnp.float32),
            "pae": jnp.asarray(rng.uniform(1.0, 25.0, size=(80, 80)).astype(np.float32)),
        },
    )
    m1_mono = StructurePrediction(
        protein_complex=mono_state,
        metrics={"plddt": jnp.asarray(rng.uniform(0.6, 0.98, size=(30,)).astype(np.float32))},
    )

    for model_preds, model_count in [
        ({"m1": {"complex": m1_complex, BINDER_ALONE: m1_mono}}, 2),
        ({"m1": {"complex": m1_complex, BINDER_ALONE: m1_mono}, "m2": {"complex": m2_complex}}, 3),
        ({"m1": {"complex": m1_complex}, "m2": {"complex": m2_complex}}, 2),
    ]:
        for higher in (True, False):
            ref = _ref_best_reachable_ensemble(model_preds, model_count, higher)
            got_all = best_reachable_ensemble(model_preds, model_count, higher)
            assert set(got_all.keys()) == set(ref.keys())
            for state_name in ref:
                assert set(got_all[state_name].metrics.keys()) == set(ref[state_name].metrics.keys())
                for k in ref[state_name].metrics:
                    np.testing.assert_allclose(
                        np.asarray(got_all[state_name].metrics[k]),
                        np.asarray(ref[state_name].metrics[k]),
                        atol=1e-6,
                        rtol=0,
                    )

            # Restricted subset matches exact values and excludes non-requested metrics/states
            got_sub = best_reachable_ensemble(
                model_preds, model_count, higher, metric_names={"plddt", "iptm"}, state_names={"complex"}
            )
            assert set(got_sub.keys()) == {"complex"}
            assert set(got_sub["complex"].metrics.keys()) == {"plddt", "iptm"}
            for k in ("plddt", "iptm"):
                np.testing.assert_allclose(
                    np.asarray(got_sub["complex"].metrics[k]),
                    np.asarray(ref["complex"].metrics[k]),
                    atol=1e-6,
                    rtol=0,
                )


def test_checks_out_of_reach_only_reads_metrics_for_active_bounded_filters():
    rng = np.random.default_rng(99)
    b = _make_protein(rng.normal(0.0, 4.0, size=(20, 3)), flags=int(ResidueFlags.DESIGN))
    t = _make_protein(rng.normal(2.0, 4.0, size=(30, 3)), flags=int(ResidueFlags.TEMPLATE))
    protein_states = {"complex": {"binder": b, "target": t}, BINDER_ALONE: {"binder": b}}

    raw_complex_metrics = {
        "plddt": jnp.full((50,), 0.60, dtype=jnp.float32),
        "ptm": jnp.asarray(0.50, dtype=jnp.float32),
        "iptm": jnp.asarray(0.30, dtype=jnp.float32),
        "pae": jnp.full((50, 50), 24.8, dtype=jnp.float32),  # 24.8/31 = 0.80 -> best reachable over 2 models = 0.40
    }
    raw_mono_metrics = {
        "plddt": jnp.full((20,), 0.50, dtype=jnp.float32),
    }

    # Case 1: Only higher=True confidence filters active -> 'pae' MUST NEVER be touched!
    spy_c1 = _SpyMetrics(raw_complex_metrics, forbidden={"pae"})
    spy_m1 = _SpyMetrics(raw_mono_metrics, forbidden={"plddt"})  # binder_alone not required by complex-only filters
    preds_1 = {
        "m1": {
            "complex": StructurePrediction(protein_complex=protein_states["complex"], metrics=spy_c1),
            BINDER_ALONE: StructurePrediction(protein_complex=protein_states[BINDER_ALONE], metrics=spy_m1),
        }
    }
    filters_higher_only = {
        "pTM": DesignFilter(functools.partial(ptm_metric, prediction_state="complex"), 0.80, True, frozenset({"complex"})),
        "i_pTM": DesignFilter(functools.partial(iptm_metric, prediction_state="complex"), 0.70, True, frozenset({"complex"})),
    }
    # Best reachable over 2 models: pTM = (0.50+1)/2 = 0.75 < 0.80 (OOR); i_pTM = (0.30+1)/2 = 0.65 < 0.70 (OOR)
    oor1 = checks_out_of_reach(filters_higher_only, protein_states, preds_1, model_count=2)
    assert set(oor1) == {"pTM", "i_pTM"}
    assert set(spy_c1.accessed) == {"ptm", "iptm"}
    assert spy_m1.accessed == []

    # Case 2: Only i_pAE (higher=False) active -> 'plddt', 'ptm', 'iptm' MUST NEVER be touched!
    spy_c2 = _SpyMetrics(raw_complex_metrics, forbidden={"plddt", "ptm", "iptm"})
    spy_m2 = _SpyMetrics(raw_mono_metrics, forbidden={"plddt"})
    preds_2 = {
        "m1": {
            "complex": StructurePrediction(protein_complex=protein_states["complex"], metrics=spy_c2),
            BINDER_ALONE: StructurePrediction(protein_complex=protein_states[BINDER_ALONE], metrics=spy_m2),
        }
    }
    filters_ipae_only = {
        "i_pAE": DesignFilter(functools.partial(ipae_metric, prediction_state="complex"), 0.35, False, frozenset({"complex"})),
    }
    oor2 = checks_out_of_reach(filters_ipae_only, protein_states, preds_2, model_count=2)
    assert oor2 == ["i_pAE"]
    assert spy_c2.accessed == ["pae"]
    assert spy_m2.accessed == []

    # Case 3: Unbound_Binder_pLDDT only (remaining_stage_filters) -> complex state MUST NEVER be touched!
    spy_c3 = _SpyMetrics(raw_complex_metrics, forbidden={"plddt", "ptm", "iptm", "pae"})
    spy_m3 = _SpyMetrics(raw_mono_metrics)
    preds_3 = {
        "m1": {
            "complex": StructurePrediction(protein_complex=protein_states["complex"], metrics=spy_c3),
            BINDER_ALONE: StructurePrediction(protein_complex=protein_states[BINDER_ALONE], metrics=spy_m3),
        }
    }
    filters_unbound_only = {
        "Unbound_Binder_pLDDT": DesignFilter(
            functools.partial(plddt_metric, prediction_state=BINDER_ALONE), 0.80, True, frozenset({BINDER_ALONE})
        ),
    }
    # Best reachable = (0.50 + 1.0) / 2 = 0.75 < 0.80 (OOR)
    oor3 = checks_out_of_reach(filters_unbound_only, protein_states, preds_3, model_count=2)
    assert oor3 == ["Unbound_Binder_pLDDT"]
    assert spy_c3.accessed == []
    assert spy_m3.accessed == ["plddt"]


def test_interface_pdae_empty_chain_and_checks_out_of_reach_python_floats():
    # Empty binder chain returns None without raising on empty .max()
    empty_b = _make_protein(np.zeros((0, 3), dtype=np.float32), flags=int(ResidueFlags.DESIGN))
    tgt = _make_protein(np.zeros((10, 3), dtype=np.float32), flags=int(ResidueFlags.TEMPLATE))
    preds_empty = {
        "complex": StructurePrediction(
            protein_complex={"binder": empty_b, "target": tgt},
            metrics={"pae": jnp.ones((10, 10), dtype=jnp.float32)},
        )
    }
    assert interface_pdae_metric({}, preds_empty, "complex", "binder", "target", 8.0) is None
    tracks = residue_confidence_tracks(preds_empty, "complex", "binder", "target", 8.0)
    assert "i_pDAE" not in tracks

    # Python-float scalar metrics in best_reachable_ensemble (as used by lightweight mocks)
    b = _make_protein(np.zeros((8, 3), dtype=np.float32), flags=int(ResidueFlags.DESIGN))
    pc = {"binder": b, "target": tgt}
    preds_py = {
        "m1": {
            "complex": StructurePrediction(
                protein_complex=pc,
                metrics={"ptm": 0.40, "iptm": 0.30, "pae": 24.8},
            )
        }
    }
    res_hi = best_reachable_ensemble(preds_py, model_count=2, higher=True, metric_names={"ptm", "iptm"})
    assert res_hi["complex"].metrics["ptm"] == pytest.approx(0.70, abs=1e-6)
    assert res_hi["complex"].metrics["iptm"] == pytest.approx(0.65, abs=1e-6)
    assert "pae" not in res_hi["complex"].metrics

    res_lo = best_reachable_ensemble(preds_py, model_count=2, higher=False, metric_names={"pae"})
    assert res_lo["complex"].metrics["pae"] == pytest.approx(12.4, abs=1e-6)
    assert set(res_lo["complex"].metrics.keys()) == {"pae"}

