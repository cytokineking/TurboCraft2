# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
"""Unit tests for Wave 2 T4 post-design acceleration and async overlap optimizations."""
from __future__ import annotations

import csv
import os
import time
from itertools import accumulate
from pathlib import Path

import biotite.structure as struc
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bindcraft import MPNN_stage, _cuda_batched_val, campaign, campaign_output, epitope_targeting, filters, protein_preparation
from bindcraft.af import accel
from bindcraft.loss import align_binder_coordinates, chain_pair_pae_loss, pairwise_atom_distances
from bindcraft.protein import AMINO_ACIDS, ATOM_NAMES, BINDER_ALONE, THREE_LETTER_CODE, Protein, ResidueFlags, StructurePrediction, build_atom_array, cached_structure_chains, written_chains
from bindcraft.settings import BinderDesignSettings, BinderSettings, PreparedTargetState, TargetSettings
from tests.conftest import make_chain


def _ref_build_atom_array(protein_complex, plddt=None, receptor_chains=None):
    atom_names, residue_names, residue_ids, chain_ids, atom_coordinates, elements, b_factors = [], [], [], [], [], [], []
    residue_offsets = dict(zip(sorted(protein_complex), accumulate((len(protein_complex[chain]) for chain in sorted(protein_complex)), initial=0)))
    for written in written_chains(protein_complex, receptor_chains):
        chain, chain_letter = written.complex_chain, written.letter
        protein = protein_complex[chain]
        aatype = np.asarray(protein.sequence.argmax(-1))
        atom_mask = np.asarray(protein.atom_mask)
        atoms = np.asarray(protein.atoms)
        residue_index = np.asarray(protein.residue_index)
        chain_plddt = np.asarray(plddt[residue_offsets[chain]:residue_offsets[chain] + len(protein)]) if plddt is not None else None
        for residue_position in range(written.start, written.stop):
            residue_name = THREE_LETTER_CODE[AMINO_ACIDS[int(aatype[residue_position])]]
            for atom_index, atom_name in enumerate(ATOM_NAMES):
                if not atom_mask[residue_position, atom_index]:
                    continue
                atom_names.append(atom_name)
                residue_names.append(residue_name)
                residue_ids.append(int(residue_index[residue_position]) + written.residue_offset)
                chain_ids.append(chain_letter)
                atom_coordinates.append(atoms[residue_position, atom_index])
                elements.append(atom_name[0])
                b_factors.append(float(chain_plddt[residue_position]) * 100.0 if chain_plddt is not None else 0.0)
    if not atom_names:
        return None
    aa = struc.AtomArray(len(atom_names))
    aa.coord = np.asarray(atom_coordinates, dtype=np.float32).reshape(-1, 3)
    aa.atom_name = np.asarray(atom_names)
    aa.res_name = np.asarray(residue_names)
    aa.res_id = np.asarray(residue_ids)
    aa.chain_id = np.asarray(chain_ids)
    aa.element = np.asarray(elements)
    aa.set_annotation("b_factor", np.asarray(b_factors, dtype=np.float32))
    aa.bonds = struc.connect_via_residue_names(aa)
    return aa


def test_build_atom_array_vectorized_parity_and_nobonds():
    binder = make_chain(18, (0.0, 0.0, 0.0), flags=int(ResidueFlags.DESIGN), aa_idx=0)
    target = make_chain(24, (0.0, 5.0, 0.0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), aa_idx=3)
    comp = {"binder": binder, "target_t": target}
    plddt = jnp.linspace(0.5, 0.99, 18 + 24, dtype=jnp.float32)

    ref = _ref_build_atom_array(comp, plddt=plddt)
    fast = build_atom_array(comp, plddt=plddt, include_bonds=True)
    nobonds = build_atom_array(comp, plddt=plddt, include_bonds=False)

    assert fast is not None and nobonds is not None and ref is not None
    np.testing.assert_array_equal(fast.coord, ref.coord)
    np.testing.assert_array_equal(fast.atom_name, ref.atom_name)
    np.testing.assert_array_equal(fast.res_name, ref.res_name)
    np.testing.assert_array_equal(fast.res_id, ref.res_id)
    np.testing.assert_array_equal(fast.chain_id, ref.chain_id)
    np.testing.assert_array_equal(fast.element, ref.element)
    np.testing.assert_array_equal(fast.get_annotation("b_factor"), ref.get_annotation("b_factor"))
    assert fast.bonds is not None and fast.bonds.as_array().shape == ref.bonds.as_array().shape
    assert nobonds.bonds is None

    np.testing.assert_array_equal(
        struc.sasa(nobonds, probe_radius=1.4, point_number=100),
        struc.sasa(ref, probe_radius=1.4, point_number=100),
    )
    np.testing.assert_array_equal(
        filters.secondary_structure_symbols(struc.annotate_sse(nobonds)),
        filters.secondary_structure_symbols(struc.annotate_sse(ref)),
    )


def test_cached_structure_chains_invalidates_on_change(monkeypatch, tmp_path):
    from bindcraft.protein import read_protein_source, read_structure_atoms, write_structure
    pdb_a = tmp_path / "scaffold.pdb"
    p_a = make_chain(8, (0.0, 0.0, 0.0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), aa_idx=0)
    write_structure({"target_a": p_a}, str(pdb_a))
    read_protein_source.cache_clear()
    read_structure_atoms.cache_clear()
    calls = {"n": 0}
    orig_from = Protein.from_structure

    def _spy(source, chains=None, flags=""):
        calls["n"] += 1
        return orig_from(source, chains=chains, flags=flags)

    monkeypatch.setattr(Protein, "from_structure", staticmethod(_spy))
    c1 = cached_structure_chains(str(pdb_a), chains="A")
    c2 = cached_structure_chains(str(pdb_a), chains="A")
    assert c1["A"] is c2["A"] and calls["n"] == 1

    # Mutate file content & mtime — must invalidate WITHOUT manual cache_clear()!
    p_b = make_chain(10, (1.0, 2.0, 3.0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), aa_idx=2)
    pdb_b = tmp_path / "scaffold_b.pdb"
    write_structure({"target_a": p_b}, str(pdb_b))
    pdb_a.write_bytes(pdb_b.read_bytes())
    st = os.stat(pdb_a)
    os.utime(pdb_a, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    c3 = cached_structure_chains(str(pdb_a), chains="A")
    assert len(c3["A"]) == 10 and c3["A"] is not c1["A"] and calls["n"] == 2


def test_easy_win1_scaffold_prepared_once_per_trajectory(monkeypatch, tmp_path):
    from bindcraft.protein import write_structure
    scaf_path = tmp_path / "vhh.pdb"
    tgt_path = tmp_path / "tgt.pdb"
    write_structure({"target_s": make_chain(16, (0.0, 0.0, 0.0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), aa_idx=1)}, str(scaf_path))
    write_structure({"target_t": make_chain(18, (10.0, 0.0, 0.0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), aa_idx=4)}, str(tgt_path))

    ds = BinderDesignSettings(
        targets=[TargetSettings("t1", str(tgt_path), "A")],
        binder=BinderSettings(lengths=(16, 16), scaffold=str(scaf_path), scaffold_edits="A3-5(3)"),
        settings={"binder_scaffold": str(scaf_path)},
        filters={},
        prepared_states=(PreparedTargetState("t1", str(tgt_path), None, "A", 1.0, "target_t1"),),
        binder_chains=("binder",),
        designed_binder_chain="binder",
    )

    calls = {"n": 0}
    orig_prep = protein_preparation.prepare_binder_chains

    def _spy(d_settings, k):
        calls["n"] += 1
        return orig_prep(d_settings, k)

    monkeypatch.setattr(protein_preparation, "prepare_binder_chains", _spy)
    tkey = jax.random.fold_in(jax.random.PRNGKey(0), 1)
    drawn, targets, bchains = protein_preparation.sampled_trajectory_values_with_binder(ds, tkey)
    specs = campaign._trajectory_binder_chain_specs(ds, tkey, int(drawn["binder_length"]), binder_chains=bchains)
    states, _mcb, _losses = protein_preparation.initialize_design_trajectory(ds, jax.random.split(tkey)[0], targets, binder_chains=bchains)

    assert calls["n"] == 1
    assert specs[0] == (len(bchains["binder"]),)
    np.testing.assert_array_equal(np.asarray(states["t1"]["binder"].sequence), np.asarray(bchains["binder"].sequence))


def test_easy_win2_skips_packing_and_hashing_when_auto_width_is_one(monkeypatch):
    binder_a = make_chain(10, (0.0, 0.0, 0.0), flags=int(ResidueFlags.DESIGN), aa_idx=0)
    binder_b = make_chain(10, (0.0, 0.0, 0.0), flags=int(ResidueFlags.DESIGN), aa_idx=1)
    target = make_chain(12, (0.0, 4.0, 0.0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), aa_idx=2)
    complexes = [{"binder": binder_a, "target_t": target}, {"binder": binder_b, "target_t": target}]

    class _DummyModel:
        model_parameters = {"model_1_ptm": jnp.asarray(1.0)}
        model_families = {"model_1_ptm": ("monomer", "model_1_ptm")}
        num_recycle = 0
        target_flexibility = 0.0
        large_complex_initialization = False
        fast_kernels = True
        is_validation = True
        dropout = False
        length_bucket_size = 32
        target_pad_length = 0
        multi_chain_binders = ()
        subbatch_size = None
        attention_backend = "stock"
        cyclic_offset_mode = False
        key = jax.random.PRNGKey(0)

        def _device_call_key(self, compile_only):
            return self.key

        def _static_no_dropout(self, dropout=None):
            return True

        def _predict_complex(self, comp, model_name, sw, ohw, temp, ls, dropout=None):
            n = sum(len(p) for p in comp.values())
            return StructurePrediction(comp, {"plddt": jnp.ones(n), "ptm": jnp.asarray(0.8), "iptm": jnp.asarray(0.7)})

    pack_calls = []
    hash_calls = []
    monkeypatch.setattr(_cuda_batched_val, "cuda_val_batch_size", lambda *a, **kw: 1)
    monkeypatch.setattr(_cuda_batched_val, "_prepare_padded_prediction_inputs", lambda *a, **kw: pack_calls.append(1))
    monkeypatch.setattr(_cuda_batched_val, "_template_content_signature", lambda *a, **kw: hash_calls.append(1))

    out = _cuda_batched_val.batched_predict_candidates(_DummyModel(), complexes, "model_1_ptm", batch_size=None)
    assert len(out) == 2
    assert pack_calls == []
    assert hash_calls == []


def test_filter_parity_and_epitope_cache(monkeypatch):
    rng = np.random.default_rng(42)
    # Small + large (>100k pairs cKDTree path) epitope_residues parity vs naive dense norm
    for n_res, n_hot in ((20, 3), (320, 12)):
        atoms = rng.normal(0.0, 15.0, (n_res, 37, 3)).astype(np.float64)
        mask = rng.random((n_res, 37)) < 0.35
        hot = np.zeros(n_res, dtype=bool)
        hot[:n_hot] = True
        flat = atoms.reshape(-1, 3)
        fmask = mask.reshape(-1)
        hc = flat[np.repeat(hot, 37) & fmask]
        hd = np.linalg.norm(flat[:, None, :] - hc[None, :, :], axis=-1).min(-1)
        ref_ep = np.where(fmask, hd, np.inf).reshape(mask.shape).min(-1) <= 10.0
        fast_ep = epitope_targeting.epitope_residues(atoms, mask, hot, 10.0)
        np.testing.assert_array_equal(fast_ep, ref_ep)

    # Check epitope cache reuse inside _filter_pass_cache
    binder = make_chain(12, (0.0, 0.0, 0.0), flags=int(ResidueFlags.DESIGN | ResidueFlags.CONTACT), aa_idx=0)
    target = make_chain(16, (0.0, 3.5, 0.0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE | ResidueFlags.HOTSPOT), aa_idx=2)
    # Make only first 4 target residues hotspots
    t_flags = np.asarray(target.flags).copy()
    t_flags[4:] &= np.uint8(~int(ResidueFlags.HOTSPOT) & 0xFF)
    target = target.replace(flags=jnp.asarray(t_flags))
    pae = jnp.asarray(rng.uniform(0.5, 25.0, (28, 28)).astype(np.float32))
    states = {"c": {"binder": binder, "target_c": target}, BINDER_ALONE: {"binder": binder}}
    preds = {
        "c": StructurePrediction({"binder": binder.replace(atoms=binder.atoms + 0.3), "target_c": target.replace(atoms=target.atoms + 0.1)}, {"pae": pae, "plddt": jnp.ones(28), "ptm": jnp.asarray(0.8), "iptm": jnp.asarray(0.7)}),
        BINDER_ALONE: StructurePrediction({"binder": binder.replace(atoms=binder.atoms + 0.7)}, {"plddt": jnp.ones(12)}),
    }

    ep_calls = []
    orig_ep = filters.epitope_residues
    monkeypatch.setattr(filters, "epitope_residues", lambda *a, **kw: (ep_calls.append(1), orig_ep(*a, **kw))[1])
    with accel.fast_kernels_context(True), filters._filter_pass_cache():
        off_fast = filters.off_epitope_contact_metric(states, preds, prediction_state="c", binder="binder", target="target_c")
        cnt_fast = filters.epitope_residues_contacted_metric(states, preds, prediction_state="c", binder="binder", target="target_c")
        ipae_fast = filters.ipae_metric(states, preds, prediction_state="c", binder="binder", target="target_c")
        brmsd_fast = filters.binder_rmsd_metric(states, preds, prediction_state="c", binder="binder")
        trmsd_fast = filters.target_rmsd_metric(states, preds, prediction_state="c", target="target_c")
        pack_fast = filters.framework_packing_metric(states, preds, prediction_state="c", binder="binder")
    assert len(ep_calls) == 1

    with accel.fast_kernels_context(False):
        off_ref = filters.off_epitope_contact_metric(states, preds, prediction_state="c", binder="binder", target="target_c")
        cnt_ref = filters.epitope_residues_contacted_metric(states, preds, prediction_state="c", binder="binder", target="target_c")
        ipae_ref = filters.ipae_metric(states, preds, prediction_state="c", binder="binder", target="target_c")
        brmsd_ref = filters.binder_rmsd_metric(states, preds, prediction_state="c", binder="binder")
        trmsd_ref = filters.target_rmsd_metric(states, preds, prediction_state="c", target="target_c")
        pack_ref = filters.framework_packing_metric(states, preds, prediction_state="c", binder="binder")

    assert off_fast == off_ref
    assert cnt_fast == cnt_ref
    assert abs(ipae_fast - ipae_ref) < 1e-6
    assert abs(brmsd_fast - brmsd_ref) < 1e-4
    assert abs(trmsd_fast - trmsd_ref) < 1e-4
    assert pack_fast == pack_ref


def test_csv_append_fast_path_and_schema_rewrite_fallback(tmp_path):
    csv_path = tmp_path / "metrics.csv"
    campaign_output.append_metric_row(str(csv_path), {"design": "d1", "length": 64, "i_pTM": 0.81})
    ino_before = os.stat(csv_path).st_ino
    campaign_output.append_metric_row(str(csv_path), {"design": "d2", "length": 64, "i_pTM": 0.85})
    assert os.stat(csv_path).st_ino == ino_before

    # Adding a new column falls back to full atomic rewrite
    campaign_output.append_metric_row(str(csv_path), {"design": "d3", "length": 64, "i_pTM": 0.90, "pTM": 0.77})
    with open(csv_path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["design"] for r in rows] == ["d1", "d2", "d3"]
    assert rows[2]["pTM"] == "0.77"
    assert rows[0]["pTM"] == ""

    # Missing trailing newline triggers safe rewrite
    raw = csv_path.read_bytes().rstrip(b"\r\n")
    csv_path.write_bytes(raw)
    campaign_output.append_metric_row(str(csv_path), {"design": "d4", "length": 64, "i_pTM": 0.79, "pTM": 0.65})
    with open(csv_path, newline="") as fh:
        rows2 = list(csv.DictReader(fh))
    assert [r["design"] for r in rows2] == ["d1", "d2", "d3", "d4"]


def test_async_candidate_postprocess_determinism_and_limit(monkeypatch, tmp_path):
    binder = make_chain(10, (0.0, 0.0, 0.0), flags=int(ResidueFlags.DESIGN), aa_idx=0)
    target = make_chain(12, (0.0, 3.2, 0.0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), aa_idx=4)
    fc = {"i_pTM": {"threshold": 0.5, "higher": True}, "pTM": {"threshold": 0.5, "higher": True}}
    settings = {
        "min_iptm_final": 0.5, "min_plddt_final": 0.5,
        "sequence_candidates": 4, "kept_sequences": 4, "enough_passing_sequences": 2,
        "save_failed_refolds": True, "save_binder_monomers": False,
        "filters": fc,
    }
    ds = BinderDesignSettings(
        targets=[TargetSettings("t1", None, "A")], binder=BinderSettings(lengths=(10, 10)),
        settings=settings, filters=filters.build_filters(fc, binder_chain="binder"),
        prepared_states=(PreparedTargetState("t1", "t1", None, "target", 1.0, "target_t1"),),
        binder_chains=("binder",), designed_binder_chain="binder",
    )

    class _FakeMPNN:
        def predict_candidates(self, states, candidate_count=1):
            base = next(iter(states.values()))
            out = []
            for i in range(candidate_count):
                b = base["binder"].replace(sequence=jax.nn.one_hot(jnp.full((10,), i % 10), 20))
                out.append({"t1": StructurePrediction({"binder": b, "target_t1": base["target_t1"]}, {})})
            return out

    class _FakeAF:
        def predict(self, states, model=None):
            res = {}
            for st, comp in states.items():
                aa0 = int(jnp.argmax(comp["binder"].sequence[0]))
                # Make candidate 0..3 take varying sleep times in filter? No, deterministic metrics.
                res[st] = StructurePrediction(comp, {"plddt": jnp.full(22, 0.9), "ptm": jnp.asarray(0.7 + 0.01 * aa0), "iptm": jnp.asarray(0.8 + 0.02 * aa0), "pae": jnp.full((22, 22), 3.0)})
            return res

    monkeypatch.setattr(_cuda_batched_val, "cuda_val_chunk_size", lambda *a, **kw: 1)
    results = {}
    for w in (0, 2):
        proj = tmp_path / f"w{w}"
        proj.mkdir()
        csv_path = str(proj / "candidates.csv")
        monkeypatch.setenv("TC2_CPU_POSTPROCESS_WORKERS", str(w))
        kept = MPNN_stage.redesign_and_validate_binders(
            {"binder": binder, "target_t1": target},
            _FakeAF(), _FakeMPNN(), ds, ("model_1_ptm",),
            binder="binder", target="target_t1", prediction_state="t1",
            target_states={"t1": {"binder": binder, "target_t1": target}},
            predicted_states={"t1": {"binder": binder, "target_t1": target}},
            candidates_csv=csv_path, project_folder=str(proj), design="d", design_hash="h",
        )
        with open(csv_path, newline="") as fh:
            rows = list(csv.DictReader(fh))
        results[w] = (kept, rows)

    assert len(results[0][0]) == 2 and len(results[2][0]) == 2
    assert [k.candidate_number for k in results[0][0]] == [k.candidate_number for k in results[2][0]]
    assert [r["design"] for r in results[0][1]] == [r["design"] for r in results[2][1]]
    assert [r["outcome"] for r in results[0][1]] == [r["outcome"] for r in results[2][1]]
    assert [r["Binder_Sequence"] for r in results[0][1]] == [r["Binder_Sequence"] for r in results[2][1]]


def test_async_serial_claim_ownership_and_no_early_stop_leak(monkeypatch, tmp_path):
    """Regression test for P0: no premature claim release while in-flight, and no next-claim leak on early stop."""
    binder = make_chain(10, (0.0, 0.0, 0.0), flags=int(ResidueFlags.DESIGN), aa_idx=0)
    target = make_chain(12, (0.0, 3.2, 0.0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), aa_idx=4)
    fc = {"i_pTM": {"threshold": 0.5, "higher": True}, "pTM": {"threshold": 0.5, "higher": True}}
    settings = {
        "min_iptm_final": 0.5, "min_plddt_final": 0.5,
        "sequence_candidates": 4, "kept_sequences": 4, "enough_passing_sequences": 1,
        "save_failed_refolds": False, "save_binder_monomers": False,
        "filters": fc,
    }
    ds = BinderDesignSettings(
        targets=[TargetSettings("t1", None, "A")], binder=BinderSettings(lengths=(10, 10)),
        settings=settings, filters=filters.build_filters(fc, binder_chain="binder"),
        prepared_states=(PreparedTargetState("t1", "t1", None, "target", 1.0, "target_t1"),),
        binder_chains=("binder",), designed_binder_chain="binder",
    )

    events: list[tuple[str, str]] = []
    in_flight_active: set[str] = set()

    def _claim(_proj, seq):
        events.append(("claim", seq))
        in_flight_active.add(seq)
        return False

    def _record(_proj, seq):
        events.append(("record", seq))
        in_flight_active.discard(seq)

    def _release(_proj, seq):
        events.append(("release", seq))
        assert seq not in in_flight_active, f"Premature release of in-flight claim {seq}"
        in_flight_active.discard(seq)

    class _FakeMPNN:
        def predict_candidates(self, states, candidate_count=1):
            base = next(iter(states.values()))
            return [
                {"t1": StructurePrediction({"binder": base["binder"].replace(sequence=jax.nn.one_hot(jnp.full((10,), i % 10), 20)), "target_t1": base["target_t1"]}, {})}
                for i in range(candidate_count)
            ]

    class _SlowAF:
        def predict(self, states, model=None):
            return {
                st: StructurePrediction(comp, {"plddt": jnp.full(22, 0.9), "ptm": jnp.asarray(0.8), "iptm": jnp.asarray(0.85), "pae": jnp.full((22, 22), 3.0)})
                for st, comp in states.items()
            }

    orig_compute = MPNN_stage._compute_candidate_artifacts

    def _slow_compute(**kwargs):
        time.sleep(0.05)
        return orig_compute(**kwargs)

    monkeypatch.setattr(MPNN_stage, "claim_redesigned_sequence", _claim)
    monkeypatch.setattr(MPNN_stage, "record_redesigned_sequence", _record)
    monkeypatch.setattr(MPNN_stage, "release_redesigned_sequence", _release)
    monkeypatch.setattr(MPNN_stage, "_compute_candidate_artifacts", _slow_compute)
    monkeypatch.setattr(_cuda_batched_val, "cuda_val_chunk_size", lambda *a, **kw: 1)
    monkeypatch.setenv("TC2_CPU_POSTPROCESS_WORKERS", "2")

    proj = tmp_path / "p0"
    proj.mkdir()
    kept = MPNN_stage.redesign_and_validate_binders(
        {"binder": binder, "target_t1": target},
        _SlowAF(), _FakeMPNN(), ds, ("model_1_ptm",),
        binder="binder", target="target_t1", prediction_state="t1",
        target_states={"t1": {"binder": binder, "target_t1": target}},
        predicted_states={"t1": {"binder": binder, "target_t1": target}},
        candidates_csv=str(proj / "candidates.csv"), project_folder=str(proj), design="d", design_hash="h",
    )
    assert len(kept) == 1
    assert [e for e in events if e[0] == "claim"] == [("claim", "A" * 10)]
    assert [e for e in events if e[0] == "record"] == [("record", "A" * 10)]
    assert [e for e in events if e[0] == "release"] == []
    assert not in_flight_active
