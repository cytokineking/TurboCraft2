# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Chain-aligned padding, symmetric/multitarget MPNN tying, domain boundaries, and scoring JIT parity."""
from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bindcraft import MPNN_stage, af2, protein_preparation
from bindcraft.filters import anchored_interface_tm_scores, interface_pae_directions, interface_pdae_metric, residue_confidence_tracks, tm_score_distance_scale
from bindcraft.loss import (
    binder_domain_ids,
    binder_domain_membership,
    multidomain_linker_residues,
    multidomain_loss,
)
from bindcraft.MPNN_stage import best_reachable_ensemble
from bindcraft.protein import ATOM_INDEX, Protein, ResidueFlags, StructurePrediction, has_residue_flag
from bindcraft.proteinmpnn import ProteinMPNNSequenceModel, _pad_tied_mpnn_complex, tied_chain_residue_groups
from bindcraft.settings import build_design_settings
from tests.conftest import make_chain, make_protein

_MPNN_WEIGHTS_DIR = str(Path(__file__).resolve().parent.parent / "bindcraft" / "weights" / "proteinmpnn" / "weights_neutral")


def _make_coords_protein(coords_ca: np.ndarray, resolved_ca: np.ndarray | None = None, flags: int = 0) -> Protein:
    n = len(coords_ca)
    atoms = np.zeros((n, len(ATOM_INDEX), 3), dtype=np.float32)
    mask = np.zeros((n, len(ATOM_INDEX)), dtype=bool)
    atoms[:, ATOM_INDEX["CA"]] = coords_ca
    mask[:, ATOM_INDEX["CA"]] = True if resolved_ca is None else np.asarray(resolved_ca, dtype=bool)
    return Protein(
        sequence=jnp.eye(20, dtype=jnp.float16)[np.arange(n) % 20],
        atoms=jnp.asarray(atoms, dtype=jnp.float32),
        atom_mask=jnp.asarray(mask),
        flags=jnp.full((n,), flags, dtype=jnp.uint8),
        residue_index=jnp.arange(n, dtype=jnp.int32),
    )


def _make_mpnn_protein(rng, length: int, flags: int, offset: np.ndarray) -> Protein:
    atoms = np.zeros((length, len(ATOM_INDEX), 3), dtype=np.float32)
    mask = np.zeros((length, len(ATOM_INDEX)), dtype=bool)
    for i in range(length):
        ca = offset + np.array([i * 1.5, np.sin(i * 0.5), np.cos(i * 0.5)], dtype=np.float32)
        for nm, delta in (("N", [-0.5, 0.2, 0.0]), ("CA", [0.0, 0.0, 0.0]), ("C", [0.5, -0.2, 0.0]), ("O", [0.5, -0.6, 0.2])):
            atoms[i, ATOM_INDEX[nm]] = ca + np.asarray(delta, dtype=np.float32)
            mask[i, ATOM_INDEX[nm]] = True
    seq = jax.nn.one_hot(jnp.asarray(rng.integers(0, 20, size=length), dtype=jnp.int32), 20, dtype=jnp.float16)
    return Protein(sequence=seq, atoms=jnp.asarray(atoms, jnp.float16), atom_mask=jnp.asarray(mask), flags=jnp.full((length,), flags, jnp.uint8), residue_index=jnp.arange(1, length + 1, dtype=jnp.int32))


@pytest.mark.parametrize("target_len,binder_len,expected_total,expected_binder", [(387, 70, 480, 93), (547, 70, 640, 93), (387, 509, 896, 509)])
def test_complex_aligned_padding_single_designed_chain(target_len, binder_len, expected_total, expected_binder):
    padded = af2.padded_prediction_complex(
        {"binder": make_protein(binder_len, flags=int(ResidueFlags.DESIGN), seed=1), "target_complex": make_protein(target_len, flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), seed=2)},
        bucket_size=32,
        target_pad_length=0,
    )
    assert sum(len(p) for p in padded.values()) == expected_total
    assert len(padded["binder"]) == expected_binder and len(padded["target_complex"]) == target_len


def test_symmetric_and_overlapping_multistate_shared_chain_padding():
    sym = af2.padded_prediction_complex(
        {"binder_0": make_protein(70, flags=int(ResidueFlags.DESIGN), seed=1), "binder_1": make_protein(70, flags=int(ResidueFlags.DESIGN), seed=2), "target_complex": make_protein(115, flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), seed=3)},
        bucket_size=32,
        target_pad_length=0,
    )
    assert len(sym["binder_0"]) == len(sym["binder_1"]) == 96 and sum(len(p) for p in sym.values()) == 320

    x, y, z = (make_protein(50, flags=int(ResidueFlags.DESIGN), seed=i) for i in (1, 2, 3))
    t, u = (make_protein(23, flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), seed=i) for i in (4, 5))
    padded = af2.pad_design_chains({"s1": {"x": x, "t": t}, "s2": {"x": x, "u": u}, "s3": {"y": y, "z": z, "t": t}}, bucket_size=32, target_pad_length=0)
    assert len(padded["s1"]["x"]) == len(padded["s2"]["x"]) == 64
    assert len(padded["s1"]["t"]) == len(padded["s3"]["t"]) == 32
    assert all(sum(len(p) for p in comp.values()) % 32 == 0 for comp in padded.values())


def test_tied_multitarget_holds_all_copies_and_never_ties_target():
    all_held = jnp.full((70,), int(ResidueFlags.DESIGN | ResidueFlags.TEMPLATE), dtype=jnp.uint8)
    b0_a = make_chain(70, (0, 0, 0), flags=int(ResidueFlags.DESIGN)).replace(flags=all_held)
    b1_a = make_chain(70, (0, 2, 0), flags=int(ResidueFlags.DESIGN)).replace(flags=all_held)
    t_a = make_chain(100, (0, 1, 0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE))
    b0_b = make_chain(70, (0, 0, 0), flags=int(ResidueFlags.DESIGN))
    b1_b = make_chain(70, (0, 20, 0), flags=int(ResidueFlags.DESIGN))
    t_b = make_chain(125, (0, 100, 0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE))
    tie_group = ("binder_0", "binder_1")
    redesign_states = MPNN_stage.prepare_multitarget_redesign(
        {"A": {"binder_0": b0_a, "binder_1": b1_a, "target_A": t_a}, "B": {"binder_0": b0_b, "binder_1": b1_b, "target_B": t_b}},
        binder="binder_0",
        settings={"redesign_interface": False, "binder_scaffold": "dummy.pdb"},
        multi_chain_binder=tie_group,
    )
    for st in ("A", "B"):
        for ch in tie_group:
            assert bool((~has_residue_flag(redesign_states[st][ch].flags, ResidueFlags.DESIGN)).all())

    separated = {f"{ch}.{st}": prot for st in ("A", "B") for ch, prot in redesign_states[st].items()}
    decode_groups = (("binder_0.A", "binder_0.B", "binder_1.A", "binder_1.B"),)
    padded = _pad_tied_mpnn_complex(separated, bucket_size=32, target_pad_length=128, chain_groups=decode_groups)
    chain_names = tuple(sorted(padded))
    chain_lengths = tuple(len(padded[n]) for n in chain_names)
    chain_true = tuple(len(separated[n]) for n in chain_names)
    assert chain_lengths == (128,) * 6
    tied = tied_chain_residue_groups(chain_names, chain_lengths, decode_groups, chain_true_lengths=chain_true)
    target_start = sum(chain_lengths[:4])
    non_singleton = [g for g in tied if len(set(g)) > 1]
    assert len(non_singleton) == 70
    assert all(row < target_start for g in non_singleton for row in g)


def test_tied_validation_rejects_mismatched_lengths_and_overlaps():
    with pytest.raises(ValueError, match="mismatched unpadded lengths"):
        tied_chain_residue_groups(("binder_0.A", "binder_0.B", "target_A.A"), (96, 96, 128), (("binder_0.A", "binder_0.B"),), chain_true_lengths=(70, 69, 100))
    with pytest.raises(ValueError, match="exceeds padded length"):
        tied_chain_residue_groups(("binder_0.A", "binder_0.B"), (64, 96), (("binder_0.A", "binder_0.B"),), chain_true_lengths=(70, 70))
    with pytest.raises(ValueError, match="overlapping MPNN tie groups"):
        _pad_tied_mpnn_complex(
            {"a": make_chain(70, (0, 0, 0), flags=int(ResidueFlags.DESIGN)), "b": make_chain(70, (0, 0, 0), flags=int(ResidueFlags.DESIGN)), "c": make_chain(70, (0, 0, 0), flags=int(ResidueFlags.DESIGN))},
            bucket_size=32, target_pad_length=0, chain_groups=(("a", "b"), ("b", "c")),
        )
    with pytest.raises(ValueError, match="mismatched lengths"):
        MPNN_stage.prepare_multitarget_redesign(
            {
                "A": {"binder_0": make_chain(70, (0, 0, 0), flags=int(ResidueFlags.DESIGN)), "target_A": make_chain(100, (0, 0, 0), flags=int(ResidueFlags.TEMPLATE))},
                "B": {"binder_0": make_chain(69, (0, 0, 0), flags=int(ResidueFlags.DESIGN)), "target_B": make_chain(125, (0, 0, 0), flags=int(ResidueFlags.TEMPLATE))},
            },
            binder="binder_0",
            settings={"redesign_interface": True},
        )


def test_multidomain_129aa_design_and_mpnn_domain_boundaries_match(monkeypatch):
    expected_ids = binder_domain_ids(129, seed=0)
    bucket_ids = binder_domain_ids(160, seed=0)
    assert expected_ids.count(0) == 60 and bucket_ids.count(0) == 77
    ds = build_design_settings({"modality": "multidomain", "binder_lengths": [129, 129], "weights_multidomain": 1.25, "length_bucket_size": 32, "redesign_interface": True, "mpnn_fix_linker": True})
    target = make_chain(100, (0, 200, 0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE))
    monkeypatch.setattr(protein_preparation.jax.random, "randint", lambda *a, **kw: jnp.asarray(0, dtype=jnp.int32))
    states, _, losses = protein_preparation.initialize_design_trajectory(ds, jax.random.PRNGKey(0), targets={"t": target})
    design_domain_ids = losses["multidomain"].function.keywords["domain_ids"]
    assert design_domain_ids == expected_ids

    unpadded = states["t"]["binder"]
    padded = unpadded.padded_to(160)
    pae_129 = np.full((129, 129), 25.0, dtype=np.float32)
    pae_129[:60, :60] = pae_129[60:, 60:] = 3.0
    pae_129[57:63, :] = pae_129[:, 57:63] = 10.0
    pae_129_j = jnp.asarray(pae_129)
    full_129 = jnp.full((229, 229), 25.0, jnp.float32).at[:129, :129].set(pae_129_j)
    full_160 = jnp.full((260, 260), 25.0, jnp.float32).at[:160, :160].set(jnp.pad(pae_129_j, ((0, 31), (0, 31)), constant_values=25.0))
    expected_linker = np.asarray(multidomain_linker_residues(ds.settings, unpadded, pae_129_j, seed=0, domain_ids=design_domain_ids), dtype=bool)
    held_unpadded = np.asarray(MPNN_stage.imposed_residues(ds.settings, states["t"], binder="binder", chain="binder", target="target_t", design_pae=full_129, trajectory_seed=0), dtype=bool)
    held_padded = np.asarray(MPNN_stage.imposed_residues(ds.settings, {"binder": padded, "target_t": target}, binder="binder", chain="binder", target="target_t", design_pae=full_160, trajectory_seed=0), dtype=bool)
    assert expected_linker[57:63].all() and not expected_linker[74:80].any()
    np.testing.assert_array_equal(held_unpadded, expected_linker)
    np.testing.assert_array_equal(held_padded[:129], expected_linker)
    assert not held_padded[129:].any()

    mem_u = np.asarray(binder_domain_membership(unpadded, design_domain_ids, 2))
    mem_p = np.asarray(binder_domain_membership(padded, design_domain_ids, 2))
    np.testing.assert_array_equal(mem_p[:129], mem_u)
    np.testing.assert_array_equal(mem_p[129:], np.zeros((31, 2), dtype=np.float32))
    d129, d160 = jnp.zeros((229, 229, 64), jnp.float32), jnp.zeros((260, 260, 64), jnp.float32)
    su = {"t": {"binder": unpadded, "target_t": target}}
    sp = {"t": {"binder": padded, "target_t": target}}
    np.testing.assert_allclose(
        float(multidomain_loss(sp, {"t": StructurePrediction(sp["t"], {"pae": full_160, "distogram": d160})}, prediction_state="t", domain_ids=design_domain_ids)),
        float(multidomain_loss(su, {"t": StructurePrediction(su["t"], {"pae": full_129, "distogram": d129})}, prediction_state="t", domain_ids=design_domain_ids)),
        rtol=1e-5, atol=1e-5,
    )


def test_numeric_target_name_preserves_multichain_binder_identity():
    states = {
        "0": {"binder_0": make_protein(10, flags=int(ResidueFlags.DESIGN)), "binder_1": make_protein(10, flags=int(ResidueFlags.DESIGN)), "target_0": make_protein(20)},
        "1": {"binder_0": make_protein(10, flags=int(ResidueFlags.DESIGN)), "binder_1": make_protein(10, flags=int(ResidueFlags.DESIGN)), "target_1": make_protein(22)},
    }
    sn = af2.canonical_state_names(states)
    cn = af2.canonical_chain_names(states, sn)
    assert cn["binder_0"] == "binder_0" and cn["binder_1"] == "binder_1"
    assert cn["target_0"] == "target_state_0" and cn["target_1"] == "target_state_1"
    renamed = af2.renamed_protein_states(states, sn, cn)
    c_names = tuple(sorted(renamed["state_0"]))
    c_lens = tuple(len(renamed["state_0"][n]) for n in c_names)
    eids = np.asarray(af2.residue_entity_ids(c_names, c_lens, (("binder_0", "binder_1"),)))
    assert eids[0] == eids[10] and eids[0] != eids[20]
    with pytest.raises(ValueError, match="non-invertible"):
        af2.canonical_chain_names({"0": {"target_0": make_protein(5)}, "1": {"target_0": make_protein(5)}}, af2.canonical_state_names({"0": {}, "1": {}}))


def test_mpnn_compile_only_zero_retrace_and_bit_exact_parity():
    rng = np.random.default_rng(7)
    binder = _make_mpnn_protein(rng, 24, int(ResidueFlags.DESIGN), np.zeros(3, np.float32))
    target = _make_mpnn_protein(rng, 36, int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), np.array([5.0, 1.0, 0.0], np.float32))
    states = {"complex": {"binder": binder, "target_complex": target}}
    seed_key = jax.random.PRNGKey(1234)
    ref_m = ProteinMPNNSequenceModel(data_dir=_MPNN_WEIGHTS_DIR, key=seed_key, variant="negative")
    cand_m = ProteinMPNNSequenceModel(data_dir=_MPNN_WEIGHTS_DIR, key=seed_key, variant="negative")
    traces = [0]
    orig = cand_m.mpnn_sampler.apply
    cand_m.mpnn_sampler = cand_m.mpnn_sampler._replace(apply=lambda *a, **kw: (traces.__setitem__(0, traces[0] + 1), orig(*a, **kw))[1])
    key_before = np.asarray(cand_m.key).copy()
    assert cand_m.compile_candidates(states, candidate_count=4) is True
    assert traces[0] == 1
    np.testing.assert_array_equal(np.asarray(cand_m.key), key_before)
    ref_out = ref_m.predict_candidates(states, candidate_count=4)
    cand_out = cand_m.predict_candidates(states, candidate_count=4)
    assert traces[0] == 1
    for r, c in zip(ref_out, cand_out):
        np.testing.assert_array_equal(np.asarray(r["complex"].protein_complex["binder"].sequence), np.asarray(c["complex"].protein_complex["binder"].sequence))


def test_scoring_interface_pdae_and_best_reachable_parity():
    rng = np.random.default_rng(2)
    b = _make_coords_protein(rng.normal(0, 6, (63, 3)).astype(np.float32), rng.random(63) > 0.1, int(ResidueFlags.DESIGN))
    t = _make_coords_protein(rng.normal(4, 6, (115, 3)).astype(np.float32), rng.random(115) > 0.1, int(ResidueFlags.TEMPLATE))
    comp = {"binder": b, "target": t}
    pae = jnp.asarray(rng.uniform(0.5, 25.0, (178, 178)).astype(np.float32))
    plddt = jnp.asarray(rng.uniform(0.4, 0.99, (178,)).astype(np.float32))
    preds = {"complex": StructurePrediction(comp, {"pae": pae, "plddt": plddt})}
    directions = interface_pae_directions(preds, "complex", "binder", "target", 8.0)
    assert directions is not None
    expected_scores = []
    for p, c in directions:
        got = np.asarray(anchored_interface_tm_scores(p, c))
        cnt = c.sum(-1).astype(jnp.float32)
        ref = np.asarray(jnp.where(c, 1.0 / (1.0 + (p / tm_score_distance_scale(cnt)[:, None]) ** 2), 0.0).sum(-1) / jnp.maximum(cnt, 1.0))
        np.testing.assert_allclose(got, ref, atol=1e-6, rtol=0)
        expected_scores.append(float(ref.max()))
    assert abs(interface_pdae_metric({}, preds, "complex", "binder", "target", 8.0) - max(expected_scores)) <= 1e-6
    assert "i_pDAE" in residue_confidence_tracks(preds, "complex", "binder", "target", 8.0)

    # best_reachable_ensemble parity and metric filtering
    mp = {
        "m1": {"complex": StructurePrediction(comp, {"plddt": plddt, "ptm": jnp.asarray(0.71), "iptm": jnp.asarray(0.64), "distogram": jnp.zeros((178, 178, 64))})},
        "m2": {"complex": StructurePrediction(comp, {"plddt": plddt, "ptm": jnp.asarray(0.78), "iptm": jnp.asarray(0.69)})},
    }
    got = best_reachable_ensemble(mp, 3, True, metric_names={"iptm"}, state_names={"complex"})
    assert list(got.keys()) == ["complex"] and list(got["complex"].metrics.keys()) == ["iptm"]
    np.testing.assert_allclose(np.asarray(got["complex"].metrics["iptm"]), np.float32((0.64 + 0.69 + 1.0) / 3.0), atol=1e-6)


def test_design_residue_count_matches_single_pad_without_double_padding(monkeypatch):
    target_115 = make_chain(115, (0, 0, 0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE))
    monkeypatch.setattr(protein_preparation, "prepare_targets", lambda *_a, **_kw: {"t": target_115})
    assert protein_preparation.design_residue_count({"binder_lengths": [141, 141], "length_bucket_size": 16, "copies": 1}) == 256
    assert protein_preparation.design_residue_count({"binder_lengths": [141, 141], "length_bucket_size": 32, "copies": 1}) == 256
    # Multi-copy keeps per-copy padding matching af2.padded_prediction_complex.
    assert protein_preparation.design_residue_count({"binder_lengths": [70, 70], "length_bucket_size": 32, "copies": 2}) == 320
    # Monomer (no target) pads once.
    monkeypatch.setattr(protein_preparation, "prepare_targets", lambda *_a, **_kw: {})
    assert protein_preparation.design_residue_count({"binder_lengths": [141, 141], "length_bucket_size": 16, "copies": 1}) == 144
