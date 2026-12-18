"""CPU-only unit and mocked-subprocess tests for optional Mol-1 validation & ranking."""
from __future__ import annotations

import csv
import json
import math
import os
import stat
import subprocess
import sys
from pathlib import Path

import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_synthetic_cif(
    path: Path,
    chain_specs: list[tuple[str, str, np.ndarray]],
    *,
    bindcraft_meta: dict[str, str] | None = None,
) -> Path:
    """Write a valid minimal mmCIF with N/CA/C backbone atoms for each `(chain_id, seq, ca_coords)`."""
    one_to_three = {
        "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
        "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
        "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
        "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
    }
    atoms_n = sum(len(seq) * 3 for _, seq, _ in chain_specs)
    arr = struc.AtomArray(atoms_n)
    coords = np.zeros((atoms_n, 3), dtype=np.float32)
    atom_names, res_names, res_ids, chain_ids, elements = [], [], [], [], []
    idx = 0
    for ch, seq, ca_arr in chain_specs:
        assert len(seq) == len(ca_arr)
        for r_i, (aa, ca) in enumerate(zip(seq, ca_arr), start=1):
            rname = one_to_three[aa]
            for aname, elem, offset in (
                ("N", "N", np.array([-1.2, 0.0, 0.0])),
                ("CA", "C", np.array([0.0, 0.0, 0.0])),
                ("C", "C", np.array([1.2, 0.0, 0.0])),
            ):
                coords[idx] = ca + offset
                atom_names.append(aname)
                res_names.append(rname)
                res_ids.append(r_i)
                chain_ids.append(ch)
                elements.append(elem)
                idx += 1
    arr.coord = coords
    arr.atom_name = np.asarray(atom_names)
    arr.res_name = np.asarray(res_names)
    arr.res_id = np.asarray(res_ids)
    arr.chain_id = np.asarray(chain_ids)
    arr.element = np.asarray(elements)

    cif = pdbx.CIFFile()
    pdbx.set_structure(cif, arr, data_block="model")
    if bindcraft_meta:
        cif["model"]["bindcraft"] = pdbx.CIFCategory({k: str(v) for k, v in bindcraft_meta.items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    cif.write(str(path))
    return path


def _make_helix_coords(length: int, origin: tuple[float, float, float]) -> np.ndarray:
    t = np.arange(length, dtype=np.float64)
    ox, oy, oz = origin
    return np.stack(
        [
            ox + 2.3 * np.cos(t * 1.7),
            oy + 2.3 * np.sin(t * 1.7),
            oz + 1.5 * t,
        ],
        axis=-1,
    )


def _rotation_matrix_z(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. JAX-free import, package discovery, settings, CLI & design_hash parity
# ---------------------------------------------------------------------------

def test_standalone_mol1_modules_do_not_import_jax():
    code = (
        "import sys; "
        "import bindcraft._scaffold_edits, bindcraft.campaign_log, bindcraft.campaign_output, "
        "bindcraft.rank, bindcraft._mol1_inputs, bindcraft._mol1, bindcraft.mol1_rank; "
        "assert 'jax' not in sys.modules, f'unexpected jax import: {list(k for k in sys.modules if k.startswith(\"jax\"))}'; "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "OK"


def test_public_api_has_no_shadowed_names():
    import bindcraft
    assert bindcraft.shadowed_names() == {}


def test_mol1_property_preset_and_cli_discovery():
    from bindcraft import cli
    from bindcraft.settings import load_settings

    flags = cli.design_property_flags()
    assert flags.get("--mol1") == "mol1"
    assert cli.COMMAND_MODULES.get("mol1-rank") == "mol1_rank"

    paths, assignments = cli.split_campaign_presets(["examples/pdl1.json", "--mol1"])
    assert paths == ["examples/pdl1.json"]
    assert "mol1=true" in assignments

    cfg = load_settings({"mol1": True})
    assert cfg["mol1"] is True
    assert cfg["mol1_recycles"] == 19
    assert cfg["mol1_samples"] == 5
    assert cfg["mol1_steps"] == 200
    assert cfg["mol1_seed"] == 101
    assert cfg["mol1_max_rmsd"] == 2.5
    assert cfg["mol1_msa"] is True
    assert cfg["mol1_msa_server"] == ""


def test_mol1_settings_do_not_change_bc2_design_hash():
    from bindcraft.design_identity import design_hash
    from bindcraft.settings import load_settings

    base = load_settings({"target": "hPDL1", "binder_lengths": [80, 80]})
    with_mol1 = load_settings(
        {
            "target": "hPDL1",
            "binder_lengths": [80, 80],
            "mol1": True,
            "mol1_recycles": 9,
            "mol1_samples": 3,
            "mol1_max_rmsd": 3.0,
            "mol1_msa": False,
            "mol1_msa_server": "https://msa.example.org",
            "mol1_binary": "/opt/bin/cf-af3",
        }
    )
    h1, _ = design_hash(base, {"binder_length": 80, "trajectory_seed": 42})
    h2, _ = design_hash(with_mol1, {"binder_length": 80, "trajectory_seed": 42})
    assert h1 == h2


def test_preflight_mol1_validation(tmp_path):
    from bindcraft._mol1 import preflight_mol1

    with pytest.raises(ValueError, match="not found"):
        preflight_mol1({"mol1": True, "mol1_binary": str(tmp_path / "missing_cf_af3")})

    bogus = tmp_path / "not_cf_af3"
    bogus.write_text("#!/bin/sh\necho 'unrelated tool'\nexit 0\n")
    bogus.chmod(bogus.stat().st_mode | stat.S_IEXEC)
    with pytest.raises(ValueError, match="--model"):
        preflight_mol1({"mol1": True, "mol1_binary": str(bogus)})

    fake = tmp_path / "cf-af3"
    fake.write_text("#!/bin/sh\necho 'cf-af3 --model=mol1'\nexit 0\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    assert preflight_mol1({"mol1": True, "mol1_binary": str(fake)}) == str(fake.resolve())

    with pytest.raises(ValueError, match="weights directory"):
        preflight_mol1({"mol1": True, "mol1_binary": str(fake), "mol1_weights_dir": str(tmp_path / "no_weights")})
    wdir = tmp_path / "weights"
    wdir.mkdir()
    assert preflight_mol1({"mol1": True, "mol1_binary": str(fake), "mol1_weights_dir": str(wdir)}) == str(fake.resolve())

    with pytest.raises(ValueError, match="mol1_recycles"):
        preflight_mol1({"mol1": True, "mol1_binary": str(fake), "mol1_recycles": -1})
    with pytest.raises(ValueError, match="mol1_samples"):
        preflight_mol1({"mol1": True, "mol1_binary": str(fake), "mol1_samples": 0})
    with pytest.raises(ValueError, match="mol1_msa_server"):
        preflight_mol1({"mol1": True, "mol1_binary": str(fake), "mol1_msa": True, "mol1_msa_server": "ftp://bad"})
    assert preflight_mol1(
        {"mol1": True, "mol1_binary": str(fake), "mol1_msa": False, "mol1_msa_server": "ftp://ignored"}
    ) == str(fake.resolve())


# ---------------------------------------------------------------------------
# 2. Framework-only scaffold template stripping (`!` kept vs `DESIGN` stripped)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "modality,expected_chains,expected_kept_sample,expected_stripped_sample",
    [
        ("VHH", ["A"], {1, 26, 34, 51, 58, 95, 96, 127}, {27, 33, 35, 37, 45, 52, 57, 100, 114}),
        ("scFv", ["H", "L"], {("H", 26), ("H", 51), ("H", 60), ("H", 95), ("L", 24), ("L", 50), ("L", 56)}, {("H", 31), ("H", 52), ("H", 72), ("H", 99), ("H", 106), ("L", 30), ("L", 91)}),
        ("Fab", ["H", "L"], {("H", 26), ("H", 51), ("H", 221), ("L", 50), ("L", 56), ("L", 213)}, {("H", 31), ("H", 72), ("H", 100), ("L", 30), ("L", 91)}),
        ("ARP", ["A"], {13, 24, 43, 57, 76, 169}, {16, 19, 20, 23, 44, 48, 53, 77, 81, 143, 147, 156}),
    ],
)
def test_framework_template_strips_design_and_keeps_held_bang_spans(
    tmp_path, modality, expected_chains, expected_kept_sample, expected_stripped_sample
):
    from bindcraft._mol1_inputs import build_framework_template_cif, parse_design_edit_positions, read_structure_chains
    from bindcraft.protein import ResidueFlags, scaffold_edit_spans

    cfg = json.loads((REPO_ROOT / "settings" / "modality" / f"{modality}.json").read_text())
    scaffold_path = str(REPO_ROOT / cfg["binder_scaffold"])
    edits = cfg["mutate_positions"]

    # Verify exact parity between JAX-free parser and bindcraft.protein.scaffold_edit_spans.
    for ch in expected_chains:
        expected_design = set()
        for start, end, _, flags in scaffold_edit_spans(edits, ch):
            if flags & ResidueFlags.DESIGN:
                expected_design.update(range(start, end + 1))
        assert parse_design_edit_positions(edits, ch) == expected_design

    fw_cif, kept_chains = build_framework_template_cif(scaffold_path, edits, str(tmp_path))
    assert kept_chains == expected_chains
    chains_map = read_structure_chains(fw_cif)
    assert list(chains_map.keys()) == expected_chains

    if len(expected_chains) == 1:
        ch = expected_chains[0]
        res_set = set(chains_map[ch].res_ids)
        assert expected_kept_sample <= res_set
        assert res_set.isdisjoint(expected_stripped_sample)
    else:
        for ch, res_id in expected_kept_sample:
            assert res_id in set(chains_map[ch].res_ids)
        for ch, res_id in expected_stripped_sample:
            assert res_id not in set(chains_map[ch].res_ids)


# ---------------------------------------------------------------------------
# 3. Modality-aware Mol1JobSpec & cf-af3 CLI / cyclic JSON builder
# ---------------------------------------------------------------------------

def test_job_builder_modalities(tmp_path):
    from bindcraft._mol1 import build_cf_af3_command
    from bindcraft._mol1_inputs import build_mol1_job_spec

    t_seq1 = "ACDEFGHIKLMNPQRSTVWY"
    t_seq2 = "MNPQRSTVWYACDEFGHIKL"
    b_seq1 = "GGGGAAAALLLLVVVV"
    b_seq2 = "SSSSPPPPTTTTYYYY"

    # Single-chain target + de novo binder -> Slot 0 only
    t1_cif = _write_synthetic_cif(tmp_path / "t1.cif", [("A", t_seq1, _make_helix_coords(len(t_seq1), (0, 0, 0)))])
    des1 = _write_synthetic_cif(
        tmp_path / "des1.cif",
        [
            ("A", t_seq1, _make_helix_coords(len(t_seq1), (0, 0, 0))),
            ("B", b_seq1, _make_helix_coords(len(b_seq1), (15, 0, 0))),
        ],
        bindcraft_meta={"target_chains": "A", "binder_chains": "B"},
    )
    spec_denovo = build_mol1_job_spec(
        design="des1",
        state_name="",
        is_detarget=False,
        reference_cif=str(des1),
        binder_sequence_fallback="",
        target_entry={"name": "T1", "target_path": str(t1_cif), "chains": "A", "weight": 1.0, "objective": "target"},
        settings={},
        templates_dir=str(tmp_path / "tpl"),
    )
    assert spec_denovo.target_chain_indices == (0,)
    assert spec_denovo.binder_chain_indices == (1,)
    assert spec_denovo.template_arg == f"{t1_cif.resolve()}:A@0"
    cmd = build_cf_af3_command("/bin/cf-af3", spec_denovo, str(tmp_path / "out.cif"))
    assert "--defaults" not in cmd
    assert "--model=mol1" in cmd
    assert "--recycles=19" in cmd
    assert "--samples=5" in cmd
    assert f"--template={t1_cif.resolve()}:A@0" in cmd

    # Multi-chain target (hIL2R-style A,B) + 2-chain scFv binder -> Slot 0 (`+`), Slot 1 (`+`), comma-separated
    t2_cif = _write_synthetic_cif(
        tmp_path / "t2.cif",
        [
            ("A", t_seq1, _make_helix_coords(len(t_seq1), (0, 0, 0))),
            ("B", t_seq2, _make_helix_coords(len(t_seq2), (0, 20, 0))),
        ],
    )
    des_scfv = _write_synthetic_cif(
        tmp_path / "des_scfv.cif",
        [
            ("A", t_seq1, _make_helix_coords(len(t_seq1), (0, 0, 0))),
            ("B", t_seq2, _make_helix_coords(len(t_seq2), (0, 20, 0))),
            ("C", b_seq1, _make_helix_coords(len(b_seq1), (18, 0, 0))),
            ("D", b_seq2, _make_helix_coords(len(b_seq2), (18, 20, 0))),
        ],
        bindcraft_meta={"target_chains": "A,B", "binder_chains": "C,D"},
    )
    scfv_cfg = json.loads((REPO_ROOT / "settings" / "modality" / "scFv.json").read_text())
    scfv_cfg["binder_scaffold"] = str(REPO_ROOT / scfv_cfg["binder_scaffold"])
    spec_scfv = build_mol1_job_spec(
        design="des_scfv",
        state_name="",
        is_detarget=False,
        reference_cif=str(des_scfv),
        binder_sequence_fallback="",
        target_entry={"name": "hIL2R", "target_path": str(t2_cif), "chains": "A,B", "weight": 1.0, "objective": "target"},
        settings=scfv_cfg,
        templates_dir=str(tmp_path / "tpl"),
    )
    assert spec_scfv.target_chain_indices == (0, 1)
    assert spec_scfv.binder_chain_indices == (2, 3)
    slot0, slot1 = spec_scfv.template_arg.split(",")
    assert slot0 == f"{t2_cif.resolve()}:A@0+{t2_cif.resolve()}:B@1"
    assert ":H@2+" in slot1 and ":L@3" in slot1

    # Homo-oligomer binder bound to target (3 copies + 1 target)
    des_oligo = _write_synthetic_cif(
        tmp_path / "des_oligo.cif",
        [
            ("A", t_seq1, _make_helix_coords(len(t_seq1), (0, 0, 0))),
            ("B", b_seq1, _make_helix_coords(len(b_seq1), (15, 0, 0))),
            ("C", b_seq1, _make_helix_coords(len(b_seq1), (15, 10, 0))),
            ("D", b_seq1, _make_helix_coords(len(b_seq1), (15, 20, 0))),
        ],
        bindcraft_meta={"target_chains": "A", "binder_chains": "B,C,D"},
    )
    spec_oligo = build_mol1_job_spec(
        design="des_oligo",
        state_name="",
        is_detarget=False,
        reference_cif=str(des_oligo),
        binder_sequence_fallback="",
        target_entry={"name": "T1", "target_path": str(t1_cif), "chains": "A", "weight": 1.0, "objective": "target"},
        settings={"copies": 3},
        templates_dir=str(tmp_path / "tpl"),
    )
    assert spec_oligo.target_chain_indices == (0,)
    assert spec_oligo.binder_chain_indices == (1, 2, 3)
    assert len(spec_oligo.all_sequences) == 4
    assert spec_oligo.template_arg == f"{t1_cif.resolve()}:A@0"

    # Cyclic peptide -> AF3 job JSON with bondedAtomPairs + shared Slot 0 `--template` (works for multi-chain & non-1-indexed PDBs)
    from bindcraft._mol1_inputs import build_cyclic_job_json

    spec_cyc = build_mol1_job_spec(
        design="des_cyc",
        state_name="",
        is_detarget=False,
        reference_cif=str(des1),
        binder_sequence_fallback="",
        target_entry={"name": "T1", "target_path": str(t1_cif), "chains": "A", "weight": 1.0, "objective": "target"},
        settings={"cyclize_peptide": True},
        templates_dir=str(tmp_path / "tpl"),
    )
    assert spec_cyc.cyclize_peptide is True
    assert spec_cyc.template_arg == f"{t1_cif.resolve()}:A@0"
    payload = build_cyclic_job_json(spec_cyc, 101)
    assert payload["dialect"] == "alphafold3"
    assert payload["bondedAtomPairs"] == [[["B", 1, "N"], ["B", len(b_seq1), "C"]]]
    assert payload["sequences"][0]["protein"]["templates"] == []
    assert payload["sequences"][1]["protein"]["templates"] == []
    cyc_cmd = build_cf_af3_command("/bin/cf-af3", spec_cyc, str(tmp_path / "cyc.cif"), job_json_path="/tmp/job.json")
    assert "--job=/tmp/job.json" in cyc_cmd
    assert f"--template={t1_cif.resolve()}:A@0" in cyc_cmd

    # Cyclic peptide against multi-chain target preserves `+`-joined Slot 0 geometry
    des_cyc_multi = _write_synthetic_cif(
        tmp_path / "des_cyc_multi.cif",
        [
            ("A", t_seq1, _make_helix_coords(len(t_seq1), (0, 0, 0))),
            ("B", t_seq2, _make_helix_coords(len(t_seq2), (0, 20, 0))),
            ("C", b_seq1, _make_helix_coords(len(b_seq1), (15, 0, 0))),
        ],
        bindcraft_meta={"target_chains": "A,B", "binder_chains": "C"},
    )
    spec_cyc_multi = build_mol1_job_spec(
        design="des_cyc_multi",
        state_name="",
        is_detarget=False,
        reference_cif=str(des_cyc_multi),
        binder_sequence_fallback="",
        target_entry={"name": "T2", "target_path": str(t2_cif), "chains": "A,B", "weight": 1.0, "objective": "target"},
        settings={"cyclize_peptide": True},
        templates_dir=str(tmp_path / "tpl"),
    )
    assert spec_cyc_multi.template_arg == f"{t2_cif.resolve()}:A@0+{t2_cif.resolve()}:B@1"
    payload_multi = build_cyclic_job_json(spec_cyc_multi, 101)
    assert payload_multi["bondedAtomPairs"] == [[["C", 1, "N"], ["C", len(b_seq1), "C"]]]
    assert all(s["protein"]["templates"] == [] for s in payload_multi["sequences"])

    # FASTA / disordered target -> no target template, validated crop sequence kept from .cif
    idr_fa = tmp_path / "dynorphin.fasta"
    idr_fa.write_text(">dyn\nYGGFLRRIRPKLK\n")
    spec_idr = build_mol1_job_spec(
        design="des_idr",
        state_name="",
        is_detarget=False,
        reference_cif=str(des1),
        binder_sequence_fallback="",
        target_entry={"name": "dyn", "target_path": str(idr_fa), "chains": "A", "weight": 1.0, "objective": "target"},
        settings={},
        templates_dir=str(tmp_path / "tpl"),
    )
    assert spec_idr.template_arg == ""
    assert spec_idr.target_template_source == "none"
    assert spec_idr.target_sequences == (t_seq1,)


# ---------------------------------------------------------------------------
# 4. Multi-chain `chain_pair_iptm` / `chain_pair_pae_min` parsing & pLDDT scale
# ---------------------------------------------------------------------------

def test_parse_summary_excludes_intra_target_and_vh_vl_pairs():
    from bindcraft._mol1 import parse_single_summary_confidences

    # 2 target chains (0, 1) + 2 scFv binder chains (2=H, 3=L).
    # Intra-target (0,1)=0.98 and intra-binder VH-VL (2,3)=0.97 must be ignored.
    # Binder H (2) strongly contacts Target A (0) at 0.86 (contact=0.95); other T x B pairs are non-contacting (contact=0).
    data = {
        "ptm": 0.91,
        "iptm": 0.94,  # inflated by T-T and H-L
        "chain_pair_iptm": [
            [0.99, 0.98, 0.86, 0.25],
            [0.98, 0.99, 0.20, 0.15],
            [0.86, 0.20, 0.99, 0.97],
            [0.25, 0.15, 0.97, 0.99],
        ],
        "chain_pair_max_contact": [
            [1.0, 0.99, 0.95, 0.0],
            [0.99, 1.0, 0.0, 0.0],
            [0.95, 0.0, 1.0, 0.99],
            [0.0, 0.0, 0.99, 1.0],
        ],
        "chain_pair_pae_min": [
            [0.5, 1.2, 2.4, 14.0],
            [1.2, 0.5, 16.0, 18.0],
            [2.1, 15.0, 0.5, 1.1],
            [13.0, 17.0, 1.1, 0.5],
        ],
        "chain_plddt": [92.0, 91.0, 88.0, 80.0],
        "mean_plddt": 89.5,
        "has_clash": False,
        "ranking_score": 0.93,
    }
    parsed = parse_single_summary_confidences(
        data, target_indices=(0, 1), binder_indices=(2, 3), binder_lengths=(120, 100)
    )
    assert parsed["i_ptm"] == pytest.approx(0.86, abs=1e-6)
    assert parsed["i_pae_min"] == pytest.approx(2.1, abs=1e-6)
    # Residue-weighted binder pLDDT normalized to 0-1: (88*120 + 80*100) / 220 / 100
    assert parsed["binder_plddt"] == pytest.approx((88.0 * 120 + 80.0 * 100) / 220.0 / 100.0, abs=1e-6)
    assert parsed["has_clash"] == 0


# ---------------------------------------------------------------------------
# 5. Target-aligned binder CA RMSD + homomeric chain permutation invariance
# ---------------------------------------------------------------------------

def test_target_aligned_binder_rmsd_and_homomer_symmetry(tmp_path):
    from bindcraft._mol1 import compute_target_aligned_binder_rmsd

    t_seq = "ACDEFGHIKLMNPQRSTVWY"
    b_seq = "GGGGAAAALLLLVVVV"
    t_coords = _make_helix_coords(len(t_seq), (0.0, 0.0, 0.0))
    b_coords = _make_helix_coords(len(b_seq), (14.0, 3.0, 2.0))

    ref = _write_synthetic_cif(
        tmp_path / "ref.cif",
        [("A", t_seq, t_coords), ("B", b_seq, b_coords)],
        bindcraft_meta={"target_chains": "A", "binder_chains": "B"},
    )

    # Rigidly rotated + translated complex -> ~0.0 A RMSD
    rot = _rotation_matrix_z(1.2)
    shift = np.array([12.0, -7.5, 4.2])
    pred_match = _write_synthetic_cif(
        tmp_path / "pred_match.cif",
        [("A", t_seq, t_coords @ rot.T + shift), ("B", b_seq, b_coords @ rot.T + shift)],
    )
    rmsd_match = compute_target_aligned_binder_rmsd(str(ref), str(pred_match), (0,), (1,))
    assert rmsd_match is not None and rmsd_match < 1e-3

    # Shifted binder pose by 5.0 A in target frame -> ~5.0 A RMSD
    pred_wrong = _write_synthetic_cif(
        tmp_path / "pred_wrong.cif",
        [
            ("A", t_seq, t_coords @ rot.T + shift),
            ("B", b_seq, (b_coords + np.array([5.0, 0.0, 0.0])) @ rot.T + shift),
        ],
    )
    rmsd_wrong = compute_target_aligned_binder_rmsd(str(ref), str(pred_wrong), (0,), (1,))
    assert rmsd_wrong == pytest.approx(5.0, abs=1e-2)

    # Symmetric homodimer target (A, B identical sequences) with swapped chain labels in prediction
    t_b_coords = _make_helix_coords(len(t_seq), (0.0, 22.0, 0.0))
    ref_hom = _write_synthetic_cif(
        tmp_path / "ref_hom.cif",
        [("A", t_seq, t_coords), ("B", t_seq, t_b_coords), ("C", b_seq, b_coords)],
        bindcraft_meta={"target_chains": "A,B", "binder_chains": "C"},
    )
    pred_hom_swapped = _write_synthetic_cif(
        tmp_path / "pred_hom_swapped.cif",
        [
            ("A", t_seq, t_b_coords @ rot.T + shift),  # swapped!
            ("B", t_seq, t_coords @ rot.T + shift),    # swapped!
            ("C", b_seq, b_coords @ rot.T + shift),
        ],
    )
    rmsd_hom = compute_target_aligned_binder_rmsd(str(ref_hom), str(pred_hom_swapped), (0, 1), (2,))
    assert rmsd_hom is not None and rmsd_hom < 1e-3


# ---------------------------------------------------------------------------
# 6. Multi-target empty-slot fix & negative-weight detarget detection
# ---------------------------------------------------------------------------

def test_multitarget_on_target_mean_and_detarget_detection():
    from bindcraft.campaign_output import on_target_mean
    from bindcraft.rank import detarget_target_names

    # Unscored detarget slot (`0.84;`) must NOT lose weight alignment.
    row1 = {"targets": "hPDL1;hPD1", "target_weights": "1;-0.5", "Mol1_i_pTM": "0.84;"}
    assert on_target_mean(row1, "Mol1_i_pTM") == pytest.approx(0.84)

    # Missing positive target (`;0.25`) must NOT average in the detarget score `0.25`!
    row2 = {"targets": "hPDL1;hPD1", "target_weights": "1;-0.5", "Mol1_i_pTM": ";0.25"}
    assert on_target_mean(row2, "Mol1_i_pTM") is None

    # Partially missing positive target (`0.82;;0.20`) averages only the present positive target `0.82`.
    row3 = {"targets": "hPDL1;mPDL1;hPD1", "target_weights": "1;1;-0.5", "Mol1_i_pTM": "0.82;;0.20"}
    assert on_target_mean(row3, "Mol1_i_pTM") == pytest.approx(0.82)

    # Negative-weight detargets without explicit `objective: detarget` must be recognized.
    settings = {
        "targets": [
            {"name": "hPDL1", "weight": 1.0},
            {"name": "hPD1", "weight": -0.5},
            {"name": "hCTLA4", "objective": "detarget", "weight": 1.0},
        ]
    }
    assert detarget_target_names(settings) == {"hPD1", "hCTLA4"}


# ---------------------------------------------------------------------------
# 7. Mocked cf-af3 end-to-end: 3-tier ranking, caching, deferral, rescue, sweeps
# ---------------------------------------------------------------------------

def _write_mock_cf_af3(path: Path, counter_file: Path, behavior_file: Path) -> Path:
    script = f"""#!{sys.executable}
import json, os, shutil, sys
from pathlib import Path

args = sys.argv[1:]
if "--help" in args:
    print("mock cf-af3 --model=mol1")
    sys.exit(0)

out_cif = ""
samples = 1
for a in args:
    if a.startswith("--out="):
        out_cif = a.split("=", 1)[1]
    elif a.startswith("--samples="):
        samples = int(a.split("=", 1)[1])

# Record invocation count and optional args log
with open({str(counter_file)!r}, "a") as cf:
    cf.write(json.dumps({{"out": out_cif, "args": args}}) + "\\n")

stem = Path(out_cif).stem
behaviors = json.loads(Path({str(behavior_file)!r}).read_text())
cfg = behaviors.get(stem, {{}})

if cfg.get("oom"):
    print("Error: fold does not fit on this card (out of memory)", file=sys.stderr)
    sys.exit(1)
if cfg.get("fail"):
    print("Error: synthetic failure", file=sys.stderr)
    sys.exit(2)

shutil.copyfile(cfg["pred_cif"], out_cif)
base_stem = str(Path(out_cif).with_suffix(""))
iptms = cfg.get("sample_iptms", [0.80] * samples)
has_clash = bool(cfg.get("has_clash", False))

def _make_summary(val, clash):
    return {{
        "ptm": 0.85,
        "iptm": val,
        "chain_pair_iptm": [[0.95, val], [val, 0.92]],
        "chain_pair_max_contact": [[1.0, 0.9], [0.9, 1.0]],
        "chain_pair_pae_min": [[0.5, 2.5], [2.2, 0.6]],
        "chain_plddt": [90.0, 86.0],
        "mean_plddt": 88.0,
        "has_clash": clash,
        "ranking_score": 0.8 * val + 0.2 * 0.85 - (100.0 if clash else 0.0),
    }}

top_val = max(iptms)
Path(f"{{base_stem}}_summary_confidences.json").write_text(json.dumps(_make_summary(top_val, has_clash)))
for k, v in enumerate(iptms):
    Path(f"{{base_stem}}_sample{{k}}_summary_confidences.json").write_text(json.dumps(_make_summary(v, has_clash)))
"""
    path.write_text(script)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def test_end_to_end_mol1_ranking_pose_gate_cache_deferral_and_rescue(tmp_path):
    from bindcraft.campaign_output import rank_accepted_designs
    from bindcraft.mol1_rank import score_campaign_mol1

    proj = tmp_path / "campaign"
    ranked_dir = proj / "3_Ranked"
    refold_dir = proj / "2_Refolded" / "Complexes"
    ranked_dir.mkdir(parents=True)
    refold_dir.mkdir(parents=True)

    t_seq = "ACDEFGHIKLMNPQRSTVWY"
    b_seq = "GGGGAAAALLLLVVVV"
    t_coords = _make_helix_coords(len(t_seq), (0.0, 0.0, 0.0))
    b_coords = _make_helix_coords(len(b_seq), (14.0, 0.0, 0.0))
    t_cif = _write_synthetic_cif(tmp_path / "target.cif", [("A", t_seq, t_coords)])

    # Write 4 accepted designs + 1 rejected candidate
    for dname in ("d_good", "d_mismatch", "d_clash", "d_defer"):
        _write_synthetic_cif(
            ranked_dir / f"{dname}.cif",
            [("A", t_seq, t_coords), ("B", b_seq, b_coords)],
            bindcraft_meta={"target_chains": "A", "binder_chains": "B"},
        )
    _write_synthetic_cif(
        refold_dir / "cand_rescue.cif",
        [("A", t_seq, t_coords), ("B", b_seq, b_coords)],
        bindcraft_meta={"target_chains": "A", "binder_chains": "B"},
    )

    # Matching vs shifted predictions
    pred_ok = _write_synthetic_cif(
        tmp_path / "pred_ok.cif",
        [("A", t_seq, t_coords), ("B", b_seq, b_coords + np.array([0.8, 0.0, 0.0]))],
    )
    pred_far = _write_synthetic_cif(
        tmp_path / "pred_far.cif",
        [("A", t_seq, t_coords), ("B", b_seq, b_coords + np.array([6.0, 0.0, 0.0]))],
    )

    # Campaign metadata
    (proj / "campaign_metadata.json").write_text(
        json.dumps(
            {
                "settings": {
                    "targets": [{"name": "T1", "target_path": str(t_cif), "chains": "A", "weight": 1.0}],
                    "mol1": True,
                }
            }
        )
    )

    # Initial 3_Ranked/!_Ranked.csv sorted by i_pDAE (d_mismatch is #1 in BC2, d_good is #4)
    ranked_csv = ranked_dir / "!_Ranked.csv"
    with open(ranked_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["rank", "design", "Binder_Sequence", "i_pDAE", "i_pTM"])
        w.writeheader()
        w.writerows(
            [
                {"rank": "1", "design": "d_mismatch", "Binder_Sequence": b_seq, "i_pDAE": "0.95", "i_pTM": "0.90"},
                {"rank": "2", "design": "d_clash", "Binder_Sequence": b_seq, "i_pDAE": "0.90", "i_pTM": "0.88"},
                {"rank": "3", "design": "d_defer", "Binder_Sequence": b_seq, "i_pDAE": "0.85", "i_pTM": "0.85"},
                {"rank": "4", "design": "d_good", "Binder_Sequence": b_seq, "i_pDAE": "0.80", "i_pTM": "0.82"},
            ]
        )

    # Initial 2_Refolded/!_Refolded.csv
    refold_csv = proj / "2_Refolded" / "!_Refolded.csv"
    with open(refold_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["design", "outcome", "failed_filters", "Binder_Sequence", "i_pDAE"])
        w.writeheader()
        w.writerow({"design": "cand_rescue", "outcome": "rejected", "failed_filters": "i_pTM", "Binder_Sequence": b_seq, "i_pDAE": "0.72"})

    counter_file = tmp_path / "calls.txt"
    behavior_file = tmp_path / "behavior.json"
    behaviors = {
        "d_good": {"pred_cif": str(pred_ok), "sample_iptms": [0.76, 0.78, 0.80, 0.82, 0.84]},  # mean=0.80
        "d_mismatch": {"pred_cif": str(pred_far), "sample_iptms": [0.95, 0.95, 0.95, 0.95, 0.95]},  # high ipTM, bad RMSD!
        "d_clash": {"pred_cif": str(pred_ok), "sample_iptms": [0.92, 0.92, 0.92, 0.92, 0.92], "has_clash": True},
        "d_defer": {"oom": True},
        "cand_rescue": {"pred_cif": str(pred_ok), "sample_iptms": [0.88, 0.90, 0.92, 0.90, 0.90]},
    }
    behavior_file.write_text(json.dumps(behaviors))
    mock_bin = _write_mock_cf_af3(tmp_path / "cf-af3", counter_file, behavior_file)

    out_path, ranked_rows, counts = score_campaign_mol1(
        str(proj), binary=str(mock_bin), samples=5, recycles=19, max_rmsd=2.5, use_msa=False, gpu_devices=["gpu0", "gpu1"], quiet=True
    )
    assert out_path == str(ranked_csv)
    assert counts == {"ok": 1, "unverified_pose": 0, "pose_mismatch": 1, "clash": 1, "deferred": 1, "failed": 0}
    # Tier 0 (d_good) MUST beat Tier 1 (d_mismatch, d_clash) which MUST beat Tier 2 (d_defer)!
    assert [r["design"] for r in ranked_rows] == ["d_good", "d_mismatch", "d_clash", "d_defer"]
    assert ranked_rows[0]["rank"] == "1"
    assert ranked_rows[0]["BC2_Rank"] == "4"
    assert float(ranked_rows[0]["Mol1_i_pTM"]) == pytest.approx(0.80, abs=1e-3)
    assert float(ranked_rows[0]["Mol1_Best_i_pTM"]) == pytest.approx(0.84, abs=1e-3)
    assert ranked_rows[0]["Mol1_Pose_Pass"] == "1"
    assert ranked_rows[0]["Mol1_Status"] == "ok"
    assert ranked_rows[1]["Mol1_Status"] == "pose_mismatch"
    assert ranked_rows[1]["Mol1_Pose_Pass"] == "0"
    assert ranked_rows[2]["Mol1_Status"] == "clash"
    assert ranked_rows[3]["Mol1_Status"] == "deferred"
    assert ranked_rows[3]["Mol1_i_pTM"] == ""  # Never coerced to 0.0!

    first_call_count = len(counter_file.read_text().splitlines())
    assert first_call_count == 4

    # Re-running with looser `--max-rmsd 10.0` (after un-OOMing d_defer) MUST reuse cached ok/mismatch/clash
    # and only call cf-af3 once (for d_defer), while promoting d_mismatch to ok!
    behaviors["d_defer"] = {"pred_cif": str(pred_ok), "sample_iptms": [0.70, 0.70, 0.70, 0.70, 0.70]}
    behavior_file.write_text(json.dumps(behaviors))
    _, ranked2, counts2 = score_campaign_mol1(
        str(proj), binary=str(mock_bin), samples=5, recycles=19, max_rmsd=10.0, use_msa=False, quiet=True
    )
    assert len(counter_file.read_text().splitlines()) == first_call_count + 1
    assert counts2["ok"] == 3
    assert ranked2[0]["design"] == "d_mismatch"  # now passes 10 A gate!
    assert ranked2[1]["design"] == "d_good"
    assert ranked2[2]["design"] == "d_defer"
    assert ranked2[3]["design"] == "d_clash"  # clash still demoted

    # campaign_output.rank_accepted_designs() MUST preserve Mol-1 ranking & zero glob collisions with 3_Ranked/mol1/!
    rank_accepted_designs(str(proj))
    with open(ranked_csv, newline="") as fh:
        after_reconcile = list(csv.DictReader(fh))
    assert [r["design"] for r in after_reconcile] == ["d_mismatch", "d_good", "d_defer", "d_clash"]

    # Candidate rescue (`--table candidates`) MUST NEVER pollute 3_Ranked/!_Ranked.csv!
    before_ranked_text = ranked_csv.read_text()
    cand_out, cand_rows, cand_counts = score_campaign_mol1(
        str(proj), table="candidates", top_n=5, binary=str(mock_bin), samples=5, recycles=19, use_msa=False, quiet=True
    )
    assert cand_out == str(proj / "2_Refolded" / "ranked_by_Mol1_i_pTM.csv")
    assert cand_counts["ok"] == 1
    assert cand_rows[0]["design"] == "cand_rescue"
    assert cand_rows[0]["outcome"] == "rejected"
    assert cand_rows[0]["failed_filters"] == "i_pTM"
    assert ranked_csv.read_text() == before_ranked_text


def test_inline_hardware_gating_policy():
    from bindcraft._mol1 import should_run_inline_mol1

    # Default target-MSA mode requires >= 17.5 GiB free CUDA VRAM
    ok, _ = should_run_inline_mol1({}, gpu_shared=False, is_metal=False, free_cuda_gib=20.0)
    assert ok is True
    ok, _ = should_run_inline_mol1({}, gpu_shared=False, is_metal=False, free_cuda_gib=12.0)
    assert ok is False
    # Zero-MSA mode (mol1_msa=False) or targetless homo_oligomer requires >= 8.5 GiB
    ok, _ = should_run_inline_mol1({"mol1_msa": False}, gpu_shared=False, is_metal=False, free_cuda_gib=10.0)
    assert ok is True
    ok, _ = should_run_inline_mol1({"mol1_msa": False}, gpu_shared=False, is_metal=False, free_cuda_gib=6.0)
    assert ok is False
    ok, _ = should_run_inline_mol1({"mol1_msa": True, "targets": []}, gpu_shared=False, is_metal=False, free_cuda_gib=10.0)
    assert ok is True
    ok, _ = should_run_inline_mol1({}, gpu_shared=True, is_metal=False, free_cuda_gib=40.0)
    assert ok is False
    ok, _ = should_run_inline_mol1({}, gpu_shared=False, is_metal=True, system_ram_gib=32.0)
    assert ok is False
    ok, _ = should_run_inline_mol1({}, gpu_shared=False, is_metal=True, system_ram_gib=128.0)
    assert ok is True
    ok, _ = should_run_inline_mol1({"mol1_inline": "always"}, gpu_shared=True, is_metal=True, system_ram_gib=16.0)
    assert ok is True
    ok, _ = should_run_inline_mol1({"mol1_inline": "never"}, gpu_shared=False, is_metal=False, free_cuda_gib=80.0)
    assert ok is False


def test_rank_and_filter_integration_and_sweep_cli(tmp_path):
    from bindcraft.campaign_filter import refilter_campaign
    from bindcraft.mol1_rank import main as mol1_rank_main
    from bindcraft.rank import rerank_campaign

    sweep_root = tmp_path / "sweep"
    t_seq = "ACDEFGHIKLMNPQRSTVWY"
    b_seq = "GGGGAAAALLLLVVVV"
    t_coords = _make_helix_coords(len(t_seq), (0.0, 0.0, 0.0))
    b_coords = _make_helix_coords(len(b_seq), (14.0, 0.0, 0.0))
    t_cif = _write_synthetic_cif(tmp_path / "target.cif", [("A", t_seq, t_coords)])
    pred_ok = _write_synthetic_cif(
        tmp_path / "pred_ok.cif",
        [("A", t_seq, t_coords), ("B", b_seq, b_coords + np.array([0.5, 0.0, 0.0]))],
    )
    pred_far = _write_synthetic_cif(
        tmp_path / "pred_far.cif",
        [("A", t_seq, t_coords), ("B", b_seq, b_coords + np.array([5.5, 0.0, 0.0]))],
    )

    behaviors = {}
    for arm in ("arm_a", "arm_b"):
        arm_dir = sweep_root / arm
        ranked_dir = arm_dir / "3_Ranked"
        ranked_dir.mkdir(parents=True)
        (arm_dir / "campaign_metadata.json").write_text(
            json.dumps({"settings": {"targets": [{"name": "T1", "target_path": str(t_cif), "chains": "A", "weight": 1.0}]}})
        )
        for d, iptm, pred in ((f"{arm}_lo", [0.75] * 3, pred_ok), (f"{arm}_hi", [0.92] * 3, pred_far)):
            _write_synthetic_cif(
                ranked_dir / f"{d}.cif",
                [("A", t_seq, t_coords), ("B", b_seq, b_coords)],
                bindcraft_meta={"target_chains": "A", "binder_chains": "B"},
            )
            behaviors[d] = {"pred_cif": str(pred), "sample_iptms": iptm}
        with open(ranked_dir / "!_Ranked.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["rank", "design", "Binder_Sequence", "i_pDAE"])
            w.writeheader()
            w.writerow({"rank": "1", "design": f"{arm}_hi", "Binder_Sequence": b_seq, "i_pDAE": "0.90"})
            w.writerow({"rank": "2", "design": f"{arm}_lo", "Binder_Sequence": b_seq, "i_pDAE": "0.80"})

    counter_file = tmp_path / "sweep_calls.txt"
    behavior_file = tmp_path / "sweep_behavior.json"
    behavior_file.write_text(json.dumps(behaviors))
    mock_bin = _write_mock_cf_af3(tmp_path / "cf-af3", counter_file, behavior_file)

    # CLI run across parameter-sweep root scores BOTH arms cleanly
    mol1_rank_main([str(sweep_root), "--bin", str(mock_bin), "--samples", "3", "--max-rmsd", "2.5", "--no-msa"])
    for arm in ("arm_a", "arm_b"):
        arm_dir = sweep_root / arm
        with open(arm_dir / "3_Ranked" / "!_Ranked.csv", newline="") as fh:
            rows = list(csv.DictReader(fh))
        assert [r["design"] for r in rows] == [f"{arm}_lo", f"{arm}_hi"]

    # bindcraft rank & filter work natively on the enriched 3_Ranked/!_Ranked.csv (including lower-is-better Mol1_Pose_RMSD)
    _, ranked_rmsd, directions = rerank_campaign(str(sweep_root / "arm_a"), metrics=["Mol1_Pose_RMSD"], table="accepted")
    assert directions["Mol1_Pose_RMSD"] is False
    assert ranked_rmsd[0]["design"] == "arm_a_lo"

    passing, rejected, _, _ = refilter_campaign(
        str(sweep_root / "arm_a"),
        expressions=["Mol1_i_pTM>=0.7", "Mol1_Pose_Pass=1"],
        table="accepted",
    )
    assert [r["design"] for r in passing] == ["arm_a_lo"]
    assert [r["design"] for r in rejected] == ["arm_a_hi"]


def test_campaign_inline_deferral_and_catchup_hooks(tmp_path):
    from bindcraft.campaign import _finalize_campaign_mol1, _score_newly_accepted_mol1

    proj = tmp_path / "live_camp"
    ranked_dir = proj / "3_Ranked"
    ranked_dir.mkdir(parents=True)
    t_seq = "ACDEFGHIKLMNPQRSTVWY"
    b_seq = "GGGGAAAALLLLVVVV"
    t_coords = _make_helix_coords(len(t_seq), (0.0, 0.0, 0.0))
    b_coords = _make_helix_coords(len(b_seq), (14.0, 0.0, 0.0))
    t_cif = _write_synthetic_cif(tmp_path / "target.cif", [("A", t_seq, t_coords)])
    pred_ok = _write_synthetic_cif(
        tmp_path / "pred_ok.cif",
        [("A", t_seq, t_coords), ("B", b_seq, b_coords + np.array([0.4, 0.0, 0.0]))],
    )
    _write_synthetic_cif(
        ranked_dir / "des_0.cif",
        [("A", t_seq, t_coords), ("B", b_seq, b_coords)],
        bindcraft_meta={"target_chains": "A", "binder_chains": "B"},
    )
    settings = {
        "targets": [{"name": "T1", "target_path": str(t_cif), "chains": "A", "weight": 1.0}],
        "mol1": True,
        "mol1_msa": False,
        "mol1_inline": "never",
        "mol1_samples": 2,
        "mol1_recycles": 3,
    }
    (proj / "campaign_metadata.json").write_text(json.dumps({"settings": settings}))
    ranked_csv = ranked_dir / "!_Ranked.csv"
    with open(ranked_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["rank", "design", "Binder_Sequence", "i_pDAE"])
        w.writeheader()
        w.writerow({"rank": "1", "design": "des_0", "Binder_Sequence": b_seq, "i_pDAE": "0.85"})

    counter_file = tmp_path / "live_calls.txt"
    behavior_file = tmp_path / "live_behavior.json"
    behavior_file.write_text(json.dumps({"des_0": {"pred_cif": str(pred_ok), "sample_iptms": [0.88, 0.90]}}))
    mock_bin = _write_mock_cf_af3(tmp_path / "cf-af3", counter_file, behavior_file)
    settings["mol1_binary"] = str(mock_bin)

    # Inline hook with mol1_inline="never" cleanly marks deferred without invoking cf-af3.
    _score_newly_accepted_mol1(str(proj), ["des_0"], settings, bg_compiler=None)
    assert not counter_file.exists()
    with open(ranked_csv, newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert rows[0]["Mol1_Status"] == "deferred"

    # End-of-campaign catch-up scores the deferred design and promotes it to ok.
    _finalize_campaign_mol1(str(proj), settings, workers_exited=True)
    assert len(counter_file.read_text().splitlines()) == 1
    with open(ranked_csv, newline="") as fh:
        rows_after = list(csv.DictReader(fh))
    assert rows_after[0]["Mol1_Status"] == "ok"
    assert float(rows_after[0]["Mol1_i_pTM"]) == pytest.approx(0.89, abs=1e-3)
    assert rows_after[0]["Mol1_Pose_Pass"] == "1"


# ---------------------------------------------------------------------------
# 8. Cached target-only ColabFold MSA fetch, --a3m + --template, --no-msa, --msa-server
# ---------------------------------------------------------------------------

def _build_mock_colabfold_tar(uniref_text: str, env_text: str = "") -> bytes:
    import io
    import tarfile

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, content in (("uniref.a3m", uniref_text), ("bfd.mgnify30.metaeuk30.smag30.a3m", env_text)):
            if not content:
                continue
            raw = content.encode("utf-8")
            ti = tarfile.TarInfo(name=name)
            ti.size = len(raw)
            tf.addfile(ti, io.BytesIO(raw))
    return buf.getvalue()


def test_colabfold_target_msa_fetch_cache_custom_server_and_fallback(tmp_path, monkeypatch):
    import urllib.parse
    from bindcraft import _mol1_inputs as m1i

    seq_a = "ACDEFGHIKLMNPQRSTVWY"  # 20 aa -> fetched
    seq_b = "MNPQRSTVWYACDEFGHIKL"  # 20 aa -> fetched
    seq_short = "VLDFAPPGA"         # 9 aa (< 15 aa) -> skipped!

    requests_seen: list[tuple[str, str]] = []
    poll_count = {"n": 0}

    uniref_payload = (
        f">101\n{seq_a}\n>uni_a1\nACDEFGHIKLMNPQRSTVWF\n\x00"
        f">102\n{seq_b}\n>uni_b1\nMNPQRSTVWYACDEFGHIKF\n\x00"
    )
    env_payload = (
        f">101\n{seq_a}\n>env_a1\nACDEFGHIKLMNPQRSTVWW\n\x00"
        f">102\n{seq_b}\n>env_b1\nMNPQRSTVWYACDEFGHIKW\n\x00"
    )
    tar_bytes = _build_mock_colabfold_tar(uniref_payload, env_payload)

    def _fake_http(url: str, *, data: bytes | None = None, timeout: float = 60.0) -> bytes:
        body = data.decode("utf-8") if data else ""
        requests_seen.append((url, body))
        if url.endswith("/ticket/msa"):
            return json.dumps({"id": "job-42", "status": "PENDING"}).encode()
        if "/ticket/job-42" in url:
            poll_count["n"] += 1
            st = "RUNNING" if poll_count["n"] == 1 else "COMPLETE"
            return json.dumps({"id": "job-42", "status": st}).encode()
        if "/result/download/job-42" in url:
            return tar_bytes
        raise AssertionError(f"unexpected URL: {url}")

    monkeypatch.setattr(m1i, "_http_request_bytes", _fake_http)

    msa_cache = tmp_path / "msas"
    # First call: submits BOTH >=15 aa chains in ONE single POST, skips 9-mer peptide
    out1, warns1 = m1i.fetch_colabfold_target_msas(
        [seq_a, seq_b, seq_short, seq_a],
        str(msa_cache),
        server_url="https://api.colabfold.com",
        poll_interval=0.0,
        quiet=True,
    )
    assert warns1 == ()
    assert set(out1.keys()) == {seq_a, seq_b}
    assert seq_short not in out1
    post_calls = [r for r in requests_seen if r[0].endswith("/ticket/msa")]
    assert len(post_calls) == 1
    form = urllib.parse.parse_qs(post_calls[0][1])
    assert seq_a in form["q"][0] and seq_b in form["q"][0]
    assert seq_short not in form["q"][0]

    # Verify merged uniref + env without duplicated query header or null bytes
    a_text = Path(out1[seq_a]).read_text()
    assert "\x00" not in a_text
    assert a_text.count(f">101\n{seq_a}") == 1
    assert ">uni_a1" in a_text and ">env_a1" in a_text

    # Second call with same server: 100% cache hit -> ZERO new HTTP calls!
    calls_before = len(requests_seen)
    out2, warns2 = m1i.fetch_colabfold_target_msas(
        [seq_a, seq_b],
        str(msa_cache),
        server_url="https://api.colabfold.com",
        poll_interval=0.0,
        quiet=True,
    )
    assert warns2 == ()
    assert out2 == out1
    assert len(requests_seen) == calls_before

    # Custom MSA server URL + COLABFOLD_MSA_SERVER env var -> hits custom host and uses distinct cache file
    monkeypatch.setenv("COLABFOLD_MSA_SERVER", "https://msa.custom.local/")
    assert m1i.resolve_mol1_msa_server() == "https://msa.custom.local"
    poll_count["n"] = 0
    out3, warns3 = m1i.fetch_colabfold_target_msas(
        [seq_a],
        str(msa_cache),
        server_url=m1i.resolve_mol1_msa_server(),
        poll_interval=0.0,
        quiet=True,
    )
    assert warns3 == ()
    assert any(u.startswith("https://msa.custom.local/ticket/msa") for u, _ in requests_seen)
    assert out3[seq_a] != out1[seq_a]

    # Offline / network failure -> fails open with warning and leaves NO bogus cache file!
    def _fail_http(url: str, *, data: bytes | None = None, timeout: float = 60.0) -> bytes:
        raise OSError("network unreachable")

    monkeypatch.setattr(m1i, "_http_request_bytes", _fail_http)
    m1i.clear_msa_failure_cache()
    fresh_seq = "WWWWYYYYFFFFLLLLIIIIVVVV"
    out_fail, warns_fail = m1i.fetch_colabfold_target_msas(
        [fresh_seq],
        str(msa_cache),
        server_url="https://api.colabfold.com",
        poll_interval=0.0,
        failure_cooldown_seconds=60.0,
        quiet=True,
    )
    assert out_fail == {}
    assert len(warns_fail) == 1 and "falling back to zero-MSA" in warns_fail[0]
    assert not Path(m1i._msa_cache_path(fresh_seq, "https://api.colabfold.com", str(msa_cache))).exists()
    m1i.clear_msa_failure_cache()


def test_target_msa_wiring_in_job_spec_cf_af3_argv_and_cyclic_json(tmp_path):
    from bindcraft._mol1 import build_cf_af3_command
    from bindcraft._mol1_inputs import build_mol1_job_spec

    t_seq_a = "ACDEFGHIKLMNPQRSTVWY"
    t_seq_b = "MNPQRSTVWYACDEFGHIKL"
    t_seq_c = "VLDFAPPGA"  # short 9-mer peptide: no external MSA
    b_seq_h = "GGGGAAAALLLLVVVV"
    b_seq_l = "SSSSPPPPTTTTYYYY"

    tgt_cif = _write_synthetic_cif(
        tmp_path / "pmhc.cif",
        [
            ("A", t_seq_a, _make_helix_coords(len(t_seq_a), (0, 0, 0))),
            ("B", t_seq_b, _make_helix_coords(len(t_seq_b), (0, 20, 0))),
            ("C", t_seq_c, _make_helix_coords(len(t_seq_c), (0, 10, 10))),
        ],
    )
    des_scfv = _write_synthetic_cif(
        tmp_path / "des_pmhc_scfv.cif",
        [
            ("A", t_seq_a, _make_helix_coords(len(t_seq_a), (0, 0, 0))),
            ("B", t_seq_b, _make_helix_coords(len(t_seq_b), (0, 20, 0))),
            ("C", t_seq_c, _make_helix_coords(len(t_seq_c), (0, 10, 10))),
            ("D", b_seq_h, _make_helix_coords(len(b_seq_h), (18, 0, 0))),
            ("E", b_seq_l, _make_helix_coords(len(b_seq_l), (18, 20, 0))),
        ],
        bindcraft_meta={"target_chains": "A,B,C", "binder_chains": "D,E"},
    )
    msa_dir = tmp_path / "msas"
    msa_dir.mkdir()
    a3m_a = msa_dir / "target_a.a3m"
    a3m_a.write_text(f">101\n{t_seq_a}\n>hit1\nACDEFGHIKLMNPQRSTVWF\n")
    a3m_b = msa_dir / "target_b.a3m"
    a3m_b.write_text(f">102\n{t_seq_b}\n>hit2\nMNPQRSTVWYACDEFGHIKF\n")

    scfv_cfg = json.loads((REPO_ROOT / "settings" / "modality" / "scFv.json").read_text())
    scfv_cfg["binder_scaffold"] = str(REPO_ROOT / scfv_cfg["binder_scaffold"])
    t_entry = {"name": "pMHC", "target_path": str(tgt_cif), "chains": "A,B,C", "weight": 1.0, "objective": "target"}

    spec_msa = build_mol1_job_spec(
        design="des_pmhc_scfv",
        state_name="",
        is_detarget=False,
        reference_cif=str(des_scfv),
        binder_sequence_fallback="",
        target_entry=t_entry,
        settings=scfv_cfg,
        templates_dir=str(tmp_path / "tpl"),
        target_msa_by_seq={t_seq_a: str(a3m_a), t_seq_b: str(a3m_b)},
        msa_dir=str(msa_dir),
    )
    spec_nomsa = build_mol1_job_spec(
        design="des_pmhc_scfv",
        state_name="",
        is_detarget=False,
        reference_cif=str(des_scfv),
        binder_sequence_fallback="",
        target_entry=t_entry,
        settings=scfv_cfg,
        templates_dir=str(tmp_path / "tpl"),
        target_msa_by_seq=None,
        msa_dir=str(msa_dir),
    )
    assert spec_msa.msa_active is True
    assert spec_nomsa.msa_active is False
    assert spec_msa.job_digest != spec_nomsa.job_digest
    assert len(spec_msa.a3m_paths) == 5
    assert spec_msa.a3m_paths[0] == str(a3m_a.resolve())
    assert spec_msa.a3m_paths[1] == str(a3m_b.resolve())
    # Short 9-mer peptide C and both scFv binder chains H/L get single-seq A3M files
    for idx, seq in ((2, t_seq_c), (3, b_seq_h), (4, b_seq_l)):
        assert Path(spec_msa.a3m_paths[idx]).read_text() == f">query\n{seq}\n"

    cmd_msa = build_cf_af3_command("/bin/cf-af3", spec_msa, str(tmp_path / "out.cif"))
    assert any(a.startswith("--template=") and ":H@3+" in a and ":L@4" in a for a in cmd_msa)
    assert f"--a3m={','.join(spec_msa.a3m_paths)}" in cmd_msa
    cmd_nomsa = build_cf_af3_command("/bin/cf-af3", spec_nomsa, str(tmp_path / "out.cif"))
    assert not any(a.startswith("--a3m=") for a in cmd_nomsa)

    # Cyclic peptide with target MSA inlines target unpairedMsa into AF3 JSON while binder stays empty,
    # and keeps Slot 0 `--template` alongside `--job` with `templates: []`
    from bindcraft._mol1_inputs import build_cyclic_job_json

    des_cyc = _write_synthetic_cif(
        tmp_path / "des_cyc.cif",
        [
            ("A", t_seq_a, _make_helix_coords(len(t_seq_a), (0, 0, 0))),
            ("B", b_seq_h, _make_helix_coords(len(b_seq_h), (15, 0, 0))),
        ],
        bindcraft_meta={"target_chains": "A", "binder_chains": "B"},
    )
    t1_cif = _write_synthetic_cif(tmp_path / "t1.cif", [("A", t_seq_a, _make_helix_coords(len(t_seq_a), (0, 0, 0)))])
    spec_cyc = build_mol1_job_spec(
        design="des_cyc",
        state_name="",
        is_detarget=False,
        reference_cif=str(des_cyc),
        binder_sequence_fallback="",
        target_entry={"name": "T1", "target_path": str(t1_cif), "chains": "A", "weight": 1.0, "objective": "target"},
        settings={"cyclize_peptide": True},
        templates_dir=str(tmp_path / "tpl"),
        target_msa_by_seq={t_seq_a: str(a3m_a)},
        msa_dir=str(msa_dir),
    )
    assert spec_cyc.msa_active is True
    assert spec_cyc.a3m_paths == ()
    assert spec_cyc.template_arg == f"{t1_cif.resolve()}:A@0"
    cyc_payload = build_cyclic_job_json(spec_cyc, 101)
    assert ">hit1" in cyc_payload["sequences"][0]["protein"]["unpairedMsa"]
    assert cyc_payload["sequences"][1]["protein"]["unpairedMsa"] == ""
    assert cyc_payload["sequences"][0]["protein"]["templates"] == []


def test_end_to_end_mol1_rank_with_cached_target_msa_and_no_msa_toggle(tmp_path, monkeypatch):
    from bindcraft import _mol1_inputs as m1i
    from bindcraft.mol1_rank import main as mol1_rank_main

    proj = tmp_path / "msa_campaign"
    ranked_dir = proj / "3_Ranked"
    refold_dir = proj / "2_Refolded" / "Complexes"
    ranked_dir.mkdir(parents=True)
    refold_dir.mkdir(parents=True)

    t_seq = "ACDEFGHIKLMNPQRSTVWY"
    b_seq1 = "GGGGAAAALLLLVVVV"
    b_seq2 = "SSSSPPPPTTTTYYYY"
    t_coords = _make_helix_coords(len(t_seq), (0.0, 0.0, 0.0))
    b_coords = _make_helix_coords(len(b_seq1), (14.0, 0.0, 0.0))
    t_cif = _write_synthetic_cif(tmp_path / "target.cif", [("A", t_seq, t_coords)])
    pred_ok1 = _write_synthetic_cif(
        tmp_path / "pred_ok1.cif",
        [("A", t_seq, t_coords), ("B", b_seq1, b_coords + np.array([0.4, 0.0, 0.0]))],
    )
    pred_ok2 = _write_synthetic_cif(
        tmp_path / "pred_ok2.cif",
        [("A", t_seq, t_coords), ("B", b_seq2, b_coords + np.array([0.4, 0.0, 0.0]))],
    )
    _write_synthetic_cif(
        ranked_dir / "d1.cif",
        [("A", t_seq, t_coords), ("B", b_seq1, b_coords)],
        bindcraft_meta={"target_chains": "A", "binder_chains": "B"},
    )
    _write_synthetic_cif(
        ranked_dir / "d2.cif",
        [("A", t_seq, t_coords), ("B", b_seq2, b_coords)],
        bindcraft_meta={"target_chains": "A", "binder_chains": "B"},
    )
    _write_synthetic_cif(
        refold_dir / "c1.cif",
        [("A", t_seq, t_coords), ("B", b_seq1, b_coords)],
        bindcraft_meta={"target_chains": "A", "binder_chains": "B"},
    )
    (proj / "campaign_metadata.json").write_text(
        json.dumps({"settings": {"targets": [{"name": "T1", "target_path": str(t_cif), "chains": "A", "weight": 1.0}]}})
    )
    with open(ranked_dir / "!_Ranked.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["rank", "design", "Binder_Sequence", "i_pDAE"])
        w.writeheader()
        w.writerow({"rank": "1", "design": "d1", "Binder_Sequence": b_seq1, "i_pDAE": "0.90"})
        w.writerow({"rank": "2", "design": "d2", "Binder_Sequence": b_seq2, "i_pDAE": "0.85"})
    with open(proj / "2_Refolded" / "!_Refolded.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["design", "outcome", "Binder_Sequence", "i_pDAE"])
        w.writeheader()
        w.writerow({"design": "c1", "outcome": "rejected", "Binder_Sequence": b_seq1, "i_pDAE": "0.75"})

    tar_bytes = _build_mock_colabfold_tar(f">101\n{t_seq}\n>hom1\nACDEFGHIKLMNPQRSTVWF\n")
    http_posts: list[tuple[str, str]] = []

    def _fake_http(url: str, *, data: bytes | None = None, timeout: float = 60.0) -> bytes:
        if url.endswith("/ticket/msa"):
            http_posts.append((url, data.decode("utf-8") if data else ""))
            return json.dumps({"id": "t-99", "status": "COMPLETE"}).encode()
        if "/result/download/t-99" in url:
            return tar_bytes
        raise AssertionError(f"unexpected URL: {url}")

    monkeypatch.setattr(m1i, "_http_request_bytes", _fake_http)

    counter_file = tmp_path / "msa_calls.txt"
    behavior_file = tmp_path / "msa_behavior.json"
    behavior_file.write_text(
        json.dumps(
            {
                "d1": {"pred_cif": str(pred_ok1), "sample_iptms": [0.85, 0.85]},
                "d2": {"pred_cif": str(pred_ok2), "sample_iptms": [0.92, 0.92]},
                "c1": {"pred_cif": str(pred_ok1), "sample_iptms": [0.80, 0.80]},
            }
        )
    )
    mock_bin = _write_mock_cf_af3(tmp_path / "cf-af3", counter_file, behavior_file)

    # 1. Default run with custom --msa-server fetches target MSA ONCE for BOTH d1 & d2, never sending binders!
    mol1_rank_main([str(proj), "--bin", str(mock_bin), "--samples", "2", "--msa-server", "https://msa.lab.internal"])
    assert len(http_posts) == 1
    assert http_posts[0][0] == "https://msa.lab.internal/ticket/msa"
    assert b_seq1 not in http_posts[0][1] and b_seq2 not in http_posts[0][1]

    invocations = [json.loads(line) for line in counter_file.read_text().splitlines()]
    assert len(invocations) == 2
    for inv in invocations:
        assert any(a.startswith("--a3m=") for a in inv["args"])
        assert any(a.startswith("--template=") for a in inv["args"])

    # 2. Candidate rescue (`--table candidates`) reuses the SAME cached target MSA under 3_Ranked/mol1/msas (0 new HTTP calls!)
    mol1_rank_main([str(proj), "--table", "candidates", "--bin", str(mock_bin), "--samples", "2", "--msa-server", "https://msa.lab.internal"])
    assert len(http_posts) == 1

    # 3. Switching to `--no-msa` omits `--a3m` and recomputes cleanly (distinct job_digest!)
    mol1_rank_main([str(proj), "--bin", str(mock_bin), "--samples", "2", "--no-msa"])
    invocations_after = [json.loads(line) for line in counter_file.read_text().splitlines()]
    assert len(invocations_after) == 5  # 2 (MSA) + 1 (candidate MSA) + 2 (no-MSA recomputed)
    for inv in invocations_after[-2:]:
        assert not any(a.startswith("--a3m=") for a in inv["args"])
        assert any(a.startswith("--template=") for a in inv["args"])




# ---------------------------------------------------------------------------
# 9. Council hardening regression tests (all P0/P1 fixes)
# ---------------------------------------------------------------------------

def test_cyclic_job_on_non_1_indexed_shipped_hpdl1_pdb(tmp_path):
    """Shipped hPDL1.pdb starts at residue 18; cyclic job must use shared Slot 0 `--template` + `templates: []`."""
    from bindcraft._mol1 import build_cf_af3_command
    from bindcraft._mol1_inputs import build_cyclic_job_json, build_mol1_job_spec, read_structure_chains

    hpdl1_pdb = REPO_ROOT / "settings" / "target" / "structures" / "hPDL1.pdb"
    t_chain = read_structure_chains(str(hpdl1_pdb))["A"]
    assert t_chain.res_ids[0] == 18

    pep_seq = "GCRGDMFGCA"
    des_cif = _write_synthetic_cif(
        tmp_path / "cyc_hpdl1.cif",
        [
            ("A", t_chain.sequence, _make_helix_coords(len(t_chain.sequence), (0.0, 0.0, 0.0))),
            ("B", pep_seq, _make_helix_coords(len(pep_seq), (14.0, 0.0, 0.0))),
        ],
        bindcraft_meta={"target_chains": "A", "binder_chains": "B"},
    )
    spec = build_mol1_job_spec(
        design="cyc_hpdl1",
        state_name="",
        is_detarget=False,
        reference_cif=str(des_cif),
        binder_sequence_fallback="",
        target_entry={"name": "hPDL1", "target_path": str(hpdl1_pdb), "chains": "A", "weight": 1.0, "objective": "target"},
        settings={"cyclize_peptide": True},
        templates_dir=str(tmp_path / "tpl"),
    )
    assert spec.template_arg == f"{hpdl1_pdb.resolve()}:A@0"
    payload = build_cyclic_job_json(spec, 101)
    assert payload["bondedAtomPairs"] == [[["B", 1, "N"], ["B", len(pep_seq), "C"]]]
    assert all(entry["protein"]["templates"] == [] for entry in payload["sequences"])
    cmd = build_cf_af3_command("/bin/cf-af3", spec, str(tmp_path / "out.cif"), job_json_path="/tmp/j.json")
    assert "--job=/tmp/j.json" in cmd
    assert f"--template={hpdl1_pdb.resolve()}:A@0" in cmd


def test_multicrop_fasta_state_discovery_and_prefix_collision_safety(tmp_path):
    """Multi-crop `idr_crop_count > 1` resolves via `_bindcraft.state` stamp; prefix-overlapping targets never collide."""
    from bindcraft._mol1_inputs import find_design_state_cifs, target_entry_for_state

    stage_dir = tmp_path / "3_Ranked"
    stage_dir.mkdir()
    seq = "ACDEFGHIKLMNPQRSTVWY"
    coords = _make_helix_coords(len(seq), (0.0, 0.0, 0.0))

    # Multi-crop FASTA: logical state names `dyn_epitope_1` / `dyn_epitope_2` vs filename crop ranges `dyn_1-20` / `dyn_31-50`
    c1 = _write_synthetic_cif(
        stage_dir / "d[1]_dyn_1-20.cif",
        [("A", seq, coords), ("B", seq, coords)],
        bindcraft_meta={"state": "dyn_epitope_1", "target_chains": "A", "binder_chains": "B"},
    )
    c2 = _write_synthetic_cif(
        stage_dir / "d[1]_dyn_31-50.cif",
        [("A", seq, coords), ("B", seq, coords)],
        bindcraft_meta={"state": "dyn_epitope_2", "target_chains": "A", "binder_chains": "B"},
    )
    found = find_design_state_cifs(str(stage_dir), "d[1]", ["dyn_epitope_1", "dyn_epitope_2"], table="accepted")
    assert found == {"dyn_epitope_1": str(c1), "dyn_epitope_2": str(c2)}

    # `target_entry_for_state` resolves `_epitope_<k>` back to base FASTA entry `dyn`
    entries = [{"name": "dyn", "target_path": "dyn.fasta", "chains": "", "weight": 1.0, "objective": "target"}]
    assert target_entry_for_state("dyn_epitope_2", {"dyn": entries[0]}, entries) == entries[0]

    # Prefix-overlapping unstamped targets: missing `PD1` MUST NOT steal `des_PD1_v2.cif`!
    pd1_v2 = _write_synthetic_cif(stage_dir / "des_PD1_v2.cif", [("A", seq, coords), ("B", seq, coords)])
    found_prefix = find_design_state_cifs(str(stage_dir), "des", ["PD1", "PD1_v2"], table="accepted")
    assert "PD1" not in found_prefix
    assert found_prefix["PD1_v2"] == str(pd1_v2)


def test_cached_targetless_homo_oligomer_stays_ok(tmp_path):
    """Cached targetless homo-oligomers (`target_chain_indices == ()`) MUST remain `ok`, never flipping to `pose_mismatch`."""
    from bindcraft._mol1 import run_mol1_job
    from bindcraft._mol1_inputs import build_mol1_job_spec

    b_seq = "GGGGAAAALLLLVVVV"
    coords = _make_helix_coords(len(b_seq), (0.0, 0.0, 0.0))
    ref_cif = _write_synthetic_cif(
        tmp_path / "oligo_ref.cif",
        [("A", b_seq, coords), ("B", b_seq, coords + 10.0), ("C", b_seq, coords + 20.0)],
        bindcraft_meta={"binder_chains": "A,B,C"},
    )
    pred_cif = _write_synthetic_cif(
        tmp_path / "oligo_pred.cif",
        [("A", b_seq, coords), ("B", b_seq, coords + 10.0), ("C", b_seq, coords + 20.0)],
    )
    counter_file = tmp_path / "oligo_calls.txt"
    mock_bin = tmp_path / "cf-af3-oligo"
    mock_bin.write_text(
        f"""#!{sys.executable}
import json, shutil, sys
from pathlib import Path
args = sys.argv[1:]
if "--help" in args:
    sys.exit(0)
out_cif = [a.split("=", 1)[1] for a in args if a.startswith("--out=")][0]
with open({str(counter_file)!r}, "a") as fh:
    fh.write(out_cif + "\\n")
shutil.copyfile({str(pred_cif)!r}, out_cif)
stem = str(Path(out_cif).with_suffix(""))
summary = {{
    "ptm": 0.88,
    "iptm": 0.87,
    "chain_pair_iptm": [[0.95, 0.87, 0.86], [0.87, 0.95, 0.88], [0.86, 0.88, 0.95]],
    "chain_pair_pae_min": [[0.5, 2.0, 2.1], [2.0, 0.5, 1.9], [2.1, 1.9, 0.5]],
    "chain_plddt": [90.0, 91.0, 89.0],
    "has_clash": False,
    "ranking_score": 0.87,
}}
Path(f"{{stem}}_summary_confidences.json").write_text(json.dumps(summary))
for k in range(2):
    Path(f"{{stem}}_sample{{k}}_summary_confidences.json").write_text(json.dumps(summary))
"""
    )
    mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IEXEC)

    spec = build_mol1_job_spec(
        design="oligo_0",
        state_name="",
        is_detarget=False,
        reference_cif=str(ref_cif),
        binder_sequence_fallback="",
        target_entry=None,
        settings={"copies": 3},
        templates_dir=str(tmp_path / "tpl"),
        recycles=3,
        samples=2,
    )
    assert spec.target_chain_indices == ()
    assert spec.binder_chain_indices == (0, 1, 2)

    out_dir = str(tmp_path / "mol1_out")
    res1 = run_mol1_job(spec, out_dir, binary=str(mock_bin), recycles=3, samples=2, max_rmsd=2.5)
    assert res1.status == "ok"
    assert res1.pose_rmsd is None
    assert len(counter_file.read_text().splitlines()) == 1

    # Cache hit MUST NOT call cf-af3 again AND MUST stay `ok`!
    res2 = run_mol1_job(spec, out_dir, binary=str(mock_bin), recycles=3, samples=2, max_rmsd=2.5)
    assert res2.status == "ok"
    assert len(counter_file.read_text().splitlines()) == 1


def test_unverified_pose_candidate_rescue_demoted_below_verified_ok(tmp_path):
    """Candidates missing reference CIFs (`save_failed_refolds=false`) get `unverified_pose` and rank BELOW pose-verified `ok`."""
    from bindcraft.mol1_rank import score_campaign_mol1

    proj = tmp_path / "rescue_camp"
    refold_dir = proj / "2_Refolded" / "Complexes"
    refold_dir.mkdir(parents=True)

    t_seq = "ACDEFGHIKLMNPQRSTVWY"
    b_seq = "GGGGAAAALLLLVVVV"
    t_coords = _make_helix_coords(len(t_seq), (0.0, 0.0, 0.0))
    b_coords = _make_helix_coords(len(b_seq), (14.0, 0.0, 0.0))
    t_cif = _write_synthetic_cif(tmp_path / "t.cif", [("A", t_seq, t_coords)])
    pred_ok = _write_synthetic_cif(
        tmp_path / "pred_ok.cif",
        [("A", t_seq, t_coords), ("B", b_seq, b_coords + np.array([0.4, 0.0, 0.0]))],
    )
    # Only `c_verified` has a saved refolded CIF; `c_no_cif` has NO reference CIF (`save_failed_refolds=false`)!
    _write_synthetic_cif(
        refold_dir / "c_verified.cif",
        [("A", t_seq, t_coords), ("B", b_seq, b_coords)],
        bindcraft_meta={"target_chains": "A", "binder_chains": "B"},
    )
    (proj / "campaign_metadata.json").write_text(
        json.dumps({"settings": {"targets": [{"name": "T1", "target_path": str(t_cif), "chains": "A", "weight": 1.0}]}})
    )
    with open(proj / "2_Refolded" / "!_Refolded.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["design", "outcome", "Binder_Sequence", "i_pDAE"])
        w.writeheader()
        w.writerow({"design": "c_no_cif", "outcome": "rejected", "Binder_Sequence": b_seq, "i_pDAE": "0.90"})
        w.writerow({"design": "c_verified", "outcome": "passed", "Binder_Sequence": b_seq, "i_pDAE": "0.80"})

    counter_file = tmp_path / "calls.txt"
    behavior_file = tmp_path / "beh.json"
    behavior_file.write_text(
        json.dumps(
            {
                "c_no_cif": {"pred_cif": str(pred_ok), "sample_iptms": [0.97, 0.97]},
                "c_verified": {"pred_cif": str(pred_ok), "sample_iptms": [0.80, 0.80]},
            }
        )
    )
    mock_bin = _write_mock_cf_af3(tmp_path / "cf-af3", counter_file, behavior_file)

    _, ranked, counts = score_campaign_mol1(
        str(proj), table="candidates", binary=str(mock_bin), samples=2, use_msa=False, max_rmsd=2.5, quiet=True
    )
    assert counts["ok"] == 1 and counts["unverified_pose"] == 1
    assert [r["design"] for r in ranked] == ["c_verified", "c_no_cif"]
    assert ranked[0]["Mol1_Status"] == "ok" and ranked[0]["Mol1_Pose_Pass"] == "1"
    assert ranked[1]["Mol1_Status"] == "unverified_pose" and ranked[1]["Mol1_Pose_Pass"] == ""


def test_sweep_root_metadata_inheritance_respects_mol1_msa_false(tmp_path, monkeypatch):
    """Child sweep arms with `campaign_metadata.json` ONLY at sweep root inherit `mol1_msa=false` (0 HTTP calls)."""
    from bindcraft import _mol1_inputs as m1i
    from bindcraft.mol1_rank import main as mol1_rank_main

    sweep_root = tmp_path / "sweep_root_only"
    t_seq = "ACDEFGHIKLMNPQRSTVWY"
    b_seq = "GGGGAAAALLLLVVVV"
    t_coords = _make_helix_coords(len(t_seq), (0.0, 0.0, 0.0))
    b_coords = _make_helix_coords(len(b_seq), (14.0, 0.0, 0.0))
    t_cif = _write_synthetic_cif(tmp_path / "target.cif", [("A", t_seq, t_coords)])
    pred_ok = _write_synthetic_cif(
        tmp_path / "pred_ok.cif",
        [("A", t_seq, t_coords), ("B", b_seq, b_coords + np.array([0.3, 0.0, 0.0]))],
    )

    sweep_root.mkdir()
    # Write metadata ONLY at sweep root (matching real production sweep layout!) with mol1_msa=False.
    (sweep_root / "campaign_metadata.json").write_text(
        json.dumps(
            {
                "settings": {
                    "targets": [{"name": "T1", "target_path": str(t_cif), "chains": "A", "weight": 1.0}],
                    "parameter_sweep": {"axes": ["weights_compactness"]},
                    "mol1": True,
                    "mol1_msa": False,
                    "mol1_samples": 2,
                }
            }
        )
    )
    behaviors = {}
    for arm in ("baseline", "weights_compactness_x2"):
        rdir = sweep_root / arm / "3_Ranked"
        rdir.mkdir(parents=True)
        dname = f"{arm}_d0"
        _write_synthetic_cif(
            rdir / f"{dname}.cif",
            [("A", t_seq, t_coords), ("B", b_seq, b_coords)],
            bindcraft_meta={"target_chains": "A", "binder_chains": "B"},
        )
        with open(rdir / "!_Ranked.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["rank", "design", "Binder_Sequence", "i_pDAE"])
            w.writeheader()
            w.writerow({"rank": "1", "design": dname, "Binder_Sequence": b_seq, "i_pDAE": "0.85"})
        behaviors[dname] = {"pred_cif": str(pred_ok), "sample_iptms": [0.88, 0.90]}

    # Any outbound MSA HTTP call MUST fail the test!
    def _forbid_http(*args, **kwargs):
        raise AssertionError("mol1_msa=false from sweep root was ignored!")

    monkeypatch.setattr(m1i, "_http_request_bytes", _forbid_http)

    counter_file = tmp_path / "sw_calls.txt"
    beh_file = tmp_path / "sw_beh.json"
    beh_file.write_text(json.dumps(behaviors))
    mock_bin = _write_mock_cf_af3(tmp_path / "cf-af3", counter_file, beh_file)

    # Note: NO `--no-msa` flag passed on CLI — must inherit `mol1_msa=false` from sweep root metadata!
    mol1_rank_main([str(sweep_root), "--bin", str(mock_bin)])
    assert len(counter_file.read_text().splitlines()) == 2
    for arm in ("baseline", "weights_compactness_x2"):
        with open(sweep_root / arm / "3_Ranked" / "!_Ranked.csv", newline="") as fh:
            rows = list(csv.DictReader(fh))
        assert rows[0]["Mol1_Status"] == "ok"


def test_null_json_settings_top_validation_and_nonzero_exit_on_failure(tmp_path):
    """JSON `null` Mol-1 settings coerce cleanly to defaults; `--top <= 0` refuses; operational failure exits non-zero."""
    from bindcraft._mol1 import resolve_mol1_config
    from bindcraft.mol1_rank import main as mol1_rank_main

    cfg = resolve_mol1_config(
        {
            "mol1_recycles": None,
            "mol1_samples": None,
            "mol1_steps": None,
            "mol1_seed": None,
            "mol1_max_rmsd": None,
            "mol1_msa": None,
            "mol1_inline": None,
        }
    )
    assert (cfg.recycles, cfg.samples, cfg.steps, cfg.seed, cfg.max_rmsd, cfg.use_msa, cfg.inline) == (
        19, 5, 200, 101, 2.5, True, "auto"
    )
    with pytest.raises(ValueError, match="mol1_seed"):
        resolve_mol1_config({"mol1_seed": "not_an_int"})

    proj = tmp_path / "fail_camp"
    rdir = proj / "3_Ranked"
    rdir.mkdir(parents=True)
    t_seq = "ACDEFGHIKLMNPQRSTVWY"
    b_seq = "GGGGAAAALLLLVVVV"
    coords_t = _make_helix_coords(len(t_seq), (0, 0, 0))
    coords_b = _make_helix_coords(len(b_seq), (14, 0, 0))
    t_cif = _write_synthetic_cif(tmp_path / "t.cif", [("A", t_seq, coords_t)])
    _write_synthetic_cif(
        rdir / "d_fail.cif",
        [("A", t_seq, coords_t), ("B", b_seq, coords_b)],
        bindcraft_meta={"target_chains": "A", "binder_chains": "B"},
    )
    (proj / "campaign_metadata.json").write_text(
        json.dumps({"settings": {"targets": [{"name": "T1", "target_path": str(t_cif), "chains": "A"}], "mol1_msa": False}})
    )
    with open(rdir / "!_Ranked.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["rank", "design", "Binder_Sequence", "i_pDAE"])
        w.writeheader()
        w.writerow({"rank": "1", "design": "d_fail", "Binder_Sequence": b_seq, "i_pDAE": "0.80"})

    counter_file = tmp_path / "f_calls.txt"
    beh_file = tmp_path / "f_beh.json"
    beh_file.write_text(json.dumps({"d_fail": {"fail": True}}))
    mock_bin = _write_mock_cf_af3(tmp_path / "cf-af3", counter_file, beh_file)

    with pytest.raises(SystemExit) as exc_top:
        mol1_rank_main([str(proj), "--bin", str(mock_bin), "--top", "0"])
    assert exc_top.value.code == 2

    with pytest.raises(SystemExit) as exc_fail:
        mol1_rank_main([str(proj), "--bin", str(mock_bin), "--samples", "2"])
    assert exc_fail.value.code == 1


def test_strict_sample_completeness_best_iptm_and_atomic_rescore_isolation(tmp_path):
    """Partial samples, missing `has_clash`, or corrupt pred CIF fail cleanly without corrupting prior valid outputs."""
    from bindcraft._mol1 import run_mol1_job
    from bindcraft._mol1_inputs import build_mol1_job_spec

    t_seq = "ACDEFGHIKLMNPQRSTVWY"
    b_seq = "GGGGAAAALLLLVVVV"
    t_coords = _make_helix_coords(len(t_seq), (0, 0, 0))
    b_coords = _make_helix_coords(len(b_seq), (14, 0, 0))
    t_cif = _write_synthetic_cif(tmp_path / "t.cif", [("A", t_seq, t_coords)])
    ref_cif = _write_synthetic_cif(
        tmp_path / "ref.cif",
        [("A", t_seq, t_coords), ("B", b_seq, b_coords)],
        bindcraft_meta={"target_chains": "A", "binder_chains": "B"},
    )
    pred_ok = _write_synthetic_cif(
        tmp_path / "pred_ok.cif",
        [("A", t_seq, t_coords), ("B", b_seq, b_coords + np.array([0.5, 0.0, 0.0]))],
    )
    mode_file = tmp_path / "mode.txt"
    mock_bin = tmp_path / "cf-af3-strict"
    mock_bin.write_text(
        f"""#!{sys.executable}
import json, shutil, sys
from pathlib import Path
args = sys.argv[1:]
if "--help" in args:
    sys.exit(0)
out_cif = [a.split("=", 1)[1] for a in args if a.startswith("--out=")][0]
stem = str(Path(out_cif).with_suffix(""))
mode = Path({str(mode_file)!r}).read_text().strip()
def _sum(val, include_clash=True):
    d = {{"ptm": 0.85, "iptm": val, "chain_pair_iptm": [[0.95, val], [val, 0.92]], "chain_pair_max_contact": [[1.0, 0.9], [0.9, 1.0]], "chain_pair_pae_min": [[0.5, 2.0], [2.0, 0.5]], "chain_plddt": [90.0, 88.0], "ranking_score": val}}
    if include_clash:
        d["has_clash"] = False
    return d
if mode == "good_top_lower_than_max":
    shutil.copyfile({str(pred_ok)!r}, out_cif)
    # Top summary chosen by ranking_score has lower i_ptm (0.70) than sample1 (0.92); Mol1_Best_i_pTM MUST still be 0.92!
    Path(f"{{stem}}_summary_confidences.json").write_text(json.dumps(_sum(0.70)))
    Path(f"{{stem}}_sample0_summary_confidences.json").write_text(json.dumps(_sum(0.70)))
    Path(f"{{stem}}_sample1_summary_confidences.json").write_text(json.dumps(_sum(0.92)))
elif mode == "partial_samples":
    shutil.copyfile({str(pred_ok)!r}, out_cif)
    Path(f"{{stem}}_summary_confidences.json").write_text(json.dumps(_sum(0.80)))
    Path(f"{{stem}}_sample0_summary_confidences.json").write_text(json.dumps(_sum(0.80)))
    # sample1 missing!
elif mode == "missing_clash":
    shutil.copyfile({str(pred_ok)!r}, out_cif)
    Path(f"{{stem}}_summary_confidences.json").write_text(json.dumps(_sum(0.80, include_clash=False)))
    Path(f"{{stem}}_sample0_summary_confidences.json").write_text(json.dumps(_sum(0.80, include_clash=False)))
    Path(f"{{stem}}_sample1_summary_confidences.json").write_text(json.dumps(_sum(0.80, include_clash=False)))
elif mode == "corrupt_cif":
    Path(out_cif).write_text("NOT A VALID CIF")
    Path(f"{{stem}}_summary_confidences.json").write_text(json.dumps(_sum(0.80)))
    Path(f"{{stem}}_sample0_summary_confidences.json").write_text(json.dumps(_sum(0.80)))
    Path(f"{{stem}}_sample1_summary_confidences.json").write_text(json.dumps(_sum(0.80)))
"""
    )
    mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IEXEC)

    spec = build_mol1_job_spec(
        design="strict_d",
        state_name="",
        is_detarget=False,
        reference_cif=str(ref_cif),
        binder_sequence_fallback="",
        target_entry={"name": "T1", "target_path": str(t_cif), "chains": "A", "weight": 1.0, "objective": "target"},
        settings={},
        templates_dir=str(tmp_path / "tpl"),
        recycles=3,
        samples=2,
    )
    out_dir = str(tmp_path / "mol1_strict")

    mode_file.write_text("good_top_lower_than_max")
    res_ok = run_mol1_job(spec, out_dir, binary=str(mock_bin), recycles=3, samples=2)
    assert res_ok.status == "ok"
    assert res_ok.i_ptm == pytest.approx(0.81, abs=1e-6)
    assert res_ok.best_i_ptm == pytest.approx(0.92, abs=1e-6)
    assert res_ok.best_i_ptm >= res_ok.i_ptm
    saved_cif_bytes = Path(res_ok.prediction_cif).read_bytes()

    # Partial samples on rescore MUST fail and MUST NOT overwrite or leave temp dirs behind!
    mode_file.write_text("partial_samples")
    res_partial = run_mol1_job(spec, out_dir, binary=str(mock_bin), recycles=3, samples=2, rescore=True)
    assert res_partial.status == "failed"
    assert Path(res_ok.prediction_cif).read_bytes() == saved_cif_bytes
    assert not list(Path(out_dir).glob(".tmp_*"))

    # Missing has_clash MUST fail (never coerced to 0)!
    mode_file.write_text("missing_clash")
    res_noclash = run_mol1_job(spec, out_dir, binary=str(mock_bin), recycles=3, samples=2, rescore=True)
    assert res_noclash.status == "failed"

    # Corrupt pred CIF with valid reference CIF MUST be `failed`, NOT cacheable `pose_mismatch`!
    mode_file.write_text("corrupt_cif")
    res_corrupt = run_mol1_job(spec, out_dir, binary=str(mock_bin), recycles=3, samples=2, rescore=True)
    assert res_corrupt.status == "failed"


def test_gpu_visibility_and_fail_closed_vram_probe(monkeypatch):
    """Hidden CUDA GPUs are never hijacked; failed VRAM probes fail closed to deferral."""
    from bindcraft import _mol1
    from bindcraft.mol1_rank import _parse_gpu_devices

    for disabled in ("", "-1", "none", "NoDevFiles"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", disabled)
        assert _parse_gpu_devices("") == [None]

    # Unmatched CUDA_VISIBLE_DEVICES must return None (NOT GPU 0's free memory!)
    fake_proc = subprocess.CompletedProcess(
        args=["nvidia-smi"], returncode=0, stdout="0, GPU-aaaa, 40960\n1, GPU-bbbb, 8192\n", stderr=""
    )
    monkeypatch.setattr(_mol1.subprocess, "run", lambda *a, **kw: fake_proc)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-nonexistent")
    assert _mol1.live_cuda_free_gib() is None

    # Failed VRAM probe must fail CLOSED (defer inline Mol-1!)
    ok, reason = _mol1.should_run_inline_mol1({}, gpu_shared=False, is_metal=False)
    assert ok is False and "unable to query" in reason

    # Failed Metal memory probe also fails closed
    monkeypatch.setattr(_mol1, "total_system_memory_gib", lambda: None)
    ok_m, reason_m = _mol1.should_run_inline_mol1({}, gpu_shared=False, is_metal=True)
    assert ok_m is False and "unable to query" in reason_m


def test_large_homomer_symmetry_bounded_and_exact_sequence_check(tmp_path):
    """11 identical target + 11 identical binder chains run instantaneously without 11! OOM; sequence mismatch returns None."""
    import time
    from bindcraft._mol1 import compute_target_aligned_binder_rmsd

    t_seq = "ACDEFGHIKLMNPQRSTVWY"
    b_seq = "GGGGAAAALLLLVVVV"
    b_seq_diff = "GGGGAAAALLLLVVVA"  # same length, 1 residue different!
    chains_ref = []
    chains_pred = []
    for i in range(11):
        ch_t = chr(ord("A") + i)
        ch_b = chr(ord("L") + i)
        tc = _make_helix_coords(len(t_seq), (float(i) * 15.0, 0.0, 0.0))
        bc = _make_helix_coords(len(b_seq), (float(i) * 15.0, 12.0, 0.0))
        chains_ref.append((ch_t, t_seq, tc))
        chains_pred.append((ch_t, t_seq, tc))
        chains_ref.append((ch_b, b_seq, bc))
        chains_pred.append((ch_b, b_seq, bc))
    # Reverse binder chain order in prediction to test exact Hungarian assignment across 11 identical copies!
    pred_t_part = [c for i, c in enumerate(chains_pred) if i % 2 == 0]
    pred_b_part = list(reversed([c for i, c in enumerate(chains_pred) if i % 2 == 1]))
    ref_t_part = [c for i, c in enumerate(chains_ref) if i % 2 == 0]
    ref_b_part = [c for i, c in enumerate(chains_ref) if i % 2 == 1]

    t_names = ",".join(c[0] for c in ref_t_part)
    b_names = ",".join(c[0] for c in ref_b_part)
    ref_cif = _write_synthetic_cif(
        tmp_path / "hom11_ref.cif",
        ref_t_part + ref_b_part,
        bindcraft_meta={"target_chains": t_names, "binder_chains": b_names},
    )
    pred_cif = _write_synthetic_cif(tmp_path / "hom11_pred.cif", pred_t_part + pred_b_part)

    t0 = time.monotonic()
    rmsd = compute_target_aligned_binder_rmsd(
        str(ref_cif), str(pred_cif), tuple(range(11)), tuple(range(11, 22))
    )
    elapsed = time.monotonic() - t0
    assert rmsd is not None and rmsd < 1e-3
    assert elapsed < 2.0

    # Equal-length but different binder sequence MUST return None!
    ref1 = _write_synthetic_cif(
        tmp_path / "seq_ref.cif",
        [("A", t_seq, _make_helix_coords(len(t_seq), (0, 0, 0))), ("B", b_seq, _make_helix_coords(len(b_seq), (14, 0, 0)))],
        bindcraft_meta={"target_chains": "A", "binder_chains": "B"},
    )
    pred_diff = _write_synthetic_cif(
        tmp_path / "seq_diff.cif",
        [("A", t_seq, _make_helix_coords(len(t_seq), (0, 0, 0))), ("B", b_seq_diff, _make_helix_coords(len(b_seq_diff), (14, 0, 0)))],
    )
    assert compute_target_aligned_binder_rmsd(str(ref1), str(pred_diff), (0,), (1,)) is None


def test_msa_tar_strict_validation_and_outage_cooldown(tmp_path, monkeypatch):
    """Malformed/mismatched MSA tarballs raise instead of poisoning cache; outage cooldown prevents repeated stalls."""
    from bindcraft import _mol1_inputs as m1i

    seq_a = "ACDEFGHIKLMNPQRSTVWY"
    seq_b = "MNPQRSTVWYACDEFGHIKL"

    # Missing query 102 -> must raise RuntimeError (never fabricate query-only cache!)
    tar_missing = _build_mock_colabfold_tar(f">101\n{seq_a}\n>h1\n{seq_a}\n\x00")
    with pytest.raises(RuntimeError, match="missing uniref.a3m"):
        m1i._parse_colabfold_tar_a3ms(tar_missing, [("101", seq_a), ("102", seq_b)])

    # Mismatched query sequence -> must raise RuntimeError (never rewrite header onto wrong homologs!)
    tar_mismatch = _build_mock_colabfold_tar(f">101\n{seq_b}\n>h1\n{seq_b}\n\x00")
    with pytest.raises(RuntimeError, match="query mismatch"):
        m1i._parse_colabfold_tar_a3ms(tar_mismatch, [("101", seq_a)])

    # Unidentified header -> must NOT be assigned by position!
    tar_unlabeled = _build_mock_colabfold_tar(f">unknown\n{seq_a}\n>h1\n{seq_a}\n\x00")
    with pytest.raises(RuntimeError, match="missing uniref.a3m"):
        m1i._parse_colabfold_tar_a3ms(tar_unlabeled, [("101", seq_a)])

    # Outage cooldown: 2nd call during cooldown makes ZERO HTTP attempts!
    calls = {"n": 0}

    def _always_fail(url: str, *, data: bytes | None = None, timeout: float = 15.0) -> bytes:
        calls["n"] += 1
        raise OSError("connection refused")

    monkeypatch.setattr(m1i, "_http_request_bytes", _always_fail)
    m1i.clear_msa_failure_cache()
    try:
        seq_cool = "YYYYFFFFWWWWLLLLIIII"
        m1i.fetch_colabfold_target_msas([seq_cool], str(tmp_path / "m"), failure_cooldown_seconds=60.0, quiet=True)
        assert calls["n"] == 1
        _, w2 = m1i.fetch_colabfold_target_msas([seq_cool], str(tmp_path / "m"), failure_cooldown_seconds=60.0, quiet=True)
        assert calls["n"] == 1
        assert "cooldown" in w2[0]
    finally:
        m1i.clear_msa_failure_cache()


def test_stable_bc2_rank_ties_band4_columns_and_summary_refresh(tmp_path):
    """Equal-i_pDAE ties preserve original BC2_Rank order; Band-4 columns stay ordered; catch-up refreshes summary.csv."""
    from bindcraft.campaign import _finalize_campaign_mol1
    from bindcraft.campaign_output import ALWAYS_SUPPRESSED_METRICS, _rank_rows_with_mol1, ordered_csv_columns

    # Equal i_pDAE=0.80: `z_first` had rank 1, `a_second` had rank 2 -> BC2_Rank MUST NOT flip alphabetically!
    rows = [
        {"rank": "1", "design": "z_first", "i_pDAE": "0.80", "Mol1_Status": "ok", "Mol1_i_pTM": "0.75"},
        {"rank": "2", "design": "a_second", "i_pDAE": "0.80", "Mol1_Status": "ok", "Mol1_i_pTM": "0.90"},
    ]
    ranked = _rank_rows_with_mol1(rows)
    by_design = {r["design"]: r for r in ranked}
    assert by_design["z_first"]["BC2_Rank"] == 1
    assert by_design["a_second"]["BC2_Rank"] == 2
    assert by_design["a_second"]["rank"] == 1
    # Re-ranking again preserves exact BC2_Rank stability!
    ranked2 = _rank_rows_with_mol1(ranked)
    by_design2 = {r["design"]: r for r in ranked2}
    assert by_design2["z_first"]["BC2_Rank"] == 1
    assert by_design2["a_second"]["BC2_Rank"] == 2

    # Band-4 suppressed column stays after Band-3 non-suppressed metric in ordered_csv_columns
    suppressed_col = "Surface_Hydrophobicity"
    assert suppressed_col in ALWAYS_SUPPRESSED_METRICS
    cols = ordered_csv_columns(["design", suppressed_col, "Hotspot_Contact_Fraction", "Mol1_i_pTM"])
    assert cols.index("Mol1_i_pTM") < cols.index("Hotspot_Contact_Fraction") < cols.index(suppressed_col)

    # `_finalize_campaign_mol1` refreshes `summary.csv` with caught-up `Mol1_i_pTM`
    proj = tmp_path / "sum_camp"
    rdir = proj / "3_Ranked"
    rdir.mkdir(parents=True)
    t_seq = "ACDEFGHIKLMNPQRSTVWY"
    b_seq = "GGGGAAAALLLLVVVV"
    t_coords = _make_helix_coords(len(t_seq), (0, 0, 0))
    b_coords = _make_helix_coords(len(b_seq), (14, 0, 0))
    t_cif = _write_synthetic_cif(tmp_path / "t.cif", [("A", t_seq, t_coords)])
    pred_ok = _write_synthetic_cif(
        tmp_path / "pred_ok.cif",
        [("A", t_seq, t_coords), ("B", b_seq, b_coords + np.array([0.3, 0.0, 0.0]))],
    )
    _write_synthetic_cif(
        rdir / "d0.cif",
        [("A", t_seq, t_coords), ("B", b_seq, b_coords)],
        bindcraft_meta={"target_chains": "A", "binder_chains": "B"},
    )
    with open(rdir / "!_Ranked.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["rank", "design", "Binder_Sequence", "i_pDAE", "Mol1_Status"])
        w.writeheader()
        w.writerow({"rank": "1", "design": "d0", "Binder_Sequence": b_seq, "i_pDAE": "0.85", "Mol1_Status": "deferred"})
    counter_file = tmp_path / "s_calls.txt"
    beh_file = tmp_path / "s_beh.json"
    beh_file.write_text(json.dumps({"d0": {"pred_cif": str(pred_ok), "sample_iptms": [0.91, 0.91]}}))
    mock_bin = _write_mock_cf_af3(tmp_path / "cf-af3", counter_file, beh_file)
    settings = {
        "targets": [{"name": "T1", "target_path": str(t_cif), "chains": "A", "weight": 1.0}],
        "mol1": True,
        "mol1_msa": False,
        "mol1_samples": 2,
        "mol1_binary": str(mock_bin),
    }
    _finalize_campaign_mol1(str(proj), settings, workers_exited=True)
    summary_csv = proj / "summary.csv"
    assert summary_csv.is_file()
    with open(summary_csv, newline="") as fh:
        metrics_seen = {row["metric"] for row in csv.DictReader(fh)}
    assert "Mol1_i_pTM" in metrics_seen


def test_protonation_aliases_http_retries_and_url_redaction(tmp_path, monkeypatch):
    """Protonation/PTM PDB residue aliases map cleanly; HTTP retries 503s, bypasses loopback proxy, and redacts credentials."""
    import io
    import urllib.error
    import urllib.request
    from bindcraft import _mol1_inputs as m1i
    from bindcraft._mol1 import compute_target_aligned_binder_rmsd

    # 1. Amber/CHARMM/PTM aliases (HID/HIE/HIP/CYX/SEP/MSE) parse cleanly and align with canonical CIF
    t_resnames = ["ALA", "HID", "HIE", "HIP", "CYX", "SEP", "MSE", "GLY", "VAL", "LEU"]
    t_seq_canon = "AHHHCSMGVL"
    b_seq = "GGGGAAAALL"
    t_coords = _make_helix_coords(len(t_seq_canon), (0, 0, 0))
    b_coords = _make_helix_coords(len(b_seq), (14, 0, 0))

    pdb_lines = []
    serial = 1
    for r_i, (rname, ca) in enumerate(zip(t_resnames, t_coords), start=1):
        rec = "HETATM" if rname in ("MSE", "SEP") else "ATOM  "
        for aname, elem, offset in (
            ("N", "N", np.array([-1.2, 0.0, 0.0])),
            ("CA", "C", np.array([0.0, 0.0, 0.0])),
            ("C", "C", np.array([1.2, 0.0, 0.0])),
        ):
            x, y, z = ca + offset
            pdb_lines.append(
                f"{rec}{serial:5d}  {aname:<3s} {rname:>3s} A{r_i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           {elem}\n"
            )
            serial += 1
    pdb_lines.append("END\n")
    pdb_path = tmp_path / "amber_target.pdb"
    pdb_path.write_text("".join(pdb_lines))

    chains = m1i.read_structure_chains(str(pdb_path))
    assert chains["A"].sequence == t_seq_canon

    ref_cif = _write_synthetic_cif(
        tmp_path / "canon_ref.cif",
        [("A", t_seq_canon, t_coords), ("B", b_seq, b_coords)],
        bindcraft_meta={"target_chains": "A", "binder_chains": "B"},
    )
    pred_cif = _write_synthetic_cif(
        tmp_path / "canon_pred.cif",
        [("A", t_seq_canon, t_coords), ("B", b_seq, b_coords + np.array([0.2, 0.0, 0.0]))],
    )
    rmsd = compute_target_aligned_binder_rmsd(str(ref_cif), str(pred_cif), (0,), (1,))
    assert rmsd is not None and abs(rmsd - 0.2) < 1e-3

    # 2. Credential redaction in display URL and failure warnings
    assert (
        m1i.sanitize_url_for_display("https://alice:topsecret@msa.lab.internal:8443/v1?key=xyz#frag")
        == "https://msa.lab.internal:8443/v1"
    )

    # 3. Transient HTTP 503 retries and succeeds; 404 fails immediately without retry; loopback bypasses proxy
    monkeypatch.setattr(m1i.time, "sleep", lambda _s: None)
    attempts = {"n": 0, "ua": ""}

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def read(self):
            return b"ok-payload"

    def _flaky_urlopen(req, timeout=15.0):
        attempts["n"] += 1
        attempts["ua"] = req.get_header("User-agent") or ""
        if attempts["n"] < 3:
            raise urllib.error.HTTPError(req.full_url, 503, "Service Unavailable", {}, io.BytesIO(b""))
        return _FakeResp()

    monkeypatch.setattr(urllib.request, "urlopen", _flaky_urlopen)
    assert m1i._http_request_bytes("https://api.colabfold.com/ticket/1", timeout=5.0) == b"ok-payload"
    assert attempts["n"] == 3
    assert "localfold" in attempts["ua"]

    attempts_404 = {"n": 0}

    def _always_404(req, timeout=15.0):
        attempts_404["n"] += 1
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO(b""))

    monkeypatch.setattr(urllib.request, "urlopen", _always_404)
    with pytest.raises(urllib.error.HTTPError):
        m1i._http_request_bytes("https://api.colabfold.com/ticket/missing", timeout=5.0)
    assert attempts_404["n"] == 1

    # Loopback bypasses ambient proxy via ProxyHandler({})
    proxy_bypassed = {"used": False}

    class _FakeOpener:
        def open(self, req, timeout=15.0):
            proxy_bypassed["used"] = True
            return _FakeResp()

    def _fake_build_opener(*handlers):
        assert any(isinstance(h, urllib.request.ProxyHandler) and h.proxies == {} for h in handlers)
        return _FakeOpener()

    monkeypatch.setattr(urllib.request, "build_opener", _fake_build_opener)
    assert m1i._http_request_bytes("http://127.0.0.1:8080/ticket/msa", timeout=5.0) == b"ok-payload"
    assert proxy_bypassed["used"] is True

    # Failure warning never leaks embedded URL credentials
    m1i.clear_msa_failure_cache()
    try:
        _, warns = m1i.fetch_colabfold_target_msas(
            ["ACDEFGHIKLMNPQRSTVWY"],
            str(tmp_path / "cred_msa"),
            server_url="https://alice:topsecret@msa.lab.internal",
            failure_cooldown_seconds=0.0,
            quiet=True,
        )
        assert warns
        assert "topsecret" not in warns[0] and "alice" not in warns[0]
        assert "https://msa.lab.internal" in warns[0]
    finally:
        m1i.clear_msa_failure_cache()


def test_rescore_failure_preserves_cache_all_failed_guard_and_offline_regate(tmp_path, capsys):
    """Offline `--max-rmsd` re-gating needs no cf-af3; `--rescore` failure preserves prior JSON and `3_Ranked/!_Ranked.csv`."""
    from bindcraft.mol1_rank import main as mol1_rank_main, score_campaign_mol1

    proj = tmp_path / "offline_camp"
    rdir = proj / "3_Ranked"
    rdir.mkdir(parents=True)
    t_seq = "ACDEFGHIKLMNPQRSTVWY"
    b_seq = "GGGGAAAALLLLVVVV"
    t_coords = _make_helix_coords(len(t_seq), (0, 0, 0))
    b_coords = _make_helix_coords(len(b_seq), (14, 0, 0))

    t_cif = _write_synthetic_cif(tmp_path / "t.cif", [("A", t_seq, t_coords)])
    pred_cif = _write_synthetic_cif(
        tmp_path / "pred.cif",
        [("A", t_seq, t_coords), ("B", b_seq, b_coords + np.array([1.2, 0.0, 0.0]))],
    )
    _write_synthetic_cif(
        rdir / "d0.cif",
        [("A", t_seq, t_coords), ("B", b_seq, b_coords)],
        bindcraft_meta={"target_chains": "A", "binder_chains": "B"},
    )
    (proj / "campaign_metadata.json").write_text(
        json.dumps(
            {
                "settings": {
                    "targets": [{"name": "T1", "target_path": str(t_cif), "chains": "A", "weight": 1.0}],
                    "mol1": True,
                    "mol1_msa": False,
                    "mol1_samples": 2,
                }
            }
        )
    )
    with open(rdir / "!_Ranked.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["rank", "design", "Binder_Sequence", "i_pDAE"])
        w.writeheader()
        w.writerow({"rank": "1", "design": "d0", "Binder_Sequence": b_seq, "i_pDAE": "0.88"})

    counter_file = tmp_path / "calls.txt"
    beh_file = tmp_path / "beh.json"
    beh_file.write_text(json.dumps({"d0": {"pred_cif": str(pred_cif), "sample_iptms": [0.92, 0.90]}}))
    mock_bin = _write_mock_cf_af3(tmp_path / "cf-af3", counter_file, beh_file)

    # Initial cold score
    mol1_rank_main([str(proj), "--bin", str(mock_bin)])
    result_json = rdir / "mol1" / "d0_mol1_result.json"
    assert json.loads(result_json.read_text())["status"] == "ok"
    assert len(counter_file.read_text().splitlines()) == 1

    # Offline `--max-rmsd 0.5` re-gate with nonexistent cf-af3 -> MUST succeed without invoking cf-af3 and print 0/1 Tier-0 warning!
    capsys.readouterr()
    mol1_rank_main([str(proj), "--bin", str(tmp_path / "no_such_cf_af3"), "--max-rmsd", "0.5"])
    captured = capsys.readouterr().out
    assert "Warning: 0/1 design(s) passed the Mol-1 Tier-0" in captured
    with open(rdir / "!_Ranked.csv", newline="") as fh:
        rows_after_regate = list(csv.DictReader(fh))
    assert rows_after_regate[0]["Mol1_Status"] == "pose_mismatch"
    assert len(counter_file.read_text().splitlines()) == 1

    # Forced `--rescore` where all folds fail -> MUST preserve prior valid JSON AND leave `!_Ranked.csv` untouched!
    ranked_before = (rdir / "!_Ranked.csv").read_text()
    beh_file.write_text(json.dumps({"d0": {"fail": True}}))
    _out, _rows, fail_counts = score_campaign_mol1(
        str(proj), binary=str(mock_bin), rescore=True, quiet=True
    )
    assert fail_counts["failed"] == 1
    assert json.loads(result_json.read_text())["status"] == "ok"
    assert (rdir / "!_Ranked.csv").read_text() == ranked_before


def test_multigpu_singleflight_dedup_slurm_inline_memory_and_worker_handoff(tmp_path, monkeypatch):
    """Multi-GPU runs first job single-flight, deduplicates/maps SLURM GPUs, caps inline `--memory`, defers on error, and hands off 1-worker CUDA `--mol1`."""
    import threading
    import time
    from bindcraft import campaign as camp_mod
    from bindcraft import design_workers as dw_mod
    from bindcraft import mol1_rank as mr_mod
    from bindcraft._mol1 import Mol1StateResult, build_cf_af3_command, inline_mol1_memory_cap_gb
    from bindcraft._mol1_inputs import Mol1JobSpec

    # 1. GPU dedup & SLURM CUDA_VISIBLE_DEVICES ordinal mapping
    monkeypatch.setattr(mr_mod, "visible_design_gpus", lambda: [])
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert mr_mod._parse_gpu_devices("0,0,1,0") == ["0", "1"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-AAA,GPU-BBB")
    assert mr_mod._parse_gpu_devices("1,0,1") == ["GPU-BBB", "GPU-AAA"]
    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES"):
        mr_mod._parse_gpu_devices("2")

    # 2. Inline `--memory` cap helper & CLI argv forwarding
    assert inline_mol1_memory_cap_gb(20.4, is_metal=False) == 18
    assert inline_mol1_memory_cap_gb(7.0, is_metal=False) == 6
    assert inline_mol1_memory_cap_gb(20.4, is_metal=True) is None
    dummy_spec = Mol1JobSpec(
        design="d0",
        state_name="",
        is_detarget=False,
        reference_cif="",
        target_sequences=("ACDEFGHIKL",),
        binder_sequences=("GGGGAAAALL",),
        target_chain_indices=(0,),
        binder_chain_indices=(1,),
        cyclize_peptide=False,
        template_arg="",
        target_template_source="",
        binder_template_source="",
        job_digest="abc123",
    )
    cmd_mem = build_cf_af3_command("/bin/cf-af3", dummy_spec, "/tmp/out.cif", memory_gb=18)
    assert "--memory=18" in cmd_mem

    # 3. Single-flight first job on multi-GPU fan-out
    proj = tmp_path / "mgpu_camp"
    rdir = proj / "3_Ranked"
    rdir.mkdir(parents=True)
    t_seq = "ACDEFGHIKLMNPQRSTVWY"
    b_seq = "GGGGAAAALLLLVVVV"
    t_coords = _make_helix_coords(len(t_seq), (0, 0, 0))
    b_coords = _make_helix_coords(len(b_seq), (14, 0, 0))
    t_cif = _write_synthetic_cif(tmp_path / "t_mgpu.cif", [("A", t_seq, t_coords)])
    rows = []
    for i in range(3):
        dname = f"d{i}"
        _write_synthetic_cif(
            rdir / f"{dname}.cif",
            [("A", t_seq, t_coords), ("B", b_seq, b_coords)],
            bindcraft_meta={"target_chains": "A", "binder_chains": "B"},
        )
        rows.append({"rank": str(i + 1), "design": dname, "Binder_Sequence": b_seq, "i_pDAE": "0.85"})

    fake_bin = tmp_path / "cf-af3-sf"
    fake_bin.write_text("#!/bin/sh\necho 'cf-af3 --model=mol1'\nexit 0\n")
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)

    events: list[tuple[str, str]] = []
    events_lock = threading.Lock()
    first_done = threading.Event()

    def _stub_run_mol1_job(spec, out_dir, **kwargs):
        with events_lock:
            events.append(("start", spec.design))
        if spec.design == "d0":
            time.sleep(0.05)
            first_done.set()
        else:
            # Must NOT start until single-flight job d0 has already completed!
            assert first_done.is_set(), f"{spec.design} started before single-flight warmup finished"
        with events_lock:
            events.append(("end", spec.design))
        return Mol1StateResult(
            design=spec.design,
            state_name=spec.state_name,
            status="ok",
            job_digest=spec.job_digest,
            i_ptm=0.90,
            best_i_ptm=0.92,
            has_clash=0,
            pose_rmsd=0.5,
            pose_pass=1,
            samples_parsed=2,
        )

    monkeypatch.setattr(mr_mod, "run_mol1_job", _stub_run_mol1_job)
    settings = {
        "targets": [{"name": "T1", "target_path": str(t_cif), "chains": "A", "weight": 1.0}],
        "mol1": True,
        "mol1_msa": False,
        "mol1_samples": 2,
        "mol1_binary": str(fake_bin),
    }
    updates, counts = mr_mod.score_designs_mol1(
        str(proj),
        rows,
        settings,
        stage_dir=str(rdir),
        gpu_devices=["gpu0", "gpu1"],
        quiet=True,
    )
    assert counts["ok"] == 3 and len(updates) == 3
    assert events[0] == ("start", "d0") and events[1] == ("end", "d0")

    # 4. Inline unexpected exception marks `deferred` (not `failed`) and forwards computed `memory_gb`
    with open(rdir / "!_Ranked.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["rank", "design", "Binder_Sequence", "i_pDAE"])
        w.writeheader()
        w.writerow(rows[0])
    seen_mem: dict[str, int | None] = {}

    def _boom_score(*_args, **kwargs):
        seen_mem["memory_gb"] = kwargs.get("memory_gb")
        raise RuntimeError("transient inline error")

    monkeypatch.setattr(camp_mod._apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr("bindcraft._accel_cuda.is_cuda_backend", lambda: False)
    monkeypatch.setattr("bindcraft._mol1.live_cuda_free_gib", lambda _gpu=None: 24.5)
    monkeypatch.setattr(mr_mod, "score_campaign_mol1", _boom_score)
    camp_mod._score_newly_accepted_mol1(str(proj), ["d0"], settings)
    assert seen_mem["memory_gb"] == 23
    with open(rdir / "!_Ranked.csv", newline="") as fh:
        assert list(csv.DictReader(fh))[0]["Mol1_Status"] == "deferred"

    # 5. Single-worker CUDA `--mol1` routes through child worker for 100% VRAM handoff; non-mol1 stays in-process
    launched = {"count": 0}
    monkeypatch.setattr(dw_mod, "running_as_design_worker", lambda: False)
    monkeypatch.setattr(dw_mod, "visible_design_gpus", lambda: ["GPU-0"])
    monkeypatch.setattr(dw_mod, "plan_design_workers", lambda *_a, **_kw: [{"gpu": "GPU-0", "card": 0, "memory_fraction": 0.0, "residue_count": 200}])
    monkeypatch.setattr(dw_mod, "launch_design_workers", lambda *_a, **_kw: (launched.__setitem__("count", launched["count"] + 1) or 0))
    assert dw_mod.dispatch_design_workers({"mol1": False}, str(tmp_path / "w_no"), worker_command=["true"]) is None
    assert launched["count"] == 0
    assert dw_mod.dispatch_design_workers({"mol1": True}, str(tmp_path / "w_yes"), worker_command=["true"]) == 0
    assert launched["count"] == 1


def test_phase2d_mol1_atomic_rescore_samples_check_preflight_memo_and_early_defer(tmp_path, monkeypatch):
    """Phase 2D: killed rescore preserves prior CIF+JSON, samples_parsed gate, memoized preflight, tight OOM markers, early inline defer."""
    import bindcraft._mol1 as mol1_mod
    from bindcraft._mol1_inputs import build_mol1_job_spec
    import bindcraft.campaign as camp_mod

    # 1. Tightened memory refusal markers reject false positives and match genuine OOM/memory refusals.
    assert mol1_mod.is_memory_refusal("bloom filter error: key exceeds 1024 tokens") is False
    assert mol1_mod.is_memory_refusal("out of room in temp directory") is False
    assert mol1_mod.is_memory_refusal("CUDA OOM while allocating pair representation") is True
    assert mol1_mod.is_memory_refusal("Requested buffer exceeds device memory") is True
    assert mol1_mod.is_memory_refusal("Error: fold does not fit on this card (out of memory)") is True

    # 2. Memoized preflight_mol1 skips repeated `--help` forks for unchanged binary, re-probes if binary changes.
    fake_bin = tmp_path / "memo_cf_af3"
    fake_bin.write_text("#!/bin/sh\necho 'usage: cf-af3 --model=mol1'\n")
    fake_bin.chmod(0o755)
    help_calls = []
    real_run = mol1_mod.subprocess.run

    def _spy_run(cmd, *a, **kw):
        if len(cmd) >= 2 and cmd[1] == "--help":
            help_calls.append(cmd[0])
        return real_run(cmd, *a, **kw)

    monkeypatch.setattr(mol1_mod.subprocess, "run", _spy_run)
    assert mol1_mod.preflight_mol1({"mol1": True, "mol1_binary": str(fake_bin)}) == str(fake_bin.resolve())
    assert mol1_mod.preflight_mol1({"mol1": True, "mol1_binary": str(fake_bin)}) == str(fake_bin.resolve())
    assert len(help_calls) == 1
    # Modifying binary changes size/mtime -> triggers fresh probe!
    fake_bin.write_text("#!/bin/sh\necho 'usage: cf-af3 --model=mol1 v2'\n")
    assert mol1_mod.preflight_mol1({"mol1": True, "mol1_binary": str(fake_bin)}) == str(fake_bin.resolve())
    assert len(help_calls) == 2

    # 3. Killed rescore between CIF publication and result JSON replace preserves previous CIF + JSON intact,
    #    and samples_parsed < min_samples rejects stale cache hits!
    t_seq = "ACDEFGHIKLMNPQRSTVWY"
    b_seq = "GGGGAAAALLLLVVVV"
    t_ca = np.stack([np.arange(len(t_seq), dtype=np.float32) * 3.8, np.zeros(len(t_seq)), np.zeros(len(t_seq))], axis=-1)
    b_ca1 = np.stack([np.arange(len(b_seq), dtype=np.float32) * 3.8, np.full(len(b_seq), 10.0), np.zeros(len(b_seq))], axis=-1)
    b_ca2 = np.stack([np.arange(len(b_seq), dtype=np.float32) * 3.8, np.full(len(b_seq), 25.0), np.zeros(len(b_seq))], axis=-1)
    t_cif = _write_synthetic_cif(tmp_path / "t.cif", [("A", t_seq, t_ca)])
    ref_cif = _write_synthetic_cif(
        tmp_path / "ref.cif",
        [("A", t_seq, t_ca), ("B", b_seq, b_ca1)],
        bindcraft_meta={"binder_chains": "B", "target_chains": "A"},
    )
    pred1 = _write_synthetic_cif(tmp_path / "pred1.cif", [("A", t_seq, t_ca), ("B", b_seq, b_ca1)])
    pred2 = _write_synthetic_cif(tmp_path / "pred2.cif", [("A", t_seq, t_ca), ("B", b_seq, b_ca2)])
    counter_file = tmp_path / "c.txt"
    beh_file = tmp_path / "b.json"
    beh_file.write_text(json.dumps({"d_atom": {"pred_cif": str(pred1), "sample_iptms": [0.88, 0.86]}}))
    mock_bin = _write_mock_cf_af3(tmp_path / "cf-af3-atom", counter_file, beh_file)
    spec = build_mol1_job_spec(
        design="d_atom",
        state_name="",
        is_detarget=False,
        reference_cif=str(ref_cif),
        binder_sequence_fallback="",
        target_entry={"name": "T1", "target_path": str(t_cif), "chains": "A", "weight": 1.0, "objective": "target"},
        settings={},
        templates_dir=str(tmp_path / "tpl"),
        recycles=3,
        samples=2,
    )
    out_dir = str(tmp_path / "mol1_atom")
    res1 = mol1_mod.run_mol1_job(spec, out_dir, binary=str(mock_bin), recycles=3, samples=2)
    assert res1.status == "ok" and res1.samples_parsed == 2
    orig_cif_bytes = Path(res1.prediction_cif).read_bytes()

    # min_samples validation on cache lookup!
    assert mol1_mod.load_cached_mol1_job(spec, out_dir, 2.5, min_samples=2) is not None
    assert mol1_mod.load_cached_mol1_job(spec, out_dir, 2.5, min_samples=5) is None

    # Simulate SIGKILL right after _publish_work_outputs and BEFORE _write_json_atomic during --rescore!
    beh_file.write_text(json.dumps({"d_atom": {"pred_cif": str(pred2), "sample_iptms": [0.10, 0.12]}}))
    real_write_json = mol1_mod._write_json_atomic

    def _crash_before_json_commit(path, payload):
        if str(path).endswith("_mol1_result.json"):
            raise RuntimeError("simulated SIGKILL before JSON commit")
        return real_write_json(path, payload)

    monkeypatch.setattr(mol1_mod, "_write_json_atomic", _crash_before_json_commit)
    with pytest.raises(RuntimeError, match="simulated SIGKILL"):
        mol1_mod.run_mol1_job(spec, out_dir, binary=str(mock_bin), recycles=3, samples=2, rescore=True)

    # Original cached result AND its exact CIF must still be 100% intact (zero clobbering!).
    cached_after_crash = mol1_mod.load_cached_mol1_job(spec, out_dir, 2.5, min_samples=2)
    assert cached_after_crash is not None
    assert cached_after_crash.status == "ok"
    assert cached_after_crash.prediction_cif == res1.prediction_cif
    assert Path(res1.prediction_cif).read_bytes() == orig_cif_bytes
    assert cached_after_crash.i_ptm == pytest.approx(0.87, abs=1e-6)

    # Astra P1 #9 / P1-C: Cleaning superseded outputs for stem `D_T` MUST NOT delete neighboring stems
    # (`D_T.v2.<tag>.cif`, `D_T_sample0.<tag>.cif`, `D_T_sample0_mol1_result.json`), while cleaning manifest-owned files!
    sib_dir = tmp_path / "mol1_sibling_guard"
    sib_dir.mkdir()
    keep_a = sib_dir / "D_T.abcdef012345_100_000000002.cif"
    old_a = sib_dir / "D_T.abcdef012345_100_000000001.cif"
    old_aux = sib_dir / "D_T_sample2_summary_confidences.json"
    neighbor_v2 = sib_dir / "D_T.v2.abcdef012345_100_000000001.cif"
    neighbor_s0_cif = sib_dir / "D_T_sample0.abcdef123456_123_123456789.cif"
    neighbor_s0_json = sib_dir / "D_T_sample0_mol1_result.json"
    for p in (keep_a, old_a, old_aux, neighbor_v2, neighbor_s0_cif, neighbor_s0_json):
        p.write_text("data_model\n")
    mol1_mod._cleanup_superseded_outputs(
        str(sib_dir),
        "D_T",
        str(keep_a),
        str(old_a),
        prev_published_names=[old_a.name, old_aux.name],
    )
    assert keep_a.is_file()
    assert not old_a.exists()
    assert not old_aux.exists()
    assert neighbor_v2.is_file()
    assert neighbor_s0_cif.is_file()
    assert neighbor_s0_json.is_file()

    # 4. Early inline deferral for mol1_inline='never' and BINDCRAFT_GPU_SHARED=1 skips bg_compiler.wait_idle & nvidia-smi!
    proj = tmp_path / "proj_early_defer"
    rdir = proj / "3_Ranked"
    rdir.mkdir(parents=True)
    with open(rdir / "!_Ranked.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["rank", "design", "Binder_Sequence", "i_pDAE"])
        w.writeheader()
        w.writerow({"rank": "1", "design": "d0", "Binder_Sequence": b_seq, "i_pDAE": "0.88"})

    class _BoomBG:
        def wait_idle(self):
            raise AssertionError("bg_compiler.wait_idle() should not run when inline Mol-1 is statically deferred")

    monkeypatch.setattr(mol1_mod, "live_cuda_free_gib", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unexpected nvidia-smi")))
    camp_mod._score_newly_accepted_mol1(str(proj), ["d0"], {"mol1": True, "mol1_inline": "never"}, bg_compiler=_BoomBG())
    with open(rdir / "!_Ranked.csv", newline="") as fh:
        assert list(csv.DictReader(fh))[0]["Mol1_Status"] == "deferred"

    monkeypatch.setenv("BINDCRAFT_GPU_SHARED", "1")
    camp_mod._score_newly_accepted_mol1(str(proj), ["d0"], {"mol1": True, "mol1_inline": "auto"}, bg_compiler=_BoomBG())
