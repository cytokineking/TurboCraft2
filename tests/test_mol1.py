# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Core unit & integration tests for Mol-1 validation, ranking, and epitope-aligned pose gating."""
from __future__ import annotations

import csv
import json
import math
import os
import stat
import subprocess
import sys
import time
from pathlib import Path
from unittest import mock

import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
import numpy as np
import pytest

from tests.conftest import make_helix_coords, rotation_matrix_z, write_synthetic_cif

REPO_ROOT = Path(__file__).resolve().parent.parent
CD33_RESULTS_ROOT = Path(
    os.environ.get("TC2_CD33_RESULTS_ROOT", str(REPO_ROOT / "results" / "cd33_r69_vhh_20261218"))
)

_ONE_TO_THREE = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}


def test_standalone_mol1_modules_do_not_import_jax():
    code = (
        "import sys; "
        "import bindcraft._scaffold_edits, bindcraft.campaign_log, bindcraft.campaign_output, "
        "bindcraft.rank, bindcraft._mol1_inputs, bindcraft._mol1, bindcraft.mol1_rank; "
        "assert 'jax' not in sys.modules, [k for k in sys.modules if k.startswith('jax')]; "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "OK"


def test_mol1_settings_do_not_change_bc2_design_hash():
    from bindcraft.design_identity import design_hash
    from bindcraft.settings import load_settings

    base = load_settings({"target": "hPDL1", "binder_lengths": [80, 80]})
    with_mol1 = load_settings({
        "target": "hPDL1", "binder_lengths": [80, 80], "mol1": True,
        "mol1_recycles": 9, "mol1_samples": 3, "mol1_max_rmsd": 3.0,
        "mol1_msa": False, "mol1_msa_server": "https://msa.example.org", "mol1_binary": "cf-af3",
    })
    assert design_hash(base, {"binder_length": 80, "trajectory_seed": 42})[0] == design_hash(
        with_mol1, {"binder_length": 80, "trajectory_seed": 42}
    )[0]


def test_finalize_campaign_mol1_honors_parent_resolved_tpu_chips(tmp_path):
    """When BINDCRAFT_TPU_PARENT_RESOLVED=1, catch-up must keep parent-resolved chips without re-selecting."""
    from bindcraft._engine import tpu as tpu_platform
    from bindcraft import campaign, mol1_rank

    captured: dict[str, object] = {}

    def _fake_score(proj, **kwargs):
        captured.update(kwargs)
        return str(Path(proj) / "3_Ranked" / "!_Ranked.csv"), [], {"ok": 0}

    ranked_dir = tmp_path / "3_Ranked"
    ranked_dir.mkdir(parents=True)
    with open(ranked_dir / "!_Ranked.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["rank", "design", "Mol1_Status"])
        w.writeheader()
        w.writerow({"rank": "1", "design": "d1", "Mol1_Status": "deferred"})

    with (
        mock.patch.dict(
            os.environ,
            {
                "BINDCRAFT_TPU_PARENT_CHIPS": "2,3",
                "BINDCRAFT_TPU_PARENT_RESOLVED": "1",
                "BINDCRAFT_TPU_IDS": "0",
            },
            clear=False,
        ),
        mock.patch.object(tpu_platform, "resolve_tpu_chip_selection", side_effect=AssertionError("must not re-resolve")),
        mock.patch.object(mol1_rank, "score_campaign_mol1", side_effect=_fake_score),
    ):
        campaign._finalize_campaign_mol1(str(tmp_path), {"mol1": True}, workers_exited=True)

    assert captured["gpu_devices"] == ["2", "3"]

    # Without BINDCRAFT_TPU_PARENT_RESOLVED=1, selector is still applied to visible chips.
    captured.clear()
    with (
        mock.patch.dict(
            os.environ,
            {"BINDCRAFT_TPU_PARENT_CHIPS": "2,3", "BINDCRAFT_TPU_IDS": "0"},
            clear=False,
        ),
        mock.patch.object(mol1_rank, "score_campaign_mol1", side_effect=_fake_score),
    ):
        os.environ.pop("BINDCRAFT_TPU_PARENT_RESOLVED", None)
        campaign._finalize_campaign_mol1(str(tmp_path), {"mol1": True}, workers_exited=True)

    assert captured["gpu_devices"] == ["2"]


@pytest.mark.parametrize(
    "modality,expected_chains,expected_kept,expected_stripped",
    [
        ("VHH", ["A"], {1, 26, 34, 51, 58, 95, 96, 127}, {27, 33, 35, 37, 45, 52, 57, 100, 114}),
        ("scFv", ["H", "L"], {("H", 26), ("H", 51), ("H", 60), ("H", 95), ("L", 24), ("L", 50), ("L", 56)}, {("H", 31), ("H", 52), ("H", 72), ("H", 99), ("H", 106), ("L", 30), ("L", 91)}),
    ],
)
def test_framework_template_strips_design_and_keeps_held_bang_spans(
    tmp_path, modality, expected_chains, expected_kept, expected_stripped
):
    from bindcraft._mol1_inputs import build_framework_template_cif, parse_design_edit_positions, read_structure_chains
    from bindcraft.protein import ResidueFlags, scaffold_edit_spans

    cfg = json.loads((REPO_ROOT / "settings" / "modality" / f"{modality}.json").read_text())
    scaffold_path = str(REPO_ROOT / cfg["binder_scaffold"])
    edits = cfg["mutate_positions"]
    for ch in expected_chains:
        expected_design = {
            r for start, end, _, flags in scaffold_edit_spans(edits, ch)
            if flags & ResidueFlags.DESIGN for r in range(start, end + 1)
        }
        assert parse_design_edit_positions(edits, ch) == expected_design

    fw_cif, kept_chains = build_framework_template_cif(scaffold_path, edits, str(tmp_path))
    assert kept_chains == expected_chains
    chains_map = read_structure_chains(fw_cif)
    if len(expected_chains) == 1:
        res_set = set(chains_map[expected_chains[0]].res_ids)
        assert expected_kept <= res_set and res_set.isdisjoint(expected_stripped)
    else:
        for ch, rid in expected_kept:
            assert rid in set(chains_map[ch].res_ids)
        for ch, rid in expected_stripped:
            assert rid not in set(chains_map[ch].res_ids)


def test_job_builder_modalities_and_cyclic_hpdl1(tmp_path):
    from bindcraft._mol1 import build_cf_af3_command
    from bindcraft._mol1_inputs import build_cyclic_job_json, build_mol1_job_spec, read_structure_chains

    t_seq1, t_seq2 = "ACDEFGHIKLMNPQRSTVWY", "MNPQRSTVWYACDEFGHIKL"
    b_seq1, b_seq2 = "GGGGAAAALLLLVVVV", "SSSSPPPPTTTTYYYY"
    t1_cif = write_synthetic_cif(tmp_path / "t1.cif", [("A", t_seq1, make_helix_coords(len(t_seq1), (0, 0, 0)))])
    des1 = write_synthetic_cif(
        tmp_path / "des1.cif",
        [("A", t_seq1, make_helix_coords(len(t_seq1), (0, 0, 0))), ("B", b_seq1, make_helix_coords(len(b_seq1), (15, 0, 0)))],
        bindcraft_meta={"target_chains": "A", "binder_chains": "B"},
    )
    spec_dn = build_mol1_job_spec(
        design="des1", state_name="", is_detarget=False, reference_cif=str(des1), binder_sequence_fallback="",
        target_entry={"name": "T1", "target_path": str(t1_cif), "chains": "A", "weight": 1.0, "objective": "target"},
        settings={}, templates_dir=str(tmp_path / "tpl"),
    )
    assert (spec_dn.target_chain_indices, spec_dn.binder_chain_indices) == ((0,), (1,))
    assert spec_dn.template_arg == f"{t1_cif.resolve()}:A@0"
    cmd = build_cf_af3_command("cf-af3", spec_dn, str(tmp_path / "out.cif"))
    assert "--defaults" not in cmd and "--model=mol1" in cmd and "--recycles=19" in cmd and "--samples=5" in cmd

    # Multi-chain target + scFv binder
    t2_cif = write_synthetic_cif(
        tmp_path / "t2.cif",
        [("A", t_seq1, make_helix_coords(len(t_seq1), (0, 0, 0))), ("B", t_seq2, make_helix_coords(len(t_seq2), (0, 20, 0)))],
    )
    des_scfv = write_synthetic_cif(
        tmp_path / "des_scfv.cif",
        [
            ("A", t_seq1, make_helix_coords(len(t_seq1), (0, 0, 0))),
            ("B", t_seq2, make_helix_coords(len(t_seq2), (0, 20, 0))),
            ("C", b_seq1, make_helix_coords(len(b_seq1), (18, 0, 0))),
            ("D", b_seq2, make_helix_coords(len(b_seq2), (18, 20, 0))),
        ],
        bindcraft_meta={"target_chains": "A,B", "binder_chains": "C,D"},
    )
    scfv_cfg = json.loads((REPO_ROOT / "settings" / "modality" / "scFv.json").read_text())
    scfv_cfg["binder_scaffold"] = str(REPO_ROOT / scfv_cfg["binder_scaffold"])
    spec_scfv = build_mol1_job_spec(
        design="des_scfv", state_name="", is_detarget=False, reference_cif=str(des_scfv), binder_sequence_fallback="",
        target_entry={"name": "hIL2R", "target_path": str(t2_cif), "chains": "A,B", "weight": 1.0, "objective": "target"},
        settings=scfv_cfg, templates_dir=str(tmp_path / "tpl"),
    )
    slot0, slot1 = spec_scfv.template_arg.split(",")
    assert slot0 == f"{t2_cif.resolve()}:A@0+{t2_cif.resolve()}:B@1" and ":H@2+" in slot1 and ":L@3" in slot1

    # Cyclic peptide on non-1-indexed shipped hPDL1.pdb
    hpdl1_pdb = REPO_ROOT / "settings" / "target" / "structures" / "hPDL1.pdb"
    t_chain = read_structure_chains(str(hpdl1_pdb))["A"]
    assert t_chain.res_ids[0] == 18
    pep_seq = "GCRGDMFGCA"
    des_cyc = write_synthetic_cif(
        tmp_path / "cyc_hpdl1.cif",
        [("A", t_chain.sequence, make_helix_coords(len(t_chain.sequence), (0, 0, 0))), ("B", pep_seq, make_helix_coords(len(pep_seq), (14, 0, 0)))],
        bindcraft_meta={"target_chains": "A", "binder_chains": "B"},
    )
    spec_cyc = build_mol1_job_spec(
        design="cyc_hpdl1", state_name="", is_detarget=False, reference_cif=str(des_cyc), binder_sequence_fallback="",
        target_entry={"name": "hPDL1", "target_path": str(hpdl1_pdb), "chains": "A", "weight": 1.0, "objective": "target"},
        settings={"cyclize_peptide": True}, templates_dir=str(tmp_path / "tpl"),
    )
    payload = build_cyclic_job_json(spec_cyc, 101)
    assert payload["bondedAtomPairs"] == [[["B", 1, "N"], ["B", len(pep_seq), "C"]]]
    assert all(entry["protein"]["templates"] == [] for entry in payload["sequences"])
    job_arg = str(tmp_path / "j.json")
    cyc_cmd = build_cf_af3_command("cf-af3", spec_cyc, str(tmp_path / "cyc.cif"), job_json_path=job_arg)
    assert f"--job={job_arg}" in cyc_cmd and f"--template={hpdl1_pdb.resolve()}:A@0" in cyc_cmd

    # FASTA / disordered target -> no template, keeps validated crop sequence
    idr_fa = tmp_path / "dyn.fasta"
    idr_fa.write_text(">dyn\nYGGFLRRIRPKLK\n")
    spec_idr = build_mol1_job_spec(
        design="des_idr", state_name="", is_detarget=False, reference_cif=str(des1), binder_sequence_fallback="",
        target_entry={"name": "dyn", "target_path": str(idr_fa), "chains": "A", "weight": 1.0, "objective": "target"},
        settings={}, templates_dir=str(tmp_path / "tpl"),
    )
    assert spec_idr.template_arg == "" and spec_idr.target_template_source == "none"


def test_parse_summary_and_multitarget_aggregation():
    from bindcraft._mol1 import Mol1StateResult, aggregate_design_mol1_results, mol1_row_sort_key, parse_single_summary_confidences
    from bindcraft.campaign_output import on_target_mean
    from bindcraft.rank import detarget_target_names

    data = {
        "ptm": 0.91, "iptm": 0.94,
        "chain_pair_iptm": [[0.99, 0.98, 0.86, 0.25], [0.98, 0.99, 0.20, 0.15], [0.86, 0.20, 0.99, 0.97], [0.25, 0.15, 0.97, 0.99]],
        "chain_pair_max_contact": [[1.0, 0.99, 0.95, 0.0], [0.99, 1.0, 0.0, 0.0], [0.95, 0.0, 1.0, 0.99], [0.0, 0.0, 0.99, 1.0]],
        "chain_pair_pae_min": [[0.5, 1.2, 2.4, 14.0], [1.2, 0.5, 16.0, 18.0], [2.1, 15.0, 0.5, 1.1], [13.0, 17.0, 1.1, 0.5]],
        "chain_plddt": [92.0, 91.0, 88.0, 80.0], "mean_plddt": 89.5, "has_clash": False, "ranking_score": 0.93,
    }
    parsed = parse_single_summary_confidences(data, target_indices=(0, 1), binder_indices=(2, 3), binder_lengths=(120, 100))
    assert parsed["i_ptm"] == pytest.approx(0.86, abs=1e-6)
    assert parsed["i_pae_min"] == pytest.approx(2.1, abs=1e-6)
    assert parsed["binder_plddt"] == pytest.approx((88.0 * 120 + 80.0 * 100) / 220.0 / 100.0, abs=1e-6)

    assert on_target_mean({"targets": "hPDL1;hPD1", "target_weights": "1;-0.5", "Mol1_i_pTM": "0.84;"}, "Mol1_i_pTM") == pytest.approx(0.84)
    assert on_target_mean({"targets": "hPDL1;hPD1", "target_weights": "1;-0.5", "Mol1_i_pTM": ";0.25"}, "Mol1_i_pTM") is None
    assert on_target_mean({"targets": "hPDL1;mPDL1;hPD1", "target_weights": "1;1;-0.5", "Mol1_i_pTM": "0.82;;0.20"}, "Mol1_i_pTM") == pytest.approx(0.82)
    assert detarget_target_names({"targets": [{"name": "A", "weight": 1.0}, {"name": "B", "weight": -0.5}, {"name": "C", "objective": "detarget", "weight": 1.0}]}) == {"B", "C"}

    res_t1 = Mol1StateResult(design="d", state_name="T1", status="ok", job_digest="x", i_ptm=0.85, best_i_ptm=0.88, has_clash=0, pose_rmsd=3.1, ib_rmsd=1.4, epitope_rmsd=0.8, fnat=0.82, contact_precision=0.79, ref_contacts=44, pose_pass=1, samples_parsed=5)
    res_t2 = Mol1StateResult(design="d", state_name="T2", status="pose_mismatch", job_digest="y", i_ptm=0.81, best_i_ptm=0.84, has_clash=0, pose_rmsd=4.5, ib_rmsd=3.2, epitope_rmsd=1.1, fnat=0.40, contact_precision=0.35, ref_contacts=38, pose_pass=0, samples_parsed=5)
    cols = aggregate_design_mol1_results({"T1": res_t1, "T2": res_t2}, ordered_target_names=["T1", "T2", "DT"], detarget_names={"DT"})
    assert cols["Mol1_Status"] == "pose_mismatch" and cols["Mol1_iB_RMSD"] == "1.4;3.2;" and cols["Mol1_Fnat"] == "0.82;0.4;"

    rows = [
        {"design": "d_def", "Mol1_Status": "deferred", "Mol1_i_pTM": "", "i_pDAE": "0.99"},
        {"design": "d_mis", "Mol1_Status": "pose_mismatch", "Mol1_i_pTM": "0.95", "i_pDAE": "0.95"},
        {"design": "d_unv", "Mol1_Status": "unverified_pose", "Mol1_i_pTM": "0.92", "i_pDAE": "0.90"},
        {"design": "d_ok", "Mol1_Status": "ok", "Mol1_i_pTM": "0.70", "i_pDAE": "0.70"},
    ]
    assert [r["design"] for r in sorted(rows, key=lambda r: mol1_row_sort_key(r, on_target_mean_fn=on_target_mean))] == ["d_ok", "d_unv", "d_mis", "d_def"]


def test_target_aligned_binder_rmsd_and_large_homomer_symmetry(tmp_path):
    from bindcraft._mol1 import compute_target_aligned_binder_rmsd

    t_seq, b_seq = "ACDEFGHIKLMNPQRSTVWY", "GGGGAAAALLLLVVVV"
    t_coords, b_coords = make_helix_coords(len(t_seq), (0, 0, 0)), make_helix_coords(len(b_seq), (14, 3, 2))
    rot, shift = rotation_matrix_z(1.2), np.array([12.0, -7.5, 4.2])
    ref = write_synthetic_cif(tmp_path / "ref.cif", [("A", t_seq, t_coords), ("B", b_seq, b_coords)], bindcraft_meta={"target_chains": "A", "binder_chains": "B"})
    pred_ok = write_synthetic_cif(tmp_path / "ok.cif", [("A", t_seq, t_coords @ rot.T + shift), ("B", b_seq, b_coords @ rot.T + shift)])
    assert compute_target_aligned_binder_rmsd(str(ref), str(pred_ok), (0,), (1,)) < 1e-3
    pred_shift = write_synthetic_cif(tmp_path / "sh.cif", [("A", t_seq, t_coords @ rot.T + shift), ("B", b_seq, (b_coords + np.array([5.0, 0.0, 0.0])) @ rot.T + shift)])
    assert compute_target_aligned_binder_rmsd(str(ref), str(pred_shift), (0,), (1,)) == pytest.approx(5.0, abs=1e-2)
    pred_diff = write_synthetic_cif(tmp_path / "diff.cif", [("A", t_seq, t_coords), ("B", "GGGGAAAALLLLVVVA", b_coords)])
    assert compute_target_aligned_binder_rmsd(str(ref), str(pred_diff), (0,), (1,)) is None

    # 11-copy homomer symmetry runs via Hungarian assignment without 11! blow-up
    ref_t = [(chr(ord("A") + i), t_seq, make_helix_coords(len(t_seq), (i * 15.0, 0, 0))) for i in range(11)]
    ref_b = [(chr(ord("L") + i), b_seq, make_helix_coords(len(b_seq), (i * 15.0, 12, 0))) for i in range(11)]
    ref_hom = write_synthetic_cif(
        tmp_path / "hom11_ref.cif", ref_t + ref_b,
        bindcraft_meta={"target_chains": ",".join(c[0] for c in ref_t), "binder_chains": ",".join(c[0] for c in ref_b)},
    )
    pred_hom = write_synthetic_cif(tmp_path / "hom11_pred.cif", ref_t + list(reversed(ref_b)))
    t0 = time.monotonic()
    assert compute_target_aligned_binder_rmsd(str(ref_hom), str(pred_hom), tuple(range(11)), tuple(range(11, 22))) < 1e-3
    assert time.monotonic() - t0 < 2.0


def _write_mock_cf_af3(path: Path, counter_file: Path, behavior_file: Path) -> Path:
    script = f"""#!{sys.executable}
import json, shutil, sys
from pathlib import Path
args = sys.argv[1:]
if "--help" in args:
    print("mock cf-af3 --model=mol1")
    sys.exit(0)
out_cif = next(a.split("=", 1)[1] for a in args if a.startswith("--out="))
samples = int(next((a.split("=", 1)[1] for a in args if a.startswith("--samples=")), "1"))
with open({str(counter_file)!r}, "a") as cf:
    cf.write(json.dumps({{"out": out_cif, "args": args}}) + "\\n")
cfg = json.loads(Path({str(behavior_file)!r}).read_text()).get(Path(out_cif).stem, {{}})
if cfg.get("oom"):
    print("Error: fold does not fit on this card (out of memory)", file=sys.stderr)
    sys.exit(1)
shutil.copyfile(cfg["pred_cif"], out_cif)
base_stem = str(Path(out_cif).with_suffix(""))
iptms = cfg.get("sample_iptms", [0.80] * samples)
has_clash = bool(cfg.get("has_clash", False))
def _s(val, clash):
    return {{"ptm": 0.85, "iptm": val, "chain_pair_iptm": [[0.95, val], [val, 0.92]],
             "chain_pair_max_contact": [[1.0, 0.9], [0.9, 1.0]], "chain_pair_pae_min": [[0.5, 2.5], [2.2, 0.6]],
             "chain_plddt": [90.0, 86.0], "mean_plddt": 88.0, "has_clash": clash,
             "ranking_score": 0.8 * val + 0.2 * 0.85 - (100.0 if clash else 0.0)}}
Path(f"{{base_stem}}_summary_confidences.json").write_text(json.dumps(_s(max(iptms), has_clash)))
for k, v in enumerate(iptms):
    Path(f"{{base_stem}}_sample{{k}}_summary_confidences.json").write_text(json.dumps(_s(v, has_clash)))
"""
    path.write_text(script)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def test_end_to_end_mol1_ranking_cache_deferral_and_rescue(tmp_path):
    from bindcraft.campaign_output import rank_accepted_designs
    from bindcraft.mol1_rank import score_campaign_mol1

    proj = tmp_path / "campaign"
    ranked_dir, refold_dir = proj / "3_Ranked", proj / "2_Refolded" / "Complexes"
    ranked_dir.mkdir(parents=True)
    refold_dir.mkdir(parents=True)
    t_seq, b_seq = "ACDEFGHIKLMNPQRSTVWY", "GGGGAAAALLLLVVVV"
    t_coords, b_coords = make_helix_coords(len(t_seq), (0, 0, 0)), make_helix_coords(len(b_seq), (6.5, 0, 0))
    t_cif = write_synthetic_cif(tmp_path / "target.cif", [("A", t_seq, t_coords)])
    for dname in ("d_good", "d_mismatch", "d_clash", "d_defer"):
        write_synthetic_cif(ranked_dir / f"{dname}.cif", [("A", t_seq, t_coords), ("B", b_seq, b_coords)], bindcraft_meta={"target_chains": "A", "binder_chains": "B"})
    write_synthetic_cif(refold_dir / "cand_rescue.cif", [("A", t_seq, t_coords), ("B", b_seq, b_coords)], bindcraft_meta={"target_chains": "A", "binder_chains": "B"})
    pred_ok = write_synthetic_cif(tmp_path / "pred_ok.cif", [("A", t_seq, t_coords), ("B", b_seq, b_coords + np.array([0.8, 0.0, 0.0]))])
    pred_far = write_synthetic_cif(tmp_path / "pred_far.cif", [("A", t_seq, t_coords), ("B", b_seq, b_coords + np.array([0.0, 2.8, 0.0]))])
    (proj / "campaign_metadata.json").write_text(json.dumps({"settings": {"targets": [{"name": "T1", "target_path": str(t_cif), "chains": "A", "weight": 1.0}], "mol1": True}}))

    ranked_csv = ranked_dir / "!_Ranked.csv"
    with open(ranked_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["rank", "design", "Binder_Sequence", "i_pDAE", "i_pTM"])
        w.writeheader()
        w.writerows([
            {"rank": "1", "design": "d_mismatch", "Binder_Sequence": b_seq, "i_pDAE": "0.95", "i_pTM": "0.90"},
            {"rank": "2", "design": "d_clash", "Binder_Sequence": b_seq, "i_pDAE": "0.90", "i_pTM": "0.88"},
            {"rank": "3", "design": "d_defer", "Binder_Sequence": b_seq, "i_pDAE": "0.85", "i_pTM": "0.85"},
            {"rank": "4", "design": "d_good", "Binder_Sequence": b_seq, "i_pDAE": "0.80", "i_pTM": "0.82"},
        ])
    with open(proj / "2_Refolded" / "!_Refolded.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["design", "outcome", "failed_filters", "Binder_Sequence", "i_pDAE"])
        w.writeheader()
        w.writerow({"design": "cand_rescue", "outcome": "rejected", "failed_filters": "i_pTM", "Binder_Sequence": b_seq, "i_pDAE": "0.72"})

    counter_file, behavior_file = tmp_path / "calls.txt", tmp_path / "behavior.json"
    behaviors = {
        "d_good": {"pred_cif": str(pred_ok), "sample_iptms": [0.76, 0.78, 0.80, 0.82, 0.84]},
        "d_mismatch": {"pred_cif": str(pred_far), "sample_iptms": [0.95] * 5},
        "d_clash": {"pred_cif": str(pred_ok), "sample_iptms": [0.92] * 5, "has_clash": True},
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
    assert [r["design"] for r in ranked_rows] == ["d_good", "d_mismatch", "d_clash", "d_defer"]
    assert ranked_rows[3]["Mol1_i_pTM"] == ""
    assert len(counter_file.read_text().splitlines()) == 4

    behaviors["d_defer"] = {"pred_cif": str(pred_ok), "sample_iptms": [0.70] * 5}
    behavior_file.write_text(json.dumps(behaviors))
    _, ranked2, counts2 = score_campaign_mol1(str(proj), binary=str(mock_bin), samples=5, recycles=19, max_rmsd=10.0, use_msa=False, quiet=True)
    assert len(counter_file.read_text().splitlines()) == 5 and counts2["ok"] == 3
    assert [r["design"] for r in ranked2] == ["d_mismatch", "d_good", "d_defer", "d_clash"]

    rank_accepted_designs(str(proj))
    with open(ranked_csv, newline="") as fh:
        assert [r["design"] for r in csv.DictReader(fh)] == ["d_mismatch", "d_good", "d_defer", "d_clash"]

    before = ranked_csv.read_text()
    cand_out, cand_rows, cand_counts = score_campaign_mol1(str(proj), table="candidates", top_n=5, binary=str(mock_bin), samples=5, recycles=19, use_msa=False, quiet=True)
    assert cand_out == str(proj / "2_Refolded" / "ranked_by_Mol1_i_pTM.csv") and cand_counts["ok"] == 1
    assert cand_rows[0]["design"] == "cand_rescue" and ranked_csv.read_text() == before


def test_strict_sample_completeness_and_atomic_rescore_isolation(tmp_path):
    from bindcraft._mol1 import run_mol1_job
    from bindcraft._mol1_inputs import build_mol1_job_spec

    t_seq, b_seq = "ACDEFGHIKLMNPQRSTVWY", "GGGGAAAALLLLVVVV"
    t_coords, b_coords = make_helix_coords(len(t_seq), (0, 0, 0)), make_helix_coords(len(b_seq), (6.5, 0, 0))
    t_cif = write_synthetic_cif(tmp_path / "t.cif", [("A", t_seq, t_coords)])
    ref_cif = write_synthetic_cif(tmp_path / "ref.cif", [("A", t_seq, t_coords), ("B", b_seq, b_coords)], bindcraft_meta={"target_chains": "A", "binder_chains": "B"})
    pred_ok = write_synthetic_cif(tmp_path / "pred_ok.cif", [("A", t_seq, t_coords), ("B", b_seq, b_coords + np.array([0.5, 0.0, 0.0]))])
    mode_file, mock_bin = tmp_path / "mode.txt", tmp_path / "cf-af3-strict"
    mock_bin.write_text(f"""#!{sys.executable}
import json, shutil, sys
from pathlib import Path
args = sys.argv[1:]
if "--help" in args: sys.exit(0)
out_cif = next(a.split("=", 1)[1] for a in args if a.startswith("--out="))
stem = str(Path(out_cif).with_suffix(""))
mode = Path({str(mode_file)!r}).read_text().strip()
def _s(v, clash=True):
    d = {{"ptm": 0.85, "iptm": v, "chain_pair_iptm": [[0.95, v], [v, 0.92]], "chain_pair_max_contact": [[1.0, 0.9], [0.9, 1.0]], "chain_pair_pae_min": [[0.5, 2.0], [2.0, 0.5]], "chain_plddt": [90.0, 88.0], "ranking_score": v}}
    if clash: d["has_clash"] = False
    return d
if mode == "good":
    shutil.copyfile({str(pred_ok)!r}, out_cif)
    Path(f"{{stem}}_summary_confidences.json").write_text(json.dumps(_s(0.70)))
    Path(f"{{stem}}_sample0_summary_confidences.json").write_text(json.dumps(_s(0.70)))
    Path(f"{{stem}}_sample1_summary_confidences.json").write_text(json.dumps(_s(0.92)))
elif mode == "partial":
    shutil.copyfile({str(pred_ok)!r}, out_cif)
    Path(f"{{stem}}_summary_confidences.json").write_text(json.dumps(_s(0.80)))
    Path(f"{{stem}}_sample0_summary_confidences.json").write_text(json.dumps(_s(0.80)))
elif mode == "no_clash":
    shutil.copyfile({str(pred_ok)!r}, out_cif)
    for sfx in ("", "_sample0", "_sample1"):
        Path(f"{{stem}}{{sfx}}_summary_confidences.json").write_text(json.dumps(_s(0.80, False)))
elif mode == "corrupt":
    Path(out_cif).write_text("NOT A VALID CIF")
    for sfx in ("", "_sample0", "_sample1"):
        Path(f"{{stem}}{{sfx}}_summary_confidences.json").write_text(json.dumps(_s(0.80)))
""")
    mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IEXEC)
    spec = build_mol1_job_spec(
        design="strict_d", state_name="", is_detarget=False, reference_cif=str(ref_cif), binder_sequence_fallback="",
        target_entry={"name": "T1", "target_path": str(t_cif), "chains": "A", "weight": 1.0, "objective": "target"},
        settings={}, templates_dir=str(tmp_path / "tpl"), recycles=3, samples=2,
    )
    out_dir = str(tmp_path / "mol1_strict")
    mode_file.write_text("good")
    res_ok = run_mol1_job(spec, out_dir, binary=str(mock_bin), recycles=3, samples=2)
    assert res_ok.status == "ok" and res_ok.i_ptm == pytest.approx(0.81, abs=1e-6) and res_ok.best_i_ptm == pytest.approx(0.92, abs=1e-6)
    saved_bytes = Path(res_ok.prediction_cif).read_bytes()
    for bad_mode in ("partial", "no_clash", "corrupt"):
        mode_file.write_text(bad_mode)
        assert run_mol1_job(spec, out_dir, binary=str(mock_bin), recycles=3, samples=2, rescore=True).status == "failed"
        assert Path(res_ok.prediction_cif).read_bytes() == saved_bytes
        assert not list(Path(out_dir).glob(".tmp_*"))


# --- Interface Pose Gate geometry & modality tests ---

def _rodrigues(axis: np.ndarray, deg: float) -> np.ndarray:
    u = np.asarray(axis, dtype=np.float64)
    u = u / np.linalg.norm(u)
    rad = math.radians(deg)
    k = np.array([[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(rad) * k + (1.0 - math.cos(rad)) * (k @ k)


def _write_full_bb_cif(
    path: Path,
    chain_specs: list[tuple[str, str, np.ndarray]],
    *,
    bindcraft_meta: dict[str, str] | None = None,
    include_o: bool = True,
    include_cb: bool = True,
    include_hydrogens: bool = False,
    collinear_bb: bool = False,
    atom_rot: np.ndarray | None = None,
) -> Path:
    rows = []
    for ch, seq, ca_arr in chain_specs:
        for r_i, (aa, ca) in enumerate(zip(seq, ca_arr), start=1):
            rname = _ONE_TO_THREE[aa]
            ca = np.asarray(ca, dtype=np.float64)
            if collinear_bb:
                offs = [("N", "N", [-1.2, 0, 0]), ("CA", "C", [0, 0, 0]), ("C", "C", [1.2, 0, 0])]
                if include_o:
                    offs.append(("O", "O", [2.2, 0, 0]))
            else:
                offs = [("N", "N", [-1.2, 0.7, 0]), ("CA", "C", [0, 0, 0]), ("C", "C", [1.2, 0.6, 0.2])]
                if include_o:
                    offs.append(("O", "O", [1.8, 1.5, -0.3]))
                if include_cb and aa != "G":
                    offs.append(("CB", "C", [0, -1.3, 0.8]))
                if include_hydrogens:
                    offs.extend([("H", "H", [-1.5, 1.4, 0]), ("HA", "", [0, 0.3, -1.0]), ("1HB", "", [0.2, -1.8, 1.2]), ("D", "D", [-1.7, 1.2, 0.1])])
            for aname, elem, off in offs:
                off_arr = np.asarray(off, dtype=np.float64)
                rows.append((ch, rname, r_i, aname, elem, ca + ((off_arr @ atom_rot.T) if atom_rot is not None else off_arr)))
    arr = struc.AtomArray(len(rows))
    arr.coord = np.asarray([r[5] for r in rows], dtype=np.float32)
    arr.chain_id = np.asarray([r[0] for r in rows])
    arr.res_name = np.asarray([r[1] for r in rows])
    arr.res_id = np.asarray([r[2] for r in rows])
    arr.atom_name = np.asarray([r[3] for r in rows])
    arr.element = np.asarray([r[4] for r in rows])
    cif = pdbx.CIFFile()
    pdbx.set_structure(cif, arr, data_block="model")
    if bindcraft_meta:
        cif["model"]["bindcraft"] = pdbx.CIFCategory({k: str(v) for k, v in bindcraft_meta.items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    cif.write(str(path))
    return path


def _transform_cif_atoms(src: Path, dst: Path, fn) -> Path:
    arr = pdbx.get_structure(pdbx.CIFFile.read(str(src)).block, model=1, use_author_fields=True)
    coords = np.asarray(arr.coord, dtype=np.float64).copy()
    fn(arr, coords)
    arr.coord = coords.astype(np.float32)
    out = pdbx.CIFFile()
    pdbx.set_structure(out, arr, data_block="model")
    out.write(str(dst))
    return dst


def _make_vhh_like_complex():
    t_seq = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL"
    b_seq = "GGGGGG" + "ASTVWYDEF" + "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEF"
    t_coords = np.array([[-2.0 - 1.5 * ((i // 6) % 2) + 0.4 * math.sin(i % 6), (i % 6 - 2.5) * 3.2, (i // 6 - 2.0) * 3.2] for i in range(30)], dtype=np.float64)
    b_coords = np.zeros((60, 3), dtype=np.float64)
    for j in range(15):
        b_coords[j] = [2.2 + 0.5 * ((j // 5) % 2), (j % 5 - 2.0) * 3.1, (j // 5 - 1.0) * 3.1]
    for j in range(15, 60):
        k = j - 15
        strand, pos = k // 15, k % 15
        b_coords[j] = [12.0 + pos * 1.9, (strand - 1.0) * 4.5 + 0.8 * math.sin(pos), 3.0 * math.cos(pos * 0.6) + (strand - 1.0) * 2.0]
    return t_seq, t_coords, b_seq, b_coords, b_coords[:15].mean(axis=0), np.array([1.0, 0.0, 0.0])


def test_interface_pose_gate_geometry_and_hydrogens(tmp_path):
    from bindcraft._mol1 import classify_mol1_state, evaluate_mol1_pose
    from bindcraft._mol1_inputs import read_structure_chains

    ca = np.array([[0.0, 0.0, 0.0], [3.8, 0.5, 0.0], [7.6, 0.0, 0.5]])
    ch = read_structure_chains(str(_write_full_bb_cif(tmp_path / "h.cif", [("A", "GAV", ca)], include_hydrogens=True)))["A"]
    assert ch.sequence == "GAV" and len(ch.heavy_coords) == 14 and not ch.heavy_coords.flags.writeable

    t_seq, t_coords, b_seq, b_coords, pivot, normal = _make_vhh_like_complex()
    ref = _write_full_bb_cif(tmp_path / "ref.cif", [("A", t_seq, t_coords), ("B", b_seq, b_coords)], bindcraft_meta={"target_chains": "A", "binder_chains": "B"})

    rot_g = _rodrigues(np.array([1.0, 2.0, -1.0]), 73.0)
    pred_id = _transform_cif_atoms(ref, tmp_path / "id.cif", lambda _a, c: c.__setitem__(slice(None), c @ rot_g.T + np.array([15.0, -9.0, 22.0])))
    m_id = evaluate_mol1_pose(str(ref), str(pred_id), (0,), (1,))
    assert m_id.interface_supported and m_id.ib_rmsd == pytest.approx(0.0, abs=1e-4) and m_id.fnat == pytest.approx(1.0, abs=1e-6)
    assert classify_mol1_state(has_clash=0, max_rmsd=2.5, pose_metrics=m_id) == (1, "ok")
    assert classify_mol1_state(has_clash=1, max_rmsd=2.5, pose_gate=False, pose_metrics=m_id) == (1, "clash")

    # 3.0 A lateral slide -> reject
    pred_slide = _transform_cif_atoms(ref, tmp_path / "slide.cif", lambda a, c: c.__setitem__(a.chain_id == "B", c[a.chain_id == "B"] + np.array([0.0, 3.0, 0.0])))
    m_slide = evaluate_mol1_pose(str(ref), str(pred_slide), (0,), (1,))
    assert m_slide.ib_rmsd == pytest.approx(3.0, abs=1e-3)
    assert classify_mol1_state(has_clash=0, max_rmsd=2.5, pose_metrics=m_slide) == (0, "pose_mismatch")

    # 12 deg hinge tilt -> global L-RMSD > 3.5 A but interface gate passes
    r_hinge = _rodrigues(np.array([0.0, 0.0, 1.0]), 12.0)
    pred_hinge = _transform_cif_atoms(ref, tmp_path / "hinge.cif", lambda a, c: c.__setitem__(a.chain_id == "B", (c[a.chain_id == "B"] - pivot) @ r_hinge.T + pivot))
    m_h = evaluate_mol1_pose(str(ref), str(pred_hinge), (0,), (1,))
    assert m_h.pose_rmsd > 3.5 and m_h.ib_rmsd < 1.5 and classify_mol1_state(has_clash=0, max_rmsd=2.5, pose_metrics=m_h) == (1, "ok")

    # Framework-anchored CDR shift (global L-RMSD < 2.0 A, interface destroyed) -> reject
    pred_cdr = _transform_cif_atoms(ref, tmp_path / "cdr.cif", lambda a, c: c.__setitem__((a.chain_id == "B") & (a.res_id <= 15), c[(a.chain_id == "B") & (a.res_id <= 15)] + np.array([3.5, 0.0, 0.0])))
    m_cdr = evaluate_mol1_pose(str(ref), str(pred_cdr), (0,), (1,))
    assert m_cdr.pose_rmsd < 2.0 and m_cdr.ib_rmsd == pytest.approx(3.5, abs=1e-3) and classify_mol1_state(has_clash=0, max_rmsd=2.5, pose_metrics=m_cdr) == (0, "pose_mismatch")

    # 180 deg flip -> reject
    r_180 = _rodrigues(normal, 180.0)
    pred_180 = _transform_cif_atoms(ref, tmp_path / "flip.cif", lambda a, c: c.__setitem__(a.chain_id == "B", (c[a.chain_id == "B"] - pivot) @ r_180.T + pivot))
    assert classify_mol1_state(has_clash=0, max_rmsd=2.5, pose_metrics=evaluate_mol1_pose(str(ref), str(pred_180), (0,), (1,))) == (0, "pose_mismatch")


def test_minimum_support_collinear_degeneracy_and_modalities(tmp_path):
    from bindcraft._mol1 import classify_mol1_state, evaluate_mol1_pose

    t_seq, b_seq = "AAAAAAAAAA", "VVVVVVVVVV"
    t_line = np.stack([np.arange(10) * 3.8, np.zeros(10), np.zeros(10)], axis=-1)
    b_line = np.stack([np.arange(10) * 3.8, np.full(10, 3.5), np.zeros(10)], axis=-1)
    ref_col = _write_full_bb_cif(tmp_path / "col.cif", [("A", t_seq, t_line), ("B", b_seq, b_line)], bindcraft_meta={"target_chains": "A", "binder_chains": "B"}, collinear_bb=True)
    assert classify_mol1_state(has_clash=0, max_rmsd=2.5, pose_metrics=evaluate_mol1_pose(str(ref_col), str(ref_col), (0,), (1,))) == (None, "unverified_pose")

    corrupt = tmp_path / "corrupt.cif"
    corrupt.write_text("NOT A VALID CIF")
    m_corrupt = evaluate_mol1_pose(str(ref_col), str(corrupt), (0,), (1,))
    assert m_corrupt.structure_error and classify_mol1_state(has_clash=0, max_rmsd=2.5, pose_metrics=m_corrupt) == (None, "failed")

    # scFv multi-chain target + cyclic Gly-ring register shift
    t_a_c = np.stack([np.full(15, -2.0), (np.arange(15) % 5) * 3.2, (np.arange(15) // 5) * 3.2], axis=-1)
    t_b_c = t_a_c + np.array([0.0, 16.0, 0.0])
    vh_c = np.stack([np.full(16, 2.2), (np.arange(16) % 4) * 3.1 + 3.0, (np.arange(16) // 4) * 3.1], axis=-1)
    vl_c = vh_c + np.array([0.0, 11.5, 0.0])
    ref_scfv = _write_full_bb_cif(
        tmp_path / "scfv.cif",
        [("A", "ACDEFGHIKLMNPQR", t_a_c), ("B", "STVWYACDEFGHIKL", t_b_c), ("C", "GGGGAAAALLLLVVVV", vh_c), ("D", "SSSSPPPPTTTTYYYY", vl_c)],
        bindcraft_meta={"target_chains": "A,B", "binder_chains": "C,D"},
    )
    assert evaluate_mol1_pose(str(ref_scfv), str(ref_scfv), (0, 1), (2, 3)).ib_rmsd == pytest.approx(0.0, abs=1e-4)
    vl_shift = _transform_cif_atoms(ref_scfv, tmp_path / "vl.cif", lambda a, c: c.__setitem__(a.chain_id == "D", c[a.chain_id == "D"] + np.array([5.0, 0.0, 0.0])))
    assert classify_mol1_state(has_clash=0, max_rmsd=2.5, pose_metrics=evaluate_mol1_pose(str(ref_scfv), str(vl_shift), (0, 1), (2, 3))) == (0, "pose_mismatch")

    theta = np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False)
    pep_ring = np.stack([np.full(12, 2.3), 4.5 * np.cos(theta) + 6.0, 4.5 * np.sin(theta) + 3.0], axis=-1)
    ref_gly = _write_full_bb_cif(tmp_path / "gly.cif", [("A", "ACDEFGHIKLMNPQR", t_a_c), ("B", "G" * 12, pep_ring)], bindcraft_meta={"target_chains": "A", "binder_chains": "B"}, include_cb=False)
    pred_gly = _write_full_bb_cif(tmp_path / "gly_s.cif", [("A", "ACDEFGHIKLMNPQR", t_a_c), ("B", "G" * 12, np.roll(pep_ring, 2, axis=0))], include_cb=False)
    assert classify_mol1_state(has_clash=0, max_rmsd=2.5, pose_metrics=evaluate_mol1_pose(str(ref_gly), str(pred_gly), (0,), (1,))) == (0, "pose_mismatch")
    assert classify_mol1_state(has_clash=0, max_rmsd=2.5, has_target=False, has_reference_cif=True) == (None, "ok")


@pytest.mark.skipif(not (CD33_RESULTS_ROOT / "cd33_r69_soft_r69_full").is_dir(), reason="local CD33 results corpus not present")
def test_real_cd33_hinge_rescues_and_pose_mismatches():
    from bindcraft._mol1 import classify_mol1_state, evaluate_mol1_pose

    m_163 = evaluate_mol1_pose(
        str(CD33_RESULTS_ROOT / "elite_nearmisses/t163_c8_af2.cif"),
        str(CD33_RESULTS_ROOT / "elite_nearmisses/t163_c8_mol1.cif"),
        (0,), (1,),
    )
    assert m_163.ib_rmsd == pytest.approx(1.91, abs=0.02) and m_163.epitope_rmsd == pytest.approx(1.47, abs=0.02)
    assert classify_mol1_state(has_clash=0, max_rmsd=2.5, pose_metrics=m_163) == (1, "ok")

    m_219 = evaluate_mol1_pose(
        str(CD33_RESULTS_ROOT / "cd33_r69_vhh_flex05_cr02/cd33_r69_vhh_flex05_cr02_vhh_l127_6451b4794f4a1fec_seq0.cif"),
        str(CD33_RESULTS_ROOT / "cd33_r69_vhh_flex05_cr02/cd33_r69_vhh_flex05_cr02_vhh_l127_6451b4794f4a1fec_seq0.01c56e5d9a7a_6835_800457662.cif"),
        (0,), (1,),
    )
    assert classify_mol1_state(has_clash=0, max_rmsd=2.5, pose_metrics=m_219) == (0, "pose_mismatch")
