#!/usr/bin/env python3
# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Standalone raw-FP32 -> host-FP64 covalent stereochemistry verifier for Metal AF2.

Captures `structure_module['final_atom_positions']` directly before `af2.py`
casts `predicted_atom_positions` to FP16, asserts its dtype is strictly
`float32`, converts immediately to host NumPy `float64`, and evaluates independent FP64
covalent stereochemistry (WITHOUT calling AF2's built-in violation scorer):
  - Backbone bond lengths: N-CA (~1.458 A), CA-C (~1.525 A), C-O (~1.229 A),
    intra-chain peptide C_i-N_{i+1} (~1.329 A)
  - Backbone bond angles: N-CA-C (~111.0 deg), CA_i-C_i-N_{i+1} (~116.2 deg),
    C_i-N_{i+1}-CA_{i+1} (~121.7 deg), CA-C-O (~120.8 deg)
  - Trans-peptide omega planarity (CA_i - C_i - N_{i+1} - CA_{i+1})
  - L-amino-acid CA chirality (non-Gly: (N - CA) x (C - CA) . (CB - CA) > 0)
  - Non-bonded steric clashes: backbone heavy < 2.0 A, all heavy < 2.0 A, CA-CA < 3.0 A

Supports single-arm checks or two-arm comparison (e.g., baseline vs candidate plugin via
`METALJAX_PLUGIN_PATH` or env overrides) with strict loaded-dylib SHA-256 verification and
`macos_pageouts_delta == 0` enforcement.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any

import numpy as np

from benchmarks.spec import MICRO_CASES
from benchmarks.suite import (
    _IMPORT_GUARD_PREAMBLE,
    _KERNEL_TELEMETRY_SNIPPET,
    _SYNC_TREE_SNIPPET,
    _extract_json_marker,
    _run_monitored_subprocess,
)
from benchmarks.telemetry import (
    collect_env_overrides,
    collect_host_telemetry,
    make_hermetic_env,
    sha256_file,
    verify_loaded_metal_plugin_sha256,
)

# Engh & Huber (1991/2001) standard ideal backbone geometry (Angstroms / degrees).
IDEAL_BONDS_A: dict[str, tuple[float, float]] = {
    "N_CA": (1.458, 0.05),
    "CA_C": (1.525, 0.05),
    "C_O": (1.229, 0.05),
    "C_N_peptide": (1.329, 0.08),
}
IDEAL_ANGLES_DEG: dict[str, tuple[float, float]] = {
    "N_CA_C": (111.0, 10.0),
    "CA_C_N": (116.2, 10.0),
    "C_N_CA": (121.7, 10.0),
    "CA_C_O": (120.8, 10.0),
}

# Atom37 indices matching bindcraft.af.alphafold.common.residue_constants.
IDX_N = 0
IDX_CA = 1
IDX_C = 2
IDX_CB = 3
IDX_O = 4
BACKBONE_IDXS = (IDX_N, IDX_CA, IDX_C, IDX_O)
GLY_AATYPE = 7
PRO_AATYPE = 14

_CASE_PRESETS: dict[str, tuple[str, int]] = {
    c.name: (c.target_preset, c.binder_len) for c in MICRO_CASES
}
_CASE_PRESETS.update({
    "gm7_200": ("hPDL1", 85),
    "gm7_300": ("hPDL1", 185),
    "gm7_400": ("hPDL1", 285),
    "gm7_500": ("hIL2R", 113),
    "gm7_600": ("hIL2R", 213),
    "gm7_700": ("hIL2R", 313),
    "gm7_800": ("hIL2R", 413),
})


def _angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Compute bond angle a-b-c in degrees using FP64 vectors."""
    v1 = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    v2 = np.asarray(c, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n1 = np.linalg.norm(v1, axis=-1)
    n2 = np.linalg.norm(v2, axis=-1)
    denom = np.maximum(n1 * n2, 1e-30)
    cos_t = np.clip(np.sum(v1 * v2, axis=-1) / denom, -1.0, 1.0)
    return np.degrees(np.arccos(cos_t))


def _dihedral_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Compute signed IUPAC dihedral angle a-b-c-d in degrees in (-180, 180] using FP64."""
    p0 = np.asarray(a, dtype=np.float64)
    p1 = np.asarray(b, dtype=np.float64)
    p2 = np.asarray(c, dtype=np.float64)
    p3 = np.asarray(d, dtype=np.float64)
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1_norm = np.linalg.norm(b1, axis=-1, keepdims=True)
    b1_u = b1 / np.maximum(b1_norm, 1e-30)
    v = b0 - np.sum(b0 * b1_u, axis=-1, keepdims=True) * b1_u
    w = b2 - np.sum(b2 * b1_u, axis=-1, keepdims=True) * b1_u
    x = np.sum(v * w, axis=-1)
    y = np.sum(np.cross(b1_u, v) * w, axis=-1)
    return np.degrees(np.arctan2(y, x))


def _dist_stats(vals: np.ndarray, ideal: float, tol: float) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return {
            "n": 0,
            "ideal": ideal,
            "tol": tol,
            "mean": None,
            "std": None,
            "median": None,
            "p95_abs_err": None,
            "max_abs_err": None,
            "violations": 0,
            "mean_within_tol": False,
        }
    abs_err = np.abs(arr - ideal)
    return {
        "n": int(arr.size),
        "ideal": ideal,
        "tol": tol,
        "mean": round(float(np.mean(arr)), 5),
        "std": round(float(np.std(arr)), 5),
        "median": round(float(np.median(arr)), 5),
        "p95_abs_err": round(float(np.percentile(abs_err, 95)), 5),
        "max_abs_err": round(float(np.max(abs_err)), 5),
        "violations": int(np.sum(abs_err > tol)),
        "mean_within_tol": bool(abs(float(np.mean(arr)) - ideal) <= tol),
    }


def evaluate_fp64_stereochemistry(
    positions_f64: np.ndarray,
    atom_mask: np.ndarray,
    aatype: np.ndarray,
    asym_id: np.ndarray,
    residue_index: np.ndarray,
    seq_mask: np.ndarray,
) -> dict[str, Any]:
    """Compute independent FP64 covalent stereochemistry directly from raw coordinates."""
    pos = np.asarray(positions_f64, dtype=np.float64)
    if pos.dtype != np.float64 or pos.ndim != 3 or pos.shape[1:] != (37, 3):
        raise ValueError(f"Expected float64 [N, 37, 3] positions, got {pos.dtype} {pos.shape}")
    amask = np.asarray(atom_mask, dtype=bool)
    aa = np.asarray(aatype, dtype=np.int32)
    asym = np.asarray(asym_id, dtype=np.int32)
    res_idx = np.asarray(residue_index, dtype=np.int32)
    smask = np.asarray(seq_mask, dtype=np.float64) > 0.5

    if not np.all(np.isfinite(pos[amask & smask[:, None]])):
        return {"ok": False, "reason": "nonfinite_coordinates"}

    # Intra-chain consecutive peptide bonds (i, i+1).
    n_res = pos.shape[0]
    idx_i = np.arange(max(0, n_res - 1))
    adj_same_chain = (
        smask[idx_i]
        & smask[idx_i + 1]
        & (asym[idx_i] == asym[idx_i + 1])
        & (res_idx[idx_i + 1] == res_idx[idx_i] + 1)
    )
    pi = idx_i[adj_same_chain]

    # 1) Backbone bond lengths
    m_n_ca = smask & amask[:, IDX_N] & amask[:, IDX_CA]
    m_ca_c = smask & amask[:, IDX_CA] & amask[:, IDX_C]
    m_c_o = smask & amask[:, IDX_C] & amask[:, IDX_O]
    m_pep = (
        amask[pi, IDX_C]
        & amask[pi + 1, IDX_N]
    )
    pi_pep = pi[m_pep]

    bonds = {
        "N_CA": _dist_stats(np.linalg.norm(pos[m_n_ca, IDX_CA] - pos[m_n_ca, IDX_N], axis=-1), *IDEAL_BONDS_A["N_CA"]),
        "CA_C": _dist_stats(np.linalg.norm(pos[m_ca_c, IDX_C] - pos[m_ca_c, IDX_CA], axis=-1), *IDEAL_BONDS_A["CA_C"]),
        "C_O": _dist_stats(np.linalg.norm(pos[m_c_o, IDX_O] - pos[m_c_o, IDX_C], axis=-1), *IDEAL_BONDS_A["C_O"]),
        "C_N_peptide": _dist_stats(
            np.linalg.norm(pos[pi_pep + 1, IDX_N] - pos[pi_pep, IDX_C], axis=-1), *IDEAL_BONDS_A["C_N_peptide"]
        ),
    }

    # 2) Backbone bond angles
    m_ncac = smask & amask[:, IDX_N] & amask[:, IDX_CA] & amask[:, IDX_C]
    m_caco = smask & amask[:, IDX_CA] & amask[:, IDX_C] & amask[:, IDX_O]
    pi_cacn = pi[amask[pi, IDX_CA] & amask[pi, IDX_C] & amask[pi + 1, IDX_N]]
    pi_cnca = pi[amask[pi, IDX_C] & amask[pi + 1, IDX_N] & amask[pi + 1, IDX_CA]]

    angles = {
        "N_CA_C": _dist_stats(_angle_deg(pos[m_ncac, IDX_N], pos[m_ncac, IDX_CA], pos[m_ncac, IDX_C]), *IDEAL_ANGLES_DEG["N_CA_C"]),
        "CA_C_N": _dist_stats(_angle_deg(pos[pi_cacn, IDX_CA], pos[pi_cacn, IDX_C], pos[pi_cacn + 1, IDX_N]), *IDEAL_ANGLES_DEG["CA_C_N"]),
        "C_N_CA": _dist_stats(_angle_deg(pos[pi_cnca, IDX_C], pos[pi_cnca + 1, IDX_N], pos[pi_cnca + 1, IDX_CA]), *IDEAL_ANGLES_DEG["C_N_CA"]),
        "CA_C_O": _dist_stats(_angle_deg(pos[m_caco, IDX_CA], pos[m_caco, IDX_C], pos[m_caco, IDX_O]), *IDEAL_ANGLES_DEG["CA_C_O"]),
    }

    # 3) Trans-peptide omega planarity: CA_i - C_i - N_{i+1} - CA_{i+1}
    pi_om = pi[
        amask[pi, IDX_CA] & amask[pi, IDX_C] & amask[pi + 1, IDX_N] & amask[pi + 1, IDX_CA]
    ]
    if pi_om.size > 0:
        omega = _dihedral_deg(
            pos[pi_om, IDX_CA], pos[pi_om, IDX_C], pos[pi_om + 1, IDX_N], pos[pi_om + 1, IDX_CA]
        )
        abs_omega = np.abs(omega)
        trans_mask = abs_omega >= 150.0
        cis_mask = abs_omega < 90.0
        twisted_mask = (~trans_mask) & (~cis_mask)
        next_is_pro = aa[pi_om + 1] == PRO_AATYPE
        trans_dev = np.minimum(np.abs(omega - 180.0), np.abs(omega + 180.0))
        omega_stats = {
            "n_bonds": int(omega.size),
            "trans_count": int(np.sum(trans_mask)),
            "trans_fraction": round(float(np.mean(trans_mask)), 5),
            "cis_count": int(np.sum(cis_mask)),
            "cis_pro_count": int(np.sum(cis_mask & next_is_pro)),
            "cis_nonpro_count": int(np.sum(cis_mask & (~next_is_pro))),
            "twisted_count": int(np.sum(twisted_mask)),
            "median_trans_dev_deg": round(float(np.median(trans_dev)), 4),
            "p95_trans_dev_deg": round(float(np.percentile(trans_dev, 95)), 4),
            "max_trans_dev_deg": round(float(np.max(trans_dev)), 4),
        }
    else:
        omega_stats = {"n_bonds": 0, "trans_fraction": None, "cis_nonpro_count": 0, "twisted_count": 0}

    # 4) L-amino-acid CA chirality (non-Gly): (N - CA) x (C - CA) . (CB - CA) > 0 (ideal L-Ala ~ +2.506 A^3)
    m_chiral = (
        smask
        & (aa != GLY_AATYPE)
        & amask[:, IDX_N]
        & amask[:, IDX_CA]
        & amask[:, IDX_C]
        & amask[:, IDX_CB]
    )
    if np.any(m_chiral):
        v_n = pos[m_chiral, IDX_N] - pos[m_chiral, IDX_CA]
        v_c = pos[m_chiral, IDX_C] - pos[m_chiral, IDX_CA]
        v_cb = pos[m_chiral, IDX_CB] - pos[m_chiral, IDX_CA]
        signed_vol = np.sum(np.cross(v_n, v_c) * v_cb, axis=-1)
        d_viol = int(np.sum(signed_vol <= 0.0))
        chiral_stats = {
            "n_non_gly": int(signed_vol.size),
            "l_count": int(np.sum(signed_vol > 0.0)),
            "d_violations": d_viol,
            "min_signed_vol_A3": round(float(np.min(signed_vol)), 5),
            "median_signed_vol_A3": round(float(np.median(signed_vol)), 5),
            "max_signed_vol_A3": round(float(np.max(signed_vol)), 5),
        }
    else:
        chiral_stats = {"n_non_gly": 0, "l_count": 0, "d_violations": 0}

    # 5) Steric clashes (non-bonded: different chain OR |res_idx_i - res_idx_j| >= 2 or |i - j| >= 2)
    valid_res = np.where(smask)[0]

    def _pair_clashes(atom_coords: np.ndarray, atom_res: np.ndarray, threshold_a: float) -> tuple[int, float | None]:
        if atom_coords.shape[0] < 2:
            return 0, None
        diff = atom_coords[:, None, :] - atom_coords[None, :, :]
        d2 = np.sum(diff * diff, axis=-1)
        tri = np.triu(np.ones((atom_coords.shape[0], atom_coords.shape[0]), dtype=bool), k=1)
        same_chain = asym[atom_res][:, None] == asym[atom_res][None, :]
        same_res = atom_res[:, None] == atom_res[None, :]
        res_i = atom_res[:, None]
        res_j = atom_res[None, :]
        ri_i = res_idx[atom_res][:, None]
        ri_j = res_idx[atom_res][None, :]
        # Exclude covalent neighbors ONLY when same chain, adjacent array index, AND consecutive residue_index.
        covalently_adj = same_chain & (
            ((res_i + 1 == res_j) & (ri_i + 1 == ri_j))
            | ((res_j + 1 == res_i) & (ri_j + 1 == ri_i))
        )
        sep_ok = (~same_res) & (~covalently_adj)
        valid_pairs = tri & sep_ok
        if not np.any(valid_pairs):
            return 0, None
        dists = np.sqrt(d2[valid_pairs])
        return int(np.sum(dists < threshold_a)), round(float(np.min(dists)), 5)

    # Backbone heavy (N, CA, C, O)
    bb_coords_list = []
    bb_res_list = []
    for r in valid_res:
        for aidx in BACKBONE_IDXS:
            if amask[r, aidx]:
                bb_coords_list.append(pos[r, aidx])
                bb_res_list.append(r)
    bb_coords = np.asarray(bb_coords_list, dtype=np.float64) if bb_coords_list else np.zeros((0, 3), dtype=np.float64)
    bb_res = np.asarray(bb_res_list, dtype=np.int32)
    bb_clashes, bb_min_d = _pair_clashes(bb_coords, bb_res, 2.0)

    # All present heavy atoms
    ha_r, ha_a = np.where(amask & smask[:, None])
    ha_coords = pos[ha_r, ha_a]
    ha_clashes, ha_min_d = _pair_clashes(ha_coords, ha_r.astype(np.int32), 2.0)

    # Non-adjacent CA atoms
    ca_r = valid_res[amask[valid_res, IDX_CA]]
    ca_coords = pos[ca_r, IDX_CA]
    ca_clashes, ca_min_d = _pair_clashes(ca_coords, ca_r.astype(np.int32), 3.0)

    clashes = {
        "backbone_lt_2A": bb_clashes,
        "min_nonbonded_backbone_A": bb_min_d,
        "heavy_lt_2A": ha_clashes,
        "min_nonbonded_heavy_A": ha_min_d,
        "ca_lt_3A": ca_clashes,
        "min_nonadj_ca_A": ca_min_d,
    }

    # Gate checks: require non-empty bond/angle/omega measurements, mean bonds/angles within
    # Engh-Huber sanity bounds, zero D-amino-acid inversions, zero non-adjacent CA clashes,
    # zero backbone < 2.0 A clashes, and >= 95% trans peptide omega.
    has_measurements = (
        all(b["n"] > 0 for b in bonds.values())
        and all(a["n"] > 0 for a in angles.values())
        and (omega_stats["n_bonds"] > 0)
    )
    bond_ok = all(b["n"] > 0 and bool(b.get("mean_within_tol", False)) for b in bonds.values())
    angle_ok = all(a["n"] > 0 and bool(a.get("mean_within_tol", False)) for a in angles.values())
    chirality_ok = chiral_stats["d_violations"] == 0
    omega_ok = (omega_stats["n_bonds"] > 0) and (omega_stats["trans_fraction"] >= 0.95)
    clash_ok = (bb_clashes == 0) and (ca_clashes == 0)
    passed = bool(has_measurements and bond_ok and angle_ok and chirality_ok and omega_ok and clash_ok)

    return {
        "ok": True,
        "passed": passed,
        "n_real_res": int(np.sum(smask)),
        "bonds_A": bonds,
        "angles_deg": angles,
        "omega": omega_stats,
        "chirality": chiral_stats,
        "clashes": clashes,
        "gates": {
            "has_measurements": has_measurements,
            "bonds_ok": bond_ok,
            "angles_ok": angle_ok,
            "chirality_ok": chirality_ok,
            "omega_ok": omega_ok,
            "clash_ok": clash_ok,
        },
    }


def _kabsch_rmsd_f64(a: np.ndarray, b: np.ndarray) -> float:
    """Compute optimal proper-rotation superposition RMSD between [M, 3] row-vector sets in FP64."""
    p = np.asarray(a, dtype=np.float64)
    q = np.asarray(b, dtype=np.float64)
    if p.shape != q.shape or p.shape[0] == 0:
        return float("nan")
    pc = p - np.mean(p, axis=0, keepdims=True)
    qc = q - np.mean(q, axis=0, keepdims=True)
    h = pc.T @ qc
    u, _s, vt = np.linalg.svd(h)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1.0
        r = u @ vt
    aligned = pc @ r
    diff = aligned - qc
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=-1))))


_STEREOCHEM_CHILD_SCRIPT = _IMPORT_GUARD_PREAMBLE + r"""
import json, os, sys, time
import jax
import jax.numpy as jnp
import numpy as np
""" + _SYNC_TREE_SNIPPET + _KERNEL_TELEMETRY_SNIPPET + r"""
cfg = json.loads(sys.argv[1])

from bindcraft import af2 as bc_af2
from bindcraft.af2 import AlphaFoldDesignModel
from bindcraft.protein_preparation import initialize_design_trajectory
from bindcraft.settings import build_design_settings, read_settings

settings_dict = {
    "target": cfg["target_preset"],
    "binder_lengths": [cfg["binder_len"], cfg["binder_len"]],
    "campaign_seed": 0,
    "autotune": False,
    "desperation": False,
}
tmp_json = os.path.join(cfg["scratch_dir"], "stereochem_settings.json")
with open(tmp_json, "w", encoding="utf-8") as fh:
    json.dump(settings_dict, fh)
resolved = read_settings(tmp_json)
design_settings = build_design_settings(resolved)
p_states, multi_chain_binders, _losses = initialize_design_trajectory(
    design_settings, jax.random.PRNGKey(int(cfg["seed"]))
)

model = AlphaFoldDesignModel(
    presets=(cfg["model_name"],),
    data_dir=cfg["params_dir"],
    num_recycle=int(cfg["num_recycle"]),
    dropout=bool(cfg["dropout"]),
    subbatch_size="auto",
    length_bucket_size=int(cfg["length_bucket_size"]),
    attention_backend="auto",
    use_cueq=False,
    use_remat=True,
    multi_chain_binders=multi_chain_binders,
    fast_kernels=bool(cfg["fast_kernels"]),
    is_validation=bool(cfg["is_validation"]),
)

# Verify loaded plugin SHA-256 BEFORE executing AF2 when METALJAX_PLUGIN_PATH is requested.
exp_plugin_path = cfg.get("expected_plugin_path")
exp_plugin_sha = cfg.get("expected_plugin_sha256")
if exp_plugin_path:
    ident = _backend_module("metal").metal_plugin_identity()
    loaded_sha = ident.get("sha256")
    if not loaded_sha or loaded_sha.lower() != str(exp_plugin_sha).lower():
        raise RuntimeError(
            f"Plugin SHA-256 mismatch inside stereochem child! "
            f"expected={exp_plugin_path} ({exp_plugin_sha}) got={ident.get('path')} ({loaded_sha})"
        )

# Prepare padded single-complex inputs mirroring AlphaFoldDesignModel._predict_complex / af2.py:2484.
comp = next(iter(p_states.values()))
chain_names = tuple(comp.keys())
real_total = sum(len(comp[nm]) for nm in chain_names)
bucket = max(1, int(model.length_bucket_size))
padded_len = ((real_total + bucket - 1) // bucket) * bucket
pad_extra = padded_len - real_total
if pad_extra > 0:
    # Pad first design chain (or last chain) to match af2.padded_prediction_complex.
    from bindcraft.protein import ResidueFlags
    comp = dict(comp)
    padded_one = False
    for nm in chain_names:
        if bool(jnp.any((comp[nm].flags & int(ResidueFlags.DESIGN)) != 0)) and not padded_one:
            comp[nm] = comp[nm].padded_to(len(comp[nm]) + pad_extra)
            padded_one = True
    if not padded_one:
        last_nm = chain_names[-1]
        comp[last_nm] = comp[last_nm].padded_to(len(comp[last_nm]) + pad_extra)

chain_lengths = tuple(len(comp[nm]) for nm in chain_names)
arrs = bc_af2.concatenate_chain_arrays(chain_names, comp, "sequence", "atoms", "atom_mask", "flags", "residue_index")
asym_id = bc_af2.residue_chain_ids(chain_lengths)
entity_id = bc_af2.residue_entity_ids(chain_names, chain_lengths, multi_chain_binders)
seq_mask = bc_af2.real_residue_weights(arrs["flags"])
model_family = model.model_families[cfg["model_name"]]
eff_subbatch = bc_af2.resolve_subbatch_size(
    padded_len, model.subbatch_size, fast_kernels=model.fast_kernels,
    attention_backend=model.attention_backend, is_inference=bool(cfg["is_validation"]),
)
alphafold_runner = model._alphafold_runner(model_family, eff_subbatch, model.attention_backend)
recycle_runner = (
    model._alphafold_runner(model_family, eff_subbatch, model.attention_backend, intermediate_recycle=True)
    if (model.fast_kernels and int(cfg["num_recycle"]) > 0)
    else None
)
model_params = model.model_parameters[cfg["model_name"]]
# Pack outside JIT and pass the slabs as dynamic inputs, as in _predict_complex.
trunk_slabs = None
if hasattr(model, "_get_or_compute_trunk_slabs"):
    trunk_slabs = model._get_or_compute_trunk_slabs(
        cfg["model_name"], is_validation=bool(cfg["is_validation"]),
        num_recycle=int(cfg["num_recycle"]), batched=False,
    )
call_key = jax.random.PRNGKey(int(cfg["seed"]))
dropout_arr = jnp.asarray(bool(cfg["dropout"]))
sw = jnp.asarray(1.0)
ohw = jnp.asarray(1.0 if cfg["is_validation"] else 0.0)
tmp = jnp.asarray(0.01 if cfg["is_validation"] else 1.0)
ls = jnp.asarray(2.0)

def _raw_fp32_forward(mp, key, sequence, atoms, atom_mask, residue_index, asym, entity, smask, flags, dr, trunk_slabs):
    seq_feat, seq_prof = bc_af2.prepare_design_sequence_features(
        sequence, flags, sw, ohw, tmp, ls, model.amino_acid_bias
    )
    model_inputs = bc_af2.alphafold_input_features(
        seq_feat, seq_prof, atoms, atom_mask, residue_index, asym, smask, flags, dr,
        model.cyclic_offset_mode, entity, model.target_flexibility, model.large_complex_initialization,
    )
    if trunk_slabs is not None:
        model_inputs = {**model_inputs, **trunk_slabs}
    outputs = bc_af2.recycled_alphafold_outputs(
        alphafold_runner, mp, key, model_inputs, int(cfg["num_recycle"]),
        recycle_runner=recycle_runner, scan_recycles=False,
    )
    # Capture RAW pre-cast final_atom_positions BEFORE af2.py:2484 / af2.py:3816 casts to float16!
    raw_pos = outputs["structure_module"]["final_atom_positions"]
    raw_mask = outputs["structure_module"]["final_atom_mask"]
    return raw_pos, raw_mask, model_inputs["aatype"]

t0 = time.perf_counter()
raw_pos, raw_mask, aatype = jax.jit(_raw_fp32_forward)(
    model_params, call_key, arrs["sequence"], arrs["atoms"], arrs["atom_mask"],
    arrs["residue_index"], asym_id, entity_id, seq_mask, arrs["flags"], dropout_arr, trunk_slabs,
)
sync_tree((raw_pos, raw_mask, aatype))
wall_s = time.perf_counter() - t0

raw_dtype = str(raw_pos.dtype)
if raw_dtype != "float32":
    raise RuntimeError(
        f"Expected raw pre-cast structure_module['final_atom_positions'] dtype float32, got {raw_dtype}"
    )

# Convert directly from FP32 -> host NumPy FP64 (zero intermediate FP16 cast!).
pos_f64 = np.asarray(raw_pos, dtype=np.float64)
pos_f16_roundtrip = np.asarray(raw_pos.astype(jnp.float16), dtype=np.float64)
amask_np = np.asarray(raw_mask > 0.5, dtype=bool)
smask_np = np.asarray(seq_mask > 0.5, dtype=bool)
valid_atoms = amask_np & smask_np[:, None]
fp32_vs_fp16_max_A = float(np.max(np.abs(pos_f64[valid_atoms] - pos_f16_roundtrip[valid_atoms]))) if np.any(valid_atoms) else 0.0

coords_npz = cfg["coords_npz"]
np.savez(
    coords_npz,
    positions_f64=pos_f64,
    atom_mask=amask_np,
    aatype=np.asarray(aatype, dtype=np.int32),
    asym_id=np.asarray(asym_id, dtype=np.int32),
    residue_index=np.asarray(arrs["residue_index"], dtype=np.int32),
    seq_mask=smask_np,
)

policy_attn = getattr(model, "last_attention_backend", getattr(model, "attention_backend", "unknown"))
exec_attn, tri_mul_mode, metal_kernels_active, dylib_sha256, caps = inspect_kernel_execution(model, policy_attn)
out = {
    "ok": True,
    "raw_positions_dtype": raw_dtype,
    "captured_before_fp16_cast": True,
    "fp32_vs_fp16_max_diff_A": round(fp32_vs_fp16_max_A, 6),
    "real_len": int(real_total),
    "padded_len": int(padded_len),
    "wall_s": round(wall_s, 4),
    "coords_npz": coords_npz,
    "executed_attention_backend": exec_attn,
    "tri_mul_mode": tri_mul_mode,
    "metal_kernels_active": metal_kernels_active,
    "metal_plugin_sha256": dylib_sha256,
    "metal_plugin_caps": caps,
    "metal_env_overrides": collect_child_metal_env(),
    "backend": jax.default_backend(),
}
print("TC2_BENCH_JSON:" + json.dumps(out), flush=True)
"""


def _parse_kv_env(raw: str) -> dict[str, str]:
    out: dict[str, str] = {}
    if not raw.strip():
        return out
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "=" not in tok:
            raise ValueError(f"Expected KEY=VAL in env spec, got {tok!r}")
        k, v = tok.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _run_stereochem_arm(
    *,
    label: str,
    py_bin: str,
    repo_dir: str,
    params_dir: str,
    work_root: str,
    target_preset: str,
    binder_len: int,
    model_name: str,
    num_recycle: int,
    dropout: bool,
    fast_kernels: bool,
    is_validation: bool,
    length_bucket_size: int,
    seed: int,
    extra_env: dict[str, str],
    timeout_s: float,
) -> tuple[dict[str, Any], dict[str, np.ndarray] | None]:
    iso_dir = tempfile.mkdtemp(prefix=f"sc_{label}_", dir=work_root)
    coords_npz = os.path.join(work_root, f"coords_{label}_{os.path.basename(iso_dir)}.npz")
    try:
        env_use = dict(extra_env)
        exp_plugin_path = env_use.get("METALJAX_PLUGIN_PATH")
        exp_plugin_sha = None
        if exp_plugin_path:
            exp_plugin_path = os.path.realpath(exp_plugin_path)
            if not os.path.isfile(exp_plugin_path):
                raise RuntimeError(f"METALJAX_PLUGIN_PATH does not exist: {exp_plugin_path!r}")
            exp_plugin_sha = sha256_file(exp_plugin_path)
            env_use["METALJAX_PLUGIN_PATH"] = exp_plugin_path

        env, _ = make_hermetic_env(
            repo_dir=repo_dir,
            params_dir=params_dir,
            isolation_root=iso_dir,
            extra_env=env_use,
        )
        cfg = {
            "target_preset": target_preset,
            "binder_len": int(binder_len),
            "model_name": model_name,
            "num_recycle": int(num_recycle),
            "dropout": bool(dropout),
            "fast_kernels": bool(fast_kernels),
            "is_validation": bool(is_validation),
            "length_bucket_size": int(length_bucket_size),
            "seed": int(seed),
            "params_dir": os.path.realpath(params_dir),
            "scratch_dir": iso_dir,
            "coords_npz": coords_npz,
            "expected_plugin_path": exp_plugin_path,
            "expected_plugin_sha256": exp_plugin_sha,
        }
        res = _run_monitored_subprocess(
            cmd=[py_bin, "-c", _STEREOCHEM_CHILD_SCRIPT, json.dumps(cfg)],
            cwd=repo_dir,
            env=env,
            timeout_s=timeout_s,
            gpu_index=0,
        )
        telem = res["gpu_telemetry"]
        parsed = _extract_json_marker(res["stdout"])
        if res["returncode"] != 0 or res["timed_out"] or parsed is None:
            return {
                "ok": False,
                "label": label,
                "returncode": res["returncode"],
                "timed_out": res["timed_out"],
                "macos_pageouts_delta": telem.get("macos_pageouts_delta"),
                "peak_phys_footprint_gib": telem.get("peak_phys_footprint_gib"),
                "metal_env_overrides": collect_env_overrides(env),
                "error_tail": res["stdout"][-1500:],
            }, None

        if exp_plugin_path:
            verify_loaded_metal_plugin_sha256(exp_plugin_path, parsed.get("metal_plugin_sha256"))

        with np.load(coords_npz, allow_pickle=False) as arc:
            arrays = {k: np.asarray(arc[k]) for k in arc.files}

        stereo = evaluate_fp64_stereochemistry(
            arrays["positions_f64"],
            arrays["atom_mask"],
            arrays["aatype"],
            arrays["asym_id"],
            arrays["residue_index"],
            arrays["seq_mask"],
        )
        po_delta = telem.get("macos_pageouts_delta")
        pageout_ok = True if sys.platform != "darwin" else (po_delta == 0)
        return {
            "ok": bool(stereo.get("ok")),
            "passed": bool(stereo.get("passed") and pageout_ok),
            "label": label,
            "raw_positions_dtype": parsed["raw_positions_dtype"],
            "captured_before_fp16_cast": parsed["captured_before_fp16_cast"],
            "fp32_vs_fp16_max_diff_A": parsed["fp32_vs_fp16_max_diff_A"],
            "real_len": parsed["real_len"],
            "padded_len": parsed["padded_len"],
            "wall_s": parsed["wall_s"],
            "peak_phys_footprint_gib": telem.get("peak_phys_footprint_gib"),
            "macos_pageouts_delta": po_delta,
            "pageout_gate_ok": pageout_ok,
            "metal_plugin_sha256": parsed.get("metal_plugin_sha256"),
            "metal_plugin_caps": parsed.get("metal_plugin_caps"),
            "metal_env_overrides": parsed.get("metal_env_overrides"),
            "executed_attention_backend": parsed.get("executed_attention_backend"),
            "tri_mul_mode": parsed.get("tri_mul_mode"),
            "stereochemistry": stereo,
        }, arrays
    finally:
        shutil.rmtree(iso_dir, ignore_errors=True)
        if os.path.exists(coords_npz):
            os.unlink(coords_npz)


def _compare_coords_fp64(base: dict[str, np.ndarray], cand: dict[str, np.ndarray]) -> dict[str, Any]:
    base_smask = np.asarray(base["seq_mask"], dtype=bool)
    cand_smask = np.asarray(cand["seq_mask"], dtype=bool)
    base_amask = np.asarray(base["atom_mask"], dtype=bool)
    cand_amask = np.asarray(cand["atom_mask"], dtype=bool)
    pa = np.asarray(base["positions_f64"], dtype=np.float64)
    pb = np.asarray(cand["positions_f64"], dtype=np.float64)
    shape_match = (
        base_smask.shape == cand_smask.shape
        and base_amask.shape == cand_amask.shape
        and pa.shape == pb.shape
    )
    if not shape_match:
        return {
            "n_ca": 0,
            "masks_match": False,
            "seq_mask_equal": False,
            "atom_mask_equal": False,
            "kabsch_ca_rmsd_A": None,
            "kabsch_ca_rmsd_A_exact": None,
            "unaligned_ca_rmsd_A": None,
            "unaligned_ca_rmsd_A_exact": None,
            "max_heavy_atom_diff_A": None,
            "max_heavy_atom_diff_A_exact": None,
        }
    seq_mask_equal = bool(np.array_equal(base_smask, cand_smask))
    atom_mask_equal = bool(
        np.array_equal(base_amask & base_smask[:, None], cand_amask & cand_smask[:, None])
    )
    masks_match = seq_mask_equal and atom_mask_equal
    smask = base_smask & cand_smask
    amask = base_amask & cand_amask & smask[:, None]
    ca_mask = smask & base_amask[:, IDX_CA] & cand_amask[:, IDX_CA]
    ca_rmsd = _kabsch_rmsd_f64(pa[ca_mask, IDX_CA], pb[ca_mask, IDX_CA])
    raw_ca_rmsd = float(np.sqrt(np.mean(np.sum((pa[ca_mask, IDX_CA] - pb[ca_mask, IDX_CA]) ** 2, axis=-1)))) if np.any(ca_mask) else float("nan")
    max_heavy = float(np.max(np.linalg.norm(pa[amask] - pb[amask], axis=-1))) if np.any(amask) else float("nan")
    return {
        "n_ca": int(np.sum(ca_mask)),
        "masks_match": masks_match,
        "seq_mask_equal": seq_mask_equal,
        "atom_mask_equal": atom_mask_equal,
        "kabsch_ca_rmsd_A": round(ca_rmsd, 6) if math.isfinite(ca_rmsd) else None,
        "kabsch_ca_rmsd_A_exact": float(ca_rmsd) if math.isfinite(ca_rmsd) else None,
        "unaligned_ca_rmsd_A": round(raw_ca_rmsd, 6) if math.isfinite(raw_ca_rmsd) else None,
        "unaligned_ca_rmsd_A_exact": float(raw_ca_rmsd) if math.isfinite(raw_ca_rmsd) else None,
        "max_heavy_atom_diff_A": round(max_heavy, 6) if math.isfinite(max_heavy) else None,
        "max_heavy_atom_diff_A_exact": float(max_heavy) if math.isfinite(max_heavy) else None,
    }


def _check_comparison_gate(
    comp: dict[str, Any] | None,
    max_kabsch_rmsd_a: float,
) -> dict[str, Any]:
    """Enforce exact FP64 Kabsch CA-RMSD threshold and residue/atom mask equality."""
    if not math.isfinite(max_kabsch_rmsd_a) or max_kabsch_rmsd_a < 0.0:
        raise ValueError(f"--max-kabsch-rmsd-a must be finite and >= 0, got {max_kabsch_rmsd_a!r}")
    if comp is None:
        return {"passed": False, "max_kabsch_rmsd_a": float(max_kabsch_rmsd_a), "reason": "missing_comparison"}
    if not comp.get("masks_match", False):
        return {
            "passed": False,
            "max_kabsch_rmsd_a": float(max_kabsch_rmsd_a),
            "reason": "mask_mismatch",
            "seq_mask_equal": bool(comp.get("seq_mask_equal", False)),
            "atom_mask_equal": bool(comp.get("atom_mask_equal", False)),
        }
    exact = comp.get("kabsch_ca_rmsd_A_exact")
    if exact is None or not math.isfinite(exact):
        return {"passed": False, "max_kabsch_rmsd_a": float(max_kabsch_rmsd_a), "reason": "nonfinite_kabsch_rmsd"}
    passed = float(exact) <= float(max_kabsch_rmsd_a)
    return {
        "passed": passed,
        "max_kabsch_rmsd_a": float(max_kabsch_rmsd_a),
        "kabsch_ca_rmsd_A_exact": float(exact),
        "reason": "ok" if passed else "exceeded_max_kabsch_rmsd_a",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default="small_179", help=f"Case name ({', '.join(sorted(_CASE_PRESETS))})")
    parser.add_argument("--repo-dir", default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--py-bin", default=sys.executable)
    parser.add_argument("--params-dir", default=os.environ.get("BINDCRAFT_AF2_PARAMS", ""))
    parser.add_argument("--model-name", default="model_1_multimer_v3")
    parser.add_argument("--num-recycle", type=int, default=1)
    parser.add_argument("--dropout", action="store_true")
    parser.add_argument("--mode", choices=("design", "val"), default="val")
    parser.add_argument("--length-bucket-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fast-kernels", default="true")
    parser.add_argument("--baseline-label", default="baseline")
    parser.add_argument("--baseline-env", default="", help="KEY=VAL,KEY2=VAL2 for baseline arm")
    parser.add_argument("--baseline-plugin", default="", help="Optional METALJAX_PLUGIN_PATH for baseline")
    parser.add_argument("--candidate-label", default="", help="If set (or candidate env/plugin set), run comparison")
    parser.add_argument("--candidate-env", default="", help="KEY=VAL,KEY2=VAL2 for candidate arm")
    parser.add_argument("--candidate-plugin", default="", help="Optional METALJAX_PLUGIN_PATH for candidate")
    parser.add_argument(
        "--max-kabsch-rmsd-a",
        type=float,
        default=None,
        help="Optional exact FP64 Kabsch CA-RMSD ceiling in Angstroms; fails non-zero if exceeded or masks disagree",
    )
    parser.add_argument("--timeout-s", type=float, default=600.0)
    parser.add_argument("--output-json", default="")
    args = parser.parse_args(argv)

    if args.case not in _CASE_PRESETS:
        raise SystemExit(f"Unknown --case {args.case!r}; choices: {sorted(_CASE_PRESETS)}")
    target_preset, binder_len = _CASE_PRESETS[args.case]
    params_dir = args.params_dir.strip()
    if not params_dir or not os.path.isdir(params_dir):
        print(f"ERROR: --params-dir (or BINDCRAFT_AF2_PARAMS) must point to AF2 weights; got {params_dir!r}", file=sys.stderr)
        return 2
    fast_kernels = args.fast_kernels.strip().lower() in ("1", "true", "yes", "on")

    base_env = _parse_kv_env(args.baseline_env)
    if args.baseline_plugin:
        base_env["METALJAX_PLUGIN_PATH"] = args.baseline_plugin
    run_cand = bool(args.candidate_label or args.candidate_env or args.candidate_plugin)
    cand_label = args.candidate_label or "candidate"
    cand_env = _parse_kv_env(args.candidate_env)
    if args.candidate_plugin:
        cand_env["METALJAX_PLUGIN_PATH"] = args.candidate_plugin

    repo_dir = os.path.realpath(args.repo_dir)
    py_bin = os.path.abspath(args.py_bin)
    host_telem = collect_host_telemetry(py_bin, repo_dir=repo_dir, params_dir=params_dir)

    work_root = tempfile.mkdtemp(prefix="tc2_stereochem_")
    try:
        base_res, base_arrs = _run_stereochem_arm(
            label=args.baseline_label,
            py_bin=py_bin,
            repo_dir=repo_dir,
            params_dir=params_dir,
            work_root=work_root,
            target_preset=target_preset,
            binder_len=binder_len,
            model_name=args.model_name,
            num_recycle=args.num_recycle,
            dropout=args.dropout,
            fast_kernels=fast_kernels,
            is_validation=(args.mode == "val"),
            length_bucket_size=args.length_bucket_size,
            seed=args.seed,
            extra_env=base_env,
            timeout_s=args.timeout_s,
        )
        out: dict[str, Any] = {
            "schema_version": "tc2_metal_stereochem_v1",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "case": args.case,
            "model_name": args.model_name,
            "num_recycle": args.num_recycle,
            "dropout": args.dropout,
            "host_telemetry": host_telem,
            "baseline": base_res,
        }
        overall_pass = bool(base_res.get("passed"))

        if run_cand:
            cand_res, cand_arrs = _run_stereochem_arm(
                label=cand_label,
                py_bin=py_bin,
                repo_dir=repo_dir,
                params_dir=params_dir,
                work_root=work_root,
                target_preset=target_preset,
                binder_len=binder_len,
                model_name=args.model_name,
                num_recycle=args.num_recycle,
                dropout=args.dropout,
                fast_kernels=fast_kernels,
                is_validation=(args.mode == "val"),
                length_bucket_size=args.length_bucket_size,
                seed=args.seed,
                extra_env=cand_env,
                timeout_s=args.timeout_s,
            )
            out["candidate"] = cand_res
            overall_pass = overall_pass and bool(cand_res.get("passed"))
            if base_arrs is not None and cand_arrs is not None:
                out["comparison"] = _compare_coords_fp64(base_arrs, cand_arrs)
            if args.max_kabsch_rmsd_a is not None:
                gate = _check_comparison_gate(out.get("comparison"), args.max_kabsch_rmsd_a)
                out["comparison_gate"] = gate
                overall_pass = overall_pass and bool(gate["passed"])

        out["passed"] = overall_pass
        if args.output_json:
            p = Path(args.output_json)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
            print(f"[SAVED] {p}", flush=True)

        def _print_arm(arm: dict[str, Any]) -> None:
            if not arm.get("ok"):
                print(f"[STEREOCHEM:{arm['label']}] FAIL error={arm.get('error_tail', '')[:300]}", flush=True)
                return
            st = arm["stereochemistry"]
            b = st["bonds_A"]
            a = st["angles_deg"]
            om = st["omega"]
            ch = st["chirality"]
            cl = st["clashes"]
            status = "PASS" if arm["passed"] else "FAIL"
            print(
                f"[STEREOCHEM:{arm['label']}] {status} dtype={arm['raw_positions_dtype']} "
                f"fp32_vs_fp16_max={arm['fp32_vs_fp16_max_diff_A']}A "
                f"len={arm['real_len']}(pad={arm['padded_len']}) "
                f"pageouts_d={arm['macos_pageouts_delta']} phys={arm['peak_phys_footprint_gib']}GiB\n"
                f"  bonds(mean A): N-CA={b['N_CA']['mean']} CA-C={b['CA_C']['mean']} C-O={b['C_O']['mean']} C-N={b['C_N_peptide']['mean']}\n"
                f"  angles(mean deg): N-CA-C={a['N_CA_C']['mean']} CA-C-N={a['CA_C_N']['mean']} C-N-CA={a['C_N_CA']['mean']} CA-C-O={a['CA_C_O']['mean']}\n"
                f"  omega: trans={om['trans_fraction']} cis_pro={om.get('cis_pro_count')} cis_nonpro={om.get('cis_nonpro_count')} med_dev={om.get('median_trans_dev_deg')}deg\n"
                f"  chirality: L={ch['l_count']}/{ch['n_non_gly']} D_viol={ch['d_violations']} min_vol={ch.get('min_signed_vol_A3')}A^3\n"
                f"  clashes: bb<2A={cl['backbone_lt_2A']} heavy<2A={cl['heavy_lt_2A']} ca<3A={cl['ca_lt_3A']} min_bb={cl['min_nonbonded_backbone_A']}A min_ca={cl['min_nonadj_ca_A']}A",
                flush=True,
            )

        _print_arm(base_res)
        if run_cand:
            _print_arm(out["candidate"])
            if "comparison" in out:
                print(f"[STEREOCHEM:DIFF] {out['comparison']}", flush=True)
        return 0 if overall_pass else 1
    finally:
        shutil.rmtree(work_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
