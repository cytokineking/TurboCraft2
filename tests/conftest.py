# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Shared lightweight helpers for the TurboCraft2 test suite (JAX-lazy at import time)."""
from __future__ import annotations

import importlib.util
import inspect
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest


HAS_ENGINE = importlib.util.find_spec("ariax_formers") is not None
requires_engine = pytest.mark.skipif(not HAS_ENGINE, reason="requires the optional AriaxFormers engine")


@pytest.fixture
def simulated_acceleration(monkeypatch):
    """Exercise application fast paths with synthetic devices and CPU arrays.

    Real CPU construction selects the reference runtime. Keep the application's
    own opt-outs and context manager active when simulating device eligibility.
    """
    from bindcraft.af import accel
    from bindcraft._engine import cuda

    if not HAS_ENGINE:
        # A simulated GPU cannot query device properties or load a native trunk.
        monkeypatch.setattr(cuda, "cuda_compute_capability", lambda: (0, 0))
        monkeypatch.setattr(cuda, "native_trunk_enabled", lambda: False)
        monkeypatch.setattr(cuda, "monomer_native_trunk_enabled", lambda: False)


@pytest.fixture
def tpu_model_bindings(monkeypatch):
    """Share simulated TPU probes with ariax_formers.tpu._accel_tpu."""
    from bindcraft._engine import tpu
    from ariax_formers.tpu import _accel_tpu

    # Resolve lazy attributes on tpu before patching _accel_tpu to avoid self-recursion.
    _ = tpu.effective_tpu_hbm_gib
    monkeypatch.setattr(_accel_tpu, "is_tpu_backend", lambda: tpu.is_tpu_backend())
    monkeypatch.setattr(_accel_tpu, "effective_tpu_hbm_gib", lambda: tpu.effective_tpu_hbm_gib())
    yield


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity in float64 with exact handling for near-zero vectors."""
    a64 = np.asarray(a, dtype=np.float64).ravel()
    b64 = np.asarray(b, dtype=np.float64).ravel()
    na = float(np.linalg.norm(a64))
    nb = float(np.linalg.norm(b64))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a64, b64) / (na * nb))


def make_protein(
    length: int = 8,
    *,
    flags: int = 0,
    seed: int = 0,
    seq_dtype: Any = np.float16,
    atom_dtype: Any = np.float16,
):
    """Build a compact synthetic Protein with finite backbone coordinates."""
    import jax.numpy as jnp
    from bindcraft.protein import ATOM_INDEX, Protein

    rng = np.random.default_rng(seed)
    atoms = np.zeros((length, len(ATOM_INDEX), 3), dtype=np.float32)
    mask = np.zeros((length, len(ATOM_INDEX)), dtype=bool)
    ca = np.stack([np.arange(length, dtype=np.float32) * 3.8, np.zeros(length), np.zeros(length)], axis=-1)
    for name, off in (("N", [-1.2, 0.0, 0.0]), ("CA", [0.0, 0.0, 0.0]), ("C", [1.2, 0.0, 0.0]), ("CB", [0.0, -1.5, 0.0])):
        atoms[:, ATOM_INDEX[name]] = ca + np.asarray(off, dtype=np.float32)
        mask[:, ATOM_INDEX[name]] = True
    seq_idx = rng.integers(0, 20, size=length)
    seq = np.eye(20, dtype=np.float32)[seq_idx]
    return Protein(
        sequence=jnp.asarray(seq, dtype=seq_dtype),
        atoms=jnp.asarray(atoms, dtype=atom_dtype),
        atom_mask=jnp.asarray(mask),
        flags=jnp.full((length,), flags, dtype=jnp.uint8),
        residue_index=jnp.arange(length, dtype=jnp.int32),
    )


def make_chain(
    length: int,
    origin: tuple[float, float, float],
    *,
    flags: int,
    aa_idx: int = 0,
    aa_pattern: list[int] | None = None,
    spacing: float = 3.8,
):
    """Build a synthetic Protein chain positioned at ``origin`` with N/CA/C/O/CB atoms."""
    import jax.numpy as jnp
    from bindcraft.protein import ATOM_INDEX, Protein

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
    if aa_pattern is not None:
        for i in range(length):
            seq[i, aa_pattern[i] % 20] = 1.0
    else:
        seq[:, aa_idx % 20] = 1.0
    return Protein(
        sequence=jnp.asarray(seq),
        atoms=jnp.asarray(atoms, dtype=jnp.float16),
        atom_mask=jnp.asarray(mask),
        flags=jnp.full((length,), flags, dtype=jnp.uint8),
        residue_index=jnp.arange(length, dtype=jnp.int32),
    )


def write_synthetic_cif(
    path: Path,
    chain_specs: list[tuple[str, str, np.ndarray]],
    *,
    bindcraft_meta: dict[str, str] | None = None,
) -> Path:
    """Write a minimal mmCIF with N/CA/C backbone atoms per ``(chain_id, seq, ca_coords)``."""
    import biotite.structure as struc
    from biotite.structure.io import pdbx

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


def make_helix_coords(length: int, origin: tuple[float, float, float]) -> np.ndarray:
    t = np.arange(length, dtype=np.float64)
    ox, oy, oz = origin
    return np.stack([ox + 2.3 * np.cos(t * 1.7), oy + 2.3 * np.sin(t * 1.7), oz + 1.5 * t], axis=-1)


def rotation_matrix_z(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def assert_zero_cross_lane_leakage(
    batched_grad_fn: Callable,
    inputs_batched: Any,
    *,
    batched_fwd_fn: Callable | None = None,
    lane_axis: int = 0,
    perturb_scale: float = 1.7,
    perm: tuple[int, ...] | None = None,
    atol_perm: float = 0.0,
) -> dict[str, float]:
    """Verify 3-part cross-lane isolation: perturbation, permutation, and lane-0 cotangent."""
    import jax
    import jax.numpy as jnp

    def _is_float(x: Any) -> bool:
        return hasattr(x, "dtype") and jnp.issubdtype(jnp.dtype(x.dtype), jnp.floating)

    def _is_batched(x: Any, n_lanes: int) -> bool:
        return hasattr(x, "shape") and hasattr(x, "ndim") and x.ndim > lane_axis and int(x.shape[lane_axis]) == n_lanes

    def _slice_lane(x: Any, lane_idx: int) -> np.ndarray:
        return np.take(np.asarray(x, dtype=np.float32), lane_idx, axis=lane_axis)

    def _max_diff(a: np.ndarray, b: np.ndarray) -> float:
        return 0.0 if (a.size == 0 and b.size == 0) else float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))

    def _permute_tree(tree: Any, perm_arr: np.ndarray, n_lanes: int) -> Any:
        return jax.tree_util.tree_map(
            lambda x: jnp.take(x, jnp.asarray(perm_arr, dtype=jnp.int32), axis=lane_axis) if _is_batched(x, n_lanes) else x,
            tree,
        )

    def _assert_finite(tree: Any, label: str) -> None:
        for idx, leaf in enumerate(jax.tree_util.tree_leaves(tree)):
            if _is_float(leaf):
                assert np.all(np.isfinite(np.asarray(leaf, dtype=np.float32))), f"{label}: non-finite leaf[{idx}]"

    def _make_lane0_ct(output_tree: Any, n_lanes: int) -> Any:
        counter = [0]

        def _leaf(x):
            if not _is_float(x):
                return jnp.zeros_like(x)
            if not _is_batched(x, n_lanes):
                raise ValueError(f"Expected batched floating leaf along axis {lane_axis} size {n_lanes}, got {x.shape}")
            seed = counter[0]
            counter[0] += 1
            vals = np.arange(x.size, dtype=np.float32).reshape(x.shape) * 0.013 + 0.37 + seed * 0.11
            ct_np = np.sin(vals) * 0.5 + np.sign(np.cos(vals)) * 0.25
            ct_np = np.where(np.abs(ct_np) < 0.1, 0.41, ct_np).astype(np.float32)
            sel = [slice(None)] * x.ndim
            for lane in range(n_lanes):
                if lane != 0:
                    sel[lane_axis] = lane
                    ct_np[tuple(sel)] = 0.0
            return jnp.asarray(ct_np, dtype=x.dtype)

        return jax.tree_util.tree_map(_leaf, output_tree)

    in_leaves = jax.tree_util.tree_leaves(inputs_batched)
    candidates = [int(x.shape[lane_axis]) for x in in_leaves if hasattr(x, "shape") and x.ndim > lane_axis]
    if not candidates:
        raise ValueError(f"No batched array leaves found for lane_axis={lane_axis}")
    n_lanes = max(candidates)
    if n_lanes < 2:
        raise ValueError(f"Need >=2 lanes along axis {lane_axis}, got {n_lanes}")
    perm_arr = np.asarray([1, 0, *range(2, n_lanes)] if perm is None else perm, dtype=np.int32)
    if sorted(perm_arr.tolist()) != list(range(n_lanes)):
        raise ValueError(f"Invalid permutation {perm_arr.tolist()} for n_lanes={n_lanes}")

    out_base, grad_base = batched_grad_fn(inputs_batched)
    _assert_finite(out_base, "base_out")
    _assert_finite(grad_base, "base_grad")

    def _perturb_lane1(x):
        if not (_is_float(x) and _is_batched(x, n_lanes)):
            return x
        arr = np.asarray(x, dtype=np.float32).copy()
        sel = [slice(None)] * arr.ndim
        sel[lane_axis] = 1
        delta = np.arange(arr[tuple(sel)].size, dtype=np.float32).reshape(arr[tuple(sel)].shape) % 17 + 1.0
        arr[tuple(sel)] = arr[tuple(sel)] * np.float32(perturb_scale) + delta * np.float32(0.125)
        return jnp.asarray(arr, dtype=x.dtype)

    out_pert, grad_pert = batched_grad_fn(jax.tree_util.tree_map(_perturb_lane1, inputs_batched))
    _assert_finite(out_pert, "pert_out")
    _assert_finite(grad_pert, "pert_grad")

    max_lane0_out_diff = max_lane0_grad_diff = 0.0
    for idx, (a, b) in enumerate(zip(jax.tree_util.tree_leaves(out_base), jax.tree_util.tree_leaves(out_pert))):
        if _is_float(a) and _is_batched(a, n_lanes):
            diff = _max_diff(_slice_lane(a, 0), _slice_lane(b, 0))
            max_lane0_out_diff = max(max_lane0_out_diff, diff)
            assert diff == 0.0, f"Part (a) lane-0 output leak in leaf[{idx}]: {diff!r}"
    for idx, (a, b) in enumerate(zip(jax.tree_util.tree_leaves(grad_base), jax.tree_util.tree_leaves(grad_pert))):
        if _is_float(a) and _is_batched(a, n_lanes):
            diff = _max_diff(_slice_lane(a, 0), _slice_lane(b, 0))
            max_lane0_grad_diff = max(max_lane0_grad_diff, diff)
            assert diff == 0.0, f"Part (a) lane-0 grad leak in leaf[{idx}]: {diff!r}"

    out_perm, grad_perm = batched_grad_fn(_permute_tree(inputs_batched, perm_arr, n_lanes))
    out_exp = _permute_tree(out_base, perm_arr, n_lanes)
    grad_exp = _permute_tree(grad_base, perm_arr, n_lanes)
    _assert_finite(out_perm, "perm_out")
    _assert_finite(grad_perm, "perm_grad")

    max_perm_out_diff = max_perm_grad_diff = 0.0
    for idx, (got, exp) in enumerate(zip(jax.tree_util.tree_leaves(out_perm), jax.tree_util.tree_leaves(out_exp))):
        if _is_float(got) and _is_batched(got, n_lanes):
            diff = _max_diff(np.asarray(got, dtype=np.float32), np.asarray(exp, dtype=np.float32))
            max_perm_out_diff = max(max_perm_out_diff, diff)
            assert diff <= atol_perm, f"Part (b) output perm mismatch leaf[{idx}]: {diff!r} > {atol_perm!r}"
    for idx, (got, exp) in enumerate(zip(jax.tree_util.tree_leaves(grad_perm), jax.tree_util.tree_leaves(grad_exp))):
        if _is_float(got) and _is_batched(got, n_lanes):
            diff = _max_diff(np.asarray(got, dtype=np.float32), np.asarray(exp, dtype=np.float32))
            max_perm_grad_diff = max(max_perm_grad_diff, diff)
            assert diff <= atol_perm, f"Part (b) grad perm mismatch leaf[{idx}]: {diff!r} > {atol_perm!r}"

    fwd_fn = batched_fwd_fn if batched_fwd_fn is not None else getattr(batched_grad_fn, "fwd_fn", None)
    if fwd_fn is not None:
        primal_out, vjp_fn = jax.vjp(fwd_fn, inputs_batched)
        _assert_finite(primal_out, "vjp_primal_out")
        grad_ct = vjp_fn(_make_lane0_ct(primal_out, n_lanes))[0]
    else:
        if len(inspect.signature(batched_grad_fn).parameters) < 2:
            raise ValueError("Part (c) requires batched_fwd_fn, batched_grad_fn.fwd_fn, or 2-arg batched_grad_fn")
        _, grad_ct = batched_grad_fn(inputs_batched, _make_lane0_ct(out_base, n_lanes))

    _assert_finite(grad_ct, "part_c_grad_ct")
    max_other_lane_ct = 0.0
    for idx, leaf in enumerate(jax.tree_util.tree_leaves(grad_ct)):
        if _is_float(leaf) and _is_batched(leaf, n_lanes):
            for lane in range(1, n_lanes):
                vals = _slice_lane(leaf, lane)
                leak = float(np.max(np.abs(vals))) if vals.size else 0.0
                max_other_lane_ct = max(max_other_lane_ct, leak)
                assert leak == 0.0, f"Part (c) cotangent leak into lane {lane} leaf[{idx}]: {leak!r}"

    return {
        "lane0_out_diff": max_lane0_out_diff,
        "lane0_grad_diff": max_lane0_grad_diff,
        "perm_out_diff": max_perm_out_diff,
        "perm_grad_diff": max_perm_grad_diff,
        "other_lane_ct": max_other_lane_ct,
    }
