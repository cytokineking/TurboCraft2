# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
# Governed by the Ariax Bio Source-Available License 1.2 (see LICENSE).

"""Persistent CUDA cf-af2 validation for eligible post-design complexes.

Auto mode requires a CUDA backend, an executable and model-specific weights.
Set BC2_CUDA_CFAF2_VAL=0 to keep all validation on JAX, or 1 for diagnostics.

All unsupported or safety-sensitive cases (dropout, cyclic peptides, soft sequences,
multi-chain templated complexes when ``cf-af2`` lacks interchain template masking,
non-trivial ``interface_asym_id``, missing binary/weights, or server failure) fall back
cleanly to JAX.
"""
from __future__ import annotations

import atexit
from collections import OrderedDict
import concurrent.futures
import errno
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Sequence

import numpy as np

from bindcraft.protein import ATOM_INDEX, ATOM_NAMES, Protein, ResidueFlags, StructurePrediction

ENV_ENABLE = "BC2_CUDA_CFAF2_VAL"
ENV_BIN = "BC2_CFAF2_BIN"
ENV_WEIGHTS = "BC2_CFAF2_WEIGHTS"
ENV_PRECISION = "BC2_CUDA_CFAF2_PRECISION"
ENV_MIN_LEN = "BC2_CUDA_CFAF2_MIN_LEN"
ENV_MAX_RESIDENT = "BC2_CUDA_CFAF2_MAX_RESIDENT"
ENV_RAW_CONFIDENCES = "BC2_CUDA_CFAF2_RAW_CONFIDENCES"
ENV_ALLOW_MULTICHAIN_TEMPLATE = "BC2_CUDA_CFAF2_ALLOW_MULTICHAIN_TEMPLATE"
ENV_MASK_TEMPLATE_INTERCHAIN_FLAG = "BC2_CUDA_CFAF2_INTERCHAIN_MASK_FLAG"
ENV_PIPELINE_PARSE = "BC2_CUDA_CFAF2_PIPELINE"

DEFAULT_MIN_LEN = 129
DEFAULT_PRECISION = "bf16"
DEFAULT_MAX_RESIDENT = 2
_MIN_FREE_VRAM_GIB_FOR_SPAWN = 4.5
_MIN_FREE_VRAM_GIB_POST_VALIDATION = 2.5
_TRUE_VALUES = frozenset({"1", "true", "t", "yes", "y", "on"})
_FALSE_VALUES = frozenset({"0", "false", "f", "no", "n", "off"})
_MONOMER_CHAIN_GAP = 49
_SIDECHAIN_MASK = np.asarray([name not in ("N", "CA", "C", "CB", "O") for name in ATOM_NAMES], dtype=bool)
_FOLD_TIME_RE = re.compile(r"\((\d+)\s+passes,\s+([0-9.]+)\s+ms\)")
_WARNED_KEYS: set[str] = set()
_WARN_LOCK = threading.Lock()
_MASK_HASH_CACHE: dict[tuple[str, int, int, int], str] = {}
_MASK_HASH_LOCK = threading.Lock()


def _auto_mode() -> bool:
    return os.environ.get(ENV_ENABLE, "").strip().lower() in ("", "auto")


def _warn_once(key: str, msg: str, *, always: bool = False) -> None:
    if not always and _auto_mode():
        return
    with _WARN_LOCK:
        if key in _WARNED_KEYS:
            return
        _WARNED_KEYS.add(key)
    print(f"[cf-af2 validator] {msg}", flush=True)


def _env_truthy(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in _TRUE_VALUES:
        return True
    if raw in _FALSE_VALUES:
        return False
    return default


def cfaf2_enabled(model_name: str | None = None) -> bool:
    from bindcraft.af import accel
    if not accel.fast_kernels_enabled():
        return False
    if not _auto_mode():
        return _env_truthy(ENV_ENABLE)
    from bindcraft._engine import cuda as cuda_engine
    return (
        cuda_engine.is_cuda_backend()
        and find_cfaf2_binary() is not None
        and (model_name is None or find_cfaf2_weights(model_name) is not None)
    )


def cfaf2_pipeline_parse_enabled() -> bool:
    return _env_truthy(ENV_PIPELINE_PARSE, default=True)


def cfaf2_precision(raw: str | None = None) -> str:
    val = (os.environ.get(ENV_PRECISION, "") if raw is None else raw).strip().lower()
    if not val:
        return DEFAULT_PRECISION
    if val in ("bf16", "f32"):
        return val
    raise ValueError(f"Invalid {ENV_PRECISION}={val!r}. Expected 'bf16' or 'f32'.")


def cfaf2_precision_flags(precision: str | None = None) -> list[str]:
    return ["--no-fp8"] if cfaf2_precision(precision) == "bf16" else ["--f32"]


def cfaf2_min_len() -> int:
    raw = os.environ.get(ENV_MIN_LEN, "").strip()
    if not raw:
        return DEFAULT_MIN_LEN
    return max(1, int(raw))


def cfaf2_max_resident() -> int:
    raw = os.environ.get(ENV_MAX_RESIDENT, "").strip()
    if not raw:
        return DEFAULT_MAX_RESIDENT
    return max(0, int(raw))


def _trim_cuda_async_mempool() -> bool:
    try:
        from bindcraft import _gpu_memory
        return bool(_gpu_memory.trim_cuda_async_mempool(0))
    except Exception:
        return False


def _live_cuda_free_vram_gib() -> float | None:
    try:
        from bindcraft import _cuda_batched_val
        return _cuda_batched_val.live_cuda_free_vram_gib()
    except Exception:
        return None


def _is_cuda_oom_error(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "out of memory" in text or "out of device memory" in text


def cfaf2_use_raw_confidences() -> bool:
    return _env_truthy(ENV_RAW_CONFIDENCES, default=False)


def find_cfaf2_binary() -> str | None:
    explicit = os.environ.get(ENV_BIN, "").strip()
    if explicit:
        path = Path(explicit)
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
        return None
    local = Path(__file__).resolve().parents[1] / ".bindcraft-tools" / "cf-af2"
    if local.is_file() and os.access(local, os.X_OK):
        return str(local)
    return shutil.which("cf-af2")


_MODEL_NAME_TOKEN_RE = re.compile(r"^(?:af3am-)?(model_\d+_(?:ptm|multimer_v\d+))$")


def find_cfaf2_weights(model_name: str) -> Path | None:
    """Resolve the model-specific weights directory for ``model_name``.

    Refuses bare/unscoped directories and symlinks targeting a different AF2 model
    so multi-model ensembles can never silently alias two models onto one checkpoint.
    """
    explicit = os.environ.get(ENV_WEIGHTS, "").strip() or os.environ.get("LOCALFOLD_WEIGHTS_DIR", "").strip()
    expected_names = (f"af3am-{model_name}", model_name)
    candidates: list[Path] = []
    if explicit:
        root = Path(explicit)
        if root.name in expected_names:
            candidates.append(root)
        candidates.extend([root / f"af3am-{model_name}", root / model_name])
    else:
        for base in (
            Path.home() / ".cache" / "localfold",
            Path.home() / ".cache" / "colabfold-cuda",
            Path("/tmp/cf_af2_weights"),
        ):
            candidates.append(base / f"af3am-{model_name}")
    for cand in candidates:
        try:
            # A failed upstream fetch can leave only .fetch.lock and .source.
            if not cand.is_dir() or not any(
                p.is_file() and not p.name.startswith(".") and p.stat().st_size for p in cand.iterdir()
            ):
                continue
            resolved = cand.resolve()
        except OSError:
            continue
        m = _MODEL_NAME_TOKEN_RE.match(resolved.name)
        if m is not None and m.group(1) != model_name:
            _warn_once(
                f"weights_alias:{model_name}:{resolved.name}",
                f"refusing weights path {cand} -> {resolved} (targets {m.group(1)}, not {model_name})",
                always=True,
            )
            continue
        return cand
    return None


def _default_work_root() -> str | None:
    shm = Path("/dev/shm")
    if shm.is_dir() and os.access(shm, os.W_OK):
        return str(shm)
    return None


def _monomer_chain_break_indices_np(chain_lengths: tuple[int, ...], residue_index: np.ndarray) -> np.ndarray:
    """Match ``bindcraft.af2.monomer_chain_break_indices`` with ``MONOMER_CHAIN_GAP = 49``."""
    length = int(residue_index.shape[0])
    if length == 0:
        return np.zeros((0,), dtype=np.int32)
    steps = np.ones((length,), dtype=np.int32)
    steps[0] = 0
    if length > 1:
        steps[1:] = np.diff(residue_index.astype(np.int32, copy=False))
    offset = 0
    for ci, cl in enumerate(chain_lengths):
        if ci > 0 and cl > 0:
            steps[offset] = _MONOMER_CHAIN_GAP + 1
        offset += cl
    return np.cumsum(steps, dtype=np.int32)


def _residue_entity_ids_np(
    chain_names: tuple[str, ...],
    chain_lengths: tuple[int, ...],
    multi_chain_binders: tuple[tuple[str, ...], ...] = (),
) -> np.ndarray:
    shared_entity = {name: min(group) for group in multi_chain_binders for name in group}
    entity_names = sorted({shared_entity.get(name, name) for name in chain_names})
    return np.concatenate(
        [
            np.full((length,), entity_names.index(shared_entity.get(name, name)), dtype=np.int32)
            for name, length in zip(chain_names, chain_lengths)
        ],
        axis=0,
    )


def _interface_asym_ids_np(chain_names: tuple[str, ...], chain_lengths: tuple[int, ...]) -> np.ndarray:
    from bindcraft.protein import BINDER_CHAIN_PREFIX, is_binder_chain

    def _assembly(cname: str) -> str:
        return BINDER_CHAIN_PREFIX if is_binder_chain(cname) else cname

    assembly_names = sorted({_assembly(name) for name in chain_names})
    if len(assembly_names) < 2:
        return np.concatenate([np.full((cl,), i, dtype=np.int32) for i, cl in enumerate(chain_lengths)], axis=0)
    return np.concatenate(
        [np.full((cl,), assembly_names.index(_assembly(name)), dtype=np.int32) for name, cl in zip(chain_names, chain_lengths)],
        axis=0,
    )


def _is_hard_one_hot(seq: np.ndarray, tol: float = 1e-3) -> bool:
    if seq.ndim != 2 or seq.shape[1] != 20 or seq.shape[0] == 0:
        return False
    row_max = seq.max(axis=-1)
    row_sum = seq.sum(axis=-1)
    row_min = seq.min(axis=-1)
    return bool(
        np.all(np.abs(row_max - 1.0) <= tol)
        and np.all(np.abs(row_sum - 1.0) <= tol)
        and np.all(row_min >= -tol)
    )


def _sha256_file(path: Path) -> str:
    st = path.stat()
    cache_key = (str(path), st.st_ino, st.st_mtime_ns, st.st_size)
    if st.st_size > 1_048_576:
        with _MASK_HASH_LOCK:
            cached = _MASK_HASH_CACHE.get(cache_key)
        if cached is not None:
            return cached
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    digest = h.hexdigest()
    if st.st_size > 1_048_576:
        with _MASK_HASH_LOCK:
            _MASK_HASH_CACHE[cache_key] = digest
    return digest


def _binary_interchain_masked(binary: str | None) -> bool:
    """Verify the sidecar interchain-mask marker matches the resolved binary's SHA-256."""
    if not binary:
        return False
    bin_path = Path(binary)
    marker = bin_path.with_name("cf-af2.interchain_masked")
    if not marker.is_file():
        return False
    try:
        tokens = marker.read_text(encoding="utf-8").strip().split()
        if not tokens:
            return False
        expected_sha = tokens[0].lower()
        if len(expected_sha) != 64 or any(c not in "0123456789abcdef" for c in expected_sha):
            return False
        actual_sha = _sha256_file(bin_path.resolve())
    except OSError:
        return False
    return actual_sha == expected_sha


def _count_templated_chains(protein_complex: dict[str, Protein], chain_names: tuple[str, ...]) -> int:
    count = 0
    for name in chain_names:
        flags = np.asarray(protein_complex[name].flags, dtype=np.uint8)
        if np.any((flags & int(ResidueFlags.TEMPLATE)) != 0):
            count += 1
    return count


def can_route_complex_to_cfaf2(
    protein_complex: dict[str, Protein],
    model_name: str,
    *,
    num_recycle: int = 3,
    dropout: bool = False,
    target_flexibility: float = 0.0,
    large_complex_initialization: bool = False,
    softmax_weight: float = 1.0,
    one_hot_weight: float = 1.0,
    multi_chain_binders: tuple[tuple[str, ...], ...] = (),
    min_len: int | None = None,
    require_binary: bool = True,
) -> tuple[bool, str]:
    """Return ``(ok, reason)`` indicating exact BindCraft2 parity eligibility for ``cf-af2``."""
    del target_flexibility  # Supported natively in write_cfaf2_input().
    if not cfaf2_enabled():
        return False, "disabled"
    if dropout:
        return False, "dropout_enabled"
    if large_complex_initialization:
        return False, "large_complex_init"
    if softmax_weight != 1.0 or one_hot_weight != 1.0:
        return False, "soft_sequence_weights"
    if num_recycle < 0:
        return False, "invalid_num_recycle"

    chain_names = tuple(sorted(protein_complex))
    if len(chain_names) < 2:
        return False, "monomer_stays_on_jax"
    chain_lengths = tuple(len(protein_complex[name]) for name in chain_names)
    total_len = sum(chain_lengths)
    eff_min_len = cfaf2_min_len() if min_len is None else int(min_len)
    if total_len < eff_min_len:
        return False, f"len_{total_len}_below_{eff_min_len}"

    # Check interface_asym_id == asym_id so stock cf-af2's ipTM definition matches TC2 exactly.
    asym_id = np.concatenate([np.full((cl,), i, dtype=np.int32) for i, cl in enumerate(chain_lengths)], axis=0)
    interface_asym = _interface_asym_ids_np(chain_names, chain_lengths)
    if not np.array_equal(asym_id, interface_asym):
        return False, "interface_asym_id_mismatch"

    for name in chain_names:
        prot = protein_complex[name]
        flags = np.asarray(prot.flags, dtype=np.uint8)
        if np.any((flags & int(ResidueFlags.CYCLIC)) != 0):
            return False, "cyclic_residue"
        if np.any((flags & int(ResidueFlags.PADDING)) != 0):
            return False, "padded_input"
        seq = np.asarray(prot.sequence, dtype=np.float32)
        if not _is_hard_one_hot(seq):
            return False, "non_one_hot_sequence"

    # Safety gate: stock cf-af2 leaves mask_template_interchain OFF (templates.cuh:12).
    # When >=2 chains carry TEMPLATE flags (e.g. VHH/scFv framework + target), interchain
    # template distances would leak the docked pose unless cf-af2 enforces interchain masking.
    binary = find_cfaf2_binary()
    if _count_templated_chains(protein_complex, chain_names) >= 2:
        # Require a SHA-256 bound sidecar marker matching the resolved executable.
        masked = _binary_interchain_masked(binary)
        if not masked or not _env_truthy(ENV_ALLOW_MULTICHAIN_TEMPLATE, default=True):
            return False, "multichain_template_interchain_mask_unsupported"

    if require_binary and binary is None:
        return False, "binary_not_found"
    if require_binary and find_cfaf2_weights(model_name) is None:
        return False, f"weights_not_found:{model_name}"
    return True, "ok"


def build_cfaf2_features(
    protein_complex: dict[str, Protein],
    *,
    is_multimer: bool,
    target_flexibility: float = 0.0,
    multi_chain_binders: tuple[tuple[str, ...], ...] = (),
) -> tuple[dict[str, np.ndarray], int, dict[str, slice], tuple[str, ...], tuple[int, ...]]:
    """Construct exact BindCraft2-compatible feature arrays for ``cf-af2``."""
    chain_names = tuple(sorted(protein_complex))
    chain_lengths = tuple(len(protein_complex[c]) for c in chain_names)
    length = sum(chain_lengths)
    slices: dict[str, slice] = {}
    pos = 0
    for c, n in zip(chain_names, chain_lengths):
        slices[c] = slice(pos, pos + n)
        pos += n

    seq = np.concatenate([np.asarray(protein_complex[c].sequence, dtype=np.float32) for c in chain_names], axis=0)
    atoms = np.concatenate([np.asarray(protein_complex[c].atoms, dtype=np.float32) for c in chain_names], axis=0)
    atom_mask = np.concatenate([np.asarray(protein_complex[c].atom_mask, dtype=bool) for c in chain_names], axis=0)
    flags = np.concatenate([np.asarray(protein_complex[c].flags, dtype=np.uint8) for c in chain_names], axis=0)
    raw_ri = np.concatenate([np.asarray(protein_complex[c].residue_index, dtype=np.int32) for c in chain_names], axis=0)

    if is_multimer or len(chain_names) <= 1:
        ri = raw_ri.astype(np.int32, copy=True)
    else:
        ri = _monomer_chain_break_indices_np(chain_lengths, raw_ri)

    aatype = seq.argmax(axis=-1).astype(np.int32)
    seq_mask = np.ones((length,), dtype=np.float32)
    asym_id = np.concatenate([np.full((cl,), i, dtype=np.int32) for i, cl in enumerate(chain_lengths)], axis=0)
    entity_id = _residue_entity_ids_np(chain_names, chain_lengths, multi_chain_binders)
    sym_id = asym_id.copy()

    msa_feat = np.zeros((1, length, 49), dtype=np.float32)
    msa_feat[0, :, 0:20] = seq
    msa_feat[0, :, 25:45] = seq
    msa_mask = np.ones((1, length), dtype=np.float32)
    extra_msa = np.zeros((1, length), dtype=np.int32)
    extra_has_del = np.zeros((1, length), dtype=np.float32)
    extra_del_val = np.zeros((1, length), dtype=np.float32)
    extra_mask = np.zeros((1, length), dtype=np.float32)

    tmpl_res = (flags & int(ResidueFlags.TEMPLATE)) != 0
    if target_flexibility:
        is_design = (flags & int(ResidueFlags.DESIGN)) != 0
        # Match bindcraft.af2._pack_prediction_inputs -> alphafold_input_features -> target_template_features:
        # flexible_target_residues() runs on the adjusted residue_index (after MONOMER_CHAIN_GAP breaks).
        flex_mask = tmpl_res & (~is_design) & (
            np.floor((ri + 1) * float(target_flexibility)) > np.floor(ri * float(target_flexibility))
        )
    else:
        flex_mask = np.zeros_like(tmpl_res, dtype=bool)
    t_aatype = np.where(tmpl_res & (~flex_mask), aatype, 21).astype(np.int32)
    t_pos = np.where(tmpl_res[:, None, None], atoms, 0.0).astype(np.float32)
    t_mask = (atom_mask & tmpl_res[:, None] & (~(flex_mask[:, None] & _SIDECHAIN_MASK[None, :]))).astype(np.float32)

    feats = {
        "aatype": aatype,
        "residue_index": ri,
        "seq_mask": seq_mask,
        "asym_id": asym_id,
        "entity_id": entity_id,
        "sym_id": sym_id,
        "msa_feat": msa_feat,
        "msa_mask": msa_mask,
        "extra_msa": extra_msa,
        "extra_has_deletion": extra_has_del,
        "extra_deletion_value": extra_del_val,
        "extra_msa_mask": extra_mask,
        "t/aatype": t_aatype,
        "t/positions": t_pos,
        "t/mask": t_mask,
    }
    return feats, length, slices, chain_names, chain_lengths


def write_cfaf2_input(
    out_dir: Path,
    protein_complex: dict[str, Protein],
    *,
    is_multimer: bool,
    recycles: int = 3,
    target_flexibility: float = 0.0,
    multi_chain_binders: tuple[tuple[str, ...], ...] = (),
) -> tuple[int, dict[str, slice], tuple[str, ...], tuple[int, ...]]:
    """Serialize ``model.bin`` and ``model.idx`` matching BindCraft2 exact features & ``meta/passes = recycles + 1``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    feats, length, slices, chain_names, chain_lengths = build_cfaf2_features(
        protein_complex,
        is_multimer=is_multimer,
        target_flexibility=target_flexibility,
        multi_chain_binders=multi_chain_binders,
    )
    passes = int(recycles) + 1
    idx_lines: list[str] = []
    offset_elems = 0
    bin_path = out_dir / "model.bin"
    with open(bin_path, "wb") as bin_fh:
        def _put(kind: str, name: str, arr: np.ndarray) -> None:
            nonlocal offset_elems
            dtype = np.int32 if kind == "i" else np.float32
            flat = np.ascontiguousarray(arr.reshape(-1), dtype=dtype)
            flat.tofile(bin_fh)
            idx_lines.append(f"{kind} {name} {offset_elems} {flat.size}")
            offset_elems += flat.size

        _put("i", "aatype", feats["aatype"])
        _put("i", "residue_index", feats["residue_index"])
        _put("t", "seq_mask", feats["seq_mask"])
        _put("i", "asym_id", feats["asym_id"])
        _put("i", "entity_id", feats["entity_id"])
        _put("i", "sym_id", feats["sym_id"])
        for p in range(passes):
            _put("t", f"f{p}/msa_feat", feats["msa_feat"])
            _put("t", f"f{p}/msa_mask", feats["msa_mask"])
            _put("i", f"f{p}/extra_msa", feats["extra_msa"])
            _put("t", f"f{p}/extra_has_deletion", feats["extra_has_deletion"])
            _put("t", f"f{p}/extra_deletion_value", feats["extra_deletion_value"])
            _put("t", f"f{p}/extra_msa_mask", feats["extra_msa_mask"])
        _put("i", "t/aatype", feats["t/aatype"])
        _put("t", "t/positions", feats["t/positions"])
        _put("t", "t/mask", feats["t/mask"])

    idx_lines.extend([
        "m meta/templates 1",
        f"m meta/tokens {length}",
        "m meta/msa_rows 1",
        "m meta/extra_rows 1",
        f"m meta/passes {passes}",
    ])
    (out_dir / "model.idx").write_text("\n".join(idx_lines) + "\n", encoding="utf-8")
    return length, slices, chain_names, chain_lengths


def parse_cfaf2_pdb_atom37(pdb_path: Path, length: int) -> tuple[np.ndarray, np.ndarray]:
    """Parse ``cf-af2`` output PDB into ``(atoms[L, 37, 3], atom_mask[L, 37])``."""
    atoms = np.zeros((length, len(ATOM_NAMES), 3), dtype=np.float32)
    mask = np.zeros((length, len(ATOM_NAMES)), dtype=bool)
    cur_key: tuple[str, str] | None = None
    cur_idx = -1
    with open(pdb_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not (line.startswith("ATOM  ") or line.startswith("HETATM")):
                continue
            key = (line[21], line[22:27])
            if key != cur_key:
                cur_key = key
                cur_idx += 1
            if cur_idx >= length:
                continue
            slot = ATOM_INDEX.get(line[12:16].strip())
            if slot is None:
                continue
            atoms[cur_idx, slot, 0] = float(line[30:38])
            atoms[cur_idx, slot, 1] = float(line[38:46])
            atoms[cur_idx, slot, 2] = float(line[46:54])
            mask[cur_idx, slot] = True
    n_residues = cur_idx + 1
    if n_residues != length:
        raise ValueError(f"cf-af2 PDB residue count mismatch: expected {length}, got {n_residues}")
    if not np.all(mask.any(axis=-1)):
        raise ValueError("cf-af2 PDB has one or more residues with no valid atoms")
    if not np.all(np.isfinite(atoms[mask])):
        raise ValueError("cf-af2 PDB contains non-finite coordinates")
    return atoms, mask


def _parse_finite_scalar(val: Any, name: str, *, required: bool) -> float | None:
    if val is None:
        if required:
            raise ValueError(f"cf-af2 confidence metric {name!r} is missing or null")
        return None
    if isinstance(val, bool):
        raise ValueError(f"cf-af2 confidence metric {name!r} has invalid boolean value {val!r}")
    try:
        out = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"cf-af2 confidence metric {name!r} is not numeric: {val!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"cf-af2 confidence metric {name!r} is non-finite: {out!r}")
    return out


def parse_cfaf2_confidences(
    out_pdb: Path,
    length: int,
    *,
    raw_confidences: bool = False,
    atom_mask: np.ndarray | None = None,
    require_iptm: bool = False,
) -> tuple[np.ndarray, np.ndarray, float, float | None]:
    """Return ``(plddt[0..1], sym_pae[L,L], ptm, iptm)`` from ``cf-af2`` outputs."""
    stem = str(out_pdb)[:-4] if str(out_pdb).endswith((".pdb", ".cif")) else str(out_pdb)
    if raw_confidences:
        raw_path = Path(f"{stem}_raw_confidences.json")
        data = json.loads(raw_path.read_text(encoding="utf-8"))
        if "plddt" not in data or "pae" not in data or "ptm" not in data:
            raise ValueError("cf-af2 raw confidences JSON missing required keys (plddt/pae/ptm)")
        plddt = np.asarray(data["plddt"], dtype=np.float32) / np.float32(100.0)
        pae_raw = np.asarray(data["pae"], dtype=np.float32)
        ptm_val = _parse_finite_scalar(data.get("ptm"), "ptm", required=True)
        iptm = _parse_finite_scalar(data.get("iptm"), "iptm", required=require_iptm)
    else:
        conf_path = Path(f"{stem}_confidences.json")
        summ_path = Path(f"{stem}_summary_confidences.json")
        conf = json.loads(conf_path.read_text(encoding="utf-8"))
        summ = json.loads(summ_path.read_text(encoding="utf-8"))
        if "atom_plddts" not in conf or "pae" not in conf or "ptm" not in summ:
            raise ValueError("cf-af2 confidences JSON missing required keys (atom_plddts/pae/ptm)")
        # Collapse atom_plddts -> per-residue pLDDT (identical across atoms in each residue).
        if atom_mask is None:
            _atoms_tmp, atom_mask = parse_cfaf2_pdb_atom37(out_pdb, length)
        atom_counts = atom_mask.sum(axis=-1).astype(np.int32)
        atom_plddts = np.asarray(conf["atom_plddts"], dtype=np.float32)
        starts = np.cumsum(np.concatenate(([0], atom_counts[:-1])))
        if int(atom_counts.sum()) == len(atom_plddts):
            plddt = (atom_plddts[starts] / np.float32(100.0)).astype(np.float32)
        else:
            # Fallback to PDB B-factors if atom ordering differs.
            plddt = _parse_pdb_res_bfactor(out_pdb, length) / np.float32(100.0)
        pae_raw = np.asarray(conf["pae"], dtype=np.float32)
        ptm_val = _parse_finite_scalar(summ.get("ptm"), "ptm", required=True)
        iptm = _parse_finite_scalar(summ.get("iptm"), "iptm", required=require_iptm)
    if plddt.shape != (length,) or not np.all(np.isfinite(plddt)):
        raise ValueError(f"cf-af2 plddt invalid shape {plddt.shape} or non-finite values (expected ({length},))")
    if pae_raw.size != length * length:
        raise ValueError(f"cf-af2 pae invalid size {pae_raw.size} (expected {length * length})")
    pae_raw = pae_raw.reshape(length, length)
    if not np.all(np.isfinite(pae_raw)):
        raise ValueError("cf-af2 pae contains non-finite values")
    assert ptm_val is not None
    # Match bindcraft/af2.py:761 symmetrization.
    pae_sym = (0.5 * (pae_raw + pae_raw.T)).astype(np.float32)
    return plddt, pae_sym, ptm_val, iptm


def _parse_pdb_res_bfactor(pdb_path: Path, length: int) -> np.ndarray:
    vals = np.zeros((length,), dtype=np.float32)
    cur_key: tuple[str, str] | None = None
    cur_idx = -1
    with open(pdb_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not (line.startswith("ATOM  ") or line.startswith("HETATM")):
                continue
            key = (line[21], line[22:27])
            if key != cur_key:
                cur_key = key
                cur_idx += 1
                if cur_idx < length:
                    vals[cur_idx] = float(line[60:66])
    return vals


def _cleanup_job_artifacts(out_pdb: Path, input_dir: Path | None = None) -> None:
    stem = str(out_pdb)[:-4] if str(out_pdb).endswith((".pdb", ".cif")) else str(out_pdb)
    for suffix in (
        "",
        "_confidences.json",
        "_summary_confidences.json",
        "_raw_confidences.json",
        "_pae_logits.f32",
        "_distogram.npy",
    ):
        p = Path(f"{stem}{suffix}" if suffix else str(out_pdb))
        try:
            if p.exists():
                p.unlink()
        except OSError:
            pass
    if input_dir is not None:
        shutil.rmtree(input_dir, ignore_errors=True)


@functools.lru_cache(maxsize=1)
def _linux_setpriv_path() -> str | None:
    """Return ``setpriv`` path if Linux ``setpriv --pdeathsig TERM`` is usable, else ``None``.

    Using ``setpriv`` preserves Linux parent-death SIGTERM cleanup without passing
    ``preexec_fn`` to ``subprocess.Popen`` (which forces ``os.fork()`` inside a
    multithreaded JAX/CUDA process and risks deadlocks + Python 3.12 fork warnings).
    """
    if not sys.platform.startswith("linux"):
        return None
    setpriv = shutil.which("setpriv")
    if not setpriv:
        return None
    try:
        probe = subprocess.run(
            [setpriv, "--pdeathsig", "TERM", "--", sys.executable, "-c", ""],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
            check=False,
        )
        return setpriv if probe.returncode == 0 else None
    except OSError:
        return None


def _validate_executable_path(binary: str) -> str:
    """Verify ``binary`` exists and is executable before optional ``setpriv`` wrapping."""
    if os.sep in binary or (os.altsep and os.altsep in binary):
        if not os.path.exists(binary):
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), binary)
        if os.path.isdir(binary) or not os.access(binary, os.X_OK):
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), binary)
        return binary
    resolved = shutil.which(binary)
    if resolved is None:
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), binary)
    return resolved


class CfAf2Server:
    """Persistent warm ``cf-af2 --serve`` subprocess keeping AF2 parameters resident on GPU."""

    def __init__(
        self,
        model_name: str,
        *,
        binary: str,
        weights_dir: Path,
        precision_flags: list[str],
        work_root: Path | None = None,
        extra_flags: list[str] | None = None,
        startup_timeout_s: float = 30.0,
    ) -> None:
        self.model_name = model_name
        self.binary = binary
        self.weights_dir = weights_dir
        self.precision_flags = list(precision_flags)
        self.extra_flags = list(extra_flags or [])
        self._own_root = work_root is None
        self.proc: subprocess.Popen | None = None
        self.log_fh = None
        self.work_root = Path(
            tempfile.mkdtemp(prefix=f"tc2_cfaf2_{model_name}_", dir=_default_work_root())
        ) if work_root is None else Path(work_root)
        self.serve_dir = self.work_root / f"serve_{model_name}_{int(time.time() * 1e6)}"
        self.log_path = self.work_root / f"srv_{model_name}.log"
        self.seq = 0
        self.lock = threading.Lock()
        try:
            self.serve_dir.mkdir(parents=True, exist_ok=True)
            self.log_fh = open(self.log_path, "w", encoding="utf-8")
            exe = _validate_executable_path(self.binary)
            cmd = [
                exe,
                "-",
                f"--serve={self.serve_dir}",
                f"--weights={self.weights_dir}",
                *self.precision_flags,
                *self.extra_flags,
            ]
            setpriv = _linux_setpriv_path()
            if setpriv:
                cmd = [setpriv, "--pdeathsig", "TERM", "--", *cmd]
            self.proc = subprocess.Popen(
                cmd,
                stdout=self.log_fh,
                stderr=subprocess.STDOUT,
            )
            _install_sigterm_handler_once()
            del startup_timeout_s
            # Wait briefly to catch immediate startup failures (missing libs, bad weights, unsupported flags).
            time.sleep(0.25)
            if self.proc.poll() is not None:
                self.log_fh.flush()
                tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
                rc = self.proc.returncode
                raise RuntimeError(f"cf-af2 failed to start for {model_name} (rc={rc}):\n{tail}")
        except BaseException:
            self.close()
            raise

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def run_job(
        self,
        input_dir: Path,
        out_pdb: Path,
        *,
        recycles: int = 3,
        raw_confidences: bool = False,
        timeout_s: float = 180.0,
    ) -> tuple[float, float | None, str]:
        with self.lock:
            self.seq += 1
            jid = f"{self.seq:06d}"
            job_tmp = self.serve_dir / f"{jid}.job.tmp"
            job_file = self.serve_dir / f"{jid}.job"
            done_file = self.serve_dir / f"{jid}.done"
            log_file = self.serve_dir / f"{jid}.log"
            lines = [str(input_dir), f"--out={out_pdb}", f"--recycles={int(recycles)}"]
            if raw_confidences:
                lines.append("--raw-confidences")
            t0 = time.perf_counter()
            job_tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
            os.replace(job_tmp, job_file)
            deadline = time.perf_counter() + timeout_s
            while not done_file.exists():
                if getattr(_PIPELINE, "sigterm", None):
                    raise InterruptedError("cf-af2 pipeline stopping on SIGTERM")
                if self.proc.poll() is not None:
                    self.log_fh.flush()
                    tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
                    raise RuntimeError(f"cf-af2 server died during job {jid}:\n{tail}")
                if time.perf_counter() > deadline:
                    raise TimeoutError(f"cf-af2 job {jid} timed out after {timeout_s:.1f}s")
                time.sleep(0.0005)
            ipc_ms = (time.perf_counter() - t0) * 1000.0
            rc = int((done_file.read_text(encoding="utf-8").strip() or "1"))
            log_txt = log_file.read_text(encoding="utf-8", errors="replace") if log_file.exists() else ""
            for p in (job_file, done_file, log_file):
                try:
                    p.unlink()
                except OSError:
                    pass
            if rc != 0:
                raise RuntimeError(f"cf-af2 job {jid} failed (rc={rc}):\n{log_txt[-1200:]}")
            m = _FOLD_TIME_RE.search(log_txt)
            n_passes = int(m.group(1)) if m else None
            fold_ms = float(m.group(2)) if m else None
            expected_passes = int(recycles) + 1
            if n_passes is not None and n_passes != expected_passes:
                raise RuntimeError(
                    f"cf-af2 pass mismatch: expected {expected_passes} passes (recycles={recycles}), got {n_passes}:\n{log_txt}"
                )
            return ipc_ms, fold_ms, log_txt

    def terminate_fast(self) -> None:
        """Lock-free, signal-safe fast termination for SIGTERM shutdown paths."""
        proc = self.proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        try:
            shutil.rmtree(self.serve_dir, ignore_errors=True)
            if self._own_root:
                shutil.rmtree(self.work_root, ignore_errors=True)
        except Exception:
            pass

    def close(self) -> None:
        proc = self.proc
        try:
            if proc is not None and proc.poll() is None:
                self.seq += 1
                jid = f"{self.seq:06d}"
                qtmp = self.serve_dir / f"{jid}.job.tmp"
                qfile = self.serve_dir / f"{jid}.job"
                qtmp.write_text("quit\n", encoding="utf-8")
                os.replace(qtmp, qfile)
                proc.wait(timeout=8)
        except Exception:
            if proc is not None:
                try:
                    proc.kill()
                    proc.wait(timeout=3)
                except Exception:
                    pass
        finally:
            if self.log_fh is not None:
                try:
                    self.log_fh.close()
                except Exception:
                    pass
                self.log_fh = None
            shutil.rmtree(self.serve_dir, ignore_errors=True)
            if self._own_root:
                shutil.rmtree(self.work_root, ignore_errors=True)


class _CfAf2ServerPool:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._servers: OrderedDict[tuple[str, str, tuple[str, ...], tuple[str, ...], str], CfAf2Server] = OrderedDict()
        self._transient: set[CfAf2Server] = set()
        self._seen_weights_to_model: dict[str, str] = {}

    def get(
        self,
        model_name: str,
        *,
        binary: str,
        weights_dir: Path,
        precision_flags: list[str],
        extra_flags: list[str] | None = None,
    ) -> CfAf2Server:
        resolved_binary = str(Path(binary).resolve())
        resolved_weights = str(weights_dir.resolve())
        extra_tuple = tuple(extra_flags or ())
        key = (model_name, resolved_binary, tuple(precision_flags), extra_tuple, resolved_weights)
        with self._lock:
            # Guard against two distinct requested models aliasing onto identical resolved weights
            # (both live and after LRU eviction within a session).
            prior_model = self._seen_weights_to_model.get(resolved_weights)
            if prior_model is not None and prior_model != model_name:
                raise RuntimeError(
                    f"cf-af2 weights aliasing refused: {model_name!r} and {prior_model!r} "
                    f"both resolved to {resolved_weights}"
                )
            for (other_model, _bin, _pf, _ef, other_w), other_srv in list(self._servers.items()):
                if other_model != model_name and other_w == resolved_weights and other_srv.is_alive():
                    raise RuntimeError(
                        f"cf-af2 weights aliasing refused: {model_name!r} and {other_model!r} "
                        f"both resolved to {resolved_weights}"
                    )
            srv = self._servers.get(key)
            if srv is not None and srv.is_alive():
                self._servers.move_to_end(key)
                return srv
            if srv is not None:
                self._servers.pop(key, None)
                srv.close()
            max_res = cfaf2_max_resident()
            if max_res > 0:
                while len(self._servers) >= max_res:
                    _old_k, old_srv = self._servers.popitem(last=False)
                    old_srv.close()
            _trim_cuda_async_mempool()
            if not os.environ.get(ENV_MAX_RESIDENT, "").strip() and len(self._servers) >= 1:
                evicted = 0
                while self._servers:
                    free_gib = _live_cuda_free_vram_gib()
                    if free_gib is None or free_gib >= _MIN_FREE_VRAM_GIB_FOR_SPAWN:
                        break
                    _old_k, old_srv = self._servers.popitem(last=False)
                    old_srv.close()
                    evicted += 1
                if evicted > 0:
                    _trim_cuda_async_mempool()
            srv = CfAf2Server(
                model_name,
                binary=binary,
                weights_dir=weights_dir,
                precision_flags=precision_flags,
                extra_flags=extra_flags,
            )
            self._seen_weights_to_model[resolved_weights] = model_name
            if max_res > 0:
                self._servers[key] = srv
                self._servers.move_to_end(key)
            else:
                self._transient.add(srv)
            return srv

    def close_one(self, srv: CfAf2Server) -> None:
        with self._lock:
            if srv not in self._transient:
                return
        self._close_transient(srv)

    def drop(self, srv: CfAf2Server) -> None:
        with self._lock:
            self._transient.add(srv)
            for k, v in list(self._servers.items()):
                if v is srv:
                    self._servers.pop(k, None)
        self._close_transient(srv)

    def _close_transient(self, srv: CfAf2Server) -> None:
        # Keep the server visible to SIGTERM even during the graceful quit wait.
        try:
            srv.close()
        finally:
            with self._lock:
                self._transient.discard(srv)

    def resident_count(self) -> int:
        with self._lock:
            return len(self._servers) + len(self._transient)

    def shutdown_all(self) -> int:
        with self._lock:
            servers = [*self._servers.values(), *self._transient]
            self._servers.clear()
            self._transient.clear()
            self._seen_weights_to_model.clear()
        for srv in servers:
            srv.close()
        return len(servers)

    def terminate_all_signal_safe(self) -> None:
        # Lock-free snapshot avoids deadlocking if SIGTERM arrives while _lock is held.
        try:
            servers = [*self._servers.values(), *self._transient]
        except Exception:
            servers = []
        for srv in servers:
            srv.terminate_fast()
        # Brief wait + SIGKILL escalation for any stubborns ignoring SIGTERM.
        deadline = time.monotonic() + 0.5
        for srv in servers:
            proc = srv.proc
            if proc is None:
                continue
            rem = deadline - time.monotonic()
            if rem > 0:
                try:
                    proc.wait(timeout=rem)
                except Exception:
                    pass
            if proc.poll() is None:
                try:
                    proc.kill()
                except Exception:
                    pass


_POOL = _CfAf2ServerPool()
_PIPELINE = threading.local()
_SIGTERM_INSTALLED = False
_SIGTERM_LOCK = threading.Lock()
_PREV_SIGTERM_HANDLER: Any = None


def _sigterm_cleanup_handler(signum: int, frame: Any) -> None:
    # Never join a parser thread from the signal handler. Interrupt the job poll
    # and let the main thread drain its parser before deleting the server root.
    # A second SIGTERM still forces immediate termination.
    if hasattr(_PIPELINE, "sigterm") and _PIPELINE.sigterm is None:
        _PIPELINE.sigterm = (signum, frame)
        return
    _POOL.terminate_all_signal_safe()
    prev = _PREV_SIGTERM_HANDLER
    if callable(prev):
        prev(signum, frame)
    elif prev == signal.SIG_IGN:
        return
    else:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGTERM)


def _install_sigterm_handler_once() -> None:
    global _SIGTERM_INSTALLED, _PREV_SIGTERM_HANDLER
    if _SIGTERM_INSTALLED or threading.current_thread() is not threading.main_thread():
        return
    with _SIGTERM_LOCK:
        if _SIGTERM_INSTALLED:
            return
        _PREV_SIGTERM_HANDLER = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _sigterm_cleanup_handler)
        _SIGTERM_INSTALLED = True


atexit.register(_POOL.shutdown_all)


def shutdown_all_servers() -> int:
    """Terminate all resident ``cf-af2`` daemons and clean up temp serve directories."""
    return _POOL.shutdown_all()


def release_if_low_vram(min_free_gib: float = _MIN_FREE_VRAM_GIB_POST_VALIDATION) -> int:
    """Evict resident ``cf-af2`` servers after validation if free VRAM is below *min_free_gib*.

    Protects the subsequent JAX design step (e.g. ``_get_or_compute_static_embeds``)
    from ``RESOURCE_EXHAUSTED`` on tight 24-32 GB GPUs without disturbing warm
    multi-server residency on 48-96 GB GPUs or short-L runs.
    """
    if _POOL.resident_count() <= 0:
        return 0
    free_gib = _live_cuda_free_vram_gib()
    if free_gib is None or free_gib >= min_free_gib:
        return 0
    closed = _POOL.shutdown_all()
    if closed > 0:
        _trim_cuda_async_mempool()
    return closed


def _prediction_from_cfaf2_outputs(
    protein_complex: dict[str, Protein],
    chain_names: tuple[str, ...],
    slices: dict[str, slice],
    atoms_np: np.ndarray,
    mask_np: np.ndarray,
    plddt_np: np.ndarray,
    pae_sym_np: np.ndarray,
    ptm: float,
    iptm: float | None,
    *,
    fast_kernels: bool = True,
) -> StructurePrediction:
    del fast_kernels  # Always align onto target template frame matching JAX (af2.py:2390-2391).
    from bindcraft.af2 import align_prediction_to_target_template
    import jax.numpy as jnp

    ptm_f = _parse_finite_scalar(ptm, "ptm", required=True)
    assert ptm_f is not None
    iptm_f = _parse_finite_scalar(iptm, "iptm", required=(len(chain_names) >= 2))

    tmpl_atoms = np.concatenate([np.asarray(protein_complex[c].atoms, dtype=np.float32) for c in chain_names], axis=0)
    tmpl_mask = np.concatenate([np.asarray(protein_complex[c].atom_mask, dtype=bool) for c in chain_names], axis=0)
    tmpl_flags = np.concatenate([np.asarray(protein_complex[c].flags, dtype=np.uint8) for c in chain_names], axis=0)
    atoms_np = np.asarray(
        align_prediction_to_target_template(
            jnp.asarray(atoms_np),
            jnp.asarray(mask_np),
            jnp.asarray(tmpl_atoms),
            jnp.asarray(tmpl_mask),
            jnp.asarray(tmpl_flags),
        ),
        dtype=np.float32,
    )
    predicted_complex = {
        name: protein_complex[name].replace(
            atoms=np.asarray(atoms_np[slices[name]], dtype=np.float32),
            atom_mask=np.asarray(mask_np[slices[name]], dtype=bool),
        )
        for name in chain_names
    }
    metrics: dict[str, Any] = {
        "plddt": np.asarray(plddt_np, dtype=np.float32),
        "pae": np.asarray(pae_sym_np, dtype=np.float32),
        "ptm": np.float32(ptm_f),
    }
    if iptm_f is not None:
        metrics["iptm"] = np.float32(iptm_f)
    return StructurePrediction(protein_complex=predicted_complex, metrics=metrics)


def try_predict_complex_cfaf2(
    model: Any,
    protein_complex: dict[str, Protein],
    model_name: str,
    *,
    softmax_weight: float = 1.0,
    one_hot_weight: float = 1.0,
    dropout: bool | None = None,
    precision: str | None = None,
    raw_confidences: bool | None = None,
) -> StructurePrediction | None:
    """Attempt prediction via resident ``cf-af2``; return ``None`` to fall back cleanly to JAX."""
    if not bool(getattr(model, "fast_kernels", True)):
        return None
    eff_dropout = bool(getattr(model, "dropout", False)) if dropout is None else bool(dropout)
    ok, _reason = can_route_complex_to_cfaf2(
        protein_complex,
        model_name,
        num_recycle=int(getattr(model, "num_recycle", 3)),
        dropout=eff_dropout,
        target_flexibility=float(getattr(model, "target_flexibility", 0.0) or 0.0),
        large_complex_initialization=bool(getattr(model, "large_complex_initialization", False)),
        softmax_weight=softmax_weight,
        one_hot_weight=one_hot_weight,
        multi_chain_binders=tuple(getattr(model, "multi_chain_binders", ())),
    )
    if not ok:
        return None

    binary = find_cfaf2_binary()
    weights_dir = find_cfaf2_weights(model_name)
    if binary is None or weights_dir is None:
        return None

    extra_flags: list[str] = []
    mask_flag = os.environ.get(ENV_MASK_TEMPLATE_INTERCHAIN_FLAG, "").strip()
    if mask_flag:
        extra_flags.append(mask_flag)

    prec_flags = cfaf2_precision_flags(precision)
    use_raw = cfaf2_use_raw_confidences() if raw_confidences is None else bool(raw_confidences)
    recycles = int(getattr(model, "num_recycle", 3))
    is_multimer = "multimer" in model_name
    target_flex = float(getattr(model, "target_flexibility", 0.0) or 0.0)
    mcb = tuple(getattr(model, "multi_chain_binders", ()))
    fast_kernels = bool(getattr(model, "fast_kernels", True))

    _trim_cuda_async_mempool()
    for attempt in range(2):
        srv: CfAf2Server | None = None
        in_dir: Path | None = None
        out_pdb: Path | None = None
        try:
            srv = _POOL.get(
                model_name,
                binary=binary,
                weights_dir=weights_dir,
                precision_flags=prec_flags,
                extra_flags=extra_flags,
            )
            job_root = Path(tempfile.mkdtemp(prefix="tc2_cfjob_", dir=srv.work_root))
            in_dir = job_root / "in"
            out_pdb = job_root / "out.pdb"
            length, slices, chain_names, _chain_lengths = write_cfaf2_input(
                in_dir,
                protein_complex,
                is_multimer=is_multimer,
                recycles=recycles,
                target_flexibility=target_flex,
                multi_chain_binders=mcb,
            )
            srv.run_job(in_dir, out_pdb, recycles=recycles, raw_confidences=use_raw)
            atoms_np, mask_np = parse_cfaf2_pdb_atom37(out_pdb, length)
            plddt_np, pae_sym_np, ptm, iptm = parse_cfaf2_confidences(
                out_pdb, length, raw_confidences=use_raw, atom_mask=mask_np, require_iptm=True
            )
            return _prediction_from_cfaf2_outputs(
                protein_complex,
                chain_names,
                slices,
                atoms_np,
                mask_np,
                plddt_np,
                pae_sym_np,
                ptm,
                iptm,
                fast_kernels=fast_kernels,
            )
        except Exception as exc:
            if srv is not None:
                _POOL.drop(srv)
                srv = None
            if attempt == 0 and _is_cuda_oom_error(exc) and _POOL.resident_count() > 0:
                _POOL.shutdown_all()
                _trim_cuda_async_mempool()
                continue
            _warn_once(
                f"fallback:{model_name}:{type(exc).__name__}",
                f"falling back to JAX for {model_name}: {exc}",
                always=True,
            )
            return None
        finally:
            if out_pdb is not None:
                _cleanup_job_artifacts(out_pdb, in_dir)
                shutil.rmtree(out_pdb.parent, ignore_errors=True)
            if srv is not None:
                _POOL.close_one(srv)
    return None


def _parse_and_cleanup_job(
    out_pdb: Path,
    in_dir: Path,
    length: int,
    *,
    raw_confidences: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float | None]:
    try:
        atoms_np, mask_np = parse_cfaf2_pdb_atom37(out_pdb, length)
        plddt_np, pae_sym_np, ptm, iptm = parse_cfaf2_confidences(
            out_pdb, length, raw_confidences=raw_confidences, atom_mask=mask_np, require_iptm=True
        )
        return atoms_np, mask_np, plddt_np, pae_sym_np, ptm, iptm
    finally:
        _cleanup_job_artifacts(out_pdb, in_dir)
        shutil.rmtree(out_pdb.parent, ignore_errors=True)


def predict_complexes_cfaf2_pipelined(
    model: Any,
    protein_complexes: Sequence[dict[str, Protein]],
    model_name: str,
    *,
    softmax_weight: float = 1.0,
    one_hot_weight: float = 1.0,
    dropout: bool | None = None,
    precision: str | None = None,
    raw_confidences: bool | None = None,
    pipeline: bool | None = None,
) -> list[StructurePrediction | None]:
    """Run a sequence of complexes through resident ``cf-af2``, overlapping CPU parse of ``i-1`` with GPU fold of ``i``.

    Returns a list aligned to ``protein_complexes``; any ineligible or failed slot is ``None``
    so the caller can fall back to JAX cleanly in exact candidate order.
    """
    n_items = len(protein_complexes)
    if n_items == 0:
        return []
    if not bool(getattr(model, "fast_kernels", True)):
        return [None] * n_items
    if n_items == 1:
        return [
            try_predict_complex_cfaf2(
                model,
                protein_complexes[0],
                model_name,
                softmax_weight=softmax_weight,
                one_hot_weight=one_hot_weight,
                dropout=dropout,
                precision=precision,
                raw_confidences=raw_confidences,
            )
        ]

    eff_dropout = bool(getattr(model, "dropout", False)) if dropout is None else bool(dropout)
    num_recycle = int(getattr(model, "num_recycle", 3))
    target_flex = float(getattr(model, "target_flexibility", 0.0) or 0.0)
    large_init = bool(getattr(model, "large_complex_initialization", False))
    mcb = tuple(getattr(model, "multi_chain_binders", ()))
    fast_kernels = bool(getattr(model, "fast_kernels", True))
    is_multimer = "multimer" in model_name
    use_raw = cfaf2_use_raw_confidences() if raw_confidences is None else bool(raw_confidences)
    use_pipeline = cfaf2_pipeline_parse_enabled() if pipeline is None else bool(pipeline)

    results: list[StructurePrediction | None] = [None] * n_items
    eligible: list[int] = []
    for idx, comp in enumerate(protein_complexes):
        ok, _reason = can_route_complex_to_cfaf2(
            comp,
            model_name,
            num_recycle=num_recycle,
            dropout=eff_dropout,
            target_flexibility=target_flex,
            large_complex_initialization=large_init,
            softmax_weight=softmax_weight,
            one_hot_weight=one_hot_weight,
            multi_chain_binders=mcb,
        )
        if ok:
            eligible.append(idx)
    if not eligible:
        return results

    binary = find_cfaf2_binary()
    weights_dir = find_cfaf2_weights(model_name)
    if binary is None or weights_dir is None:
        return results

    extra_flags: list[str] = []
    mask_flag = os.environ.get(ENV_MASK_TEMPLATE_INTERCHAIN_FLAG, "").strip()
    if mask_flag:
        extra_flags.append(mask_flag)
    prec_flags = cfaf2_precision_flags(precision)

    srv: CfAf2Server | None = None
    pool: concurrent.futures.ThreadPoolExecutor | None = None
    pending: tuple[int, dict[str, Protein], tuple[str, ...], dict[str, slice], concurrent.futures.Future] | None = None
    server_failed = False

    def _drain_pending() -> None:
        nonlocal pending
        if pending is None:
            return
        p_idx, p_comp, p_chains, p_slices, fut = pending
        pending = None
        try:
            atoms_np, mask_np, plddt_np, pae_sym_np, ptm, iptm = fut.result()
            results[p_idx] = _prediction_from_cfaf2_outputs(
                p_comp,
                p_chains,
                p_slices,
                atoms_np,
                mask_np,
                plddt_np,
                pae_sym_np,
                ptm,
                iptm,
                fast_kernels=fast_kernels,
            )
        except Exception as exc:
            _warn_once(
                f"parse_fallback:{model_name}:{type(exc).__name__}",
                f"falling back to JAX after cf-af2 parse failure for {model_name}: {exc}",
                always=True,
            )

    _trim_cuda_async_mempool()
    _PIPELINE.sigterm = None
    oom_eviction_retried = False
    abort_batch = False
    try:
        if use_pipeline and len(eligible) >= 2:
            pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="cfaf2_parse")

        for idx in eligible:
            if _PIPELINE.sigterm or abort_batch:
                break
            comp = protein_complexes[idx]
            job_ready = False
            while True:
                if srv is None:
                    try:
                        srv = _POOL.get(
                            model_name,
                            binary=binary,
                            weights_dir=weights_dir,
                            precision_flags=prec_flags,
                            extra_flags=extra_flags,
                        )
                    except Exception as exc:
                        if _is_cuda_oom_error(exc):
                            _drain_pending()
                            if not oom_eviction_retried and _POOL.resident_count() > 0:
                                oom_eviction_retried = True
                                _POOL.shutdown_all()
                                _trim_cuda_async_mempool()
                                continue
                            _warn_once(
                                f"fallback:{model_name}:{type(exc).__name__}",
                                f"falling back to JAX for {model_name}: {exc}",
                                always=True,
                            )
                            abort_batch = True
                            break
                        raise
                job_root = Path(tempfile.mkdtemp(prefix="tc2_cfjob_", dir=srv.work_root))
                in_dir = job_root / "in"
                out_pdb = job_root / "out.pdb"
                try:
                    length, slices, chain_names, _chain_lengths = write_cfaf2_input(
                        in_dir,
                        comp,
                        is_multimer=is_multimer,
                        recycles=num_recycle,
                        target_flexibility=target_flex,
                        multi_chain_binders=mcb,
                    )
                except Exception as exc:
                    _cleanup_job_artifacts(out_pdb, in_dir)
                    shutil.rmtree(job_root, ignore_errors=True)
                    _warn_once(
                        f"ser_fallback:{model_name}:{type(exc).__name__}",
                        f"falling back to JAX after cf-af2 input write failure for {model_name}: {exc}",
                        always=True,
                    )
                    break

                try:
                    srv.run_job(in_dir, out_pdb, recycles=num_recycle, raw_confidences=use_raw)
                    job_ready = True
                    break
                except Exception as exc:
                    _cleanup_job_artifacts(out_pdb, in_dir)
                    shutil.rmtree(job_root, ignore_errors=True)
                    if _PIPELINE.sigterm:
                        abort_batch = True
                        break
                    # A transient server owns the preceding job's files too.
                    _drain_pending()
                    _POOL.drop(srv)
                    srv = None
                    if _is_cuda_oom_error(exc):
                        if not oom_eviction_retried and _POOL.resident_count() > 0:
                            oom_eviction_retried = True
                            _POOL.shutdown_all()
                            _trim_cuda_async_mempool()
                            continue
                        _warn_once(
                            f"fallback:{model_name}:{type(exc).__name__}",
                            f"falling back to JAX for {model_name}: {exc}",
                            always=True,
                        )
                        abort_batch = True
                        break
                    _warn_once(
                        f"fallback:{model_name}:{type(exc).__name__}",
                        f"falling back to JAX for {model_name}: {exc}",
                        always=True,
                    )
                    break
            if abort_batch:
                break
            if not job_ready:
                continue

            if pool is not None:
                # Drain i-1 only after i has finished folding so CPU parse overlaps GPU fold.
                _drain_pending()
                fut = pool.submit(
                    _parse_and_cleanup_job,
                    out_pdb,
                    in_dir,
                    length,
                    raw_confidences=use_raw,
                )
                pending = (idx, comp, chain_names, slices, fut)
            else:
                try:
                    atoms_np, mask_np, plddt_np, pae_sym_np, ptm, iptm = _parse_and_cleanup_job(
                        out_pdb,
                        in_dir,
                        length,
                        raw_confidences=use_raw,
                    )
                    results[idx] = _prediction_from_cfaf2_outputs(
                        comp,
                        chain_names,
                        slices,
                        atoms_np,
                        mask_np,
                        plddt_np,
                        pae_sym_np,
                        ptm,
                        iptm,
                        fast_kernels=fast_kernels,
                    )
                except Exception as exc:
                    _warn_once(
                        f"parse_fallback:{model_name}:{type(exc).__name__}",
                        f"falling back to JAX after cf-af2 parse failure for {model_name}: {exc}",
                        always=True,
                    )
    except Exception as exc:
        server_failed = True
        _warn_once(
            f"fallback:{model_name}:{type(exc).__name__}",
            f"falling back to JAX for {model_name}: {exc}",
            always=True,
        )
    finally:
        # Always finish reading in-flight artifacts before shutting down the executor or server work_root.
        try:
            _drain_pending()
            if pool is not None:
                pool.shutdown(wait=True)
        finally:
            sigterm = vars(_PIPELINE).pop("sigterm")
            if sigterm:
                _sigterm_cleanup_handler(*sigterm)
            if srv is not None:
                if server_failed or sigterm:
                    _POOL.drop(srv)
                else:
                    _POOL.close_one(srv)
    return results
