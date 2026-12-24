# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
# Governed by the Ariax Bio Source-Available License 1.0 (see LICENSE).

"""Native cf-af3 Mol-1 runner, multi-sample metric aggregation, and epitope-aligned interface pose gate."""
from __future__ import annotations

import ctypes
import fcntl
import glob
import importlib
import itertools
import json
import math
import os
import platform
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from bindcraft._gpu_env import (
    CUDA_DISABLED_TOKENS as _CUDA_DISABLED_TOKENS,
    query_nvidia_smi_rows as _query_nvidia_smi_rows,
    visible_cuda_device_tokens as _visible_cuda_device_tokens,
)
from bindcraft._mol1_inputs import (
    ChainStructure,
    Mol1JobSpec,
    build_cyclic_job_json,
    read_structure_chains,
    resolve_design_chain_roles,
    resolve_mol1_msa_server,
)

DEFAULT_MOL1_RECYCLES = 19
DEFAULT_MOL1_SAMPLES = 5
DEFAULT_MOL1_STEPS = 200
DEFAULT_MOL1_SEED = 101
DEFAULT_MOL1_MAX_RMSD = 2.5
INTERFACE_EPITOPE_CUTOFF = 10.0
INTERFACE_BINDER_CUTOFF = 8.0
INTERFACE_CONTACT_CUTOFF = 5.0
INTERFACE_MIN_FNAT = 0.5
INTERFACE_MAX_EPITOPE_RMSD = 2.5
MIN_INTERFACE_REF_CONTACTS = 6
MIN_INTERFACE_CONTACT_RESIDUES = 3
MIN_EPITOPE_BACKBONE_ATOMS = 9
MIN_BINDER_INTERFACE_BACKBONE_ATOMS = 9
MAX_CONTACTING_SYMMETRY_ASSIGNMENTS = 64
DEFAULT_MOL1_TIMEOUT_SECONDS = 900
DEFAULT_INLINE_MIN_CUDA_FREE_GIB = 8.5
DEFAULT_INLINE_MIN_CUDA_FREE_MSA_GIB = 17.5
DEFAULT_INLINE_MIN_METAL_TOTAL_GIB = 64.0
DEFAULT_INLINE_MIN_METAL_FREE_GIB = 9.0
DEFAULT_INLINE_MIN_METAL_FREE_MSA_GIB = 18.0
_MACOS_RUSAGE_INFO_V4 = 4
MAX_SYMMETRY_PERMUTATIONS = 24

_REPO_ROOT = Path(__file__).resolve().parent.parent

_MEMORY_REFUSAL_MARKERS = (
    "out of memory",
    "does not fit",
    "would not fit",
    "not fit on",
    "too large for",
    "exceeds memory",
    "exceeds available memory",
    "exceeds device memory",
    "exceeds vram",
    "insufficient memory",
    "cudaerrormemoryallocation",
    "recommendedmaxworkingsetsize",
    "cannot allocate",
    "memory budget",
)
_OOM_WORD_RE = re.compile(r"\boom\b")
_VERIFIED_MOL1_BINARIES: set[tuple[str, int, int]] = set()
_VERIFIED_MOL1_BINARIES_LOCK = threading.Lock()

_TERMINAL_CACHEABLE_STATUSES = frozenset(("ok", "unverified_pose", "pose_mismatch", "clash"))


@dataclass(frozen=True)
class Mol1Config:
    recycles: int = DEFAULT_MOL1_RECYCLES
    samples: int = DEFAULT_MOL1_SAMPLES
    steps: int = DEFAULT_MOL1_STEPS
    seed: int = DEFAULT_MOL1_SEED
    pose_gate: bool = True
    max_rmsd: float = DEFAULT_MOL1_MAX_RMSD
    use_msa: bool = True
    msa_server: str = ""
    no_target_template: bool = False
    no_binder_template: bool = False
    no_fp8: bool = False
    score_detargets: bool = False
    inline: str = "auto"
    binary: str = ""
    weights_dir: str = ""


@dataclass(frozen=True)
class Mol1PoseMetrics:
    pose_rmsd: float | None = None
    ib_rmsd: float | None = None
    epitope_rmsd: float | None = None
    fnat: float | None = None
    contact_precision: float | None = None
    ref_contacts: int | None = None
    interface_supported: bool = False
    symmetry_unresolved: bool = False
    structure_error: str = ""
    warnings: tuple[str, ...] = ()


@dataclass
class Mol1StateResult:
    design: str
    state_name: str
    status: str  # ok | unverified_pose | pose_mismatch | clash | deferred | failed
    job_digest: str
    i_ptm: float | None = None
    best_i_ptm: float | None = None
    ptm: float | None = None
    i_pae_min: float | None = None
    binder_plddt: float | None = None
    has_clash: int | None = None
    ranking_score: float | None = None
    pose_rmsd: float | None = None
    ib_rmsd: float | None = None
    epitope_rmsd: float | None = None
    fnat: float | None = None
    contact_precision: float | None = None
    ref_contacts: int | None = None
    pose_pass: int | None = None
    sample_pose_pass_fraction: float | None = None
    samples_parsed: int = 0
    prediction_cif: str = ""
    error: str = ""
    warnings: tuple[str, ...] = ()


def _coerce_int(name: str, value, default: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer; got boolean {value!r}")
    try:
        if isinstance(value, float) and not value.is_integer():
            raise ValueError(f"{name} must be an integer; got {value!r}")
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer; got {value!r}") from exc


def _coerce_float(name: str, value, default: float) -> float:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number; got boolean {value!r}")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number; got {value!r}") from exc
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite; got {value!r}")
    return num


def _coerce_bool(value, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off", ""):
            return False
    return bool(value)


def _coerce_strict_bool(name: str, value, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
    raise ValueError(f"{name} must be a boolean (true/false); got {value!r}")


def resolve_mol1_binary(explicit: str = "") -> str | None:
    """Locate the native `cf-af3` executable from explicit path, `CF_AF3_BIN`, local tools, or PATH."""
    candidates = (
        explicit,
        os.environ.get("CF_AF3_BIN", ""),
        str(_REPO_ROOT / ".bindcraft-tools" / "cf-af3"),
    )
    for raw in candidates:
        raw = str(raw or "").strip()
        if not raw:
            continue
        expanded = os.path.expanduser(raw)
        if os.path.isfile(expanded) and os.access(expanded, os.X_OK):
            return os.path.abspath(expanded)
    on_path = shutil.which("cf-af3")
    return os.path.abspath(on_path) if on_path else None


def resolve_mol1_weights_dir(explicit: str = "") -> str:
    for raw in (explicit, os.environ.get("LOCALFOLD_WEIGHTS_DIR", "")):
        raw = str(raw or "").strip()
        if raw:
            return os.path.abspath(os.path.expanduser(raw))
    return ""


def resolve_mol1_inline_mode(settings: dict) -> str:
    env_raw = os.environ.get("BINDCRAFT_MOL1_INLINE", "").strip().lower()
    if env_raw in ("1", "true", "yes", "on", "always"):
        return "always"
    if env_raw in ("0", "false", "no", "off", "never"):
        return "never"
    if env_raw == "auto":
        return "auto"
    raw_val = settings.get("mol1_inline")
    val = str("auto" if raw_val is None else raw_val).strip().lower() or "auto"
    if val in ("1", "true", "yes", "on", "always"):
        return "always"
    if val in ("0", "false", "no", "off", "never"):
        return "never"
    if val == "auto":
        return "auto"
    raise ValueError(f"mol1_inline must be 'auto', 'always', or 'never'; got {val!r}")


def resolve_mol1_config(settings: dict | None = None, **overrides) -> Mol1Config:
    """Resolve and validate effective Mol-1 configuration, treating JSON `null` / omitted overrides as defaults."""
    src = settings or {}

    def _pick(override_key: str, setting_key: str):
        val = overrides.get(override_key)
        if val is not None and val != "":
            return val
        return src.get(setting_key)

    recycles = _coerce_int("mol1_recycles", _pick("recycles", "mol1_recycles"), DEFAULT_MOL1_RECYCLES)
    samples = _coerce_int("mol1_samples", _pick("samples", "mol1_samples"), DEFAULT_MOL1_SAMPLES)
    steps = _coerce_int("mol1_steps", _pick("steps", "mol1_steps"), DEFAULT_MOL1_STEPS)
    seed = _coerce_int("mol1_seed", _pick("seed", "mol1_seed"), DEFAULT_MOL1_SEED)

    raw_pose_gate = overrides.get("pose_gate")
    has_explicit_pose_gate = raw_pose_gate is not None
    has_explicit_max_rmsd = overrides.get("max_rmsd") is not None and overrides.get("max_rmsd") != ""

    pose_gate = _coerce_strict_bool(
        "mol1_pose_gate",
        src.get("mol1_pose_gate") if raw_pose_gate is None else raw_pose_gate,
        True,
    )
    max_rmsd = _coerce_float("mol1_max_rmsd", _pick("max_rmsd", "mol1_max_rmsd"), DEFAULT_MOL1_MAX_RMSD)

    if has_explicit_pose_gate and not pose_gate and has_explicit_max_rmsd and max_rmsd > 0.0:
        raise ValueError(
            "conflicting pose gate options: --no-pose-gate cannot be combined with a positive --max-rmsd"
        )
    if not has_explicit_pose_gate and has_explicit_max_rmsd and max_rmsd > 0.0:
        pose_gate = True

    raw_msa = overrides.get("use_msa")
    use_msa = _coerce_bool(src.get("mol1_msa") if raw_msa is None else raw_msa, True)

    msa_server_raw = str(overrides.get("msa_server") or src.get("mol1_msa_server") or "").strip()
    if use_msa:
        resolve_mol1_msa_server(msa_server_raw, src)

    def _pick_bool(override_key: str, setting_key: str, default: bool = False) -> bool:
        val = overrides.get(override_key)
        return _coerce_bool(src.get(setting_key) if val is None else val, default)

    inline_mode = resolve_mol1_inline_mode(
        {**src, **({"mol1_inline": overrides["inline"]} if overrides.get("inline") is not None else {})}
    )

    if recycles < 0:
        raise ValueError(f"mol1_recycles must be >= 0; got {recycles}")
    if samples < 1:
        raise ValueError(f"mol1_samples must be >= 1; got {samples}")
    if steps < 1:
        raise ValueError(f"mol1_steps must be >= 1; got {steps}")

    binary = str(overrides.get("binary") or src.get("mol1_binary") or "").strip()
    weights_dir = str(overrides.get("weights_dir") or src.get("mol1_weights_dir") or "").strip()

    return Mol1Config(
        recycles=recycles,
        samples=samples,
        steps=steps,
        seed=seed,
        pose_gate=pose_gate,
        max_rmsd=max_rmsd,
        use_msa=use_msa,
        msa_server=msa_server_raw,
        no_target_template=_pick_bool("no_target_template", "mol1_no_target_template", False),
        no_binder_template=_pick_bool("no_binder_template", "mol1_no_binder_template", False),
        no_fp8=_pick_bool("no_fp8", "mol1_no_fp8", False),
        score_detargets=_pick_bool("score_detargets", "mol1_score_detargets", False),
        inline=inline_mode,
        binary=binary,
        weights_dir=weights_dir,
    )


def preflight_mol1(settings: dict) -> str:
    """Validate Mol-1 settings and verify `cf-af3` is executable before starting expensive design work."""
    cfg = resolve_mol1_config(settings)
    binary = resolve_mol1_binary(cfg.binary)
    if not binary:
        hint = (
            "Install cf-af3 from sokrypton/colabfold-cuda (NVIDIA), sokrypton/colabfold-metal "
            "(Apple Silicon), or vendored JAX+Pallas TPU (`colabfold-cpp` featurise on Google Cloud TPU) "
            "via `bash scripts/install_mol1.sh` (pass `--tpu` on TPU if needed), put `cf-af3` on PATH, or set "
            "`CF_AF3_BIN=/path/to/cf-af3` (or `--set mol1_binary=/path/to/cf-af3`)."
        )
        if cfg.binary:
            raise ValueError(f"Mol-1 binary not found or not executable at {cfg.binary!r}. {hint}")
        raise ValueError(f"Mol-1 validation requested (`--mol1`), but `cf-af3` was not found. {hint}")

    binary_sig: tuple[str, int, int] | None = None
    try:
        st = os.stat(binary)
        binary_sig = (binary, int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        binary_sig = None

    already_verified = False
    if binary_sig is not None:
        with _VERIFIED_MOL1_BINARIES_LOCK:
            already_verified = binary_sig in _VERIFIED_MOL1_BINARIES

    if not already_verified:
        try:
            probe = subprocess.run(
                [binary, "--help"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise ValueError(f"Mol-1 binary at {binary!r} failed to execute `--help`: {exc}") from exc

        combined = f"{probe.stdout or ''}\n{probe.stderr or ''}".strip()
        if probe.returncode != 0 or "--model" not in combined:
            detail = combined.splitlines()
            summary = detail[0] if detail else f"exit code {probe.returncode}"
            raise ValueError(
                f"Mol-1 binary at {binary!r} failed `--help` check (expected exit 0 and `--model` flag): {summary}"
            )
        if binary_sig is not None:
            with _VERIFIED_MOL1_BINARIES_LOCK:
                _VERIFIED_MOL1_BINARIES.add(binary_sig)

    weights_dir = resolve_mol1_weights_dir(cfg.weights_dir)
    if weights_dir and not os.path.isdir(weights_dir):
        raise ValueError(f"Mol-1 weights directory does not exist or is not a directory: {weights_dir!r}")
    return binary


def live_cuda_free_gib(gpu_id: str | None = None) -> float | None:
    """Query live free VRAM (GiB) for the active CUDA GPU via nvidia-smi without importing JAX."""
    if gpu_id is None:
        tokens = _visible_cuda_device_tokens()
        if tokens is not None:
            if not tokens:
                return None
            target = tokens[0]
        else:
            target = ""
    else:
        target = str(gpu_id).split(",")[0].strip()
        if target.lower() in _CUDA_DISABLED_TOKENS:
            return None

    rows: list[tuple[str, str, float]] = []
    for parts in _query_nvidia_smi_rows("index,uuid,memory.free", timeout=10.0):
        if len(parts) != 3:
            continue
        try:
            rows.append((parts[0], parts[1], float(parts[2]) / 1024.0))
        except ValueError:
            continue
    if not rows:
        return None
    if not target:
        return rows[0][2]
    for idx, uuid, free_gib in rows:
        if target == idx or target == uuid:
            return free_gib
    return None


def total_system_memory_gib() -> float | None:
    """Return total unified/host RAM in GiB (used for Apple Silicon inline gating)."""
    if sys.platform == "darwin":
        try:
            out = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            ).stdout.strip()
            return int(out) / (1024.0 ** 3)
        except (OSError, ValueError, subprocess.SubprocessError):
            return None
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / (1024.0 ** 2)
    except (OSError, ValueError):
        return None
    return None


class _MacOSRUsageInfoV4(ctypes.Structure):
    """Exact macOS `<sys/resource.h>` `struct rusage_info_v4` (296 bytes)."""

    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        ("ri_user_time", ctypes.c_uint64),
        ("ri_system_time", ctypes.c_uint64),
        ("ri_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_interrupt_wkups", ctypes.c_uint64),
        ("ri_pageins", ctypes.c_uint64),
        ("ri_wired_size", ctypes.c_uint64),
        ("ri_resident_size", ctypes.c_uint64),
        ("ri_phys_footprint", ctypes.c_uint64),
        ("ri_proc_start_abstime", ctypes.c_uint64),
        ("ri_proc_exit_abstime", ctypes.c_uint64),
        ("ri_child_user_time", ctypes.c_uint64),
        ("ri_child_system_time", ctypes.c_uint64),
        ("ri_child_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_child_interrupt_wkups", ctypes.c_uint64),
        ("ri_child_pageins", ctypes.c_uint64),
        ("ri_child_elapsed_abstime", ctypes.c_uint64),
        ("ri_diskio_bytesread", ctypes.c_uint64),
        ("ri_diskio_byteswritten", ctypes.c_uint64),
        ("ri_cpu_time_qos_default", ctypes.c_uint64),
        ("ri_cpu_time_qos_maintenance", ctypes.c_uint64),
        ("ri_cpu_time_qos_background", ctypes.c_uint64),
        ("ri_cpu_time_qos_utility", ctypes.c_uint64),
        ("ri_cpu_time_qos_legacy", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_initiated", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_interactive", ctypes.c_uint64),
        ("ri_billed_system_time", ctypes.c_uint64),
        ("ri_serviced_system_time", ctypes.c_uint64),
        ("ri_logical_writes", ctypes.c_uint64),
        ("ri_lifetime_max_phys_footprint", ctypes.c_uint64),
        ("ri_instructions", ctypes.c_uint64),
        ("ri_cycles", ctypes.c_uint64),
        ("ri_billed_energy", ctypes.c_uint64),
        ("ri_serviced_energy", ctypes.c_uint64),
        ("ri_interval_max_phys_footprint", ctypes.c_uint64),
        ("ri_runnable_time", ctypes.c_uint64),
    ]


def _metal_memory_policy_attr(name: str):
    """Gracefully look up a helper from `bindcraft._metal_memory_policy` when available."""
    try:
        mod = importlib.import_module("bindcraft._metal_memory_policy")
    except Exception:
        return None
    return getattr(mod, name, None)


def _metal_reserve_gib(total_gib: float) -> float:
    default_reserve = "16" if total_gib >= DEFAULT_INLINE_MIN_METAL_TOTAL_GIB else "8"
    raw = os.environ.get("BINDCRAFT_METAL_RESERVE_GIB", default_reserve).strip() or default_reserve
    try:
        val = Decimal(raw)
        if val.is_finite() and val >= 0:
            return float(val)
    except InvalidOperation:
        pass
    return float(default_reserve)


def process_phys_footprint_gib(pid: int | None = None) -> float | None:
    """Query live macOS process physical footprint (GiB) via `_metal_memory_policy` or `proc_pid_rusage`."""
    target_pid = os.getpid() if pid is None else int(pid)
    policy_gib_fn = _metal_memory_policy_attr("process_phys_footprint_gib")
    if callable(policy_gib_fn):
        try:
            val = policy_gib_fn(target_pid)
            if val is not None and math.isfinite(float(val)):
                return float(val)
        except Exception:
            pass
    policy_bytes_fn = _metal_memory_policy_attr("process_phys_footprint_bytes")
    if callable(policy_bytes_fn):
        try:
            raw_bytes = policy_bytes_fn(target_pid)
            if raw_bytes is not None and raw_bytes >= 0:
                return float(raw_bytes) / float(1 << 30)
        except Exception:
            pass
    if sys.platform != "darwin":
        return None
    try:
        libc = ctypes.CDLL("libc.dylib")
        fn = libc.proc_pid_rusage
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        fn.restype = ctypes.c_int
        info = _MacOSRUsageInfoV4()
        rc = fn(target_pid, _MACOS_RUSAGE_INFO_V4, ctypes.byref(info))
        if rc != 0:
            return None
        return float(info.ri_phys_footprint) / float(1 << 30)
    except (AttributeError, OSError, ValueError):
        return None


def metal_memory_ceiling_gib() -> float | None:
    """Return the effective Apple Silicon Metal unified-memory ceiling (GiB)."""
    policy_gib_fn = _metal_memory_policy_attr("memory_ceiling_gib")
    if callable(policy_gib_fn):
        try:
            val = policy_gib_fn()
            if val is not None and math.isfinite(float(val)) and float(val) > 0:
                return float(val)
        except Exception:
            pass
    policy_bytes_fn = _metal_memory_policy_attr("system_memory_ceiling_bytes")
    if callable(policy_bytes_fn):
        try:
            raw_bytes = policy_bytes_fn()
            if raw_bytes is not None and raw_bytes > 0:
                return float(raw_bytes) / float(1 << 30)
        except Exception:
            pass
    try:
        from bindcraft import _apple
        apple_ceiling = _apple.system_memory_ceiling_bytes()
        if apple_ceiling is not None and apple_ceiling > 0:
            return float(apple_ceiling) / float(1 << 30)
    except Exception:
        pass
    total_gib = total_system_memory_gib()
    if total_gib is None or not math.isfinite(total_gib) or total_gib <= 0:
        return None
    ceiling = max(0.0, total_gib - _metal_reserve_gib(total_gib))
    raw_sys = os.environ.get("METALJAX_MEM_SYS_MB", "").strip()
    if raw_sys.isdigit() and int(raw_sys) > 0:
        ceiling = min(ceiling, float(int(raw_sys)) / 1024.0)
    raw_budget = os.environ.get("METALJAX_MEM_BUDGET_MB", "").strip()
    if raw_budget.isdigit() and int(raw_budget) > 0:
        ceiling = min(ceiling, float(int(raw_budget)) / 1024.0)
    return ceiling


def _available_system_memory_gib() -> float | None:
    if sys.platform == "darwin":
        query_fn = _metal_memory_policy_attr("query_unified_memory")
        if callable(query_fn):
            try:
                snap = query_fn()
                if snap is not None and snap.source != "psutil" and snap.total_bytes > 0:
                    avail_bytes = max(0, min(int(snap.total_bytes), int(snap.total_bytes) - int(snap.claimed_bytes)))
                    if snap.pressure_level >= 4:
                        avail_bytes = min(avail_bytes, max(0, int(snap.free_bytes) + int(snap.purgeable_bytes) // 2))
                    elif snap.pressure_level == 2:
                        avail_bytes = int(avail_bytes * 0.80)
                    return float(avail_bytes) / float(1 << 30)
            except Exception:
                pass
    try:
        import psutil
        vm = psutil.virtual_memory()
        return float(min(int(vm.available), int(vm.total))) / float(1 << 30)
    except Exception:
        return None


def live_metal_headroom_gib(
    *,
    pid: int | None = None,
    system_ram_gib: float | None = None,
    ceiling_gib: float | None = None,
    footprint_gib: float | None = None,
    available_ram_gib: float | None = None,
) -> float | None:
    """Estimate conservative live Apple Silicon unified-memory headroom (GiB) for inline Mol-1.

    Combines process ceiling headroom (`ceiling - ri_phys_footprint`) with OS-wide available RAM
    minus reserve (`available - reserve`), returning the smaller value (fail-closed `None` on probe failure).
    """
    eff_total = system_ram_gib if system_ram_gib is not None else total_system_memory_gib()
    eff_ceiling = metal_memory_ceiling_gib() if ceiling_gib is None else ceiling_gib
    if eff_ceiling is None and eff_total is not None and math.isfinite(eff_total) and eff_total > 0:
        eff_ceiling = max(0.0, float(eff_total) - _metal_reserve_gib(float(eff_total)))

    eff_footprint = process_phys_footprint_gib(pid) if footprint_gib is None else footprint_gib
    candidates: list[float] = []
    if eff_ceiling is not None and eff_footprint is not None:
        if math.isfinite(eff_ceiling) and math.isfinite(eff_footprint):
            candidates.append(max(0.0, float(eff_ceiling) - max(0.0, float(eff_footprint))))

    if available_ram_gib is not None:
        eff_avail = float(available_ram_gib)
    elif system_ram_gib is None and footprint_gib is None and ceiling_gib is None:
        eff_avail = _available_system_memory_gib()
    else:
        eff_avail = None

    if eff_avail is not None and math.isfinite(eff_avail):
        reserve_gib = _metal_reserve_gib(float(eff_total)) if eff_total is not None else 16.0
        candidates.append(max(0.0, eff_avail - reserve_gib))

    if not candidates:
        return None
    return min(candidates)


def should_run_inline_mol1(
    settings: dict,
    *,
    gpu_shared: bool = False,
    is_metal: bool = False,
    is_tpu: bool = False,
    free_cuda_gib: float | None = None,
    free_metal_gib: float | None = None,
    system_ram_gib: float | None = None,
    use_msa: bool | None = None,
) -> tuple[bool, str]:
    """Decide whether to execute Mol-1 inline right after acceptance or defer safely (fail-closed on probe failure)."""
    if is_tpu:
        return (
            False,
            "Cloud TPU chips are VFIO-exclusive per process; deferring Mol-1 to post-worker catch-up",
        )
    mode = resolve_mol1_inline_mode(settings)
    if mode == "never":
        return False, "deferred by mol1_inline=never"
    if mode == "always":
        return True, "forced by mol1_inline=always"
    if gpu_shared:
        return False, "GPU shared across multiple design workers"

    raw_msa = settings.get("mol1_msa")
    cfg_msa = _coerce_bool(raw_msa, True)
    eff_msa = (
        (cfg_msa and ("targets" not in settings or bool(settings.get("targets"))))
        if use_msa is None
        else bool(use_msa)
    )
    mode_label = "target MSA" if eff_msa else "no-MSA"

    if is_metal:
        ram = total_system_memory_gib() if system_ram_gib is None else system_ram_gib
        if ram is None:
            return False, "unable to query Apple Silicon unified memory; deferring to end-of-campaign catch-up"
        if ram < DEFAULT_INLINE_MIN_METAL_TOTAL_GIB:
            return (
                False,
                f"Apple Silicon unified memory {ram:.0f} GiB < {DEFAULT_INLINE_MIN_METAL_TOTAL_GIB:.0f} GiB inline threshold",
            )
        min_metal_gib = DEFAULT_INLINE_MIN_METAL_FREE_MSA_GIB if eff_msa else DEFAULT_INLINE_MIN_METAL_FREE_GIB
        headroom = free_metal_gib
        if headroom is None and system_ram_gib is None:
            headroom = live_metal_headroom_gib()
            if headroom is None:
                return (
                    False,
                    "unable to query live Apple Silicon unified-memory headroom; deferring to catch-up",
                )
        if headroom is not None:
            if not math.isfinite(headroom):
                return (
                    False,
                    "unable to query live Apple Silicon unified-memory headroom; deferring to catch-up",
                )
            if headroom < min_metal_gib:
                return (
                    False,
                    f"only {headroom:.1f} GiB live Apple Silicon unified-memory headroom while design worker is resident (< {min_metal_gib:.1f} GiB for {mode_label})",
                )
            return True, f"single-worker Apple Silicon Metal with sufficient headroom ({headroom:.1f} GiB)"
        return True, "single-worker Apple Silicon Metal"

    min_cuda_gib = DEFAULT_INLINE_MIN_CUDA_FREE_MSA_GIB if eff_msa else DEFAULT_INLINE_MIN_CUDA_FREE_GIB
    free_gib = live_cuda_free_gib() if free_cuda_gib is None else free_cuda_gib
    if free_gib is None:
        return False, "unable to query live free CUDA VRAM; deferring to end-of-campaign catch-up"
    if free_gib < min_cuda_gib:
        return (
            False,
            f"only {free_gib:.1f} GiB free CUDA VRAM while design worker is resident (< {min_cuda_gib:.1f} GiB for {mode_label})",
        )
    return True, "single-worker CUDA with sufficient VRAM headroom"


class Mol1CatchUpQueue:
    """Thread-safe FIFO queue for deferred Mol-1 refolds with cache-flush + live-headroom catch-up."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._queued: list[str] = []
        self._seen: set[str] = set()

    def __len__(self) -> int:
        with self._lock:
            return len(self._queued)

    def __bool__(self) -> bool:
        return len(self) > 0

    def enqueue(self, design_names: Iterable[str]) -> list[str]:
        added: list[str] = []
        with self._lock:
            for raw in design_names:
                name = str(raw or "").strip()
                if not name or name in self._seen:
                    continue
                self._queued.append(name)
                self._seen.add(name)
                added.append(name)
        return added

    def pending(self) -> list[str]:
        with self._lock:
            return list(self._queued)

    def _requeue_front(self, names: Iterable[str]) -> None:
        with self._lock:
            restored: list[str] = []
            restored_set: set[str] = set()
            for raw in names:
                name = str(raw or "").strip()
                if not name or name in restored_set:
                    continue
                restored.append(name)
                restored_set.add(name)
            tail = [name for name in self._queued if name not in restored_set]
            self._queued = restored + tail
            self._seen = set(self._queued)

    def drain_ready(
        self,
        *,
        settings: dict,
        flush_cache_fn=None,
        headroom_fn=None,
        run_batch_fn=None,
        max_batch_size: int | None = None,
        gpu_shared: bool = False,
        is_metal: bool = True,
        force: bool = False,
    ) -> tuple[list[str], list[str], str]:
        """Flush cache, verify live headroom, and run a batch of deferred Mol-1 validations.

        Returns `(completed_designs, remaining_designs, reason)`. On memory refusal or transient
        exception, the batch is restored to the front of the queue without dropping designs.
        """
        with self._lock:
            if not self._queued:
                return [], [], "empty"
            snapshot = list(self._queued)
        if not force and gpu_shared:
            return [], snapshot, "GPU shared across multiple design workers"
        if callable(flush_cache_fn):
            flush_cache_fn()
        if not force:
            if is_metal:
                headroom = live_metal_headroom_gib() if headroom_fn is None else headroom_fn()
                allowed, reason = should_run_inline_mol1(
                    settings, gpu_shared=gpu_shared, is_metal=True, free_metal_gib=headroom
                )
            else:
                headroom = live_cuda_free_gib() if headroom_fn is None else headroom_fn()
                allowed, reason = should_run_inline_mol1(
                    settings, gpu_shared=gpu_shared, is_metal=False, free_cuda_gib=headroom
                )
            if not allowed:
                return [], self.pending(), reason
        else:
            reason = "forced catch-up"

        with self._lock:
            if not self._queued:
                return [], [], "empty"
            take = len(self._queued) if max_batch_size is None else max(1, int(max_batch_size))
            batch = self._queued[:take]
            self._queued = self._queued[take:]
            self._seen = set(self._queued)

        if not callable(run_batch_fn):
            self._requeue_front(batch)
            return [], self.pending(), "no runner provided"

        try:
            still_deferred = run_batch_fn(list(batch))
        except Exception as exc:
            self._requeue_front(batch)
            return [], self.pending(), f"deferred_retry: {exc}"

        retry_names: list[str] = []
        if still_deferred:
            deferred_set = {str(name).strip() for name in still_deferred if str(name).strip()}
            retry_names = [name for name in batch if name in deferred_set]
            if retry_names:
                self._requeue_front(retry_names)
        retry_set = set(retry_names)
        completed = [name for name in batch if name not in retry_set]
        status_reason = f"partial_deferred ({len(retry_names)} requeued)" if retry_names else reason
        return completed, self.pending(), status_reason


def inline_mol1_memory_cap_gb(
    free_cuda_gib: float | None = None,
    *,
    is_metal: bool = False,
) -> int | None:
    """Compute a conservative `--memory=<GB>` ceiling for inline CUDA `cf-af3` runs."""
    if is_metal:
        return None
    free_gib = live_cuda_free_gib() if free_cuda_gib is None else free_cuda_gib
    if free_gib is None or not math.isfinite(free_gib):
        return None
    return max(6, int(math.floor(free_gib - 1.5)))


def is_memory_refusal(stderr: str, stdout: str = "") -> bool:
    combined = f"{stderr}\n{stdout}".lower()
    return any(marker in combined for marker in _MEMORY_REFUSAL_MARKERS) or bool(_OOM_WORD_RE.search(combined))


def build_cf_af3_command(
    binary: str,
    spec: Mol1JobSpec,
    out_cif: str,
    *,
    recycles: int = DEFAULT_MOL1_RECYCLES,
    samples: int = DEFAULT_MOL1_SAMPLES,
    steps: int = DEFAULT_MOL1_STEPS,
    seed: int = DEFAULT_MOL1_SEED,
    no_fp8: bool = False,
    weights_dir: str = "",
    job_json_path: str = "",
    memory_gb: int | None = None,
) -> list[str]:
    """Construct the native `cf-af3 --model=mol1` argv list (never passing `--defaults`)."""
    cmd = [
        binary,
        "--model=mol1",
        f"--out={out_cif}",
        f"--recycles={int(recycles)}",
        f"--samples={int(samples)}",
        f"--steps={int(steps)}",
    ]
    if spec.cyclize_peptide:
        if not job_json_path:
            raise ValueError("cyclic_peptide Mol-1 job requires job_json_path")
        cmd.append(f"--job={job_json_path}")
        if spec.template_arg:
            cmd.append(f"--template={spec.template_arg}")
    else:
        cmd.append(f"--sequence={':'.join(spec.all_sequences)}")
        cmd.append(f"--seed={int(seed)}")
        if spec.template_arg:
            cmd.append(f"--template={spec.template_arg}")
        if spec.a3m_paths:
            cmd.append(f"--a3m={','.join(spec.a3m_paths)}")
    if no_fp8:
        cmd.append("--no-fp8")
    if weights_dir:
        cmd.append(f"--weights-dir={weights_dir}")
    if memory_gb is not None and int(memory_gb) > 0:
        cmd.append(f"--memory={int(memory_gb)}")
    return cmd


def _normalize_plddt(val: float | None) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return val / 100.0 if val > 1.0 else val


def _finite_float(val) -> float | None:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def parse_single_summary_confidences(
    data: dict,
    target_indices: tuple[int, ...],
    binder_indices: tuple[int, ...],
    binder_lengths: tuple[int, ...] = (),
) -> dict[str, float | int | None]:
    """Extract target<->binder interface metrics from one `cf-af3` summary_confidences JSON dict.

    Strictly isolates `target_indices x binder_indices` pairs in `chain_pair_iptm` and
    `chain_pair_pae_min`, excluding intra-target (e.g. hIL2R A-B) and intra-binder (e.g. scFv/Fab H-L) pairs.
    """
    pair_iptm = data.get("chain_pair_iptm")
    pair_pae = data.get("chain_pair_pae_min")
    pair_contact = data.get("chain_pair_max_contact")

    i_ptm: float | None = None
    if isinstance(pair_iptm, list) and pair_iptm:
        if target_indices and binder_indices:
            weighted_sum = 0.0
            weight_total = 0.0
            raw_vals: list[float] = []
            for t in target_indices:
                for b in binder_indices:
                    if t >= len(pair_iptm) or b >= len(pair_iptm):
                        continue
                    v1 = _finite_float(pair_iptm[t][b]) if b < len(pair_iptm[t]) else None
                    v2 = _finite_float(pair_iptm[b][t]) if t < len(pair_iptm[b]) else None
                    pair_vals = [v for v in (v1, v2) if v is not None]
                    if not pair_vals:
                        continue
                    val = statistics.fmean(pair_vals)
                    raw_vals.append(val)
                    w = 0.0
                    if (
                        isinstance(pair_contact, list)
                        and t < len(pair_contact)
                        and b < len(pair_contact)
                    ):
                        c1 = _finite_float(pair_contact[t][b]) if b < len(pair_contact[t]) else None
                        c2 = _finite_float(pair_contact[b][t]) if t < len(pair_contact[b]) else None
                        c_vals = [c for c in (c1, c2) if c is not None and c > 0.0]
                        w = max(c_vals) if c_vals else 0.0
                    if w > 0.0:
                        weighted_sum += w * val
                        weight_total += w
            if weight_total > 0.0:
                i_ptm = weighted_sum / weight_total
            elif raw_vals:
                i_ptm = max(raw_vals)
        elif len(binder_indices) >= 2:
            # Targetless homo-oligomer: aggregate off-diagonal binder-binder pairs.
            off_diag: list[float] = []
            for i in binder_indices:
                for j in binder_indices:
                    if i == j or i >= len(pair_iptm) or j >= len(pair_iptm[i]):
                        continue
                    v = _finite_float(pair_iptm[i][j])
                    if v is not None:
                        off_diag.append(v)
            if off_diag:
                i_ptm = statistics.fmean(off_diag)
    elif len(target_indices) == 1 and len(binder_indices) == 1:
        i_ptm = _finite_float(data.get("iptm"))

    i_pae_min: float | None = None
    if isinstance(pair_pae, list) and pair_pae:
        pae_vals: list[float] = []
        pairs = (
            [(t, b) for t in target_indices for b in binder_indices]
            if (target_indices and binder_indices)
            else [(i, j) for i in binder_indices for j in binder_indices if i != j]
        )
        for i, j in pairs:
            if i < len(pair_pae) and j < len(pair_pae[i]):
                v1 = _finite_float(pair_pae[i][j])
                if v1 is not None:
                    pae_vals.append(v1)
            if j < len(pair_pae) and i < len(pair_pae[j]):
                v2 = _finite_float(pair_pae[j][i])
                if v2 is not None:
                    pae_vals.append(v2)
        if pae_vals:
            i_pae_min = min(pae_vals)

    binder_plddt: float | None = None
    chain_plddt = data.get("chain_plddt")
    if isinstance(chain_plddt, list) and binder_indices:
        b_vals: list[tuple[float, float]] = []
        for pos, b in enumerate(binder_indices):
            if b < len(chain_plddt):
                v = _normalize_plddt(_finite_float(chain_plddt[b]))
                if v is not None:
                    w = float(binder_lengths[pos]) if pos < len(binder_lengths) and binder_lengths[pos] > 0 else 1.0
                    b_vals.append((v, w))
        if b_vals:
            binder_plddt = sum(v * w for v, w in b_vals) / sum(w for _, w in b_vals)

    raw_clash = data.get("has_clash")
    has_clash: int | None = None
    if raw_clash is not None:
        if isinstance(raw_clash, bool):
            has_clash = int(raw_clash)
        else:
            clash_num = _finite_float(raw_clash)
            if clash_num is not None:
                has_clash = 1 if clash_num > 0.0 else 0

    return {
        "i_ptm": i_ptm,
        "ptm": _finite_float(data.get("ptm")),
        "i_pae_min": i_pae_min,
        "binder_plddt": binder_plddt,
        "has_clash": has_clash,
        "ranking_score": _finite_float(data.get("ranking_score")),
    }


def _discover_sample_summary_paths(out_cif: str, samples: int, seed: int) -> tuple[str | None, list[str]]:
    """Find the top-ranked summary JSON and all expected per-sample summary JSONs written by `cf-af3`."""
    stem = str(Path(out_cif).with_suffix(""))
    top_summary = f"{stem}_summary_confidences.json"
    top_path = top_summary if os.path.isfile(top_summary) else None

    if samples <= 1:
        if top_path:
            return top_path, [top_path]
        for fallback in (
            f"{stem}_sample0_summary_confidences.json",
            f"{stem}_seed{seed}_sample0_summary_confidences.json",
        ):
            if os.path.isfile(fallback):
                return fallback, [fallback]
        return None, []

    sample_paths: list[str] = []
    for k in range(samples):
        direct = f"{stem}_sample{k}_summary_confidences.json"
        seeded = f"{stem}_seed{seed}_sample{k}_summary_confidences.json"
        if os.path.isfile(direct):
            sample_paths.append(direct)
        elif os.path.isfile(seeded):
            sample_paths.append(seeded)
    return top_path, sample_paths


def _kabsch_align(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy SVD Kabsch superposition: returns `(R, mobile_center, target_center)`."""
    m_center = mobile.mean(axis=0)
    t_center = target.mean(axis=0)
    cov = (mobile - m_center).T @ (target - t_center)
    u, _s, vt = np.linalg.svd(cov)
    det = np.linalg.det(vt.T @ u.T)
    diag = np.array([1.0, 1.0, 1.0 if det >= 0.0 else -1.0], dtype=np.float64)
    rot = (vt.T * diag) @ u.T
    return rot, m_center, t_center


def _kabsch_align_checked(
    mobile: np.ndarray,
    target: np.ndarray,
    *,
    min_plane_rms: float = 1e-2,
    min_cov_sv: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Nondegenerate SVD Kabsch superposition returning `None` for collinear or collapsed point sets."""
    n = len(mobile)
    if n < 3 or mobile.shape != (n, 3) or target.shape != (n, 3):
        return None
    if not (np.all(np.isfinite(mobile)) and np.all(np.isfinite(target))):
        return None
    m_center = mobile.mean(axis=0)
    t_center = target.mean(axis=0)
    p_centered = mobile - m_center
    q_centered = target - t_center
    inv_sqrt_n = 1.0 / math.sqrt(n)
    s_p = np.linalg.svd(p_centered, compute_uv=False) * inv_sqrt_n
    s_q = np.linalg.svd(q_centered, compute_uv=False) * inv_sqrt_n
    if not (np.all(np.isfinite(s_p)) and np.all(np.isfinite(s_q))):
        return None
    if s_p[1] < min_plane_rms or s_q[1] < min_plane_rms:
        return None
    cov = p_centered.T @ q_centered
    u, s_cov, vt = np.linalg.svd(cov)
    if not (np.all(np.isfinite(u)) and np.all(np.isfinite(s_cov)) and np.all(np.isfinite(vt))):
        return None
    if s_cov[1] < min_cov_sv:
        return None
    det = np.linalg.det(vt.T @ u.T)
    if det < 0.0 and (s_cov[1] - s_cov[2]) <= max(min_cov_sv, 1e-6 * s_cov[0]):
        return None
    diag = np.array([1.0, 1.0, 1.0 if det >= 0.0 else -1.0], dtype=np.float64)
    rot = (vt.T * diag) @ u.T
    if not np.all(np.isfinite(rot)):
        return None
    return rot, m_center, t_center


def _concat_chain_atoms(
    chains: list[ChainStructure],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, list[int]]:
    """Concatenate backbone and heavy-atom arrays across chains, preserving chain-specific residue indices."""
    offsets: list[int] = []
    total_res = 0
    for ch in chains:
        offsets.append(total_res)
        total_res += len(ch.sequence)
    if not chains:
        return (
            np.zeros((0, 4, 3), dtype=np.float64),
            np.zeros((0, 4), dtype=bool),
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0,), dtype=np.int32),
            0,
            offsets,
        )
    bb_coords = np.concatenate([ch.bb_coords for ch in chains], axis=0)
    bb_mask = np.concatenate([ch.bb_mask for ch in chains], axis=0)
    heavy_parts = [ch.heavy_coords for ch in chains if ch.heavy_coords.size > 0]
    heavy_res_parts = [
        ch.heavy_res_idx + offsets[idx]
        for idx, ch in enumerate(chains)
        if ch.heavy_res_idx.size > 0
    ]
    if heavy_parts:
        heavy_coords = np.concatenate(heavy_parts, axis=0)
        heavy_res_idx = np.concatenate(heavy_res_parts, axis=0).astype(np.int32, copy=False)
    else:
        heavy_coords = np.zeros((0, 3), dtype=np.float64)
        heavy_res_idx = np.zeros((0,), dtype=np.int32)
    return bb_coords, bb_mask, heavy_coords, heavy_res_idx, total_res, offsets


def _heavy_atom_interface_sets(
    t_coords: np.ndarray,
    t_res: np.ndarray,
    b_coords: np.ndarray,
    b_res: np.ndarray,
    n_t_res: int,
    n_b_res: int,
    *,
    epitope_cutoff: float = INTERFACE_EPITOPE_CUTOFF,
    binder_cutoff: float = INTERFACE_BINDER_CUTOFF,
    contact_cutoff: float = INTERFACE_CONTACT_CUTOFF,
    chunk_t: int = 256,
    chunk_b: int = 512,
) -> tuple[np.ndarray, np.ndarray, set[tuple[int, int]]]:
    """Compute reference epitope mask `E`, binder interface mask `B`, and `<5 A` heavy-atom residue contact pairs."""
    epitope_mask = np.zeros((n_t_res,), dtype=bool)
    binder_mask = np.zeros((n_b_res,), dtype=bool)
    contacts: set[tuple[int, int]] = set()
    if t_coords.size == 0 or b_coords.size == 0:
        return epitope_mask, binder_mask, contacts

    max_cut = max(epitope_cutoff, binder_cutoff, contact_cutoff)
    e2 = epitope_cutoff * epitope_cutoff
    b2 = binder_cutoff * binder_cutoff
    c2 = contact_cutoff * contact_cutoff

    n_t_atoms = len(t_coords)
    for t0 in range(0, n_t_atoms, chunk_t):
        tc = t_coords[t0 : t0 + chunk_t]
        tr = t_res[t0 : t0 + chunk_t]
        tc_min = tc.min(axis=0) - max_cut
        tc_max = tc.max(axis=0) + max_cut
        b_keep = np.flatnonzero(np.all((b_coords >= tc_min) & (b_coords <= tc_max), axis=1))
        if b_keep.size == 0:
            continue
        for bi0 in range(0, b_keep.size, chunk_b):
            b_idx = b_keep[bi0 : bi0 + chunk_b]
            bc = b_coords[b_idx]
            br = b_res[b_idx]
            diff = tc[:, None, :] - bc[None, :, :]
            d2 = np.sum(diff * diff, axis=-1)
            e_hit = np.any(d2 < e2, axis=1)
            if np.any(e_hit):
                epitope_mask[tr[e_hit]] = True
            b_hit = np.any(d2 < b2, axis=0)
            if np.any(b_hit):
                binder_mask[br[b_hit]] = True
            ti_c, bi_c = np.nonzero(d2 < c2)
            if ti_c.size > 0:
                contacts.update(zip(tr[ti_c].tolist(), br[bi_c].tolist()))
    return epitope_mask, binder_mask, contacts


def _heavy_atom_contact_pairs(
    t_coords: np.ndarray,
    t_res: np.ndarray,
    b_coords: np.ndarray,
    b_res: np.ndarray,
    *,
    contact_cutoff: float = INTERFACE_CONTACT_CUTOFF,
    chunk_t: int = 256,
    chunk_b: int = 512,
) -> set[tuple[int, int]]:
    """Compute all `(target_res, binder_res)` heavy-atom residue contact pairs with `d_ij < contact_cutoff`."""
    contacts: set[tuple[int, int]] = set()
    if t_coords.size == 0 or b_coords.size == 0:
        return contacts
    c2 = contact_cutoff * contact_cutoff
    n_t_atoms = len(t_coords)
    for t0 in range(0, n_t_atoms, chunk_t):
        tc = t_coords[t0 : t0 + chunk_t]
        tr = t_res[t0 : t0 + chunk_t]
        tc_min = tc.min(axis=0) - contact_cutoff
        tc_max = tc.max(axis=0) + contact_cutoff
        b_keep = np.flatnonzero(np.all((b_coords >= tc_min) & (b_coords <= tc_max), axis=1))
        if b_keep.size == 0:
            continue
        for bi0 in range(0, b_keep.size, chunk_b):
            b_idx = b_keep[bi0 : bi0 + chunk_b]
            bc = b_coords[b_idx]
            br = b_res[b_idx]
            diff = tc[:, None, :] - bc[None, :, :]
            d2 = np.sum(diff * diff, axis=-1)
            ti_c, bi_c = np.nonzero(d2 < c2)
            if ti_c.size > 0:
                contacts.update(zip(tr[ti_c].tolist(), br[bi_c].tolist()))
    return contacts


def _has_min_contact_support(contacts: set[tuple[int, int]]) -> bool:
    if len(contacts) < MIN_INTERFACE_REF_CONTACTS:
        return False
    t_res = {i for i, _ in contacts}
    b_res = {j for _, j in contacts}
    return len(t_res) >= MIN_INTERFACE_CONTACT_RESIDUES and len(b_res) >= MIN_INTERFACE_CONTACT_RESIDUES


@dataclass(frozen=True)
class _RefInterfaceCache:
    t_bb_coords: np.ndarray
    t_bb_mask: np.ndarray
    b_bb_coords: np.ndarray
    b_bb_mask: np.ndarray
    epitope_mask: np.ndarray
    binder_mask: np.ndarray
    ref_contacts: set[tuple[int, int]]
    contact_supported: bool


def _build_ref_interface_cache(
    ref_t: list[ChainStructure],
    ref_b_sub: list[ChainStructure],
) -> _RefInterfaceCache:
    t_bb, t_bb_mask, t_heavy, t_hres, n_t, _ = _concat_chain_atoms(ref_t)
    b_bb, b_bb_mask, b_heavy, b_hres, n_b, _ = _concat_chain_atoms(ref_b_sub)
    e_mask, b_mask, c_ref = _heavy_atom_interface_sets(t_heavy, t_hres, b_heavy, b_hres, n_t, n_b)
    return _RefInterfaceCache(
        t_bb_coords=t_bb,
        t_bb_mask=t_bb_mask,
        b_bb_coords=b_bb,
        b_bb_mask=b_bb_mask,
        epitope_mask=e_mask,
        binder_mask=b_mask,
        ref_contacts=c_ref,
        contact_supported=_has_min_contact_support(c_ref),
    )


def _evaluate_single_interface(
    ref_cache: _RefInterfaceCache,
    pred_t: list[ChainStructure],
    pred_b_sub: list[ChainStructure],
) -> tuple[float | None, float | None, float | None, float | None, int, bool]:
    """Evaluate `(ib_rmsd, epitope_rmsd, fnat, contact_precision, ref_contacts, interface_supported)`."""
    n_ref_contacts = len(ref_cache.ref_contacts)
    if not ref_cache.contact_supported:
        return None, None, None, None, n_ref_contacts, False

    pred_t_bb, pred_t_bb_mask, pred_t_heavy, pred_t_hres, _, _ = _concat_chain_atoms(pred_t)
    pred_b_bb, pred_b_bb_mask, pred_b_heavy, pred_b_hres, _, _ = _concat_chain_atoms(pred_b_sub)

    if pred_t_bb.shape != ref_cache.t_bb_coords.shape or pred_b_bb.shape != ref_cache.b_bb_coords.shape:
        return None, None, None, None, n_ref_contacts, False

    e_atom_mask = ref_cache.epitope_mask[:, None] & ref_cache.t_bb_mask & pred_t_bb_mask
    b_atom_mask = ref_cache.binder_mask[:, None] & ref_cache.b_bb_mask & pred_b_bb_mask
    n_e_res = int(np.any(e_atom_mask, axis=1).sum())
    n_b_res = int(np.any(b_atom_mask, axis=1).sum())
    n_e_atoms = int(e_atom_mask.sum())
    n_b_atoms = int(b_atom_mask.sum())
    if (
        n_e_res < MIN_INTERFACE_CONTACT_RESIDUES
        or n_b_res < MIN_INTERFACE_CONTACT_RESIDUES
        or n_e_atoms < MIN_EPITOPE_BACKBONE_ATOMS
        or n_b_atoms < MIN_BINDER_INTERFACE_BACKBONE_ATOMS
    ):
        return None, None, None, None, n_ref_contacts, False

    ref_e_pts = ref_cache.t_bb_coords[e_atom_mask]
    pred_e_pts = pred_t_bb[e_atom_mask]
    fit = _kabsch_align_checked(pred_e_pts, ref_e_pts)
    if fit is None:
        return None, None, None, None, n_ref_contacts, False
    rot, p_center, r_center = fit

    aligned_e = (pred_e_pts - p_center) @ rot.T + r_center
    diff_e = aligned_e - ref_e_pts
    epitope_rmsd = math.sqrt(float(np.mean(np.sum(diff_e * diff_e, axis=-1))))

    ref_b_pts = ref_cache.b_bb_coords[b_atom_mask]
    pred_b_pts = pred_b_bb[b_atom_mask]
    aligned_b = (pred_b_pts - p_center) @ rot.T + r_center
    diff_b = aligned_b - ref_b_pts
    ib_rmsd = math.sqrt(float(np.mean(np.sum(diff_b * diff_b, axis=-1))))

    if not (math.isfinite(epitope_rmsd) and math.isfinite(ib_rmsd)):
        return None, None, None, None, n_ref_contacts, False

    c_pred = _heavy_atom_contact_pairs(pred_t_heavy, pred_t_hres, pred_b_heavy, pred_b_hres)
    n_native = len(ref_cache.ref_contacts & c_pred)
    fnat = n_native / n_ref_contacts
    contact_precision = (n_native / len(c_pred)) if c_pred else 0.0
    return ib_rmsd, epitope_rmsd, fnat, contact_precision, n_ref_contacts, True


def _sequence_identical_permutations(sequences: list[str], cap: int = MAX_SYMMETRY_PERMUTATIONS) -> list[tuple[int, ...]]:
    """Lazily enumerate up to `cap` chain permutations within sequence-identical groups (O(1) memory even for large N)."""
    n = len(sequences)
    identity = tuple(range(n))
    if n <= 1:
        return [identity]
    groups: dict[str, list[int]] = {}
    for idx, seq in enumerate(sequences):
        groups.setdefault(seq, []).append(idx)
    if all(len(g) == 1 for g in groups.values()):
        return [identity]

    group_lists = [g for g in groups.values() if len(g) > 1]
    perms: list[tuple[int, ...]] = []

    def _emit(group_idx: int, current: list[int]) -> None:
        if len(perms) >= cap:
            return
        if group_idx == len(group_lists):
            perms.append(tuple(current))
            return
        positions = group_lists[group_idx]
        for perm in itertools.islice(itertools.permutations(positions), cap):
            for dst, src in zip(positions, perm):
                current[dst] = src
            _emit(group_idx + 1, current)
            if len(perms) >= cap:
                return

    _emit(0, list(range(n)))
    return perms


def _complete_target_perm_by_hungarian(
    ref_t: list[ChainStructure],
    pred_t: list[ChainStructure],
    fixed_map: dict[int, int],
) -> tuple[int, ...] | None:
    """Extend a partial target chain mapping `ref_idx -> pred_idx` into a full role-preserving permutation via Hungarian."""
    n = len(ref_t)
    if not fixed_map:
        return tuple(range(n))
    ref_pts_list = []
    pred_pts_list = []
    for r_idx, p_idx in fixed_map.items():
        valid = ref_t[r_idx].ca_mask & pred_t[p_idx].ca_mask
        if int(valid.sum()) > 0:
            ref_pts_list.append(ref_t[r_idx].ca_coords[valid])
            pred_pts_list.append(pred_t[p_idx].ca_coords[valid])
    if not ref_pts_list:
        return None
    ref_pts = np.concatenate(ref_pts_list, axis=0)
    pred_pts = np.concatenate(pred_pts_list, axis=0)
    if len(ref_pts) < 3:
        return None
    rot, p_center, r_center = _kabsch_align(pred_pts, ref_pts)
    aligned_pred = [(c.ca_coords - p_center) @ rot.T + r_center for c in pred_t]

    groups: dict[str, list[int]] = {}
    for idx, ch in enumerate(ref_t):
        groups.setdefault(ch.sequence, []).append(idx)

    perm = list(range(n))
    for r_idx, p_idx in fixed_map.items():
        perm[r_idx] = p_idx
    used_pred = set(fixed_map.values())

    for positions in groups.values():
        rem_ref = [idx for idx in positions if idx not in fixed_map]
        rem_pred = [idx for idx in positions if idx not in used_pred]
        if len(rem_ref) != len(rem_pred):
            return None
        k = len(rem_ref)
        if k == 0:
            continue
        if k == 1:
            perm[rem_ref[0]] = rem_pred[0]
            continue
        cost = np.zeros((k, k), dtype=np.float64)
        for ri, r_pos in enumerate(rem_ref):
            for ci, p_pos in enumerate(rem_pred):
                valid = ref_t[r_pos].ca_mask & pred_t[p_pos].ca_mask
                if int(valid.sum()) > 0:
                    diff = aligned_pred[p_pos][valid] - ref_t[r_pos].ca_coords[valid]
                    cost[ri, ci] = float(np.sum(diff * diff))
        row_ind, col_ind = linear_sum_assignment(cost)
        for ri, ci in zip(row_ind, col_ind):
            perm[rem_ref[ri]] = rem_pred[ci]
    return tuple(perm)


_GATE_RMSD_TOL = 1e-9
_GATE_FNAT_TOL = 1e-12


def _passes_interface_pose_gate(
    ib_rmsd: float | None,
    epitope_rmsd: float | None,
    fnat: float | None,
    max_rmsd: float,
) -> bool:
    return bool(
        ib_rmsd is not None
        and epitope_rmsd is not None
        and fnat is not None
        and math.isfinite(ib_rmsd)
        and math.isfinite(epitope_rmsd)
        and math.isfinite(fnat)
        and ib_rmsd <= max_rmsd + _GATE_RMSD_TOL
        and fnat >= INTERFACE_MIN_FNAT - _GATE_FNAT_TOL
        and epitope_rmsd <= INTERFACE_MAX_EPITOPE_RMSD + _GATE_RMSD_TOL
    )


def _candidate_target_permutations(
    ref_t: list[ChainStructure],
    pred_t: list[ChainStructure],
    epitope_counts_by_target_chain: list[int],
    contact_counts_by_target_chain: list[int],
) -> tuple[list[tuple[int, ...]], bool]:
    """Generate role-preserving target chain permutations with exact search or anchor-guided Hungarian for large homomers.

    Returns `(candidate_perms, interface_exhaustive)`.
    """
    n = len(ref_t)
    identity = tuple(range(n))
    if n <= 1:
        return [identity], True

    groups: dict[str, list[int]] = {}
    for idx, ch in enumerate(ref_t):
        groups.setdefault(ch.sequence, []).append(idx)

    total_perms = 1
    for g in groups.values():
        total_perms *= math.factorial(len(g))
        if total_perms > MAX_SYMMETRY_PERMUTATIONS:
            break

    if total_perms <= MAX_SYMMETRY_PERMUTATIONS:
        return _sequence_identical_permutations([c.sequence for c in ref_t], cap=MAX_SYMMETRY_PERMUTATIONS), True

    # Large homomer (`total_perms > 24`): enumerate every target chain contributing to the reference epitope (`<10 A`,
    # a superset of `<5 A` contacts) so epitope alignment cannot miss an epitope-only homomer chain.
    active_by_group: list[tuple[list[int], list[int]]] = []
    active_assignments = 1
    for g in groups.values():
        if len(g) <= 1:
            continue
        a_in_g = [idx for idx in g if epitope_counts_by_target_chain[idx] > 0]
        if a_in_g:
            active_by_group.append((a_in_g, g))
            active_assignments *= math.perm(len(g), len(a_in_g))

    perms_out: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()

    def _add_perm(p: tuple[int, ...] | None) -> bool:
        if p is None:
            return False
        if p not in seen:
            seen.add(p)
            perms_out.append(p)
        return True

    _add_perm(identity)

    if active_by_group and active_assignments <= MAX_CONTACTING_SYMMETRY_ASSIGNMENTS:
        per_group_choices = [
            list(itertools.permutations(all_pos, len(a_pos)))
            for a_pos, all_pos in active_by_group
        ]
        all_completed = True
        for combo in itertools.product(*per_group_choices):
            fixed: dict[int, int] = {}
            for (a_pos, _), assigned in zip(active_by_group, combo):
                for r_idx, p_idx in zip(a_pos, assigned):
                    fixed[r_idx] = p_idx
            if not _add_perm(_complete_target_perm_by_hungarian(ref_t, pred_t, fixed)):
                all_completed = False
        return perms_out, all_completed

    # Fallback for very large multi-chain-bridged homomers: anchor-guided Hungarian over every candidate anchor chain.
    anchor_idx = max(
        range(n),
        key=lambda idx: (contact_counts_by_target_chain[idx], epitope_counts_by_target_chain[idx], -idx),
    )
    anchor_group = groups[ref_t[anchor_idx].sequence]
    for p_cand in anchor_group:
        _add_perm(_complete_target_perm_by_hungarian(ref_t, pred_t, {anchor_idx: p_cand}))
    # Also include deterministic bounded permutations for compatibility when non-anchor groups exist.
    for p in _sequence_identical_permutations([c.sequence for c in ref_t], cap=MAX_SYMMETRY_PERMUTATIONS):
        _add_perm(p)
    interface_exhaustive = not active_by_group
    return perms_out, interface_exhaustive


def _optimal_binder_assignment_global(
    ref_b: list[ChainStructure],
    pred_b: list[ChainStructure],
    rot: np.ndarray,
    p_center: np.ndarray,
    r_center: np.ndarray,
) -> tuple[tuple[int, ...], float | None]:
    """Compute exact minimum global binder CA RMSD and chain assignment across identical-sequence binder copies."""
    aligned_pred = [(c.ca_coords - p_center) @ rot.T + r_center for c in pred_b]
    groups: dict[str, list[int]] = {}
    for idx, chain in enumerate(ref_b):
        groups.setdefault(chain.sequence, []).append(idx)

    assignment = list(range(len(ref_b)))
    total_sq_dist = 0.0
    total_atoms = 0
    for positions in groups.values():
        k = len(positions)
        if k == 1:
            i = positions[0]
            assignment[i] = i
            valid = ref_b[i].ca_mask & pred_b[i].ca_mask
            n_valid = int(valid.sum())
            if n_valid > 0:
                diff = aligned_pred[i][valid] - ref_b[i].ca_coords[valid]
                total_sq_dist += float(np.sum(diff * diff))
                total_atoms += n_valid
            continue

        cost = np.zeros((k, k), dtype=np.float64)
        counts = np.zeros((k, k), dtype=np.int64)
        for r_idx, ref_pos in enumerate(positions):
            for c_idx, pred_pos in enumerate(positions):
                valid = ref_b[ref_pos].ca_mask & pred_b[pred_pos].ca_mask
                n_valid = int(valid.sum())
                counts[r_idx, c_idx] = n_valid
                if n_valid > 0:
                    diff = aligned_pred[pred_pos][valid] - ref_b[ref_pos].ca_coords[valid]
                    cost[r_idx, c_idx] = float(np.sum(diff * diff))
        row_ind, col_ind = linear_sum_assignment(cost)
        for r_idx, c_idx in zip(row_ind, col_ind):
            assignment[positions[r_idx]] = positions[c_idx]
            total_sq_dist += float(cost[r_idx, c_idx])
            total_atoms += int(counts[r_idx, c_idx])

    if total_atoms < 1:
        return tuple(assignment), None
    rmsd = math.sqrt(total_sq_dist / total_atoms)
    return tuple(assignment), (rmsd if math.isfinite(rmsd) else None)


def _optimal_binder_rmsd(
    ref_b: list[ChainStructure],
    pred_b: list[ChainStructure],
    rot: np.ndarray,
    p_center: np.ndarray,
    r_center: np.ndarray,
) -> float | None:
    """Compute exact minimum binder CA RMSD across any identical-sequence binder copies via Hungarian assignment."""
    _bp, rmsd = _optimal_binder_assignment_global(ref_b, pred_b, rot, p_center, r_center)
    return rmsd


def _global_binder_rmsd_for_assignment(
    ref_b: list[ChainStructure],
    pred_b: list[ChainStructure],
    b_perm: tuple[int, ...],
    rot: np.ndarray,
    p_center: np.ndarray,
    r_center: np.ndarray,
) -> float | None:
    """Compute global target-aligned binder CA RMSD under one fixed chain assignment `b_perm`."""
    total_sq_dist = 0.0
    total_atoms = 0
    for ref_pos, pred_pos in enumerate(b_perm):
        valid = ref_b[ref_pos].ca_mask & pred_b[pred_pos].ca_mask
        n_valid = int(valid.sum())
        if n_valid > 0:
            aligned = (pred_b[pred_pos].ca_coords[valid] - p_center) @ rot.T + r_center
            diff = aligned - ref_b[ref_pos].ca_coords[valid]
            total_sq_dist += float(np.sum(diff * diff))
            total_atoms += n_valid
    if total_atoms < 1:
        return None
    rmsd = math.sqrt(total_sq_dist / total_atoms)
    return rmsd if math.isfinite(rmsd) else None


def _optimal_binder_assignment_interface(
    ref_b: list[ChainStructure],
    pred_t_assigned: list[ChainStructure],
    pred_b: list[ChainStructure],
    per_copy_ref_caches: list[_RefInterfaceCache],
    rot_global: np.ndarray | None,
    p_center_global: np.ndarray | None,
    r_center_global: np.ndarray | None,
    eff_max_rmsd: float = DEFAULT_MOL1_MAX_RMSD,
) -> tuple[int, ...]:
    """Solve feasibility-first binder-copy assignment: match engaged copies first, then assign unengaged copies."""
    groups: dict[str, list[int]] = {}
    for idx, ch in enumerate(ref_b):
        groups.setdefault(ch.sequence, []).append(idx)

    def _global_sq_disp(ref_pos: int, pred_pos: int) -> float:
        if rot_global is None or p_center_global is None or r_center_global is None:
            return 0.0
        valid = ref_b[ref_pos].ca_mask & pred_b[pred_pos].ca_mask
        if int(valid.sum()) <= 0:
            return 1e5
        aligned = (pred_b[pred_pos].ca_coords[valid] - p_center_global) @ rot_global.T + r_center_global
        diff = aligned - ref_b[ref_pos].ca_coords[valid]
        return float(np.mean(np.sum(diff * diff, axis=-1)))

    assignment = list(range(len(ref_b)))
    for positions in groups.values():
        k = len(positions)
        if k == 1:
            assignment[positions[0]] = positions[0]
            continue

        engaged = [pos for pos in positions if per_copy_ref_caches[pos].contact_supported]
        unengaged = [pos for pos in positions if not per_copy_ref_caches[pos].contact_supported]
        used_pred: set[int] = set()

        # Stage 1: Assign engaged copies first, strictly prioritizing edges passing all 3 gate criteria.
        if engaged:
            cost_e = np.full((len(engaged), k), 1e12, dtype=np.float64)
            for ri, ref_pos in enumerate(engaged):
                rcache = per_copy_ref_caches[ref_pos]
                for ci, pred_pos in enumerate(positions):
                    ib_r, epi_r, fn, _prec, _nc, sup = _evaluate_single_interface(
                        rcache, pred_t_assigned, [pred_b[pred_pos]]
                    )
                    if sup and ib_r is not None and epi_r is not None and fn is not None:
                        cont = min(1e5, ib_r * ib_r + epi_r * epi_r + (10.0 * (1.0 - fn)) ** 2)
                        if _passes_interface_pose_gate(ib_r, epi_r, fn, eff_max_rmsd):
                            cost_e[ri, ci] = cont
                        else:
                            cost_e[ri, ci] = 1e9 + cont
                    else:
                        cost_e[ri, ci] = 1e11 + min(1e5, _global_sq_disp(ref_pos, pred_pos))
            row_ind, col_ind = linear_sum_assignment(cost_e)
            for ri, ci in zip(row_ind, col_ind):
                p_pos = positions[ci]
                assignment[engaged[ri]] = p_pos
                used_pred.add(p_pos)

        # Stage 2: Assign unengaged copies to the remaining predicted chains by global displacement.
        rem_pred = [pos for pos in positions if pos not in used_pred]
        if unengaged:
            u_k = len(unengaged)
            if u_k == 1:
                assignment[unengaged[0]] = rem_pred[0]
            else:
                cost_u = np.zeros((u_k, u_k), dtype=np.float64)
                for ri, ref_pos in enumerate(unengaged):
                    for ci, pred_pos in enumerate(rem_pred):
                        cost_u[ri, ci] = _global_sq_disp(ref_pos, pred_pos)
                row_ind, col_ind = linear_sum_assignment(cost_u)
                for ri, ci in zip(row_ind, col_ind):
                    assignment[unengaged[ri]] = rem_pred[ci]
    return tuple(assignment)


def _evaluate_interface_for_assignment(
    *,
    is_multi_copy: bool,
    combined_ref_cache: _RefInterfaceCache,
    per_copy_ref_caches: list[_RefInterfaceCache],
    engaged_copy_indices: list[int],
    pred_t_assigned: list[ChainStructure],
    pred_b: list[ChainStructure],
    b_perm: tuple[int, ...],
) -> tuple[float | None, float | None, float | None, float | None, int, bool]:
    """Evaluate interface metrics for one fixed `(t_perm, b_perm)` assignment, honoring multi-copy worst-copy semantics."""
    if not is_multi_copy:
        pred_b_assigned = [pred_b[i] for i in b_perm]
        return _evaluate_single_interface(combined_ref_cache, pred_t_assigned, pred_b_assigned)

    if not engaged_copy_indices:
        max_copy_contacts = max((len(c.ref_contacts) for c in per_copy_ref_caches), default=0)
        return None, None, None, None, max_copy_contacts, False

    ib_list: list[float] = []
    epi_list: list[float] = []
    fnat_list: list[float] = []
    prec_list: list[float] = []
    ref_c_list: list[int] = []
    for copy_idx in engaged_copy_indices:
        ib_r, epi_r, fn, prec, nc, sup = _evaluate_single_interface(
            per_copy_ref_caches[copy_idx],
            pred_t_assigned,
            [pred_b[b_perm[copy_idx]]],
        )
        ref_c_list.append(nc)
        if not sup or ib_r is None or epi_r is None or fn is None or prec is None:
            return None, None, None, None, min(ref_c_list), False
        ib_list.append(ib_r)
        epi_list.append(epi_r)
        fnat_list.append(fn)
        prec_list.append(prec)
    return max(ib_list), max(epi_list), min(fnat_list), min(prec_list), min(ref_c_list), True


def evaluate_mol1_pose(
    ref_cif: str,
    pred_cif: str,
    target_indices: tuple[int, ...],
    binder_indices: tuple[int, ...],
    *,
    max_rmsd: float = DEFAULT_MOL1_MAX_RMSD,
    binder_copies: int = 1,
    _select_by_global: bool = False,
) -> Mol1PoseMetrics:
    """Compute epitope-aligned interface pose metrics and diagnostic global RMSD under one consistent chain assignment."""
    if not ref_cif or not os.path.isfile(ref_cif):
        return Mol1PoseMetrics(structure_error="reference CIF missing")
    if not pred_cif or not os.path.isfile(pred_cif):
        return Mol1PoseMetrics(structure_error="prediction CIF missing")
    if not target_indices or not binder_indices:
        return Mol1PoseMetrics()
    try:
        ref_chains_map = read_structure_chains(ref_cif)
        pred_chains_map = read_structure_chains(pred_cif)
    except Exception as exc:
        return Mol1PoseMetrics(structure_error=f"failed to parse structure CIF: {exc}")

    ref_avail = list(ref_chains_map.keys())
    ref_t_names, ref_b_names = resolve_design_chain_roles(ref_cif, ref_avail)
    pred_list: list[ChainStructure] = list(pred_chains_map.values())
    if not pred_list or max(max(target_indices), max(binder_indices)) >= len(pred_list):
        return Mol1PoseMetrics(structure_error="prediction CIF chain count does not match job specification")

    ref_t = [ref_chains_map[c] for c in ref_t_names if c in ref_chains_map]
    ref_b = [ref_chains_map[c] for c in ref_b_names if c in ref_chains_map]
    pred_t = [pred_list[i] for i in target_indices]
    pred_b = [pred_list[i] for i in binder_indices]

    if len(ref_t) != len(pred_t) or len(ref_b) != len(pred_b):
        return Mol1PoseMetrics(structure_error="target/binder chain count mismatch between reference and prediction")
    if any(r.sequence != p.sequence for r, p in zip(ref_t, pred_t)):
        return Mol1PoseMetrics(structure_error="target chain sequence mismatch between reference and prediction")
    if any(r.sequence != p.sequence for r, p in zip(ref_b, pred_b)):
        return Mol1PoseMetrics(structure_error="binder chain sequence mismatch between reference and prediction")

    combined_ref_cache = _build_ref_interface_cache(ref_t, ref_b)
    is_multi_copy = len(ref_b) > 1 and (
        int(binder_copies) > 1 or len({c.sequence for c in ref_b}) < len(ref_b)
    )
    per_copy_ref_caches = (
        [_build_ref_interface_cache(ref_t, [copy_ch]) for copy_ch in ref_b]
        if is_multi_copy
        else []
    )
    engaged_copy_indices = [
        idx for idx, cache in enumerate(per_copy_ref_caches) if cache.contact_supported
    ]

    # Map combined reference epitope residues (<10 A) and contacts (<5 A) back to each target chain.
    t_offsets: list[int] = []
    acc = 0
    for ch in ref_t:
        t_offsets.append(acc)
        acc += len(ch.sequence)
    epitope_counts_by_t = [
        int(combined_ref_cache.epitope_mask[t_offsets[i] : t_offsets[i] + len(ref_t[i].sequence)].sum())
        for i in range(len(ref_t))
    ]
    contact_counts_by_t = [0] * len(ref_t)
    for t_res_idx, _ in combined_ref_cache.ref_contacts:
        for ch_idx in range(len(ref_t)):
            start = t_offsets[ch_idx]
            end = start + len(ref_t[ch_idx].sequence)
            if start <= t_res_idx < end:
                contact_counts_by_t[ch_idx] += 1
                break

    t_perms, interface_exhaustive = _candidate_target_permutations(
        ref_t, pred_t, epitope_counts_by_t, contact_counts_by_t
    )
    use_interface_selection = not _select_by_global
    eff_max_rmsd = max_rmsd if max_rmsd > 0.0 else DEFAULT_MOL1_MAX_RMSD

    best_key: tuple | None = None
    best_metrics: Mol1PoseMetrics | None = None
    best_passes_interface = False

    ref_t_ca = np.concatenate([c.ca_coords for c in ref_t], axis=0)
    for tp in t_perms:
        pred_t_assigned = [pred_t[i] for i in tp]
        pred_t_ca = np.concatenate([c.ca_coords for c in pred_t_assigned], axis=0)
        t_valid = np.concatenate(
            [ref_t[i].ca_mask & pred_t_assigned[i].ca_mask for i in range(len(ref_t))], axis=0
        )
        rot_g: np.ndarray | None = None
        pc_g: np.ndarray | None = None
        rc_g: np.ndarray | None = None
        if int(t_valid.sum()) >= 3:
            rot_g, pc_g, rc_g = _kabsch_align(pred_t_ca[t_valid], ref_t_ca[t_valid])

        if use_interface_selection and is_multi_copy:
            bp = _optimal_binder_assignment_interface(
                ref_b, pred_t_assigned, pred_b, per_copy_ref_caches, rot_g, pc_g, rc_g, eff_max_rmsd=eff_max_rmsd
            )
            pose_rmsd = (
                _global_binder_rmsd_for_assignment(ref_b, pred_b, bp, rot_g, pc_g, rc_g)
                if (rot_g is not None and pc_g is not None and rc_g is not None)
                else None
            )
        elif rot_g is not None and pc_g is not None and rc_g is not None:
            bp, pose_rmsd = _optimal_binder_assignment_global(ref_b, pred_b, rot_g, pc_g, rc_g)
        else:
            bp = tuple(range(len(ref_b)))
            pose_rmsd = None

        ib_rmsd, epitope_rmsd, fnat, contact_prec, ref_c, iface_sup = _evaluate_interface_for_assignment(
            is_multi_copy=is_multi_copy,
            combined_ref_cache=combined_ref_cache,
            per_copy_ref_caches=per_copy_ref_caches,
            engaged_copy_indices=engaged_copy_indices,
            pred_t_assigned=pred_t_assigned,
            pred_b=pred_b,
            b_perm=bp,
        )
        passes_iface = bool(iface_sup and _passes_interface_pose_gate(ib_rmsd, epitope_rmsd, fnat, eff_max_rmsd))
        cand = Mol1PoseMetrics(
            pose_rmsd=pose_rmsd,
            ib_rmsd=ib_rmsd,
            epitope_rmsd=epitope_rmsd,
            fnat=fnat,
            contact_precision=contact_prec,
            ref_contacts=ref_c,
            interface_supported=iface_sup,
        )
        if use_interface_selection:
            key = (
                0 if passes_iface else 1,
                0 if iface_sup else 1,
                ib_rmsd if ib_rmsd is not None else math.inf,
                -(fnat if fnat is not None else -1.0),
                epitope_rmsd if epitope_rmsd is not None else math.inf,
                pose_rmsd if pose_rmsd is not None else math.inf,
            )
        else:
            key = (
                pose_rmsd if pose_rmsd is not None else math.inf,
                0 if passes_iface else 1,
                ib_rmsd if ib_rmsd is not None else math.inf,
            )
        if best_key is None or key < best_key:
            best_key = key
            best_metrics = cand
            best_passes_interface = passes_iface

    if best_metrics is None:
        return Mol1PoseMetrics(structure_error="unable to align target chains between reference and prediction")

    if (
        not interface_exhaustive
        and use_interface_selection
        and best_metrics.interface_supported
        and not best_passes_interface
    ):
        # Flag unresolved symmetry only when the predicted binder still forms contacts with the homomer target.
        _, _, pt_h, pt_hr, _, _ = _concat_chain_atoms(pred_t)
        _, _, pb_h, pb_hr, _, _ = _concat_chain_atoms(pred_b)
        if _heavy_atom_contact_pairs(pt_h, pt_hr, pb_h, pb_hr):
            warn = (
                "homomer target symmetry exceeded exact permutation budget without a passing match; "
                "marking pose unverified_pose"
            )
            return Mol1PoseMetrics(
                pose_rmsd=best_metrics.pose_rmsd,
                ib_rmsd=best_metrics.ib_rmsd,
                epitope_rmsd=best_metrics.epitope_rmsd,
                fnat=best_metrics.fnat,
                contact_precision=best_metrics.contact_precision,
                ref_contacts=best_metrics.ref_contacts,
                interface_supported=best_metrics.interface_supported,
                symmetry_unresolved=True,
                warnings=(warn,),
            )

    return best_metrics


def compute_target_aligned_binder_rmsd(
    ref_cif: str,
    pred_cif: str,
    target_indices: tuple[int, ...],
    binder_indices: tuple[int, ...],
) -> float | None:
    """Compute target-aligned binder C-alpha RMSD (Angstrom) with exact sequence checks & homomer invariance."""
    metrics = evaluate_mol1_pose(
        ref_cif,
        pred_cif,
        target_indices,
        binder_indices,
        _select_by_global=True,
    )
    if metrics.structure_error:
        return None
    return metrics.pose_rmsd


def classify_mol1_state(
    *,
    has_clash: int | None,
    pose_rmsd: float | None = None,
    max_rmsd: float = DEFAULT_MOL1_MAX_RMSD,
    pose_gate: bool = True,
    has_target: bool = True,
    has_reference_cif: bool = True,
    pose_metrics: Mol1PoseMetrics | None = None,
    ib_rmsd: float | None = None,
    epitope_rmsd: float | None = None,
    fnat: float | None = None,
    interface_supported: bool | None = None,
    symmetry_unresolved: bool = False,
    structure_error: str = "",
) -> tuple[int | None, str]:
    """Apply steric clash veto and the epitope-aligned interface pose gate."""
    if pose_metrics is not None:
        if pose_rmsd is None:
            pose_rmsd = pose_metrics.pose_rmsd
        if ib_rmsd is None:
            ib_rmsd = pose_metrics.ib_rmsd
        if epitope_rmsd is None:
            epitope_rmsd = pose_metrics.epitope_rmsd
        if fnat is None:
            fnat = pose_metrics.fnat
        if interface_supported is None:
            interface_supported = pose_metrics.interface_supported
        symmetry_unresolved = symmetry_unresolved or pose_metrics.symmetry_unresolved
        structure_error = structure_error or pose_metrics.structure_error

    if not has_target:
        if has_clash == 1:
            return None, "clash"
        return None, "ok"

    if has_reference_cif and structure_error:
        return None, "failed"

    if (not pose_gate) or (max_rmsd <= 0.0):
        if has_clash == 1:
            return 1, "clash"
        return 1, "ok"

    if not has_reference_cif:
        if has_clash == 1:
            return None, "clash"
        return None, "unverified_pose"

    if not interface_supported or symmetry_unresolved:
        if has_clash == 1:
            return None, "clash"
        return None, "unverified_pose"
    if (
        ib_rmsd is None
        or epitope_rmsd is None
        or fnat is None
        or not (math.isfinite(ib_rmsd) and math.isfinite(epitope_rmsd) and math.isfinite(fnat))
    ):
        return None, "failed"

    pose_pass = 1 if _passes_interface_pose_gate(ib_rmsd, epitope_rmsd, fnat, max_rmsd) else 0
    if has_clash == 1:
        return pose_pass, "clash"
    if pose_pass == 0:
        return 0, "pose_mismatch"
    return 1, "ok"


def _discover_sample_cif_paths(folder: str, stem_name: str, samples: int, seed: int | None = None) -> list[str]:
    """Find per-sample prediction CIFs written alongside the top prediction CIF for optional diagnostics."""
    if not folder or not os.path.isdir(folder) or not stem_name:
        return []
    found: list[str] = []
    limit = max(1, int(samples))
    for k in range(limit):
        direct = os.path.join(folder, f"{stem_name}_sample{k}.cif")
        if os.path.isfile(direct):
            found.append(direct)
            continue
        if seed is not None:
            seeded = os.path.join(folder, f"{stem_name}_seed{seed}_sample{k}.cif")
            if os.path.isfile(seeded):
                found.append(seeded)
    return found


def _compute_sample_pose_pass_fraction(
    *,
    ref_cif: str,
    sample_cifs: list[str],
    target_indices: tuple[int, ...],
    binder_indices: tuple[int, ...],
    max_rmsd: float,
    pose_gate: bool,
    binder_copies: int = 1,
) -> float | None:
    """Compute diagnostic fraction of diffusion sample CIFs passing the pose gate (never used for gating)."""
    if (
        not sample_cifs
        or not ref_cif
        or not os.path.isfile(ref_cif)
        or not target_indices
        or not binder_indices
        or not pose_gate
        or max_rmsd <= 0.0
    ):
        return None
    evaluated = 0
    passed = 0
    for scif in sample_cifs:
        m = evaluate_mol1_pose(
            ref_cif,
            scif,
            target_indices,
            binder_indices,
            max_rmsd=max_rmsd,
            binder_copies=binder_copies,
        )
        p_pass, _st = classify_mol1_state(
            has_clash=0,
            max_rmsd=max_rmsd,
            pose_gate=pose_gate,
            has_target=True,
            has_reference_cif=True,
            pose_metrics=m,
        )
        if p_pass is not None:
            evaluated += 1
            if p_pass == 1:
                passed += 1
    return (passed / evaluated) if evaluated > 0 else None


def _evaluate_and_classify_pose(
    *,
    spec: Mol1JobSpec,
    pred_cif: str,
    has_clash: int,
    max_rmsd: float,
    pose_gate: bool = True,
    sample_cifs: list[str] | None = None,
) -> tuple[Mol1PoseMetrics, int | None, str, float | None]:
    """Shared pose geometry evaluation + classification path used identically by fresh inference and cache loading."""
    has_target = bool(spec.target_chain_indices)
    has_ref = bool(spec.reference_cif and os.path.isfile(spec.reference_cif))
    if has_target and has_ref:
        metrics = evaluate_mol1_pose(
            spec.reference_cif,
            pred_cif,
            spec.target_chain_indices,
            spec.binder_chain_indices,
            max_rmsd=max_rmsd,
            binder_copies=spec.binder_copies,
        )
    else:
        metrics = Mol1PoseMetrics()

    pose_pass, status = classify_mol1_state(
        has_clash=has_clash,
        max_rmsd=max_rmsd,
        pose_gate=pose_gate,
        has_target=has_target,
        has_reference_cif=has_ref,
        pose_metrics=metrics,
    )
    sample_pass_frac = (
        _compute_sample_pose_pass_fraction(
            ref_cif=spec.reference_cif,
            sample_cifs=sample_cifs or [],
            target_indices=spec.target_chain_indices,
            binder_indices=spec.binder_chain_indices,
            max_rmsd=max_rmsd,
            pose_gate=pose_gate,
            binder_copies=spec.binder_copies,
        )
        if (has_target and has_ref and sample_cifs and status != "failed")
        else None
    )
    return metrics, pose_pass, status, sample_pass_frac


def _write_json_atomic(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    partial = f"{path}.{platform.node()}.{os.getpid()}.{threading.get_ident()}.partial"
    Path(partial).write_text(json.dumps(payload, indent=2, sort_keys=True))
    os.replace(partial, path)


def _resolve_cached_prediction_cif(cached: dict, result_json_path: str, stem_name: str = "") -> str:
    """Resolve `prediction_cif` from a cached manifest, preferring a local copy beside the JSON for relocated campaigns."""
    raw = str(cached.get("prediction_cif") or "").strip()
    mol1_dir = os.path.dirname(os.path.abspath(result_json_path))
    if raw:
        bname = os.path.basename(raw)
        if bname:
            local_cand = os.path.join(mol1_dir, bname)
            if os.path.isfile(local_cand):
                return local_cand
        if os.path.isfile(raw):
            return raw
    raw_pub = cached.get("published_files")
    if isinstance(raw_pub, list):
        for entry in raw_pub:
            name = str(entry or "").strip()
            if not name or os.path.basename(name) != name or not name.endswith(".cif"):
                continue
            if stem_name and _is_stem_owned_cif(stem_name, name):
                cand = os.path.join(mol1_dir, name)
                if os.path.isfile(cand):
                    return cand
    return ""


def _load_cached_result(
    result_json_path: str,
    spec: Mol1JobSpec,
    max_rmsd: float,
    *,
    pose_gate: bool = True,
    min_samples: int = 1,
    seed: int | None = None,
) -> Mol1StateResult | None:
    if not os.path.isfile(result_json_path):
        return None
    try:
        cached = json.loads(Path(result_json_path).read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(cached, dict):
        return None
    if cached.get("job_digest") != spec.job_digest:
        return None
    if cached.get("status") not in _TERMINAL_CACHEABLE_STATUSES:
        return None
    samples_parsed = int(cached.get("samples_parsed") or 0)
    if samples_parsed < max(1, int(min_samples)):
        return None
    stem_name = f"{spec.design}_{spec.state_name}" if spec.state_name else spec.design
    pred_cif = _resolve_cached_prediction_cif(cached, result_json_path, stem_name=stem_name)
    if not pred_cif:
        return None
    i_ptm = _finite_float(cached.get("i_ptm"))
    has_clash = cached.get("has_clash")
    if i_ptm is None or has_clash is None:
        return None

    mol1_dir = os.path.dirname(os.path.abspath(result_json_path))
    sample_cifs = _discover_sample_cif_paths(mol1_dir, stem_name, samples_parsed, seed=seed)
    metrics, pose_pass, status, sample_pass_frac = _evaluate_and_classify_pose(
        spec=spec,
        pred_cif=pred_cif,
        has_clash=int(has_clash),
        max_rmsd=max_rmsd,
        pose_gate=pose_gate,
        sample_cifs=sample_cifs,
    )
    if status == "failed":
        return None

    combined_warnings = tuple(dict.fromkeys((*tuple(cached.get("warnings") or ()), *metrics.warnings)))
    return Mol1StateResult(
        design=spec.design,
        state_name=spec.state_name,
        status=status,
        job_digest=spec.job_digest,
        i_ptm=i_ptm,
        best_i_ptm=_finite_float(cached.get("best_i_ptm")),
        ptm=_finite_float(cached.get("ptm")),
        i_pae_min=_finite_float(cached.get("i_pae_min")),
        binder_plddt=_finite_float(cached.get("binder_plddt")),
        has_clash=int(has_clash),
        ranking_score=_finite_float(cached.get("ranking_score")),
        pose_rmsd=metrics.pose_rmsd,
        ib_rmsd=metrics.ib_rmsd,
        epitope_rmsd=metrics.epitope_rmsd,
        fnat=metrics.fnat,
        contact_precision=metrics.contact_precision,
        ref_contacts=metrics.ref_contacts,
        pose_pass=pose_pass,
        sample_pose_pass_fraction=sample_pass_frac,
        samples_parsed=samples_parsed,
        prediction_cif=pred_cif,
        warnings=combined_warnings,
    )


def load_cached_mol1_job(
    spec: Mol1JobSpec,
    out_dir: str,
    max_rmsd: float = DEFAULT_MOL1_MAX_RMSD,
    *,
    pose_gate: bool = True,
    min_samples: int = 1,
    seed: int | None = None,
) -> Mol1StateResult | None:
    """Return a valid cached `Mol1StateResult` re-evaluated under the current pose gate without invoking `cf-af3`."""
    stem_name = f"{spec.design}_{spec.state_name}" if spec.state_name else spec.design
    result_json_path = os.path.join(out_dir, f"{stem_name}_mol1_result.json")
    if not os.path.isfile(result_json_path):
        return None
    lock_path = os.path.join(out_dir, f".{stem_name}.lock")
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        return _load_cached_result(
            result_json_path,
            spec,
            max_rmsd,
            pose_gate=pose_gate,
            min_samples=min_samples,
            seed=seed,
        )
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(lock_fd)


def _terminate_process_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except OSError:
        try:
            proc.terminate()
        except OSError:
            pass
    try:
        proc.wait(timeout=3.0)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        pass


def _run_subprocess_pgrp(
    cmd: list[str],
    *,
    env: dict[str, str],
    timeout_seconds: int,
) -> tuple[int, str, str]:
    """Run `cmd` in its own session/process group so timeout or interrupt kills child GPU processes cleanly."""
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_seconds)
        return int(proc.returncode or 0), stdout or "", stderr or ""
    except BaseException:
        _terminate_process_group(proc)
        raise


def _is_stem_owned_cif(stem_name: str, filename: str) -> bool:
    if filename == f"{stem_name}.cif":
        return True
    return bool(re.match(rf"^{re.escape(stem_name)}\.[0-9a-f]{{12}}_\d+_\d{{9}}\.cif$", filename))


def _publish_work_outputs(work_dir: str, out_dir: str, stem_name: str, target_cif_path: str) -> set[str]:
    """Publish verified outputs from `work_dir` into `out_dir` without clobbering any prior published CIF."""
    work_cif_name = f"{stem_name}.cif"
    published_names: set[str] = {os.path.basename(target_cif_path)}
    for entry in os.scandir(work_dir):
        if not entry.is_file():
            continue
        if entry.name == work_cif_name:
            os.replace(entry.path, target_cif_path)
        else:
            os.replace(entry.path, os.path.join(out_dir, entry.name))
            published_names.add(entry.name)
    return published_names


def _cleanup_superseded_outputs(
    out_dir: str,
    stem_name: str,
    keep_cif_path: str,
    prev_cif_path: str = "",
    keep_names: set[str] | None = None,
    prev_published_names: tuple[str, ...] | list[str] | set[str] | None = None,
) -> None:
    """Remove superseded CIFs and previously published manifest files strictly owned by `stem_name` AFTER JSON commit."""
    keep_real = os.path.realpath(keep_cif_path)
    out_real = os.path.realpath(out_dir)
    kept = set(keep_names or {os.path.basename(keep_cif_path)})
    if prev_cif_path:
        prev_real = os.path.realpath(prev_cif_path)
        if (
            prev_real != keep_real
            and os.path.dirname(prev_real) == out_real
            and _is_stem_owned_cif(stem_name, os.path.basename(prev_real))
        ):
            try:
                os.unlink(prev_cif_path)
            except OSError:
                pass
    for fname in (prev_published_names or ()):
        name = str(fname or "").strip()
        if not name or os.path.basename(name) != name or name in kept or name.endswith("_mol1_result.json"):
            continue
        candidate = os.path.join(out_dir, name)
        cand_real = os.path.realpath(candidate)
        if cand_real != keep_real and os.path.dirname(cand_real) == out_real and os.path.isfile(candidate):
            try:
                os.unlink(candidate)
            except OSError:
                pass
    try:
        entries = list(os.scandir(out_dir))
    except OSError:
        return
    for entry in entries:
        if not entry.is_file() or entry.name in kept:
            continue
        if _is_stem_owned_cif(stem_name, entry.name) and os.path.realpath(entry.path) != keep_real:
            try:
                os.unlink(entry.path)
            except OSError:
                pass


def is_tpu_mol1_target(env: dict[str, str] | None = None) -> bool:
    """Return True when Mol-1 should target Google Cloud TPU (including CPU-only TPU parent)."""
    from bindcraft import _tpu

    mapping = os.environ if env is None else env
    if str(mapping.get("TC2_MOL1_FORCE_CPU", "")).strip().lower() in {"1", "yes", "true", "on"}:
        return False
    platforms = _tpu._platform_selector_tokens(mapping)
    if any(platform not in ("cpu", "tpu") for platform in platforms):
        return False
    if str(mapping.get("BINDCRAFT_TPU_PARENT_CHIPS") or "").strip() or _tpu.tpu_requested(env):
        return True
    # Standalone scripts can reserve the TPU for children without CLI parent markers.
    return bool(platforms) and _tpu.tpu_present(env)


def _prepare_mol1_subprocess_env(gpu_device: str | None) -> dict[str, str]:
    """Build subprocess env for `cf-af3`, restoring TPU PJRT access when launched from a CPU-only TPU parent."""
    env = dict(os.environ)
    if is_tpu_mol1_target():
        env.pop("CUDA_VISIBLE_DEVICES", None)
        orig_jp = env.pop("BINDCRAFT_TPU_PARENT_ORIG_JAX_PLATFORMS", None)
        if orig_jp == "__UNSET__":
            env.pop("JAX_PLATFORMS", None)
        elif orig_jp:
            env["JAX_PLATFORMS"] = orig_jp
        if str(env.get("JAX_PLATFORM_NAME") or "").strip().lower() == "cpu":
            env.pop("JAX_PLATFORM_NAME")
            env.setdefault("JAX_PLATFORMS", "tpu")
        if str(env.get("JAX_PLATFORMS") or "").strip().lower() == "cpu":
            env["JAX_PLATFORMS"] = "tpu"
        for marker in (
            "BINDCRAFT_TPU_PARENT_CHIPS",
            "BINDCRAFT_TPU_PARENT_RESOLVED",
            "BINDCRAFT_TPU_SINGLE_CHIP_RESOLVED",
        ):
            env.pop(marker, None)
        env.setdefault("JAX_COMPILATION_CACHE_DIR", os.path.expanduser("~/.cache/turbocraft2/mol1_tpu_xla"))
        if gpu_device is not None:
            env["TPU_VISIBLE_CHIPS"] = str(gpu_device)
            env["TPU_CHIPS_PER_HOST_BOUNDS"] = "1,1,1"
            env["TPU_HOST_BOUNDS"] = "1,1,1"
        return env
    if gpu_device is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_device)
    return env


def _read_existing_valid_manifest(result_json_path: str, stem_name: str) -> tuple[str, tuple[str, ...]]:
    if not os.path.isfile(result_json_path):
        return "", ()
    try:
        prev = json.loads(Path(result_json_path).read_text())
        if isinstance(prev, dict) and prev.get("status") in _TERMINAL_CACHEABLE_STATUSES:
            prev_cif = _resolve_cached_prediction_cif(prev, result_json_path, stem_name=stem_name)
            raw_pub = prev.get("published_files")
            prev_pub = tuple(str(x) for x in raw_pub) if isinstance(raw_pub, list) else ()
            if prev_cif:
                return prev_cif, prev_pub
    except (OSError, ValueError):
        pass
    return "", ()


def _write_mol1_failure(
    spec: Mol1JobSpec,
    result_json_path: str,
    stem_name: str,
    status: str,
    error: str,
) -> Mol1StateResult:
    res = Mol1StateResult(
        design=spec.design,
        state_name=spec.state_name,
        status=status,
        job_digest=spec.job_digest,
        error=error,
        warnings=spec.warnings,
    )
    if not _read_existing_valid_manifest(result_json_path, stem_name)[0]:
        _write_json_atomic(result_json_path, asdict(res))
    return res


def _finalize_mol1_work_dir(
    spec: Mol1JobSpec,
    out_dir: str,
    work_dir: str,
    work_cif: str,
    result_json_path: str,
    stem_name: str,
    *,
    samples: int,
    seed: int,
    max_rmsd: float,
    pose_gate: bool,
) -> Mol1StateResult:
    """Validate cf-af3 artifacts in `work_dir`, apply pose gate, and atomically publish outputs."""
    def _fail(status: str, error: str) -> Mol1StateResult:
        return _write_mol1_failure(spec, result_json_path, stem_name, status, error)

    top_summary_path, sample_summary_paths = _discover_sample_summary_paths(work_cif, samples, seed)
    if not os.path.isfile(work_cif) or len(sample_summary_paths) != int(samples):
        return _fail(
            "failed",
            f"cf-af3 exited 0 but expected .cif and {samples} sample summary JSON(s); found {len(sample_summary_paths)}",
        )

    binder_lens = tuple(len(s) for s in spec.binder_sequences)
    parsed_samples: list[dict[str, float | int | None]] = []
    for spath in sample_summary_paths:
        try:
            sdata = json.loads(Path(spath).read_text())
            parsed_samples.append(
                parse_single_summary_confidences(
                    sdata, spec.target_chain_indices, spec.binder_chain_indices, binder_lens
                )
            )
        except (OSError, ValueError) as exc:
            return _fail("failed", f"corrupt cf-af3 summary JSON {os.path.basename(spath)}: {exc}")

    top_parsed = parsed_samples[0]
    if top_summary_path and os.path.isfile(top_summary_path):
        try:
            top_parsed = parse_single_summary_confidences(
                json.loads(Path(top_summary_path).read_text()),
                spec.target_chain_indices,
                spec.binder_chain_indices,
                binder_lens,
            )
        except (OSError, ValueError) as exc:
            return _fail("failed", f"corrupt top summary JSON: {exc}")

    all_i_ptms = [float(p["i_ptm"]) for p in parsed_samples if p.get("i_ptm") is not None]
    if len(all_i_ptms) != int(samples):
        return _fail(
            "failed",
            f"incomplete interface ipTM across samples ({len(all_i_ptms)}/{samples} valid)",
        )
    if top_parsed.get("has_clash") is None:
        return _fail("failed", "cf-af3 summary_confidences.json missing explicit has_clash field")

    def _mean_field(key: str) -> float | None:
        vals = [float(p[key]) for p in parsed_samples if p.get(key) is not None]
        return statistics.fmean(vals) if vals else None

    mean_i_ptm = statistics.fmean(all_i_ptms)
    best_i_ptm = max(all_i_ptms)
    has_clash = int(top_parsed["has_clash"])
    ranking_score = (
        float(top_parsed["ranking_score"])
        if top_parsed.get("ranking_score") is not None
        else _mean_field("ranking_score")
    )

    sample_cifs = _discover_sample_cif_paths(work_dir, stem_name, samples, seed=seed)
    pose_metrics, pose_pass, status, sample_pass_frac = _evaluate_and_classify_pose(
        spec=spec,
        pred_cif=work_cif,
        has_clash=has_clash,
        max_rmsd=max_rmsd,
        pose_gate=pose_gate,
        sample_cifs=sample_cifs,
    )
    if status == "failed":
        detail = pose_metrics.structure_error or "unable to compute pose geometry against reference CIF"
        return _fail("failed", detail)

    prev_cif, prev_published = _read_existing_valid_manifest(result_json_path, stem_name)
    pub_tag = f"{spec.job_digest[:12]}_{os.getpid()}_{time.time_ns() % 1_000_000_000:09d}"
    out_cif = os.path.join(out_dir, f"{stem_name}.{pub_tag}.cif")
    published_names = _publish_work_outputs(work_dir, out_dir, stem_name, out_cif)
    combined_warnings = tuple(dict.fromkeys((*spec.warnings, *pose_metrics.warnings)))
    res = Mol1StateResult(
        design=spec.design,
        state_name=spec.state_name,
        status=status,
        job_digest=spec.job_digest,
        i_ptm=mean_i_ptm,
        best_i_ptm=best_i_ptm,
        ptm=_mean_field("ptm"),
        i_pae_min=_mean_field("i_pae_min"),
        binder_plddt=_mean_field("binder_plddt"),
        has_clash=has_clash,
        ranking_score=ranking_score,
        pose_rmsd=pose_metrics.pose_rmsd,
        ib_rmsd=pose_metrics.ib_rmsd,
        epitope_rmsd=pose_metrics.epitope_rmsd,
        fnat=pose_metrics.fnat,
        contact_precision=pose_metrics.contact_precision,
        ref_contacts=pose_metrics.ref_contacts,
        pose_pass=pose_pass,
        sample_pose_pass_fraction=sample_pass_frac,
        samples_parsed=len(parsed_samples),
        prediction_cif=out_cif,
        warnings=combined_warnings,
    )
    payload = {**asdict(res), "published_files": sorted(published_names)}
    _write_json_atomic(result_json_path, payload)
    _cleanup_superseded_outputs(
        out_dir,
        stem_name,
        out_cif,
        prev_cif,
        keep_names=published_names,
        prev_published_names=prev_published,
    )
    return res


def run_mol1_job(
    spec: Mol1JobSpec,
    out_dir: str,
    *,
    binary: str,
    recycles: int = DEFAULT_MOL1_RECYCLES,
    samples: int = DEFAULT_MOL1_SAMPLES,
    steps: int = DEFAULT_MOL1_STEPS,
    seed: int = DEFAULT_MOL1_SEED,
    max_rmsd: float = DEFAULT_MOL1_MAX_RMSD,
    pose_gate: bool = True,
    no_fp8: bool = False,
    weights_dir: str = "",
    rescore: bool = False,
    timeout_seconds: int = DEFAULT_MOL1_TIMEOUT_SECONDS,
    gpu_device: str | None = None,
    memory_gb: int | None = None,
) -> Mol1StateResult:
    """Execute one isolated `cf-af3 --model=mol1` prediction, validate sample completeness, and apply the pose gate."""
    os.makedirs(out_dir, exist_ok=True)
    stem_name = f"{spec.design}_{spec.state_name}" if spec.state_name else spec.design
    result_json_path = os.path.join(out_dir, f"{stem_name}_mol1_result.json")

    lock_path = os.path.join(out_dir, f".{stem_name}.lock")
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        if not rescore:
            cached = _load_cached_result(
                result_json_path,
                spec,
                max_rmsd,
                pose_gate=pose_gate,
                min_samples=samples,
                seed=seed,
            )
            if cached is not None:
                return cached

        work_dir = tempfile.mkdtemp(prefix=f".tmp_{stem_name}_", dir=out_dir)
        try:
            work_cif = os.path.join(work_dir, f"{stem_name}.cif")
            job_json_path = ""
            if spec.cyclize_peptide:
                job_json_path = os.path.join(work_dir, f"{stem_name}_job.json")
                _write_json_atomic(job_json_path, build_cyclic_job_json(spec, seed))

            cmd = build_cf_af3_command(
                binary,
                spec,
                work_cif,
                recycles=recycles,
                samples=samples,
                steps=steps,
                seed=seed,
                no_fp8=no_fp8,
                weights_dir=weights_dir,
                job_json_path=job_json_path,
                memory_gb=memory_gb,
            )
            env = _prepare_mol1_subprocess_env(gpu_device)

            try:
                rc, proc_stdout, proc_stderr = _run_subprocess_pgrp(
                    cmd,
                    env=env,
                    timeout_seconds=timeout_seconds,
                )
            except subprocess.TimeoutExpired:
                return _write_mol1_failure(spec, result_json_path, stem_name, "failed", f"cf-af3 timed out after {timeout_seconds}s")
            except OSError as exc:
                return _write_mol1_failure(spec, result_json_path, stem_name, "failed", f"failed to launch cf-af3: {exc}")

            if rc != 0:
                err_text = (proc_stderr or proc_stdout or f"exit code {rc}").strip()
                status = "deferred" if is_memory_refusal(proc_stderr, proc_stdout) else "failed"
                return _write_mol1_failure(spec, result_json_path, stem_name, status, err_text[-500:])

            return _finalize_mol1_work_dir(
                spec,
                out_dir,
                work_dir,
                work_cif,
                result_json_path,
                stem_name,
                samples=samples,
                seed=seed,
                max_rmsd=max_rmsd,
                pose_gate=pose_gate,
            )
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(lock_fd)


def run_mol1_batch_tpu(
    specs: list[Mol1JobSpec],
    out_dir: str,
    *,
    binary: str,
    recycles: int = DEFAULT_MOL1_RECYCLES,
    samples: int = DEFAULT_MOL1_SAMPLES,
    steps: int = DEFAULT_MOL1_STEPS,
    seed: int = DEFAULT_MOL1_SEED,
    max_rmsd: float = DEFAULT_MOL1_MAX_RMSD,
    pose_gate: bool = True,
    no_fp8: bool = False,
    weights_dir: str = "",
    rescore: bool = False,
    timeout_seconds: int = DEFAULT_MOL1_TIMEOUT_SECONDS,
    tpu_chip: str | None = None,
    memory_gb: int | None = None,
) -> list[Mol1StateResult]:
    """Execute multiple Mol-1 jobs in one persistent TPU `cf-af3 --batch` process (HBM-resident weights)."""
    if not specs:
        return []
    if len(specs) == 1:
        return [
            run_mol1_job(
                specs[0],
                out_dir,
                binary=binary,
                recycles=recycles,
                samples=samples,
                steps=steps,
                seed=seed,
                max_rmsd=max_rmsd,
                pose_gate=pose_gate,
                no_fp8=no_fp8,
                weights_dir=weights_dir,
                rescore=rescore,
                timeout_seconds=timeout_seconds,
                gpu_device=tpu_chip,
                memory_gb=memory_gb,
            )
        ]

    os.makedirs(out_dir, exist_ok=True)
    results: list[Mol1StateResult | None] = [None] * len(specs)
    pending: list[tuple[int, Mol1JobSpec, str, str, str, str, list[str]]] = []
    lock_fds: list[int] = []
    batch_dir = tempfile.mkdtemp(prefix=".tmp_mol1_tpu_batch_", dir=out_dir)
    try:
        for idx, spec in enumerate(specs):
            stem_name = f"{spec.design}_{spec.state_name}" if spec.state_name else spec.design
            result_json_path = os.path.join(out_dir, f"{stem_name}_mol1_result.json")
            lock_path = os.path.join(out_dir, f".{stem_name}.lock")
            lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
            lock_fds.append(lock_fd)
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            if not rescore:
                cached = _load_cached_result(
                    result_json_path,
                    spec,
                    max_rmsd,
                    pose_gate=pose_gate,
                    min_samples=samples,
                    seed=seed,
                )
                if cached is not None:
                    results[idx] = cached
                    continue
            work_dir = tempfile.mkdtemp(prefix=f".tmp_{stem_name}_", dir=out_dir)
            work_cif = os.path.join(work_dir, f"{stem_name}.cif")
            job_json_path = ""
            if spec.cyclize_peptide:
                job_json_path = os.path.join(work_dir, f"{stem_name}_job.json")
                _write_json_atomic(job_json_path, build_cyclic_job_json(spec, seed))
            full_cmd = build_cf_af3_command(
                binary,
                spec,
                work_cif,
                recycles=recycles,
                samples=samples,
                steps=steps,
                seed=seed,
                no_fp8=no_fp8,
                weights_dir=weights_dir,
                job_json_path=job_json_path,
                memory_gb=memory_gb,
            )
            # Strip binary, --model=mol1, and --out=<work_cif>; outer command passes --model/--batch and line[0] sets out.
            line_args = [tok for tok in full_cmd[2:] if not tok.startswith("--out=")]
            pending.append((idx, spec, stem_name, result_json_path, work_dir, work_cif, line_args))

        if pending:
            batch_file = os.path.join(batch_dir, "batch.txt")
            lines = [
                " ".join(shlex.quote(tok) for tok in (work_cif, *line_args))
                for _idx, _spec, _stem, _rjp, _wd, work_cif, line_args in pending
            ]
            Path(batch_file).write_text("\n".join(lines) + "\n", encoding="utf-8")
            cmd = [
                binary,
                "--model=mol1",
                f"--batch={batch_file}",
                f"--recycles={int(recycles)}",
                f"--samples={int(samples)}",
                f"--steps={int(steps)}",
            ]
            if no_fp8:
                cmd.append("--no-fp8")
            if weights_dir:
                cmd.append(f"--weights-dir={weights_dir}")
            if memory_gb is not None and int(memory_gb) > 0:
                cmd.append(f"--memory={int(memory_gb)}")
            env = _prepare_mol1_subprocess_env(tpu_chip)
            batch_timeout = min(14400, max(int(timeout_seconds), int(timeout_seconds) * len(pending)))
            batch_err = ""
            batch_rc = 0
            batch_mem_refusal = False
            try:
                batch_rc, proc_stdout, proc_stderr = _run_subprocess_pgrp(
                    cmd,
                    env=env,
                    timeout_seconds=batch_timeout,
                )
                if batch_rc != 0:
                    batch_err = (proc_stderr or proc_stdout or f"exit code {batch_rc}").strip()[-500:]
                    batch_mem_refusal = is_memory_refusal(proc_stderr, proc_stdout)
            except subprocess.TimeoutExpired:
                batch_rc = 1
                batch_err = f"cf-af3 --batch timed out after {batch_timeout}s"
            except OSError as exc:
                batch_rc = 1
                batch_err = f"failed to launch cf-af3 --batch: {exc}"

            for idx, spec, stem_name, result_json_path, work_dir, work_cif, _line_args in pending:
                if not os.path.isfile(work_cif):
                    status = "deferred" if batch_mem_refusal else "failed"
                    msg = batch_err or f"cf-af3 --batch exited {batch_rc} without producing {os.path.basename(work_cif)}"
                    results[idx] = _write_mol1_failure(spec, result_json_path, stem_name, status, msg)
                else:
                    results[idx] = _finalize_mol1_work_dir(
                        spec,
                        out_dir,
                        work_dir,
                        work_cif,
                        result_json_path,
                        stem_name,
                        samples=samples,
                        seed=seed,
                        max_rmsd=max_rmsd,
                        pose_gate=pose_gate,
                    )
    finally:
        for _idx, _spec, _stem, _rjp, work_dir, _wc, _la in pending:
            shutil.rmtree(work_dir, ignore_errors=True)
        shutil.rmtree(batch_dir, ignore_errors=True)
        for fd in lock_fds:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    return [r for r in results if r is not None]


def _fmt_metric(value: float | int | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if not math.isfinite(value):
        return ""
    rounded = round(float(value), 3 if abs(value) <= 1.0 else 2)
    return f"{rounded:g}"


def aggregate_design_mol1_results(
    state_results: dict[str, Mol1StateResult],
    ordered_target_names: list[str],
    detarget_names: set[str] | frozenset[str] = frozenset(),
) -> dict[str, str]:
    """Format per-target Mol-1 results into BindCraft2-compatible CSV row columns."""
    if not ordered_target_names:
        ordered_target_names = list(state_results.keys()) or [""]

    positive_names = [name for name in ordered_target_names if name not in detarget_names] or list(ordered_target_names)
    positive_results = [state_results.get(name) for name in positive_names]

    statuses = [r.status if r is not None else "deferred" for r in positive_results]
    if any(s == "deferred" for s in statuses):
        overall_status = "deferred"
    elif any(s == "failed" for s in statuses):
        overall_status = "failed"
    elif any(s == "clash" for s in statuses):
        overall_status = "clash"
    elif any(s == "pose_mismatch" for s in statuses):
        overall_status = "pose_mismatch"
    elif any(s == "unverified_pose" for s in statuses):
        overall_status = "unverified_pose"
    else:
        overall_status = "ok"

    pose_passes = [r.pose_pass for r in positive_results if r is not None and r.pose_pass is not None]
    if overall_status in ("deferred", "failed", "unverified_pose") or not pose_passes:
        overall_pose_pass = ""
    elif len(pose_passes) == len(positive_results) and all(p == 1 for p in pose_passes):
        overall_pose_pass = "1"
    else:
        overall_pose_pass = "0"

    def _join_field(attr: str) -> str:
        if len(ordered_target_names) <= 1:
            r = state_results.get(ordered_target_names[0])
            return _fmt_metric(getattr(r, attr, None) if r is not None else None)
        return ";".join(
            _fmt_metric(getattr(state_results.get(name), attr, None) if state_results.get(name) is not None else None)
            for name in ordered_target_names
        )

    return {
        "Mol1_Status": overall_status,
        "Mol1_i_pTM": _join_field("i_ptm"),
        "Mol1_Best_i_pTM": _join_field("best_i_ptm"),
        "Mol1_iB_RMSD": _join_field("ib_rmsd"),
        "Mol1_Epitope_RMSD": _join_field("epitope_rmsd"),
        "Mol1_Fnat": _join_field("fnat"),
        "Mol1_Contact_Precision": _join_field("contact_precision"),
        "Mol1_Ref_Contacts": _join_field("ref_contacts"),
        "Mol1_Pose_RMSD": _join_field("pose_rmsd"),
        "Mol1_Pose_Pass": overall_pose_pass,
        "Mol1_i_pAE_min": _join_field("i_pae_min"),
        "Mol1_Binder_pLDDT": _join_field("binder_plddt"),
        "Mol1_pTM": _join_field("ptm"),
        "Mol1_has_clash": _join_field("has_clash"),
        "Mol1_Ranking_Score": _join_field("ranking_score"),
    }


def mol1_row_sort_key(
    row: dict,
    *,
    on_target_mean_fn,
    bc2_metric: str = "i_pDAE",
) -> tuple:
    """Four-tier sort key for Mol-1 ranking inside `3_Ranked/!_Ranked.csv` (and candidate tables).

    Tier 0: Pose-verified & clash-free (`ok`)
    Tier 1: Clash-free but pose unverified due to missing reference CIF (`unverified_pose`)
    Tier 2: Disqualified (`pose_mismatch` or `clash`) — strictly below qualified designs
    Tier 3: Deferred / failed / unscored — at bottom in BC2 `i_pDAE` order
    """
    status = str(row.get("Mol1_Status") or "").strip().lower()
    mol1_iptm = on_target_mean_fn(row, "Mol1_i_pTM")
    mol1_best = on_target_mean_fn(row, "Mol1_Best_i_pTM")
    bc2_val = on_target_mean_fn(row, bc2_metric)
    design = str(row.get("design") or "")

    iptm_key = -mol1_iptm if mol1_iptm is not None else math.inf
    best_key = -mol1_best if mol1_best is not None else math.inf
    bc2_key = -bc2_val if bc2_val is not None else math.inf

    if status == "ok" and mol1_iptm is not None:
        return (0, iptm_key, best_key, bc2_key, design)
    if status == "unverified_pose" and mol1_iptm is not None:
        return (1, iptm_key, best_key, bc2_key, design)
    if status in ("pose_mismatch", "clash"):
        return (2, iptm_key, best_key, bc2_key, design)
    return (3, bc2_key, iptm_key, best_key, design)


def has_mol1_scores(rows: list[dict]) -> bool:
    return any(
        str(row.get("Mol1_Status") or "").strip() or str(row.get("Mol1_i_pTM") or "").strip()
        for row in rows
    )
