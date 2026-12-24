# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
# Governed by the Ariax Bio Source-Available License 1.0 (see LICENSE).

"""Minimal pre-JAX Cloud TPU detection & chip-visibility helpers.

Intentionally stdlib-only and NEVER imports JAX so CLI startup, allocator
configuration, compile-cache namespacing, and multi-chip worker launchers can
inspect TPU environments without initializing PJRT / libtpu.
"""
from __future__ import annotations

import glob
import os
import re
from collections.abc import Mapping

_ACCEL_TYPE_RE = re.compile(r"^v(\d+)([a-z]*)-(\d+)$", re.IGNORECASE)
_TPU_ENV_KEYS = ("TPU_ACCELERATOR_TYPE", "TPU_LIBRARY_PATH", "XRT_TPU_CONFIG", "TPU_VISIBLE_CHIPS")
_TPU_PCI_VENDOR = "0x1ae0"
_TPU_PCI_CLASS_PREFIXES = ("0x12", "0xff")


def _platform_selector_tokens(mapping: Mapping[str, str]) -> list[str]:
    for key in ("JAX_PLATFORMS", "JAX_PLATFORM_NAME"):
        raw = str(mapping.get(key, "") or "").strip().lower()
        if not raw:
            continue
        tokens = [tok.strip() for tok in raw.split(",") if tok.strip()]
        if tokens:
            return tokens
    return []


def _vfio_tpu_chip_indices() -> list[str]:
    """Enumerate Google TPU chips exposed via Linux VFIO sysfs without importing JAX."""
    indices: list[int] = []
    try:
        entries = glob.glob("/sys/class/vfio-dev/vfio*")
    except OSError:
        return []
    for entry in entries:
        base = os.path.basename(entry)
        suffix = base[4:]
        if not suffix.isdigit():
            continue
        try:
            with open(os.path.join(entry, "device", "vendor"), encoding="utf-8") as fh:
                vendor = fh.read().strip().lower()
        except OSError:
            continue
        if vendor != _TPU_PCI_VENDOR:
            continue
        class_path = os.path.join(entry, "device", "class")
        try:
            with open(class_path, encoding="utf-8") as fh:
                pci_class = fh.read().strip().lower()
        except OSError:
            pci_class = ""
        if pci_class and not pci_class.startswith(_TPU_PCI_CLASS_PREFIXES):
            continue
        indices.append(int(suffix))
    return [str(idx) for idx in sorted(set(indices))[:8]]


def _local_tpu_chip_indices() -> list[str]:
    """Enumerate local host TPU device files (/dev/accel* or Google VFIO TPUs)."""
    accel_indices: list[int] = []
    try:
        for path in glob.glob("/dev/accel*"):
            suffix = os.path.basename(path)[5:]
            if suffix.isdigit():
                accel_indices.append(int(suffix))
    except OSError:
        pass
    if accel_indices:
        return [str(idx) for idx in sorted(set(accel_indices))[:8]]
    return _vfio_tpu_chip_indices()


def _has_tpu_device_files() -> bool:
    if os.path.exists("/dev/accel0"):
        return True
    if _vfio_tpu_chip_indices():
        return True
    try:
        vfio = glob.glob("/dev/vfio/*")
        if any(os.path.basename(p).isdigit() for p in vfio):
            # Only treat anonymous /dev/vfio/<n> as TPU when paired with libtpu or TPU env markers.
            if any(os.environ.get(k, "").strip() for k in _TPU_ENV_KEYS):
                return True
    except OSError:
        pass
    return False


def tpu_requested(env: Mapping[str, str] | None = None) -> bool:
    """Return True when Cloud TPU is selected or present without importing JAX."""
    mapping = os.environ if env is None else env
    tokens = _platform_selector_tokens(mapping)
    if tokens:
        return "tpu" in tokens
    return tpu_present(env)


def tpu_present(env: Mapping[str, str] | None = None) -> bool:
    """Look for TPU markers independently of the parent process's JAX backend."""
    mapping = os.environ if env is None else env
    if any(str(mapping.get(k, "") or "").strip() for k in _TPU_ENV_KEYS):
        return True
    if env is None:
        return _has_tpu_device_files()
    return False


def tpu_accelerator_name(env: Mapping[str, str] | None = None) -> str | None:
    """Return normalized TPU accelerator type (e.g. 'v5e-1', 'v6e-8') or 'tpu'."""
    mapping = os.environ if env is None else env
    raw = str(mapping.get("TPU_ACCELERATOR_TYPE", "") or "").strip().lower()
    if raw:
        return re.sub(r"[^a-z0-9._-]+", "-", raw).strip("-") or "tpu"
    if tpu_requested(env):
        return "tpu"
    return None


def _chip_count_from_accelerator_type(raw_type: str) -> int | None:
    """Parse local host chip count from TPU_ACCELERATOR_TYPE.

    Notes:
      - v5e / v6e (1 TensorCore per chip): v5e-1 -> 1, v5e-4 -> 4, v5e-8 -> 8,
        v6e-1 -> 1, v6e-4 -> 4, v6e-8 -> 8 (capped at 8 chips/host).
      - v4 / v5p (2 TensorCores per chip in slice naming): v4-8 -> 4 chips/host,
        v5p-8 -> 4 chips/host (capped at 4 chips/host).
    """
    m = _ACCEL_TYPE_RE.match(raw_type.strip().lower())
    if not m:
        return None
    gen = int(m.group(1))
    suffix_kind = m.group(2)
    count = int(m.group(3))
    if count <= 0:
        return None
    if gen >= 5 and suffix_kind == "e":
        # v5e, v6e: 1 core/chip, up to 8 chips per single host.
        return min(count, 8)
    if (gen == 4 and suffix_kind == "") or (gen == 5 and suffix_kind == "p"):
        # v4, v5p: 2 cores/chip in slice notation (e.g. v4-8 / v5p-8 == 4 chips/host).
        return max(1, min(count // 2 if count >= 2 else 1, 4))
    return min(count, 8)


def _reconcile_chip_count(expected_count: int, local_chips: list[str]) -> list[str]:
    """Reconcile env-derived chip count against locally observed device files without overstating slices."""
    if expected_count <= 0:
        return []
    if local_chips:
        if len(local_chips) <= expected_count:
            return local_chips
        return local_chips[:expected_count]
    return [str(i) for i in range(expected_count)]


def resolve_tpu_chip_selection(chips: list[str], selector: str | int | list | tuple | None) -> tuple[list[str], list[str]]:
    """Resolve user TPU chip selector against visible physical chips.

    Returns ``(selected_physical_chips, missing_tokens)``.
    Disambiguates overlapping logical ordinals vs physical chip IDs (e.g.
    ``TPU_VISIBLE_CHIPS=1,2,3`` with ``gpu_ids=0,2``):
      - If all requested tokens are visible physical IDs and at least one is not a
        valid logical ordinal, interpret all tokens as physical chip IDs.
      - Otherwise prefer logical ordinals (matching ``CUDA_VISIBLE_DEVICES``
        semantics) and fall back to physical chip IDs for out-of-range tokens
        such as ``chips=['4','5','6','7']`` with ``selector='5,7'``.
    """
    if selector in (None, "", "all"):
        return list(chips), []
    named = selector.split(",") if isinstance(selector, str) else selector if isinstance(selector, (list, tuple)) else [selector]
    requested = [str(device).strip() for device in named if str(device).strip()]
    if not requested:
        return list(chips), []
    ordinal_map = {str(i): chip for i, chip in enumerate(chips)}
    physical_map = {chip: chip for chip in chips}
    all_physical = all(tok in physical_map for tok in requested)
    all_ordinal = all(tok in ordinal_map for tok in requested)
    if all_physical and not all_ordinal:
        aliases = ordinal_map | physical_map
    else:
        aliases = physical_map | ordinal_map
    missing = [tok for tok in requested if tok not in aliases]
    selected = list(dict.fromkeys(aliases[tok] for tok in requested if tok in aliases))
    return selected, missing


def visible_tpu_chips(env: Mapping[str, str] | None = None) -> list[str]:
    """Enumerate chips only when this process requests a TPU backend."""
    return discover_tpu_chips(env) if tpu_requested(env) else []


def discover_tpu_chips(env: Mapping[str, str] | None = None) -> list[str]:
    """Enumerate visible chips for a confirmed TPU target, including a child process.

    Precedence:
      1. Explicit `TPU_VISIBLE_CHIPS` (comma-separated chip indices).
      2. `TPU_ACCELERATOR_TYPE` suffix reconciled against locally observed device
         files (preserves Colab `v5e-1` with `TPU_CHIPS_PER_HOST_BOUNDS=2,2,1`
         while never overstating sliced hosts that expose fewer VFIO/accel files).
      3. `TPU_CHIPS_PER_HOST_BOUNDS` product (only when accelerator type is absent),
         likewise reconciled against local device files when `env is None`.
      4. Local TPU device files (`/dev/accel*` or Google `0x1ae0` VFIO sysfs entries,
         only when `env is None`, because Cloud TPU VMs omit `TPU_ACCELERATOR_TYPE`
         and `TPU_CHIPS_PER_HOST_BOUNDS` by default).
      5. ['0'] for a confirmed TPU target with unknown topology.
    """
    mapping = os.environ if env is None else env
    raw_vis = str(mapping.get("TPU_VISIBLE_CHIPS", "") or "").strip()
    if raw_vis:
        chips: list[str] = []
        for tok in raw_vis.split(","):
            t = tok.strip()
            if not t:
                continue
            if t not in chips:
                chips.append(t)
        return chips
    local_chips = _local_tpu_chip_indices() if env is None else []
    accel_type = str(mapping.get("TPU_ACCELERATOR_TYPE", "") or "").strip()
    if accel_type:
        n = _chip_count_from_accelerator_type(accel_type)
        if n is not None:
            return _reconcile_chip_count(n, local_chips)
    bounds = str(mapping.get("TPU_CHIPS_PER_HOST_BOUNDS", "") or "").strip()
    if bounds:
        try:
            parts = [int(p.strip()) for p in bounds.split(",") if p.strip()]
            if parts and all(p > 0 for p in parts):
                prod = 1
                for p in parts:
                    prod *= p
                if 1 <= prod <= 8:
                    return _reconcile_chip_count(prod, local_chips)
        except ValueError:
            pass
    if local_chips:
        return local_chips
    return ["0"]
