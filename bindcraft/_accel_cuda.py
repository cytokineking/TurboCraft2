# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
# Governed by the Ariax Bio Source-Available License 1.0 (see LICENSE).
# Derived in part from FreeBindCraft CUDA acceleration utilities (Ariax Bio, LLC)
# for TurboCraft2, an independent accelerated fork derived from BindCraft2.

"""Accelerated NVIDIA CUDA kernels and runtime setup for TurboCraft2."""
from __future__ import annotations

import ctypes
import functools
import glob
import hashlib
import importlib.metadata
import json
import os
import re
import site
import subprocess
import sys
import sysconfig
import tempfile
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from bindcraft._gpu_env import (
    private_tmp_cache_dir as _private_tmp_cache_dir,
    query_nvidia_smi_rows as _query_nvidia_smi_rows,
    secure_writable_dir as _secure_writable_dir,
    visible_cuda_device_tokens as _visible_cuda_device_tokens,
)

_FALSE_VALUES = frozenset({"0", "false", "f", "no", "n", "off"})
_TRUE_VALUES = frozenset({"1", "true", "t", "yes", "y", "on"})
_SELFTEST_SCHEMA_VERSION = "tc2_v3"

SM90_CUDNN_TRI_ATTN_ENV = "BC2_CUDA_SM90_CUDNN_TRI_ATTN"
# Conservative VRAM-gated unchunked length ceiling for Hopper SM90 cuDNN WGMMA
# triangle attention in `"auto"` mode. Calibrated from H100 80GB SXM/NVL live
# measurements (`+0.82 GiB` @ N=480, `+1.74 GiB` @ N=640, `+14.77 GiB` @ N=1280
# unchunked / `~+3.13 GiB` @ N=1280 chunk_b=256 -> 42.74 GiB JAX peak on 80 GB
# H100 SXM whose default 75% JAX budget is `59.74 GiB`).
CUDA_SM90_CUDNN_TRI_MAX_LEN_TIERS_GIB: tuple[tuple[float, int], ...] = (
    (16.0, 480),
    (22.0, 640),
    (42.0, 768),
    (56.0, 1280),
)
# Max fraction of effective VRAM budget permitted for the estimated O(B*H*S^2)
# BF16 cuDNN fmha_dbias workspace in `"auto"` mode (allows N=480/640 unchunked
# and N=1280 sb=256 on 80 GB H100 while blocking N=1280 unchunked +15.6 GiB).
_SM90_CUDNN_TRI_WORKSPACE_VRAM_FRAC = 0.20
# Forward-only validation allocates no backward dBias workspace; use a separate
# forward estimate cap allowing N=1280 unchunked on >=40 GiB Hopper GPUs.
_SM90_CUDNN_TRI_FWD_WORKSPACE_VRAM_FRAC = 0.15
_SM90_CUDNN_TRI_FWD_MIN_GIB_1280 = 40.0
# Preferred outer-batch chunk sizes for TriangleAttention-only chunking when
# unchunked backward dBias workspace exceeds the 0.20 * VRAM budget.
_SM90_CUDNN_TRI_CHUNK_B_LADDER: tuple[int, ...] = (256, 128)
# Minimum sequence length for SM90 cuDNN WGMMA triangle attention in `"auto"`
# mode. Live H100 NVL runs proved wins at N=480 (+10.87%), N=640 (+15.12%),
# N=1280 sb=256 (+40.21%), and N=1280 sb=None (+32.56%) with +0.00 GiB VRAM
# delta, while regressing -13.44% at N=192. Explicit `=1` keeps `n_qo >= 16`.
_SM90_CUDNN_TRI_ATTN_AUTO_MIN_N = 384

_NVIDIA_LIBS_PRELOADED = False
_CUEQ_SELFTEST_CACHE: dict[tuple[str, bool], bool] = {}
_CUEQ_ACTIVE_PAD_KV8: dict[str, bool] = {}
_MIXED_CUDA_WARNED = False

# Empirically calibrated allocator-capped GiB tiers for true O(N^2) cueq_tri_attn unchunking
# with the full 7-model AF2 pool (5 multimer + 2 monomer) + ProteinMPNN resident (~2.44 GiB),
# calibrated so `claimed(max_len) + 2.44 GiB <= 0.80 * min_gib` holds at every tier lower edge
# (preventing multi-compile ladder thrash into sb=32; executable_fits() still gates every shape):
#   < 9.25 GiB -> 384 (8-12 GB cards / tight multi-worker shares)
#   9.25..10.25 -> 416
#   10.25..11.25 -> 448 (shared 16 GB / 14 GB)
#   11.25..12.25 -> 480 (physical 16 GB cards; ~11.94-11.99 GiB budget; N=480 sum=8.74 <= 9.55 GiB;
#                        N=512 fits cleanly at sb=256 in 1 compile, sum=9.39 <= 9.55 GiB)
#   12.25..13.5 -> 512
#   13.5..14.5 -> 544
#   14.5..16.0 -> 576 (20 GB / shared 24 GB)
#   16.0..17.0 -> 608
#   17.0..22.0 -> 640 (physical 24 GB cards; ~17.6-17.99 GiB budget; N=544..640 all fit in 1 compile,
#                      N=640 sum=13.35 <= 14.39 GiB, real NVML peak 14.72 GiB)
#   22.0..42.0 -> 768 (32-48 GB cards; measured N=768 peak ~17.49 GiB)
#   >= 42.0    -> 1024 (64-96+ GB cards; measured N=1024 peak ~29.63 GiB)
CUDA_UNCHUNKED_TIERS_GIB: tuple[tuple[float, int], ...] = (
    (9.25, 416),
    (10.25, 448),
    (11.25, 480),
    (12.25, 512),
    (13.5, 544),
    (14.5, 576),
    (16.0, 608),
    (17.0, 640),
    (22.0, 768),
    (32.0, 896),
    (33.5, 960),
    (42.0, 1024),
    (64.0, 1280),
)

# Forward-only AF2 validation (`predict()`) holds no backward activation checkpoints
# (~1.4 GiB claimed at N=640), allowing higher VRAM-gated unchunked ceilings while
# still staying bounded on 8-12 GB cards and tight multi-worker shares.
CUDA_INFERENCE_UNCHUNKED_TIERS_GIB: tuple[tuple[float, int], ...] = (
    (8.0, 512),
    (10.5, 640),
    (14.5, 768),
    (22.0, 1024),
    (64.0, 1280),
)

_EXPLICIT_NVIDIA_PRELOADS_BY_MAJOR: dict[int, tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]] = {
    13: (
        (("cu13", "nvjitlink"), ("libnvJitLink.so.13",)),
        (("cu13", "cuda_nvrtc"), ("libnvrtc-builtins.so.*", "libnvrtc.so.13")),
        (("cu13", "cuda_runtime"), ("libcudart.so.13",)),
        (("cu13", "cublas"), ("libcublasLt.so.13", "libcublas.so.13")),
    ),
    12: (
        (("nvjitlink",), ("libnvJitLink.so.12",)),
        (("cuda_nvrtc",), ("libnvrtc-builtins.so.*", "libnvrtc.so.12")),
        (("cuda_runtime",), ("libcudart.so.12",)),
        (("cublas",), ("libcublasLt.so.12", "libcublas.so.12")),
    ),
}


def _env_disabled(name: str) -> bool:
    return os.environ.get(name, "1").strip().lower() in _FALSE_VALUES


def fast_kernels_enabled_env() -> bool:
    """Return False when BC2_FAST_KERNELS=0 disables accelerated kernels via environment."""
    return not _env_disabled("BC2_FAST_KERNELS")


def _pkg_version(pkg: str) -> str | None:
    try:
        return importlib.metadata.version(pkg)
    except Exception:
        return None


def installed_cuda_major() -> int | None:
    """Detect the active/installed CUDA major (12 or 13), preferring loaded JAX plugins."""
    global _MIXED_CUDA_WARNED
    has_13 = bool(_pkg_version("jax-cuda13-plugin") or _pkg_version("cuequivariance-ops-jax-cu13"))
    has_12 = bool(_pkg_version("jax-cuda12-plugin") or _pkg_version("cuequivariance-ops-jax-cu12"))
    if has_13 and has_12 and not _MIXED_CUDA_WARNED:
        _MIXED_CUDA_WARNED = True
        warnings.warn(
            "Both CUDA 12 and CUDA 13 JAX/cuEquivariance package metadata are present in this environment; "
            "reinstall into a clean venv or uninstall the unused CUDA extra to avoid library mismatches.",
            RuntimeWarning,
        )
    if "jax_plugins.xla_cuda12" in sys.modules and "jax_plugins.xla_cuda13" not in sys.modules:
        return 12
    if "jax_plugins.xla_cuda13" in sys.modules and "jax_plugins.xla_cuda12" not in sys.modules:
        return 13
    if has_13:
        return 13
    if has_12:
        return 12
    return None


def installed_cueq_ops_jax_version() -> tuple[str, str]:
    """Return (package_tag, version) matching the active CUDA major when available."""
    preferred = installed_cuda_major()
    order = (preferred, 13 if preferred == 12 else 12) if preferred in (12, 13) else (13, 12)
    for major in order:
        pkg = f"cuequivariance-ops-jax-cu{major}"
        ver = _pkg_version(pkg)
        if ver:
            return f"cu{major}", ver
    return "none", "none"


def is_cuda_backend() -> bool:
    """Return True when JAX's active default backend positively identifies an NVIDIA CUDA GPU.

    Fails closed on unknown or empty device kinds (e.g. generic non-CUDA GPUs).
    """
    try:
        backend = jax.default_backend().lower()
    except Exception:
        return False
    if backend not in ("gpu", "cuda"):
        return False
    try:
        devices = jax.devices()
    except Exception:
        return False
    non_nvidia = ("metal", "amd", "radeon", "instinct", "rocm", "gfx", "apple", "intel", "arc")
    nvidia_markers = (
        "nvidia", "cuda", "geforce", "rtx", "tesla", "quadro", "titan",
        "a100", "h100", "h200", "b100", "b200", "gb200", "gh200", "l40", "l4", "v100", "t4", "a10", "a30", "a40", "a6000",
    )
    for dev in devices:
        platform = str(getattr(dev, "platform", "") or "").lower()
        if platform not in ("gpu", "cuda"):
            continue
        kind = str(getattr(dev, "device_kind", "") or "").lower()
        if any(marker in kind for marker in non_nvidia):
            continue
        client_ver = str(getattr(getattr(dev, "client", None), "platform_version", "") or "").lower()
        if any(marker in client_ver for marker in ("rocm", "hip", "metal")):
            continue
        has_cc = getattr(dev, "compute_capability", None) is not None
        if (
            platform == "cuda"
            or has_cc
            or any(marker in kind for marker in nvidia_markers)
            or "cuda" in client_ver
        ):
            return True
    return False


def _target_cuda_device():
    """Return the active CUDA/GPU device, respecting ``jax.config.jax_default_device``."""
    try:
        default_dev = getattr(jax.config, "jax_default_device", None)
        if default_dev is not None and str(getattr(default_dev, "platform", "") or "").lower() in ("gpu", "cuda"):
            return default_dev
    except Exception:
        pass
    for query in ("cuda", "gpu", None):
        try:
            devs = jax.devices() if query is None else jax.devices(query)
            if devs:
                return devs[0]
        except Exception:
            continue
    return None


def _target_cuda_ordinal(dev) -> int:
    if dev is None:
        return 0
    try:
        raw_ord = getattr(dev, "local_hardware_id", None)
        if raw_ord is None:
            raw_ord = getattr(dev, "id", 0)
        return int(raw_ord or 0)
    except Exception:
        return 0


def cuda_compute_capability() -> tuple[int, int]:
    """Return (major, minor) CUDA compute capability of the active target device, or (0, 0) if unknown."""
    if not is_cuda_backend():
        return (0, 0)
    try:
        target_dev = _target_cuda_device()
        raw = getattr(target_dev, "compute_capability", None) if target_dev is not None else None
        if raw is None:
            return (0, 0)
        if isinstance(raw, tuple) and len(raw) >= 2:
            return (int(raw[0]), int(raw[1]))
        if str(raw).strip().isdigit() and int(raw) >= 10:
            return divmod(int(raw), 10)
        parts = str(raw).strip().split(".")
        if len(parts) >= 2:
            return (int(parts[0]), int(parts[1]))
    except Exception:
        pass
    return (0, 0)


def _nvidia_driver_version() -> str | None:
    try:
        with open("/proc/driver/nvidia/version", "r", encoding="utf-8") as fh:
            text = fh.read()
        match = re.search(r"Kernel Module\s+(\d+(?:\.\d+)+)", text)
        if match:
            return match.group(1)
    except OSError:
        pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out.splitlines()[0].strip() if out else None
    except Exception:
        return None


def _nvidia_package_roots() -> list[str]:
    """Collect candidate `nvidia/` package parent directories across venv, conda, and site."""
    roots: list[str] = []

    def _add(path: str | None) -> None:
        if path and os.path.isdir(path) and path not in roots:
            roots.append(path)

    try:
        import nvidia  # type: ignore[import-not-found]
        for path in getattr(nvidia, "__path__", ()):
            _add(os.path.dirname(os.path.abspath(path)))
    except Exception:
        pass
    paths = sysconfig.get_paths()
    for key in ("purelib", "platlib"):
        _add(paths.get(key))
    try:
        for path in site.getsitepackages():
            _add(path)
    except Exception:
        pass
    if getattr(site, "ENABLE_USER_SITE", False):
        try:
            _add(site.getusersitepackages())
        except Exception:
            pass
    return roots


def _preload_nvidia_pip_libs() -> int:
    """Preload explicit pip-installed NVIDIA CUDA 12/13 shared libraries with RTLD_GLOBAL."""
    global _NVIDIA_LIBS_PRELOADED
    if _NVIDIA_LIBS_PRELOADED:
        return 0

    major = installed_cuda_major()
    majors_to_try = (major,) if major in _EXPLICIT_NVIDIA_PRELOADS_BY_MAJOR else (13, 12)
    roots = _nvidia_package_roots()
    loaded = 0
    nvrtc_loaded = False
    rtld_global = getattr(ctypes, "RTLD_GLOBAL", 0)

    for cuda_major in majors_to_try:
        for subdirs, patterns in _EXPLICIT_NVIDIA_PRELOADS_BY_MAJOR[cuda_major]:
            for pat in patterns:
                matched_one = False
                for root in roots:
                    for sub in subdirs:
                        lib_dir = os.path.join(root, "nvidia", sub, "lib")
                        if not os.path.isdir(lib_dir):
                            continue
                        for so_path in sorted(glob.glob(os.path.join(lib_dir, pat))):
                            base = os.path.basename(so_path)
                            if ".alt" in base or not os.path.isfile(so_path):
                                continue
                            try:
                                ctypes.CDLL(so_path, mode=rtld_global)
                                loaded += 1
                                if base.startswith("libnvrtc.so"):
                                    nvrtc_loaded = True
                                matched_one = True
                                break
                            except OSError:
                                continue
                        if matched_one:
                            break
                    if matched_one:
                        break
        if nvrtc_loaded:
            break

    _NVIDIA_LIBS_PRELOADED = True
    return loaded


def cuda_device_info() -> dict:
    """Return metadata for the active CUDA GPU and installed cuEquivariance runtime."""
    major = installed_cuda_major()
    ops_tag, ops_ver = installed_cueq_ops_jax_version()
    core_pkg = f"cuequivariance-ops-cu{major}" if major in (12, 13) else "cuequivariance-ops-cu12"
    info = {
        "is_cuda": is_cuda_backend(),
        "cuda_major": major,
        "device_kind": None,
        "compute_capability": None,
        "driver_version": _nvidia_driver_version(),
        "jax_version": _pkg_version("jax"),
        "jaxlib_version": _pkg_version("jaxlib"),
        "cueq_version": _pkg_version("cuequivariance-jax"),
        "cueq_ops_core_version": _pkg_version(core_pkg),
        "cueq_ops_jax_tag": ops_tag,
        "cueq_ops_jax_version": None if ops_ver == "none" else ops_ver,
    }
    if info["is_cuda"]:
        try:
            d0 = _target_cuda_device()
            if d0 is not None:
                info["device_kind"] = getattr(d0, "device_kind", None)
            cc = cuda_compute_capability()
            if cc != (0, 0):
                info["compute_capability"] = f"{cc[0]}.{cc[1]}"
        except Exception:
            pass
    return info


def _cuda_default_mempool_lib_and_handle():
    """Return (libcuda, CUmemoryPool) for the active target device under cuda_async, or (None, None)."""
    if os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR", "").strip().lower() != "cuda_async":
        return None, None
    if not is_cuda_backend():
        return None, None
    dev_ordinal = _target_cuda_ordinal(_target_cuda_device())
    try:
        lib = ctypes.CDLL("libcuda.so.1")
        lib.cuInit.argtypes = [ctypes.c_uint]
        lib.cuInit.restype = ctypes.c_int
        lib.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        lib.cuDeviceGet.restype = ctypes.c_int
        lib.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        lib.cuDeviceGetAttribute.restype = ctypes.c_int
        lib.cuDeviceGetDefaultMemPool.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
        lib.cuDeviceGetDefaultMemPool.restype = ctypes.c_int
        lib.cuMemPoolGetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        lib.cuMemPoolGetAttribute.restype = ctypes.c_int
        lib.cuMemPoolSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        lib.cuMemPoolSetAttribute.restype = ctypes.c_int

        if lib.cuInit(0) != 0:
            return None, None
        cu_dev = ctypes.c_int(0)
        if lib.cuDeviceGet(ctypes.byref(cu_dev), dev_ordinal) != 0:
            return None, None
        cu_dev_attr_memory_pools_supported = 115
        mempool_supported = ctypes.c_int(0)
        if lib.cuDeviceGetAttribute(ctypes.byref(mempool_supported), cu_dev_attr_memory_pools_supported, cu_dev) != 0 or not mempool_supported.value:
            return None, None
        pool = ctypes.c_void_p()
        if lib.cuDeviceGetDefaultMemPool(ctypes.byref(pool), cu_dev) != 0 or not pool.value:
            return None, None
        return lib, pool
    except Exception:
        return None, None


def cuda_default_mempool_reserved_bytes() -> int:
    """Return bytes currently reserved in the active CUDA device's default async mempool.

    Under `XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async`, `nvidia-smi` counts cached free pool
    pages as used while JAX `memory_stats()` only reports live `bytes_in_use`. Adding back
    `CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT` keeps worker VRAM budget estimates invariant to
    our own cached async pool pages while still accurately reflecting co-tenant usage.
    """
    lib, pool = _cuda_default_mempool_lib_and_handle()
    if lib is None or pool is None:
        return 0
    try:
        cu_mempool_attr_reserved_mem_current = 5
        val = ctypes.c_uint64(0)
        if lib.cuMemPoolGetAttribute(pool, cu_mempool_attr_reserved_mem_current, ctypes.byref(val)) != 0:
            return 0
        return int(val.value)
    except Exception:
        return 0


def effective_cuda_vram_gib() -> float:
    """Estimate effective per-worker CUDA VRAM budget in GiB (0.0 if unknown).

    Reads live JAX `bytes_limit` when populated (e.g. preallocated BFC or explicit
    async limit) or queries `nvidia-smi` (`memory.free,memory.total`) when `bytes_limit`
    is 0 (e.g. `cuda_async` + `PREALLOCATE=false`), adding back this worker's own
    resident/pool/async-mempool-reserved bytes so co-tenant VRAM usage is respected
    without double-counting our own loaded weights or cached async pool pages.
    """
    total_gib = 0.0
    free_gib: float | None = None
    self_held_gib = 0.0
    from_jax_limit = False
    target_dev = _target_cuda_device()
    if is_cuda_backend():
        try:
            stats = (target_dev.memory_stats() if target_dev is not None else {}) or {}
            b_lim = stats.get("bytes_limit")
            if b_lim and int(b_lim) > 0:
                total_gib = float(b_lim) / (1024.0 ** 3)
                from_jax_limit = True
            else:
                self_bytes = max(
                    int(stats.get("bytes_in_use") or 0),
                    int(stats.get("pool_bytes") or 0),
                    cuda_default_mempool_reserved_bytes(),
                )
                if self_bytes > 0:
                    self_held_gib = float(self_bytes) / (1024.0 ** 3)
        except Exception:
            pass
    if total_gib <= 0.0:
        dev_ordinal = _target_cuda_ordinal(target_dev)
        cvd_tokens = _visible_cuda_device_tokens()
        if cvd_tokens is not None:
            if not cvd_tokens:
                return 0.0
            first_dev = cvd_tokens[dev_ordinal] if 0 <= dev_ordinal < len(cvd_tokens) else cvd_tokens[0]
        else:
            first_dev = str(dev_ordinal) if dev_ordinal > 0 else ""
        rows = _query_nvidia_smi_rows("memory.free,memory.total", device=first_dev, timeout=5.0)
        if rows:
            parts = rows[0]
            try:
                if len(parts) >= 2:
                    free_gib = float(parts[0]) / 1024.0
                    total_gib = float(parts[1]) / 1024.0
                elif len(parts) == 1 and parts[0]:
                    total_gib = float(parts[0]) / 1024.0
            except ValueError:
                total_gib = 0.0
    if total_gib <= 0.0:
        return 0.0

    frac_raw = (
        os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION")
        or os.environ.get("XLA_CLIENT_MEM_FRACTION")
        or ""
    ).strip()
    if not from_jax_limit:
        frac = 0.75
        if frac_raw:
            try:
                parsed = float(frac_raw)
                if 0.0 < parsed <= 1.0:
                    frac = parsed
            except ValueError:
                pass
        budget_gib = total_gib * frac
        if free_gib is not None and free_gib >= 0.0:
            avail_gib = min(total_gib, free_gib + self_held_gib)
            # Reserve ~1.5 GiB physical headroom for CUDA context / XLA autotune on shared GPUs.
            shared_cap_gib = max(0.0, avail_gib - 1.5)
            return min(budget_gib, shared_cap_gib)
        return budget_gib
    return total_gib


def recommended_cuda_unchunked_max_len(
    effective_vram_gib: float | None = None,
    *,
    is_inference: bool = False,
) -> int:
    """Choose unchunked length ceiling for true O(N^2) cueq_tri_attn by VRAM budget."""
    override = os.environ.get("BC2_CUDA_MAX_UNCHUNKED_LEN", "").strip()
    if override:
        try:
            return max(384, int(override))
        except ValueError:
            pass
    gib = effective_cuda_vram_gib() if effective_vram_gib is None else float(effective_vram_gib)
    if gib <= 0.0:
        return 384
    tiers = CUDA_INFERENCE_UNCHUNKED_TIERS_GIB if is_inference else CUDA_UNCHUNKED_TIERS_GIB
    cap = 384
    for min_gib, max_len in tiers:
        if gib >= min_gib:
            cap = max_len
    return cap


def configure_cuda_async_mempool_release_threshold(threshold_bytes: int | None = None) -> bool:
    """Raise CUDA's default mempool release threshold lazily for AF2 worker processes.

    Under `XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async` + `XLA_PYTHON_CLIENT_PREALLOCATE=false`,
    XLA leaves `CU_MEMPOOL_ATTR_RELEASE_THRESHOLD = 0`, causing CUDA to unmap and re-fault
    activation pools on every gradient step (+2.5-5% step latency). Setting the release
    threshold to the worker's safe VRAM budget inside `AlphaFoldDesignModel.__init__` recovers
    full `PREALLOCATE=true` step throughput while preallocating 0 bytes upfront and keeping
    parent launcher processes (`preflight_campaign`) at ~0 GiB VRAM.

    Never overwrites a non-zero release threshold already configured by XLA or the operator.
    """
    if _env_disabled("BC2_CUDA_ASYNC_RELEASE_THRESHOLD"):
        return False
    lib, pool = _cuda_default_mempool_lib_and_handle()
    if lib is None or pool is None:
        return False
    if threshold_bytes is None:
        eff_gib = effective_cuda_vram_gib()
        threshold_bytes = int(eff_gib * (1024.0 ** 3)) if eff_gib > 0.0 else 0
    if threshold_bytes <= 0:
        return False
    try:
        cu_mempool_attr_release_threshold = 4
        current = ctypes.c_uint64(0)
        if lib.cuMemPoolGetAttribute(pool, cu_mempool_attr_release_threshold, ctypes.byref(current)) != 0:
            return False
        if current.value != 0:
            return False
        desired = ctypes.c_uint64(int(threshold_bytes))
        return lib.cuMemPoolSetAttribute(pool, cu_mempool_attr_release_threshold, ctypes.byref(desired)) == 0
    except Exception:
        return False


def trim_cuda_async_mempool(min_bytes_to_keep: int = 0) -> bool:
    """Release idle cached pages from CUDA's default async mempool without touching live JAX arrays.

    Useful immediately before launching a short-lived external GPU subprocess (such as `cf-af3`)
    so cached gradient-step buffers are returned to the driver while AF2/MPNN weights and XLA
    executables remain resident.
    """
    lib, pool = _cuda_default_mempool_lib_and_handle()
    if lib is None or pool is None:
        return False
    try:
        return lib.cuMemPoolTrimTo(pool, ctypes.c_size_t(max(0, int(min_bytes_to_keep)))) == 0
    except Exception:
        return False


def _pad_kv_multiple8(k, v, mask, bias):
    """Pad S_kv to a multiple of 8 with mask=False for SM100f (cc 10.x) kernels."""
    s_kv = int(k.shape[3])
    rem = s_kv % 8
    if rem == 0:
        return k, v, mask, bias
    pad = 8 - rem
    k = jnp.pad(k, ((0, 0), (0, 0), (0, 0), (0, pad), (0, 0)))
    v = jnp.pad(v, ((0, 0), (0, 0), (0, 0), (0, pad), (0, 0)))
    mask = jnp.pad(mask, ((0, 0), (0, 0), (0, 0), (0, 0), (0, pad)), constant_values=False)
    bias = jnp.pad(bias, ((0, 0), (0, 0), (0, 0), (0, 0), (0, pad)))
    return k, v, mask, bias


def _cos_sim(a, b) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def _numpy_tri_attn_ref(q_np, k_np, v_np, b_np, mask_np, scale: float, w_loss):
    """Pure-NumPy float64 reference forward + analytic backward for triangle attention."""
    qf = np.asarray(q_np, dtype=np.float64)
    kf = np.asarray(k_np, dtype=np.float64)
    vf = np.asarray(v_np, dtype=np.float64)
    bf = np.asarray(b_np, dtype=np.float64)
    mf = np.asarray(mask_np, dtype=bool)
    wf = np.asarray(w_loss, dtype=np.float64)

    has_valid = np.any(mf, axis=-1, keepdims=True)
    logits = np.einsum("nhqd,nhkd->nhqk", qf * scale, kf) + bf
    logits = np.where(mf, logits, -1e9)
    m = np.max(logits, axis=-1, keepdims=True)
    e = np.exp(logits - m)
    p = e / np.sum(e, axis=-1, keepdims=True)
    out = np.where(has_valid, np.einsum("nhqk,nhkd->nhqd", p, vf), 0.0)

    dout = np.where(has_valid, wf, 0.0)
    loss = float(np.sum(out * wf))
    dv = np.einsum("nhqk,nhqd->nhkd", p, dout)
    dp = np.einsum("nhqd,nhkd->nhqk", dout, vf)
    ds = p * (dp - np.sum(p * dp, axis=-1, keepdims=True))
    ds = np.where(mf, ds, 0.0)
    dq = np.einsum("nhqk,nhkd->nhqd", ds, kf) * scale
    dk = np.einsum("nhqk,nhqd->nhkd", ds, qf) * scale
    db = np.sum(ds, axis=0, keepdims=True)
    return loss, out, (dq, dk, dv, db)


def _selftest_cache_dir() -> str | None:
    if _env_disabled("JAX_ENABLE_COMPILATION_CACHE") or _env_disabled("BC2_CUDA_SELFTEST_CACHE"):
        return None
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = xdg if xdg else os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "turbocraft2", f"cuda_selftest_{_SELFTEST_SCHEMA_VERSION}")


def _selftest_fingerprint(
    backend_name: str,
    pad_kv8: bool = False,
    *,
    extra: dict[str, object] | None = None,
) -> str:
    info = cuda_device_info()
    major = info.get("cuda_major")
    cu_suffix = f"cu{major}" if major in (12, 13) else "cu12"
    key: dict[str, object] = {
        "schema": _SELFTEST_SCHEMA_VERSION,
        "backend": backend_name,
        "cuda_major": major,
        "pad_kv8": bool(pad_kv8),
        "device_key": _active_cuda_device_key(),
        "device_kind": info.get("device_kind"),
        "cc": info.get("compute_capability"),
        "driver": info.get("driver_version"),
        "jax": info.get("jax_version"),
        "jaxlib": info.get("jaxlib_version"),
        "jax_cuda_plugin": _pkg_version(f"jax-cuda{major}-plugin") if major else None,
        "nvrtc": _pkg_version(f"nvidia-cuda-nvrtc-{cu_suffix}") or _pkg_version("nvidia-cuda-nvrtc"),
        "cudnn": _pkg_version(f"nvidia-cudnn-{cu_suffix}") or _pkg_version("nvidia-cudnn"),
        "cueq": _pkg_version("cuequivariance"),
        "cueq_jax": info.get("cueq_version"),
        "cueq_ops_core": info.get("cueq_ops_core_version"),
        "cueq_ops_jax": info.get("cueq_ops_jax_version"),
    }
    if extra:
        key.update(extra)
    return json.dumps(key, sort_keys=True)


def _selftest_entry_path(fp: str) -> str | None:
    cache_dir = _selftest_cache_dir()
    if not cache_dir:
        return None
    digest = hashlib.sha256(fp.encode("utf-8")).hexdigest()[:24]
    return os.path.join(cache_dir, f"{digest}.json")


def _read_cached_selftest(fp: str) -> bool | None:
    path = _selftest_entry_path(fp)
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and data.get("fingerprint") == fp and isinstance(data.get("passed"), bool):
            return bool(data["passed"])
    except Exception:
        pass
    return None


def _write_cached_selftest(fp: str, passed: bool) -> None:
    path = _selftest_entry_path(fp)
    if not path:
        return
    try:
        cache_dir = os.path.dirname(path)
        os.makedirs(cache_dir, mode=0o700, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=cache_dir, prefix=".selftest_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump({"fingerprint": fp, "passed": bool(passed)}, fh, indent=2, sort_keys=True)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
    except Exception:
        pass


def _cueq_triangle_attention_guarded(cuex, q, k, v, tri_bias, tri_mask, scale: float, pad_kv8: bool):
    """Run cuex.triangle_attention with exact all-masked-row guard and optional SM100f pad_kv8.

    Shapes:
      q, k, v: [1, B, H, S, D]
      tri_bias: [1, 1, H, S, S]
      tri_mask: [1, B, 1, 1, S] bool
    Guarding all-False rows with a single safe dummy key column + output zero-masking
    ensures finite LSE and exact 0 cotangent entering backward even when downstream passes
    nonzero cotangents on dead/padded rows (preventing NaN/dBias leakage into live rows).
    """
    has_valid = jnp.any(tri_mask, axis=-1, keepdims=True)  # [1, B, 1, 1, 1]
    fallback_col0 = jnp.zeros((1, 1, 1, 1, tri_mask.shape[-1]), dtype=jnp.bool_).at[..., 0].set(True)
    safe_mask = jnp.where(has_valid, tri_mask, fallback_col0)
    if pad_kv8:
        tri_bias = tri_bias.astype(q.dtype)
        k, v, safe_mask, tri_bias = _pad_kv_multiple8(k, v, safe_mask, tri_bias)
    out, _, _ = cuex.triangle_attention(q, k, v, tri_bias, safe_mask, scale=scale)
    return jnp.where(has_valid, out, jnp.zeros((), dtype=out.dtype))


def _active_cuda_device_key() -> str:
    try:
        d0 = _target_cuda_device()
        if d0 is None:
            return "cuda:0"
        return f"{getattr(d0, 'device_kind', 'cuda')}:{getattr(d0, 'id', 0)}"
    except Exception:
        return "cuda:0"


def _run_cueq_selftest_variant(cuex, pad_kv8: bool) -> tuple[bool, str]:
    rng = np.random.default_rng(0)
    s_len = 19  # odd length exercises non-multiple-of-8 & SM100f padding
    n_rows = 3
    n_valid = 2
    n_heads = 4
    mask_np = np.ones((1, n_rows, 1, 1, s_len), dtype=bool)
    mask_np[:, 1, :, :, s_len - 4 :] = False  # partially masked row
    mask_np[:, n_valid:, :, :, :] = False     # fully dead all-masked row
    mask_j = jnp.asarray(mask_np)

    for d_head in (32, 16):
        scale = float(d_head) ** (-0.5)
        q_j = jnp.asarray(rng.standard_normal((1, n_rows, n_heads, s_len, d_head)) * 0.2, dtype=jnp.bfloat16)
        k_j = jnp.asarray(rng.standard_normal((1, n_rows, n_heads, s_len, d_head)) * 0.2, dtype=jnp.bfloat16)
        v_j = jnp.asarray(rng.standard_normal((1, n_rows, n_heads, s_len, d_head)) * 0.2, dtype=jnp.bfloat16)
        b_j = jnp.asarray(rng.standard_normal((1, 1, n_heads, s_len, s_len)) * 0.1, dtype=jnp.bfloat16)
        # Nonzero cotangent on BOTH live and dead rows to validate dead-row isolation!
        w_np = rng.standard_normal((n_rows, n_heads, s_len, d_head)).astype(np.float32) * 0.5
        w_j = jnp.asarray(w_np[None, ...], dtype=jnp.float32)

        def _loss_fn(qq, kk, vv, bb):
            out = _cueq_triangle_attention_guarded(cuex, qq, kk, vv, bb, mask_j, scale, pad_kv8)
            return jnp.sum(out.astype(jnp.float32) * w_j), out

        (y, full_out), grads = jax.jit(
            jax.value_and_grad(_loss_fn, argnums=(0, 1, 2, 3), has_aux=True)
        )(q_j, k_j, v_j, b_j)

        ref_y, ref_out, ref_grads = _numpy_tri_attn_ref(
            np.asarray(q_j[0], dtype=np.float32),
            np.asarray(k_j[0], dtype=np.float32),
            np.asarray(v_j[0], dtype=np.float32),
            np.asarray(b_j[0], dtype=np.float32),
            mask_np[0],
            scale=scale,
            w_loss=w_np,
        )
        y_val = float(y)
        max_abs_err = float(np.max(np.abs(np.asarray(full_out[0], dtype=np.float32) - ref_out)))
        out_finite = bool(jnp.all(jnp.isfinite(full_out)))
        grad_finite = all(bool(jnp.all(jnp.isfinite(g))) for g in grads)
        dead_zero = float(np.max(np.abs(np.asarray(full_out[0, n_valid:], dtype=np.float32)))) == 0.0
        grad_cos = [_cos_sim(np.asarray(g[0], dtype=np.float32), rg) for g, rg in zip(grads, ref_grads)]
        case_ok = (
            bool(jnp.isfinite(y))
            and out_finite
            and grad_finite
            and dead_zero
            and max_abs_err <= 5e-2
            and abs(y_val - ref_y) <= max(2e-2, 5e-2 * abs(ref_y))
            and all(c > 0.995 for c in grad_cos)
        )
        if not case_ok:
            return False, (
                f"pad_kv8={pad_kv8} d_head={d_head} y={y_val:.4f} ref_y={ref_y:.4f} max_abs_err={max_abs_err:.4e} "
                f"out_finite={out_finite} grad_finite={grad_finite} dead_zero={dead_zero} "
                f"grad_cos={[round(c, 5) for c in grad_cos]}"
            )
    return True, ""


def cueq_tri_attn_available() -> bool:
    """Return True if cuEquivariance 0.14+ CUDA triangle_attention passed fwd+bwd self-test."""
    if _env_disabled("BC2_CUDA_FLASH_ATTN") or not is_cuda_backend():
        return False

    dev_key = _active_cuda_device_key()
    cc = cuda_compute_capability()
    # Volta (sm_70) and Turing (sm_75) lack BF16 FlashAttention support.
    if cc[0] > 0 and cc[0] < 8:
        return False
    initial_pad_kv8 = cc[0] == 10
    cache_key = (dev_key, initial_pad_kv8)
    if cache_key in _CUEQ_SELFTEST_CACHE:
        return _CUEQ_SELFTEST_CACHE[cache_key]

    try:
        _preload_nvidia_pip_libs()
        import cuequivariance_jax as cuex
        from cuequivariance_jax.triangle import _triangle_attention as ta_mod

        if not getattr(ta_mod, "HAS_CUE_OPS_JAX", False):
            _CUEQ_SELFTEST_CACHE[cache_key] = False
            return False

        candidates = (True,) if initial_pad_kv8 else (False, True)
        fail_diag = ""
        for pad_kv8 in candidates:
            fp = _selftest_fingerprint("cueq_tri_attn", pad_kv8)
            if _read_cached_selftest(fp) is True:
                _CUEQ_ACTIVE_PAD_KV8[dev_key] = pad_kv8
                _CUEQ_SELFTEST_CACHE[cache_key] = True
                return True
            with jax.ensure_compile_time_eval():
                try:
                    ok, diag = _run_cueq_selftest_variant(cuex, pad_kv8)
                except Exception as exc:
                    ok, diag = False, f"pad_kv8={pad_kv8} exc={exc!r}"
            if ok:
                _write_cached_selftest(fp, True)
                _CUEQ_ACTIVE_PAD_KV8[dev_key] = pad_kv8
                _CUEQ_SELFTEST_CACHE[cache_key] = True
                return True
            fail_diag = diag

        _CUEQ_SELFTEST_CACHE[cache_key] = False
        warnings.warn(
            f"cuEquivariance CUDA triangle_attention self-test failed ({fail_diag}); "
            "falling back to cuDNN/stock attention.",
            RuntimeWarning,
        )
    except Exception as exc:
        warnings.warn(
            f"cuEquivariance CUDA triangle_attention unavailable ({exc!r}); "
            "falling back to cuDNN/stock attention.",
            RuntimeWarning,
        )
        _CUEQ_SELFTEST_CACHE[cache_key] = False
    return False


def _cudnn_sm90_tri_attn_raw(q, k, v, tri_bias, kvl, *, scale: float, implementation: str):
    return jax.nn.dot_product_attention(
        q,
        k,
        v,
        bias=tri_bias,
        key_value_seq_lengths=kvl,
        scale=scale,
        implementation=implementation,
    )


@functools.lru_cache(maxsize=16)
def _make_sm90_cudnn_tri_attn_op(scale: float, implementation: str):
    """Build a custom_vjp + sequential_vmap wrapper around cuDNN SDPA tri-attention.

    Unbatched calls invoke ``dot_product_attention`` exactly once in forward and
    once in backward (saving the VJP closure rather than recomputing forward).
    Under ``jax.vmap``, ``sequential_vmap`` peels the vmap axis(es) lane-by-lane so
    JAX 0.11's cuDNN batcher never fails reshaping ``(T, 1, H, S, S)`` to
    ``(T*B, H, S, S)`` or tiles a shared ``(1, H, S, S)`` bias across ``T*B``,
    preserving exact ``(T, 1, H, S, S)`` dBias and zero cross-lane leakage.
    """
    from jax import custom_batching

    @custom_batching.sequential_vmap
    def _fwd_only(q, k, v, tri_bias, kvl):
        return _cudnn_sm90_tri_attn_raw(
            q, k, v, tri_bias, kvl, scale=scale, implementation=implementation
        )

    @custom_batching.sequential_vmap
    def _vjp_fwd(q, k, v, tri_bias, kvl):
        return jax.vjp(
            lambda qq, kk, vv, bb: _cudnn_sm90_tri_attn_raw(
                qq, kk, vv, bb, kvl, scale=scale, implementation=implementation
            ),
            q,
            k,
            v,
            tri_bias,
        )

    @custom_batching.sequential_vmap
    def _vjp_bwd(vjp_fn, dout):
        dq, dk, dv, db = vjp_fn(dout)
        return (dq, dk, dv, db, None)

    @jax.custom_vjp
    def _op(q, k, v, tri_bias, kvl):
        return _fwd_only(q, k, v, tri_bias, kvl)

    _op.defvjp(_vjp_fwd, _vjp_bwd)
    return _op


def sm90_cudnn_tri_attn_mode() -> str:
    """Resolve ``BC2_CUDA_SM90_CUDNN_TRI_ATTN`` into ``'0'``, ``'1'``, or ``'auto'`` (default ``'auto'``)."""
    raw = os.environ.get(SM90_CUDNN_TRI_ATTN_ENV, "auto").strip().lower()
    if not raw or raw == "auto":
        return "auto"
    if raw in _FALSE_VALUES:
        return "0"
    if raw in _TRUE_VALUES:
        return "1"
    warnings.warn(
        f"Unknown {SM90_CUDNN_TRI_ATTN_ENV}={raw!r}; falling back to '0'.",
        RuntimeWarning,
    )
    return "0"


def sm90_cudnn_tri_attn_max_len(
    effective_vram_gib: float | None = None,
    *,
    validation_mode: bool = False,
) -> int:
    """Return VRAM-gated max sequence length for SM90 cuDNN triangle attention in ``'auto'`` mode."""
    gib = effective_cuda_vram_gib() if effective_vram_gib is None else float(effective_vram_gib)
    if gib <= 0.0:
        return 0
    cap = 0
    for min_gib, max_len in CUDA_SM90_CUDNN_TRI_MAX_LEN_TIERS_GIB:
        if gib >= min_gib:
            cap = max_len
    if validation_mode and gib >= _SM90_CUDNN_TRI_FWD_MIN_GIB_1280:
        cap = max(cap, 1280)
    return cap


def sm90_cudnn_tri_attn_fits_vram(
    bsz: int,
    num_head: int,
    n_qo: int,
    n_kv: int,
    *,
    effective_vram_gib: float | None = None,
    validation_mode: bool = False,
) -> bool:
    """Return True if the estimated cuDNN SDPA workspace fits the VRAM budget.

    Backward/training runs budget the BF16 ``fmha_dbias`` workspace
    (``B * H * n_qo * n_kv * 2`` bytes <= ``0.20 * vram``). Forward-only
    validation runs allocate no backward ``dBias`` buffer and instead apply a
    dedicated forward budget (``0.25x`` conservative scratch <= ``0.15 * vram``,
    allowing ``N=1280`` unchunked on ``>=40 GiB`` GPUs).
    """
    gib = effective_cuda_vram_gib() if effective_vram_gib is None else float(effective_vram_gib)
    if gib <= 0.0:
        return False
    if max(int(n_qo), int(n_kv)) > sm90_cudnn_tri_attn_max_len(gib, validation_mode=validation_mode):
        return False
    if validation_mode:
        extra_gib_fwd = (float(bsz) * float(num_head) * float(n_qo) * float(n_kv) * 0.5) / (1024.0 ** 3)
        return extra_gib_fwd <= _SM90_CUDNN_TRI_FWD_WORKSPACE_VRAM_FRAC * gib
    extra_gib = (float(bsz) * float(num_head) * float(n_qo) * float(n_kv) * 2.0) / (1024.0 ** 3)
    return extra_gib <= _SM90_CUDNN_TRI_WORKSPACE_VRAM_FRAC * gib


def resolve_sm90_cudnn_tri_attn_chunk_b(
    bsz: int,
    num_head: int,
    n_qo: int,
    n_kv: int,
    *,
    validation_mode: bool = False,
    effective_vram_gib: float | None = None,
) -> int | None:
    """Return outer-batch chunk size for SM90 cuDNN ``TriangleAttention``.

    Returns:
      - ``None`` when ``(bsz, num_head, n_qo, n_kv)`` fits unchunked.
      - ``256`` or ``128`` when outer-batch chunking fits within the VRAM budget
        (keeping ``TriMul``, ``PairTransition``, and projections unchunked).
      - ``0`` when even ``chunk_b=128`` does not fit (caller should fall back to ``cuex``).
    """
    gib = effective_cuda_vram_gib() if effective_vram_gib is None else float(effective_vram_gib)
    if gib <= 0.0:
        return 0
    if sm90_cudnn_tri_attn_fits_vram(
        bsz, num_head, n_qo, n_kv, effective_vram_gib=gib, validation_mode=validation_mode
    ):
        return None
    if max(int(n_qo), int(n_kv)) > sm90_cudnn_tri_attn_max_len(gib, validation_mode=validation_mode):
        return 0
    for chunk_b in _SM90_CUDNN_TRI_CHUNK_B_LADDER:
        if chunk_b < int(bsz) and sm90_cudnn_tri_attn_fits_vram(
            chunk_b, num_head, n_qo, n_kv, effective_vram_gib=gib, validation_mode=validation_mode
        ):
            return chunk_b
    return 0


def _host_valid_mask(mask, *, is_additive_bias: bool = False) -> np.ndarray | None:
    """Convert a non-tracer 1D/2D host mask array to bool, or return None if invalid."""
    if mask is None or isinstance(mask, jax.core.Tracer):
        return None
    try:
        arr = np.asarray(mask)
    except Exception:
        return None
    if arr.ndim not in (1, 2) or arr.size == 0:
        return None
    if arr.dtype == np.bool_:
        return arr
    if np.issubdtype(arr.dtype, np.number):
        if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
            return None
        threshold = -1e4 if is_additive_bias else 0
        return arr > threshold
    return None


def is_contiguous_prefix_mask(mask, *, is_additive_bias: bool = False) -> bool:
    """Host-side check that a 1D seq_mask or 2D pair_mask has only contiguous right-padded prefixes.

    Returns ``False`` on JAX tracers, empty/non-1D/2D inputs, non-finite values, or
    any interior gap (``False`` followed by ``True``). For 2D masks, checks both
    rows and columns so both ``per_row`` and ``per_column`` TriangleAttention are
    guaranteed gap-free. Intended to be called once on static host/packing arrays
    (never per step inside ``jit``).
    """
    valid = _host_valid_mask(mask, is_additive_bias=is_additive_bias)
    if valid is None:
        return False
    # True iff there is never a False immediately followed by a True along the axis.
    if valid.ndim == 1:
        return bool(valid.shape[0] <= 1 or np.all(valid[:-1] | ~valid[1:]))
    rows_ok = valid.shape[1] <= 1 or bool(np.all(valid[:, :-1] | ~valid[:, 1:]))
    cols_ok = valid.shape[0] <= 1 or bool(np.all(valid[:-1, :] | ~valid[1:, :]))
    return rows_ok and cols_ok


def analyze_prefix_or_kv_perm(
    mask,
    *,
    is_additive_bias: bool = False,
) -> tuple[bool, bool, np.ndarray | None]:
    """Classify a 1D seq_mask (or 2D pair_mask) for SM90 cuDNN triangle attention.

    Returns ``(is_contiguous_prefix, needs_kv_perm, kv_perm_int32_or_none)``:
      - Contiguous right-padded prefix: ``(True, False, None)`` (zero-gather fast path).
      - 1D mask with interior gap(s): ``(False, True, perm)`` where
        ``perm = concat(live_indices, pad_indices)`` is a stable ``int32[S]`` bijection
        (relative order preserved within live and padded groups).
      - Non-factorizable 2D gap mask, tracer, empty, non-finite, or wrong rank:
        ``(False, False, None)``.
    """
    valid = _host_valid_mask(mask, is_additive_bias=is_additive_bias)
    if valid is None:
        return False, False, None
    if valid.ndim == 2:
        rows_ok = valid.shape[1] <= 1 or bool(np.all(valid[:, :-1] | ~valid[:, 1:]))
        cols_ok = valid.shape[0] <= 1 or bool(np.all(valid[:-1, :] | ~valid[1:, :]))
        if rows_ok and cols_ok:
            return True, False, None
        return False, False, None
    if valid.shape[0] <= 1 or bool(np.all(valid[:-1] | ~valid[1:])):
        return True, False, None
    live_idx = np.flatnonzero(valid).astype(np.int32)
    pad_idx = np.flatnonzero(~valid).astype(np.int32)
    return False, True, np.concatenate([live_idx, pad_idx], axis=0)


def _resolve_sm90_cudnn_tri_attn_decision(
    attn_module,
    q_data,
    bias,
    nonbatched_bias,
    *,
    bsz: int,
    n_qo: int,
    n_kv: int,
    num_head: int,
    kd: int,
    requested_backend: str,
    effective_vram_gib: float | None = None,
    kv_perm=None,
    allow_batch_chunk: bool = False,
    validation_mode: bool | None = None,
) -> tuple[bool, int | None]:
    """Atomically resolve ``(use_sm90, batch_chunk)`` with a single live VRAM query.

    Preserves ``chunk_b == 0`` strictly as ``(False, None)`` so callers fall back to ``cuex``
    rather than dispatching unchunked.
    """
    mode = sm90_cudnn_tri_attn_mode()
    if mode == "0":
        return False, None
    if requested_backend in ("stock", "chunked"):
        return False, None
    has_prefix = bool(attn_module.global_config.get("contiguous_prefix_mask", False))
    has_kv_perm = (
        kv_perm is not None
        and bool(attn_module.global_config.get("tri_attn_kv_perm_enabled", True))
        and getattr(kv_perm, "ndim", None) == 1
        and int(kv_perm.shape[0]) == n_kv
        and jnp.issubdtype(kv_perm.dtype, jnp.integer)
    )
    if not (has_prefix or has_kv_perm):
        return False, None
    if nonbatched_bias is None or q_data.dtype not in (jnp.bfloat16, jnp.float16):
        return False, None
    if not (
        bsz >= 32
        and n_qo == n_kv
        and n_qo >= 16
        and (n_qo % 8 == 0)
        and kd in (16, 32)
        and bias.ndim == 4
        and bias.shape[1] == 1
        and bias.shape[2] == 1
        and bias.shape[3] == n_kv
        and (bias.shape[0] == bsz or bias.shape[0] == 1)
        and nonbatched_bias.ndim == 3
        and nonbatched_bias.shape == (num_head, n_qo, n_kv)
    ):
        return False, None
    cc = cuda_compute_capability()
    if mode == "auto":
        if cc != (9, 0) or n_qo < _SM90_CUDNN_TRI_ATTN_AUTO_MIN_N:
            return False, None
        is_val = (
            bool(attn_module.global_config.get("validation_mode", False))
            if validation_mode is None
            else bool(validation_mode)
        )
        gib = effective_cuda_vram_gib() if effective_vram_gib is None else float(effective_vram_gib)
        if allow_batch_chunk:
            resolved_chunk = resolve_sm90_cudnn_tri_attn_chunk_b(
                bsz,
                num_head,
                n_qo,
                n_kv,
                validation_mode=is_val,
                effective_vram_gib=gib,
            )
            if resolved_chunk == 0:
                return False, None
            return True, (None if resolved_chunk is None else int(resolved_chunk))
        fits = sm90_cudnn_tri_attn_fits_vram(
            bsz,
            num_head,
            n_qo,
            n_kv,
            effective_vram_gib=gib,
            validation_mode=is_val,
        )
        return fits, None
    # Explicit "1": allow Hopper/Blackwell/Ampere (and unknown cc=(0, 0) in mocked tests),
    # blocking Volta/Turing (sm_70/sm_75) which lack BF16 FlashAttention support.
    if cc[0] > 0 and cc[0] < 8:
        return False, None
    return True, None


def should_use_sm90_cudnn_tri_attn(
    attn_module,
    q_data,
    bias,
    nonbatched_bias,
    *,
    bsz: int,
    n_qo: int,
    n_kv: int,
    num_head: int,
    kd: int,
    requested_backend: str,
    effective_vram_gib: float | None = None,
    kv_perm=None,
    allow_batch_chunk: bool = False,
    validation_mode: bool | None = None,
) -> bool:
    """Return True when ``cuda_attention_forward`` may route to cuDNN ``key_value_seq_lengths`` SDPA."""
    use_sm90, _batch_chunk = _resolve_sm90_cudnn_tri_attn_decision(
        attn_module,
        q_data,
        bias,
        nonbatched_bias,
        bsz=bsz,
        n_qo=n_qo,
        n_kv=n_kv,
        num_head=num_head,
        kd=kd,
        requested_backend=requested_backend,
        effective_vram_gib=effective_vram_gib,
        kv_perm=kv_perm,
        allow_batch_chunk=allow_batch_chunk,
        validation_mode=validation_mode,
    )
    return use_sm90


def _cudnn_sm90_triangle_attention_guarded(
    q,
    k,
    v,
    tri_bias,
    tri_mask,
    *,
    scale: float,
    implementation: str = "cudnn",
    batch_chunk: int | None = None,
):
    """Run cuDNN SDPA triangle attention using ``key_value_seq_lengths`` only (no bool mask).

    Shapes:
      q, k, v: ``(B, S, H, D)`` (BTNH layout; zero transposes vs packed QKVG GEMM)
      tri_bias: ``(1, H, S, S)`` (broadcast across B so dBias reduces over B only)
      tri_mask: ``(B, S)`` bool, guaranteed contiguous right-padded prefix per row

    Dead (all-False) rows use safe dummy ``kv_len=1`` plus output zero-masking on
    ``has_valid`` so forward produces exact 0.0 and backward receives exact 0.0
    cotangent (preventing NaN and ensuring exact 0.0 dBias contribution from dead rows).

    When ``batch_chunk`` is set (``0 < batch_chunk < B``), shards only the outer
    batch axis ``B`` via ``jax.lax.scan`` (plus a remainder call if ``B % batch_chunk != 0``)
    so peak ``fmha_dbias`` workspace scales as ``batch_chunk`` while surrounding
    projections, ``TriMul``, and ``PairTransition`` remain unchunked.
    """
    if tri_bias.dtype != q.dtype:
        tri_bias = tri_bias.astype(q.dtype)
    mask_b = jnp.asarray(tri_mask, dtype=jnp.bool_)
    op = _make_sm90_cudnn_tri_attn_op(float(scale), str(implementation))
    bsz = int(q.shape[0])

    def _run_chunk(qc, kc, vc, mc):
        has_valid = jnp.any(mc, axis=-1)  # (chunk,)
        kvl = jnp.where(has_valid, jnp.sum(mc, axis=-1, dtype=jnp.int32), jnp.int32(1))
        oc = op(qc, kc, vc, tri_bias, kvl)
        return jnp.where(has_valid[:, None, None, None], oc, jnp.zeros((), dtype=oc.dtype))

    if batch_chunk is None or int(batch_chunk) <= 0 or int(batch_chunk) >= bsz:
        return _run_chunk(q, k, v, mask_b)

    chunk = int(batch_chunk)
    n_full = bsz // chunk
    rem = bsz - n_full * chunk
    outs = []
    if n_full > 0:
        full_len = n_full * chunk
        q_c = q[:full_len].reshape((n_full, chunk, *q.shape[1:]))
        k_c = k[:full_len].reshape((n_full, chunk, *k.shape[1:]))
        v_c = v[:full_len].reshape((n_full, chunk, *v.shape[1:]))
        m_c = mask_b[:full_len].reshape((n_full, chunk, *mask_b.shape[1:]))

        def _scan_body(carry, xs):
            return carry, _run_chunk(*xs)

        _, out_full = jax.lax.scan(_scan_body, None, (q_c, k_c, v_c, m_c))
        outs.append(out_full.reshape((full_len, *out_full.shape[2:])))
    if rem > 0:
        outs.append(
            _run_chunk(
                q[n_full * chunk :],
                k[n_full * chunk :],
                v[n_full * chunk :],
                mask_b[n_full * chunk :],
            )
        )
    return outs[0] if len(outs) == 1 else jnp.concatenate(outs, axis=0)


def cuda_attention_forward(attn_module, q_data, m_data, bias, nonbatched_bias=None, *, kv_perm=None):
    """Fused QKVG + Tier-1 cuEquivariance Flash Triangle Attention + flat-2D output GEMM.

    Returns None when the call should fall through to stock Attention.__call__
    (e.g., Template cross-attention where q_data is not m_data or gating=False).
    """
    if not is_cuda_backend():
        return None
    if not (q_data is m_data and attn_module.config.gating):
        return None
    if q_data.ndim != 3 or q_data.dtype not in (jnp.bfloat16, jnp.float16):
        return None

    key_dim = attn_module.config.get("key_dim", int(q_data.shape[-1]))
    value_dim = attn_module.config.get("value_dim", int(m_data.shape[-1]))
    num_head = attn_module.config.num_head
    if key_dim % num_head != 0 or value_dim % num_head != 0:
        return None
    kd = key_dim // num_head
    vd = value_dim // num_head
    if kd != vd:
        return None

    import haiku as hk
    from bindcraft.af import accel
    from bindcraft.af.alphafold.model.modules import glorot_uniform

    bsz, n_qo, c_in = int(q_data.shape[0]), int(q_data.shape[1]), int(q_data.shape[2])
    n_kv = int(m_data.shape[1])

    q_weights = hk.get_parameter("query_w", shape=(c_in, num_head, kd), dtype=q_data.dtype, init=glorot_uniform())
    k_weights = hk.get_parameter("key_w", shape=(c_in, num_head, kd), dtype=q_data.dtype, init=glorot_uniform())
    v_weights = hk.get_parameter("value_w", shape=(c_in, num_head, vd), dtype=q_data.dtype, init=glorot_uniform())
    gating_weights = hk.get_parameter(
        "gating_w", shape=(c_in, num_head, vd), dtype=q_data.dtype, init=hk.initializers.Constant(0.0)
    )
    gating_bias = hk.get_parameter(
        "gating_b", shape=(num_head, vd), dtype=q_data.dtype, init=hk.initializers.Constant(1.0)
    )

    requested_backend = attn_module.global_config.get("attention_backend", "stock")
    # Respect explicit fallback/reference attention routes ('chunked' during OOM recovery or 'stock').
    allow_native_tri = requested_backend not in ("stock", "chunked")
    scale = float(kd) ** (-0.5)
    # Check SM90 cuDNN WGMMA path before cueq_tri_attn_available() so eligible calls
    # never pay cuEquivariance import/self-test overhead.
    has_prefix = bool(attn_module.global_config.get("contiguous_prefix_mask", False))
    validation_mode = bool(attn_module.global_config.get("validation_mode", False))
    use_sm90, batch_chunk = _resolve_sm90_cudnn_tri_attn_decision(
        attn_module,
        q_data,
        bias,
        nonbatched_bias,
        bsz=bsz,
        n_qo=n_qo,
        n_kv=n_kv,
        num_head=num_head,
        kd=kd,
        requested_backend=requested_backend,
        kv_perm=kv_perm,
        allow_batch_chunk=True,
        validation_mode=validation_mode,
    )
    if use_sm90:
        init = hk.initializers.Constant(0.0) if attn_module.global_config.zero_init else glorot_uniform()
        o_weights = hk.get_parameter(
            "output_w", shape=(num_head, vd, attn_module.output_dim), dtype=q_data.dtype, init=init
        )
        o_bias = hk.get_parameter(
            "output_b", shape=(attn_module.output_dim,), dtype=q_data.dtype, init=hk.initializers.Constant(0.0)
        )
        from bindcraft import _cuda_triattn_layout
        from bindcraft.af.alphafold.model import remat_policy

        q_raw, k_raw, v_raw, g_raw = _cuda_triattn_layout.project_qkvg_packed(
            q_data, q_weights, k_weights, v_weights, gating_weights
        )
        tri_bias = nonbatched_bias[None, ...]  # [1, H, S, S]
        tri_mask = (bias > -1e4)[:, 0, 0, :]  # [bsz_or_1, S_kv]
        effective_kv_perm = None if has_prefix else kv_perm
        if effective_kv_perm is not None:
            # Compact only the key/value axis S; Q, gate, output, dropout, and residual stay logical.
            # JAX autodiff automatically inverse-permutes dK, dV, and dBias (deterministic scatter via unique_indices).
            k_raw = jnp.take(k_raw, effective_kv_perm, axis=1, unique_indices=True)
            v_raw = jnp.take(v_raw, effective_kv_perm, axis=1, unique_indices=True)
            tri_mask = jnp.take(tri_mask, effective_kv_perm, axis=1)
            tri_bias = jnp.take(tri_bias, effective_kv_perm, axis=-1, unique_indices=True)
        if tri_mask.shape[0] == 1 and bsz > 1:
            tri_mask = jnp.broadcast_to(tri_mask, (bsz, n_kv))

        out_bshd = _cudnn_sm90_triangle_attention_guarded(
            q_raw,
            k_raw,
            v_raw,
            tri_bias,
            tri_mask,
            scale=scale,
            implementation="cudnn",
            batch_chunk=batch_chunk,
        )
        if remat_policy.should_tag_tri_attn_checkpoint(attn_module.global_config):
            from jax.ad_checkpoint import checkpoint_name

            out_bshd = checkpoint_name(out_bshd, remat_policy.CUDA_TRI_ATTN_CHECKPOINT_NAME)
        return _cuda_triattn_layout.gate_and_project_output_flat(
            out_bshd, g_raw, gating_bias, o_weights, o_bias
        )

    use_cueq_tri = (
        allow_native_tri
        and nonbatched_bias is not None
        and q_data.dtype == jnp.bfloat16
        and bsz >= 32
        and n_qo == n_kv
        and n_qo >= 16
        and kd in (16, 32)
        and bias.ndim == 4
        and bias.shape[1] == 1
        and bias.shape[2] == 1
        and bias.shape[3] == n_kv
        and (bias.shape[0] == bsz or bias.shape[0] == 1)
        and nonbatched_bias.ndim == 3
        and nonbatched_bias.shape == (num_head, n_qo, n_kv)
        and cueq_tri_attn_available()
    )
    if use_cueq_tri:
        init = hk.initializers.Constant(0.0) if attn_module.global_config.zero_init else glorot_uniform()
        o_weights = hk.get_parameter(
            "output_w", shape=(num_head, vd, attn_module.output_dim), dtype=q_data.dtype, init=init
        )
        o_bias = hk.get_parameter(
            "output_b", shape=(attn_module.output_dim,), dtype=q_data.dtype, init=hk.initializers.Constant(0.0)
        )
        import cuequivariance_jax as cuex
        from bindcraft import _cuda_triattn_layout

        dev_key = _active_cuda_device_key()
        pad_kv8 = bool(_CUEQ_ACTIVE_PAD_KV8.get(dev_key, False))
        tri_bias = nonbatched_bias[None, None, ...]  # [1, 1, H, S, S]
        tri_mask = (bias > -1e4)[None, ...]  # [1, bsz_or_1, 1, 1, S_kv]
        if tri_mask.shape[1] == 1 and bsz > 1:
            tri_mask = jnp.broadcast_to(tri_mask, (1, bsz, 1, 1, n_kv))

        def _attend_bhsd(q, k, v):
            return _cueq_triangle_attention_guarded(
                cuex, q, k, v, tri_bias, tri_mask, scale=scale, pad_kv8=pad_kv8
            )

        return _cuda_triattn_layout.cueq_triangle_attention_with_layout(
            q_data,
            q_weights,
            k_weights,
            v_weights,
            gating_weights,
            gating_bias,
            o_weights,
            o_bias,
            _attend_bhsd,
        )

    w_all = jnp.concatenate([q_weights, k_weights, v_weights, gating_weights], axis=1).reshape(
        (c_in, 4 * num_head * kd)
    )
    qkvg = jnp.matmul(q_data.reshape((bsz * n_qo, c_in)), w_all).reshape((bsz, n_qo, 4, num_head, kd))
    q_raw, k_raw, v_raw, g_raw = jnp.unstack(qkvg, axis=2)
    gate_pre = g_raw + gating_bias

    # Apply query scaling exactly once before BC2's accel.attend (which uses scale=1.0).
    q = q_raw * jnp.asarray(scale, dtype=q_data.dtype)
    k = k_raw
    v = v_raw
    weighted_avg = accel.attend(
        q,
        k,
        v,
        bias,
        nonbatched_bias,
        backend=requested_backend,
        chunk_size=attn_module.global_config.get("attention_chunk_size", 256),
    )
    from bindcraft.af.alphafold.model import remat_policy

    if remat_policy.should_tag_tri_attn_checkpoint(attn_module.global_config):
        from jax.ad_checkpoint import checkpoint_name

        weighted_avg = checkpoint_name(weighted_avg, remat_policy.CUDA_TRI_ATTN_CHECKPOINT_NAME)

    weighted_avg = weighted_avg * jax.nn.sigmoid(gate_pre)

    init = hk.initializers.Constant(0.0) if attn_module.global_config.zero_init else glorot_uniform()
    o_weights = hk.get_parameter(
        "output_w", shape=(num_head, vd, attn_module.output_dim), dtype=q_data.dtype, init=init
    )
    o_bias = hk.get_parameter(
        "output_b", shape=(attn_module.output_dim,), dtype=q_data.dtype, init=hk.initializers.Constant(0.0)
    )
    return (
        jnp.matmul(
            weighted_avg.reshape((bsz * n_qo, num_head * vd)),
            o_weights.reshape((num_head * vd, attn_module.output_dim)),
        )
        + o_bias
    ).reshape((bsz, n_qo, attn_module.output_dim))


def _linear_params(name: str, in_dim: int, out_dim: int, dtype, initializer: str = "linear", bias_init: float = 0.0):
    import haiku as hk
    from bindcraft.af.alphafold.model import common_modules

    with hk.experimental.name_scope(name):
        w_init = common_modules.get_initializer_scale(initializer, (in_dim,))
        w = hk.get_parameter("weights", (in_dim, out_dim), dtype, w_init)
        b = hk.get_parameter("bias", (out_dim,), dtype, hk.initializers.Constant(bias_init))
    return w, b


_CUEQ_TRIMUL_SELFTEST_CACHE: dict[tuple[str, str, bool], bool] = {}


def _pure_jax_tri_mul_ref(
    a,
    *,
    direction: str,
    mask,
    norm_in_weight,
    norm_in_bias,
    p_in_weight,
    p_in_bias,
    g_in_weight,
    g_in_bias,
    norm_out_weight,
    norm_out_bias,
    p_out_weight,
    p_out_bias,
    g_out_weight,
    g_out_bias,
):
    """Pure-JAX float32 reference for cuex.triangle_multiplicative_update."""
    def _ln(t, w, b):
        tf = t.astype(jnp.float32)
        mean = jnp.mean(tf, axis=-1, keepdims=True)
        var = jnp.mean((tf - mean) ** 2, axis=-1, keepdims=True)
        return (tf - mean) * jax.lax.rsqrt(var + 1e-5) * w.astype(jnp.float32) + b.astype(jnp.float32)

    xn = _ln(a, norm_in_weight, norm_in_bias)
    p = jnp.matmul(xn, p_in_weight.astype(jnp.float32).T) + p_in_bias.astype(jnp.float32)
    g = jax.nn.sigmoid(jnp.matmul(xn, g_in_weight.astype(jnp.float32).T) + g_in_bias.astype(jnp.float32))
    ab = p * g * mask.astype(jnp.float32)[..., None]
    left, right = jnp.split(ab, 2, axis=-1)
    eq = "ikc,jkc->ijc" if direction == "outgoing" else "kic,kjc->ijc"
    z = jnp.einsum(eq, left, right)
    zn = _ln(z, norm_out_weight, norm_out_bias)
    out = jnp.matmul(zn, p_out_weight.astype(jnp.float32).T) + p_out_bias.astype(jnp.float32)
    go = jax.nn.sigmoid(jnp.matmul(xn, g_out_weight.astype(jnp.float32).T) + g_out_bias.astype(jnp.float32))
    return out * go


def _run_cueq_tri_mul_selftest(cuex, require_bwd: bool = False) -> tuple[bool, str]:
    """128x128 masked forward (and optional value_and_grad) self-test for cuEq Triton TriMul.

    cuEquivariance 0.14 falls back to pure-JAX for N <= 100, so N=128, C=128 is required
    to actually compile and execute the Triton kernel (catching PTX/ptxas mismatches).
    """
    rng = np.random.default_rng(7)
    n, c = 128, 128
    valid_n = 96
    x_np = rng.standard_normal((n, n, c)).astype(np.float32) * 0.2
    m1d = (np.arange(n) < valid_n).astype(np.float32)
    mask_np = m1d[:, None] * m1d[None, :]
    x = jnp.asarray(x_np * mask_np[:, :, None], dtype=jnp.bfloat16)
    mask = jnp.asarray(mask_np, dtype=jnp.bfloat16)
    ones = jnp.ones((c,), dtype=jnp.bfloat16)
    zeros = jnp.zeros((c,), dtype=jnp.bfloat16)
    w_in = jnp.asarray(rng.standard_normal((2 * c, c)) * 0.1, dtype=jnp.bfloat16)
    b_in = jnp.zeros((2 * c,), dtype=jnp.bfloat16)
    w_g = jnp.asarray(rng.standard_normal((2 * c, c)) * 0.1, dtype=jnp.bfloat16)
    b_g = jnp.ones((2 * c,), dtype=jnp.bfloat16)
    w_out = jnp.asarray(rng.standard_normal((c, c)) * 0.1, dtype=jnp.bfloat16)
    w_go = jnp.asarray(rng.standard_normal((c, c)) * 0.1, dtype=jnp.bfloat16)
    b_go = jnp.ones((c,), dtype=jnp.bfloat16)
    w_loss = (
        jnp.asarray(rng.standard_normal((n, n, c)) * 0.5, dtype=jnp.float32)
        if require_bwd
        else None
    )
    for direction in ("outgoing", "incoming"):
        if not require_bwd:
            out = jax.jit(
                lambda a, _dir=direction: cuex.triangle_multiplicative_update(
                    a, direction=_dir, mask=mask,
                    norm_in_weight=ones, norm_in_bias=zeros,
                    p_in_weight=w_in, p_in_bias=b_in,
                    g_in_weight=w_g, g_in_bias=b_g,
                    norm_out_weight=ones, norm_out_bias=zeros,
                    p_out_weight=w_out, p_out_bias=zeros,
                    g_out_weight=w_go, g_out_bias=b_go,
                )
            )(x)
            ref_out = jax.jit(
                lambda a, _dir=direction: _pure_jax_tri_mul_ref(
                    a, direction=_dir, mask=mask,
                    norm_in_weight=ones, norm_in_bias=zeros,
                    p_in_weight=w_in, p_in_bias=b_in,
                    g_in_weight=w_g, g_in_bias=b_g,
                    norm_out_weight=ones, norm_out_bias=zeros,
                    p_out_weight=w_out, p_out_bias=zeros,
                    g_out_weight=w_go, g_out_bias=b_go,
                )
            )(x.astype(jnp.float32))
            out_np = np.asarray(out, dtype=np.float32)
            ref_np = np.asarray(ref_out, dtype=np.float32)
            if out_np.shape != (n, n, c) or not np.all(np.isfinite(out_np)):
                return False, f"direction={direction} non-finite or bad shape {out_np.shape}"
            out_cos = _cos_sim(out_np, ref_np)
            dead_max = float(np.max(np.abs(out_np[mask_np < 0.5])))
            if not (out_cos > 0.99 and dead_max <= 1e-2):
                return False, f"direction={direction} fwd mismatch out_cos={out_cos:.5f} dead_max={dead_max:.4e}"
        else:
            def _cueq_loss(a, _dir=direction):
                y = cuex.triangle_multiplicative_update(
                    a, direction=_dir, mask=mask,
                    norm_in_weight=ones, norm_in_bias=zeros,
                    p_in_weight=w_in, p_in_bias=b_in,
                    g_in_weight=w_g, g_in_bias=b_g,
                    norm_out_weight=ones, norm_out_bias=zeros,
                    p_out_weight=w_out, p_out_bias=zeros,
                    g_out_weight=w_go, g_out_bias=b_go,
                )
                return jnp.sum(y.astype(jnp.float32) * w_loss), y

            def _ref_loss(a, _dir=direction):
                y = _pure_jax_tri_mul_ref(
                    a, direction=_dir, mask=mask,
                    norm_in_weight=ones, norm_in_bias=zeros,
                    p_in_weight=w_in, p_in_bias=b_in,
                    g_in_weight=w_g, g_in_bias=b_g,
                    norm_out_weight=ones, norm_out_bias=zeros,
                    p_out_weight=w_out, p_out_bias=zeros,
                    g_out_weight=w_go, g_out_bias=b_go,
                )
                return jnp.sum(y * w_loss), y

            (val, out), grad_x = jax.jit(jax.value_and_grad(_cueq_loss, has_aux=True))(x)
            (_, ref_out), ref_grad_x = jax.jit(jax.value_and_grad(_ref_loss, has_aux=True))(x.astype(jnp.float32))
            out_np = np.asarray(out, dtype=np.float32)
            grad_np = np.asarray(grad_x, dtype=np.float32)
            if out_np.shape != (n, n, c) or not np.all(np.isfinite(out_np)):
                return False, f"direction={direction} bwd non-finite or bad out shape {out_np.shape}"
            if grad_np.shape != (n, n, c) or not np.all(np.isfinite(grad_np)) or not np.isfinite(float(val)):
                return False, f"direction={direction} bwd non-finite grad or loss"
            out_cos = _cos_sim(out_np, ref_out)
            grad_cos = _cos_sim(grad_np, ref_grad_x)
            if not (out_cos > 0.99 and grad_cos > 0.99):
                return False, (
                    f"direction={direction} bwd mismatch out_cos={out_cos:.5f} grad_cos={grad_cos:.5f}"
                )
    return True, ""


def _ensure_writable_triton_cache_dir() -> None:
    """Ensure TRITON_CACHE_DIR points to a trusted writable directory for non-CLI library callers under read-only $HOME."""
    if os.environ.get("TRITON_CACHE_DIR", "").strip():
        return
    import bindcraft
    default_tmp = getattr(bindcraft, "_DEFAULT_TMP_XLA_CACHE", None)
    candidates: list[str] = []
    jax_cache = os.environ.get("JAX_COMPILATION_CACHE_DIR", "").strip()
    if jax_cache and jax_cache != default_tmp:
        candidates.append(os.path.join(jax_cache, "triton"))
    st_dir = _selftest_cache_dir()
    if st_dir:
        candidates.append(os.path.join(st_dir, "triton"))
    for cand in candidates:
        if _secure_writable_dir(cand, require_private=False):
            os.environ["TRITON_CACHE_DIR"] = cand
            return
    try:
        os.environ["TRITON_CACHE_DIR"] = _private_tmp_cache_dir("turbocraft2_triton")
    except OSError:
        pass


def cueq_tri_mul_selftest_ok(require_bwd: bool = False) -> bool:
    """Return True if cuEquivariance Triton TriMul passes cached runtime self-test."""
    if _env_disabled("BC2_CUDA_TRI_MUL") or not is_cuda_backend():
        return False
    _ensure_writable_triton_cache_dir()
    dev_key = _active_cuda_device_key()
    triton_ver = _pkg_version("triton") or "unknown"
    req_bwd = bool(require_bwd)
    cache_key = (dev_key, triton_ver, req_bwd)
    if cache_key in _CUEQ_TRIMUL_SELFTEST_CACHE:
        return _CUEQ_TRIMUL_SELFTEST_CACHE[cache_key]
    try:
        _preload_nvidia_pip_libs()
        import cuequivariance_jax as cuex
        fp = _selftest_fingerprint(
            "cueq_tri_mul",
            False,
            extra={"triton": triton_ver, "require_bwd": req_bwd},
        )
        if _read_cached_selftest(fp) is True:
            _CUEQ_TRIMUL_SELFTEST_CACHE[cache_key] = True
            return True
        with jax.ensure_compile_time_eval():
            ok, diag = _run_cueq_tri_mul_selftest(cuex, require_bwd=req_bwd)
        if ok:
            _write_cached_selftest(fp, True)
            _CUEQ_TRIMUL_SELFTEST_CACHE[cache_key] = True
            return True
        warnings.warn(
            f"cuEquivariance CUDA TriMul self-test failed ({diag}); falling back to PG4.",
            RuntimeWarning,
        )
    except Exception as exc:
        warnings.warn(
            f"cuEquivariance CUDA TriMul unavailable ({exc!r}); falling back to PG4.",
            RuntimeWarning,
        )
    _CUEQ_TRIMUL_SELFTEST_CACHE[cache_key] = False
    return False


def should_use_cueq_tri_mul(
    n: int,
    global_config,
    *,
    fast_kernels_enabled: bool | None = None,
) -> bool:
    """Unified TriMul cuEquivariance dispatch policy shared by CUDA fast path and module fallback.

    Precedence rules:
      1. Explicit ``BC2_CUDA_TRI_MUL_IMPL=pg4`` ALWAYS overrides ``global_config.use_cueq`` -> False.
      2. Explicit ``BC2_CUDA_TRI_MUL_IMPL=val_cueq`` is strictly validation-only (``validation_mode=True``,
         ``fast_kernels=True``, ``N >= 128``) even when ``global_config.use_cueq=True``.
      3. Explicit ``BC2_CUDA_TRI_MUL_IMPL=cueq`` forces cuEq everywhere when ``fast_kernels=True`` and
         fwd+bwd selftest passes.
      4. When ``BC2_CUDA_TRI_MUL_IMPL`` is unset (default PG4), explicit ``global_config.use_cueq=True``
         opts into cuEq ONLY for ``N >= 128`` with qualified availability.
    """
    raw_impl = os.environ.get("BC2_CUDA_TRI_MUL_IMPL", "").strip().lower()
    if raw_impl == "pg4":
        return False

    val_mode = bool(global_config.get("validation_mode", False)) if global_config is not None else False
    fk = (
        bool(global_config.get("fast_kernels", True))
        if fast_kernels_enabled is None and global_config is not None
        else bool(True if fast_kernels_enabled is None else fast_kernels_enabled)
    )
    from bindcraft.af import accel

    if raw_impl == "val_cueq":
        if not (fk and val_mode and int(n) >= 128):
            return False
        return bool(accel.cueq_tri_mul_available())

    if raw_impl == "cueq":
        if not fk:
            return False
        return bool(accel.cueq_tri_mul_available(require_bwd=True))

    if raw_impl == "":
        use_gc_cueq = bool(global_config.get("use_cueq", False)) if global_config is not None else False
        if not (use_gc_cueq and int(n) >= 128):
            return False
        return bool(
            accel.cueq_tri_mul_available(require_bwd=True)
            if not val_mode
            else accel.cueq_tri_mul_available()
        )

    return False


def active_tri_mul_mode(fast_kernels: bool = True) -> str:
    """Resolve effective CUDA TriangleMultiplication backend ('stock', 'pg4', 'pg4+val_cueq', 'cueq')."""
    if not fast_kernels or _env_disabled("BC2_FAST_KERNELS") or _env_disabled("BC2_CUDA_TRI_MUL") or not is_cuda_backend():
        return "stock"
    req = os.environ.get("BC2_CUDA_TRI_MUL_IMPL", "pg4").strip().lower()
    if req in ("cueq", "val_cueq"):
        from bindcraft.af import accel
        available = (
            accel.cueq_tri_mul_available(require_bwd=True)
            if req == "cueq"
            else accel.cueq_tri_mul_available()
        )
        if available:
            return "cueq" if req == "cueq" else "pg4+val_cueq"
    return "pg4"


def cuda_tri_mul_forward(tm_module, left_act, left_mask):
    """Pure-JAX/cuBLAS PG4 fused TriangleMultiplication (fused & unfused layouts).

    Default ``BC2_CUDA_TRI_MUL_IMPL=pg4`` runs zero-Triton PG4 + strided batched cuBLAS.
    Set ``BC2_CUDA_TRI_MUL_IMPL=val_cueq`` to opt in to cuEquivariance Triton TriMul on
    CUDA validation (``validation_mode=True``, ``N >= 128``) when qualified Triton is installed,
    or ``BC2_CUDA_TRI_MUL_IMPL=cueq`` to force cuEq everywhere.
    """
    if not is_cuda_backend() or _env_disabled("BC2_CUDA_TRI_MUL"):
        return None
    c = tm_module.config
    gc = tm_module.global_config
    eq = str(c.equation).replace(" ", "")
    if (
        left_act.dtype not in (jnp.bfloat16, jnp.float16)
        or left_act.ndim != 3
        or left_act.shape[0] != left_act.shape[1]
        or left_mask.ndim != 2
        or left_mask.shape != left_act.shape[:2]
        or eq not in ("ikc,jkc->ijc", "kjc,kic->ijc")
    ):
        return None

    n = int(left_act.shape[0])
    if (
        c.fuse_projection_weights
        and int(c.num_intermediate_channel) == int(left_act.shape[-1])
        and should_use_cueq_tri_mul(n, gc, fast_kernels_enabled=bool(gc.get("fast_kernels", True)))
    ):
        _preload_nvidia_pip_libs()
        return tm_module._cueq_triangle_multiplication(left_act, left_mask)

    from bindcraft.af.alphafold.model import common_modules, modules, utils

    c_in = int(left_act.shape[-1])
    c_mid = int(c.num_intermediate_channel)
    incoming = eq == "kjc,kic->ijc"

    if c.fuse_projection_weights:
        norm_act = modules._layer_norm(axis=-1, name="left_norm_input")(left_act)
        w_p, b_p = _linear_params("projection", c_in, 2 * c_mid, norm_act.dtype, "linear", 0.0)
        w_g, b_g = _linear_params("gate", c_in, 2 * c_mid, norm_act.dtype, utils.final_init(gc), 1.0)
        w_pg = jnp.concatenate([w_p, w_g], axis=1)
    else:
        norm_act = common_modules.LayerNorm(
            axis=[-1], create_scale=True, create_offset=True, name="layer_norm_input"
        )(left_act)
        w_lp, b_lp = _linear_params("left_projection", c_in, c_mid, norm_act.dtype, "linear", 0.0)
        w_rp, b_rp = _linear_params("right_projection", c_in, c_mid, norm_act.dtype, "linear", 0.0)
        w_lg, b_lg = _linear_params("left_gate", c_in, c_mid, norm_act.dtype, utils.final_init(gc), 1.0)
        w_rg, b_rg = _linear_params("right_gate", c_in, c_mid, norm_act.dtype, utils.final_init(gc), 1.0)
        w_pg = jnp.concatenate([w_lp, w_rp, w_lg, w_rg], axis=1)
        b_p = jnp.concatenate([b_lp, b_rp], axis=0)
        b_g = jnp.concatenate([b_lg, b_rg], axis=0)

    from bindcraft import _pallas_trimul

    norm_2d = norm_act.reshape((n * n, c_in))
    ab_t = _pallas_trimul.pg4_trimul_prologue_ab_t(
        norm_2d, w_pg, b_p, b_g, left_mask, n=n, c_mid=c_mid
    )
    a_t, b_t = jnp.split(ab_t, 2, axis=0)
    if incoming:
        act_t = jnp.matmul(jnp.swapaxes(b_t, -1, -2), a_t)
    else:
        act_t = jnp.matmul(a_t, jnp.swapaxes(b_t, -1, -2))
    act = jnp.transpose(act_t, (1, 2, 0))

    if c.fuse_projection_weights:
        act = modules._layer_norm(axis=-1, name="center_norm")(act)
    else:
        act = common_modules.LayerNorm(
            axis=[-1], create_scale=True, create_offset=True, name="center_layer_norm"
        )(act)

    w_o, b_o = _linear_params("output_projection", c_mid, c_in, act.dtype, utils.final_init(gc), 0.0)
    w_go, b_go = _linear_params("gating_linear", c_in, c_in, norm_act.dtype, utils.final_init(gc), 1.0)
    out_2d = jnp.matmul(act.reshape((n * n, c_mid)), w_o) + b_o
    go_2d = jax.nn.sigmoid(jnp.matmul(norm_2d, w_go) + b_go)
    return (out_2d * go_2d).reshape((n, n, c_in))


def flat_transition_forward(trans_module, act, mask):
    """Flat-2D Transition GEMMs (shared by CUDA and Metal when unchunked)."""
    if (
        trans_module.global_config.subbatch_size is not None
        or act.dtype not in (jnp.bfloat16, jnp.float16)
        or act.ndim != 3
    ):
        return None
    if is_cuda_backend() and act.dtype == jnp.bfloat16:
        from bindcraft import _pallas_transition_cuda

        fused = _pallas_transition_cuda.cuda_fused_transition_forward(trans_module, act, mask)
        if fused is not None:
            return fused
    from bindcraft.af.alphafold.model import common_modules, utils

    b, n, nc = int(act.shape[0]), int(act.shape[1]), int(act.shape[2])
    num_intermediate = int(nc * trans_module.config.num_intermediate_factor)
    act = common_modules.LayerNorm(
        axis=[-1], create_scale=True, create_offset=True, name="input_layer_norm"
    )(act)
    w1, b1 = _linear_params("transition1", nc, num_intermediate, act.dtype, "relu", 0.0)
    w2, b2 = _linear_params(
        "transition2", num_intermediate, nc, act.dtype, utils.final_init(trans_module.global_config), 0.0
    )
    h = jax.nn.relu(jnp.matmul(act.reshape((b * n, nc)), w1) + b1)
    return (jnp.matmul(h, w2) + b2).reshape((b, n, nc))


def _cuda_feature_enabled(name: str, *, fallback_env: str | None = None, default_on_cuda: bool = True) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if raw:
        return raw in _TRUE_VALUES
    if fallback_env is not None:
        fb = os.environ.get(fallback_env, "").strip().lower()
        if fb:
            return fb in _TRUE_VALUES
    return default_on_cuda and is_cuda_backend()


def single_seq_opt_enabled() -> bool:
    """Shared switch for MSACOL2 and fused MSARow bias only."""
    return _cuda_feature_enabled("BC2_CUDA_SINGLE_SEQ_OPT")


def msacol2_opt_enabled() -> bool:
    """Exact N_seq==2 MSAColumnAttention algebraic collapse."""
    return _cuda_feature_enabled("BC2_CUDA_MSACOL2_OPT", fallback_env="BC2_CUDA_SINGLE_SEQ_OPT")


def msarow_fused_bias_enabled() -> bool:
    """Fused Pallas Triton LayerNorm+projection+transpose for MSARow pair bias."""
    return _cuda_feature_enabled("BC2_CUDA_MSAROW_FUSED_BIAS", fallback_env="BC2_CUDA_SINGLE_SEQ_OPT")


def opm_fast_enabled() -> bool:
    """Fused-LR + transpose-free + hoisted-norm shallow-MSA OuterProductMean."""
    return _cuda_feature_enabled("BC2_CUDA_OPM_FAST", default_on_cuda=False)


def rec0_bb_only_enabled() -> bool:
    """Exact rigid-group-0 N/CA/C/CB output for intermediate recycles (rec0)."""
    return _cuda_feature_enabled("BC2_CUDA_REC0_BB_ONLY")


def fast_ipa_enabled() -> bool:
    """Exact InvariantPointAttention algebraic collapse."""
    return _cuda_feature_enabled("BC2_CUDA_FAST_IPA")


def fast_ipa_ijh_mode() -> str:
    """Contraction layout for IPA result_attention_over_2d ('einsum', 'matmul', 'bf16_matmul')."""
    raw = os.environ.get("BC2_CUDA_FAST_IPA_IJH_MODE", "einsum").strip().lower()
    if raw in ("einsum", "matmul", "bf16_matmul"):
        return raw
    return "einsum"


def bilinear_opm_forward(opm_module, act, mask, max_nseq: int = 8, *, opm_inv_norm=None):
    """Exact two-GEMM bilinear factorization for shallow-MSA OuterProductMean (1 <= N_seq <= 8)."""
    if (
        act.ndim != 3
        or int(act.shape[0]) < 1
        or int(act.shape[0]) > max_nseq
        or mask.ndim != 2
        or mask.shape != act.shape[:2]
    ):
        return None

    import haiku as hk
    from bindcraft.af.alphafold.model import common_modules

    gc = opm_module.global_config
    c = opm_module.config
    s, n, c_in = int(act.shape[0]), int(act.shape[1]), int(act.shape[2])
    co = int(c.num_outer_channel)
    out_c = int(opm_module.num_output_channel)

    mask_f = mask.astype(jnp.float32) if mask.dtype == jnp.bool_ else mask
    mask3 = mask_f[..., None].astype(act.dtype)
    act = common_modules.LayerNorm([-1], True, True, name="layer_norm_input")(act)

    use_fast_opm = opm_fast_enabled() and bool(gc.get("fast_kernels", True)) and not hk.running_init()
    if use_fast_opm:
        # Fuse left_projection + right_projection into a single flat-2D GEMM.
        w_l, b_l = _linear_params("left_projection", c_in, co, act.dtype, "linear", 0.0)
        w_r, b_r = _linear_params("right_projection", c_in, co, act.dtype, "linear", 0.0)
        w_lr = jnp.concatenate([w_l, w_r], axis=1)
        b_lr = jnp.concatenate([b_l, b_r], axis=0)
        lr = jnp.matmul(act.reshape((s * n, c_in)), w_lr) + b_lr
        lr = lr.reshape((s, n, 2 * co)) * mask3
        left_act, right_act = jnp.split(lr, 2, axis=-1)
    else:
        left_act = mask3 * common_modules.Linear(co, initializer="linear", name="left_projection")(act)
        right_act = mask3 * common_modules.Linear(co, initializer="linear", name="right_projection")(act)

    init_w = (
        hk.initializers.Constant(0.0)
        if gc.zero_init
        else hk.initializers.VarianceScaling(scale=2.0, mode="fan_in")
    )
    output_w = hk.get_parameter("output_w", shape=(co, co, out_c), dtype=act.dtype, init=init_w)
    output_b = hk.get_parameter("output_b", shape=(out_c,), dtype=act.dtype, init=hk.initializers.Constant(0.0))

    if use_fast_opm:
        # Contract right_act directly into (s, co_l, n, out_c) / avoid intermediate transpose(tmp).
        # W has shape (co_l, co_r, out_c); dot_general keeps layouts direct for cuBLASLt.
        tmp = jax.lax.dot_general(
            right_act,
            output_w,
            dimension_numbers=(((2,), (1,)), ((), ())),
        )  # [s, n, co_l, out_c]
        out = jax.lax.dot_general(
            left_act,
            tmp,
            dimension_numbers=(((0, 2), (0, 2)), ((), ())),
        ) + output_b  # [n, n, out_c]
        if opm_inv_norm is not None:
            return (out * opm_inv_norm.astype(out.dtype)).astype(act.dtype)
        norm = jnp.einsum("abc,adc->bdc", mask_f[..., None], mask_f[..., None])
        return (out / (1e-3 + norm)).astype(act.dtype)

    w_ecf = jnp.transpose(output_w, (1, 0, 2)).reshape((co, co * out_c))
    tmp = jnp.matmul(right_act.reshape((s * n, co)), w_ecf).reshape((s, n, co, out_c))
    tmp_2d = jnp.transpose(tmp, (0, 2, 1, 3)).reshape((s * co, n * out_c))
    left_2d = jnp.transpose(left_act, (1, 0, 2)).reshape((n, s * co))
    out = jnp.matmul(left_2d, tmp_2d).reshape((n, n, out_c)) + output_b

    norm = jnp.einsum("abc,adc->bdc", mask_f[..., None], mask_f[..., None])
    return (out / (1e-3 + norm)).astype(act.dtype)


def _is_last_axis_spec(spec, ndim: int, *, allow_empty: bool = False) -> bool:
    """Return True if a Haiku axis/param_axis spec refers solely to the last axis."""
    if spec is None:
        return allow_empty
    if isinstance(spec, (int, np.integer)) and not isinstance(spec, bool):
        return int(spec) in (-1, ndim - 1)
    if isinstance(spec, (tuple, list)):
        if len(spec) == 0:
            return allow_empty
        return (
            len(spec) == 1
            and isinstance(spec[0], (int, np.integer))
            and not isinstance(spec[0], bool)
            and int(spec[0]) in (-1, ndim - 1)
        )
    return False


_CUDA_LN_SUPPORTED_WIDTHS: tuple[int, ...] = (64, 128, 256, 512)
_CUDA_LN_MAX_I32_ELEMS: int = (1 << 31) - 1


def active_cuda_layernorm_mode(fast_kernels: bool = True, *, allow_interpret: bool = False) -> str:
    """Resolve effective CUDA LayerNorm backend ('pallas' or 'stock')."""
    if (
        not fast_kernels
        or _env_disabled("BC2_FAST_KERNELS")
        or not (is_cuda_backend() or allow_interpret)
    ):
        return "stock"
    impl = os.environ.get("BC2_CUDA_LN_IMPL", "pallas").strip().lower()
    if impl in ("", "pallas"):
        return "pallas"
    return "stock"


def cuda_layernorm_forward(ln_module, x: jnp.ndarray, *, interpret: bool | None = None):
    """Fused single-pass CUDA BF16 LayerNorm via Pallas Triton.

    Preserves common_modules.LayerNorm's exact Haiku parameter contract ('scale',
    'offset', vector shape (C,), dtype=float32, scale_init/offset_init, and
    _temp_create_scale/_temp_create_offset flags). Uses single-pass centered
    variance in FP32 (even when Haiku callers pass use_fast_variance=True) to
    prevent catastrophic cancellation on near-constant high-magnitude BF16 rows.
    Returns None whenever disabled or ineligible so common_modules.LayerNorm
    falls back cleanly to stock.
    """
    if active_cuda_layernorm_mode(fast_kernels=True, allow_interpret=(interpret is True)) != "pallas":
        return None

    if not hasattr(x, "dtype") or x.dtype != jnp.bfloat16 or x.ndim < 2:
        return None

    c = int(x.shape[-1])
    if c not in _CUDA_LN_SUPPORTED_WIDTHS:
        return None

    m = 1
    for dim in x.shape[:-1]:
        m *= int(dim)
    if m <= 0 or m * c > _CUDA_LN_MAX_I32_ELEMS:
        return None

    if not _is_last_axis_spec(getattr(ln_module, "axis", None), x.ndim, allow_empty=False):
        return None

    create_scale = bool(getattr(ln_module, "_temp_create_scale", False))
    create_offset = bool(getattr(ln_module, "_temp_create_offset", False))
    if (create_scale or create_offset) and not _is_last_axis_spec(
        getattr(ln_module, "param_axis", (-1,)), x.ndim, allow_empty=True
    ):
        return None

    try:
        eps = float(ln_module.eps)
    except (AttributeError, TypeError, ValueError):
        return None

    import haiku as hk

    param_shape = (c,)
    scale = None
    offset = None
    if create_scale:
        scale = hk.get_parameter("scale", param_shape, jnp.float32, init=ln_module.scale_init)
    if create_offset:
        offset = hk.get_parameter("offset", param_shape, jnp.float32, init=ln_module.offset_init)

    from bindcraft import _pallas_cuda

    return _pallas_cuda.pallas_layernorm_bf16(
        x, scale=scale, offset=offset, eps=eps, interpret=interpret
    )


def cuda_runtime_summary(
    fast_kernels: bool = True,
    attention_backend: str | None = None,
    *,
    n_res: int | None = None,
    use_remat: bool = True,
    validation_mode: bool = False,
) -> dict:
    """Return structured CUDA kernel/fallback/device/remat metadata for telemetry."""
    info = cuda_device_info()
    if not info["is_cuda"]:
        return {"backend": "non_cuda"}
    fk = bool(fast_kernels) and not _env_disabled("BC2_FAST_KERNELS")
    explicit_fallback = attention_backend in ("stock", "chunked")
    cueq_ok = fk and (not explicit_fallback) and cueq_tri_attn_available()
    sm90_mode = sm90_cudnn_tri_attn_mode()
    cc = cuda_compute_capability()
    sm90_eligible = (
        fk
        and (not explicit_fallback)
        and (
            (sm90_mode == "1" and (cc[0] == 0 or cc[0] >= 8))
            or (sm90_mode == "auto" and cc == (9, 0))
        )
    )
    dev_key = _active_cuda_device_key()
    tri_mul_active = active_tri_mul_mode(fk)
    if explicit_fallback:
        flash_attn_label = str(attention_backend)
    elif sm90_eligible and cueq_ok:
        flash_attn_label = "sm90_cudnn_tri_attn+cueq_tri_attn"
    elif sm90_eligible:
        flash_attn_label = "sm90_cudnn_tri_attn"
    elif cueq_ok:
        flash_attn_label = "cueq_tri_attn"
    else:
        flash_attn_label = "fallback"
    from bindcraft.af.alphafold.model import remat_policy

    remat_info = remat_policy.describe_remat_policy(
        n_res=n_res,
        use_remat=use_remat,
        fast_kernels=fk,
        validation_mode=validation_mode,
    )
    return {
        **info,
        "fast_kernels": fk,
        "flash_triangle_attention": flash_attn_label,
        "executed_attention_backend": flash_attn_label,
        "sm90_cudnn_tri_attn_mode": sm90_mode,
        "sm90_cudnn_tri_attn_eligible": bool(sm90_eligible),
        "pad_kv8": bool(_CUEQ_ACTIVE_PAD_KV8.get(dev_key, False)) if cueq_ok else False,
        "qkvg_fused": fk,
        "tri_mul_impl": tri_mul_active,
        "fused_layernorm": active_cuda_layernorm_mode(fk),
        "flat_transition": fk,
        "bilinear_opm": fk,
        "remat_policy": remat_info,
        "unchunked_max_len": recommended_cuda_unchunked_max_len() if (cueq_ok or sm90_eligible) else 384,
        "effective_vram_gib": round(effective_cuda_vram_gib(), 2),
        "foldjet_trimul_enabled": foldjet_trimul_enabled(),
        "foldjet_triattn_enabled": foldjet_triattn_enabled(),
        "foldjet_cublaslt_mode": foldjet_cublaslt_mode(),
    }


def foldjet_trimul_enabled() -> bool:
    if not is_cuda_backend():
        return False
    from bindcraft.cuda_foldjet import foldjet_ops
    return foldjet_ops.foldjet_trimul_enabled()


def foldjet_triattn_enabled() -> bool:
    if not is_cuda_backend():
        return False
    from bindcraft.cuda_foldjet import foldjet_ops
    return foldjet_ops.foldjet_triattn_enabled()


def foldjet_cublaslt_mode() -> int:
    if not is_cuda_backend():
        return 0
    from bindcraft.cuda_foldjet import foldjet_ops
    return foldjet_ops.foldjet_cublaslt_mode()


def maybe_foldjet_trimul_residual(
    tm_mod, left_act, left_mask, pair_seq_mask, *,
    add_residual: bool = True,
    drop_keep=None, drop_kr=None,
):
    from bindcraft.cuda_foldjet import foldjet_ops
    return foldjet_ops.maybe_foldjet_trimul_residual(
        tm_mod, left_act, left_mask, pair_seq_mask,
        add_residual=add_residual,
        drop_keep=drop_keep, drop_kr=drop_kr,
    )


def maybe_foldjet_triattn_residual(
    ta_mod, pair_act, pair_mask, pair_seq_mask, global_config=None, *,
    add_residual: bool = True,
    drop_keep=None, drop_kr=None,
):
    from bindcraft.cuda_foldjet import foldjet_ops
    return foldjet_ops.maybe_foldjet_triattn_residual(
        ta_mod, pair_act, pair_mask, pair_seq_mask,
        global_config=global_config, add_residual=add_residual,
        drop_keep=drop_keep, drop_kr=drop_kr,
    )
