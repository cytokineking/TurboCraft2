# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
# Governed by the Ariax Bio Source-Available License 1.2 (see LICENSE).
"""Optional direct AriaxFormers integration (stdlib-only at import time)."""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import cache
import glob
import hashlib
from importlib import import_module
from importlib.util import find_spec
import logging
import os
from pathlib import Path
import platform
import site
import sys
import sysconfig

_LOG = logging.getLogger("bindcraft._engine")
_FALSE_VALUES = frozenset({"0", "false", "f", "no", "n", "off"})
_TRUE_VALUES = frozenset({"1", "true", "t", "yes", "y", "on"})
_WARNED_MISSING = False
_FAST_KERNELS_CTX: ContextVar[bool | None] = ContextVar("tc2_fast_kernels", default=None)
_DSO_SHA_CACHE: dict[tuple[str, int, int], str] = {}
_SRC_DIGEST_CACHE: dict[str, str] = {}
_TPU_ENV_KEYS = ("TPU_ACCELERATOR_TYPE", "TPU_LIBRARY_PATH", "XRT_TPU_CONFIG", "TPU_VISIBLE_CHIPS")
_TPU_PCI_VENDOR = "0x1ae0"
_TPU_PCI_CLASS_PREFIXES = ("0x12", "0xff")

_ENV_ALIASES = {
    "BC2_CUDA_NATIVE_TRUNK": "AFM_NATIVE_TRUNK",
    "TC2_CUDA_MONOMER_NATIVE_TRUNK": "AFM_MONOMER_NATIVE_TRUNK",
    "TC2_CUDA_MONOMER_NATIVE_TRUNK_MIN_L": "AFM_MONOMER_NATIVE_TRUNK_MIN_L",
    "BC2_CUDA_NATIVE_EXTRA_TAPE_TIER": "AFM_EXTRA_TAPE_TIER",
    "BC2_CUDA_FP8": "AFM_FP8",
    "TC2_TRUNK_FP8_TM": "AFM_FP8_TM",
    "TC2_TRUNK_FP8_TM_BWD": "AFM_FP8_TM_BWD",
    "TC2_TRUNK_FP8_BWD_UNSAFE": "AFM_FP8_BWD_UNSAFE",
    "TC2_TRUNK_FP8_TAPE": "AFM_FP8_TAPE",
    "TC2_TRUNK_FP8_TA_F2": "AFM_FP8_TA_F2",
    "TC2_TRUNK_FP8_SM90_PT": "AFM_FP8_SM90_PT",
    "TC2_FP8_F16_ACC": "AFM_FP8_F16_ACC",
    "BC2_CUDA_NATIVE_SM_TF32": "AFM_SM_TF32",
    "BC2_CUDA_FOLDJET_CMDBUF": "AFM_CMDBUF",
    "BC2_CUDA_NATIVE_TRUNK_TAPE_TIER": "AFM_TAPE_TIER",
    "BC2_CUDA_NATIVE_AUX": "AFM_NATIVE_AUX",
    "BC2_CUDA_NATIVE_SM": "AFM_NATIVE_SM",
    "BC2_CUDA_GPU_THREEFRY": "AFM_GPU_THREEFRY",
    "BC2_FAST_KERNELS": "AFM_FAST_KERNELS",
    "TC2_FAST_KERNELS": "AFM_FAST_KERNELS",
}


@cache
def ariax_formers_available() -> bool:
    """Return True when ``ariax_formers`` can be imported (never checks versions)."""
    try:
        import_module("ariax_formers")
    except ModuleNotFoundError as exc:
        if exc.name == "ariax_formers" or (exc.name is None and "ariax_formers" in str(exc)):
            return False
        raise
    return True


def kernel_env(name: str, default=None):
    """Resolve canonical ``AFM_*`` aliases before ``TC2_*``/``BC2_*`` names."""
    if name.startswith(("BC2_TPU_", "TC2_TPU_")):
        suffix = name[8:]
        for cand in (f"AFM_TPU_{suffix}", f"TC2_TPU_{suffix}", f"BC2_TPU_{suffix}"):
            val = os.environ.get(cand)
            if val is not None and val != "":
                return val
        return default
    canonical = _ENV_ALIASES.get(name)
    if canonical is None and name.startswith("TC2_METAL_"):
        canonical = "AFM_METAL_" + name[10:]
    if canonical:
        val = os.environ.get(canonical)
        if val is not None and val != "":
            return val
    val = os.environ.get(name)
    return default if val is None or val == "" else val


def fast_kernels_allowed(fast_kernels: bool = True) -> bool:
    """Return True when fast kernels are requested and not globally or contextually disabled."""
    if not fast_kernels or _FAST_KERNELS_CTX.get() is False:
        return False
    if os.environ.get("AFM_DISABLE", "").strip().lower() in _TRUE_VALUES:
        return False
    if ariax_formers_available():
        from ariax_formers.core import cuda_env
        return cuda_env.fast_kernels_enabled()
    flag = (
        os.environ.get("AFM_FAST_KERNELS")
        or os.environ.get("TC2_FAST_KERNELS")
        or os.environ.get("BC2_FAST_KERNELS")
        or "1"
    )
    return flag.strip().lower() not in _FALSE_VALUES


@contextmanager
def fast_kernels_context(enabled: bool):
    """Temporarily restrict fast/native kernel dispatch in the current context."""
    requested = bool(enabled) and fast_kernels_allowed()
    token = _FAST_KERNELS_CTX.set(requested)
    afm_cm = nullcontext()
    if ariax_formers_available():
        from ariax_formers.core import cuda_env
        afm_cm = cuda_env.fast_kernels_context(requested)
    try:
        with afm_cm:
            yield
    finally:
        _FAST_KERNELS_CTX.reset(token)


def enabled(backend: str | None = None) -> bool:
    """Return True when fast kernels are requested for *backend* (independent of ariax-formers)."""
    if not fast_kernels_allowed():
        return False
    if backend is None:
        return True
    return os.environ.get("AFM_BACKEND", "auto").strip().lower() in ("", "auto", backend)


def _vfio_tpu_chip_indices() -> list[str]:
    indices: list[int] = []
    try:
        entries = glob.glob("/sys/class/vfio-dev/vfio*")
    except OSError:
        return []
    for entry in entries:
        suffix = os.path.basename(entry)[4:]
        if not suffix.isdigit():
            continue
        try:
            with open(os.path.join(entry, "device", "vendor"), encoding="utf-8") as fh:
                vendor = fh.read().strip().lower()
        except OSError:
            continue
        if vendor != _TPU_PCI_VENDOR:
            continue
        try:
            with open(os.path.join(entry, "device", "class"), encoding="utf-8") as fh:
                pci_class = fh.read().strip().lower()
        except OSError:
            pci_class = ""
        if pci_class and not pci_class.startswith(_TPU_PCI_CLASS_PREFIXES):
            continue
        indices.append(int(suffix))
    return [str(idx) for idx in sorted(set(indices))[:8]]


def _local_tpu_chip_indices() -> list[str]:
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


def _has_tpu_device_files(env=None) -> bool:
    mapping = os.environ if env is None else env
    if _local_tpu_chip_indices():
        return True
    try:
        vfio = glob.glob("/dev/vfio/*")
        if any(os.path.basename(p).isdigit() for p in vfio):
            return any(str(mapping.get(k, "") or "").strip() for k in _TPU_ENV_KEYS)
    except OSError:
        pass
    return False


def _native_metal_available() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64" and find_spec("metaljax") is not None


class _MetalExperimentalLogFilter(logging.Filter):
    """Suppress only JAX's benign 'Platform metal is experimental' notice."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            return "Platform 'metal' is experimental" not in record.getMessage()
        except Exception:
            return True


def _install_metal_experimental_log_filter() -> None:
    if (
        os.environ.get("TC2_VERBOSE_JAX", "").strip().lower() in _TRUE_VALUES
        or os.environ.get("AFM_VERBOSE", "").strip().lower() in _TRUE_VALUES
    ):
        return
    logger = logging.getLogger("jax._src.xla_bridge")
    if not any(isinstance(existing, _MetalExperimentalLogFilter) for existing in logger.filters):
        logger.addFilter(_MetalExperimentalLogFilter())


def configure_before_jax() -> None:
    """Apply pre-PJRT backend defaults without importing JAX."""
    if ariax_formers_available():
        from ariax_formers.af2 import get_metal_af2_backend
        get_metal_af2_backend().configure_before_jax()
    elif metal_requested():
        os.environ.setdefault("JAX_PLATFORMS", "metal")
    if metal_requested():
        _install_metal_experimental_log_filter()


def metal_requested() -> bool:
    if ariax_formers_available():
        from ariax_formers import af2
        return bool(af2.metal_requested())
    choice = (os.environ.get("JAX_PLATFORMS") or os.environ.get("JAX_PLATFORM_NAME", "")).strip()
    if choice:
        return choice.split(",")[0].strip().lower() == "metal"
    return _native_metal_available()


def tpu_requested(env=None) -> bool:
    if ariax_formers_available():
        from ariax_formers import af2
        return bool(af2.tpu_requested(env))
    mapping = os.environ if env is None else env
    choice = (mapping.get("JAX_PLATFORMS") or mapping.get("JAX_PLATFORM_NAME", "")).strip()
    if choice:
        return "tpu" in (token.strip().lower() for token in choice.split(","))
    return (
        bool(mapping.get("TPU_ACCELERATOR_TYPE") or mapping.get("TPU_VISIBLE_CHIPS")
             or mapping.get("TPU_LIBRARY_PATH") or mapping.get("XRT_TPU_CONFIG"))
        or _has_tpu_device_files(mapping)
    )


def create_runtime(*, backend=None, precision=None, reference: bool = False, options=None):
    """Build an AriaxFormers Af2Runtime via the public Direct AF2 API (or None if unavailable)."""
    if not ariax_formers_available():
        return None
    from ariax_formers import af2
    return af2.create_runtime(
        backend=backend,
        precision=precision,
        reference=reference,
        options=options,
    )


def engine_fingerprint(*, backend=None, precision=None, reference: bool = False, options=None):
    """Return the JSON-safe AriaxFormers runtime fingerprint dict (or None if unavailable)."""
    runtime = create_runtime(
        backend=backend,
        precision=precision,
        reference=reference,
        options=options,
    )
    return runtime.fingerprint() if runtime is not None else None


def _cached_file_sha16(path: Path) -> str:
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size)
    digest = _DSO_SHA_CACHE.get(key)
    if digest is None:
        with path.open("rb") as fh:
            digest = hashlib.file_digest(fh, "sha256").hexdigest()[:16]
        _DSO_SHA_CACHE[key] = digest
    return digest


def cuda_dso_tag(cc) -> str:
    """Hash prebuilt CUDA DSOs (or source digest) for XLA cache namespacing without loading JAX."""
    if not ariax_formers_available() or not fast_kernels_allowed():
        return "reference"
    from ariax_formers.jax import build

    try:
        arch = build.arch_flags(cc)[0] if cc else "cuda"
    except RuntimeError:
        return "reference"
    paths = build.prebuilt_trunk_libs(arch)
    if not paths:
        cached = _SRC_DIGEST_CACHE.get(arch)
        if cached is not None:
            return cached
        try:
            core_dig = build.core_source_only_digest(arch_tag=arch)
            ffi_dig = build.jax_ffi_source_digest(
                core_digest=core_dig, arch_tag=arch, jax_tag="", jaxlib_tag="",
            )
            tag = f"{arch}_src_{core_dig}_{ffi_dig}"
        except Exception:
            tag = f"{arch}_source"
        _SRC_DIGEST_CACHE[arch] = tag
        return tag
    digest = "_".join(_cached_file_sha16(Path(p)) for p in paths)
    return f"{arch}_{digest}"


def _valid_bundled_dir(name: str, cand: Path) -> bool:
    if name == "settings":
        return (cand / "core" / "default.json").is_file()
    if name == "scaffolds":
        return cand.is_dir() and any(cand.glob("*.cif"))
    return cand.is_dir()


def bundled_dir(name: str) -> Path:
    """Resolve shipped presets/scaffolds across checkouts, wheel unpacks, --target, sysconfig, prefix, and --user."""
    pkg_parent = Path(__file__).resolve().parents[2]
    candidates: list[Path] = [pkg_parent / name]
    candidates.extend(sorted(pkg_parent.glob(f"turbocraft2-*.data/data/share/turbocraft2/{name}")))
    data_dir = sysconfig.get_path("data")
    if data_dir:
        candidates.append(Path(data_dir) / "share" / "turbocraft2" / name)
    candidates.append(Path(sys.prefix) / "share" / "turbocraft2" / name)
    try:
        user_base = site.getuserbase()
    except Exception:
        user_base = None
    if user_base:
        candidates.append(Path(user_base) / "share" / "turbocraft2" / name)
    for cand in candidates:
        if _valid_bundled_dir(name, cand):
            return cand
    return Path(sys.prefix) / "share" / "turbocraft2" / name


def warn_missing_ariax_formers_once(backend: str | None = None) -> None:
    """Log one actionable warning per process when running fast kernels on an accelerator without ariax-formers."""
    global _WARNED_MISSING
    if _WARNED_MISSING or ariax_formers_available() or not fast_kernels_allowed():
        return
    if backend is None:
        if "jax" not in sys.modules:
            return
        try:
            backend = sys.modules["jax"].default_backend()
        except Exception:
            return
    norm = str(backend).strip().lower()
    if norm not in ("gpu", "cuda", "metal", "tpu"):
        return
    _WARNED_MISSING = True
    label = "CUDA" if norm in ("gpu", "cuda") else norm.upper()
    _LOG.warning(
        "ariax-formers is not installed; %s native kernels are disabled. "
        "Running pure-JAX%s fallbacks (install via "
        "`pip install ariax-formers` for native speed).",
        label,
        "/cuEquivariance" if label == "CUDA" else "",
    )
