# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
# Governed by the Ariax Bio Source-Available License 1.1 (see LICENSE).
# Derived in part from FreeBindCraft CUDA acceleration utilities (Ariax Bio, LLC)
# for TurboCraft2, an independent accelerated fork derived from BindCraft2.


"""TurboCraft2 worker allocation, release and admission for CUDA async pools."""
import ctypes

from bindcraft._engine import kernel_env
from bindcraft._engine.cuda import external_tape_mapped_bytes, is_cuda_backend
from bindcraft._gpu_env import (
    query_nvidia_smi_rows as _query_nvidia_smi_rows,
    visible_cuda_device_tokens as _visible_cuda_device_tokens,
)


def target_device():
    if not is_cuda_backend():
        return None
    import jax
    dev = jax.config.jax_default_device
    return dev if getattr(dev, "platform", "") in ("gpu", "cuda") else jax.devices()[0]


def _target_cuda_ordinal(dev):
    value = getattr(dev, "local_hardware_id", None)
    return int(getattr(dev, "id", 0) if value is None else value)


def _cuda_default_mempool_lib_and_handle():
    """Return (libcuda, CUmemoryPool) for the active target device under cuda_async, or (None, None)."""
    if kernel_env("XLA_PYTHON_CLIENT_ALLOCATOR", "").strip().lower() != "cuda_async":
        return None, None
    if not is_cuda_backend():
        return None, None
    dev_ordinal = _target_cuda_ordinal(target_device())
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
        lib.cuMemPoolTrimTo.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.cuMemPoolTrimTo.restype = ctypes.c_int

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
    target_dev = target_device()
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
                ) + external_tape_mapped_bytes()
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
        kernel_env("XLA_PYTHON_CLIENT_MEM_FRACTION")
        or kernel_env("XLA_CLIENT_MEM_FRACTION")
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
    if kernel_env("BC2_CUDA_ASYNC_RELEASE_THRESHOLD", "1").strip().lower() in ("0", "false", "f", "no", "n", "off"):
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
