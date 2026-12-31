# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
# Governed by the Ariax Bio Source-Available License 1.2 (see LICENSE).

"""In-process ``jax.vmap`` candidate validation engine for NVIDIA CUDA.

Unifies the shape/template-grouped T-batched validation design with strict
OOM downgrade safety (``B -> B // 2 -> 1`` serial fallback), safe
``_unwrap_jit`` handling, and ordered ``_build_cascade_plan`` survivor compaction.

Enabled by default (``BC2_CUDA_VAL_BATCH_SIZE=auto``) on CUDA for ``N <= 128``
(``B=10`` on ``>= 48 GiB`` effective VRAM, ``B=5`` on ``< 48 GiB``, ``B=1`` above
``N=128``); returns ``1`` on non-CUDA. Explicit integers ``0``/``1`` disable
batching, and ``2..16`` work on both CUDA and CPU JAX for deterministic testing
and benchmarking.
"""
from __future__ import annotations

from bindcraft._engine import kernel_env
from bindcraft._engine import cuda as cuda_engine
from bindcraft import _gpu_memory
from bindcraft._engine import metal as metal_engine
from collections import OrderedDict
from collections.abc import Callable, Sequence
import contextlib
import contextvars
import ctypes
import ctypes.util
import hashlib
import inspect
import math
import threading
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from bindcraft.protein import (
    BINDER_ALONE,
    Protein,
    ProteinStates,
    ResidueFlags,
    StructurePrediction,
    StructurePredictions,
)

ENV_VAL_BATCH_SIZE = "BC2_CUDA_VAL_BATCH_SIZE"
ENV_VAL_COMPLEX_GT160_B = "BC2_CUDA_VAL_COMPLEX_GT160_B"
ALLOWED_AUTO_BATCH_SIZES: tuple[int, ...] = (2, 3, 4, 5, 10)
BINDER_ALONE_BUCKETS_SMALL_VRAM: tuple[int, ...] = (2, 3, 5)
BINDER_ALONE_BUCKETS_LARGE_VRAM: tuple[int, ...] = (2, 3, 5, 10)
_MAX_EXPLICIT_BATCH_SIZE = 16
_CUDA_VMAP_PREDICT_CACHE_MAXSIZE = 16
_CUDA_VAL_FREE_VRAM_SAFETY_FRACTION = 0.75
_CUDA_VAL_RESERVED_HEADROOM_GIB = 1.5
_DEFAULT_MONOMER_TEMPLATE_CACHE_MAX_ENTRIES = 8
_MONOMER_PRECOMPUTER_CACHE_MAX_ENTRIES = 8
_FALSE_VALUES = frozenset({"0", "false", "f", "no", "n", "off"})
_FALLBACK_LOCK_INIT = threading.Lock()
_MONOMER_PRECOMPUTER_LOCK = threading.Lock()
_MONOMER_PRECOMPUTER_CACHE: OrderedDict[tuple, Callable] = OrderedDict()
_ACTIVE_MONOMER_TEMPLATE_CACHE: contextvars.ContextVar[MonomerTemplateCache | None] = (
    contextvars.ContextVar("tc2_cuda_monomer_template_cache", default=None)
)

# Predict arg order matches AlphaFoldDesignModel._compiled_complex_prediction (16 args, or 17/18 with tri_attn_kv_perm/static_embeds):
#   (params, key, sequence, atoms, atom_mask, residue_index, asym_id, entity_id,
#    interface_asym_id, seq_mask, flags, dropout, softmax_weight, one_hot_weight,
#    temperature, logit_scale[, tri_attn_kv_perm][, static_embeds])
_PREDICT_STATIC_IN_AXES = (None, 0, 0, None, None, None, None, None, None, None, None, None, None, None, None, None)
_PREDICT_DYNAMIC_SCALARS_IN_AXES = (None, 0, 0, None, None, None, None, None, None, None, None, None, 0, 0, 0, 0)
_PREDICT_STATIC_KV_PERM_IN_AXES = _PREDICT_STATIC_IN_AXES + (None,)
_PREDICT_DYNAMIC_SCALARS_KV_PERM_IN_AXES = _PREDICT_DYNAMIC_SCALARS_IN_AXES + (None,)

_PACKED_TEMPLATE_KEYS = (
    "atoms",
    "atom_mask",
    "residue_index",
    "asym_id",
    "entity_id",
    "interface_asym_id",
    "seq_mask",
    "flags",
)


def _unwrap_jit(fn: Callable) -> Callable:
    """Unwrap nested ``jax.jit`` callables without stripping ``value_and_grad``.

    ``functools.wraps`` inside ``jax.value_and_grad`` also sets ``__wrapped__``,
    so blindly reading ``__wrapped__`` would strip ``value_and_grad`` when given
    an un-jitted grad function.
    """
    while hasattr(fn, "lower") and hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    return fn


def _effective_vram_gib(vram_gib: float | None = None) -> float:
    if vram_gib is not None:
        val = float(vram_gib)
        return val if (math.isfinite(val) and val > 0.0) else 0.0
    try:
        val = float(_gpu_memory.effective_cuda_vram_gib())
        return val if (math.isfinite(val) and val > 0.0) else 0.0
    except Exception:
        return 0.0


def _query_cuda_mem_get_info() -> tuple[float, float] | None:
    """Query ``(free_gib, total_gib)`` via ``cudaMemGetInfo`` (or driver ``cuMemGetInfo_v2``).

    Returns ``None`` on any failure, non-zero status, invalid bounds, or non-finite value.
    """
    free_b = ctypes.c_size_t(0)
    total_b = ctypes.c_size_t(0)
    cudart_candidates: list[str] = []
    found = ctypes.util.find_library("cudart")
    if found:
        cudart_candidates.append(found)
    cudart_candidates.extend(("libcudart.so", "libcudart.so.13", "libcudart.so.12"))
    for soname in cudart_candidates:
        try:
            rt = ctypes.CDLL(soname)
            rt.cudaMemGetInfo.argtypes = [
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_size_t),
            ]
            rt.cudaMemGetInfo.restype = ctypes.c_int
            if rt.cudaMemGetInfo(ctypes.byref(free_b), ctypes.byref(total_b)) == 0:
                fb = float(free_b.value)
                tb = float(total_b.value)
                if math.isfinite(fb) and math.isfinite(tb) and tb > 0.0 and 0.0 <= fb <= tb:
                    return fb / float(1 << 30), tb / float(1 << 30)
                return None
        except Exception:
            continue
    try:
        drv = ctypes.CDLL("libcuda.so.1")
        drv.cuInit.argtypes = [ctypes.c_uint]
        drv.cuInit.restype = ctypes.c_int
        if drv.cuInit(0) != 0:
            return None
        drv.cuMemGetInfo_v2.argtypes = [
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        drv.cuMemGetInfo_v2.restype = ctypes.c_int
        if drv.cuMemGetInfo_v2(ctypes.byref(free_b), ctypes.byref(total_b)) == 0:
            fb = float(free_b.value)
            tb = float(total_b.value)
            if math.isfinite(fb) and math.isfinite(tb) and tb > 0.0 and 0.0 <= fb <= tb:
                return fb / float(1 << 30), tb / float(1 << 30)
    except Exception:
        pass
    return None


def live_cuda_free_vram_gib(
    *,
    query_mem_info: Callable[[], tuple[float, float] | None] | None = None,
    allocator_stats: dict[str, Any] | None = None,
    async_reserved_bytes: int | None = None,
    allocator_name: str | None = None,
) -> float | None:
    """Return live free VRAM headroom in GiB via ``cudaMemGetInfo``, failing closed to ``None``.

    Combines live ``cudaMemGetInfo`` with JAX allocator stats safely across both
    preallocated BFC (``bytes_limit > 0``) and ``cuda_async`` (adding back only
    reclaimable unused pool pages, never guessing from total card capacity).
    Returns ``None`` whenever live telemetry fails or produces invalid/non-finite values.
    """
    mem_fn = _query_cuda_mem_get_info if query_mem_info is None else query_mem_info
    try:
        info = mem_fn()
    except Exception:
        return None
    if info is None or len(info) != 2:
        return None
    try:
        raw_free_gib = float(info[0])
        total_gib = float(info[1])
    except Exception:
        return None
    if (
        not math.isfinite(raw_free_gib)
        or not math.isfinite(total_gib)
        or total_gib <= 0.0
        or raw_free_gib < 0.0
        or raw_free_gib > total_gib
    ):
        return None

    stats: dict[str, Any] = {}
    if allocator_stats is not None:
        stats = dict(allocator_stats)
    else:
        try:
            target_dev = _gpu_memory.target_device()
            stats = dict((target_dev.memory_stats() if target_dev is not None else {}) or {})
        except Exception:
            stats = {}

    if allocator_name is not None:
        _ = allocator_name  # Retained for API compatibility; physical bound applies uniformly.
    b_limit = int(stats.get("bytes_limit") or 0)
    b_in_use = max(0, int(stats.get("bytes_in_use") or 0))
    pool_bytes = max(0, int(stats.get("pool_bytes") or 0))

    if async_reserved_bytes is None:
        try:
            reserved = max(0, int(_gpu_memory.cuda_default_mempool_reserved_bytes()))
        except Exception:
            reserved = 0
    else:
        reserved = max(0, int(async_reserved_bytes))

    # Only credit already-allocated reusable pool bytes (never virtual bytes_limit).
    # This handles preallocated BFC, non-preallocated BFC, and cuda_async uniformly
    # without letting bytes_limit inflate a 0.125 GiB free reading to 20 GiB.
    reclaim_gib = max(0.0, float(max(pool_bytes, reserved) - b_in_use) / float(1 << 30))
    phys_avail = min(total_gib, raw_free_gib + reclaim_gib)
    if b_limit > 0:
        pool_free_gib = max(0.0, float(b_limit - b_in_use) / float(1 << 30))
        val = min(pool_free_gib, phys_avail)
    else:
        val = phys_avail

    if not math.isfinite(val) or val < 0.0:
        return None
    return val


def _estimate_cuda_val_footprint_gib(
    batch_size: int,
    padded_len: int,
    *,
    is_monomer: bool = False,
) -> float:
    """Conservative peak incremental VRAM footprint estimate (GiB) for CUDA ``vmap`` validation."""
    b = max(1, int(batch_size))
    pl = max(1, int(padded_len))
    if is_monomer:
        return 0.5 + 0.12 * b * ((pl / 64.0) ** 2)
    return 1.2 + 0.55 * b * ((pl / 192.0) ** 2)


def select_binder_alone_bucket(
    candidate_count: int,
    *,
    vram_gib: float = 0.0,
    buckets: tuple[int, ...] | None = None,
) -> int:
    """Pick smallest survivor-matched ``binder_alone`` vmap bucket ``>= candidate_count``.

    Uses ``{2, 3, 5, 10}`` on ``>= 48 GiB`` effective VRAM and ``{2, 3, 5}`` otherwise,
    returning ``1`` for ``candidate_count < 2`` or unknown VRAM (when ``buckets`` is omitted).
    """
    n = int(candidate_count)
    if n < 2:
        return 1
    if buckets is None:
        if not math.isfinite(float(vram_gib)) or float(vram_gib) <= 0.0:
            return 1
        buckets = (
            BINDER_ALONE_BUCKETS_LARGE_VRAM
            if float(vram_gib) >= 48.0
            else BINDER_ALONE_BUCKETS_SMALL_VRAM
        )
    ordered = sorted(int(b) for b in buckets if int(b) >= 2)
    for b in ordered:
        if b >= n:
            return b
    return ordered[-1] if ordered else 1


def _admit_batch_width_for_free_vram(
    requested_width: int,
    padded_len: int | None,
    *,
    free_vram_gib: float | None,
    is_monomer: bool = False,
    buckets: tuple[int, ...] | None = None,
) -> int:
    """Clamp ``requested_width`` to fit live free VRAM with safety margin; fail closed to ``1``."""
    req = max(1, int(requested_width))
    if req <= 1:
        return 1
    if free_vram_gib is None:
        return 1
    try:
        free_val = float(free_vram_gib)
    except Exception:
        return 1
    if not math.isfinite(free_val) or free_val <= 0.0:
        return 1
    usable_gib = max(0.0, (free_val - _CUDA_VAL_RESERVED_HEADROOM_GIB) * _CUDA_VAL_FREE_VRAM_SAFETY_FRACTION)
    if padded_len is None:
        return req if usable_gib >= 2.0 else 1
    pl = max(1, int(padded_len))
    if buckets is not None:
        candidates = sorted((int(b) for b in buckets if 2 <= int(b) <= req), reverse=True)
    else:
        candidates = sorted({req, *(b for b in ALLOWED_AUTO_BATCH_SIZES if 2 <= b < req)}, reverse=True)
    for cand_b in candidates:
        if _estimate_cuda_val_footprint_gib(cand_b, pl, is_monomer=is_monomer) <= usable_gib:
            return cand_b
    return 1


def _is_binder_alone_call(
    state_key: str | None,
    protein_complexes: Sequence[dict[str, Protein]],
) -> bool:
    if state_key == BINDER_ALONE:
        return True
    if state_key is None and protein_complexes and all(len(comp) == 1 for comp in protein_complexes):
        return True
    return False


def _complex_gt160_auto_b() -> int:
    raw = kernel_env(ENV_VAL_COMPLEX_GT160_B, "").strip().lower()
    if not raw or raw in _FALSE_VALUES:
        return 1
    try:
        val = int(raw)
    except ValueError:
        return 1
    return 1 if val <= 1 else min(4, val)


def parse_cuda_val_batch_size(raw: str | None = None) -> int | str:
    """Parse ``BC2_CUDA_VAL_BATCH_SIZE`` returning ``'auto'`` or an integer in ``[1, 16]``.

    Accepted values:
      * Unset / empty / ``'auto'``: ``'auto'`` (CUDA-only calibrated VRAM/length heuristic; ``1`` on non-CUDA)
      * ``'0'`` / ``'1'`` / ``'off'`` / ``'false'`` / ``'no'``: ``1`` (explicitly disabled)
      * Positive integer ``2..16``: explicit fixed static batch width (clamped to ``<= 16``)
    """
    value = kernel_env(ENV_VAL_BATCH_SIZE, "") if raw is None else raw
    norm = str(value).strip().lower()
    if not norm or norm == "auto":
        return "auto"
    if norm in _FALSE_VALUES:
        return 1
    try:
        parsed = int(norm)
    except ValueError as exc:
        raise ValueError(
            f"Invalid {ENV_VAL_BATCH_SIZE}={value!r}; expected '0', '1', 'auto', or an integer in 2..{_MAX_EXPLICIT_BATCH_SIZE}."
        ) from exc
    if parsed < 0:
        raise ValueError(
            f"Invalid {ENV_VAL_BATCH_SIZE}={value!r}; batch size must be non-negative."
        )
    if parsed <= 1:
        return 1
    return min(_MAX_EXPLICIT_BATCH_SIZE, parsed)


def _auto_batch_width(
    padded_len: int | None,
    *,
    vram_gib: float,
    candidate_count: int | None = None,
    is_binder_alone: bool = False,
) -> int:
    """Pick calibrated static ``B_val`` per ``(VRAM, padded_len, state_kind)`` tier.

    - ``binder_alone`` (``N <= 128``): survivor-matched buckets ``{2, 3, 5, 10}`` on
      ``>= 48 GiB`` and ``{2, 3, 5}`` on ``< 48 GiB`` when ``candidate_count`` is provided.
    - ``complex`` (``N <= 128``): ``B=10`` on ``>= 48 GiB``, ``B=5`` on ``< 48 GiB``.
    - ``128 < N <= 160``: ``B=2`` on ``>= 16 GiB`` (only when ``cf-af2`` is not eligible).
    - ``N > 160``: ``B=1`` by default (gated by ``BC2_CUDA_VAL_COMPLEX_GT160_B``).
    """
    if not math.isfinite(float(vram_gib)) or vram_gib <= 0.0:
        return 1
    if is_binder_alone and (padded_len is None or int(padded_len) <= 128):
        if candidate_count is not None:
            return select_binder_alone_bucket(candidate_count, vram_gib=vram_gib)
        return 10 if vram_gib >= 48.0 else 5
    width = 10 if vram_gib >= 48.0 else 5
    if padded_len is None:
        return width
    n = int(padded_len)
    if n <= 128:
        return width
    if n <= 160 and vram_gib >= 16.0:
        return 2
    gt160_b = _complex_gt160_auto_b()
    if not is_binder_alone and n <= 256 and gt160_b >= 2 and vram_gib >= 24.0:
        return gt160_b
    return 1


def cuda_val_chunk_size(
    candidate_count: int = 1,
    *,
    is_cuda: bool | None = None,
    vram_gib: float | None = None,
    raw_mode: str | None = None,
) -> int:
    """Return candidate collection chunk size for batched CUDA validation (``1`` = serial)."""
    n_cands = int(candidate_count)
    if n_cands < 2:
        return 1
    mode = parse_cuda_val_batch_size(raw_mode)
    if isinstance(mode, int):
        return 1 if mode <= 1 else min(n_cands, mode)
    on_cuda = cuda_engine.is_cuda_backend() if is_cuda is None else bool(is_cuda)
    if not on_cuda:
        return 1
    eff_gib = _effective_vram_gib(vram_gib)
    return min(n_cands, _auto_batch_width(None, vram_gib=eff_gib))


def cuda_val_batch_size(
    candidate_count: int = 1,
    *,
    padded_len: int | None = None,
    is_cuda: bool | None = None,
    vram_gib: float | None = None,
    raw_mode: str | None = None,
    is_binder_alone: bool = False,
    free_vram_gib: float | None = None,
) -> int:
    """Return effective static per-state validation batch width ``B_val`` (``1`` = serial).

    Policy:
      * Unset / ``''`` / ``'auto'`` (default):
          - Non-CUDA backends: ``1``.
          - CUDA with unknown or failed live VRAM telemetry: ``1`` (fail closed to serial).
          - ``binder_alone`` (``N <= 128``): survivor-matched ``{2, 3, 5}`` (``{2, 3, 5, 10}``
            on ``>= 48 GiB``), admitted against live free VRAM headroom.
          - Complex: ``B=10``/``5`` for ``N <= 128``, ``B=2`` for ``129..160``, ``B=1`` above ``160``
            (and ``cf-af2`` always takes priority when eligible).
      * Explicit ``'0'`` / ``'1'``: ``1`` (disabled).
      * Explicit integer ``2..16``: returned directly (clamped to ``[1, 16]``) on both CUDA and CPU.
    """
    n_cands = int(candidate_count)
    if n_cands < 2:
        return 1
    mode = parse_cuda_val_batch_size(raw_mode)
    on_cuda = cuda_engine.is_cuda_backend() if is_cuda is None else bool(is_cuda)
    if isinstance(mode, int):
        if mode <= 1:
            return 1
        if not on_cuda:
            return mode
        live_free_exp: float | None = free_vram_gib
        if live_free_exp is None:
            live_free_exp = live_cuda_free_vram_gib()
            if live_free_exp is None:
                return 1
        return _admit_batch_width_for_free_vram(
            mode,
            padded_len,
            free_vram_gib=live_free_exp,
            is_monomer=is_binder_alone,
        )
    if not on_cuda:
        return 1
    live_free: float | None = free_vram_gib
    if live_free is None:
        live_free = live_cuda_free_vram_gib()
        if live_free is None:
            return 1
    eff_gib = _effective_vram_gib(vram_gib)
    if eff_gib <= 0.0:
        eff_gib = float(live_free)
    width = _auto_batch_width(
        padded_len,
        vram_gib=eff_gib,
        candidate_count=n_cands,
        is_binder_alone=is_binder_alone,
    )
    if width <= 1:
        return 1
    buckets = (
        (
            BINDER_ALONE_BUCKETS_LARGE_VRAM
            if eff_gib >= 48.0
            else BINDER_ALONE_BUCKETS_SMALL_VRAM
        )
        if (is_binder_alone and (padded_len is None or int(padded_len) <= 128))
        else None
    )
    return _admit_batch_width_for_free_vram(
        width,
        padded_len,
        free_vram_gib=live_free,
        is_monomer=is_binder_alone,
        buckets=buckets,
    )


def supports_batched_validation(structure_predictor: Any) -> bool:
    """Return True iff ``structure_predictor`` exposes the AlphaFoldDesignModel batching hooks."""
    required = (
        "model_parameters",
        "model_families",
        "_compiled_complex_prediction",
        "_device_call_key",
        "length_bucket_size",
        "multi_chain_binders",
    )
    return all(hasattr(structure_predictor, attr) for attr in required)


def build_vmapped_predict_fn(
    predict_arrays_fn: Callable,
    *,
    batch_dynamic_scalars: bool = False,
    has_tri_attn_kv_perm: bool = False,
    has_static_embeds: bool = False,
    has_native_trunk: bool = False,
) -> Callable:
    """Wrap a single-complex predict function into ``jax.jit(jax.vmap(...))``.

    Shares frozen ``model_parameters``, templates, static geometry/scalars,
    optional hoisted ``static_embeds``, and optional pre-packed ``native_trunk_slab``
    across ``B`` candidates while mapping ``key`` and ``sequence`` along axis 0.
    """
    inner = _unwrap_jit(predict_arrays_fn)
    if batch_dynamic_scalars:
        in_axes = (
            _PREDICT_DYNAMIC_SCALARS_KV_PERM_IN_AXES
            if has_tri_attn_kv_perm
            else _PREDICT_DYNAMIC_SCALARS_IN_AXES
        )
    else:
        in_axes = (
            _PREDICT_STATIC_KV_PERM_IN_AXES
            if has_tri_attn_kv_perm
            else _PREDICT_STATIC_IN_AXES
        )
    if has_static_embeds:
        in_axes = in_axes + (None,)
    if has_native_trunk:
        in_axes = in_axes + (None,)
    return jax.jit(jax.vmap(inner, in_axes=in_axes))


def _array_content_equal(a: Any, b: Any) -> bool:
    na = np.asarray(a)
    nb = np.asarray(b)
    return na.shape == nb.shape and na.dtype == nb.dtype and bool(np.array_equal(na, nb, equal_nan=True))


def _template_content_signature(arrays: dict[str, Any]) -> str:
    """Return a SHA-256 content signature over all packed static template/geometry arrays."""
    hasher = hashlib.sha256()
    for field in _PACKED_TEMPLATE_KEYS:
        arr = np.ascontiguousarray(np.asarray(arrays[field]))
        hasher.update(field.encode("ascii"))
        hasher.update(b"\0")
        hasher.update(str(arr.dtype).encode("ascii"))
        hasher.update(b"\0")
        hasher.update(repr(arr.shape).encode("ascii"))
        hasher.update(b"\0")
        hasher.update(arr.tobytes())
        hasher.update(b"\0")
    return hasher.hexdigest()


def _is_rbg_key(key: Any) -> bool:
    if key is None:
        return False
    try:
        if "rbg" in str(jax.random.key_impl(key)).lower():
            return True
    except Exception:
        pass
    try:
        dtype_impl = getattr(getattr(key, "dtype", None), "impl", None)
        if dtype_impl is not None and "rbg" in str(dtype_impl).lower():
            return True
    except Exception:
        pass
    return False


def _key_signature(key: Any) -> tuple[str, str, tuple[int, ...]]:
    dtype_str = str(key.dtype)
    try:
        impl_str = str(jax.random.key_impl(key))
    except Exception:
        impl_str = str(getattr(getattr(key, "dtype", None), "impl", "") or "")
    return (dtype_str, impl_str, tuple(key.shape))


def _array_sig(arr: Any) -> tuple[tuple[int, ...], str]:
    return (tuple(arr.shape), str(arr.dtype))


def _scalar_sig(val: Any) -> tuple[tuple[int, ...], str]:
    if hasattr(val, "shape") and hasattr(val, "dtype"):
        return (tuple(val.shape), str(val.dtype))
    arr = np.asarray(val)
    return (tuple(arr.shape), str(jax.dtypes.canonicalize_dtype(arr.dtype)))


def _amino_acid_bias_signature(bias: Any) -> Any:
    if bias is None:
        return None
    if isinstance(bias, dict):
        return tuple(sorted((str(k), float(v)) for k, v in bias.items()))
    arr = np.ascontiguousarray(np.asarray(bias))
    return (str(arr.dtype), tuple(arr.shape), hashlib.sha256(arr.tobytes()).hexdigest())


def _is_oom_error(exc: BaseException) -> bool:
    from bindcraft import af2

    return bool(af2.is_out_of_memory(exc))


def _maybe_reraise_cuda_graph_error(exc: BaseException) -> None:
    from bindcraft import af2

    if af2.is_cuda_graph_launch_error(exc):
        raise RuntimeError(af2._format_cuda_graph_launch_diagnostic(exc)) from exc


def _best_effort_trim_cuda_pool() -> None:
    try:
        if cuda_engine.is_cuda_backend():
            _gpu_memory.trim_cuda_async_mempool()
    except Exception:
        pass


def _effective_bucket_size(model: Any, protein_complex: dict[str, Protein]) -> int:
    fn = getattr(model, "_effective_length_bucket_size", None)
    if callable(fn):
        return int(fn(sum(len(p) for p in protein_complex.values())))
    return max(1, int(getattr(model, "length_bucket_size", 32)))


def resolved_state_padded_length(model: Any, protein_complex: dict[str, Protein]) -> int:
    """Compute the effective AF2 padded residue length for one validation state complex."""
    from bindcraft.af2 import padded_prediction_complex, padded_prediction_length

    bucket_size = _effective_bucket_size(model, protein_complex)
    tpad = int(getattr(model, "target_pad_length", 0) or 0)
    if tpad:
        padded_complex = padded_prediction_complex(protein_complex, bucket_size, tpad)
        res_cnt = sum(len(p) for p in padded_complex.values())
    else:
        res_cnt = sum(len(p) for p in protein_complex.values())
    return int(padded_prediction_length(res_cnt, bucket_size))


def _resolve_contiguous_prefix_mask(model: Any, seq_mask: Any) -> bool:
    prefix_fn = getattr(model, "_cached_contiguous_prefix_mask", None)
    if not callable(prefix_fn):
        return False
    return bool(prefix_fn((seq_mask,), is_flags=False))


def _resolve_sm90_tri_attn_layout(model: Any, seq_mask: Any) -> tuple[bool, jax.Array | None]:
    """Resolve ``(contiguous_prefix_mask, tri_attn_kv_perm)`` matching ``af2._predict_complex_in_context``."""
    layout_fn = getattr(model, "_cached_sm90_tri_attn_layout", None)
    if callable(layout_fn):
        mode, kv_perm = layout_fn(seq_mask, is_flags=False)
        if mode == "prefix":
            return True, None
        if mode == "kv_perm" and kv_perm is not None:
            return False, kv_perm
        return False, None
    return _resolve_contiguous_prefix_mask(model, seq_mask), None


def _prepare_padded_prediction_inputs(
    model: Any,
    protein_complex: dict[str, Protein],
    model_name: str,
) -> tuple[tuple[str, ...], tuple[int, ...], tuple[int, ...], int, int, dict[str, Any]]:
    """Mirror ``AlphaFoldDesignModel._predict_complex_in_context`` input packing."""
    bucket_size = _effective_bucket_size(model, protein_complex)
    pack_fn = getattr(model, "_pack_prediction_inputs", None)
    if callable(pack_fn):
        (
            chain_names,
            true_lengths,
            chain_lengths,
            residue_count,
            padded_residue_count,
            sequence,
            atoms,
            atom_mask,
            flags,
            residue_index,
            asym_id,
            entity_id,
            interface_asym_id,
            seq_mask,
        ) = pack_fn(protein_complex, model_name, bucket_size)
    else:
        from bindcraft.af2 import (
            concatenate_chain_arrays,
            interface_asym_ids,
            monomer_chain_break_indices,
            padded_prediction_complex,
            padded_prediction_length,
            real_residue_weights,
            residue_chain_ids,
            residue_entity_ids,
        )

        chain_names = tuple(sorted(protein_complex))
        true_lengths = tuple(len(protein_complex[name]) for name in chain_names)
        tpad = int(getattr(model, "target_pad_length", 0))
        padded_complex = (
            padded_prediction_complex(protein_complex, bucket_size, tpad)
            if tpad
            else protein_complex
        )
        chain_lengths = tuple(len(padded_complex[name]) for name in chain_names)
        residue_count = sum(chain_lengths)
        padded_residue_count = padded_prediction_length(residue_count, bucket_size)
        padding_length = padded_residue_count - residue_count
        chain_arrays = concatenate_chain_arrays(
            chain_names, padded_complex, "sequence", "atoms", "atom_mask", "flags", "residue_index"
        )
        sequence = chain_arrays["sequence"]
        atoms = chain_arrays["atoms"]
        atom_mask = chain_arrays["atom_mask"]
        flags = chain_arrays["flags"]
        residue_index = chain_arrays["residue_index"]
        asym_id = residue_chain_ids(chain_lengths)
        entity_id = residue_entity_ids(chain_names, chain_lengths, getattr(model, "multi_chain_binders", ()))
        interface_asym_id = interface_asym_ids(chain_names, chain_lengths)
        seq_mask = real_residue_weights(flags)
        if model.model_families[model_name][0] == "monomer" and len(chain_names) > 1:
            residue_index = monomer_chain_break_indices(chain_lengths, residue_index, seq_mask)
        if padding_length:
            sequence = jnp.pad(sequence, [[0, padding_length], [0, 0]])
            atoms = jnp.pad(atoms, [[0, padding_length], [0, 0], [0, 0]])
            atom_mask = jnp.pad(atom_mask, [[0, padding_length], [0, 0]])
            flags = jnp.pad(flags, [0, padding_length])
            residue_index = jnp.pad(residue_index, [0, padding_length])
            asym_id = jnp.pad(asym_id, [0, padding_length], constant_values=len(chain_names))
            entity_id = jnp.pad(entity_id, [0, padding_length], constant_values=len(chain_names))
            interface_asym_id = jnp.pad(interface_asym_id, [0, padding_length], constant_values=len(chain_names))
            seq_mask = jnp.pad(seq_mask, [0, padding_length])

    arrays = {
        "sequence": sequence,
        "atoms": atoms,
        "atom_mask": atom_mask,
        "residue_index": residue_index,
        "asym_id": asym_id,
        "entity_id": entity_id,
        "interface_asym_id": interface_asym_id,
        "seq_mask": seq_mask,
        "flags": flags,
    }
    return chain_names, chain_lengths, true_lengths, residue_count, padded_residue_count, arrays


def _slice_batched_prediction_output(
    protein_complex: dict[str, Protein],
    chain_names: tuple[str, ...],
    chain_lengths: tuple[int, ...],
    true_lengths: tuple[int, ...],
    residue_count: int,
    positions_i: jax.Array,
    mask_i: jax.Array,
    metrics_i: dict[str, Any],
    *,
    fast_kernels: bool,
    atoms: jax.Array,
    atom_mask: jax.Array,
    flags: jax.Array,
) -> StructurePrediction:
    """Slice one candidate's prediction identically to ``af2._predict_complex_in_context``."""
    from bindcraft.af2 import (
        align_prediction_to_target_template,
        real_residue_positions,
        split_residue_arrays_by_chain,
        trim_padded_metrics,
        trim_prediction_padding,
    )

    positions = positions_i[:residue_count]
    mask = mask_i[:residue_count]
    metrics = {name: trim_prediction_padding(value, residue_count) for name, value in metrics_i.items()}
    if not fast_kernels:
        positions = align_prediction_to_target_template(
            positions, mask, atoms[:residue_count], atom_mask[:residue_count], flags[:residue_count]
        )
    predicted_chain_arrays = split_residue_arrays_by_chain(chain_names, chain_lengths, atoms=positions, atom_mask=mask)
    predicted_complex = {
        name: protein_complex[name].replace(**{field: value[:true_length] for field, value in predicted_chain_arrays[name].items()})
        for name, true_length in zip(chain_names, true_lengths)
    }
    if chain_lengths != true_lengths:
        metrics = trim_padded_metrics(metrics, real_residue_positions(chain_lengths, true_lengths))
    return StructurePrediction(protein_complex=predicted_complex, metrics=metrics)


def _masked_template_sequence_np(arrs: dict[str, Any]) -> np.ndarray:
    """Return candidate sequence masked to ``ResidueFlags.TEMPLATE`` residues only."""
    flags_np = np.asarray(arrs["flags"], dtype=np.uint8)
    tmpl_mask = (flags_np & int(ResidueFlags.TEMPLATE)) != 0
    seq_np = np.asarray(arrs["sequence"])
    return np.where(tmpl_mask[:, None], seq_np, np.zeros((), dtype=seq_np.dtype))


def _group_compatible_prediction_entries(
    prepared: list[tuple[int, dict[str, Protein], tuple]],
    *,
    state_key: str | None = None,
    model_name: str = "",
    keys: Sequence[jax.Array] | None = None,
    contiguous_prefix_masks: Sequence[bool] | None = None,
    tri_attn_kv_perm_flags: Sequence[bool] | None = None,
) -> list[list[int]]:
    """Group candidate indices by ``(state_key, model_name, padded_len, sm90_layout, exact_template_content_signature)``.

    Includes masked target sequence at ``ResidueFlags.TEMPLATE`` positions so
    candidates with identical template coordinates/masks/shapes but distinct
    template sequences can never share hoisted static template embeddings.
    """
    groups: list[list[int]] = []
    buckets: dict[tuple, list[int]] = {}
    masked_tmpl_seqs: list[np.ndarray] = []
    for pos_idx, (orig_idx, _pcomp, meta) in enumerate(prepared):
        cnames, clens, tlens, res_cnt, pad_n, arrs = meta
        masked_tseq = _masked_template_sequence_np(arrs)
        masked_tmpl_seqs.append(masked_tseq)
        hasher = hashlib.sha256(_template_content_signature(arrs).encode("ascii"))
        _hash_named_array(hasher, "masked_tmpl_seq", masked_tseq)
        content_sig = hasher.hexdigest()
        key_sig = _key_signature(keys[orig_idx]) if keys is not None else None
        prefix_flag = bool(contiguous_prefix_masks[pos_idx]) if contiguous_prefix_masks is not None else False
        kv_perm_flag = bool(tri_attn_kv_perm_flags[pos_idx]) if tri_attn_kv_perm_flags is not None else False
        group_key = (
            state_key,
            model_name,
            pad_n,
            prefix_flag,
            kv_perm_flag,
            cnames,
            clens,
            tlens,
            res_cnt,
            _array_sig(arrs["sequence"]),
            tuple((k, _array_sig(arrs[k])) for k in _PACKED_TEMPLATE_KEYS),
            key_sig,
            content_sig,
        )
        matched_group: int | None = None
        for g_idx in buckets.get(group_key, ()):
            g_pos = groups[g_idx][0]
            g_arrs = prepared[g_pos][2][5]
            if (
                all(_array_content_equal(g_arrs[k], arrs[k]) for k in _PACKED_TEMPLATE_KEYS)
                and _array_content_equal(masked_tmpl_seqs[g_pos], masked_tseq)
            ):
                matched_group = g_idx
                break
        if matched_group is not None:
            groups[matched_group].append(pos_idx)
        else:
            new_g_idx = len(groups)
            groups.append([pos_idx])
            buckets.setdefault(group_key, []).append(new_g_idx)
    return groups


def _is_protein_complex(mapping: Any) -> bool:
    if not isinstance(mapping, dict) or not mapping:
        return False
    first_val = next(iter(mapping.values()))
    return isinstance(first_val, Protein)


def _model_state_lock(model: Any) -> threading.Lock:
    lock = getattr(model, "_state_lock", None)
    if lock is not None:
        return lock
    with _FALLBACK_LOCK_INIT:
        lock = model.__dict__.get("_tc2_cuda_val_fallback_lock")
        if lock is None:
            lock = threading.Lock()
            model.__dict__["_tc2_cuda_val_fallback_lock"] = lock
        return lock


def _get_vmap_predict_cache(model: Any) -> OrderedDict:
    cache = model.__dict__.get("_tc2_cuda_vmap_predict_cache")
    if isinstance(cache, OrderedDict):
        return cache
    od = OrderedDict(cache) if isinstance(cache, dict) else OrderedDict()
    model.__dict__["_tc2_cuda_vmap_predict_cache"] = od
    return od


def _vmap_cache_get(cache: OrderedDict, key: tuple) -> Any:
    val = cache.get(key)
    if val is not None:
        cache.move_to_end(key)
    return val


def _vmap_cache_set(cache: OrderedDict, key: tuple, value: Any) -> None:
    maxsize = max(1, int(_CUDA_VMAP_PREDICT_CACHE_MAXSIZE))
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > maxsize:
        cache.popitem(last=False)


def _vmap_shape_compile_lock(model: Any, shape_key: tuple) -> threading.Lock:
    with _model_state_lock(model):
        locks = model.__dict__.setdefault("_tc2_cuda_vmap_compile_locks", {})
        lock = locks.get(shape_key)
        if lock is None:
            lock = threading.Lock()
            locks[shape_key] = lock
        return lock


def _callable_accepts_kwarg(fn: Any, kwarg: str) -> bool:
    if not callable(fn):
        return False
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == kwarg:
            return True
    return False


def _build_batched_shape_context(
    model: Any,
    model_name: str,
    *,
    num_recycle: int | None = None,
    target_flexibility: float | None = None,
    large_complex_initialization: bool | None = None,
    dropout: bool | None = None,
    softmax_weight: float = 1.0,
    one_hot_weight: float = 1.0,
    temperature: float = 0.01,
    logit_scale: float = 2.0,
    key: jax.Array | None = None,
    compile_only_key: bool = False,
) -> dict[str, Any]:
    from bindcraft import af2
    from bindcraft.af.alphafold.model import utils as af_utils

    ctx = _model_state_lock(model)
    with ctx:
        nr = model.num_recycle if num_recycle is None else num_recycle
        tf = model.target_flexibility if target_flexibility is None else target_flexibility
        lci = model.large_complex_initialization if large_complex_initialization is None else large_complex_initialization
        effective_dropout = bool(getattr(model, "dropout", False)) if dropout is None else bool(dropout)
        static_no_dropout = (
            model._static_no_dropout(effective_dropout)
            if hasattr(model, "_static_no_dropout")
            else (
                not effective_dropout
                and bool(getattr(model, "fast_kernels", False))
                and bool(getattr(model, "is_validation", False))
            )
        )
        default_call_key = model._device_call_key(compile_only_key) if key is None else key

    fast_kernels = bool(getattr(model, "fast_kernels", True))
    is_validation = bool(getattr(model, "is_validation", False))
    cyclic_offset_mode = getattr(model, "cyclic_offset_mode", None)
    bf16_pair_output = af_utils.bf16_pair_output_env_enabled()
    kernel_env_fn = getattr(model, "_cuda_kernel_env_identity", None)
    base_kernel_env = kernel_env_fn() if callable(kernel_env_fn) else af2.AlphaFoldDesignModel._cuda_kernel_env_identity()
    monomer_env_sig = (
        kernel_env("TC2_CUDA_MONOMER_TEMPLATE_HOIST", ""),
        kernel_env("TC2_CUDA_MONOMER_SUBBATCH_ELIM", ""),
        kernel_env("TC2_CUDA_MONOMER_FAST_SM", ""),
        kernel_env("TC2_CUDA_MONOMER_NATIVE_TRUNK", ""),
        kernel_env("TC2_CUDA_MONOMER_NATIVE_TRUNK_MIN_L", ""),
        str(getattr(jax.config, "jax_default_matmul_precision", None)),
    )
    kernel_signature = (base_kernel_env, monomer_env_sig)
    use_cueq = getattr(model, "use_cueq", None)
    use_remat = getattr(model, "use_remat", None)
    scan_recycles = bool(
        fast_kernels and is_validation and int(nr or 0) >= 2 and not metal_engine.is_metal_backend()
    )
    multi_chain_binders = tuple(getattr(model, "multi_chain_binders", ()))
    aab_sig = _amino_acid_bias_signature(getattr(model, "amino_acid_bias", None))
    model_family = model.model_families[model_name]
    subbatch_cfg = getattr(model, "subbatch_size", "auto")
    eff_backend = getattr(model, "attention_backend", "auto")
    param_sig = getattr(model, "_param_tree_sigs", {}).get(model_name)
    family_key = model_family if param_sig is not None else (model_family, model_name)
    scalar_sigs = (
        _scalar_sig(effective_dropout),
        _scalar_sig(softmax_weight),
        _scalar_sig(one_hot_weight),
        _scalar_sig(temperature),
        _scalar_sig(logit_scale),
    )
    return {
        "ctx": ctx,
        "num_recycle": nr,
        "target_flexibility": tf,
        "large_complex_initialization": lci,
        "effective_dropout": effective_dropout,
        "static_no_dropout": static_no_dropout,
        "default_call_key": default_call_key,
        "fast_kernels": fast_kernels,
        "is_validation": is_validation,
        "cyclic_offset_mode": cyclic_offset_mode,
        "bf16_pair_output": bf16_pair_output,
        "kernel_env": kernel_signature,
        "use_cueq": use_cueq,
        "use_remat": use_remat,
        "scan_recycles": scan_recycles,
        "multi_chain_binders": multi_chain_binders,
        "aab_sig": aab_sig,
        "model_family": model_family,
        "subbatch_cfg": subbatch_cfg,
        "eff_backend": eff_backend,
        "param_sig": param_sig,
        "family_key": family_key,
        "scalar_sigs": scalar_sigs,
    }


def _build_batched_shape_prefix(shape_ctx: dict[str, Any], padded_len: int) -> tuple:
    return (
        shape_ctx["family_key"],
        int(padded_len),
        shape_ctx["num_recycle"],
        shape_ctx["scan_recycles"],
        shape_ctx["target_flexibility"],
        shape_ctx["large_complex_initialization"],
        shape_ctx["fast_kernels"],
        shape_ctx["is_validation"],
        shape_ctx["static_no_dropout"],
        shape_ctx["cyclic_offset_mode"],
        shape_ctx["subbatch_cfg"],
        shape_ctx["eff_backend"],
        shape_ctx["use_cueq"],
        shape_ctx["use_remat"],
        shape_ctx["bf16_pair_output"],
        shape_ctx["kernel_env"],
        shape_ctx["multi_chain_binders"],
        shape_ctx["aab_sig"],
        shape_ctx["param_sig"],
    )


def _all_concrete_leaves(tree: Any) -> bool:
    for leaf in jax.tree_util.tree_leaves(tree):
        if isinstance(leaf, jax.core.Tracer):
            return False
        if not hasattr(leaf, "shape"):
            return False
    return True


def _leaf_snapshot_matches(cached_leaves: tuple[Any, ...], current_leaves: tuple[Any, ...]) -> bool:
    return len(cached_leaves) == len(current_leaves) and all(
        a is b for a, b in zip(cached_leaves, current_leaves)
    )


def _hash_named_array(hasher: Any, label: str, arr: Any) -> None:
    np_arr = np.ascontiguousarray(np.asarray(arr))
    hasher.update(label.encode("ascii"))
    hasher.update(b"\0")
    hasher.update(str(np_arr.dtype).encode("ascii"))
    hasher.update(b"\0")
    hasher.update(repr(np_arr.shape).encode("ascii"))
    hasher.update(b"\0")
    hasher.update(np_arr.tobytes())
    hasher.update(b"\0")


class MonomerTemplateCache:
    """Thread-safe bounded LRU cache for deterministic AF2-Monomer static embeddings.

    Holds strong references to the immutable extracted template-parameter leaf
    snapshot inside each bounded LRU entry so Python ``id()`` reuse after GC can
    never produce a stale hit, and compares live leaves directly via ``is``.
    """

    def __init__(self, max_entries: int = _DEFAULT_MONOMER_TEMPLATE_CACHE_MAX_ENTRIES):
        self.max_entries = max(1, int(max_entries))
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple, tuple[dict[str, Any], Any, tuple[Any, ...], Any]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(
        self,
        key: tuple,
        model_parameters: Any,
        param_sig: Any,
        *,
        leaf_snapshot: tuple[Any, ...] | None = None,
    ) -> dict[str, Any] | None:
        cur_leaves = (
            tuple(jax.tree_util.tree_leaves(model_parameters))
            if leaf_snapshot is None
            else leaf_snapshot
        )
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            embeds, params_ref, cached_leaves, cached_param_sig = entry
            if (
                params_ref is not model_parameters
                or cached_param_sig != param_sig
                or not _leaf_snapshot_matches(cached_leaves, cur_leaves)
            ):
                self._entries.pop(key, None)
                return None
            self._entries.move_to_end(key)
            self.hits += 1
            return embeds

    def put(
        self,
        key: tuple,
        embeds: dict[str, Any],
        model_parameters: Any,
        param_sig: Any,
        *,
        leaf_snapshot: tuple[Any, ...] | None = None,
    ) -> None:
        snap = (
            tuple(jax.tree_util.tree_leaves(model_parameters))
            if leaf_snapshot is None
            else leaf_snapshot
        )
        with self._lock:
            self._entries[key] = (embeds, model_parameters, snap, param_sig)
            self._entries.move_to_end(key)
            self.misses += 1
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


def active_monomer_template_cache() -> MonomerTemplateCache | None:
    """Return the active context-local ``MonomerTemplateCache`` if any."""
    return _ACTIVE_MONOMER_TEMPLATE_CACHE.get()


@contextlib.contextmanager
def monomer_template_cache_scope(
    *,
    clear_on_exit: bool = True,
    max_entries: int = _DEFAULT_MONOMER_TEMPLATE_CACHE_MAX_ENTRIES,
):
    """Scope a bounded ``MonomerTemplateCache`` strictly via a context-local ``ContextVar``."""
    existing = _ACTIVE_MONOMER_TEMPLATE_CACHE.get()
    if existing is not None:
        yield existing
        return
    cache = MonomerTemplateCache(max_entries=max_entries)
    token = _ACTIVE_MONOMER_TEMPLATE_CACHE.set(cache)
    try:
        yield cache
    finally:
        if clear_on_exit:
            cache.clear()
        _ACTIVE_MONOMER_TEMPLATE_CACHE.reset(token)


def _get_or_create_monomer_template_cache(model: Any) -> MonomerTemplateCache:
    active = _ACTIVE_MONOMER_TEMPLATE_CACHE.get()
    if active is not None:
        return active
    if hasattr(model, "__dict__"):
        with _model_state_lock(model):
            cache = model.__dict__.get("_tc2_cuda_monomer_template_cache")
            if isinstance(cache, MonomerTemplateCache):
                return cache
            cache = MonomerTemplateCache(max_entries=_DEFAULT_MONOMER_TEMPLATE_CACHE_MAX_ENTRIES)
            model.__dict__["_tc2_cuda_monomer_template_cache"] = cache
            return cache
    return MonomerTemplateCache(max_entries=_DEFAULT_MONOMER_TEMPLATE_CACHE_MAX_ENTRIES)


def _get_monomer_precomputer(runner: Any) -> Callable:
    from bindcraft.af.alphafold.model import modules as af_modules

    evo_cfg = runner.config.model.embeddings_and_evoformer
    gc = runner.config.model.global_config
    key = (repr(evo_cfg.to_dict()), repr(gc.to_dict()), bool(jax.config.jax_enable_x64))
    with _MONOMER_PRECOMPUTER_LOCK:
        fn = _MONOMER_PRECOMPUTER_CACHE.get(key)
        if fn is not None:
            _MONOMER_PRECOMPUTER_CACHE.move_to_end(key)
            return fn
    compiled_fn = af_modules.build_monomer_static_embed_precomputer(evo_cfg, gc)
    with _MONOMER_PRECOMPUTER_LOCK:
        existing = _MONOMER_PRECOMPUTER_CACHE.get(key)
        if existing is not None:
            _MONOMER_PRECOMPUTER_CACHE.move_to_end(key)
            return existing
        _MONOMER_PRECOMPUTER_CACHE[key] = compiled_fn
        _MONOMER_PRECOMPUTER_CACHE.move_to_end(key)
        while len(_MONOMER_PRECOMPUTER_CACHE) > _MONOMER_PRECOMPUTER_CACHE_MAX_ENTRIES:
            _MONOMER_PRECOMPUTER_CACHE.popitem(last=False)
    return compiled_fn


def _try_get_monomer_static_embeds(
    model: Any,
    model_name: str,
    shape_ctx: dict[str, Any],
    meta: tuple,
    *,
    contiguous_prefix_mask: bool,
    tri_attn_kv_perm_enabled: bool,
) -> dict[str, Any] | None:
    """Compute or retrieve deterministic ``0-ULP`` hoisted AF2-Monomer static embeddings.

    Returns ``None`` whenever hoisting is disabled or ineligible (multimer,
    ``target_flexibility > 0``, active dropout, ``tri_attn_kv_perm``, ``rbg`` key,
    ``TEMPLATE & DESIGN`` residue conflict, or missing runner/params hooks).
    """
    from bindcraft import af2
    from bindcraft.af import accel
    from bindcraft.af.alphafold.model import modules as af_modules

    if not af_modules.monomer_template_hoist_enabled():
        return None
    if model_name not in model.model_families:
        return None
    if model.model_families[model_name][0] != "monomer":
        return None
    if not shape_ctx["fast_kernels"] or not accel.fast_kernels_enabled():
        return None
    tf_val = shape_ctx["target_flexibility"]
    if tf_val is None:
        tf_val = 0.0
    if float(tf_val) != 0.0:
        return None
    if shape_ctx["effective_dropout"]:
        return None
    if tri_attn_kv_perm_enabled:
        return None
    if _is_rbg_key(shape_ctx["default_call_key"]):
        return None
    if not callable(getattr(model, "_alphafold_runner", None)):
        return None
    compiled_pred_fn = getattr(model, "_compiled_complex_prediction", None)
    if not _callable_accepts_kwarg(compiled_pred_fn, "has_static_embeds"):
        return None

    cnames, clens, tlens, res_cnt, pad_n, arrs = meta
    flags_np = np.asarray(arrs["flags"], dtype=np.uint8)
    tmpl_mask_np = (flags_np & int(ResidueFlags.TEMPLATE)) != 0
    design_mask_np = (flags_np & int(ResidueFlags.DESIGN)) != 0
    if bool(np.any(tmpl_mask_np & design_mask_np)):
        return None

    params = model.model_parameters[model_name]
    static_params = af_modules.extract_monomer_static_embed_params(params)
    if not static_params or not _all_concrete_leaves(static_params):
        return None
    # Snapshot extracted template parameter leaves before precomputation so
    # strong refs prevent id() reuse and concurrent mutation is detected.
    static_leaf_snapshot = tuple(jax.tree_util.tree_leaves(static_params))

    eff_sb = af2.resolve_subbatch_size(
        pad_n,
        shape_ctx["subbatch_cfg"],
        fast_kernels=shape_ctx["fast_kernels"],
        attention_backend=shape_ctx["eff_backend"],
        is_inference=True,
    )
    runner = model._alphafold_runner(
        shape_ctx["model_family"],
        eff_sb,
        shape_ctx["eff_backend"],
        static_no_dropout=shape_ctx["static_no_dropout"],
        contiguous_prefix_mask=contiguous_prefix_mask,
        tri_attn_kv_perm_enabled=False,
    )
    evo_cfg = runner.config.model.embeddings_and_evoformer
    gc = runner.config.model.global_config
    if not (bool(evo_cfg.max_relative_feature) or bool(evo_cfg.template.enabled)):
        return None

    # Only include target sequence entries at TEMPLATE positions; DESIGN positions cannot
    # affect template features because has_conflict was ruled out above.
    seq_arr = arrs["sequence"]
    tmpl_mask_j = jnp.asarray(tmpl_mask_np, dtype=seq_arr.dtype)[:, None]
    masked_tmpl_seq = seq_arr * tmpl_mask_j
    aatype = masked_tmpl_seq.argmax(-1).astype(jnp.int32)
    offset = af2.cyclic_sequence_offsets(
        arrs["residue_index"],
        arrs["asym_id"],
        arrs["flags"],
        arrs["seq_mask"],
        shape_ctx["cyclic_offset_mode"],
    )
    tmpl_feats = af2.target_template_features(
        aatype,
        arrs["atoms"],
        arrs["atom_mask"],
        arrs["flags"],
        arrs["residue_index"],
        0.0,
    )
    static_batch = {
        "residue_index": arrs["residue_index"],
        "offset": offset,
        "seq_mask": arrs["seq_mask"],
        "asym_id": arrs["asym_id"],
        **tmpl_feats,
    }

    hasher = hashlib.sha256()
    for field in ("atoms", "atom_mask", "flags", "residue_index", "asym_id", "entity_id", "seq_mask"):
        _hash_named_array(hasher, field, arrs[field])
    _hash_named_array(hasher, "offset", offset)
    _hash_named_array(hasher, "masked_tmpl_seq", masked_tmpl_seq)
    for tk in sorted(tmpl_feats):
        _hash_named_array(hasher, tk, tmpl_feats[tk])
    content_digest = hasher.hexdigest()

    param_sig = shape_ctx["param_sig"]
    matmul_prec = getattr(jax.config, "jax_default_matmul_precision", None)
    cache_key = (
        "monomer_static_embeds_v1",
        model_name,
        shape_ctx["model_family"],
        param_sig,
        content_digest,
        cnames,
        clens,
        tlens,
        int(res_cnt),
        int(pad_n),
        shape_ctx["cyclic_offset_mode"],
        0.0,
        bool(shape_ctx["large_complex_initialization"]),
        int(shape_ctx["num_recycle"] or 0),
        bool(shape_ctx["fast_kernels"]),
        bool(shape_ctx["is_validation"]),
        bool(shape_ctx["static_no_dropout"]),
        bool(contiguous_prefix_mask),
        False,
        eff_sb,
        shape_ctx["eff_backend"],
        shape_ctx["use_cueq"],
        shape_ctx["multi_chain_binders"],
        bool(getattr(gc, "bfloat16", False)),
        bool(getattr(gc, "bfloat16_output", False)),
        bool(shape_ctx["bf16_pair_output"]),
        bool(getattr(gc, "zero_init", True)),
        bool(jax.config.jax_enable_x64),
        str(matmul_prec),
        shape_ctx["kernel_env"],
    )

    def _live_static_params_match() -> bool:
        live_params = model.model_parameters.get(model_name)
        live_param_sig = getattr(model, "_param_tree_sigs", {}).get(model_name)
        if live_params is not params or live_param_sig != param_sig:
            return False
        live_static_leaves = tuple(
            jax.tree_util.tree_leaves(af_modules.extract_monomer_static_embed_params(live_params))
        )
        return _leaf_snapshot_matches(static_leaf_snapshot, live_static_leaves)

    cache = _get_or_create_monomer_template_cache(model)
    cached = cache.get(cache_key, params, param_sig, leaf_snapshot=static_leaf_snapshot)
    if cached is not None:
        # Re-validate live parameter object and extracted leaves on cache hit too so
        # a concurrent parameter swap between snapshot and hit cannot return stale embeds.
        if not _live_static_params_match():
            return None
        return cached

    precomputer = _get_monomer_precomputer(runner)
    with accel.fast_kernels_context(shape_ctx["fast_kernels"]):
        embeds = precomputer(static_params, static_batch)
    embeds = {k: v for k, v in embeds.items() if v is not None}
    if not embeds:
        return None
    # Re-validate live parameter object and extracted leaves before caching so
    # a concurrent parameter swap during precomputation cannot poison the cache.
    if not _live_static_params_match():
        return None
    cache.put(cache_key, embeds, params, param_sig, leaf_snapshot=static_leaf_snapshot)
    return embeds


def _try_get_monomer_static_embeds_oom_safe(
    model: Any,
    model_name: str,
    shape_ctx: dict[str, Any],
    meta: tuple,
    *,
    contiguous_prefix_mask: bool,
    tri_attn_kv_perm_enabled: bool,
) -> dict[str, Any] | None:
    """Invoke ``_try_get_monomer_static_embeds`` recovering cleanly from OOM."""
    try:
        return _try_get_monomer_static_embeds(
            model,
            model_name,
            shape_ctx,
            meta,
            contiguous_prefix_mask=contiguous_prefix_mask,
            tri_attn_kv_perm_enabled=tri_attn_kv_perm_enabled,
        )
    except Exception as exc:
        _maybe_reraise_cuda_graph_error(exc)
        if not _is_oom_error(exc):
            raise
        _best_effort_trim_cuda_pool()
        return None


def _try_get_native_trunk_slab_oom_safe(
    model: Any,
    model_name: str,
    shape_ctx: dict[str, Any],
    padded_len: int,
    *,
    params_override: Any = None,
    for_vmap: bool = False,
) -> Any | None:
    """Fetch pre-packed native CUDA T0 weight slab for validation, recovering cleanly from OOM.

    When ``for_vmap=True``, monomer models intentionally return ``None`` because
    ``tc2_trunk_evo_fwd_nosave`` lowers under ``vmap_method='sequential'`` and
    serializes ``B`` candidates (which is slower than parallel batched JAX ``vmap``
    at small ``L < 128``). Serial ``B=1`` validation (``for_vmap=False``) uses the
    native T0 slab directly.
    """
    if not shape_ctx.get("fast_kernels", False):
        return None
    if for_vmap:
        fams = getattr(model, "model_families", None)
        if isinstance(fams, dict) and model_name in fams and fams[model_name][0] == "monomer":
            return None
    get_slab_fn = getattr(model, "_get_native_trunk_slab", None)
    if not callable(get_slab_fn):
        return None
    compiled_pred_fn = getattr(model, "_compiled_complex_prediction", None)
    if not _callable_accepts_kwarg(compiled_pred_fn, "has_native_trunk"):
        return None
    shapes = (("", ("padded",), (int(padded_len),)),) if int(padded_len) > 0 else ()
    kwargs: dict[str, Any] = {"require_bwd": False, "complex_shapes": shapes}
    if params_override is not None and _callable_accepts_kwarg(get_slab_fn, "params_override"):
        kwargs["params_override"] = params_override
    try:
        return get_slab_fn(model_name, **kwargs)
    except Exception as exc:
        _maybe_reraise_cuda_graph_error(exc)
        if not _is_oom_error(exc):
            raise
        _best_effort_trim_cuda_pool()
        return None


def _native_trunk_slab_sig(slab: Any) -> Any:
    """Return a hashable pytree + leaf signature for a native trunk slab/bundle.

    Includes the exact JAX ``PyTreeDef`` (which embeds ``_NativeTrunkSlab``
    ``aux_data`` including ``_mxfp8_epoch``, ``stage_kind``, ``arch_id``,
    ``num_blocks``, and ``_ext_owner``) and per-leaf shape/dtype/weak_type so
    repacking an FP8 slab (``_mxfp8_epoch: 1 -> 2``) never collides in the
    compiled vmap executable cache.
    """
    if slab is None:
        return None
    leaves, treedef = jax.tree_util.tree_flatten(slab)
    leaf_sigs = tuple(
        (
            tuple(int(d) for d in getattr(leaf, "shape", ())),
            str(getattr(leaf, "dtype", type(leaf))),
            bool(getattr(getattr(leaf, "aval", leaf), "weak_type", False)),
        )
        if hasattr(leaf, "shape") and hasattr(leaf, "dtype")
        else (type(leaf).__name__, repr(leaf))
        for leaf in leaves
    )
    return (treedef, leaf_sigs)


def _monomer_native_t0_prefers_serial(
    model: Any,
    model_name: str,
    shape_ctx: dict[str, Any],
    padded_len: int,
    *,
    params_override: Any = None,
) -> bool:
    """Return True iff monomer native T0 B=1 is eligible AND has a valid packable slab (L >= 128)."""
    if not shape_ctx.get("fast_kernels", False) or int(padded_len) < 128:
        return False
    fams = getattr(model, "model_families", None)
    if not (isinstance(fams, dict) and model_name in fams and fams[model_name][0] == "monomer"):
        return False
    elig_fn = getattr(model, "_native_trunk_model_eligible", None)
    if not callable(elig_fn):
        return False
    try:
        ok, _nb, _reason = elig_fn(
            model_name,
            require_bwd=False,
            complex_shapes=(("", ("padded",), (int(padded_len),)),),
        )
    except Exception:
        return False
    if not ok:
        return False
    eff_params = params_override
    if eff_params is None:
        m_params = getattr(model, "model_parameters", None)
        if isinstance(m_params, dict) and model_name in m_params:
            eff_params = m_params[model_name]
    slab = _try_get_native_trunk_slab_oom_safe(
        model,
        model_name,
        shape_ctx,
        int(padded_len),
        params_override=eff_params,
        for_vmap=False,
    )
    return slab is not None


def _any_cfaf2_eligible_complex(
    model: Any,
    protein_complexes: Sequence[dict[str, Protein]],
    model_name: str,
    *,
    softmax_weight: float,
    one_hot_weight: float,
) -> bool:
    """Return True iff any complex in a validation batch is eligible for ``cf-af2``."""
    if len(protein_complexes) < 2 or not bool(getattr(model, "is_validation", False)) or not bool(getattr(model, "fast_kernels", True)):
        return False
    from bindcraft import _cfaf2_validator

    if not _cfaf2_validator.cfaf2_enabled(model_name):
        return False
    num_recycle = int(getattr(model, "num_recycle", 3) or 0)
    dropout = bool(getattr(model, "dropout", False))
    target_flexibility = float(getattr(model, "target_flexibility", 0.0) or 0.0)
    large_complex_init = bool(getattr(model, "large_complex_initialization", False))
    mcb = tuple(getattr(model, "multi_chain_binders", ()))
    for comp in protein_complexes:
        ok, _reason = _cfaf2_validator.can_route_complex_to_cfaf2(
            comp,
            model_name,
            num_recycle=num_recycle,
            dropout=dropout,
            target_flexibility=target_flexibility,
            large_complex_initialization=large_complex_init,
            softmax_weight=softmax_weight,
            one_hot_weight=one_hot_weight,
            multi_chain_binders=mcb,
        )
        if ok:
            return True
    return False


def _build_batched_shape_key(
    shape_ctx: dict[str, Any],
    ref_arrs: dict[str, Any],
    padded_len: int,
    contiguous_prefix_mask: bool,
    call_key: jax.Array,
    *,
    tri_attn_kv_perm_enabled: bool = False,
    has_static_embeds: bool = False,
    has_native_trunk: bool = False,
    native_trunk_slab_sig: Any = None,
) -> tuple:
    arg_sig = (
        _array_sig(ref_arrs["sequence"]),
        tuple((k, _array_sig(ref_arrs[k])) for k in _PACKED_TEMPLATE_KEYS),
        shape_ctx["scalar_sigs"],
        _key_signature(call_key),
    )
    # Keep prefix at [:19] and contiguous_prefix_mask at slot 21.
    base = _build_batched_shape_prefix(shape_ctx, padded_len) + (
        arg_sig,
        bool(tri_attn_kv_perm_enabled),
        bool(contiguous_prefix_mask),
    )
    if has_native_trunk:
        return base + (bool(has_static_embeds), True, native_trunk_slab_sig)
    if has_static_embeds:
        return base + (True,)
    return base


def _get_or_compile_vmap_executable(
    model: Any,
    model_name: str,
    shape_ctx: dict[str, Any],
    shape_key: tuple,
    pad_n: int,
    width: int,
    contiguous_prefix_mask: bool,
    params: Any,
    keys_arg: Any,
    seqs_arg: Any,
    rest_args: tuple[Any, ...],
    *,
    compile_blocking: bool = True,
    tri_attn_kv_perm_enabled: bool = False,
    has_static_embeds: bool = False,
    has_native_trunk: bool = False,
) -> tuple[Callable | None, bool]:
    """Return ``(runnable, ready)`` under a per-``shape_key`` lock with LRU caching."""
    ctx = shape_ctx["ctx"]
    cache_key = (shape_key, int(width))
    with ctx:
        cache = _get_vmap_predict_cache(model)
        existing = _vmap_cache_get(cache, cache_key)
    if existing is not None:
        return existing, True

    compile_lock = _vmap_shape_compile_lock(model, shape_key)
    if not compile_lock.acquire(blocking=compile_blocking):
        return None, False
    try:
        with ctx:
            cache = _get_vmap_predict_cache(model)
            existing = _vmap_cache_get(cache, cache_key)
        if existing is not None:
            return existing, True
        compile_kwargs: dict[str, Any] = {
            "num_recycle": shape_ctx["num_recycle"],
            "target_flexibility": shape_ctx["target_flexibility"],
            "large_complex_initialization": shape_ctx["large_complex_initialization"],
            "static_no_dropout": shape_ctx["static_no_dropout"],
            "subbatch_size": shape_ctx["subbatch_cfg"],
            "contiguous_prefix_mask": contiguous_prefix_mask,
        }
        if tri_attn_kv_perm_enabled:
            compile_kwargs["tri_attn_kv_perm_enabled"] = True
        if has_static_embeds:
            compile_kwargs["has_static_embeds"] = True
        if has_native_trunk:
            compile_kwargs["has_native_trunk"] = True
        single_fn = model._compiled_complex_prediction(model_name, pad_n, **compile_kwargs)
        if tri_attn_kv_perm_enabled or has_static_embeds or has_native_trunk:
            vm_kwargs: dict[str, Any] = {
                "batch_dynamic_scalars": False,
                "has_tri_attn_kv_perm": tri_attn_kv_perm_enabled,
                "has_static_embeds": has_static_embeds,
            }
            if has_native_trunk:
                vm_kwargs["has_native_trunk"] = True
            vmapped_fn = build_vmapped_predict_fn(single_fn, **vm_kwargs)
        else:
            vmapped_fn = build_vmapped_predict_fn(single_fn, batch_dynamic_scalars=False)
        if hasattr(vmapped_fn, "lower"):
            compiled_exec = vmapped_fn.lower(params, keys_arg, seqs_arg, *rest_args).compile()
            runnable = compiled_exec if callable(compiled_exec) else vmapped_fn
        else:
            runnable = vmapped_fn
        with ctx:
            cache = _get_vmap_predict_cache(model)
            existing = _vmap_cache_get(cache, cache_key)
            if existing is not None:
                runnable = existing
            else:
                _vmap_cache_set(cache, cache_key, runnable)
        return runnable, True
    finally:
        compile_lock.release()


def _shape_dtype_struct_batched(arr: Any, batch_size: int) -> jax.ShapeDtypeStruct:
    return jax.ShapeDtypeStruct(
        (int(batch_size), *arr.shape),
        arr.dtype,
        weak_type=bool(getattr(arr, "weak_type", False)),
    )


def has_in_memory_batched_prediction_length(
    model: Any,
    model_name: str,
    len_and_widths: Sequence[tuple[int, int]],
    *,
    num_recycle: int | None = None,
    target_flexibility: float | None = None,
    large_complex_initialization: bool | None = None,
    dropout: bool | None = None,
) -> bool:
    """Return True iff every ``(padded_len, batch_width)`` has a matching resident vmap executable."""
    if not len_and_widths:
        return True
    if not supports_batched_validation(model):
        return True
    if model_name not in model.model_families:
        return False
    shape_ctx = _build_batched_shape_context(
        model,
        model_name,
        num_recycle=num_recycle,
        target_flexibility=target_flexibility,
        large_complex_initialization=large_complex_initialization,
        dropout=dropout,
        compile_only_key=True,
    )
    if _is_rbg_key(shape_ctx["default_call_key"]):
        return True
    if shape_ctx["effective_dropout"]:
        return True
    with shape_ctx["ctx"]:
        cache = model.__dict__.get("_tc2_cuda_vmap_predict_cache")
        shape_max_bs = dict(model.__dict__.get("_tc2_cuda_val_shape_max_bs", {}))
        if not isinstance(cache, dict) or not cache:
            # Allow skip only if every requested (len, width) was already downgraded to <= 1.
            if not shape_max_bs:
                return False
        keys_snapshot = list(cache.keys()) if isinstance(cache, dict) else []
    for padded_len, width in len_and_widths:
        req_w = max(1, min(_MAX_EXPLICIT_BATCH_SIZE, int(width)))
        if req_w <= 1:
            continue
        prefix = _build_batched_shape_prefix(shape_ctx, int(padded_len))
        matched = False
        for entry_key in keys_snapshot:
            if not (isinstance(entry_key, tuple) and len(entry_key) == 2):
                continue
            sk, cached_w = entry_key
            if not (isinstance(sk, tuple) and len(sk) >= 21 and sk[:19] == prefix):
                continue
            eff_w = min(req_w, int(shape_max_bs.get(sk, req_w)))
            if eff_w <= 1 or int(cached_w) == eff_w:
                matched = True
                break
        if not matched:
            # Also skip if OOM downgrade capped this exact prefix to serial (<= 1).
            matched = any(
                isinstance(sk, tuple) and len(sk) >= 21 and sk[:19] == prefix and int(cap) <= 1
                for sk, cap in shape_max_bs.items()
            )
        if not matched:
            return False
    return True


def compile_batched_prediction(
    model: Any,
    protein_complex: dict[str, Protein],
    model_name: str,
    batch_size: int,
    *,
    compile_blocking: bool = False,
    softmax_weight: float = 1.0,
    one_hot_weight: float = 1.0,
    temperature: float = 0.01,
    logit_scale: float = 2.0,
    dropout: bool | None = None,
    key: jax.Array | None = None,
) -> bool:
    """Lower and compile a batched ``jax.vmap`` prediction executable without device stacking.

    Uses ``jax.ShapeDtypeStruct`` for ``(B, *seq_shape)`` and ``(B, *key_shape)`` and
    shares the exact ``shape_key``, LRU cache, and per-``shape_key`` compile lock with
    :func:`batched_predict_candidates`. Returns ``True`` when ready or not applicable,
    and ``False`` when ``compile_blocking=False`` and another thread holds the shape lock.
    """
    eff_bs = max(1, min(_MAX_EXPLICIT_BATCH_SIZE, int(batch_size)))
    if eff_bs <= 1 or not supports_batched_validation(model):
        return True

    from bindcraft.af import accel

    shape_ctx = _build_batched_shape_context(
        model,
        model_name,
        dropout=dropout,
        softmax_weight=softmax_weight,
        one_hot_weight=one_hot_weight,
        temperature=temperature,
        logit_scale=logit_scale,
        key=key,
        compile_only_key=True,
    )
    call_key = shape_ctx["default_call_key"]
    if _is_rbg_key(call_key) or (shape_ctx["effective_dropout"] and key is None):
        return True

    with accel.fast_kernels_context(shape_ctx["fast_kernels"]):
        meta = _prepare_padded_prediction_inputs(model, protein_complex, model_name)
        _cnames, _clens, _tlens, _res_cnt, pad_n, ref_arrs = meta
        contiguous_prefix_mask, tri_attn_kv_perm = _resolve_sm90_tri_attn_layout(model, ref_arrs["seq_mask"])
        tri_attn_kv_perm_enabled = tri_attn_kv_perm is not None
        static_embeds = _try_get_monomer_static_embeds_oom_safe(
            model,
            model_name,
            shape_ctx,
            meta,
            contiguous_prefix_mask=contiguous_prefix_mask,
            tri_attn_kv_perm_enabled=tri_attn_kv_perm_enabled,
        )
        has_static_embeds = static_embeds is not None
        params = model.model_parameters[model_name]
        native_trunk_slab = _try_get_native_trunk_slab_oom_safe(
            model,
            model_name,
            shape_ctx,
            pad_n,
            params_override=params,
            for_vmap=True,
        )
        has_native_trunk = native_trunk_slab is not None
        shape_key = _build_batched_shape_key(
            shape_ctx,
            ref_arrs,
            pad_n,
            contiguous_prefix_mask,
            call_key,
            tri_attn_kv_perm_enabled=tri_attn_kv_perm_enabled,
            has_static_embeds=has_static_embeds,
            has_native_trunk=has_native_trunk,
            native_trunk_slab_sig=_native_trunk_slab_sig(native_trunk_slab),
        )
        with shape_ctx["ctx"]:
            shape_max_bs = model.__dict__.setdefault("_tc2_cuda_val_shape_max_bs", {})
            compile_bs = min(eff_bs, int(shape_max_bs.get(shape_key, eff_bs)))
        if compile_bs <= 1:
            return True
        rest_args = (
            ref_arrs["atoms"],
            ref_arrs["atom_mask"],
            ref_arrs["residue_index"],
            ref_arrs["asym_id"],
            ref_arrs["entity_id"],
            ref_arrs["interface_asym_id"],
            ref_arrs["seq_mask"],
            ref_arrs["flags"],
            jnp.asarray(shape_ctx["effective_dropout"]),
            jnp.asarray(softmax_weight),
            jnp.asarray(one_hot_weight),
            jnp.asarray(temperature),
            jnp.asarray(logit_scale),
        )
        if tri_attn_kv_perm_enabled:
            rest_args = rest_args + (tri_attn_kv_perm,)
        if has_static_embeds:
            rest_args = rest_args + (static_embeds,)
        if has_native_trunk:
            rest_args = rest_args + (native_trunk_slab,)
        while compile_bs > 1:
            with shape_ctx["ctx"]:
                shape_max_bs = model.__dict__.setdefault("_tc2_cuda_val_shape_max_bs", {})
                compile_bs = min(compile_bs, int(shape_max_bs.get(shape_key, compile_bs)))
            if compile_bs <= 1:
                return True
            cache_key = (shape_key, compile_bs)
            seqs_spec = keys_spec = _runnable = None
            ready = False
            oom_hit = False
            try:
                seqs_spec = _shape_dtype_struct_batched(ref_arrs["sequence"], compile_bs)
                keys_spec = _shape_dtype_struct_batched(call_key, compile_bs)
                _runnable, ready = _get_or_compile_vmap_executable(
                    model,
                    model_name,
                    shape_ctx,
                    shape_key,
                    pad_n,
                    compile_bs,
                    contiguous_prefix_mask,
                    params,
                    keys_spec,
                    seqs_spec,
                    rest_args,
                    compile_blocking=compile_blocking,
                    tri_attn_kv_perm_enabled=tri_attn_kv_perm_enabled,
                    has_static_embeds=has_static_embeds,
                    has_native_trunk=has_native_trunk,
                )
            except Exception as exc:
                _maybe_reraise_cuda_graph_error(exc)
                if not _is_oom_error(exc):
                    raise
                oom_hit = True
            else:
                return ready
            finally:
                seqs_spec = keys_spec = _runnable = None

            if not oom_hit:
                return ready
            next_width = max(1, compile_bs // 2)
            with shape_ctx["ctx"]:
                cache = _get_vmap_predict_cache(model)
                cache.pop(cache_key, None)
                shape_max_bs = model.__dict__.setdefault("_tc2_cuda_val_shape_max_bs", {})
                prev_cap = int(shape_max_bs.get(shape_key, compile_bs))
                shape_max_bs[shape_key] = min(prev_cap, next_width)
            _best_effort_trim_cuda_pool()
            print(
                f"CUDA batched validation compile OOM at padded_len={pad_n}, batch_size={compile_bs}; "
                f"lowering cap to batch_size={next_width}",
                flush=True,
            )
            compile_bs = next_width
        return True


def _predict_serial_complexes(
    model: Any,
    protein_complexes: Sequence[dict[str, Protein]],
    model_name: str,
    softmax_weight: float,
    one_hot_weight: float,
    temperature: float,
    logit_scale: float,
    *,
    keys: Sequence[jax.Array] | None = None,
) -> list[StructurePrediction]:
    """Evaluate complexes serially, pipelining resident ``cf-af2`` parsing when enabled."""
    n_items = len(protein_complexes)
    if n_items == 0:
        return []
    cf_preds: list[StructurePrediction | None] | None = None
    if n_items >= 2 and bool(getattr(model, "is_validation", False)) and bool(getattr(model, "fast_kernels", True)):
        from bindcraft import _cfaf2_validator

        if _cfaf2_validator.cfaf2_enabled(model_name):
            cf_preds = _cfaf2_validator.predict_complexes_cfaf2_pipelined(
                model,
                protein_complexes,
                model_name,
                softmax_weight=softmax_weight,
                one_hot_weight=one_hot_weight,
            )
    # The validator has already retried later candidates on a fresh server.
    # Keep each result and RNG key in its original slot, falling back only for misses.
    out: list[StructurePrediction] = []
    for i, comp in enumerate(protein_complexes):
        pred = cf_preds[i] if cf_preds is not None else None
        if pred is None:
            pred = _predict_single_complex_fallback(
                model, comp, model_name, softmax_weight, one_hot_weight, temperature, logit_scale,
                key=keys[i] if keys is not None else None,
                _skip_cfaf2=cf_preds is not None,
            )
        out.append(pred)
    return out


def _predict_single_complex_fallback(
    model: Any,
    protein_complex: dict[str, Protein],
    model_name: str,
    softmax_weight: float,
    one_hot_weight: float,
    temperature: float,
    logit_scale: float,
    *,
    dropout: bool | None = None,
    key: jax.Array | None = None,
    _skip_cfaf2: bool = False,
) -> StructurePrediction:
    if not _skip_cfaf2 and bool(getattr(model, "is_validation", False)) and bool(getattr(model, "fast_kernels", True)):
        from bindcraft import _cfaf2_validator

        if _cfaf2_validator.cfaf2_enabled(model_name):
            cf_pred = _cfaf2_validator.try_predict_complex_cfaf2(
                model,
                protein_complex,
                model_name,
                softmax_weight=softmax_weight,
                one_hot_weight=one_hot_weight,
                dropout=dropout,
            )
            if cf_pred is not None:
                return cf_pred
    if supports_batched_validation(model):
        from bindcraft.af import accel
        from bindcraft.af.alphafold.model import modules as af_modules

        if af_modules.monomer_template_hoist_enabled() and model_name in model.model_families and model.model_families[model_name][0] == "monomer":
            sc = _build_batched_shape_context(
                model,
                model_name,
                dropout=dropout,
                softmax_weight=softmax_weight,
                one_hot_weight=one_hot_weight,
                temperature=temperature,
                logit_scale=logit_scale,
                key=key,
                compile_only_key=False,
            )
            eff_key = sc["default_call_key"] if key is None else key
            with accel.fast_kernels_context(sc["fast_kernels"]):
                meta = _prepare_padded_prediction_inputs(model, protein_complex, model_name)
                cnames, clens, tlens, res_cnt, pad_n, arrs = meta
                contiguous_prefix_mask, tri_attn_kv_perm = _resolve_sm90_tri_attn_layout(model, arrs["seq_mask"])
                tri_attn_kv_perm_enabled = tri_attn_kv_perm is not None
                static_embeds = _try_get_monomer_static_embeds_oom_safe(
                    model,
                    model_name,
                    sc,
                    meta,
                    contiguous_prefix_mask=contiguous_prefix_mask,
                    tri_attn_kv_perm_enabled=tri_attn_kv_perm_enabled,
                )
                if static_embeds is not None:
                    params_snap = model.model_parameters[model_name]
                    native_trunk_slab = _try_get_native_trunk_slab_oom_safe(
                        model,
                        model_name,
                        sc,
                        pad_n,
                        params_override=params_snap,
                    )
                    has_native_trunk = native_trunk_slab is not None
                    compile_kwargs: dict[str, Any] = {
                        "num_recycle": sc["num_recycle"],
                        "target_flexibility": sc["target_flexibility"],
                        "large_complex_initialization": sc["large_complex_initialization"],
                        "static_no_dropout": sc["static_no_dropout"],
                        "subbatch_size": sc["subbatch_cfg"],
                        "contiguous_prefix_mask": contiguous_prefix_mask,
                        "has_static_embeds": True,
                    }
                    if has_native_trunk:
                        compile_kwargs["has_native_trunk"] = True
                    try:
                        single_fn = model._compiled_complex_prediction(model_name, pad_n, **compile_kwargs)
                        call_args = (
                            params_snap,
                            eff_key,
                            arrs["sequence"],
                            arrs["atoms"],
                            arrs["atom_mask"],
                            arrs["residue_index"],
                            arrs["asym_id"],
                            arrs["entity_id"],
                            arrs["interface_asym_id"],
                            arrs["seq_mask"],
                            arrs["flags"],
                            jnp.asarray(sc["effective_dropout"]),
                            jnp.asarray(softmax_weight),
                            jnp.asarray(one_hot_weight),
                            jnp.asarray(temperature),
                            jnp.asarray(logit_scale),
                            static_embeds,
                        )
                        if has_native_trunk:
                            call_args = call_args + (native_trunk_slab,)
                        pos, mask, metrics = single_fn(*call_args)
                    except Exception as exc:
                        _maybe_reraise_cuda_graph_error(exc)
                        if not _is_oom_error(exc):
                            raise
                        if has_native_trunk:
                            inv_fn = getattr(model, "invalidate_native_trunk_slab_cache", None)
                            if callable(inv_fn):
                                inv_fn(model_name)
                        _best_effort_trim_cuda_pool()
                    else:
                        return _slice_batched_prediction_output(
                            protein_complex,
                            cnames,
                            clens,
                            tlens,
                            res_cnt,
                            pos,
                            mask,
                            metrics,
                            fast_kernels=sc["fast_kernels"],
                            atoms=arrs["atoms"],
                            atom_mask=arrs["atom_mask"],
                            flags=arrs["flags"],
                        )
    if key is not None:
        predict_complex_fn = getattr(model, "_predict_complex", None)
        if _callable_accepts_kwarg(predict_complex_fn, "key"):
            kwargs: dict[str, Any] = {"key": key}
            if dropout is not None:
                kwargs["dropout"] = dropout
            return predict_complex_fn(
                protein_complex, model_name, softmax_weight, one_hot_weight, temperature, logit_scale, **kwargs
            )
        predict_fn = getattr(model, "predict", None)
        if _callable_accepts_kwarg(predict_fn, "key"):
            kwargs = {
                "model": model_name,
                "softmax_weight": softmax_weight,
                "one_hot_weight": one_hot_weight,
                "temperature": temperature,
                "logit_scale": logit_scale,
                "key": key,
            }
            if dropout is not None:
                kwargs["dropout"] = dropout
            return predict_fn({"complex": protein_complex}, **kwargs)["complex"]
        if supports_batched_validation(model):
            from bindcraft.af import accel

            with _model_state_lock(model):
                num_recycle = model.num_recycle
                target_flexibility = model.target_flexibility
                large_complex_initialization = model.large_complex_initialization
                effective_dropout = bool(getattr(model, "dropout", False)) if dropout is None else bool(dropout)
                static_no_dropout = (
                    model._static_no_dropout(effective_dropout)
                    if hasattr(model, "_static_no_dropout")
                    else (
                        not effective_dropout
                        and bool(getattr(model, "fast_kernels", False))
                        and bool(getattr(model, "is_validation", False))
                    )
                )
                subbatch_cfg = getattr(model, "subbatch_size", "auto")
            fast_kernels = bool(getattr(model, "fast_kernels", True))
            with accel.fast_kernels_context(fast_kernels):
                cnames, clens, tlens, res_cnt, pad_n, arrs = _prepare_padded_prediction_inputs(
                    model, protein_complex, model_name
                )
                contiguous_prefix_mask, tri_attn_kv_perm = _resolve_sm90_tri_attn_layout(model, arrs["seq_mask"])
                tri_attn_kv_perm_enabled = tri_attn_kv_perm is not None
                compile_kwargs: dict[str, Any] = {
                    "num_recycle": num_recycle,
                    "target_flexibility": target_flexibility,
                    "large_complex_initialization": large_complex_initialization,
                    "static_no_dropout": static_no_dropout,
                    "subbatch_size": subbatch_cfg,
                    "contiguous_prefix_mask": contiguous_prefix_mask,
                }
                if tri_attn_kv_perm_enabled:
                    compile_kwargs["tri_attn_kv_perm_enabled"] = True
                params_snap = model.model_parameters[model_name]
                native_trunk_slab = _try_get_native_trunk_slab_oom_safe(
                    model,
                    model_name,
                    {"fast_kernels": fast_kernels},
                    pad_n,
                    params_override=params_snap,
                )
                has_native_trunk = native_trunk_slab is not None
                if has_native_trunk:
                    compile_kwargs["has_native_trunk"] = True
                single_fn = model._compiled_complex_prediction(model_name, pad_n, **compile_kwargs)
                call_args = (
                    params_snap,
                    key,
                    arrs["sequence"],
                    arrs["atoms"],
                    arrs["atom_mask"],
                    arrs["residue_index"],
                    arrs["asym_id"],
                    arrs["entity_id"],
                    arrs["interface_asym_id"],
                    arrs["seq_mask"],
                    arrs["flags"],
                    jnp.asarray(effective_dropout),
                    jnp.asarray(softmax_weight),
                    jnp.asarray(one_hot_weight),
                    jnp.asarray(temperature),
                    jnp.asarray(logit_scale),
                )
                if tri_attn_kv_perm_enabled:
                    call_args = call_args + (tri_attn_kv_perm,)
                if has_native_trunk:
                    call_args = call_args + (native_trunk_slab,)
                pos, mask, metrics = single_fn(*call_args)
                return _slice_batched_prediction_output(
                    protein_complex,
                    cnames,
                    clens,
                    tlens,
                    res_cnt,
                    pos,
                    mask,
                    metrics,
                    fast_kernels=fast_kernels,
                    atoms=arrs["atoms"],
                    atom_mask=arrs["atom_mask"],
                    flags=arrs["flags"],
                )
        had_key = hasattr(model, "key")
        saved_key = getattr(model, "key", None)
        try:
            model.key = key
            if dropout is None:
                return model._predict_complex(
                    protein_complex, model_name, softmax_weight, one_hot_weight, temperature, logit_scale
                )
            return model._predict_complex(
                protein_complex, model_name, softmax_weight, one_hot_weight, temperature, logit_scale, dropout=dropout
            )
        finally:
            if had_key:
                model.key = saved_key
    if dropout is None:
        return model._predict_complex(
            protein_complex, model_name, softmax_weight, one_hot_weight, temperature, logit_scale
        )
    return model._predict_complex(
        protein_complex, model_name, softmax_weight, one_hot_weight, temperature, logit_scale, dropout=dropout
    )


def _batched_predict_complexes(
    model: Any,
    protein_complexes: Sequence[dict[str, Protein]],
    model_name: str,
    *,
    state_key: str | None = None,
    batch_size: int | None = None,
    keys: Sequence[jax.Array] | None = None,
    softmax_weight: float = 1.0,
    one_hot_weight: float = 1.0,
    temperature: float = 0.01,
    logit_scale: float = 2.0,
    max_batch_cap: int | None = None,
) -> list[StructurePrediction]:
    n_items = len(protein_complexes)
    if n_items == 0:
        return []
    if keys is not None and len(keys) != n_items:
        raise ValueError(f"Expected {n_items} PRNG keys to match states_list, got {len(keys)}.")

    shape_ctx = _build_batched_shape_context(
        model,
        model_name,
        softmax_weight=softmax_weight,
        one_hot_weight=one_hot_weight,
        temperature=temperature,
        logit_scale=logit_scale,
        key=keys[0] if keys is not None else None,
        compile_only_key=False,
    )
    ctx = shape_ctx["ctx"]
    effective_dropout = shape_ctx["effective_dropout"]
    default_call_key = None if keys is not None else shape_ctx["default_call_key"]

    has_rbg_key = (
        any(_is_rbg_key(k) for k in keys)
        if keys is not None
        else _is_rbg_key(default_call_key)
    )
    if (
        n_items == 1
        or has_rbg_key
        or (effective_dropout and keys is None)
        or (batch_size is not None and int(batch_size) <= 1)
        or (max_batch_cap is not None and int(max_batch_cap) <= 1)
    ):
        return _predict_serial_complexes(
            model,
            protein_complexes,
            model_name,
            softmax_weight,
            one_hot_weight,
            temperature,
            logit_scale,
            keys=keys,
        )

    is_binder_alone = _is_binder_alone_call(state_key, protein_complexes)

    # Protect cf-af2 unconditionally (both auto and explicit batch_size, and any multi-chain call).
    if _any_cfaf2_eligible_complex(
        model,
        protein_complexes,
        model_name,
        softmax_weight=softmax_weight,
        one_hot_weight=one_hot_weight,
    ):
        return _predict_serial_complexes(
            model,
            protein_complexes,
            model_name,
            softmax_weight,
            one_hot_weight,
            temperature,
            logit_scale,
            keys=keys,
        )

    # Easy win: avoid packing and SHA-256 hashing all candidates when auto batch width is guaranteed to be 1.
    # Enforce fail-closed live-VRAM telemetry (cudaMemGetInfo) once per batch call on CUDA for BOTH auto and explicit widths.
    cached_vram_gib: float | None = None
    cached_free_vram_gib: float | None = None
    if cuda_engine.is_cuda_backend():
        cached_free_vram_gib = live_cuda_free_vram_gib()
        if cached_free_vram_gib is None:
            return _predict_serial_complexes(
                model,
                protein_complexes,
                model_name,
                softmax_weight,
                one_hot_weight,
                temperature,
                logit_scale,
                keys=keys,
            )
        cached_vram_gib = _effective_vram_gib()
    if batch_size is None:
        cap_val = int(max_batch_cap) if (max_batch_cap is not None and int(max_batch_cap) >= 1) else _MAX_EXPLICIT_BATCH_SIZE
        min_pad_n = min((resolved_state_padded_length(model, comp) for comp in protein_complexes), default=None)
        if min_pad_n is not None and _monomer_native_t0_prefers_serial(model, model_name, shape_ctx, min_pad_n):
            return _predict_serial_complexes(
                model,
                protein_complexes,
                model_name,
                softmax_weight,
                one_hot_weight,
                temperature,
                logit_scale,
                keys=keys,
            )
        if cached_free_vram_gib is not None:
            top_auto_bs = cuda_val_batch_size(
                n_items,
                padded_len=min_pad_n,
                is_cuda=True,
                vram_gib=cached_vram_gib,
                is_binder_alone=is_binder_alone,
                free_vram_gib=cached_free_vram_gib,
            )
        else:
            top_auto_bs = cuda_val_batch_size(
                n_items,
                padded_len=min_pad_n,
                is_cuda=False,
                is_binder_alone=is_binder_alone,
            )
        if min(top_auto_bs, cap_val) <= 1:
            return _predict_serial_complexes(
                model,
                protein_complexes,
                model_name,
                softmax_weight,
                one_hot_weight,
                temperature,
                logit_scale,
                keys=keys,
            )

    from bindcraft.af import accel

    fast_kernels = shape_ctx["fast_kernels"]
    with accel.fast_kernels_context(fast_kernels):
        prepared = [
            (i, comp, _prepare_padded_prediction_inputs(model, comp, model_name))
            for i, comp in enumerate(protein_complexes)
        ]
        sm90_layouts = [
            _resolve_sm90_tri_attn_layout(model, meta[5]["seq_mask"])
            for _i, _comp, meta in prepared
        ]
        prefix_masks = [layout[0] for layout in sm90_layouts]
        kv_perms = [layout[1] for layout in sm90_layouts]
        kv_perm_flags = [perm is not None for perm in kv_perms]
        groups = _group_compatible_prediction_entries(
            prepared,
            state_key=state_key,
            model_name=model_name,
            keys=keys,
            contiguous_prefix_masks=prefix_masks,
            tri_attn_kv_perm_flags=kv_perm_flags,
        )
        outputs: list[StructurePrediction | None] = [None] * n_items
        params = model.model_parameters[model_name]

        def _run_serial_items(indices: Sequence[int]) -> None:
            comps = [prepared[p_idx][1] for p_idx in indices]
            item_keys = [keys[prepared[p_idx][0]] for p_idx in indices] if keys is not None else None
            preds = _predict_serial_complexes(
                model,
                comps,
                model_name,
                softmax_weight,
                one_hot_weight,
                temperature,
                logit_scale,
                keys=item_keys,
            )
            for p_idx, pred in zip(indices, preds):
                orig_idx = prepared[p_idx][0]
                outputs[orig_idx] = pred

        def _run_chunk_with_oom_fallback(
            chunk: list[int],
            width: int,
            shape_key: tuple,
            contiguous_prefix_mask: bool = False,
            tri_attn_kv_perm: jax.Array | None = None,
            static_embeds: dict[str, Any] | None = None,
            native_trunk_slab: Any = None,
        ) -> None:
            real_count = len(chunk)
            if real_count == 0:
                return
            with ctx:
                shape_max_bs = model.__dict__.setdefault("_tc2_cuda_val_shape_max_bs", {})
                learned_cap = int(shape_max_bs.get(shape_key, width))
            eff_width = min(width, learned_cap)
            if real_count == 1 or eff_width <= 1:
                _run_serial_items(chunk)
                return
            if real_count > eff_width:
                for sub_start in range(0, real_count, eff_width):
                    _run_chunk_with_oom_fallback(
                        chunk[sub_start : sub_start + eff_width],
                        eff_width,
                        shape_key,
                        contiguous_prefix_mask,
                        tri_attn_kv_perm,
                        static_embeds,
                        native_trunk_slab,
                    )
                return

            pad_count = eff_width - real_count
            padded_chunk = list(chunk) + ([chunk[-1]] * pad_count)
            ref_meta = prepared[chunk[0]][2]
            cnames, clens, tlens, res_cnt, pad_n, ref_arrs = ref_meta
            cache_key = (shape_key, eff_width)
            tri_attn_kv_perm_enabled = tri_attn_kv_perm is not None
            has_static_embeds = static_embeds is not None
            has_native_trunk = native_trunk_slab is not None
            seqs_batch = keys_batch = rest_args = runnable = None
            b_pos = b_mask = b_metrics = None
            chunk_outputs: list[tuple[int, StructurePrediction]] | None = None
            oom_hit = False
            try:
                seqs_batch = jnp.stack([prepared[p_idx][2][5]["sequence"] for p_idx in padded_chunk], axis=0)
                if keys is not None:
                    keys_batch = jnp.stack([keys[prepared[p_idx][0]] for p_idx in padded_chunk], axis=0)
                else:
                    assert default_call_key is not None
                    keys_batch = jnp.stack([default_call_key] * eff_width, axis=0)
                rest_args = (
                    ref_arrs["atoms"],
                    ref_arrs["atom_mask"],
                    ref_arrs["residue_index"],
                    ref_arrs["asym_id"],
                    ref_arrs["entity_id"],
                    ref_arrs["interface_asym_id"],
                    ref_arrs["seq_mask"],
                    ref_arrs["flags"],
                    jnp.asarray(effective_dropout),
                    jnp.asarray(softmax_weight),
                    jnp.asarray(one_hot_weight),
                    jnp.asarray(temperature),
                    jnp.asarray(logit_scale),
                )
                if tri_attn_kv_perm_enabled:
                    rest_args = rest_args + (tri_attn_kv_perm,)
                if has_static_embeds:
                    rest_args = rest_args + (static_embeds,)
                if has_native_trunk:
                    rest_args = rest_args + (native_trunk_slab,)
                runnable, _ready = _get_or_compile_vmap_executable(
                    model,
                    model_name,
                    shape_ctx,
                    shape_key,
                    pad_n,
                    eff_width,
                    contiguous_prefix_mask,
                    params,
                    keys_batch,
                    seqs_batch,
                    rest_args,
                    compile_blocking=True,
                    tri_attn_kv_perm_enabled=tri_attn_kv_perm_enabled,
                    has_static_embeds=has_static_embeds,
                    has_native_trunk=has_native_trunk,
                )
                assert runnable is not None
                b_pos, b_mask, b_metrics = runnable(params, keys_batch, seqs_batch, *rest_args)
                jax.block_until_ready((b_pos, b_mask, b_metrics))
                chunk_outputs = []
                for local_i, p_idx in enumerate(chunk):
                    orig_idx, comp, _meta = prepared[p_idx]
                    metrics_i = jax.tree_util.tree_map(lambda x, idx=local_i: x[idx], b_metrics)
                    chunk_outputs.append(
                        (
                            orig_idx,
                            _slice_batched_prediction_output(
                                comp,
                                cnames,
                                clens,
                                tlens,
                                res_cnt,
                                b_pos[local_i],
                                b_mask[local_i],
                                metrics_i,
                                fast_kernels=fast_kernels,
                                atoms=ref_arrs["atoms"],
                                atom_mask=ref_arrs["atom_mask"],
                                flags=ref_arrs["flags"],
                            ),
                        )
                    )
            except Exception as exc:
                _maybe_reraise_cuda_graph_error(exc)
                if not _is_oom_error(exc):
                    raise
                oom_hit = True
            else:
                for orig_idx, pred in chunk_outputs:
                    outputs[orig_idx] = pred
                return
            finally:
                b_pos = b_mask = b_metrics = None
                seqs_batch = keys_batch = rest_args = chunk_outputs = None
                runnable = None

            if not oom_hit:
                return
            next_width = max(1, eff_width // 2)
            with ctx:
                cache = _get_vmap_predict_cache(model)
                cache.pop(cache_key, None)
                shape_max_bs = model.__dict__.setdefault("_tc2_cuda_val_shape_max_bs", {})
                prev_cap = int(shape_max_bs.get(shape_key, eff_width))
                shape_max_bs[shape_key] = min(prev_cap, next_width)
            _best_effort_trim_cuda_pool()
            print(
                f"CUDA batched validation OOM at padded_len={pad_n}, batch_size={eff_width}; "
                f"splitting down to batch_size={next_width}",
                flush=True,
            )
            if next_width <= 1:
                if has_native_trunk:
                    inv_fn = getattr(model, "invalidate_native_trunk_slab_cache", None)
                    if callable(inv_fn):
                        inv_fn(model_name)
                _run_serial_items(chunk)
            else:
                retry_slab = native_trunk_slab
                retry_shape_key = shape_key
                if has_native_trunk:
                    retry_slab = None
                    inv_fn = getattr(model, "invalidate_native_trunk_slab_cache", None)
                    if callable(inv_fn):
                        inv_fn(model_name)
                    retry_call_key = (
                        keys[prepared[chunk[0]][0]] if keys is not None else default_call_key
                    )
                    assert retry_call_key is not None
                    retry_shape_key = _build_batched_shape_key(
                        shape_ctx,
                        ref_arrs,
                        pad_n,
                        contiguous_prefix_mask,
                        retry_call_key,
                        tri_attn_kv_perm_enabled=tri_attn_kv_perm_enabled,
                        has_static_embeds=has_static_embeds,
                        has_native_trunk=False,
                    )
                for sub_start in range(0, real_count, next_width):
                    _run_chunk_with_oom_fallback(
                        chunk[sub_start : sub_start + next_width],
                        next_width,
                        retry_shape_key,
                        contiguous_prefix_mask,
                        tri_attn_kv_perm,
                        static_embeds,
                        retry_slab,
                    )

        for grp in groups:
            if len(grp) == 1:
                _run_serial_items(grp)
                continue
            ref_meta = prepared[grp[0]][2]
            ref_arrs = ref_meta[5]
            grp_pad_n = ref_meta[4]
            grp_contiguous_prefix_mask = bool(prefix_masks[grp[0]])
            grp_tri_attn_kv_perm = kv_perms[grp[0]]
            grp_tri_attn_kv_perm_enabled = grp_tri_attn_kv_perm is not None
            if batch_size is None:
                if _monomer_native_t0_prefers_serial(
                    model, model_name, shape_ctx, grp_pad_n, params_override=params
                ):
                    target_bs = 1
                elif cached_vram_gib is not None:
                    target_bs = cuda_val_batch_size(
                        len(grp),
                        padded_len=grp_pad_n,
                        is_cuda=True,
                        vram_gib=cached_vram_gib,
                        is_binder_alone=is_binder_alone,
                        free_vram_gib=cached_free_vram_gib,
                    )
                else:
                    target_bs = cuda_val_batch_size(
                        len(grp),
                        padded_len=grp_pad_n,
                        is_binder_alone=is_binder_alone,
                    )
            else:
                target_bs = max(1, min(_MAX_EXPLICIT_BATCH_SIZE, int(batch_size)))
                if cached_free_vram_gib is not None:
                    target_bs = _admit_batch_width_for_free_vram(
                        target_bs,
                        grp_pad_n,
                        free_vram_gib=cached_free_vram_gib,
                        is_monomer=is_binder_alone,
                    )
            if max_batch_cap is not None and int(max_batch_cap) >= 1:
                target_bs = min(target_bs, int(max_batch_cap))
            if target_bs <= 1:
                _run_serial_items(grp)
                continue
            if keys is not None:
                grp_call_key = keys[prepared[grp[0]][0]]
            else:
                assert default_call_key is not None
                grp_call_key = default_call_key
            grp_static_embeds = _try_get_monomer_static_embeds_oom_safe(
                model,
                model_name,
                shape_ctx,
                ref_meta,
                contiguous_prefix_mask=grp_contiguous_prefix_mask,
                tri_attn_kv_perm_enabled=grp_tri_attn_kv_perm_enabled,
            )
            grp_has_static_embeds = grp_static_embeds is not None
            grp_native_trunk_slab = _try_get_native_trunk_slab_oom_safe(
                model,
                model_name,
                shape_ctx,
                grp_pad_n,
                params_override=params,
                for_vmap=True,
            )
            grp_has_native_trunk = grp_native_trunk_slab is not None
            shape_key = _build_batched_shape_key(
                shape_ctx,
                ref_arrs,
                grp_pad_n,
                grp_contiguous_prefix_mask,
                grp_call_key,
                tri_attn_kv_perm_enabled=grp_tri_attn_kv_perm_enabled,
                has_static_embeds=grp_has_static_embeds,
                has_native_trunk=grp_has_native_trunk,
                native_trunk_slab_sig=_native_trunk_slab_sig(grp_native_trunk_slab),
            )
            pos = 0
            while pos < len(grp):
                with ctx:
                    shape_max_bs = model.__dict__.setdefault("_tc2_cuda_val_shape_max_bs", {})
                    cur_bs = min(target_bs, int(shape_max_bs.get(shape_key, target_bs)))
                if cur_bs <= 1:
                    _run_serial_items(grp[pos:])
                    break
                chunk = grp[pos : pos + cur_bs]
                pos += len(chunk)
                _run_chunk_with_oom_fallback(
                    chunk,
                    cur_bs,
                    shape_key,
                    grp_contiguous_prefix_mask,
                    grp_tri_attn_kv_perm,
                    grp_static_embeds,
                    grp_native_trunk_slab,
                )

    if any(out is None for out in outputs):
        raise RuntimeError("CUDA batched prediction failed to populate every output slot.")
    return outputs  # type: ignore[return-value]


def batched_predict_candidates(
    model: Any,
    states_list: Sequence[ProteinStates | dict[str, Protein]],
    model_name: str,
    *,
    state_key: str | None = None,
    batch_size: int | None = None,
    state_name: str | None = None,
    keys: Sequence[jax.Array] | None = None,
    softmax_weight: float = 1.0,
    one_hot_weight: float = 1.0,
    temperature: float = 0.01,
    logit_scale: float = 2.0,
    max_batch_cap: int | None = None,
) -> list[Any]:
    """Run ``jax.vmap`` candidate predictions sharing frozen ``model_parameters``.

    Accepts:
      * A sequence of protein complexes (``dict[str, Protein]``) -> ``list[StructurePrediction]``.
      * A sequence of ``ProteinStates`` with ``state_name`` given -> extracts ``ps[state_name]``
        and returns ``list[StructurePrediction]``.
      * A sequence of ``ProteinStates`` with ``state_name=None`` -> groups by state name,
        batches each state independently, and returns ``list[StructurePredictions]``
        preserving exact per-candidate state key order.

    Partial final chunks are tail-padded with ``chunk[-1]`` to the fixed static
    ``batch_size`` and strictly sliced back to ``[:real_count]`` so XLA compiles at
    most one ``B > 1`` executable per shape tier.
    """
    n_items = len(states_list)
    if n_items == 0:
        return []
    first = states_list[0]
    if _is_protein_complex(first):
        if state_name is not None:
            raise ValueError("state_name cannot be set when states_list holds protein complexes directly.")
        return _batched_predict_complexes(
            model,
            states_list,  # type: ignore[arg-type]
            model_name,
            state_key=state_key,
            batch_size=batch_size,
            keys=keys,
            softmax_weight=softmax_weight,
            one_hot_weight=one_hot_weight,
            temperature=temperature,
            logit_scale=logit_scale,
            max_batch_cap=max_batch_cap,
        )
    if state_name is not None:
        complexes = [ps[state_name] for ps in states_list]  # type: ignore[index]
        return _batched_predict_complexes(
            model,
            complexes,
            model_name,
            state_key=state_name,
            batch_size=batch_size,
            keys=keys,
            softmax_weight=softmax_weight,
            one_hot_weight=one_hot_weight,
            temperature=temperature,
            logit_scale=logit_scale,
            max_batch_cap=max_batch_cap,
        )
    if keys is not None and len(keys) != n_items:
        raise ValueError(f"Expected {n_items} PRNG keys to match states_list, got {len(keys)}.")
    by_state: dict[str, list[int]] = {}
    for i, ps in enumerate(states_list):
        for st_name in ps:
            by_state.setdefault(st_name, []).append(i)
    per_candidate: list[StructurePredictions] = [{} for _ in range(n_items)]
    for st_name, idxs in by_state.items():
        st_complexes = [states_list[i][st_name] for i in idxs]  # type: ignore[index]
        st_keys = [keys[i] for i in idxs] if keys is not None else None
        st_preds = _batched_predict_complexes(
            model,
            st_complexes,
            model_name,
            state_key=st_name,
            batch_size=batch_size,
            keys=st_keys,
            softmax_weight=softmax_weight,
            one_hot_weight=one_hot_weight,
            temperature=temperature,
            logit_scale=logit_scale,
            max_batch_cap=max_batch_cap,
        )
        for i, pred in zip(idxs, st_preds):
            per_candidate[i][st_name] = pred
    return [
        {st_name: per_candidate[i][st_name] for st_name in states_list[i]}
        for i in range(n_items)
    ]


def predict_validation_ensembles_batched(
    structure_predictor: Any,
    candidate_states: Sequence[ProteinStates],
    models: tuple[str, ...],
    candidate_stage_filters: Sequence[dict | None] | None = None,
    *,
    primary_state: str | None = None,
    batch_width: int | None = None,
    max_batch_cap: int | None = None,
    out_timings: list[float] | None = None,
) -> tuple[list[Any], list[int]]:
    """Run CUDA batched validation across ``candidate_states`` preserving exact cascade semantics.

    Returns ``(ensembles, model_state_call_counts)`` aligned 1:1 with ``candidate_states``:
      * Phase 1 batches ``primary_state`` across active cascade candidates in chunk order,
        then evaluates ``primary_conf`` + ``primary_oor`` per candidate on host in exact
        serial order (with isolated per-candidate ``_filter_pass_cache``).
      * Phase 2 compacts surviving cascade candidates and batches remaining states
        (e.g. ``binder_alone``) strictly across survivors.
      * Phase 3 batches non-cascade states grouped by state name.
      * Restores exact ``protein_states`` key order and evaluates remaining/full confidence
        and out-of-reach filters per surviving candidate identically to serial
        ``predict_validation_ensemble``.
    """
    from bindcraft import MPNN_stage
    from bindcraft.af import accel
    from bindcraft.filters import _filter_pass_cache, evaluate_design_filters

    n = len(candidate_states)
    if n == 0:
        return [], []
    if n == 1:
        sf0 = candidate_stage_filters[0] if candidate_stage_filters else None
        p_state0 = primary_state if (primary_state is not None and primary_state in candidate_states[0]) else None
        t0 = time.perf_counter()
        ens0 = MPNN_stage.predict_validation_ensemble(
            structure_predictor, candidate_states[0], models, sf0, primary_state=p_state0
        )
        dt0 = time.perf_counter() - t0
        calls0 = sum(len(mp) for mp in ens0.model_predictions.values())
        if out_timings is not None:
            out_timings[:] = [dt0]
        return [ens0], [calls0]

    fast_on = accel.fast_kernels_enabled()
    model_preds: list[dict[str, StructurePredictions]] = [{} for _ in range(n)]
    failed_conf: list[list[str]] = [[] for _ in range(n)]
    out_of_reach_res: list[tuple[str, ...]] = [() for _ in range(n)]
    active: list[bool] = [True] * n
    call_counts: list[int] = [0] * n
    call_times: list[float] = [0.0] * n

    plans = [
        MPNN_stage._build_cascade_plan(
            candidate_states[i],
            candidate_stage_filters[i] if candidate_stage_filters else None,
            primary_state=(
                primary_state if (primary_state is not None and primary_state in candidate_states[i]) else None
            ),
            fast_on=fast_on,
        )
        for i in range(n)
    ]

    def _run_state_batch(st_name: str, idxs: list[int], model_name: str) -> dict[int, StructurePrediction]:
        if not idxs:
            return {}
        complexes = [candidate_states[idx][st_name] for idx in idxs]
        t0 = time.perf_counter()
        preds = batched_predict_candidates(
            structure_predictor,
            complexes,
            model_name,
            state_key=st_name,
            batch_size=batch_width,
            max_batch_cap=max_batch_cap,
        )
        per_item = (time.perf_counter() - t0) / len(idxs)
        for idx in idxs:
            call_counts[idx] += 1
            call_times[idx] += per_item
        return dict(zip(idxs, preds))

    for model_number, model_name in enumerate(models, start=1):
        live_idxs = [i for i in range(n) if active[i]]
        if not live_idxs:
            break

        primary_by_state: dict[str, list[int]] = {}
        non_cascade_by_state: dict[str, list[int]] = {}
        for i in live_idxs:
            c_state = plans[i][0]
            if c_state is not None:
                primary_by_state.setdefault(c_state, []).append(i)
            else:
                for st_name in candidate_states[i]:
                    non_cascade_by_state.setdefault(st_name, []).append(i)

        # Phase 1: primary state across cascade-eligible active candidates in chunk order.
        for st_name, idxs in primary_by_state.items():
            st_preds = _run_state_batch(st_name, idxs, model_name)
            for i in idxs:
                model_preds[i][model_name] = {st_name: st_preds[i]}
                _, p_conf_f, p_oor_f, _, _, _ = plans[i]
                p_only_states = {st_name: candidate_states[i][st_name]}
                p_only_preds = {st_name: st_preds[i]}
                with _filter_pass_cache():
                    if p_conf_f:
                        failed = evaluate_design_filters(p_conf_f, p_only_states, p_only_preds)[0]
                        if failed is not True:
                            failed_conf[i] = list(failed)
                            active[i] = False
                            continue
                    if p_oor_f:
                        p_model_preds = {
                            m: {st_name: ps[st_name]} for m, ps in model_preds[i].items() if st_name in ps
                        }
                        oor = MPNN_stage.checks_out_of_reach(p_oor_f, p_only_states, p_model_preds, len(models))
                        if oor:
                            out_of_reach_res[i] = tuple(oor)
                            active[i] = False

        # Phase 2: compact surviving cascade candidates for remaining states (e.g. binder_alone).
        rem_by_state: dict[str, list[int]] = {}
        for i in live_idxs:
            if not active[i]:
                continue
            c_state = plans[i][0]
            if c_state is not None:
                for st_name in candidate_states[i]:
                    if st_name != c_state:
                        rem_by_state.setdefault(st_name, []).append(i)

        for st_name, idxs in rem_by_state.items():
            st_preds = _run_state_batch(st_name, idxs, model_name)
            for i in idxs:
                model_preds[i][model_name][st_name] = st_preds[i]

        # Phase 3: non-cascade states grouped by state name.
        for st_name, idxs in non_cascade_by_state.items():
            st_preds = _run_state_batch(st_name, idxs, model_name)
            for i in idxs:
                model_preds[i].setdefault(model_name, {})[st_name] = st_preds[i]

        # Restore exact protein_states key order and evaluate remaining / full filters per candidate.
        for i in live_idxs:
            if not active[i]:
                continue
            p_states = candidate_states[i]
            ordered = {
                st_name: model_preds[i][model_name][st_name]
                for st_name in p_states
                if st_name in model_preds[i][model_name]
            }
            model_preds[i][model_name] = ordered
            c_state, _, _, r_conf_f, r_oor_f, full_conf_f = plans[i]
            eff_conf = r_conf_f if c_state is not None else full_conf_f
            with _filter_pass_cache():
                failed = evaluate_design_filters(eff_conf, p_states, ordered)[0] if eff_conf else True
                if failed is not True:
                    failed_conf[i] = list(failed)
                    active[i] = False
                    continue
                if r_oor_f and model_number < len(models):
                    oor = MPNN_stage.checks_out_of_reach(r_oor_f, p_states, model_preds[i], len(models))
                    if oor:
                        out_of_reach_res[i] = tuple(oor)
                        active[i] = False

    ensembles = [
        MPNN_stage.ValidationEnsemble(
            MPNN_stage.ensemble_mean_predictions(candidate_states[i], model_preds[i]),
            model_preds[i],
            failed_conf[i],
            out_of_reach_res[i],
        )
        for i in range(n)
    ]
    if out_timings is not None:
        out_timings[:] = call_times
    return ensembles, call_counts
