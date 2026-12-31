# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
# Governed by the Ariax Bio Source-Available License 1.2 (see LICENSE).

"""Multi-trajectory batched design (``jax.vmap`` ``B=2/4``) policy and runner for Cloud TPU.

Extends :class:`bindcraft._metal_batched_design.BatchedGradientDesignRunner` with
TPU-specific chip/HBM admission, per-lane resident TriMul save-tier stepping
(``abz -> mid -> none``), and immutable ``TpuRuntimePolicy`` propagation across
``jax.jit(jax.vmap(...))`` traces.

Design invariants:
  * **v5p Megacore (2-core, 95.73 GiB)**: ``auto`` selects ``B=2`` for
    ``N <= 640`` (capped by ``remaining_trajectories``) because ``grid=(B,)``
    with ``dimension_semantics=("parallel",)`` distributes trajectories across
    both TensorCores while sharing weights once in HBM/VMEM.
  * **1-core v6e/v5e**: ``auto`` selects ``B=4`` (``v6e``) or ``B=2`` (``v5e``)
    for ``N <= 128`` and stays at ``B=1`` for ``N >= 192`` (honoring live
    empirical evidence that 1-core chips serialize ``grid=(B, ...)`` at
    ``N >= 192``). Explicit ``BC2_TPU_DESIGN_BATCH_SIZE=2|4`` is honored whenever
    the per-lane HBM budget fits, otherwise cleanly falls back to ``B=1``.
  * **B=1 untouched**: ``batch_size=1`` bypasses ``jax.vmap`` entirely.
  * **Exact per-trajectory PRNG**: slot keys derive via
    ``jax.random.fold_in(campaign_key, traj_idx)`` and advance via
    ``jax.vmap(jax.random.split)``, matching serial key streams bit-for-bit.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence, Set as AbstractSet
import contextlib
import dataclasses
import math
import os
import re
import threading
import time
from typing import Any

import jax
from bindcraft._engine import tpu
from jax import Array
import jax.numpy as jnp
import numpy as np

from bindcraft import _metal_batched_design as _mbd
from bindcraft._metal_batched_design import (
    BatchedGradientDesignRunner,
    BatchedSequenceOptimizer,
    TrajectoryBatchItem,
    TrajectoryBatchResult,
    _array_content_equal,
    _default_stage_best_update_fn,
    _deterministic_batch_seed,
    _extract_state_iptm_vec,
    _normalize_device_key,
    _pad_chain_sequence,
    _slice_predict_output,
    _slice_prediction_arrays,
    _slice_scalar_metrics_for_recorder,
    _split_batched_keys,
    _stage_sequence_optimizer,
    _unwrap_jit,
    _where_batch_tree,
    build_shared_model_schedule,
    can_batch_campaign_settings,
    items_templates_compatible,
)
from bindcraft._engine.tpu import (
    TRIMUL_MOSAIC_CHANNELS, _padded_tile_n,
    DEFAULT_RESIDENT_SAVE_MODE,
    MAX_RESIDENT_PAIR_N,
    RESIDENT_SAVE_MODES,
)
from bindcraft.campaign_log import hallucination_successful, stage_outcome
from bindcraft.loss import (
    DesignLoss,
    compiled_weighted_design_loss,
    frozen_interface_arguments,
    renamed_loss_name,
    renamed_state_losses,
    weighted_design_loss,
)
from bindcraft.prediction import (
    collect_shared_chains,
    split_residue_arrays_by_chain,
    update_shared_sequences,
)
from bindcraft.protein import (
    Protein,
    ProteinStates,
    ResidueFlags,
    StructurePrediction,
    StructurePredictions,
    has_residue_flag,
    is_binder_chain,
)
from bindcraft.sequence_optimization import (
    INTERFACE_CUTOFF,
    OMITTED_AMINO_ACID_LOGIT,
    SemigreedySequenceSampler,
    SequenceOptimizer,
    _sum_state_gradients,
    omitted_amino_acid_mask,
    pseudo_beta_interface_mask,
)
from bindcraft.settings import (
    DEFAULT_SETTINGS,
    design_stage_rounds,
    merged_gradient_sequence_updates,
)
from bindcraft.trajectory import STAGE_NAMES, TrajectoryState, judge_stage, transfer_binder_sequences

ENV_TPU_DESIGN_BATCH_SIZE = "BC2_TPU_DESIGN_BATCH_SIZE"
ENV_TPU_POOLED_POST_VAL = "BC2_TPU_POOLED_POST_VAL"
ENV_TPU_BATCHED_FUSED_STEP = "BC2_TPU_BATCHED_FUSED_STEP"
ENV_TPU_BATCHED_MUTATE = "BC2_TPU_BATCHED_MUTATE"
ENV_TPU_DESIGN_SLOT_COMPACT = "BC2_TPU_DESIGN_SLOT_COMPACT"
ENV_TPU_STRIP_BEST_DISTOGRAM = "BC2_TPU_STRIP_BEST_DISTOGRAM"
SUPPORTED_TPU_BATCH_SIZES: tuple[int, ...] = (1, 2, 4)
_MAX_FUSED_STEP_CACHE = 32
_MAX_MUTATE_POST_CACHE = 16
_ORIG_COMPILED_WEIGHTED_DESIGN_LOSS = compiled_weighted_design_loss

V5P_AUTO_MAX_LEN = 640
SINGLE_CORE_AUTO_MAX_LEN = 128
SINGLE_CORE_SERIAL_MIN_LEN = 192

DEFAULT_SHARED_WEIGHTS_GIB = 1.0
DEFAULT_V5P_USABLE_HBM_GIB = 95.73
DEFAULT_V6E_USABLE_HBM_GIB = 31.24
DEFAULT_V5E_USABLE_HBM_GIB = 15.75
_V6E_HBM_THRESHOLD_GIB = 24.0
_HBM_BASE_SAFETY_FRAC = 0.90
_HBM_RESIDENT_SAVE_SAFETY_FRAC = 0.75
_EVOFORMER_BLOCKS = 48

_FALSE_VALUES = frozenset({"0", "false", "f", "no", "n", "off"})

# Empirically calibrated per-lane activation HBM anchors (GiB, excluding ~1.0 GiB
# shared weights) derived from TPU tuning measurements (use_remat=True, xla).
_BASE_LANE_HBM_ANCHORS_GIB: tuple[tuple[int, float], ...] = (
    (64, 0.8),
    (128, 1.2),
    (192, 2.0),
    (256, 3.2),
    (320, 5.8),
    (384, 8.2),
    (480, 14.5),
    (512, 16.5),
    (640, 29.5),
)

__all__ = [
    "DEFAULT_SHARED_WEIGHTS_GIB",
    "ENV_TPU_BATCHED_FUSED_STEP",
    "ENV_TPU_BATCHED_MUTATE",
    "ENV_TPU_DESIGN_BATCH_SIZE",
    "ENV_TPU_DESIGN_SLOT_COMPACT",
    "ENV_TPU_POOLED_POST_VAL",
    "SINGLE_CORE_AUTO_MAX_LEN",
    "SINGLE_CORE_SERIAL_MIN_LEN",
    "SUPPORTED_TPU_BATCH_SIZES",
    "V5P_AUTO_MAX_LEN",
    "BatchedGradientDesignRunner",
    "PooledSlotSpec",
    "TpuBatchedGradientDesignRunner",
    "TrajectoryBatchItem",
    "TrajectoryBatchResult",
    "build_shared_model_schedule",
    "can_batch_campaign_settings",
    "compute_per_lane_tpu_hbm_gib",
    "derive_batch_slot_keys",
    "is_vmap_safe_prng",
    "items_templates_compatible",
    "parse_tpu_design_batch_size_env",
    "pooled_post_val_enabled",
    "redesign_and_validate_binder_batch",
    "resolve_tpu_compact_stage_width",
    "resolve_tpu_design_batch_size",
    "select_batched_resident_trimul_save_mode",
    "tpu_batched_fused_step_enabled",
    "tpu_batched_mutate_enabled",
    "tpu_design_slot_compact_enabled",
]


def pooled_post_val_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True when pooled TPU ``post_s`` validation is enabled (default on, opt-out ``=0``)."""
    environ = os.environ if env is None else env
    raw = str(environ.get(ENV_TPU_POOLED_POST_VAL, "")).strip().lower()
    if not raw:
        return True
    return raw not in _FALSE_VALUES


def tpu_batched_fused_step_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True when single-JIT fused batched K=1 gradient step is enabled (default on, opt-out ``=0``)."""
    environ = os.environ if env is None else env
    raw = str(environ.get(ENV_TPU_BATCHED_FUSED_STEP, "")).strip().lower()
    if not raw:
        return True
    return raw not in _FALSE_VALUES


def tpu_batched_mutate_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True when fused zero-sync batched mutate selection is enabled (default on, opt-out ``=0``)."""
    environ = os.environ if env is None else env
    raw = str(environ.get(ENV_TPU_BATCHED_MUTATE, "")).strip().lower()
    if not raw:
        return True
    return raw not in _FALSE_VALUES


def tpu_design_slot_compact_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True when stage-boundary active-slot compaction is enabled (default on, opt-out ``=0``)."""
    environ = os.environ if env is None else env
    raw = str(environ.get(ENV_TPU_DESIGN_SLOT_COMPACT, "")).strip().lower()
    if not raw:
        return True
    return raw not in _FALSE_VALUES


def _tpu_strip_best_distogram_enabled(env: Mapping[str, str] | None = None) -> bool:
    environ = os.environ if env is None else env
    raw = str(environ.get(ENV_TPU_STRIP_BEST_DISTOGRAM, "")).strip().lower()
    if not raw:
        return True
    return raw not in _FALSE_VALUES


def resolve_tpu_compact_stage_width(
    active_count: int,
    current_batch_size: int,
    *,
    compiled_widths: AbstractSet[int] = frozenset(),
    is_v5p: bool = False,
    allow_uncompiled_widths: bool = False,
    env: Mapping[str, str] | None = None,
) -> int:
    """Pick the smallest canonical TPU width fitting ``active_count`` without surprise XLA compiles.

    Invariants:
      * Only considers canonical widths ``(1, 2, 4)`` strictly below ``current_batch_size``
        and ``>= active_count`` (so 3 survivors at ``B=4`` stay at ``B=4``).
      * Never selects an uncompiled/unadmitted width unless ``allow_uncompiled_widths=True``.
      * On ``v5p`` Megacore, ``B=2`` spans both TensorCores, so ``B=2`` only compacts to
        ``B=1`` when ``active_count <= 1`` AND ``B=1`` is already compiled/admitted.
    """
    if not tpu_design_slot_compact_enabled(env):
        return int(current_batch_size)
    k = int(active_count)
    cur = int(current_batch_size)
    if k <= 0 or k >= cur:
        return cur
    candidates = [w for w in SUPPORTED_TPU_BATCH_SIZES if k <= w < cur]
    if not candidates:
        return cur
    if not allow_uncompiled_widths:
        candidates = [w for w in candidates if w in compiled_widths]
    if is_v5p:
        # Preserve 2-core Megacore parallelism when 2+ lanes remain.
        candidates = [w for w in candidates if not (w == 1 and k > 1)]
    return min(candidates) if candidates else cur


def _lru_get(cache: OrderedDict, key: Any) -> Any:
    val = cache.get(key)
    if val is not None:
        cache.move_to_end(key)
    return val


def _lru_set(cache: OrderedDict, key: Any, value: Any, max_entries: int) -> Any:
    existing = cache.get(key)
    if existing is not None:
        cache.move_to_end(key)
        return existing
    cache[key] = value
    cache.move_to_end(key)
    cap = max(1, int(max_entries))
    while len(cache) > cap:
        cache.popitem(last=False)
    return value


def _transform_cache_sig(obj: Any, _depth: int = 0, _seen: set[int] | None = None) -> tuple[Any, bool]:
    """Structural cache signature for an optax transform/closure."""
    if _seen is None:
        _seen = set()
    if obj is None or type(obj) in (bool, int, float, str, bytes):
        return (type(obj).__name__, obj), False
    if _depth >= 8:
        return ("id", id(obj)), True
    oid = id(obj)
    if isinstance(obj, (tuple, list)):
        if oid in _seen:
            return ("cycle", oid), True
        _seen.add(oid)
        try:
            parts = []
            retain = False
            for item in obj:
                sub_sig, sub_ret = _transform_cache_sig(item, _depth + 1, _seen)
                parts.append(sub_sig)
                retain = retain or sub_ret
            return (type(obj).__name__, tuple(parts)), retain
        finally:
            _seen.discard(oid)
    if callable(obj) and hasattr(obj, "__code__"):
        if oid in _seen:
            return ("cycle", oid), True
        _seen.add(oid)
        try:
            self_obj = getattr(obj, "__self__", None)
            closure_parts = []
            retain = self_obj is not None
            for cell in getattr(obj, "__closure__", None) or ():
                try:
                    val = cell.cell_contents
                except ValueError:
                    closure_parts.append(("empty_cell",))
                    continue
                sub_sig, sub_ret = _transform_cache_sig(val, _depth + 1, _seen)
                closure_parts.append(sub_sig)
                retain = retain or sub_ret
            defaults_sig, def_ret = _transform_cache_sig(getattr(obj, "__defaults__", None), _depth + 1, _seen)
            kwdefaults = getattr(obj, "__kwdefaults__", None)
            if kwdefaults is not None:
                kw_items = []
                kw_ret = False
                for k, v in sorted(kwdefaults.items()):
                    vs, vr = _transform_cache_sig(v, _depth + 1, _seen)
                    kw_items.append((k, vs))
                    kw_ret = kw_ret or vr
                kw_sig: Any = tuple(kw_items)
            else:
                kw_sig, kw_ret = None, False
            if self_obj is not None:
                return (
                    ("bound_fn", obj.__code__, id(self_obj), tuple(closure_parts), defaults_sig, kw_sig),
                    True,
                )
            return ("fn", obj.__code__, tuple(closure_parts), defaults_sig, kw_sig), (retain or def_ret or kw_ret)
        finally:
            _seen.discard(oid)
    return ("id", oid), True


def parse_tpu_design_batch_size_env(env: Mapping[str, str] | None = None) -> str | int:
    """Parse ``BC2_TPU_DESIGN_BATCH_SIZE`` returning ``'auto'`` or ``1 | 2 | 4``."""
    environ = os.environ if env is None else env
    raw = str(environ.get(ENV_TPU_DESIGN_BATCH_SIZE, "")).strip().lower()
    if not raw or raw == "auto":
        return "auto"
    if raw in _FALSE_VALUES:
        return 1
    try:
        parsed = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid {ENV_TPU_DESIGN_BATCH_SIZE}={raw!r}; "
            f"expected 'auto' or one of {SUPPORTED_TPU_BATCH_SIZES}."
        ) from exc
    if parsed not in SUPPORTED_TPU_BATCH_SIZES:
        raise ValueError(
            f"Invalid {ENV_TPU_DESIGN_BATCH_SIZE}={parsed}; "
            f"expected 'auto' or one of {SUPPORTED_TPU_BATCH_SIZES}."
        )
    return parsed


def compute_per_lane_tpu_hbm_gib(
    usable_hbm_gib: float,
    batch_size: int,
    *,
    shared_weights_gib: float = DEFAULT_SHARED_WEIGHTS_GIB,
) -> float:
    """Return usable per-lane activation HBM budget after subtracting shared weights."""
    bs = int(batch_size)
    if bs <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size!r}")
    total = float(usable_hbm_gib)
    shared = max(0.0, float(shared_weights_gib))
    if not math.isfinite(total) or total <= 0.0:
        return 0.0
    if not math.isfinite(shared):
        return 0.0
    return max(0.0, (total - shared) / float(bs))


def _estimate_base_lane_hbm_gib(padded_len: int) -> float:
    n = max(1, int(padded_len))
    anchors = _BASE_LANE_HBM_ANCHORS_GIB
    if n <= anchors[0][0]:
        return anchors[0][1]
    for (n0, g0), (n1, g1) in zip(anchors, anchors[1:]):
        if n <= n1:
            frac = float(n - n0) / float(n1 - n0)
            return g0 + frac * (g1 - g0)
    n_last, g_last = anchors[-1]
    scale = float(n) / float(n_last)
    return g_last * scale * scale


def _estimate_resident_saved_hbm_gib(
    padded_len: int,
    save_mode: str,
    *,
    blocks: int = _EVOFORMER_BLOCKS,
    c: int = TRIMUL_MOSAIC_CHANNELS,
) -> float:
    mode = str(save_mode).strip().lower()
    if mode == "none" or int(padded_len) > MAX_RESIDENT_PAIR_N:
        return 0.0
    n = int(padded_len)
    n_pad = _padded_tile_n(n)
    gib = float(1024 ** 3)
    elem_bytes = 2.0  # bfloat16
    mid_bytes = float(blocks) * float(n * n * c) * elem_bytes
    cf_bytes = float(blocks) * float(c * n * n_pad) * elem_bytes
    if mode == "mid":
        return mid_bytes / gib
    if mode == "ab":
        return (mid_bytes + 4.0 * cf_bytes) / gib
    if mode == "abz":
        return (mid_bytes + 6.0 * cf_bytes) / gib
    raise ValueError(f"Unsupported resident TriMul save_mode={save_mode!r}; expected one of {RESIDENT_SAVE_MODES}")


def select_batched_resident_trimul_save_mode(
    requested_mode: str,
    *,
    padded_len: int,
    batch_size: int,
    usable_hbm_gib: float,
    shared_weights_gib: float = DEFAULT_SHARED_WEIGHTS_GIB,
) -> str:
    """Step resident TriMul save tier down when ``batch_size >= 2`` presses on HBM.

    Preserves ``abz`` whenever the per-lane HBM budget comfortably fits (e.g.
    ``v5p`` 95.73 GiB and ``v6e`` 31.24 GiB at ``B=2``), while stepping
    ``abz -> mid -> none`` (or ``ab -> mid -> none``) on tighter budgets such as
    ``v5e`` 15.75 GiB.
    """
    mode = str(requested_mode or DEFAULT_RESIDENT_SAVE_MODE).strip().lower()
    if mode not in RESIDENT_SAVE_MODES:
        raise ValueError(
            f"Unsupported resident TriMul save_mode={requested_mode!r}; expected one of {RESIDENT_SAVE_MODES}"
        )
    bs = int(batch_size)
    plen = int(padded_len)
    if bs <= 1 or mode == "none" or plen > MAX_RESIDENT_PAIR_N:
        return mode
    per_lane_gib = compute_per_lane_tpu_hbm_gib(
        usable_hbm_gib, bs, shared_weights_gib=shared_weights_gib
    )
    if per_lane_gib <= 0.0:
        return "none"
    target_gib = per_lane_gib * _HBM_RESIDENT_SAVE_SAFETY_FRAC
    base_gib = _estimate_base_lane_hbm_gib(plen)
    if mode == "abz":
        candidates = ("abz", "mid", "none")
    elif mode == "ab":
        candidates = ("ab", "mid", "none")
    else:
        candidates = ("mid", "none")
    for cand in candidates:
        est = base_gib + _estimate_resident_saved_hbm_gib(plen, cand)
        if est <= target_gib:
            return cand
    return "none"


def _resolve_hw_defaults(
    *,
    is_v5p: bool | None,
    hbm_gib: float | None,
) -> tuple[bool, float, bool]:
    """Return ``(eff_is_v5p, eff_hbm_gib, eff_is_v6e)`` cleanly on TPU and CPU."""
    from bindcraft._engine import tpu as tpu_platform

    on_tpu = tpu.is_tpu_backend()
    if is_v5p is None:
        eff_is_v5p = tpu.is_tpu_v5p() if on_tpu else False
    else:
        eff_is_v5p = bool(is_v5p)

    if hbm_gib is not None:
        eff_hbm = float(hbm_gib)
    elif on_tpu:
        live = float(tpu.effective_tpu_hbm_gib() or 0.0)
        eff_hbm = live if live > 0.0 else (DEFAULT_V5P_USABLE_HBM_GIB if eff_is_v5p else DEFAULT_V5E_USABLE_HBM_GIB)
    else:
        eff_hbm = DEFAULT_V5P_USABLE_HBM_GIB if eff_is_v5p else DEFAULT_V5E_USABLE_HBM_GIB

    if eff_is_v5p:
        eff_is_v6e = False
    elif on_tpu and hbm_gib is None:
        eff_is_v6e = bool(tpu_platform.is_v6e_or_newer())
    else:
        eff_is_v6e = eff_hbm >= _V6E_HBM_THRESHOLD_GIB
    return eff_is_v5p, eff_hbm, eff_is_v6e


def _batch_fits_hbm(padded_len: int, batch_size: int, usable_hbm_gib: float) -> bool:
    if batch_size <= 1:
        return True
    per_lane_gib = compute_per_lane_tpu_hbm_gib(usable_hbm_gib, batch_size)
    if per_lane_gib <= 0.0:
        return False
    return _estimate_base_lane_hbm_gib(padded_len) <= per_lane_gib * _HBM_BASE_SAFETY_FRAC


def _cap_to_supported(value: int) -> int:
    return max((b for b in SUPPORTED_TPU_BATCH_SIZES if b <= int(value)), default=1)


def _prng_impl_name(key: Array | None = None) -> str:
    if key is not None and isinstance(key, jax.Array):
        if jax.dtypes.issubdtype(key.dtype, jax.dtypes.prng_key):
            try:
                return str(jax.random.key_impl(key)).strip().lower()
            except Exception:
                pass
    return str(getattr(jax.config, "jax_default_prng_impl", "threefry2x32") or "threefry2x32").strip().lower()


def is_vmap_safe_prng(key: Array | None = None) -> bool:
    """Return True only for counter-based Threefry PRNG (rejects RBG/unsafe_rbg under vmap)."""
    return _prng_impl_name(key).startswith("threefry")


def resolve_tpu_design_batch_size(
    padded_len: int | None,
    *,
    remaining_trajectories: int | None,
    variable_length: bool = False,
    multi_state: bool = False,
    fast_kernels: bool = True,
    is_v5p: bool | None = None,
    hbm_gib: float | None = None,
    key: Array | None = None,
    env: Mapping[str, str] | None = None,
) -> int:
    """Resolve effective TPU multi-trajectory ``jax.vmap`` batch size (``1 | 2 | 4``)."""
    choice = parse_tpu_design_batch_size_env(env)
    if choice == 1:
        return 1
    if variable_length or multi_state or not fast_kernels:
        return 1
    if not is_vmap_safe_prng(key):
        return 1
    if padded_len is None or int(padded_len) <= 0:
        return 1
    if remaining_trajectories is not None and int(remaining_trajectories) <= 1:
        return 1

    plen = int(padded_len)
    eff_is_v5p, eff_hbm, eff_is_v6e = _resolve_hw_defaults(is_v5p=is_v5p, hbm_gib=hbm_gib)

    if isinstance(choice, int):
        width = choice
        if remaining_trajectories is not None:
            width = _cap_to_supported(min(width, max(1, int(remaining_trajectories))))
        if width > 1 and not _batch_fits_hbm(plen, width, eff_hbm):
            return 1
        return width

    if eff_is_v5p:
        width = 2 if plen <= V5P_AUTO_MAX_LEN else 1
    elif plen <= SINGLE_CORE_AUTO_MAX_LEN:
        width = 4 if eff_is_v6e else 2
    else:
        # Live empirical proof: 1-core v5e/v6e serialize grid=(B, ...) for N >= 192.
        width = 1

    if remaining_trajectories is not None:
        width = _cap_to_supported(min(width, max(1, int(remaining_trajectories))))
    while width > 1 and not _batch_fits_hbm(plen, width, eff_hbm):
        width = _cap_to_supported(width - 1)
    return width


def derive_batch_slot_keys(campaign_key: Array, trajectory_numbers: Sequence[int]) -> Array:
    """Derive exact per-trajectory PRNG keys matching serial ``fold_in(key, traj_idx)``."""
    base = _mbd._normalize_device_key(campaign_key)
    keys = [jax.random.fold_in(base, int(t_num)) for t_num in trajectory_numbers]
    return jnp.stack(keys, axis=0)


class TpuBatchedGradientDesignRunner(BatchedGradientDesignRunner):
    """Cloud TPU multi-trajectory ``jax.vmap`` design runner (``B in {1, 2, 4}``).

    Preserves ``B=1`` untouched (bypassing ``jax.vmap``) and compiles
    ``jax.jit(jax.vmap(...))`` (``vmap`` strictly BEFORE ``jit``) with a
    per-lane HBM-aware ``TpuRuntimePolicy`` context for ``B in {2, 4}``.
    Includes single-JIT fused ``K=1`` gradient steps, hoisted static-input
    equality checks, fused zero-sync batched mutation selection, and
    compile-safe stage-boundary active-slot compaction.
    """

    _metal_optimizations = False

    def __init__(
        self,
        design_model: Any,
        batch_size: int,
        *,
        model_schedule: Sequence[str] | None = None,
        optimizer_factory: Callable[[str, int, tuple[tuple[str, ...], ...]], Any] | None = None,
        split_key_per_round: bool = True,
        seed: int = 0,
        is_v5p: bool | None = None,
        hbm_gib: float | None = None,
        admitted_compact_widths: Sequence[int] = (),
    ) -> None:
        bs = int(batch_size)
        if bs not in SUPPORTED_TPU_BATCH_SIZES:
            raise ValueError(
                f"TPU batch_size must be one of {SUPPORTED_TPU_BATCH_SIZES}, got {batch_size!r}"
            )
        super().__init__(
            design_model,
            bs,
            model_schedule=model_schedule,
            optimizer_factory=optimizer_factory,
            split_key_per_round=split_key_per_round,
            seed=seed,
        )
        self.is_v5p = is_v5p
        self.hbm_gib = hbm_gib
        self._fused_step_cache: OrderedDict[tuple, tuple[Callable, Any, Any, Any]] = OrderedDict()
        self._mutate_post_cache: OrderedDict[tuple, Callable] = OrderedDict()
        self._compact_runners: dict[int, TpuBatchedGradientDesignRunner] = {}
        self._admitted_compact_widths: set[int] = {
            int(w) for w in admitted_compact_widths if int(w) in SUPPORTED_TPU_BATCH_SIZES and int(w) < bs
        }

    def admit_compact_width(self, width: int) -> None:
        """Register an already-compiled canonical width eligible for stage-boundary compaction."""
        w = int(width)
        if w in SUPPORTED_TPU_BATCH_SIZES and w < self.batch_size:
            with self._lock:
                self._admitted_compact_widths.add(w)

    def _get_compact_runner(self, target_bs: int) -> "TpuBatchedGradientDesignRunner":
        w = int(target_bs)
        if w == self.batch_size:
            return self
        if w not in SUPPORTED_TPU_BATCH_SIZES:
            raise ValueError(f"Compacted TPU batch_size must be one of {SUPPORTED_TPU_BATCH_SIZES}, got {w!r}")
        with self._lock:
            runner = self._compact_runners.get(w)
            if runner is None:
                runner = TpuBatchedGradientDesignRunner(
                    self.design_model,
                    w,
                    model_schedule=self.model_schedule,
                    optimizer_factory=self.optimizer_factory,
                    split_key_per_round=self.split_key_per_round,
                    seed=self.seed,
                    is_v5p=self.is_v5p,
                    hbm_gib=self.hbm_gib,
                )
                self._compact_runners[w] = runner
            return runner

    def _compiled_widths_for_stage(
        self,
        *,
        is_mutate: bool = False,
        mutate_models: Sequence[str] = (),
        padded_len: int = 0,
    ) -> set[int]:
        widths: set[int] = {self.batch_size}
        with self._lock:
            widths.update(self._admitted_compact_widths)
            for w, runner in self._compact_runners.items():
                if is_mutate:
                    if runner._predict_cache:
                        widths.add(w)
                elif runner._grad_cache or runner._fused_step_cache:
                    widths.add(w)
        if is_mutate and mutate_models and padded_len > 0:
            model = self.design_model
            if hasattr(model, "has_in_memory_prediction_shape"):
                try:
                    if all(
                        model.has_in_memory_prediction_shape(m, padded_len, dropout=False)
                        for m in set(mutate_models)
                    ):
                        widths.add(1)
                except Exception:
                    pass
        return widths

    def effective_hbm_gib(self) -> float:
        """Return usable TPU HBM in GiB for per-lane budgeting."""
        _eff_v5p, eff_hbm, _eff_v6e = _resolve_hw_defaults(is_v5p=self.is_v5p, hbm_gib=self.hbm_gib)
        return eff_hbm

    def effective_per_lane_hbm_gib(
        self,
        *,
        shared_weights_gib: float = DEFAULT_SHARED_WEIGHTS_GIB,
    ) -> float:
        """Return usable per-lane activation HBM budget in GiB."""
        return compute_per_lane_tpu_hbm_gib(
            self.effective_hbm_gib(), self.batch_size, shared_weights_gib=shared_weights_gib
        )

    def effective_resident_save_mode(self, padded_len: int, *, requested_mode: str | None = None) -> str:
        """Resolve per-lane resident TriMul save mode for ``padded_len`` and ``self.batch_size``."""
        base_policy = getattr(self.design_model, "tpu_runtime_policy", None)
        req = requested_mode
        if req is None:
            if base_policy is not None and hasattr(base_policy, "tpu_trimul_resident_save_mode"):
                req = base_policy.tpu_trimul_resident_save_mode
            else:
                req = DEFAULT_RESIDENT_SAVE_MODE
        return select_batched_resident_trimul_save_mode(
            req,
            padded_len=padded_len,
            batch_size=self.batch_size,
            usable_hbm_gib=self.effective_hbm_gib(),
        )

    def _batched_tpu_policy(self, padded_len: int, *, role: str = "grad"):

        base = getattr(self.design_model, "tpu_runtime_policy", None)
        if base is None and tpu.backend is None:
            return None
        if base is None:
            base = tpu.resolve_tpu_runtime_policy(
                fast_kernels=bool(getattr(self.design_model, "fast_kernels", True)),
                attention_backend=str(getattr(self.design_model, "attention_backend", "auto")),
                role=role,
            )
        eff_mode = select_batched_resident_trimul_save_mode(
            base.tpu_trimul_resident_save_mode,
            padded_len=padded_len,
            batch_size=self.batch_size,
            usable_hbm_gib=self.effective_hbm_gib(),
        )
        if self.batch_size == 1:
            return base
        return base._replace(tpu_trimul_resident_save_mode=eff_mode, role=role, design_batch_size=self.batch_size)

    def _padded_length(self, raw_total: int) -> int:
        from bindcraft.af2 import padded_prediction_length

        if raw_total <= 0 or not hasattr(self.design_model, "_effective_length_bucket_size"):
            return raw_total
        return padded_prediction_length(raw_total, self.design_model._effective_length_bucket_size(raw_total))

    def _get_vmapped_grad_fn(
        self,
        model_name: str,
        complex_shapes: tuple,
        reference_shapes: tuple,
        losses: dict,
        *,
        num_recycle: int,
        target_flexibility: float,
        large_complex_initialization: bool,
        key_dtype: Any,
        key_shape: tuple[int, ...],
    ) -> Callable:

        model = self.design_model
        raw_total = max((sum(clens) for _, _, clens in complex_shapes), default=0)
        policy = self._batched_tpu_policy(self._padded_length(raw_total), role="grad")
        save_mode = policy.tpu_trimul_resident_save_mode if policy is not None else None
        if self.batch_size == 1:
            # Keep B=1 100% untouched (no jax.vmap wrapper).
            with tpu.tpu_runtime_policy_context(policy):
                single_grad = model._compiled_sequence_gradients(
                    model_name,
                    complex_shapes,
                    reference_shapes,
                    losses,
                    attention_backend=model.attention_backend,
                    subbatch_size=_mbd._resolve_model_subbatch(model, raw_total, is_inference=False),
                    num_recycle=num_recycle,
                    target_flexibility=target_flexibility,
                    large_complex_initialization=large_complex_initialization,
                )

            def _call_b1(*args):
                with tpu.tpu_runtime_policy_context(policy):
                    val_aux, grads = single_grad(
                        args[0],
                        args[1][0],
                        jax.tree_util.tree_map(lambda x: x[0], args[2]),
                        *args[3:],
                    )
                loss_0, preds_0 = val_aux
                preds_b1 = jax.tree_util.tree_map(lambda x: x[None], preds_0)
                grads_b1 = jax.tree_util.tree_map(lambda x: x[None], grads)
                return (loss_0[None], preds_b1), grads_b1

            return _call_b1

        model_family = model.model_families[model_name]
        subbatch = _mbd._resolve_model_subbatch(model, raw_total, is_inference=False)
        param_sig = getattr(model, "_param_tree_sigs", {}).get(model_name)
        cache_key = (
            "tpu",
            model_family,
            complex_shapes,
            reference_shapes,
            model._grad_loss_signature(losses),
            self.batch_size,
            model.attention_backend,
            subbatch,
            num_recycle,
            target_flexibility,
            large_complex_initialization,
            bool(model.fast_kernels),
            save_mode,
            param_sig,
            str(key_dtype),
            key_shape,
        )
        with self._lock:
            fn = self._grad_cache.get(cache_key)
        if fn is None:
            with tpu.tpu_runtime_policy_context(policy):
                single_grad = model._compiled_sequence_gradients(
                    model_name,
                    complex_shapes,
                    reference_shapes,
                    losses,
                    attention_backend=model.attention_backend,
                    subbatch_size=subbatch,
                    num_recycle=num_recycle,
                    target_flexibility=target_flexibility,
                    large_complex_initialization=large_complex_initialization,
                )
            # Apply jax.vmap strictly BEFORE jax.jit so Mosaic kernels batch directly.
            fn = _mbd.build_vmapped_sequence_gradients_fn(single_grad)
            with self._lock:
                fn = self._grad_cache.setdefault(cache_key, fn)
        return fn

    def _get_vmapped_predict_fn(
        self,
        model_name: str,
        padded_residue_count: int,
        *,
        num_recycle: int,
        target_flexibility: float,
        large_complex_initialization: bool,
        static_no_dropout: bool,
        key_dtype: Any,
        key_shape: tuple[int, ...],
        batch_static_inputs: bool = False,
    ) -> Callable:

        model = self.design_model
        policy = self._batched_tpu_policy(padded_residue_count, role="val")
        subbatch = _mbd._resolve_model_subbatch(model, padded_residue_count, is_inference=True)
        if self.batch_size == 1:
            with tpu.tpu_runtime_policy_context(policy):
                single_pred = model._compiled_complex_prediction(
                    model_name,
                    padded_residue_count,
                    num_recycle=num_recycle,
                    target_flexibility=target_flexibility,
                    large_complex_initialization=large_complex_initialization,
                    static_no_dropout=static_no_dropout,
                    subbatch_size=subbatch,
                )

            def _call_pred_b1(*args):
                with tpu.tpu_runtime_policy_context(policy):
                    if batch_static_inputs:
                        call_args = (
                            args[0],
                            args[1][0],
                            args[2][0],
                            *(a[0] for a in args[3:11]),
                            *args[11:],
                        )
                    else:
                        call_args = (args[0], args[1][0], args[2][0], *args[3:])
                    pos_0, mask_0, met_0 = single_pred(*call_args)
                return pos_0[None], mask_0[None], jax.tree_util.tree_map(lambda x: x[None], met_0)

            return _call_pred_b1

        model_family = model.model_families[model_name]
        param_sig = getattr(model, "_param_tree_sigs", {}).get(model_name)
        cache_key = (
            "tpu",
            model_family,
            padded_residue_count,
            self.batch_size,
            subbatch,
            num_recycle,
            target_flexibility,
            large_complex_initialization,
            static_no_dropout,
            bool(model.fast_kernels),
            bool(getattr(model, "is_validation", False)),
            param_sig,
            str(key_dtype),
            key_shape,
            bool(batch_static_inputs),
        )
        with self._lock:
            fn = self._predict_cache.get(cache_key)
        if fn is None:
            with tpu.tpu_runtime_policy_context(policy):
                single_pred = model._compiled_complex_prediction(
                    model_name,
                    padded_residue_count,
                    num_recycle=num_recycle,
                    target_flexibility=target_flexibility,
                    large_complex_initialization=large_complex_initialization,
                    static_no_dropout=static_no_dropout,
                    subbatch_size=subbatch,
                )
            fn = _mbd.build_vmapped_predict_fn(single_pred, batch_static_inputs=batch_static_inputs)
            with self._lock:
                fn = self._predict_cache.setdefault(cache_key, fn)
        return fn

    def _get_fused_step_entry(
        self,
        *,
        model_name: str,
        complex_shapes: tuple,
        reference_shapes: tuple,
        renamed_losses: dict[str, DesignLoss],
        state_source_names: dict[str, str],
        metric_source_names: dict[str, str],
        chain_names: dict[str, str],
        orig_lengths: dict[str, int],
        padded_lengths: dict[str, int],
        designed_src_names: tuple[str, ...],
        designed_chain_lengths: tuple[int, ...],
        designed_seq_dtypes: tuple[Any, ...],
        multi_chain_binders: tuple[tuple[str, ...], ...],
        sequence_optimizer: SequenceOptimizer,
        batched_opt: BatchedSequenceOptimizer | None,
        num_recycle: int,
        target_flexibility: float,
        large_complex_initialization: bool,
        save_mode: str,
        key_dtype: Any,
        key_shape: tuple[int, ...],
        extract_scalars: bool,
        return_pred_arrays: bool,
        dropout_dtype: Any,
        scalar_avals_sig: tuple,
    ) -> tuple[Callable, tuple, Any]:
        """Single-JIT fused (key_split + vmap_grad + vmap_opt + pad + best) TPU K=1 step."""
        model = self.design_model
        model_family = model.model_families[model_name]
        raw_total = max((sum(clens) for _, _, clens in complex_shapes), default=0)
        subbatch = _mbd._resolve_model_subbatch(model, raw_total, is_inference=False)
        param_sig = getattr(model, "_param_tree_sigs", {}).get(model_name)
        has_opt = batched_opt is not None
        opt_ref = None
        combine_ref = None
        if has_opt:
            tx = sequence_optimizer.gradient_transform
            combine_fn = getattr(sequence_optimizer, "combine_state_gradients", _sum_state_gradients)
            default_sgd_lr = getattr(sequence_optimizer, "_default_sgd_lr", None)
            default_sgd_tx = getattr(sequence_optimizer, "_default_sgd_transform", None)
            if (
                default_sgd_lr is not None
                and default_sgd_tx is not None
                and tx is default_sgd_tx
                and combine_fn is _sum_state_gradients
            ):
                opt_cache_key: tuple = ("sgd", default_sgd_lr)
            else:
                tx_sig, tx_retain = _transform_cache_sig(tx)
                if tx_retain:
                    opt_ref = tx
                if combine_fn is _sum_state_gradients:
                    combine_sig: tuple = ("sum",)
                else:
                    combine_ref = combine_fn
                    combine_sig = ("custom_combine", id(combine_fn))
                opt_cache_key = ("tx", tx_sig, combine_sig)
        else:
            opt_cache_key = ("none",)
        cache_key = (
            "tpu",
            model_family,
            complex_shapes,
            reference_shapes,
            model._grad_loss_signature(renamed_losses),
            tuple(sorted(state_source_names.items())),
            tuple(sorted(metric_source_names.items())),
            self.batch_size,
            model.attention_backend,
            subbatch,
            num_recycle,
            target_flexibility,
            large_complex_initialization,
            bool(model.fast_kernels),
            save_mode,
            param_sig,
            str(key_dtype),
            key_shape,
            bool(self.split_key_per_round),
            designed_src_names,
            designed_chain_lengths,
            tuple(str(d) for d in designed_seq_dtypes),
            tuple(sorted(padded_lengths.items())),
            tuple(sorted(orig_lengths.items())),
            tuple(sorted(chain_names.items())),
            multi_chain_binders,
            has_opt,
            opt_cache_key,
            bool(extract_scalars),
            bool(return_pred_arrays),
            str(dropout_dtype),
            scalar_avals_sig,
        )
        with self._lock:
            entry = _lru_get(self._fused_step_cache, cache_key)
            if entry is not None:
                return entry[0], cache_key, entry[1]

        vmapped_grad = self._get_vmapped_grad_fn(
            model_name,
            complex_shapes,
            reference_shapes,
            renamed_losses,
            num_recycle=num_recycle,
            target_flexibility=target_flexibility,
            large_complex_initialization=large_complex_initialization,
            key_dtype=key_dtype,
            key_shape=key_shape,
        )
        # Strip outer jax.jit so key_split, vmap(grad), vmap(opt), pad, and best fuse into one XLA exec.
        inner_grad = _unwrap_jit(vmapped_grad)
        opt_vmap_fn = _unwrap_jit(batched_opt._get_step_fn()) if batched_opt is not None else None
        bs = self.batch_size
        split_key_per_round = self.split_key_per_round
        needed_grad_srcs = tuple(
            sorted(set(designed_src_names).union(*multi_chain_binders))
            if multi_chain_binders
            else designed_src_names
        )
        chain_names_map = dict(chain_names)
        orig_lengths_map = dict(orig_lengths)
        padded_lengths_map = dict(padded_lengths)
        state_src_map = dict(state_source_names)
        metric_src_map = dict(metric_source_names)
        inf_init = jnp.full((bs,), jnp.inf, dtype=jnp.float32)

        def _fused_step(
            params,
            slot_keys,
            padded_seqs_b,
            unpadded_designed_b,
            batched_opt_state,
            design_masks,
            state_templates,
            reference_templates,
            weights,
            frozen_interfaces,
            best_losses_b,
            best_seqs_b,
            best_preds_b,
            has_finite_b,
            stage_skip_counts_b,
            active_arr,
            dropout_arr,
            softmax_w_arr,
            one_hot_w_arr,
            temp_arr,
            logit_scale_arr,
            init_best_arr,
        ):
            if split_key_per_round:
                round_keys, next_slot_keys = jax.vmap(lambda k: tuple(jax.random.split(k, 2)))(slot_keys)
            else:
                round_keys, next_slot_keys = slot_keys, slot_keys

            (losses_b, pred_arrays_b), shared_grads_b = inner_grad(
                params,
                round_keys,
                padded_seqs_b,
                state_templates,
                reference_templates,
                weights,
                frozen_interfaces,
                dropout_arr,
                softmax_w_arr,
                one_hot_w_arr,
                temp_arr,
                logit_scale_arr,
            )
            losses_f32_b = losses_b.astype(jnp.float32)
            pre_step_seqs_b = unpadded_designed_b

            if opt_vmap_fn is not None:
                unpadded_grads_b = {
                    src: shared_grads_b[chain_names_map[src]][:, : orig_lengths_map[src]]
                    for src in needed_grad_srcs
                    if chain_names_map[src] in shared_grads_b
                }
                updated_unpadded_b, next_opt_state, slot_valid_b, _grad_finite_b = opt_vmap_fn(
                    unpadded_designed_b,
                    unpadded_grads_b,
                    design_masks,
                    batched_opt_state,
                    losses_f32_b,
                    active_arr,
                    jnp.asarray(softmax_w_arr, dtype=jnp.float32),
                    jnp.asarray(temp_arr, dtype=jnp.float32),
                )
                next_skip_counts_b = stage_skip_counts_b + (active_arr & ~slot_valid_b).astype(jnp.int32)
                next_padded_seqs_b = dict(padded_seqs_b)
                for src in designed_src_names:
                    canon = chain_names_map[src]
                    pad_amt = padded_lengths_map[canon] - orig_lengths_map[src]
                    next_padded_seqs_b[canon] = (
                        jnp.pad(updated_unpadded_b[src], ((0, 0), (0, pad_amt), (0, 0)))
                        if pad_amt > 0
                        else updated_unpadded_b[src]
                    )
            else:
                slot_valid_b = active_arr & jnp.isfinite(losses_f32_b)
                updated_unpadded_b = unpadded_designed_b
                next_opt_state = batched_opt_state
                next_skip_counts_b = stage_skip_counts_b
                next_padded_seqs_b = padded_seqs_b

            is_better = slot_valid_b & (losses_f32_b < best_losses_b)
            sel_mask = init_best_arr | is_better
            next_best_losses_b = jnp.where(
                init_best_arr,
                jnp.where(slot_valid_b, losses_f32_b, inf_init),
                jnp.where(is_better, losses_f32_b, best_losses_b),
            )
            next_best_seqs_b = _where_batch_tree(sel_mask, pre_step_seqs_b, best_seqs_b)
            next_best_preds_b = _where_batch_tree(sel_mask, pred_arrays_b, best_preds_b)
            next_has_finite_b = jnp.where(init_best_arr, slot_valid_b, has_finite_b | slot_valid_b)

            if extract_scalars:
                scalar_metrics_per_slot: list[dict[str, Array]] | None = [{} for _ in range(bs)]
                for canonical_state, _canonical_chains, _chain_lengths in complex_shapes:
                    s_name = state_src_map[canonical_state]
                    _pos_b, _mask_b, metrics_b = pred_arrays_b[canonical_state]
                    for raw_key, val_b in metrics_b.items():
                        if getattr(val_b, "ndim", 0) == 1:
                            mname = metric_src_map.get(raw_key, raw_key)
                            full_name = f"{s_name}.{mname}"
                            for t in range(bs):
                                scalar_metrics_per_slot[t][full_name] = val_b[t]
            else:
                scalar_metrics_per_slot = None
            iptm_vec_b = _extract_state_iptm_vec(pred_arrays_b)
            return (
                next_slot_keys,
                next_padded_seqs_b,
                updated_unpadded_b,
                next_opt_state,
                next_best_losses_b,
                next_best_seqs_b,
                next_best_preds_b,
                next_has_finite_b,
                next_skip_counts_b,
                losses_f32_b,
                iptm_vec_b,
                scalar_metrics_per_slot,
                pred_arrays_b if return_pred_arrays else None,
            )

        fused_jit = jax.jit(_fused_step)
        with self._lock:
            existing = _lru_get(self._fused_step_cache, cache_key)
            if existing is not None:
                return existing[0], cache_key, existing[1]
            self._fused_step_cache[cache_key] = (fused_jit, None, opt_ref, combine_ref)
            while len(self._fused_step_cache) > _MAX_FUSED_STEP_CACHE:
                self._fused_step_cache.popitem(last=False)
        return fused_jit, cache_key, None

    def _get_mutate_post_fn(
        self,
        *,
        state_name: str,
        chain_names: tuple[str, ...],
        chain_lengths: tuple[int, ...],
        true_lengths: tuple[int, ...],
        residue_count: int,
        binder_chain_idx: int,
        losses_ref: dict[str, DesignLoss],
        active_loss_names: tuple[str, ...],
        iface_mask_names: tuple[str, ...],
        metric_names: tuple[str, ...],
        leaf_dtypes: tuple[str, ...],
        fast_kernels: bool,
        do_propose: bool,
        extract_scalars: bool,
        seq_dtype: Any,
        aa_count: int,
    ) -> Callable:
        """Cached ``jit(vmap(...))`` batched mutate loss + greedy select + propose kernel."""
        loss_sig = tuple(
            (name, losses_ref[name].function, losses_ref[name].required_states, losses_ref[name].interface_mask is not None)
            for name in active_loss_names
        )
        cache_key = (
            "tpu",
            state_name,
            chain_names,
            chain_lengths,
            true_lengths,
            int(residue_count),
            int(binder_chain_idx),
            loss_sig,
            metric_names,
            leaf_dtypes,
            bool(fast_kernels),
            bool(do_propose),
            bool(extract_scalars),
            str(seq_dtype),
            int(aa_count),
        )
        with self._lock:
            fn = _lru_get(self._mutate_post_cache, cache_key)
        if fn is not None:
            return fn

        from bindcraft.af2 import align_prediction_to_target_template, real_residue_positions, trim_padded_metrics, trim_prediction_padding

        static_entries = tuple((name, losses_ref[name].function, losses_ref[name].required_states) for name in active_loss_names)
        binder_name = chain_names[binder_chain_idx]
        binder_len = int(true_lengths[binder_chain_idx])
        binder_real_offset = sum(true_lengths[:binder_chain_idx])
        binder_padded_offset = sum(chain_lengths[:binder_chain_idx])
        total_real_len = sum(true_lengths)
        needs_trim = chain_lengths != true_lengths
        real_pos = real_residue_positions(chain_lengths, true_lengths) if needs_trim else None
        has_iface_split = (
            "iptm_per_residue" in metric_names
            and any(is_binder_chain(n) for n in chain_names)
            and any(not is_binder_chain(n) for n in chain_names)
        )
        has_plddt = "plddt" in metric_names
        scalar_metric_names = tuple(k for k in metric_names if k != "distogram")

        def _single_slot_post(
            seqs_t,
            atoms_pad_t,
            atom_mask_pad_t,
            flags_pad_t,
            res_idx_pad_t,
            pos_pad_t,
            mask_pad_t,
            metrics_pad_t,
            best_loss_t,
            best_seq_t,
            prev_plddt_t,
            prev_iface_w_t,
            mut_key_t,
            omitted_mask_t,
            active_t,
            init_best_t,
            weights_arr,
            iface_masks_arr,
        ):
            seq_rc = seqs_t[:residue_count]
            atoms_rc = atoms_pad_t[:residue_count]
            atom_mask_rc = atom_mask_pad_t[:residue_count]
            flags_rc = flags_pad_t[:residue_count]
            res_idx_rc = res_idx_pad_t[:residue_count]
            pos_rc = pos_pad_t[:residue_count]
            mask_rc = mask_pad_t[:residue_count]
            metrics_t = {k: trim_prediction_padding(v, residue_count) for k, v in metrics_pad_t.items()}
            if not fast_kernels:
                pos_rc = align_prediction_to_target_template(pos_rc, mask_rc, atoms_rc, atom_mask_rc, flags_rc)
            cand_chain_arrays = split_residue_arrays_by_chain(
                chain_names,
                chain_lengths,
                sequence=seq_rc,
                atoms=atoms_rc,
                atom_mask=atom_mask_rc,
                flags=flags_rc,
                residue_index=res_idx_rc,
            )
            pred_chain_arrays = split_residue_arrays_by_chain(
                chain_names, chain_lengths, atoms=pos_rc, atom_mask=mask_rc
            )
            cand_complex = {
                n: Protein(**{f: v[:tl] for f, v in cand_chain_arrays[n].items()})
                for n, tl in zip(chain_names, true_lengths)
            }
            pred_complex = {
                n: cand_complex[n].replace(**{f: v[:tl] for f, v in pred_chain_arrays[n].items()})
                for n, tl in zip(chain_names, true_lengths)
            }
            if needs_trim:
                metrics_t = trim_padded_metrics(metrics_t, real_pos)
            traced_states = {state_name: cand_complex}
            traced_preds = {state_name: StructurePrediction(protein_complex=pred_complex, metrics=metrics_t)}
            if static_entries:
                m_map = dict(zip(iface_mask_names, iface_masks_arr))
                traced_losses = {
                    name: DesignLoss(func, w_val, req_states, m_map.get(name))
                    for (name, func, req_states), w_val in zip(static_entries, weights_arr)
                }
                raw_loss_t = weighted_design_loss(traced_losses, traced_states, traced_preds)
                loss_t = jnp.asarray(raw_loss_t, dtype=jnp.result_type(raw_loss_t, best_loss_t.dtype))
            else:
                loss_t = jnp.asarray(0.0, dtype=best_loss_t.dtype)

            cand_binder_seq_t = cand_complex[binder_name].sequence
            is_better = active_t & (init_best_t | (loss_t < best_loss_t))
            next_best_loss_t = jnp.where(is_better, loss_t, best_loss_t)
            next_best_seq_t = jnp.where(is_better, cand_binder_seq_t, best_seq_t)

            if has_plddt:
                new_plddt_t = jnp.where(active_t, metrics_t["plddt"], prev_plddt_t)
            else:
                new_plddt_t = prev_plddt_t

            if has_iface_split:
                imask = pseudo_beta_interface_mask(pred_complex, INTERFACE_CUTOFF)
                iconf = jnp.where(imask, 1.0 - metrics_t["iptm_per_residue"], 0.0)
                imean = iconf.sum() / jnp.maximum(imask.sum(), 1.0)
                raw_iface_w = jnp.where(imask & (imean > 0), iconf / jnp.maximum(imean, 1e-08), 1.0)
                new_iface_w_t = jnp.where(active_t, raw_iface_w, prev_iface_w_t)
            else:
                new_iface_w_t = jnp.where(active_t, jnp.ones((total_real_len,), dtype=jnp.float32), prev_iface_w_t)

            if do_propose:
                flags_real_t = jnp.concatenate([cand_complex[n].flags for n in chain_names], axis=0)
                designed_mask = has_residue_flag(flags_real_t, ResidueFlags.DESIGN)
                probs = jnp.where(designed_mask, (1.0 - new_plddt_t) * new_iface_w_t, 0.0)
                probs = probs / (probs.sum() + 1e-08)
                prop_key, res_key, aa_key = jax.random.split(mut_key_t, 3)
                mut_res_idx = jax.random.choice(res_key, total_real_len, p=probs)
                chain_mut_idx = mut_res_idx - binder_real_offset
                cur_aa = jnp.argmax(next_best_seq_t[chain_mut_idx])
                exclude_cur = jax.nn.one_hot(cur_aa, aa_count) * -100000000.0
                mut_probs = jax.nn.softmax(
                    jnp.where(omitted_mask_t, OMITTED_AMINO_ACID_LOGIT, next_best_seq_t[chain_mut_idx] + exclude_cur)
                )
                mut_aa = jax.random.choice(aa_key, aa_count, p=mut_probs)
                mut_oh = jax.nn.one_hot(mut_aa, aa_count).astype(seq_dtype)
                prop_seq_t = next_best_seq_t.at[chain_mut_idx].set(mut_oh)
                next_mut_key_t = jnp.where(active_t, prop_key, mut_key_t)
                next_cand_seq_t = jnp.where(active_t, prop_seq_t, cand_binder_seq_t)
                next_seqs_t = seqs_t.at[binder_padded_offset : binder_padded_offset + binder_len].set(next_cand_seq_t)
            else:
                next_mut_key_t = mut_key_t
                next_seqs_t = seqs_t

            if extract_scalars:
                scalars_t = {
                    f"{state_name}.{mk}": metrics_t[mk]
                    for mk in scalar_metric_names
                    if getattr(metrics_t[mk], "ndim", 0) == 0
                }
            else:
                scalars_t = {}

            return next_seqs_t, next_best_loss_t, next_best_seq_t, new_plddt_t, new_iface_w_t, next_mut_key_t, scalars_t

        in_axes = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, None, None, None)
        compiled_fn = jax.jit(jax.vmap(_single_slot_post, in_axes=in_axes))
        with self._lock:
            compiled_fn = _lru_set(self._mutate_post_cache, cache_key, compiled_fn, _MAX_MUTATE_POST_CACHE)
        return compiled_fn

    def run_gradient_stage(
        self,
        stage_name: str,
        slot_states_list: list,
        slot_keys: Array,
        losses_ref: dict,
        multi_chain_binders: tuple[tuple[str, ...], ...],
        sequence_optimizer: Any,
        stage_models: Sequence[str],
        *,
        active_mask: list[bool],
        dropout: bool,
        recorders: Sequence[Any] | None = None,
        early_exit_plans: Sequence[Any] | None = None,
        early_exit_outcomes: list[dict | None] | None = None,
        shadow_checkpoints_list: list[dict[int, float | None]] | None = None,
        nonfinite_skips: list[int] | None = None,
        step_hook: Callable[[int, str, dict[str, Array], Array], None] | None = None,
    ):
        from bindcraft.af import accel

        max_raw_len = (
            max((sum(len(p) for p in comp.values()) for comp in slot_states_list[0].values()), default=0)
            if slot_states_list
            else 0
        )
        plen = self._padded_length(max_raw_len)
        policy = self._batched_tpu_policy(plen, role="grad")
        save_mode = policy.tpu_trimul_resident_save_mode if policy is not None else None
        bs = self.batch_size
        iterations = len(stage_models)
        if iterations == 0 or not any(active_mask):
            return list(slot_states_list), [None] * bs, slot_keys, list(active_mask), [None] * bs
        if bs == 1 or not tpu_batched_fused_step_enabled():
            with tpu.tpu_runtime_policy_context(policy):
                return super().run_gradient_stage(
                    stage_name,
                    slot_states_list,
                    slot_keys,
                    losses_ref,
                    multi_chain_binders,
                    sequence_optimizer,
                    stage_models,
                    active_mask=active_mask,
                    dropout=dropout,
                    recorders=recorders,
                    early_exit_plans=early_exit_plans,
                    early_exit_outcomes=early_exit_outcomes,
                    shadow_checkpoints_list=shadow_checkpoints_list,
                    nonfinite_skips=nonfinite_skips,
                    step_hook=step_hook,
                )

        model = self.design_model
        with tpu.tpu_runtime_policy_context(policy), accel.fast_kernels_context(bool(model.fast_kernels)):
            ref_states = slot_states_list[0]
            _, orig_shared_0 = collect_shared_chains(ref_states)
            bucket_size = model._effective_length_bucket_size(max_raw_len)
            state_names, chain_names, complex_shapes, shared_chain_names, shared_chains_0, _seqs_0, state_templates = (
                model._pack_gradient_inputs(ref_states, bucket_size)
            )
            metric_source_names = {renamed_loss_name(name, state_names): name for name in losses_ref}
            renamed_losses = renamed_state_losses(losses_ref, state_names)
            state_source_names = {canonical: name for name, canonical in state_names.items()}
            chain_source_names = {canonical: name for name, canonical in chain_names.items()}
            weights = {name: jnp.asarray(entry.weight, dtype=jnp.float32) for name, entry in renamed_losses.items()}
            frozen_interfaces = frozen_interface_arguments(renamed_losses, shared_chains_0)
            reference_templates: dict[str, dict[str, Array]] = {}
            reference_shapes: tuple = ()

            orig_lengths = {src: len(orig_shared_0[src]) for src in orig_shared_0}
            padded_lengths = {canon: len(shared_chains_0[canon]) for canon in shared_chain_names}
            designed_src_names = tuple(
                src
                for src in sorted(orig_shared_0)
                if bool(has_residue_flag(orig_shared_0[src].flags, ResidueFlags.DESIGN).any())
            )
            designed_chain_lengths = tuple(orig_lengths[src] for src in designed_src_names)
            designed_seq_dtypes = tuple(orig_shared_0[src].sequence.dtype for src in designed_src_names)
            design_masks = {
                src: has_residue_flag(orig_shared_0[src].flags, ResidueFlags.DESIGN)
                for src in designed_src_names
            }

            batched_opt: BatchedSequenceOptimizer | None = None
            batched_opt_state: Any = None
            if designed_src_names:
                batched_opt = BatchedSequenceOptimizer(
                    sequence_optimizer.gradient_transform,
                    designed_src_names,
                    designed_chain_lengths,
                    designed_seq_dtypes,
                    multi_chain_binders=multi_chain_binders,
                    combine_state_gradients=getattr(sequence_optimizer, "combine_state_gradients", None),
                )
                unpadded_designed_b = {
                    src: jnp.stack([collect_shared_chains(st)[1][src].sequence for st in slot_states_list], axis=0)
                    for src in designed_src_names
                }
                batched_opt_state = batched_opt.init_state(unpadded_designed_b)
            else:
                unpadded_designed_b = {}

            padded_seqs_b: dict[str, Array] = {}
            for canon in shared_chain_names:
                src = chain_source_names[canon]
                padded_seqs_b[canon] = jnp.stack(
                    [
                        _pad_chain_sequence(collect_shared_chains(st)[1][src].sequence, padded_lengths[canon])
                        for st in slot_states_list
                    ],
                    axis=0,
                )

            with model._state_lock:
                num_recycle = model.num_recycle
                target_flexibility = model.target_flexibility
                large_complex_initialization = model.large_complex_initialization

            cur_active = list(active_mask)
            active_arr = jnp.asarray(cur_active, dtype=bool)
            dropout_arr = jnp.asarray(dropout)
            best_losses_b = jnp.full((bs,), jnp.inf, dtype=jnp.float32)
            best_seqs_b: dict[str, Array] | None = None
            best_preds_b: dict[str, tuple[Array, Array, dict]] | None = None
            has_finite_b = jnp.zeros((bs,), dtype=bool)
            stage_skip_counts_b = jnp.zeros((bs,), dtype=jnp.int32)
            fail_reasons: list[str | None] = [None] * bs

            ee_cp_idx = [0] * bs
            ee_running_max: list[float | None] = [None] * bs
            ee_incomplete = [False] * bs
            ee_pending_refs: list[tuple[int, Array]] = []
            max_ee_step = 0
            if stage_name == "screen" and early_exit_plans is not None:
                for t in range(bs):
                    plan = early_exit_plans[t] if t < len(early_exit_plans) else None
                    if plan is not None and plan.active_policy is not None:
                        for cp_step, _thr in plan.active_policy.screen_checkpoints:
                            max_ee_step = max(max_ee_step, cp_step)
            shadow_pending_refs: list[tuple[int, Array]] = []
            max_shadow_step = 0
            if stage_name == "screen" and early_exit_plans is not None and shadow_checkpoints_list is not None:
                for t in range(bs):
                    plan = early_exit_plans[t] if t < len(early_exit_plans) else None
                    if plan is not None and plan.effective_mode == "shadow":
                        steps = plan.shadow_checkpoint_steps()
                        if steps:
                            max_shadow_step = max(max_shadow_step, max(steps))

            has_async_recorder = False
            has_full_recorder = False
            if recorders is not None:
                fast_on = accel.fast_kernels_enabled()
                for t in range(bs):
                    rec = recorders[t] if t < len(recorders) else None
                    if rec is None or not cur_active[t]:
                        continue
                    if getattr(rec, "is_async_scalar_only", False) and fast_on:
                        has_async_recorder = True
                    else:
                        has_full_recorder = True
            opt_state_arg = batched_opt_state if batched_opt is not None else ()
            design_masks_arg = design_masks if batched_opt is not None else ()

            for step_idx, round_model in enumerate(stage_models):
                if not any(cur_active):
                    break
                update_num = step_idx + 1
                softmax_w, one_hot_w, temperature, logit_scale = sequence_optimizer.sequence_parameters()
                sw_arr = jnp.asarray(softmax_w)
                oh_arr = jnp.asarray(one_hot_w)
                temp_arr = jnp.asarray(temperature)
                ls_arr = jnp.asarray(logit_scale)
                params = model.model_parameters[round_model]
                pre_step_seqs_b = unpadded_designed_b
                scalar_avals_sig = (
                    bool(getattr(sw_arr.aval, "weak_type", False)),
                    str(sw_arr.dtype),
                    bool(getattr(oh_arr.aval, "weak_type", False)),
                    str(oh_arr.dtype),
                    bool(getattr(temp_arr.aval, "weak_type", False)),
                    str(temp_arr.dtype),
                    bool(getattr(ls_arr.aval, "weak_type", False)),
                    str(ls_arr.dtype),
                )
                fused_step_fn, fused_cache_key, pred_struct = self._get_fused_step_entry(
                    model_name=round_model,
                    complex_shapes=complex_shapes,
                    reference_shapes=reference_shapes,
                    renamed_losses=renamed_losses,
                    state_source_names=state_source_names,
                    metric_source_names=metric_source_names,
                    chain_names=chain_names,
                    orig_lengths=orig_lengths,
                    padded_lengths=padded_lengths,
                    designed_src_names=designed_src_names,
                    designed_chain_lengths=designed_chain_lengths,
                    designed_seq_dtypes=designed_seq_dtypes,
                    multi_chain_binders=multi_chain_binders,
                    sequence_optimizer=sequence_optimizer,
                    batched_opt=batched_opt,
                    num_recycle=num_recycle,
                    target_flexibility=target_flexibility,
                    large_complex_initialization=large_complex_initialization,
                    save_mode=save_mode,
                    key_dtype=slot_keys.dtype,
                    key_shape=tuple(slot_keys.shape[1:]),
                    extract_scalars=has_async_recorder,
                    return_pred_arrays=has_full_recorder,
                    dropout_dtype=dropout_arr.dtype,
                    scalar_avals_sig=scalar_avals_sig,
                )
                init_best = best_preds_b is None
                if init_best:
                    best_seqs_arg = pre_step_seqs_b
                    if pred_struct is None:
                        vmapped_grad = self._get_vmapped_grad_fn(
                            round_model,
                            complex_shapes,
                            reference_shapes,
                            renamed_losses,
                            num_recycle=num_recycle,
                            target_flexibility=target_flexibility,
                            large_complex_initialization=large_complex_initialization,
                            key_dtype=slot_keys.dtype,
                            key_shape=tuple(slot_keys.shape[1:]),
                        )
                        (_l_struct, pred_struct), _g_struct = jax.eval_shape(
                            vmapped_grad,
                            params,
                            slot_keys,
                            padded_seqs_b,
                            state_templates,
                            reference_templates,
                            weights,
                            frozen_interfaces,
                            dropout_arr,
                            sw_arr,
                            oh_arr,
                            temp_arr,
                            ls_arr,
                        )
                        with self._lock:
                            cached_e = self._fused_step_cache.get(fused_cache_key)
                            if cached_e is not None:
                                self._fused_step_cache[fused_cache_key] = (
                                    cached_e[0],
                                    pred_struct,
                                    cached_e[2],
                                    cached_e[3],
                                )
                    best_preds_arg = jax.tree_util.tree_map(
                        lambda a: jnp.zeros(a.shape, a.dtype), pred_struct
                    )
                else:
                    best_seqs_arg = best_seqs_b
                    best_preds_arg = best_preds_b

                (
                    slot_keys,
                    padded_seqs_b,
                    unpadded_designed_b,
                    opt_state_arg,
                    best_losses_b,
                    best_seqs_b,
                    best_preds_b,
                    has_finite_b,
                    stage_skip_counts_b,
                    losses_f32_b,
                    iptm_vec,
                    scalar_metrics_per_slot,
                    pred_arrays_b,
                ) = fused_step_fn(
                    params,
                    slot_keys,
                    padded_seqs_b,
                    unpadded_designed_b,
                    opt_state_arg,
                    design_masks_arg,
                    state_templates,
                    reference_templates,
                    weights,
                    frozen_interfaces,
                    best_losses_b,
                    best_seqs_arg,
                    best_preds_arg,
                    has_finite_b,
                    stage_skip_counts_b,
                    active_arr,
                    dropout_arr,
                    sw_arr,
                    oh_arr,
                    temp_arr,
                    ls_arr,
                    jnp.asarray(init_best),
                )
                if batched_opt is not None:
                    batched_opt_state = opt_state_arg
                if step_hook is not None:
                    step_hook(step_idx, round_model, pre_step_seqs_b, losses_f32_b)
                if hasattr(sequence_optimizer, "sequence_update_count"):
                    sequence_optimizer.sequence_update_count += 1

                if recorders is not None:
                    for t in range(bs):
                        rec = recorders[t] if t < len(recorders) else None
                        if rec is None or not cur_active[t]:
                            continue
                        if getattr(rec, "is_async_scalar_only", False) and accel.fast_kernels_enabled():
                            scalars = (
                                scalar_metrics_per_slot[t]
                                if scalar_metrics_per_slot is not None
                                else _slice_scalar_metrics_for_recorder(
                                    complex_shapes, state_source_names, metric_source_names, pred_arrays_b, t
                                )
                            )
                            rec._pending_metric_rows.append((rec.design_stage, update_num, scalars))
                        else:
                            slot_states_t = slot_states_list[t]
                            if pre_step_seqs_b:
                                _cn, sh = collect_shared_chains(slot_states_t)
                                slot_states_t = update_shared_sequences(
                                    slot_states_t,
                                    {n: sh[n].replace(sequence=pre_step_seqs_b[n][t]) for n in designed_src_names},
                                )
                            preds_t = _slice_prediction_arrays(
                                slot_states_t,
                                complex_shapes,
                                state_source_names,
                                chain_source_names,
                                metric_source_names,
                                pred_arrays_b,
                                t,
                                fast_kernels=bool(model.fast_kernels),
                            )
                            rec(update_num, preds_t)

                if max_ee_step or max_shadow_step:
                    if max_ee_step and update_num <= max_ee_step and iptm_vec is not None:
                        ee_pending_refs.append((update_num, iptm_vec))
                    if max_shadow_step and update_num <= max_shadow_step and iptm_vec is not None:
                        shadow_pending_refs.append((update_num, iptm_vec))
                    due_slots = []
                    if early_exit_plans is not None:
                        for t in range(bs):
                            if not cur_active[t]:
                                continue
                            plan = early_exit_plans[t]
                            if plan is None or plan.active_policy is None:
                                continue
                            cps = plan.active_policy.screen_checkpoints
                            if ee_cp_idx[t] < len(cps) and update_num >= cps[ee_cp_idx[t]][0]:
                                due_slots.append(t)
                    if due_slots and ee_pending_refs:
                        host_vecs = jax.device_get([ref for _, ref in ee_pending_refs])
                        ee_pending_refs.clear()
                        for vec in host_vecs:
                            arr = np.asarray(vec, dtype=np.float64)
                            for t in range(bs):
                                if not cur_active[t]:
                                    continue
                                val = float(arr[t])
                                if not math.isfinite(val):
                                    ee_incomplete[t] = True
                                elif ee_running_max[t] is None or val > ee_running_max[t]:
                                    ee_running_max[t] = val
                        for t in due_slots:
                            cps = early_exit_plans[t].active_policy.screen_checkpoints
                            while ee_cp_idx[t] < len(cps) and update_num >= cps[ee_cp_idx[t]][0]:
                                cp_step, cp_thr = cps[ee_cp_idx[t]]
                                ee_cp_idx[t] += 1
                                if ee_incomplete[t] or ee_running_max[t] is None:
                                    continue
                                if ee_running_max[t] < cp_thr:
                                    cur_active[t] = False
                                    reason = f"early_exit(screen@{cp_step} max_iptm={ee_running_max[t]:.3f}<{cp_thr:g})"
                                    fail_reasons[t] = reason
                                    if early_exit_outcomes is not None:
                                        early_exit_outcomes[t] = {
                                            "triggered": True,
                                            "stage": "screen",
                                            "gate": f"screen@{cp_step}",
                                            "update": update_num,
                                            "checkpoint": cp_step,
                                            "max_iptm": ee_running_max[t],
                                            "value": ee_running_max[t],
                                            "threshold": cp_thr,
                                            "reason": reason,
                                        }
                        active_arr = jnp.asarray(cur_active, dtype=bool)

            if shadow_pending_refs and early_exit_plans is not None and shadow_checkpoints_list is not None:
                host_vecs = jax.device_get([ref for _, ref in shadow_pending_refs])
                seen_by_step: dict[int, np.ndarray] = {
                    upd_num: np.asarray(vec, dtype=np.float64)
                    for (upd_num, _), vec in zip(shadow_pending_refs, host_vecs)
                }
                for t in range(bs):
                    plan = early_exit_plans[t] if t < len(early_exit_plans) else None
                    if plan is None or plan.effective_mode != "shadow":
                        continue
                    for cp_step in plan.shadow_checkpoint_steps():
                        vals = []
                        ok = True
                        for s in range(1, cp_step + 1):
                            vec = seen_by_step.get(s)
                            if vec is None:
                                ok = False
                                break
                            v = float(vec[t])
                            if not math.isfinite(v):
                                ok = False
                                break
                            vals.append(v)
                        shadow_checkpoints_list[t][cp_step] = max(vals) if (ok and vals) else None

            if nonfinite_skips is not None:
                has_finite_raw, skip_counts_raw = jax.device_get((has_finite_b, stage_skip_counts_b))
                has_finite_host = np.asarray(has_finite_raw)
                skip_counts_host = np.asarray(skip_counts_raw)
                for t in range(bs):
                    if active_mask[t]:
                        nonfinite_skips[t] += int(skip_counts_host[t])
            else:
                has_finite_host = np.asarray(jax.device_get(has_finite_b))
            winning_states = list(slot_states_list)
            winning_predictions: list[StructurePredictions | None] = [None] * bs
            for t in range(bs):
                if not active_mask[t]:
                    continue
                if fail_reasons[t] is not None:
                    if best_preds_b is not None and bool(has_finite_host[t]):
                        if best_seqs_b:
                            _cn, sh = collect_shared_chains(slot_states_list[t])
                            winning_states[t] = update_shared_sequences(
                                slot_states_list[t],
                                {n: sh[n].replace(sequence=best_seqs_b[n][t]) for n in designed_src_names},
                            )
                        winning_predictions[t] = _slice_prediction_arrays(
                            winning_states[t],
                            complex_shapes,
                            state_source_names,
                            chain_source_names,
                            metric_source_names,
                            best_preds_b,
                            t,
                            fast_kernels=bool(model.fast_kernels),
                        )
                    continue
                if best_preds_b is None or not bool(has_finite_host[t]):
                    winning_predictions[t] = None
                    fail_reasons[t] = "no finite round"
                    cur_active[t] = False
                    continue
                if best_seqs_b:
                    _cn, sh = collect_shared_chains(slot_states_list[t])
                    winning_states[t] = update_shared_sequences(
                        slot_states_list[t],
                        {n: sh[n].replace(sequence=best_seqs_b[n][t]) for n in designed_src_names},
                    )
                winning_predictions[t] = _slice_prediction_arrays(
                    winning_states[t],
                    complex_shapes,
                    state_source_names,
                    chain_source_names,
                    metric_source_names,
                    best_preds_b,
                    t,
                    fast_kernels=bool(model.fast_kernels),
                )
            return winning_states, winning_predictions, slot_keys, cur_active, fail_reasons

    def run_mutation_stage(
        self,
        slot_states_list: list,
        slot_keys: Array,
        mutation_keys: Sequence[Array],
        losses_ref: dict,
        multi_chain_binders: tuple[tuple[str, ...], ...],
        mutate_models: Sequence[str],
        *,
        active_mask: list[bool],
        gate_draws: int = 1,
        gate_models: Sequence[str] | None = None,
        recorders: Sequence[Any] | None = None,
    ):
        from bindcraft.af import accel

        bs = self.batch_size
        model = self.design_model
        mutate_steps = len(mutate_models)
        if mutate_steps == 0 or not any(active_mask):
            return list(slot_states_list), [None] * bs, slot_keys

        max_raw_len = (
            max((sum(len(p) for p in comp.values()) for comp in slot_states_list[0].values()), default=0)
            if slot_states_list
            else 0
        )
        plen = self._padded_length(max_raw_len)
        policy = self._batched_tpu_policy(plen, role="val")
        if bs == 1:
            with tpu.tpu_runtime_policy_context(policy):
                return super().run_mutation_stage(
                    slot_states_list,
                    slot_keys,
                    mutation_keys,
                    losses_ref,
                    multi_chain_binders,
                    mutate_models,
                    active_mask=active_mask,
                    gate_draws=gate_draws,
                    gate_models=gate_models,
                    recorders=recorders,
                )

        with tpu.tpu_runtime_policy_context(policy), accel.fast_kernels_context(bool(model.fast_kernels)):
            samplers = [
                SemigreedySequenceSampler(
                    key=_normalize_device_key(mutation_keys[t]),
                    multi_chain_binders=multi_chain_binders,
                    mutation_weighting="interface_iptm",
                )
                for t in range(bs)
            ]
            state_name = next(iter(slot_states_list[0]))
            bucket_size = model._effective_length_bucket_size(max_raw_len)
            with model._state_lock:
                num_recycle = model.num_recycle
                target_flexibility = model.target_flexibility
                large_complex_initialization = model.large_complex_initialization
                static_no_dropout = model._static_no_dropout(False)
            dropout_arr = jnp.asarray(False)
            sw_arr = jnp.asarray(1.0)
            oh_arr = jnp.asarray(1.0)
            temp_arr = jnp.asarray(0.01)
            ls_arr = jnp.asarray(2.0)

            orig_states = list(slot_states_list)
            cur_states = list(slot_states_list)
            slot_preds: list[StructurePredictions | None] = [None] * bs

            # Hoist static-input equality checks by object identity (strong refs held).
            _static_shared_cache: dict[str, Any] = {
                "key": None,
                "static_shared": False,
            }

            def _prepare_batch_predict_context(states_batch: list[ProteinStates], round_model: str):
                packed_all = [
                    model._pack_prediction_inputs(st[state_name], round_model, bucket_size)
                    for st in states_batch
                ]
                chain_names, true_lengths, chain_lengths, residue_count, padded_residue_count = packed_all[0][:5]
                for t in range(1, bs):
                    if packed_all[t][:5] != (
                        chain_names,
                        true_lengths,
                        chain_lengths,
                        residue_count,
                        padded_residue_count,
                    ):
                        raise ValueError(
                            f"Incompatible mutation batch shapes at slot {t}: {packed_all[t][:5]} != {packed_all[0][:5]}"
                        )
                seqs_b = jnp.stack([p[5] for p in packed_all], axis=0)
                model_family = getattr(model, "model_families", {}).get(round_model, round_model)
                static_refs = tuple(
                    (
                        st[state_name][cn].atoms,
                        st[state_name][cn].atom_mask,
                        st[state_name][cn].flags,
                        st[state_name][cn].residue_index,
                    )
                    for st in states_batch
                    for cn in chain_names
                )
                cache_key_ref = (model_family, packed_all[0][:5], static_refs)
                prev_key = _static_shared_cache["key"]
                key_matches = (
                    prev_key is not None
                    and prev_key[0] == cache_key_ref[0]
                    and prev_key[1] == cache_key_ref[1]
                    and len(prev_key[2]) == len(static_refs)
                    and all(
                        a is b
                        for p_tup, c_tup in zip(prev_key[2], static_refs)
                        for a, b in zip(p_tup, c_tup)
                    )
                )
                if key_matches:
                    static_shared = bool(_static_shared_cache["static_shared"])
                else:
                    static_indices = (6, 7, 8, 9, 10, 11, 12, 13)
                    static_shared = all(
                        _array_content_equal(packed_all[t][i], packed_all[0][i])
                        for t in range(1, bs)
                        for i in static_indices
                    )
                    _static_shared_cache["key"] = cache_key_ref
                    _static_shared_cache["static_shared"] = static_shared

                if static_shared:
                    static_args = (
                        packed_all[0][6],
                        packed_all[0][7],
                        packed_all[0][9],
                        packed_all[0][10],
                        packed_all[0][11],
                        packed_all[0][12],
                        packed_all[0][13],
                        packed_all[0][8],
                    )
                else:
                    static_args = (
                        jnp.stack([p[6] for p in packed_all], axis=0),
                        jnp.stack([p[7] for p in packed_all], axis=0),
                        jnp.stack([p[9] for p in packed_all], axis=0),
                        jnp.stack([p[10] for p in packed_all], axis=0),
                        jnp.stack([p[11] for p in packed_all], axis=0),
                        jnp.stack([p[12] for p in packed_all], axis=0),
                        jnp.stack([p[13] for p in packed_all], axis=0),
                        jnp.stack([p[8] for p in packed_all], axis=0),
                    )
                return packed_all, seqs_b, static_shared, static_args

            def _call_vmapped_predict_raw(round_model: str, keys_b: Array, seqs_b: Array, packed_all: list[tuple], static_shared: bool, static_args: tuple):
                padded_residue_count = packed_all[0][4]
                vmapped_pred = self._get_vmapped_predict_fn(
                    round_model,
                    padded_residue_count,
                    num_recycle=num_recycle,
                    target_flexibility=target_flexibility,
                    large_complex_initialization=large_complex_initialization,
                    static_no_dropout=static_no_dropout,
                    key_dtype=keys_b.dtype,
                    key_shape=tuple(keys_b.shape[1:]),
                    batch_static_inputs=not static_shared,
                )
                return vmapped_pred(
                    model.model_parameters[round_model],
                    keys_b,
                    seqs_b,
                    *static_args,
                    dropout_arr,
                    sw_arr,
                    oh_arr,
                    temp_arr,
                    ls_arr,
                )

            def _batched_predict(states_batch: list[ProteinStates], round_model: str, keys_b: Array) -> list[StructurePredictions]:
                packed_all, seqs_b, static_shared, static_args = _prepare_batch_predict_context(states_batch, round_model)
                chain_names, true_lengths, chain_lengths, residue_count, _padded_rc = packed_all[0][:5]
                pos_b, mask_b, metrics_b = _call_vmapped_predict_raw(round_model, keys_b, seqs_b, packed_all, static_shared, static_args)
                out: list[StructurePredictions] = []
                for t in range(bs):
                    metrics_t = jax.tree_util.tree_map(lambda x, idx=t: x[idx], metrics_b)
                    pred_t = _slice_predict_output(
                        states_batch[t][state_name],
                        chain_names,
                        chain_lengths,
                        true_lengths,
                        residue_count,
                        pos_b[t],
                        mask_b[t],
                        metrics_t,
                        fast_kernels=bool(model.fast_kernels),
                        atoms=packed_all[t][6],
                        atom_mask=packed_all[t][7],
                        flags=packed_all[t][8],
                    )
                    out.append({state_name: pred_t})
                return out

            def _single_predict(slot_states: ProteinStates, round_model: str, key_t: Array) -> StructurePredictions:
                (
                    chain_names,
                    true_lengths,
                    chain_lengths,
                    residue_count,
                    padded_residue_count,
                    seq_t,
                    atoms_t,
                    atom_mask_t,
                    flags_t,
                    residue_index_t,
                    asym_id_t,
                    entity_id_t,
                    interface_asym_id_t,
                    seq_mask_t,
                ) = model._pack_prediction_inputs(slot_states[state_name], round_model, bucket_size)
                subbatch = _mbd._resolve_model_subbatch(model, padded_residue_count, is_inference=True)
                single_pred = model._compiled_complex_prediction(
                    round_model,
                    padded_residue_count,
                    num_recycle=num_recycle,
                    target_flexibility=target_flexibility,
                    large_complex_initialization=large_complex_initialization,
                    static_no_dropout=static_no_dropout,
                    subbatch_size=subbatch,
                )
                pos_t, mask_t, metrics_t = single_pred(
                    model.model_parameters[round_model],
                    key_t,
                    seq_t,
                    atoms_t,
                    atom_mask_t,
                    residue_index_t,
                    asym_id_t,
                    entity_id_t,
                    interface_asym_id_t,
                    seq_mask_t,
                    flags_t,
                    dropout_arr,
                    sw_arr,
                    oh_arr,
                    temp_arr,
                    ls_arr,
                )
                pred_t = _slice_predict_output(
                    slot_states[state_name],
                    chain_names,
                    chain_lengths,
                    true_lengths,
                    residue_count,
                    pos_t,
                    mask_t,
                    metrics_t,
                    fast_kernels=bool(model.fast_kernels),
                    atoms=atoms_t,
                    atom_mask=atom_mask_t,
                    flags=flags_t,
                )
                return {state_name: pred_t}

            has_full_recorder = False
            has_async_recorder = False
            if recorders is not None:
                fast_on = accel.fast_kernels_enabled()
                for t in range(bs):
                    rec = recorders[t] if t < len(recorders) else None
                    if rec is None or not active_mask[t]:
                        continue
                    if getattr(rec, "is_async_scalar_only", False) and fast_on:
                        has_async_recorder = True
                    else:
                        has_full_recorder = True

            can_fuse_mutate = (
                tpu_batched_mutate_enabled()
                and compiled_weighted_design_loss is _ORIG_COMPILED_WEIGHTED_DESIGN_LOSS
                and not multi_chain_binders
                and not has_full_recorder
                and all(len(st) == 1 and state_name in st for st in cur_states)
                and all(is_vmap_safe_prng(_normalize_device_key(mutation_keys[t])) for t in range(bs))
            )
            binder_chain_idx = -1
            binder_chain_name = ""
            if can_fuse_mutate:
                ref_cnames = tuple(sorted(cur_states[0][state_name]))
                ref_tlens = tuple(len(cur_states[0][state_name][cn]) for cn in ref_cnames)
                designed_0 = [
                    idx
                    for idx, cn in enumerate(ref_cnames)
                    if bool(has_residue_flag(cur_states[0][state_name][cn].flags, ResidueFlags.DESIGN).any())
                ]
                if len(designed_0) != 1:
                    can_fuse_mutate = False
                else:
                    binder_chain_idx = designed_0[0]
                    binder_chain_name = ref_cnames[binder_chain_idx]
                    ref_seq_dtype = cur_states[0][state_name][binder_chain_name].sequence.dtype
                    ref_aa_count = int(cur_states[0][state_name][binder_chain_name].sequence.shape[-1])
                    for t in range(1, bs):
                        comp_t = cur_states[t][state_name]
                        cnames_t = tuple(sorted(comp_t))
                        tlens_t = tuple(len(comp_t[cn]) for cn in cnames_t)
                        if cnames_t != ref_cnames or tlens_t != ref_tlens:
                            can_fuse_mutate = False
                            break
                        if (
                            comp_t[binder_chain_name].sequence.dtype != ref_seq_dtype
                            or int(comp_t[binder_chain_name].sequence.shape[-1]) != ref_aa_count
                        ):
                            can_fuse_mutate = False
                            break
                        designed_t = [
                            idx
                            for idx, cn in enumerate(cnames_t)
                            if bool(has_residue_flag(comp_t[cn].flags, ResidueFlags.DESIGN).any())
                        ]
                        if designed_t != designed_0:
                            can_fuse_mutate = False
                            break

            if can_fuse_mutate:
                # Pack static inputs ONCE for the mutate stage; sequences evolve on-device.
                packed_0, seqs_b, static_shared_0, static_args_0 = _prepare_batch_predict_context(
                    cur_states, mutate_models[0]
                )
                chain_names_m, true_lengths_m, chain_lengths_m, residue_count_m, _padded_rc_m = packed_0[0][:5]
                total_real_len = sum(true_lengths_m)
                atoms_pad_b = jnp.stack([p[6] for p in packed_0], axis=0)
                atom_mask_pad_b = jnp.stack([p[7] for p in packed_0], axis=0)
                flags_pad_b = jnp.stack([p[8] for p in packed_0], axis=0)
                res_idx_pad_b = jnp.stack([p[9] for p in packed_0], axis=0)
                active_loss_names = tuple(
                    name for name, entry in losses_ref.items() if entry.required_states <= {state_name}
                )
                default_loss_dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
                weights_arr = tuple(jnp.asarray(losses_ref[n].weight, dtype=default_loss_dtype) for n in active_loss_names)
                iface_mask_names = tuple(n for n in active_loss_names if losses_ref[n].interface_mask is not None)
                iface_masks_arr = tuple(losses_ref[n].interface_mask for n in iface_mask_names)
                active_arr_m = jnp.asarray(active_mask, dtype=bool)
                best_loss_b = jnp.full((bs,), jnp.inf, dtype=default_loss_dtype)
                best_seq_b = jnp.stack([st[state_name][binder_chain_name].sequence for st in cur_states], axis=0)
                plddt_b = jnp.zeros((bs, total_real_len), dtype=jnp.float32)
                iface_w_b = jnp.ones((bs, total_real_len), dtype=jnp.float32)
                mut_keys_b = jnp.stack([_normalize_device_key(mutation_keys[t]) for t in range(bs)], axis=0)
                omitted_mask_b = jnp.stack(
                    [omitted_amino_acid_mask(st[state_name][binder_chain_name].sequence).any(0) for st in cur_states],
                    axis=0,
                )
                seq_dtype_m = best_seq_b.dtype
                aa_count_m = int(best_seq_b.shape[-1])
                init_true_arr = jnp.asarray(True)
                init_false_arr = jnp.asarray(False)
                cur_family_0 = getattr(model, "model_families", {}).get(mutate_models[0], mutate_models[0])
                post_fn_cache: dict[tuple, Callable] = {}
                for step_idx, round_model in enumerate(mutate_models):
                    round_family = getattr(model, "model_families", {}).get(round_model, round_model)
                    if round_family != cur_family_0:
                        cur_family_0 = round_family
                        packed_0, _seqs_tmp, static_shared_0, static_args_0 = _prepare_batch_predict_context(
                            cur_states, round_model
                        )
                        chain_names_m, true_lengths_m, chain_lengths_m, residue_count_m, _padded_rc_m = packed_0[0][:5]
                        atoms_pad_b = jnp.stack([p[6] for p in packed_0], axis=0)
                        atom_mask_pad_b = jnp.stack([p[7] for p in packed_0], axis=0)
                        flags_pad_b = jnp.stack([p[8] for p in packed_0], axis=0)
                        res_idx_pad_b = jnp.stack([p[9] for p in packed_0], axis=0)
                    if self.split_key_per_round:
                        round_keys, slot_keys = _split_batched_keys(slot_keys)
                    else:
                        round_keys = slot_keys
                    pos_b, mask_b, metrics_b = _call_vmapped_predict_raw(
                        round_model, round_keys, seqs_b, packed_0, static_shared_0, static_args_0
                    )
                    metric_names_m = tuple(metrics_b.keys())
                    do_propose = step_idx < mutate_steps - 1
                    post_local_key = (metric_names_m, do_propose)
                    post_fn = post_fn_cache.get(post_local_key)
                    if post_fn is None:
                        leaf_dtypes = tuple(
                            str(getattr(v, "dtype", type(v)))
                            for v in jax.tree_util.tree_leaves(
                                (
                                    seqs_b[0],
                                    atoms_pad_b[0],
                                    atom_mask_pad_b[0],
                                    flags_pad_b[0],
                                    res_idx_pad_b[0],
                                    pos_b[0],
                                    mask_b[0],
                                    jax.tree_util.tree_map(lambda x: x[0], metrics_b),
                                    best_loss_b[0],
                                    weights_arr,
                                    iface_masks_arr,
                                )
                            )
                        )
                        post_fn = self._get_mutate_post_fn(
                            state_name=state_name,
                            chain_names=chain_names_m,
                            chain_lengths=chain_lengths_m,
                            true_lengths=true_lengths_m,
                            residue_count=residue_count_m,
                            binder_chain_idx=binder_chain_idx,
                            losses_ref=losses_ref,
                            active_loss_names=active_loss_names,
                            iface_mask_names=iface_mask_names,
                            metric_names=metric_names_m,
                            leaf_dtypes=leaf_dtypes,
                            fast_kernels=bool(model.fast_kernels),
                            do_propose=do_propose,
                            extract_scalars=has_async_recorder,
                            seq_dtype=seq_dtype_m,
                            aa_count=aa_count_m,
                        )
                        post_fn_cache[post_local_key] = post_fn
                    seqs_b, best_loss_b, best_seq_b, plddt_b, iface_w_b, mut_keys_b, scalars_b = post_fn(
                        seqs_b,
                        atoms_pad_b,
                        atom_mask_pad_b,
                        flags_pad_b,
                        res_idx_pad_b,
                        pos_b,
                        mask_b,
                        metrics_b,
                        best_loss_b,
                        best_seq_b,
                        plddt_b,
                        iface_w_b,
                        mut_keys_b,
                        omitted_mask_b,
                        active_arr_m,
                        init_true_arr if step_idx == 0 else init_false_arr,
                        weights_arr,
                        iface_masks_arr,
                    )
                    pos_b = None
                    mask_b = None
                    metrics_b = None
                    if has_async_recorder and recorders is not None:
                        for t in range(bs):
                            rec = recorders[t] if t < len(recorders) else None
                            if rec is not None and active_mask[t]:
                                scalars_t = {mk: val[t] for mk, val in scalars_b.items()}
                                rec._pending_metric_rows.append((rec.design_stage, step_idx + 1, scalars_t))
                for t in range(bs):
                    if active_mask[t]:
                        orig_comp = orig_states[t][state_name]
                        cur_states[t] = {
                            state_name: {
                                **orig_comp,
                                binder_chain_name: orig_comp[binder_chain_name].replace(sequence=best_seq_b[t]),
                            }
                        }
            else:
                for step_idx, round_model in enumerate(mutate_models):
                    candidate_states = list(cur_states)
                    if step_idx > 0:
                        for t in range(bs):
                            if active_mask[t]:
                                candidate_states[t] = samplers[t].propose_sequence_mutation(cur_states[t])
                    if self.split_key_per_round:
                        round_keys, slot_keys = _split_batched_keys(slot_keys)
                    else:
                        round_keys = slot_keys
                    preds_list = _batched_predict(candidate_states, round_model, round_keys)
                    for t in range(bs):
                        if not active_mask[t]:
                            continue
                        pred_t = preds_list[t]
                        slot_preds[t] = pred_t
                        loss_t = compiled_weighted_design_loss(losses_ref, candidate_states[t], pred_t)
                        best_t = samplers[t].select_best_sequence(loss_t, pred_t)
                        if best_t is not None:
                            cur_states[t] = transfer_binder_sequences(orig_states[t], best_t)
                        if recorders is not None and t < len(recorders) and recorders[t] is not None:
                            recorders[t](step_idx + 1, pred_t)

                for t in range(bs):
                    if active_mask[t]:
                        cur_states[t] = transfer_binder_sequences(orig_states[t], cur_states[t])

            draws = max(1, int(gate_draws or 1))
            if gate_models is not None and len(gate_models) < draws:
                raise ValueError(f"Provided gate_models has {len(gate_models)} entries, need at least {draws}.")
            best_gate_loss: list[float | None] = [None] * bs
            gate_preds: list[StructurePredictions | None] = [None] * bs
            model_pool = tuple(model.models)
            strip_gate_dist = _tpu_strip_best_distogram_enabled()
            for draw_idx in range(draws):
                if gate_models is not None:
                    chosen_gate_models = [gate_models[draw_idx]] * bs
                else:
                    gate_model_keys, slot_keys = _split_batched_keys(slot_keys)
                    if bs > 1 and is_vmap_safe_prng(gate_model_keys[0]):
                        drawn_idxs = jax.device_get(
                            jax.vmap(lambda k: jax.random.randint(k, (), 0, len(model_pool)))(gate_model_keys)
                        )
                        chosen_gate_models = [model_pool[int(drawn_idxs[t])] for t in range(bs)]
                    else:
                        chosen_gate_models = [
                            model_pool[int(jax.random.randint(gate_model_keys[t], (), 0, len(model_pool)))]
                            for t in range(bs)
                        ]
                if self.split_key_per_round:
                    round_keys, slot_keys = _split_batched_keys(slot_keys)
                else:
                    round_keys = slot_keys
                groups: dict[str, list[int]] = {}
                for t in range(bs):
                    if active_mask[t]:
                        groups.setdefault(chosen_gate_models[t], []).append(t)
                if len(groups) == 1:
                    gate_model = next(iter(groups))
                    preds_list = _batched_predict(cur_states, gate_model, round_keys)
                    preds_by_slot = {t: preds_list[t] for t in range(bs) if active_mask[t]}
                else:
                    preds_by_slot = {
                        t: _single_predict(cur_states[t], chosen_gate_models[t], round_keys[t])
                        for t in range(bs)
                        if active_mask[t]
                    }
                for t, pred_t in preds_by_slot.items():
                    if draws <= 1:
                        gate_preds[t] = (
                            {
                                sn: StructurePrediction(
                                    pr.protein_complex, {k: v for k, v in pr.metrics.items() if k != "distogram"}
                                )
                                for sn, pr in pred_t.items()
                            }
                            if strip_gate_dist
                            else pred_t
                        )
                    else:
                        g_loss = float(compiled_weighted_design_loss(losses_ref, cur_states[t], pred_t))
                        if best_gate_loss[t] is None or g_loss < best_gate_loss[t]:
                            best_gate_loss[t] = g_loss
                            gate_preds[t] = (
                                {
                                    sn: StructurePrediction(
                                        pr.protein_complex, {k: v for k, v in pr.metrics.items() if k != "distogram"}
                                    )
                                    for sn, pr in pred_t.items()
                                }
                                if strip_gate_dist
                                else pred_t
                            )

            return cur_states, gate_preds, slot_keys

    def run_batch(
        self,
        items: Sequence[TrajectoryBatchItem],
        *,
        step_hook: Callable[[str, int, str, dict[str, Array], Array], None] | None = None,
        batch_identity: int | str | Sequence[int] | None = None,
    ) -> list[TrajectoryBatchResult]:
        """Run compatible trajectories via ``jax.vmap`` with compile-safe stage-boundary compaction."""
        if self.batch_size > 1 and items and not all(is_vmap_safe_prng(it.key) for it in items):
            serial_runner = TpuBatchedGradientDesignRunner(
                self.design_model,
                1,
                model_schedule=self.model_schedule,
                optimizer_factory=self.optimizer_factory,
                split_key_per_round=self.split_key_per_round,
                seed=self.seed,
                is_v5p=self.is_v5p,
                hbm_gib=self.hbm_gib,
            )
            results: list[TrajectoryBatchResult] = []
            for it in items:
                results.extend(
                    serial_runner.run_batch(
                        [it], step_hook=step_hook, batch_identity=batch_identity
                    )
                )
            return results
        if self.batch_size <= 1:
            return super().run_batch(items, step_hook=step_hook, batch_identity=batch_identity)
        if not items:
            return []
        if len(items) > self.batch_size:
            raise ValueError(f"Received {len(items)} items for batch_size={self.batch_size}")

        ok, reason = items_templates_compatible(self.design_model, items)
        if not ok:
            raise ValueError(f"Incompatible batch items: {reason}")

        n_real = len(items)
        bs = self.batch_size
        pad_count = bs - n_real
        padded_items: list[TrajectoryBatchItem] = list(items) + ([items[0]] * pad_count)
        active_mask: list[bool] = [True] * n_real + [False] * pad_count

        ref_item = items[0]
        settings = ref_item.design_settings.settings
        stage_rounds = merged_gradient_sequence_updates(ref_item.design_settings)
        mutate_steps = int(design_stage_rounds(settings)["mutate"])
        total_grad_rounds = sum(int(stage_rounds[s]) for s in STAGE_NAMES)
        total_rounds = total_grad_rounds + mutate_steps
        if self.model_schedule is None:
            stable_id = (
                batch_identity
                if batch_identity is not None
                else tuple(int(it.trajectory_number) for it in items)
            )
            batch_seed = _deterministic_batch_seed(self.seed, stable_id)
        else:
            batch_seed = None
        full_schedule = self._resolve_stage_models(total_rounds, round_offset=0, seed_override=batch_seed)

        slot_states_list = [it.protein_states for it in padded_items]
        slot_keys = jnp.stack([_normalize_device_key(it.key) for it in padded_items], axis=0)
        mutation_keys = [jax.random.split(_normalize_device_key(it.key))[1] for it in padded_items]
        recorders: list[Any] = [it.recorder if active_mask[t] else None for t, it in enumerate(padded_items)]
        ee_plans: list[Any] = []
        for t, it in enumerate(padded_items):
            if not active_mask[t]:
                ee_plans.append(None)
            elif it.early_exit_plan is not None:
                ee_plans.append(it.early_exit_plan)
            else:
                from bindcraft.early_exit import resolve_early_exit_plan
                ee_plans.append(
                    resolve_early_exit_plan(
                        it.design_settings.settings,
                        tuple(it.design_settings.prepared_states),
                        desperation_rung=it.desperation_rung,
                        active_autotune=it.active_autotune,
                    )
                )

        stage_durations: list[dict[str, float]] = [{} for _ in range(bs)]
        nonfinite_skips: list[int] = [0] * bs
        failed_stages: list[str | None] = [None] * bs
        ee_triggers: list[dict | None] = [None] * bs
        shadow_checkpoints: list[dict[int, float | None]] = [{} for _ in range(bs)]
        screen_metrics_list: list[dict[str, float]] = [{} for _ in range(bs)]
        refine_metrics_list: list[dict[str, float] | None] = [None] * bs
        stock_screen_passed = [False] * bs
        stock_refine_passed = [False] * bs
        screen_gate_iptms: list[float | None] = [None] * bs
        final_preds: list[StructurePredictions] = [{} for _ in range(bs)]

        from bindcraft.early_exit import (
            evaluate_policy_shadow,
            extract_single_target_iptm,
            extract_single_target_plddt,
        )

        eff_is_v5p, _eff_hbm, _eff_is_v6e = _resolve_hw_defaults(is_v5p=self.is_v5p, hbm_gib=self.hbm_gib)
        max_raw_len = max((sum(len(p) for p in comp.values()) for comp in ref_item.protein_states.values()), default=0)
        plen = self._padded_length(max_raw_len)
        round_cursor = 0
        design_dropout = bool(settings.get("design_dropout", DEFAULT_SETTINGS["design_dropout"]))
        compacted_stage_widths: dict[str, int] = {}
        compacted_orig_slots: dict[str, list[int]] = {}
        post_screen_slot_rounds = 0

        for stage_name in STAGE_NAMES:
            n_steps = int(stage_rounds[stage_name])
            stage_models = full_schedule[round_cursor : round_cursor + n_steps]
            round_cursor += n_steps
            active_idx = [t for t in range(bs) if active_mask[t]]
            if not active_idx or n_steps <= 0:
                continue
            compiled_widths = self._compiled_widths_for_stage(is_mutate=False, padded_len=plen)
            stage_bs = resolve_tpu_compact_stage_width(
                len(active_idx),
                bs,
                compiled_widths=compiled_widths,
                is_v5p=eff_is_v5p,
            )
            compacted_stage_widths[stage_name] = stage_bs
            compacted_orig_slots[stage_name] = list(active_idx)
            if stage_name != "screen":
                post_screen_slot_rounds += stage_bs * n_steps
            stage_t0 = time.perf_counter()
            seq_opt = _stage_sequence_optimizer(
                stage_name, n_steps, ref_item.multi_chain_binders, self.optimizer_factory
            )
            stage_dropout = (stage_name != "harden") and design_dropout
            for t in active_idx:
                if recorders[t] is not None:
                    recorders[t].design_stage = stage_name
                    recorders[t].sequence_parameters = seq_opt.sequence_parameters
            hook_for_stage = (
                (lambda sidx, mdl, seqs, lvec, _sn=stage_name: step_hook(_sn, sidx, mdl, seqs, lvec))
                if step_hook is not None
                else None
            )
            if stage_bs < bs:
                pad_needed = stage_bs - len(active_idx)
                padded_idx = active_idx + ([active_idx[0]] * pad_needed)
                idx_arr = jnp.asarray(padded_idx, dtype=jnp.int32)
                sub_active_mask = [True] * len(active_idx) + [False] * pad_needed
                sub_states_in = [slot_states_list[t] for t in padded_idx]
                sub_keys_in = slot_keys[idx_arr]
                sub_recorders = [recorders[t] if sub_active_mask[i] else None for i, t in enumerate(padded_idx)]
                sub_ee_plans = [ee_plans[t] if sub_active_mask[i] else None for i, t in enumerate(padded_idx)]
                sub_ee_triggers: list[dict | None] = [None] * stage_bs
                sub_shadow: list[dict[int, float | None]] = [{} for _ in range(stage_bs)]
                sub_skips = [0] * stage_bs
                stage_runner = self._get_compact_runner(stage_bs)
                (
                    sub_win_states,
                    sub_win_preds,
                    sub_next_keys,
                    sub_active_after,
                    sub_fail_reasons,
                ) = stage_runner.run_gradient_stage(
                    stage_name,
                    sub_states_in,
                    sub_keys_in,
                    ref_item.losses,
                    ref_item.multi_chain_binders,
                    seq_opt,
                    stage_models,
                    active_mask=sub_active_mask,
                    dropout=stage_dropout,
                    recorders=sub_recorders,
                    early_exit_plans=sub_ee_plans,
                    early_exit_outcomes=sub_ee_triggers,
                    shadow_checkpoints_list=sub_shadow,
                    nonfinite_skips=sub_skips,
                    step_hook=hook_for_stage,
                )
                winning_states = list(slot_states_list)
                winning_preds: list[StructurePredictions | None] = [None] * bs
                active_after = list(active_mask)
                fail_reasons: list[str | None] = [None] * bs
                active_pos_arr = jnp.asarray(active_idx, dtype=jnp.int32)
                slot_keys = slot_keys.at[active_pos_arr].set(sub_next_keys[: len(active_idx)])
                for local_i, orig_t in enumerate(active_idx):
                    winning_states[orig_t] = sub_win_states[local_i]
                    winning_preds[orig_t] = sub_win_preds[local_i]
                    active_after[orig_t] = sub_active_after[local_i]
                    fail_reasons[orig_t] = sub_fail_reasons[local_i]
                    if sub_ee_triggers[local_i] is not None:
                        ee_triggers[orig_t] = sub_ee_triggers[local_i]
                    if sub_shadow[local_i]:
                        shadow_checkpoints[orig_t] = sub_shadow[local_i]
                    nonfinite_skips[orig_t] += sub_skips[local_i]
            else:
                winning_states, winning_preds, slot_keys, active_after, fail_reasons = self.run_gradient_stage(
                    stage_name,
                    slot_states_list,
                    slot_keys,
                    ref_item.losses,
                    ref_item.multi_chain_binders,
                    seq_opt,
                    stage_models,
                    active_mask=active_mask,
                    dropout=stage_dropout,
                    recorders=recorders,
                    early_exit_plans=ee_plans,
                    early_exit_outcomes=ee_triggers,
                    shadow_checkpoints_list=shadow_checkpoints,
                    nonfinite_skips=nonfinite_skips,
                    step_hook=hook_for_stage,
                )
            stage_dt = time.perf_counter() - stage_t0
            for t in range(bs):
                if not active_mask[t]:
                    continue
                stage_durations[t][stage_name] = stage_dt
                slot_states_list[t] = winning_states[t]
                preds_t = winning_preds[t]
                if preds_t is not None:
                    final_preds[t] = preds_t
                if ee_triggers[t] is not None and not active_after[t]:
                    print(
                        stage_outcome(
                            stage_name,
                            False,
                            (ee_triggers[t]["reason"],),
                            padded_items[t].target_names,
                            {"i_pTM": ee_triggers[t]["max_iptm"]},
                        ),
                        flush=True,
                    )
                    active_mask[t] = False
                    failed_stages[t] = stage_name
                    continue
                if preds_t is None or fail_reasons[t] is not None:
                    reason = fail_reasons[t] or "no finite round"
                    print(
                        stage_outcome(stage_name, False, (reason,), padded_items[t].target_names, {}),
                        flush=True,
                    )
                    active_mask[t] = False
                    failed_stages[t] = stage_name
                    continue
                traj_t = TrajectoryState(
                    winning_states[t], preds_t, winning_states[t], ref_item.losses
                )
                from bindcraft.target_schedule import FixedTargetSchedule

                traj_t, stage_metrics = judge_stage(
                    traj_t, padded_items[t].design_settings, FixedTargetSchedule(n_steps), stage_name
                )
                if stage_name == "screen":
                    screen_metrics_list[t] = dict(stage_metrics)
                    stock_screen_passed[t] = not traj_t.failed
                    screen_gate_iptms[t] = extract_single_target_iptm(stage_metrics)
                elif stage_name == "refine":
                    refine_metrics_list[t] = dict(stage_metrics)
                    stock_refine_passed[t] = not traj_t.failed
                plan_t = ee_plans[t]
                pol_t = plan_t.active_policy if plan_t is not None else None
                if not traj_t.failed and pol_t is not None:
                    if stage_name == "screen":
                        hit = pol_t.evaluate_screen_gate(stage_metrics)
                        if hit is not None:
                            ee_triggers[t] = hit
                            traj_t = traj_t._replace(failed=(hit["reason"],))
                    elif stage_name == "refine":
                        hit = pol_t.evaluate_refine_gate(screen_gate_iptms[t], stage_metrics)
                        if hit is not None:
                            ee_triggers[t] = hit
                            traj_t = traj_t._replace(failed=(hit["reason"],))
                print(
                    stage_outcome(
                        stage_name,
                        not traj_t.failed,
                        traj_t.failed,
                        padded_items[t].target_names,
                        stage_metrics,
                    ),
                    flush=True,
                )
                if traj_t.failed:
                    active_mask[t] = False
                    failed_stages[t] = stage_name
                else:
                    active_mask[t] = active_after[t]

        mutate_models = full_schedule[round_cursor : round_cursor + mutate_steps]
        mut_active_idx = [t for t in range(bs) if active_mask[t]]
        if mut_active_idx and mutate_steps > 0:
            mut_compiled_widths = self._compiled_widths_for_stage(
                is_mutate=True, mutate_models=mutate_models, padded_len=plen
            )
            mut_stage_bs = resolve_tpu_compact_stage_width(
                len(mut_active_idx),
                bs,
                compiled_widths=mut_compiled_widths,
                is_v5p=eff_is_v5p,
            )
            compacted_stage_widths["mutate"] = mut_stage_bs
            compacted_orig_slots["mutate"] = list(mut_active_idx)
            post_screen_slot_rounds += mut_stage_bs * mutate_steps
            mut_t0 = time.perf_counter()
            for t in mut_active_idx:
                if recorders[t] is not None:
                    recorders[t].design_stage = "mutate"
            if mut_stage_bs < bs:
                pad_needed = mut_stage_bs - len(mut_active_idx)
                padded_idx = mut_active_idx + ([mut_active_idx[0]] * pad_needed)
                idx_arr = jnp.asarray(padded_idx, dtype=jnp.int32)
                sub_active_mask = [True] * len(mut_active_idx) + [False] * pad_needed
                sub_states_in = [slot_states_list[t] for t in padded_idx]
                sub_keys_in = slot_keys[idx_arr]
                sub_mut_keys = [mutation_keys[t] for t in padded_idx]
                sub_recorders = [recorders[t] if sub_active_mask[i] else None for i, t in enumerate(padded_idx)]
                mut_runner = self._get_compact_runner(mut_stage_bs)
                sub_mut_states, sub_mut_preds, sub_next_keys = mut_runner.run_mutation_stage(
                    sub_states_in,
                    sub_keys_in,
                    sub_mut_keys,
                    ref_item.losses,
                    ref_item.multi_chain_binders,
                    mutate_models,
                    active_mask=sub_active_mask,
                    gate_draws=int(settings.get("mutate_gate_draws") or 1),
                    recorders=sub_recorders,
                )
                mut_states = list(slot_states_list)
                mut_preds: list[StructurePredictions | None] = [None] * bs
                active_pos_arr = jnp.asarray(mut_active_idx, dtype=jnp.int32)
                slot_keys = slot_keys.at[active_pos_arr].set(sub_next_keys[: len(mut_active_idx)])
                for local_i, orig_t in enumerate(mut_active_idx):
                    mut_states[orig_t] = sub_mut_states[local_i]
                    mut_preds[orig_t] = sub_mut_preds[local_i]
            else:
                mut_states, mut_preds, slot_keys = self.run_mutation_stage(
                    slot_states_list,
                    slot_keys,
                    mutation_keys,
                    ref_item.losses,
                    ref_item.multi_chain_binders,
                    mutate_models,
                    active_mask=active_mask,
                    gate_draws=int(settings.get("mutate_gate_draws") or 1),
                    recorders=recorders,
                )
            mut_dt = time.perf_counter() - mut_t0
            from bindcraft.filters import design_stage_filters, evaluate_design_filters

            for t in mut_active_idx:
                stage_durations[t]["mutate"] = mut_dt
                slot_states_list[t] = mut_states[t]
                preds_t = mut_preds[t]
                if preds_t is not None:
                    final_preds[t] = preds_t
                s_filters = design_stage_filters(padded_items[t].design_settings, slot_states_list[t], "mutate")
                f_res, measured = (
                    evaluate_design_filters(s_filters, slot_states_list[t], final_preds[t])
                    if s_filters
                    else (True, {})
                )
                print(
                    stage_outcome(
                        "mutate",
                        f_res is True,
                        () if f_res is True else tuple(f_res),
                        padded_items[t].target_names,
                        measured,
                    ),
                    flush=True,
                )
                if f_res is not True:
                    active_mask[t] = False
                    failed_stages[t] = "mutate"

        from bindcraft.filters import design_stage_filters, evaluate_design_filters

        results = []
        for t in range(n_real):
            it = items[t]
            if active_mask[t] and failed_stages[t] is None:
                s_filters = design_stage_filters(it.design_settings, slot_states_list[t], "final")
                f_res, measured = (
                    evaluate_design_filters(s_filters, slot_states_list[t], final_preds[t])
                    if s_filters
                    else (True, {})
                )
                if f_res is not True:
                    failed_stages[t] = "final"
                print(
                    hallucination_successful()
                    if f_res is True
                    else stage_outcome("final", False, tuple(f_res), it.target_names, measured),
                    flush=True,
                )
            if recorders[t] is not None:
                recorders[t].write_trajectory_outputs(it.design_settings.settings)
            plan_t = ee_plans[t]
            ee_trig = ee_triggers[t]
            ee_info: dict[str, Any] = {
                "requested_mode": plan_t.requested_mode,
                "effective_mode": plan_t.effective_mode,
                "bypass_reason": plan_t.bypass_reason,
                "modality_family": plan_t.modality_family,
                "gate": ee_trig["gate"] if ee_trig else "",
                "value": ee_trig["value"] if ee_trig else None,
                "threshold": ee_trig["threshold"] if ee_trig else None,
                "reason": ee_trig["reason"] if ee_trig else "",
                "stage_durations_s": stage_durations[t],
                "design_batch_size": bs,
                "design_batch_active": n_real,
                "compacted_stage_widths": dict(compacted_stage_widths),
                "compacted_orig_slots": {k: list(v) for k, v in compacted_orig_slots.items()},
                "post_screen_slot_rounds": post_screen_slot_rounds,
                "nonfinite_skips": nonfinite_skips[t],
            }
            if plan_t.effective_mode == "shadow":
                s_ip = extract_single_target_iptm(screen_metrics_list[t])
                s_pl = extract_single_target_plddt(screen_metrics_list[t])
                r_ip = extract_single_target_iptm(refine_metrics_list[t]) if refine_metrics_list[t] else None
                r_pl = extract_single_target_plddt(refine_metrics_list[t]) if refine_metrics_list[t] else None
                max_sr = max(s_ip, r_ip) if (s_ip is not None and r_ip is not None) else None
                ee_info["shadow"] = {
                    "screen_checkpoints": {str(k): v for k, v in sorted(shadow_checkpoints[t].items())},
                    "stock_screen_passed": stock_screen_passed[t],
                    "stock_refine_passed": stock_refine_passed[t],
                    "screen_iptm": s_ip,
                    "screen_plddt": s_pl,
                    "refine_iptm": r_ip,
                    "refine_plddt": r_pl,
                    "max_sr_iptm": max_sr,
                    "decisions": {
                        mode_name: evaluate_policy_shadow(
                            pol,
                            shadow_checkpoints[t],
                            screen_metrics_list[t],
                            refine_metrics_list[t],
                            stock_screen_passed=stock_screen_passed[t],
                            stock_refine_passed=stock_refine_passed[t],
                        )
                        for mode_name, pol in plan_t.shadow_policies
                    },
                }
            results.append(
                TrajectoryBatchResult(
                    trajectory_number=it.trajectory_number,
                    protein_states=slot_states_list[t],
                    predictions=final_preds[t],
                    failed_stage=failed_stages[t],
                    early_exit_info=ee_info,
                    nonfinite_skips=nonfinite_skips[t],
                    stage_durations_s=stage_durations[t],
                )
            )
        return results


# ---------------------------------------------------------------------------
# Pooled post_s redesign + validation across batched TPU trajectories
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class PooledSlotSpec:
    """Per-trajectory redesign/validation specification for pooled TPU ``post_s``."""

    slot_index: int
    protein_complex: dict[str, Any]
    design_settings: Any
    validation_models: tuple[str, ...]
    trajectory_random_key: Array
    binder: str = "binder"
    target: str = "target"
    prediction_state: str = "complex"
    target_states: Any = None
    predicted_states: Any = None
    multi_chain_binder: tuple[str, ...] = ()
    binder_alone_complex: dict[str, Any] | None = None
    design_pae: Array | None = None
    trajectory_seed: int = 0
    design: str = "design"
    design_hash: str = ""
    candidates_csv: str | None = None
    project_folder: str | None = None


def _predict_one_with_key(
    structure_predictor: Any,
    comp: dict[str, Any],
    call_key: Array,
    model_name: str,
    softmax_weight: float,
    one_hot_weight: float,
    temperature: float,
    logit_scale: float,
    *,
    dropout: bool,
):
    if not dropout:
        from bindcraft import _tpu_val_template

        hoisted_pred = _tpu_val_template.try_predict_complex_with_hoisted_template(
            structure_predictor, comp, model_name,
            softmax_weight, one_hot_weight, temperature, logit_scale,
            dropout=False, key=call_key,
        )
        if hoisted_pred is not None:
            return hoisted_pred
    prev_key = getattr(structure_predictor, "key", None)
    has_key = hasattr(structure_predictor, "key")
    if has_key:
        structure_predictor.key = call_key
    try:
        return structure_predictor._predict_complex(
            comp, model_name, softmax_weight, one_hot_weight, temperature, logit_scale, dropout=dropout
        )
    finally:
        if has_key:
            structure_predictor.key = prev_key


def _pooled_template_signature_matches(
    item_a: dict[str, Any],
    item_b: dict[str, Any],
    *,
    require_all_atoms: bool = False,
) -> bool:
    """Match pooled cross-trajectory candidates sharing the same fixed template.

    Unlike single-trajectory ``_template_signature_matches``, pure ``DESIGN``
    residues from different trajectories carry different predicted binder
    backbone coordinates, which AF2 inference ignores when
    ``large_complex_initialization`` is ``False`` (``target_template_features``
    and ``align_prediction_to_target_template`` mask strictly to ``TEMPLATE``
    residues). Restricts ``atoms``/``atom_mask`` comparison to ``TEMPLATE``
    positions unless ``require_all_atoms=True``.
    """
    from bindcraft.protein import ResidueFlags, has_residue_flag

    if any(
        item_a[k] != item_b[k]
        for k in ("chain_names", "true_lengths", "chain_lengths", "padded_residue_count")
    ):
        return False
    for key in ("flags", "residue_index", "asym_id", "entity_id", "interface_asym_id", "seq_mask"):
        a, b = np.asarray(item_a[key]), np.asarray(item_b[key])
        if a.shape != b.shape or a.dtype != b.dtype or not np.array_equal(a, b):
            return False
    flags_a = np.asarray(item_a["flags"])
    tmpl_mask = np.asarray(has_residue_flag(flags_a, ResidueFlags.TEMPLATE), dtype=bool)
    for key in ("atoms", "atom_mask"):
        a, b = np.asarray(item_a[key]), np.asarray(item_b[key])
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        if require_all_atoms:
            if not np.array_equal(a, b):
                return False
        elif tmpl_mask.any():
            if not np.array_equal(a[tmpl_mask], b[tmpl_mask]):
                return False
    non_design = ~np.asarray(has_residue_flag(flags_a, ResidueFlags.DESIGN), dtype=bool)
    if non_design.any():
        sa, sb = np.asarray(item_a["sequence"])[non_design], np.asarray(item_b["sequence"])[non_design]
        if sa.shape != sb.shape or sa.dtype != sb.dtype or not np.array_equal(sa, sb):
            return False
    return True


def _pooled_predict_candidates_with_keys(
    structure_predictor: Any,
    complexes: list[dict[str, Any]],
    item_keys: list[Array],
    model_name: str,
    *,
    is_binder_alone: bool = False,
    dropout: bool = False,
    softmax_weight: float = 1.0,
    one_hot_weight: float = 1.0,
    temperature: float = 0.01,
    logit_scale: float = 2.0,
    is_v5p: bool | None = None,
) -> list[Any]:
    """Predict pooled same-template candidates preserving each item's exact RNG key."""
    import functools
    from bindcraft import _tpu_val_batch as tvb

    n = len(complexes)
    if n == 0:
        return []
    if len(item_keys) != n:
        raise ValueError(f"item_keys length {len(item_keys)} does not match complexes length {n}")
    policy = getattr(structure_predictor, "tpu_runtime_policy", None)
    complex_b = getattr(policy, "tpu_val_complex_vmap_b", None)
    frozen = hasattr(policy, "tpu_val_complex_vmap_b")
    if not is_binder_alone and not frozen:
        complex_b = tvb.parse_tpu_complex_vmap_b()
    serial = not is_binder_alone and (
        complex_b == 1
        or (
            complex_b is None
            and not tvb._resolve_is_v5p(is_v5p)
            and (is_v5p is False or not tvb._resolve_is_v5e_or_v6e(None))
        )
    )
    if serial or n == 1 or bool(dropout) or not bool(getattr(structure_predictor, "fast_kernels", True)):
        return tvb.batched_predict_candidates(
            structure_predictor,
            complexes,
            model_name,
            is_binder_alone=is_binder_alone,
            dropout=dropout,
            softmax_weight=softmax_weight,
            one_hot_weight=one_hot_weight,
            temperature=temperature,
            logit_scale=logit_scale,
            pooled=True,
            item_keys=item_keys,
            is_v5p=is_v5p,
        )

    _pnames = (
        "chain_names", "true_lengths", "chain_lengths", "residue_count", "padded_residue_count",
        "sequence", "atoms", "atom_mask", "flags", "residue_index", "asym_id", "entity_id",
        "interface_asym_id", "seq_mask",
    )
    packed_items: list[dict[str, Any]] = []
    for comp in complexes:
        bsize = structure_predictor._effective_length_bucket_size(sum(len(p) for p in comp.values()))
        packed_items.append(dict(zip(_pnames, structure_predictor._pack_prediction_inputs(comp, model_name, bsize))))

    require_all_atoms = bool(getattr(structure_predictor, "large_complex_initialization", False))
    matcher = functools.partial(_pooled_template_signature_matches, require_all_atoms=require_all_atoms)
    groups: list[list[int]] = []
    for idx in range(n):
        matched = next(
            (g for g in groups if matcher(packed_items[g[0]], packed_items[idx])),
            None,
        )
        if matched is None:
            groups.append([idx])
        else:
            matched.append(idx)

    outputs: list[Any] = [None] * n
    for group in groups:
        group_preds = tvb.batched_predict_candidates(
            structure_predictor,
            [complexes[idx] for idx in group],
            model_name,
            is_binder_alone=is_binder_alone,
            dropout=dropout,
            softmax_weight=softmax_weight,
            one_hot_weight=one_hot_weight,
            temperature=temperature,
            logit_scale=logit_scale,
            pooled=True,
            item_keys=[item_keys[idx] for idx in group],
            is_v5p=is_v5p,
            template_matcher=matcher,
        )
        for idx, pred in zip(group, group_preds):
            outputs[idx] = pred

    return outputs


def _is_mpnn_prefetch_fallback_error(exc: BaseException) -> bool:

    if tpu.is_vmem_compile_error(exc) or isinstance(exc, MemoryError):
        return True
    try:
        from bindcraft import af2

        if af2.is_out_of_memory(exc):
            return True
    except Exception:
        pass
    text = f"{type(exc).__name__}: {exc}".lower()
    if any(tok in text for tok in ("resource_exhausted", "resourceexhausted", "out of memory")):
        return True
    return bool(re.search(r"\boom\b", text))


def _prefetch_pooled_mpnn_candidates(
    states: Sequence[Any],
    mpnn_model: Any,
) -> dict[int, list[tuple[str, dict[str, Any]]]]:
    """Batch compatible untied initial MPNN draws via ``sample_batch_encoded``."""
    from bindcraft import proteinmpnn
    from bindcraft.af import accel
    from bindcraft.prediction import concatenate_chain_arrays, split_residue_arrays_by_chain
    from bindcraft.protein import ResidueFlags, has_residue_flag
    from bindcraft.proteinmpnn import tied_chain_residue_groups

    if (
        len(states) < 2
        or not accel.fast_kernels_enabled()
        or not proteinmpnn.mpnn_shared_encoder_enabled()
        or not callable(getattr(mpnn_model, "sample_batch_encoded", None))
        or not hasattr(mpnn_model, "_pad_mpnn_complex")
        or not hasattr(mpnn_model, "model_parameters")
    ):
        return {}

    groups: dict[tuple, list[tuple]] = {}
    multi_chain_binders = getattr(mpnn_model, "multi_chain_binders", ())
    for s_idx, st in enumerate(states):
        if (
            st.mpnn_key is None
            or st.redesign.joint_decode_states
            or len(st.redesign.decode_states) != 1
            or st.candidate_count < 1
        ):
            continue
        state_name, comp = next(iter(st.redesign.decode_states.items()))
        chain_names = tuple(sorted(comp))
        true_lengths = tuple(len(comp[name]) for name in chain_names)
        padded = mpnn_model._pad_mpnn_complex(comp)
        chain_lengths = tuple(len(padded[name]) for name in chain_names)
        tied_groups = tied_chain_residue_groups(
            chain_names, chain_lengths, multi_chain_binders, chain_true_lengths=true_lengths
        )
        chain_arrays = concatenate_chain_arrays(
            chain_names, padded, "atoms", "atom_mask", "residue_index", "flags", "sequence"
        )
        key_arr = jnp.asarray(st.mpnn_key)
        atoms_arr = chain_arrays["atoms"]
        mask_arr = chain_arrays["atom_mask"]
        ridx_arr = chain_arrays["residue_index"]
        seq_f32 = chain_arrays["sequence"].astype(jnp.float32)
        fixed_arr = jnp.logical_not(has_residue_flag(chain_arrays["flags"], ResidueFlags.DESIGN))
        sig = (
            chain_lengths,
            tied_groups,
            int(st.candidate_count),
            tuple(atoms_arr.shape),
            atoms_arr.dtype,
            tuple(mask_arr.shape),
            mask_arr.dtype,
            tuple(ridx_arr.shape),
            ridx_arr.dtype,
            tuple(seq_f32.shape),
            seq_f32.dtype,
            tuple(fixed_arr.shape),
            fixed_arr.dtype,
            tuple(key_arr.shape),
            key_arr.dtype,
        )
        groups.setdefault(sig, []).append(
            (s_idx, st, state_name, comp, chain_names, true_lengths, chain_lengths, tied_groups, atoms_arr, mask_arr, ridx_arr, seq_f32, fixed_arr)
        )

    prefetched: dict[int, list[tuple[str, dict[str, Any]]]] = {}
    for entries in groups.values():
        if len(entries) < 2:
            continue
        chain_lengths = entries[0][6]
        tied_groups = entries[0][7]
        cand_count = int(entries[0][1].candidate_count)
        next_keys: list[Array] = []
        slot_key_batches: list[Array] = []
        atoms_list, mask_list, ridx_list, seq_list, fixed_list = [], [], [], [], []
        for _, st, _, _, _, _, _, _, atoms_arr, mask_arr, ridx_arr, seq_f32, fixed_arr in entries:
            nxt, *draw_keys = jax.random.split(st.mpnn_key, cand_count + 1)
            next_keys.append(nxt)
            slot_key_batches.append(jnp.stack(draw_keys, axis=0))
            atoms_list.append(atoms_arr)
            mask_list.append(mask_arr)
            ridx_list.append(ridx_arr)
            seq_list.append(seq_f32)
            fixed_list.append(fixed_arr)
        try:
            upd_seq_b, nll_b, rec_b = mpnn_model.sample_batch_encoded(
                jnp.stack(atoms_list, axis=0),
                jnp.stack(mask_list, axis=0),
                jnp.stack(ridx_list, axis=0),
                jnp.stack(seq_list, axis=0),
                jnp.stack(fixed_list, axis=0),
                jnp.stack(slot_key_batches, axis=0),
                chain_lengths=chain_lengths,
                tied_residue_groups=tied_groups,
            )
            jax.block_until_ready((upd_seq_b, nll_b, rec_b))
        except Exception as exc:
            if not _is_mpnn_prefetch_fallback_error(exc):
                raise
            continue
        for slot_pos, (s_idx, st, state_name, comp, cnames, tlens, clens, _, _, _, _, _, _) in enumerate(entries):
            st.mpnn_key = next_keys[slot_pos]
            slot_decoded: list[tuple[str, dict[str, Any]]] = []
            for c_idx in range(cand_count):
                split = split_residue_arrays_by_chain(cnames, clens, sequence=upd_seq_b[slot_pos, c_idx])
                dec_comp = {
                    name: comp[name].replace(sequence=split[name]["sequence"][:tlen])
                    for name, tlen in zip(cnames, tlens)
                }
                slot_decoded.append((state_name, dec_comp))
            prefetched[s_idx] = slot_decoded
    return prefetched


def _predict_pooled_ensembles_with_keys(
    structure_predictor: Any,
    candidate_states: list[dict[str, Any]],
    item_keys: list[Array],
    models: tuple[str, ...],
    candidate_stage_filters: list[dict | None],
    primary_states: list[str | None],
    *,
    is_v5p: bool | None = None,
) -> tuple[list[Any], list[int], list[float]]:
    """Run exact cascade validation pooled across slots while preserving per-candidate RNG keys."""
    from bindcraft import MPNN_stage as mpnn_s
    from bindcraft.af import accel
    from bindcraft.filters import evaluate_design_filters
    from bindcraft.protein import BINDER_ALONE

    n = len(candidate_states)
    if n == 0:
        return [], [], []

    fast_on = accel.fast_kernels_enabled()
    model_preds: list[dict[str, Any]] = [{} for _ in range(n)]
    failed_conf: list[list[str]] = [[] for _ in range(n)]
    out_of_reach_res: list[tuple[str, ...]] = [() for _ in range(n)]
    active = [True] * n
    call_counts = [0] * n
    call_times = [0.0] * n
    plans = [
        mpnn_s._build_cascade_plan(
            candidate_states[i],
            candidate_stage_filters[i],
            primary_state=primary_states[i],
            fast_on=fast_on,
        )
        for i in range(n)
    ]

    def _run_state_batch(st_name: str, idxs: list[int], model_name: str) -> dict[int, Any]:
        if not idxs:
            return {}
        complexes = [candidate_states[idx][st_name] for idx in idxs]
        keys = [item_keys[idx] for idx in idxs]
        t0 = time.perf_counter()
        preds = _pooled_predict_candidates_with_keys(
            structure_predictor,
            complexes,
            keys,
            model_name,
            is_binder_alone=(st_name == BINDER_ALONE),
            is_v5p=is_v5p,
        )
        if preds:
            last_metrics = getattr(preds[-1], "metrics", None)
            if last_metrics is not None:
                jax.block_until_ready(last_metrics)
        per_idx_dt = (time.perf_counter() - t0) / len(idxs)
        for idx in idxs:
            call_counts[idx] += 1
            call_times[idx] += per_idx_dt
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

        # Phase 1: primary state across ALL active cascade candidates from ALL slots.
        for st_name, idxs in primary_by_state.items():
            st_preds = _run_state_batch(st_name, idxs, model_name)
            for i in idxs:
                model_preds[i][model_name] = {st_name: st_preds[i]}
                _, p_conf_f, p_oor_f, _, _, _ = plans[i]
                p_only_states = {st_name: candidate_states[i][st_name]}
                p_only_preds = {st_name: st_preds[i]}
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
                    oor = mpnn_s.checks_out_of_reach(p_oor_f, p_only_states, p_model_preds, len(models))
                    if oor:
                        out_of_reach_res[i] = tuple(oor)
                        active[i] = False

        # Phase 2: remaining states (e.g. binder_alone) strictly for surviving cascade candidates.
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

        for st_name, idxs in non_cascade_by_state.items():
            st_preds = _run_state_batch(st_name, idxs, model_name)
            for i in idxs:
                model_preds[i].setdefault(model_name, {})[st_name] = st_preds[i]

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
            failed = evaluate_design_filters(eff_conf, p_states, ordered)[0] if eff_conf else True
            if failed is not True:
                failed_conf[i] = list(failed)
                active[i] = False
                continue
            if r_oor_f and model_number < len(models):
                oor = mpnn_s.checks_out_of_reach(r_oor_f, p_states, model_preds[i], len(models))
                if oor:
                    out_of_reach_res[i] = tuple(oor)
                    active[i] = False

    ensembles = [
        mpnn_s.ValidationEnsemble(
            mpnn_s.ensemble_mean_predictions(candidate_states[i], model_preds[i]),
            model_preds[i],
            failed_conf[i],
            out_of_reach_res[i],
        )
        for i in range(n)
    ]
    return ensembles, call_counts, call_times


def redesign_and_validate_binder_batch(
    slot_specs: Sequence[PooledSlotSpec],
    structure_predictor: Any,
    mpnn_model: Any,
    *,
    is_v5p: bool | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[int, tuple[list[Any], float]] | None:
    """Pool MPNN candidate validation across ``B > 1`` TPU trajectory slots.

    Guarantees exact per-slot RNG independence (MPNN keys and validation keys
    stay strictly isolated per slot), shares one ``TrajectoryTemplateCache``
    (so matching targets compute ``hoisted_template_pair`` once across all ``B``
    slots), pools round-1+ complex and surviving ``binder_alone`` forwards, and
    honors each slot's ``enough_passing_sequences`` early-stop independently.

    Returns ``{slot_index: (kept_validated_binders, refold_elapsed_s)}``, or
    ``None`` when ineligible (caller falls back transparently to serial
    ``redesign_and_validate_binders``).
    """
    if not pooled_post_val_enabled(env):
        return None
    if len(slot_specs) <= 1 or structure_predictor is None or mpnn_model is None:
        return None
    if bool(getattr(structure_predictor, "dropout", False)):
        return None
    from bindcraft import MPNN_stage as mpnn_s, _tpu_val_batch as tvb, _tpu_val_template as tvt
    from bindcraft.campaign_log import binder_optimization, candidate_outcome, exhausted_redesign_window, redesigns_kept
    from bindcraft.campaign_output import (
        RANKING_METRIC,
        REFOLD_STAGE,
        append_campaign_metrics,
        ranking_value,
        record_redesigned_sequence,
        release_redesigned_sequence,
        stage_folder,
        target_ordered_row,
        timing_stamp,
        weighted_target_order,
    )
    from bindcraft.filters import (
        INTERFACE_PDAE_METRICS,
        _filter_pass_cache,
        binder_assembly_sequence,
        binder_chain_sequences,
        design_sequence_report,
        design_stage_filters,
        evaluate_design_filters,
        validates_unbound_binder,
    )
    from bindcraft.protein_preparation import receptor_chain_layouts
    from bindcraft.settings import DEFAULT_SETTINGS

    if not tvb.supports_batched_validation(structure_predictor):
        return None
    model_tuples = {tuple(spec.validation_models) for spec in slot_specs}
    if len(model_tuples) != 1:
        return None
    validation_models = next(iter(model_tuples))
    if not validation_models:
        return None
    try:
        from bindcraft import _cfaf2_validator

        if any(_cfaf2_validator.cfaf2_enabled(m) for m in validation_models):
            return None
    except Exception:
        pass

    prev_val_key = getattr(structure_predictor, "key", None)
    has_val_key = hasattr(structure_predictor, "key")
    prev_mpnn_key = getattr(mpnn_model, "key", None)
    has_mpnn_key = hasattr(mpnn_model, "key")
    tpu_policy = getattr(structure_predictor, "tpu_runtime_policy", None)

    @dataclasses.dataclass
    class _SlotState:
        spec: PooledSlotSpec
        settings: dict
        redesign: Any
        candidate_count: int
        kept_sequence_count: int
        accepted_sequence_limit: int
        unbound_binder: bool
        refold_folder: str | None
        val_chunk_width: int
        mpnn_key: Array
        val_key: Array
        claimed_pending: list[str]
        cand_iter: Any
        receptor_chains: Any
        target_order: Any
        accepted_binders: list[Any]
        candidate_number: int = 0
        processed: int = 0
        exhausted: bool = False
        done: bool = False
        refold_elapsed_s: float = 0.0

    states: list[_SlotState] = []
    try:
        for spec in slot_specs:
            if int(spec.design_settings.settings.get("sequence_candidates", DEFAULT_SETTINGS["sequence_candidates"])) < 1:
                return None
        for spec in slot_specs:
            settings = spec.design_settings.settings
            cand_count = int(settings.get("sequence_candidates", DEFAULT_SETTINGS["sequence_candidates"]))
            print(binder_optimization(cand_count), flush=True)
            kept_count = int(settings.get("kept_sequences", DEFAULT_SETTINGS["kept_sequences"]))
            acc_limit = int(settings.get("enough_passing_sequences", DEFAULT_SETTINGS["enough_passing_sequences"]) or cand_count)
            _vb, _raw_mode, val_chunk_w = mpnn_s.select_batched_validation_backend(cand_count, tpu_policy=tpu_policy)
            per_slot_step = max(1, min(val_chunk_w, acc_limit))
            # Restore this slot's exact key before prepare_binder_redesign (matches serial T=1).
            if has_mpnn_key:
                mpnn_model.key = spec.trajectory_random_key
            if has_val_key:
                structure_predictor.key = spec.trajectory_random_key
            redesign = mpnn_s.prepare_binder_redesign(
                spec.protein_complex,
                spec.design_settings,
                spec.binder,
                spec.target,
                spec.prediction_state,
                spec.target_states,
                spec.predicted_states,
                spec.multi_chain_binder,
                spec.binder_alone_complex,
                spec.design_pae,
                spec.trajectory_seed,
            )
            claimed_pending: list[str] = []
            states.append(
                _SlotState(
                    spec=spec,
                    settings=settings,
                    redesign=redesign,
                    candidate_count=cand_count,
                    kept_sequence_count=kept_count,
                    accepted_sequence_limit=acc_limit,
                    unbound_binder=spec.binder_alone_complex is not None or validates_unbound_binder(spec.design_settings.filters),
                    refold_folder=stage_folder(spec.project_folder, REFOLD_STAGE) if spec.project_folder else None,
                    val_chunk_width=per_slot_step,
                    mpnn_key=spec.trajectory_random_key,
                    val_key=spec.trajectory_random_key,
                    claimed_pending=claimed_pending,
                    cand_iter=None,
                    receptor_chains=receptor_chain_layouts(spec.design_settings),
                    target_order=weighted_target_order(spec.design_settings.prepared_states),
                    accepted_binders=[],
                )
            )

        prefetched_mpnn = _prefetch_pooled_mpnn_candidates(states, mpnn_model)
        for s_idx, st in enumerate(states):
            st.cand_iter = mpnn_s.distinct_sequence_candidates(
                mpnn_model, st.redesign, st.spec.protein_complex, st.spec.binder, st.candidate_count,
                st.spec.project_folder, _claimed_out=st.claimed_pending,
                _prefetched_decoded=prefetched_mpnn.get(s_idx),
            )

        with contextlib.ExitStack() as stack:
            # Share ONE TrajectoryTemplateCache across all B slots in this batch.
            stack.enter_context(tvt.trajectory_template_cache_scope(structure_predictor))

            while True:
                active_states = [
                    st for st in states
                    if not st.done and not st.exhausted
                    and st.processed < st.candidate_count
                    and len(st.accepted_binders) < st.accepted_sequence_limit
                ]
                if not active_states:
                    break

                # Pool entries: (state, cand_num, rot_state, dec_comp, des_binder, cand_seq, p_states, stage_filters)
                pool: list[tuple[_SlotState, int, str, dict[str, Any], dict[str, Any], str, dict[str, Any], dict]] = []
                recorded_flags: list[bool] = []
                try:
                    for st in active_states:
                        rem_cands = st.candidate_count - st.processed
                        rem_acc = st.accepted_sequence_limit - len(st.accepted_binders)
                        chunk_target = min(st.val_chunk_width, rem_cands, rem_acc)
                        drawn_here = 0
                        for _ in range(chunk_target):
                            if has_mpnn_key:
                                mpnn_model.key = st.mpnn_key
                            try:
                                rot_state, dec_comp, des_binder = next(st.cand_iter)
                            except StopIteration:
                                st.exhausted = True
                                break
                            finally:
                                if has_mpnn_key:
                                    st.mpnn_key = mpnn_model.key
                            st.candidate_number += 1
                            st.processed += 1
                            drawn_here += 1
                            cand_seq = (
                                st.claimed_pending[-1]
                                if st.claimed_pending
                                else (binder_assembly_sequence(des_binder, st.spec.binder) if st.spec.project_folder else "")
                            )
                            p_states = mpnn_s.candidate_validation_states(
                                st.redesign, des_binder, st.spec.binder, st.unbound_binder
                            )
                            stage_filters = design_stage_filters(
                                st.spec.design_settings, p_states, "final",
                                campaign_filters=st.spec.design_settings.filters,
                            )
                            pool.append((st, st.candidate_number, rot_state, dec_comp, des_binder, cand_seq, p_states, stage_filters))
                            recorded_flags.append(False)
                            if st.claimed_pending:
                                st.claimed_pending.pop()
                        if drawn_here == 0 and st.exhausted:
                            st.done = True

                    if not pool:
                        break

                    pool_states = [item[6] for item in pool]
                    pool_filters = [item[7] for item in pool]
                    pool_keys = [item[0].val_key for item in pool]
                    pool_primaries = [
                        item[0].spec.prediction_state if item[0].spec.prediction_state in item[6] else None
                        for item in pool
                    ]

                    round_started = time.time()
                    ensembles, call_counts, call_timings = _predict_pooled_ensembles_with_keys(
                        structure_predictor,
                        pool_states,
                        pool_keys,
                        validation_models,
                        pool_filters,
                        pool_primaries,
                        is_v5p=is_v5p,
                    )
                    round_elapsed = time.time() - round_started
                    total_timed = sum(call_timings)
                    total_calls = sum(call_counts)

                    with _filter_pass_cache():
                        for idx, (st, cand_num, rot_state, dec_comp, des_binder, cand_seq, p_states, stage_filters) in enumerate(pool):
                            if st.done:
                                continue
                            if total_timed > 0.0:
                                share = round_elapsed * (call_timings[idx] / total_timed)
                            elif total_calls > 0:
                                share = round_elapsed * (call_counts[idx] / total_calls)
                            else:
                                share = round_elapsed / len(pool)
                            st.refold_elapsed_s += share

                            ensemble = ensembles[idx]
                            predictions = ensemble.predictions
                            expected_models = len(validation_models)
                            state_model_counts = {
                                name: sum(1 for mp in ensemble.model_predictions.values() if name in mp)
                                for name in p_states
                            }
                            full_cov = {name for name, cnt in state_model_counts.items() if cnt == expected_models}
                            all_complete = expected_models > 0 and full_cov == set(p_states)
                            if not all_complete:
                                max_cov = max(state_model_counts.values(), default=0)
                                eval_names = full_cov if full_cov else {name for name, cnt in state_model_counts.items() if cnt == max_cov and cnt > 0}
                                eval_states = {name: p_states[name] for name in eval_names}
                                eval_preds = {name: predictions[name] for name in eval_names if name in predictions}
                                eval_filters = mpnn_s._evaluable_filters(stage_filters, set(eval_preds), p_states)
                            else:
                                eval_states = p_states
                                eval_preds = predictions
                                eval_filters = stage_filters
                            filter_result, metrics = evaluate_design_filters(eval_filters, eval_states, eval_preds)
                            campaign_failures = [] if filter_result is True else list(filter_result)
                            failed_filters = list(ensemble.failed_confidence)
                            for name in (*ensemble.out_of_reach, *campaign_failures):
                                if name not in failed_filters:
                                    failed_filters.append(name)
                            if not all_complete and not failed_filters:
                                failed_filters = ["incomplete_validation"]
                            metrics.update(mpnn_s.decoded_sequence_metrics(dec_comp, st.spec.binder))
                            interface_pdae_scores = {
                                name: fn(p_states, predictions, prediction_state=st.spec.prediction_state, binder=st.spec.binder, target=st.spec.target)
                                for name, fn in INTERFACE_PDAE_METRICS.items()
                            }
                            print(
                                candidate_outcome(
                                    cand_num, st.candidate_count, st.redesign.decode_source or rot_state,
                                    failed_filters, metrics, bool(st.settings.get("binder_scaffold")),
                                    tuple(st.redesign.validation_states),
                                ),
                                flush=True,
                            )
                            if st.refold_folder:
                                mpnn_s.write_refolded_candidate(
                                    st.refold_folder, f"{st.spec.design}_candidate{cand_num}",
                                    predictions, st.spec.prediction_state, failed_filters,
                                    st.settings, st.receptor_chains, st.spec.design_settings, p_states,
                                )
                            if st.spec.candidates_csv:
                                append_campaign_metrics(
                                    st.spec.candidates_csv,
                                    target_ordered_row(
                                        {
                                            "design": f"{st.spec.design}_candidate{cand_num}",
                                            "length": len(binder_chain_sequences(des_binder, st.spec.binder).split("/")[0]),
                                            "hash": st.spec.design_hash,
                                            "outcome": "rejected" if failed_filters else "passed",
                                            "failed_filters": ",".join(failed_filters),
                                            **design_sequence_report(
                                                predictions, prediction_state=st.spec.prediction_state,
                                                binder=st.spec.binder, target=st.spec.target,
                                                receptor_chains=st.receptor_chains,
                                            ),
                                            **metrics,
                                            **interface_pdae_scores,
                                            "Timing": timing_stamp(
                                                worker=os.environ.get("BINDCRAFT_WORKER_ID", "0"),
                                                start=round_started, reprediction=share,
                                            ),
                                        },
                                        st.target_order,
                                    ),
                                )
                            if st.spec.project_folder:
                                record_redesigned_sequence(
                                    st.spec.project_folder,
                                    cand_seq or binder_assembly_sequence(des_binder, st.spec.binder),
                                )
                                recorded_flags[idx] = True
                            if not failed_filters and all_complete:
                                model_metrics = mpnn_s.per_model_design_scores(
                                    stage_filters, p_states, ensemble.model_predictions,
                                    st.spec.prediction_state, st.spec.binder, st.spec.target,
                                )
                                st.accepted_binders.append(
                                    mpnn_s.ValidatedBinder(
                                        predictions, {**metrics, **interface_pdae_scores}, cand_num, model_metrics
                                    )
                                )
                                if len(st.accepted_binders) >= st.accepted_sequence_limit:
                                    st.done = True
                finally:
                    for idx, item in enumerate(pool):
                        st = item[0]
                        seq = item[5]
                        if st.spec.project_folder and seq and not recorded_flags[idx]:
                            try:
                                release_redesigned_sequence(st.spec.project_folder, seq)
                            except Exception:
                                pass
                    for st in states:
                        if st.spec.project_folder and st.claimed_pending:
                            to_rel = list(st.claimed_pending)
                            st.claimed_pending.clear()
                            for seq in to_rel:
                                try:
                                    release_redesigned_sequence(st.spec.project_folder, seq)
                                except Exception:
                                    pass

        results: dict[int, tuple[list[Any], float]] = {}
        for st in states:
            kept = sorted(
                st.accepted_binders,
                key=lambda candidate: -ranking_value(candidate.metrics, RANKING_METRIC),
            )[:st.kept_sequence_count]
            if st.candidate_number < st.candidate_count and len(st.accepted_binders) < st.accepted_sequence_limit:
                print(exhausted_redesign_window(st.candidate_number, st.candidate_count), flush=True)
            print(
                redesigns_kept(
                    tuple((c.candidate_number, ranking_value(c.metrics, RANKING_METRIC)) for c in kept),
                    len(st.accepted_binders), st.candidate_count, RANKING_METRIC,
                ),
                flush=True,
            )
            results[st.spec.slot_index] = (kept, st.refold_elapsed_s)
        return results
    finally:
        for st in states:
            if st.spec.project_folder and st.claimed_pending:
                for seq in st.claimed_pending:
                    try:
                        release_redesigned_sequence(st.spec.project_folder, seq)
                    except Exception:
                        pass
                st.claimed_pending.clear()
        if has_val_key:
            structure_predictor.key = prev_val_key
        if has_mpnn_key:
            mpnn_model.key = prev_mpnn_key
