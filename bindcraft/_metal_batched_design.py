# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
# Governed by the Ariax Bio Source-Available License 1.1 (see LICENSE).

"""Native ``T``-batched multi-trajectory design engine (``T in {2, 4, 6, 8}``).

Runs ``T`` independent trajectories of identical padded complex shape and loss
signature simultaneously through a single ``jax.jit(jax.vmap(...))``-compiled
gradient function (for ``screen``/``refine``/``anneal``/``harden``) and a
single ``jax.jit(jax.vmap(...))``-compiled forward predictor (for ``mutate``
and gate draws).

Key invariants:
  * **1x weight bandwidth & T-x dispatch amortization**: ``model_parameters``
    and static target/template arrays are broadcast via ``in_axes=None`` across
    all ``T`` trajectories.
  * **Deterministic shared per-round model schedule**: all ``T`` trajectories in
    a batch evaluate the same AF2 design model on round ``r`` using balanced
    permutations of the configured design models seeded from ``campaign_seed``
    (zero bubbles, strictly unbiased frequency across models). The runner
    advances its cursor across batches so consecutive batches draw distinct
    permutations rather than repeating the same schedule. Gate draws sample
    models independently per slot and draw (matching serial
    ``gate_predictions``).
  * **100% independent per-trajectory state**: each slot ``t in [0..T-1]``
    owns its own PRNG key (split independently per round), binder sequence
    logits, optax optimizer state, best-round tracking, ``SemigreedySequenceSampler``,
    early-exit checkpoint history, and ``TrajectoryRecorder``.
  * **Isolated non-finite & inactive slot masking**: a NaN/Inf loss or gradient
    in slot ``t`` (or early-exit / partial-batch padding) only freezes slot
    ``t``'s logits, optimizer state, and best-round snapshot without affecting
    any other slot ``t' != t``.
  * **Native-batched Metal FFI gating**: ``TC2_METAL_DESIGN_BATCH_SIZE=auto``
    activates ``T=4`` (``N <= 256``) or ``T=2`` (``257 <= N <= 384``) only on
    ``>= 64 GiB`` Metal Macs whose loaded plugin advertises capability bit
    ``0x80`` (staying safely at ``1`` on legacy ``fbc4``/``fbc6``). Explicit
    ``TC2_METAL_DESIGN_BATCH_SIZE=2|4|6|8`` always overrides for benchmarking.
"""
from __future__ import annotations

from bindcraft._engine import metal as metal_engine
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import math
import os
import threading
import time
from typing import Any
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import Array

from bindcraft.campaign_log import hallucination_successful, stage_outcome
from bindcraft.loss import (
    DesignLoss,
    compiled_weighted_design_loss,
    frozen_interface_arguments,
    induced_fit_hinge_names,
    renamed_loss_name,
    renamed_state_losses,
    weighted_design_loss,
)
from bindcraft.prediction import (
    collect_shared_chains,
    concatenate_chain_arrays,
    split_residue_arrays_by_chain,
    update_shared_sequences,
)
from bindcraft.protein import (
    BINDER_ALONE,
    Protein,
    ProteinStates,
    ResidueFlags,
    StructurePrediction,
    StructurePredictions,
    has_residue_flag,
)
from bindcraft.sequence_optimization import (
    LogitSequenceOptimizer,
    OMITTED_AMINO_ACID_LOGIT,
    OneHotSequenceOptimizer,
    SemigreedySequenceSampler,
    SequenceAnnealingOptimizer,
    SequenceOptimizer,
    _sum_state_gradients,
    normalize_sequence_gradient,
    omitted_amino_acid_mask,
)
from bindcraft.settings import (
    DEFAULT_SETTINGS,
    design_stage_rounds,
    merged_gradient_sequence_updates,
)
from bindcraft.trajectory import STAGE_NAMES, TrajectoryState, judge_stage, transfer_binder_sequences

from bindcraft._engine.metal import (
    ENV_DESIGN_SLOT_COMPACT,
    ENV_NATIVE_BATCHED_FFI,
    ENV_TRUNK_TIER,
    caps_has_evo_trunk_grad,
    caps_has_governor_trunk,
)

# Native T-batched Metal FFI capability bit advertised by compatible Metal plugins.
CAP_NATIVE_BATCHED_FFI = 0x80
ENV_METAL_DESIGN_BATCH_SIZE = "TC2_METAL_DESIGN_BATCH_SIZE"
ENV_METAL_BATCHED_FUSED_STEP = "TC2_METAL_BATCHED_FUSED_STEP"
ENV_METAL_BATCHED_MUTATE = "TC2_METAL_BATCHED_MUTATE"
ENV_METAL_GROUPED_GATE_DRAWS = "TC2_METAL_GROUPED_GATE_DRAWS"
ENV_METAL_PAD_SINGLETON_GATE = "TC2_METAL_PAD_SINGLETON_GATE"
ENV_METAL_RUNNER_CACHE_MAX = "TC2_METAL_RUNNER_CACHE_MAX"
ENV_METAL_DESIGN_SLOT_COMPACT = ENV_DESIGN_SLOT_COMPACT
ENV_METAL_STRIP_BEST_DISTOGRAM = "TC2_METAL_STRIP_BEST_DISTOGRAM"
ENV_METAL_ASYNC_STEP_WINDOW = "TC2_METAL_ASYNC_STEP_WINDOW"
SUPPORTED_BATCH_SIZES: tuple[int, ...] = (1, 2, 4, 6, 8)
_CANONICAL_COMPACT_WIDTHS: tuple[int, ...] = (1, 2, 4, 8)
_MAX_FUSED_STEP_CACHE = 32
_DEFAULT_RUNNER_CACHE_MAX = 16
# Multi-SKU unified-memory admission thresholds (GiB):
#   * < 34 GiB (16-24 GiB Macs): stay at T=1.
#   * 34..60 GiB (36-48 GiB Macs): unlock T=2 for N <= 256 when governor+native trunk grad are active.
#   * >= 60 GiB (64+ GiB Macs): T=4 for N <= 256, T=2 for 257..384.
#   * N > 384 (e.g. medium_457 N=480): kept at T=1 by default — measured
#     T=1 3630.6 ms/traj/step (51.871 GiB) vs T=2 3547.8 ms/traj/step (63.306 GiB, 1.023x,
#     pageout_delta=34 under --strict-pageouts). Explicit =2 still requires >= 72 GiB free.
AUTO_MIN_RAM_GIB = 34.0
AUTO_HIGH_RAM_GIB = 60.0
AUTO_HIGH_MEM_T2_RAM_GIB = 90.0
AUTO_PRESSURE_WARN_MAX_BATCH = 2
# Calibrated on M5 Max 128 GB (pdl1_fixed N=192 dr=True):
#   T=1: 719.9 ms/traj/step, 16.72 GiB peak phys
#   T=2: 589.5 ms/traj/step, 30.88 GiB peak phys (1.221x vs T=1)
#   T=4: 546.7 ms/traj/step, 56.43 GiB peak phys (1.317x vs T=1, 1.078x vs T=2)
# Re-calibrated with native Metal trunk gradients (TC2_METAL_TRUNK_TIER=3, caps=0x5ffbff,
# pdl1_fixed N=192 dr=True, rotating model_1/2_multimer_v3):
#   T=1: 449.32 ms/traj/step, 11.555 GiB peak phys (-5.16 GiB vs baseline)
#   T=2: 419.45 ms/traj/step, 19.198 GiB peak phys (-11.68 GiB vs baseline, 1.071x vs T=1)
#   T=4: 428.92 ms/traj/step median (418.08 ms unthrottled early), 34.578 GiB peak phys (-21.85 GiB vs baseline)
#   ABBA geomean (under multi-lane thermal load): T=2 545.1 vs T=4 507.3 ms/traj/step.
#   T=2 vs T=4 cool delta is 2.21% median (-0.45% unthrottled), below the >= 3% rule -> keep T=4 default.
# Mid-RAM calibration: pdl1_n192 T=2 peak phys=17.100 GiB (495.9 ms/traj/step)
# -> 22.0 GiB free-RAM floor leaves +4.9 GiB safety margin on 36-48 GiB Macs.
AUTO_LOW_AVAIL_GIB_T1 = 36.0
AUTO_LOW_AVAIL_GIB_T2 = 64.0
AUTO_LOW_AVAIL_GIB_T1_T3TM = 28.0
AUTO_LOW_AVAIL_GIB_T2_T3TM = 48.0
AUTO_MID_RAM_LOW_AVAIL_GIB_T2 = 22.0
AUTO_HIGH_MEM_T2_LOW_AVAIL_GIB = 72.0
AUTO_T4_MAX_LEN = 256
AUTO_T2_MAX_LEN = 384
AUTO_T2_HIGH_MEM_MAX_LEN = 384
_ORIG_COMPILED_WEIGHTED_DESIGN_LOSS = compiled_weighted_design_loss
_TRUE_VALUES = frozenset({"1", "true", "t", "yes", "y", "on"})

_FALSE_VALUES = frozenset({"0", "false", "f", "no", "n", "off"})

# Match AlphaFoldDesignModel._compiled_sequence_gradients (12 args):
#   (model_parameters, key, sequences, state_templates, reference_templates,
#    weights, frozen_interfaces, dropout, softmax_weight, one_hot_weight,
#    temperature, logit_scale)
_GRAD_BASE_IN_AXES = [None, 0, 0, None, None, None, None, None, None, None, None, None]

# Match AlphaFoldDesignModel._compiled_complex_prediction (16 args):
#   (model_parameters, key, sequence, atoms, atom_mask, residue_index, asym_id,
#    entity_id, interface_asym_id, seq_mask, flags, dropout, softmax_weight,
#    one_hot_weight, temperature, logit_scale)
_PREDICT_STATIC_IN_AXES = (
    None, 0, 0, None, None, None, None, None, None, None, None, None, None, None, None, None
)
_PREDICT_BATCHED_STATIC_IN_AXES = (
    None, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, None, None, None, None, None
)
_PREDICT_DYNAMIC_SCALARS_IN_AXES = (
    None, 0, 0, None, None, None, None, None, None, None, None, None, 0, 0, 0, 0
)
_PREDICT_BATCHED_STATIC_DYNAMIC_SCALARS_IN_AXES = (
    None, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, None, 0, 0, 0, 0
)


def caps_has_native_batched_ffi(caps: int) -> bool:
    """Return True when a MetalJAX plugin advertises native T-batched FFI (``caps & 0x80``)."""
    return bool(int(caps) & CAP_NATIVE_BATCHED_FFI)


def batched_fused_step_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True when the single-JIT fused T-batched design step is enabled (default-ON)."""
    environ = os.environ if env is None else env
    raw = str(environ.get(ENV_METAL_BATCHED_FUSED_STEP, "")).strip().lower()
    if not raw:
        return True
    return raw not in _FALSE_VALUES


def batched_mutate_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True when on-device T=B batched Stage-4 mutate loss/selection/proposal is enabled (default-ON)."""
    environ = os.environ if env is None else env
    raw = str(environ.get(ENV_METAL_BATCHED_MUTATE, "")).strip().lower()
    if not raw:
        return True
    return raw not in _FALSE_VALUES


def grouped_gate_draws_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True when Stage-4 gate_draws group active slots by drawn model (default-ON)."""
    environ = os.environ if env is None else env
    raw = str(environ.get(ENV_METAL_GROUPED_GATE_DRAWS, "")).strip().lower()
    if not raw:
        return True
    return raw not in _FALSE_VALUES


def pad_singleton_gate_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True when sub-batch gate groups pad up to T=B (default-OFF; opt-in via =1).

    Empirical measurements (pdl1_fixed T=4, N=192): padding size-1/size-2 gate
    groups to T=4 wasted 2x-4x Metal forward FLOPs (pad1=3961/5034 ms vs T=1=2161/2246 ms;
    cold T=1 compile was only ~303 ms).
    """
    environ = os.environ if env is None else env
    raw = str(environ.get(ENV_METAL_PAD_SINGLETON_GATE, "")).strip().lower()
    if not raw:
        return False
    return raw not in _FALSE_VALUES


def _max_runner_cache_entries(env: Mapping[str, str] | None = None) -> int:
    environ = os.environ if env is None else env
    raw = str(environ.get(ENV_METAL_RUNNER_CACHE_MAX, "")).strip()
    if not raw:
        return _DEFAULT_RUNNER_CACHE_MAX
    val = int(raw)
    if val < 1:
        raise ValueError(f"Invalid {ENV_METAL_RUNNER_CACHE_MAX}={raw!r}; must be >= 1.")
    return val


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


def design_slot_compact_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True when stage-boundary active-slot compaction is enabled (default-ON, opt-out=0)."""
    environ = os.environ if env is None else env
    raw = str(environ.get(ENV_METAL_DESIGN_SLOT_COMPACT, "")).strip().lower()
    if not raw:
        return True
    return raw not in _FALSE_VALUES


def strip_best_distogram_enabled(
    env: Mapping[str, str] | None = None,
    *,
    is_metal: bool | None = None,
) -> bool:
    """Return True when ``distogram`` is stripped before ``best_preds_b`` selection.

    Default-ON on Metal (opt-out via ``TC2_METAL_STRIP_BEST_DISTOGRAM=0``); explicit
    ``=1`` opts in on non-Metal backends for testing/verification.
    """
    environ = os.environ if env is None else env
    raw = str(environ.get(ENV_METAL_STRIP_BEST_DISTOGRAM, "")).strip().lower()
    if raw:
        return raw not in _FALSE_VALUES
    if is_metal is None:
        try:
            return bool(metal_engine.is_metal_backend())
        except Exception:
            return False
    return bool(is_metal)


def async_step_window_size(env: Mapping[str, str] | None = None) -> int:
    """Return explicit async step drain window for debugging/ABBA (``0`` = full-stage async).

    ``run_gradient_stage`` already executes steps asynchronously without per-step
    ``device_get(loss_b)``; setting ``TC2_METAL_ASYNC_STEP_WINDOW=1`` forces a
    per-step host sync solely as an opt-out/ABBA baseline.
    """
    environ = os.environ if env is None else env
    raw = str(environ.get(ENV_METAL_ASYNC_STEP_WINDOW, "")).strip().lower()
    if not raw or raw == "auto":
        return 0
    val = int(raw)
    if val < 0:
        raise ValueError(f"Invalid {ENV_METAL_ASYNC_STEP_WINDOW}={raw!r}; must be >= 0.")
    return val


def _strip_best_distogram(
    pred_arrays_b: dict[str, tuple[Any, Any, dict[str, Any]]],
) -> dict[str, tuple[Any, Any, dict[str, Any]]]:
    """Omit ``distogram`` logits from each state's metrics dict (leaves input untouched)."""
    return {
        state_name: (pos, mask, {k: v for k, v in metrics.items() if k != "distogram"})
        for state_name, (pos, mask, metrics) in pred_arrays_b.items()
    }


def canonical_compact_batch_size(active_count: int, current_batch_size: int) -> int:
    """Return smallest supported canonical width >= ``active_count``, capped at ``current_batch_size``.

    Keeps the JIT cache compact: e.g. ``T=4`` compacts ``2`` survivors to ``T=2``
    and ``1`` survivor to ``T=1``, while ``3`` survivors stay at ``T=4`` (no ``T=3`` compile),
    and ``T=8`` keeps ``5`` survivors at ``T=8`` (no extra ``T=6`` compile unless started at ``T=6``).
    """
    k = int(active_count)
    cur = int(current_batch_size)
    if k <= 0 or k >= cur:
        return cur
    widths = _CANONICAL_COMPACT_WIDTHS if cur in _CANONICAL_COMPACT_WIDTHS else SUPPORTED_BATCH_SIZES
    return min((w for w in widths if k <= w <= cur), default=cur)


def parse_design_batch_size_env(env: Mapping[str, str] | None = None) -> int | str:
    """Parse ``TC2_METAL_DESIGN_BATCH_SIZE`` returning ``'auto'`` or ``1|2|4|6|8``."""
    environ = os.environ if env is None else env
    raw = str(environ.get(ENV_METAL_DESIGN_BATCH_SIZE, "")).strip().lower()
    if not raw or raw == "auto":
        return "auto"
    if raw in _FALSE_VALUES:
        return 1
    try:
        parsed = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid {ENV_METAL_DESIGN_BATCH_SIZE}={raw!r}; expected 'auto' or one of {SUPPORTED_BATCH_SIZES}."
        ) from exc
    if parsed not in SUPPORTED_BATCH_SIZES:
        raise ValueError(
            f"Invalid {ENV_METAL_DESIGN_BATCH_SIZE}={parsed}; expected 'auto' or one of {SUPPORTED_BATCH_SIZES}."
        )
    return parsed


def _default_system_ram_gib() -> float | None:
    try:
        from bindcraft import design_workers
        total_gib, _avail_gib = design_workers._total_and_available_ram_gib()
        return total_gib
    except Exception:
        return None


def _default_live_memory_pressure() -> tuple[float | None, int]:
    """Return ``(effective_available_gib, pressure_level)`` using reclaim-aware Metal memory policy."""
    budget_gib: float | None = None
    try:
        budget_bytes = metal_engine.memory_budget_bytes()
        if budget_bytes and budget_bytes > 0:
            budget_gib = float(budget_bytes) / float(1 << 30)
    except Exception:
        budget_gib = None

    live_avail_gib: float | None = None
    pressure = 1
    try:
        from bindcraft._engine.metal import memory as mem_policy
        snap = mem_policy.query_unified_memory()
        pressure = int(getattr(snap, "pressure_level", 1) or 1)
        total_bytes = int(getattr(snap, "total_bytes", 0) or 0)
        if total_bytes > 0:
            claimed_bytes = int(getattr(snap, "claimed_bytes", 0) or 0)
            live_avail_gib = float(max(0, total_bytes - claimed_bytes)) / float(1 << 30)
    except Exception:
        pass

    if budget_gib is not None and live_avail_gib is not None:
        avail_gib: float | None = min(budget_gib, live_avail_gib)
    elif live_avail_gib is not None:
        avail_gib = live_avail_gib
    else:
        avail_gib = budget_gib
    return avail_gib, pressure


def _deterministic_batch_seed(base_seed: int, batch_identity: int | str | Sequence[int]) -> int:
    """Hash ``(base_seed, batch_identity)`` deterministically across restarts and PYTHONHASHSEED."""
    if isinstance(batch_identity, (int, str)):
        ident_str = str(batch_identity)
    else:
        ident_str = ",".join(str(int(v)) for v in batch_identity)
    digest = hashlib.blake2b(f"{int(base_seed)}:{ident_str}".encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "little")


def _prng_supports_key_vmap(key: Array) -> bool:
    """Return False for non-Threefry PRNG impls (e.g. rbg/unsafe_rbg) unsafe under outer key vmap."""
    try:
        if hasattr(jax.dtypes, "prng_key") and jnp.issubdtype(key.dtype, jax.dtypes.prng_key) and hasattr(jax.random, "key_impl"):
            impl = jax.random.key_impl(key)
            name = str(getattr(impl, "name", impl)).lower()
        else:
            name = str(jax.config.jax_default_prng_impl).lower()
    except Exception:
        return False
    return "rbg" not in name


def _use_t3_headroom_for_caps(
    caps: int,
    n_res: int,
    environ: Mapping[str, str],
    *,
    fast_kernels: bool = True,
    use_cueq: bool = False,
    native_trunk_grad_enabled: bool | None = None,
    caps_was_live: bool = False,
) -> bool:
    """Return True only when governor trunk AND native gradient execution are enabled."""
    if not fast_kernels or use_cueq:
        return False
    if str(environ.get("BC2_FAST_KERNELS", "")).strip().lower() in _FALSE_VALUES:
        return False
    if n_res > AUTO_T4_MAX_LEN or not caps_has_governor_trunk(caps):
        return False
    trunk_tier_raw = str(environ.get(ENV_TRUNK_TIER, "")).strip().lower()
    allow_auto_t4 = (
        str(environ.get("METALJAX_EVO_TRUNK_ALLOW_AUTO_T4", "")).strip().lower()
        in _TRUE_VALUES
    )
    if trunk_tier_raw not in ("", "auto", "3") or allow_auto_t4:
        return False
    if str(environ.get("TC2_METAL_TRUNK_GRAD", "")).strip().lower() in _FALSE_VALUES:
        return False
    if str(environ.get("TC2_METAL_TRUNK_T0", "")).strip().lower() in _FALSE_VALUES:
        return False
    if str(environ.get(ENV_NATIVE_BATCHED_FFI, "")).strip().lower() in _FALSE_VALUES:
        return False
    if native_trunk_grad_enabled is not None:
        return bool(native_trunk_grad_enabled)
    if caps_was_live:
        return caps_has_evo_trunk_grad(caps)
    return True


def _apply_headroom_and_pressure_clamp(
    width: int,
    *,
    n_res: int | None,
    system_ram_gib: float | None,
    available_ram_gib: float | None,
    pressure_level: int,
    use_t3_headroom: bool,
    explicit: bool = False,
) -> int:
    """Clamp ``width`` down along ``SUPPORTED_BATCH_SIZES`` under memory pressure or low headroom."""
    cur = int(width)
    if cur <= 1:
        return 1
    orig = cur
    reason: str | None = None
    if int(pressure_level) >= 4:
        cur = 1
        reason = f"critical memory pressure (level={pressure_level})"
    elif int(pressure_level) >= 2 and cur > AUTO_PRESSURE_WARN_MAX_BATCH:
        cur = AUTO_PRESSURE_WARN_MAX_BATCH
        reason = f"elevated memory pressure (level={pressure_level})"
    if cur > 1 and (available_ram_gib is None or not math.isfinite(float(available_ram_gib))):
        # Fail closed when live available-RAM telemetry is unavailable unless explicitly overridden.
        cur = 1
        reason = "missing available RAM telemetry"
    elif cur > 1 and available_ram_gib is not None:
        avail = float(available_ram_gib)
        sys_ram = float(system_ram_gib) if (system_ram_gib is not None and math.isfinite(float(system_ram_gib))) else None
        if n_res is not None and n_res > AUTO_T2_MAX_LEN:
            if avail < AUTO_HIGH_MEM_T2_LOW_AVAIL_GIB:
                cur = 1
                reason = f"low available RAM ({avail:.1f} GiB < {AUTO_HIGH_MEM_T2_LOW_AVAIL_GIB:.1f} GiB) for N={n_res}"
            elif cur > 2:
                cur = 2
                reason = f"width capped at T=2 for N={n_res}"
        elif n_res is not None and n_res > AUTO_T4_MAX_LEN:
            # T=2 at 257..384 requires ~49.4 GiB pair tape alone even with native trunk gradients.
            if avail < AUTO_LOW_AVAIL_GIB_T2:
                cur = 1
                reason = f"low available RAM ({avail:.1f} GiB < {AUTO_LOW_AVAIL_GIB_T2:.1f} GiB) for N={n_res}"
            elif cur > 2:
                cur = 2
                reason = f"width capped at T=2 for N={n_res}"
        elif sys_ram is not None and sys_ram < AUTO_HIGH_RAM_GIB:
            # 36-48 GiB Macs: only allow T=2 with native trunk gradient headroom.
            if not use_t3_headroom:
                cur = 1
                reason = "36-48 GiB Mac requires active native Metal trunk gradient support for T>1"
            elif avail < AUTO_MID_RAM_LOW_AVAIL_GIB_T2:
                cur = 1
                reason = f"low available RAM ({avail:.1f} GiB < {AUTO_MID_RAM_LOW_AVAIL_GIB_T2:.1f} GiB) on {sys_ram:.0f} GiB Mac"
            elif cur > 2:
                cur = 2
                reason = f"width capped at T=2 on {sys_ram:.0f} GiB Mac"
        else:
            low_t1 = AUTO_LOW_AVAIL_GIB_T1_T3TM if use_t3_headroom else AUTO_LOW_AVAIL_GIB_T1
            low_t2 = AUTO_LOW_AVAIL_GIB_T2_T3TM if use_t3_headroom else AUTO_LOW_AVAIL_GIB_T2
            if avail < low_t1:
                cur = 1
                reason = f"low available RAM ({avail:.1f} GiB < {low_t1:.1f} GiB)"
            elif avail < low_t2 and cur > 2:
                cur = 2
                reason = f"moderate available RAM ({avail:.1f} GiB < {low_t2:.1f} GiB)"
    cur = max((b for b in SUPPORTED_BATCH_SIZES if b <= cur), default=1)
    if explicit and cur < orig and reason is not None:
        warnings.warn(
            f"Backing off explicit {ENV_METAL_DESIGN_BATCH_SIZE}={orig} to T={cur}: {reason}.",
            RuntimeWarning,
            stacklevel=3,
        )
    return cur


def backoff_batch_width_for_pressure(
    current_width: int,
    padded_len: int | None = None,
    *,
    caps: int | None = None,
    system_ram_gib: float | None = None,
    available_ram_gib: float | None = None,
    pressure_level: int | None = None,
    fast_kernels: bool = True,
    use_cueq: bool = False,
    native_trunk_grad_enabled: bool | None = None,
    env: Mapping[str, str] | None = None,
) -> int:
    """Step a running batched width down (e.g. ``4 -> 2 -> 1``) when memory headroom drops."""
    cur = int(current_width)
    if cur <= 1:
        return 1
    environ = os.environ if env is None else env
    caps_was_live = False
    if caps is None:
        if not metal_engine.metal_native_available():
            return 1
        caps = metal_engine.kernels.metal_plugin_capabilities()
        caps_was_live = True
    if system_ram_gib is None:
        system_ram_gib = _default_system_ram_gib()
    live_avail = available_ram_gib
    live_pressure = pressure_level
    if live_avail is None and live_pressure is None:
        live_avail, live_pressure = _default_live_memory_pressure()
    elif live_pressure is None:
        live_pressure = 1
    n_res = int(padded_len) if padded_len is not None else None
    use_t3 = _use_t3_headroom_for_caps(
        int(caps),
        n_res if n_res is not None else 0,
        environ,
        fast_kernels=fast_kernels,
        use_cueq=use_cueq,
        native_trunk_grad_enabled=native_trunk_grad_enabled,
        caps_was_live=caps_was_live,
    )
    return _apply_headroom_and_pressure_clamp(
        cur,
        n_res=n_res,
        system_ram_gib=system_ram_gib,
        available_ram_gib=live_avail,
        pressure_level=int(live_pressure),
        use_t3_headroom=use_t3,
        explicit=False,
    )


def resolve_metal_design_batch_size(
    padded_len: int | None = None,
    *,
    is_metal: bool | None = None,
    caps: int | None = None,
    system_ram_gib: float | None = None,
    available_ram_gib: float | None = None,
    pressure_level: int | None = None,
    remaining_trajectories: int | None = None,
    variable_length: bool = False,
    fast_kernels: bool = True,
    native_trunk_grad_enabled: bool | None = None,
    enforce_explicit_safety: bool = True,
    env: Mapping[str, str] | None = None,
) -> int:
    """Resolve effective ``T``-batched trajectory design width (1 = serial).

    Policy for ``TC2_METAL_DESIGN_BATCH_SIZE``:
      * Explicit ``1|2|4|6|8`` (or ``0|off|false`` -> ``1``): respects hard safety
        guards (native batched capability, system RAM floor, live headroom, OS
        memory pressure) and backs off cleanly with a warning.
      * Unset / ``auto``:
          - ``< 34 GiB`` (16-24 GiB Macs): ``1`` (serial).
          - ``34..60 GiB`` (36-48 GiB Macs): ``2`` for ``N <= 256`` only when
            governor + native trunk grad are enabled and live headroom passes.
          - ``>= 60 GiB`` (64+ GiB Macs): ``4`` for ``N <= 256`` and ``2`` for
            ``257 <= N <= 384`` when ``caps & 0x80`` and live headroom passes.
          - ``N > 384``: stays ``1`` by default (explicit ``=2`` requires ``>= 72 GiB`` free).
        Note: explicit ``caps=...`` callers without ``native_trunk_grad_enabled``
        keep backward compatibility with unit tests that pass minimal
        bitmasks; live ``caps is None`` queries require ``CAP_FBC10_EVO_TRUNK_GRAD``
        (``0x8000``) alongside ``CAP_FBC11_GOVERNOR_TRUNK`` (``0x40000``).
    """
    environ = os.environ if env is None else env
    choice = parse_design_batch_size_env(environ)
    n_res = int(padded_len) if padded_len is not None else None
    if isinstance(choice, int):
        if choice <= 1 or not enforce_explicit_safety:
            return choice
        if is_metal is None:
            is_metal = metal_engine.is_metal_backend()
        caps_was_live = False
        if is_metal or caps is not None:
            if caps is None:
                if not metal_engine.metal_native_available():
                    caps = 0
                else:
                    caps = metal_engine.kernels.metal_plugin_capabilities()
                    caps_was_live = True
            if not caps_has_native_batched_ffi(caps) or (
                str(environ.get(ENV_NATIVE_BATCHED_FFI, "")).strip().lower() in _FALSE_VALUES
            ):
                warnings.warn(
                    f"Backing off explicit {ENV_METAL_DESIGN_BATCH_SIZE}={choice} to T=1: "
                    f"native batched FFI unavailable (caps={hex(int(caps))}).",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return 1
        sys_ram = system_ram_gib
        if sys_ram is None and is_metal:
            sys_ram = _default_system_ram_gib()
        if sys_ram is not None and (not math.isfinite(float(sys_ram)) or float(sys_ram) < AUTO_MIN_RAM_GIB):
            warnings.warn(
                f"Backing off explicit {ENV_METAL_DESIGN_BATCH_SIZE}={choice} to T=1: "
                f"system RAM ({sys_ram} GiB) below safe batched floor ({AUTO_MIN_RAM_GIB:.0f} GiB).",
                RuntimeWarning,
                stacklevel=2,
            )
            return 1
        live_avail = available_ram_gib
        live_pressure = pressure_level
        if is_metal and live_avail is None and live_pressure is None:
            live_avail, live_pressure = _default_live_memory_pressure()
        elif live_pressure is None:
            live_pressure = 1
        use_t3_headroom = False
        if caps is not None:
            use_t3_headroom = _use_t3_headroom_for_caps(
                int(caps),
                n_res if n_res is not None else 0,
                environ,
                fast_kernels=fast_kernels,
                native_trunk_grad_enabled=native_trunk_grad_enabled,
                caps_was_live=caps_was_live,
            )
        return _apply_headroom_and_pressure_clamp(
            choice,
            n_res=n_res,
            system_ram_gib=sys_ram,
            available_ram_gib=live_avail,
            pressure_level=int(live_pressure),
            use_t3_headroom=use_t3_headroom,
            explicit=True,
        )

    if remaining_trajectories is not None and int(remaining_trajectories) <= 1:
        return 1

    if is_metal is None:
        is_metal = metal_engine.is_metal_backend()
    if not is_metal or not fast_kernels or variable_length:
        return 1

    caps_was_live = False
    if caps is None:
        if not metal_engine.metal_native_available():
            return 1
        caps = metal_engine.kernels.metal_plugin_capabilities()
        caps_was_live = True
    if not caps_has_native_batched_ffi(caps):
        return 1
    if str(environ.get(ENV_NATIVE_BATCHED_FFI, "")).strip().lower() in _FALSE_VALUES:
        return 1

    if system_ram_gib is None:
        system_ram_gib = _default_system_ram_gib()
    if system_ram_gib is None or not math.isfinite(float(system_ram_gib)) or float(system_ram_gib) < AUTO_MIN_RAM_GIB:
        return 1

    if n_res is None or n_res <= 0:
        return 1
    sys_ram = float(system_ram_gib)
    use_t3_headroom = _use_t3_headroom_for_caps(
        int(caps),
        n_res,
        environ,
        fast_kernels=fast_kernels,
        native_trunk_grad_enabled=native_trunk_grad_enabled,
        caps_was_live=caps_was_live,
    )
    if sys_ram < AUTO_HIGH_RAM_GIB:
        # 36-48 GiB Macs: unlock T=2 for N <= 256 only with native trunk gradient headroom.
        if n_res <= AUTO_T4_MAX_LEN and use_t3_headroom:
            width = 2
        else:
            return 1
    elif n_res <= AUTO_T4_MAX_LEN:
        width = 4
    elif n_res <= AUTO_T2_MAX_LEN:
        width = 2
    elif sys_ram >= AUTO_HIGH_MEM_T2_RAM_GIB and n_res <= AUTO_T2_HIGH_MEM_MAX_LEN:
        width = 2
    else:
        return 1

    # Query live reclaim-aware memory headroom / OS pressure when not explicitly supplied.
    live_avail = available_ram_gib
    live_pressure = pressure_level
    if live_avail is None and live_pressure is None:
        live_avail, live_pressure = _default_live_memory_pressure()
    elif live_pressure is None:
        live_pressure = 1
    width = _apply_headroom_and_pressure_clamp(
        width,
        n_res=n_res,
        system_ram_gib=sys_ram,
        available_ram_gib=live_avail,
        pressure_level=int(live_pressure),
        use_t3_headroom=use_t3_headroom,
        explicit=False,
    )
    if width <= 1:
        return 1

    if remaining_trajectories is not None:
        cap = min(width, max(1, int(remaining_trajectories)))
        width = max((b for b in SUPPORTED_BATCH_SIZES if b <= cap), default=1)
    return width


def _betasheet_reopt_changes_budget(settings: Mapping[str, Any]) -> bool:
    raw_trigger = settings.get("betasheet_reopt_trigger")
    trigger = float(DEFAULT_SETTINGS["betasheet_reopt_trigger"] if raw_trigger is None else raw_trigger)
    if trigger >= 1.0:
        return False
    raw_refine = settings.get("betasheet_reopt_extra_refine_steps")
    extra_refine = int(DEFAULT_SETTINGS["betasheet_reopt_extra_refine_steps"] if raw_refine is None else raw_refine)
    raw_anneal = settings.get("betasheet_reopt_extra_anneal_steps")
    extra_anneal = int(DEFAULT_SETTINGS["betasheet_reopt_extra_anneal_steps"] if raw_anneal is None else raw_anneal)
    raw_recycles = settings.get("betasheet_reopt_recycles")
    design_recycles = int(settings.get("design_recycles", DEFAULT_SETTINGS["design_recycles"]))
    target_recycles = design_recycles if raw_recycles is None else int(raw_recycles)
    return extra_refine != 0 or extra_anneal != 0 or target_recycles != design_recycles


def can_batch_campaign_settings(settings: Mapping[str, Any], design_settings: Any) -> bool:
    """Return True when campaign settings support lockstep ``T``-batched design."""
    from bindcraft.af2 import _settings_variable_length
    from bindcraft.protein_preparation import crops_a_disordered_target

    if _settings_variable_length(dict(settings)):
        return False
    prepared_states = tuple(getattr(design_settings, "prepared_states", ()))
    if len(prepared_states) != 1 or getattr(prepared_states[0], "objective", "target") != "target":
        return False
    if crops_a_disordered_target(design_settings):
        return False
    if settings.get("forced_targeting") or settings.get("binder_shapes"):
        return False
    if settings.get("weights_induced_fit_interface") or settings.get("weights_fold_switching"):
        return False
    if settings.get("paratope_conformations"):
        return False
    if _betasheet_reopt_changes_budget(settings):
        return False
    for key, val in settings.items():
        if key.startswith("weights_") and isinstance(val, (list, tuple)):
            return False
    return True


def build_shared_model_schedule(
    models: Sequence[str],
    total_rounds: int,
    *,
    seed: int = 0,
    key: Array | None = None,
) -> tuple[str, ...]:
    """Build a deterministic shared per-round AF2 model schedule for a batch.

    Every block of ``len(models)`` consecutive rounds is a seeded permutation of
    all configured design models, guaranteeing:
      * 100% full ``T``-wide batch utilization on every round (zero bubbles),
      * strictly unbiased model frequency across the configured pool (counts
        differ by at most 1 across models for any ``total_rounds``), and
      * determinism from ``campaign_seed`` (or ``key``).
    """
    pool = tuple(models)
    if not pool:
        raise ValueError("models must be non-empty")
    rounds = max(0, int(total_rounds))
    if rounds == 0:
        return ()
    if len(pool) == 1:
        return pool * rounds
    if key is not None:
        seed_val = int(jax.random.randint(key, (), 0, 2**31 - 1))
    else:
        seed_val = int(seed) & 0xFFFFFFFF
    rng = np.random.default_rng(seed_val)
    schedule: list[str] = []
    while len(schedule) < rounds:
        perm = rng.permutation(len(pool))
        for idx in perm:
            schedule.append(pool[int(idx)])
            if len(schedule) >= rounds:
                break
    return tuple(schedule)


def _unwrap_jit(fn: Callable) -> Callable:
    """Strip only ``jax.jit`` while preserving ``jax.value_and_grad`` wrappers."""
    if hasattr(fn, "lower") and hasattr(fn, "__wrapped__"):
        return fn.__wrapped__
    return fn


def build_vmapped_sequence_gradients_fn(
    grad_fn: Callable,
    *,
    batch_templates: bool = False,
    batch_weights: bool = False,
    batch_dynamic_scalars: bool = False,
    has_kv_perm: bool = False,
    has_static_embeds: bool = False,
    has_trunk_slabs: bool = False,
) -> Callable:
    """Wrap an ``AlphaFoldDesignModel._compiled_sequence_gradients`` callable in ``jit(vmap)``.

    Shares ``model_parameters``, ``reference_templates``, ``frozen_interfaces``,
    and optional ``state_kv_perms``/``state_static_embeds``/``trunk_slabs`` across all ``T`` slots
    (and shares ``state_templates``, ``weights``, and step scalars by default).
    """
    inner = _unwrap_jit(grad_fn)
    in_axes = list(_GRAD_BASE_IN_AXES)
    if batch_templates:
        in_axes[3] = 0
    if batch_weights:
        in_axes[5] = 0
    if batch_dynamic_scalars:
        in_axes[8] = 0
        in_axes[9] = 0
        in_axes[10] = 0
        in_axes[11] = 0
    if has_kv_perm:
        in_axes.append(None)
    if has_static_embeds:
        in_axes.append(None)
    if has_trunk_slabs:
        in_axes.append(None)
    return jax.jit(jax.vmap(inner, in_axes=tuple(in_axes)))


def build_vmapped_predict_fn(
    predict_fn: Callable,
    *,
    batch_dynamic_scalars: bool = False,
    batch_static_inputs: bool = False,
    has_kv_perm: bool = False,
    has_static_embeds: bool = False,
    has_trunk_slabs: bool = False,
) -> Callable:
    """Wrap an ``AlphaFoldDesignModel._compiled_complex_prediction`` callable in ``jit(vmap)``."""
    inner = _unwrap_jit(predict_fn)
    if batch_static_inputs:
        in_axes = list(
            _PREDICT_BATCHED_STATIC_DYNAMIC_SCALARS_IN_AXES
            if batch_dynamic_scalars
            else _PREDICT_BATCHED_STATIC_IN_AXES
        )
    else:
        in_axes = list(_PREDICT_DYNAMIC_SCALARS_IN_AXES if batch_dynamic_scalars else _PREDICT_STATIC_IN_AXES)
    if has_kv_perm:
        in_axes.append(None)
    if has_static_embeds:
        in_axes.append(None)
    if has_trunk_slabs:
        in_axes.append(None)
    return jax.jit(jax.vmap(inner, in_axes=tuple(in_axes)))


def _maybe_trunk_slabs(
    model: Any,
    model_name: str,
    *,
    is_validation: bool,
    num_recycle: int,
    batched: bool,
) -> dict[str, Array] | None:
    fn = getattr(model, "_get_or_compute_trunk_slabs", None)
    if not callable(fn):
        return None
    return fn(model_name, is_validation=is_validation, num_recycle=num_recycle, batched=batched)


def _model_env_cache_sig(model: Any) -> tuple:
    fn = getattr(model, "_cuda_kernel_env_identity", None)
    return tuple(fn()) if callable(fn) else ()


def _maybe_static_embeds_for_grad(
    model: Any,
    model_name: str,
    complex_shapes: tuple,
    sequences: Mapping[str, Array],
    state_templates: Mapping[str, Mapping[str, Array]],
    target_flexibility: float,
) -> dict[str, dict[str, Array]]:
    active_fn = getattr(model, "_static_embed_cache_active", None)
    get_fn = getattr(model, "_get_or_compute_state_static_embeds", None)
    if not (callable(active_fn) and callable(get_fn)):
        return {}
    if not active_fn(model.model_families[model_name]):
        return {}
    out: dict[str, dict[str, Array]] = {}
    for sn, s_chains, s_lens in complex_shapes:
        tmpl = state_templates[sn]
        se = get_fn(
            model_name,
            s_chains,
            s_lens,
            sequences,
            tmpl["atoms"],
            tmpl["atom_mask"],
            tmpl["flags"],
            tmpl["residue_index"],
            target_flexibility=target_flexibility,
        )
        if se is None:
            return {}
        out[sn] = se
    return out


def _pure_template_seqs_match_batch(
    packed_all: Sequence[tuple],
    flags0: Array,
    chain_names: tuple[str, ...],
    chain_lengths: tuple[int, ...],
) -> bool:
    if len(packed_all) <= 1:
        return True
    flags_np = np.asarray(flags0)
    tmpl_mask = (flags_np & int(ResidueFlags.TEMPLATE)) != 0
    if not bool(np.any(tmpl_mask)):
        return True
    design_mask = (flags_np & int(ResidueFlags.DESIGN)) != 0
    if bool(np.any(tmpl_mask & design_mask)):
        return False
    seq0_np = np.asarray(packed_all[0][5])
    tmpl_idx = np.flatnonzero(tmpl_mask)
    for item in packed_all[1:]:
        seq_t_np = np.asarray(item[5])
        if seq_t_np.shape != seq0_np.shape or not bool(np.array_equal(seq_t_np[tmpl_idx], seq0_np[tmpl_idx])):
            return False
    return True


def _maybe_static_embeds_for_predict(
    model: Any,
    model_name: str,
    protein_complex: Mapping[str, Protein],
    chain_names: tuple[str, ...],
    chain_lengths: tuple[int, ...],
    sequence: Array,
    atoms: Array,
    atom_mask: Array,
    flags: Array,
    residue_index: Array,
    asym_id: Array,
    entity_id: Array,
    seq_mask: Array,
    target_flexibility: float,
) -> dict[str, Array] | None:
    active_fn = getattr(model, "_static_embed_cache_active", None)
    get_fn = getattr(model, "_get_or_compute_static_embeds", None)
    if not (callable(active_fn) and callable(get_fn)):
        return None
    if not active_fn(model.model_families[model_name]):
        return None
    return get_fn(
        model_name,
        chain_names=chain_names,
        chain_lengths=chain_lengths,
        sequence=sequence,
        atoms=atoms,
        atom_mask=atom_mask,
        flags=flags,
        residue_index=residue_index,
        asym_id=asym_id,
        entity_id=entity_id,
        seq_mask=seq_mask,
        target_flexibility=target_flexibility,
        cyclic_offset_mode=model.cyclic_offset_mode,
        raw_chain_seqs={name: protein_complex[name].sequence for name in chain_names},
        layout_tag="pred",
    )


def _array_content_equal(a: Any, b: Any) -> bool:
    if a is b:
        return True
    na = np.asarray(jax.device_get(a)) if hasattr(a, "shape") else np.asarray(a)
    nb = np.asarray(jax.device_get(b)) if hasattr(b, "shape") else np.asarray(b)
    return na.shape == nb.shape and na.dtype == nb.dtype and bool(np.array_equal(na, nb))


def _tree_content_equal(tree_a: Any, tree_b: Any) -> bool:
    leaves_a, def_a = jax.tree_util.tree_flatten(tree_a)
    leaves_b, def_b = jax.tree_util.tree_flatten(tree_b)
    if def_a != def_b or len(leaves_a) != len(leaves_b):
        return False
    return all(_array_content_equal(la, lb) for la, lb in zip(leaves_a, leaves_b))


def _broadcast_mask_to_leaf(mask: Array, leaf: Array) -> Array:
    if leaf.ndim == 0:
        return mask
    return mask.reshape((mask.shape[0],) + (1,) * (leaf.ndim - 1))


def _where_batch_tree(mask: Array, new_tree: Any, old_tree: Any) -> Any:
    return jax.tree_util.tree_map(
        lambda n, o: jnp.where(_broadcast_mask_to_leaf(mask, n), n, o),
        new_tree,
        old_tree,
    )


def _normalize_device_key(key: Array) -> Array:
    """Move CPU-staged legacy uint32 keys onto the active default JAX device."""
    if isinstance(key, jax.Array) and getattr(key, "dtype", None) == jnp.uint32:
        try:
            default_dev = jax.devices()[0]
            key_devs = key.devices()
            if key_devs and default_dev not in key_devs:
                return jax.device_put(jnp.asarray(np.asarray(key)), default_dev)
        except Exception:
            return jnp.asarray(np.asarray(key))
    return key


def _split_batched_keys(slot_keys: Array) -> tuple[Array, Array]:
    """Split ``T`` independent PRNG keys into ``(round_keys, next_slot_keys)``."""
    return jax.vmap(lambda k: tuple(jax.random.split(k, 2)))(slot_keys)


def _stage_sequence_optimizer(
    stage_name: str,
    iterations: int,
    multi_chain_binders: tuple[tuple[str, ...], ...],
    optimizer_factory: Callable[[str, int, tuple[tuple[str, ...], ...]], SequenceOptimizer] | None = None,
) -> SequenceOptimizer:
    if optimizer_factory is not None:
        return optimizer_factory(stage_name, iterations, multi_chain_binders)
    if stage_name == "screen":
        return LogitSequenceOptimizer(
            iterations=iterations,
            start_softmax_weight=0.0,
            end_softmax_weight=0.9,
            multi_chain_binders=multi_chain_binders,
        )
    if stage_name == "refine":
        return LogitSequenceOptimizer(
            iterations=iterations,
            start_softmax_weight=0.9,
            end_softmax_weight=1.0,
            multi_chain_binders=multi_chain_binders,
        )
    if stage_name == "anneal":
        return SequenceAnnealingOptimizer(iterations=iterations, multi_chain_binders=multi_chain_binders)
    if stage_name == "harden":
        return OneHotSequenceOptimizer(iterations=iterations, multi_chain_binders=multi_chain_binders)
    raise ValueError(f"Unknown design stage {stage_name!r}")


def _extract_state_iptm_vec(prediction_arrays: dict[str, tuple[Array, Array, dict]]) -> Array | None:
    for state_name, (_pos, _mask, metrics) in prediction_arrays.items():
        if state_name == BINDER_ALONE:
            continue
        if "iptm" in metrics:
            return metrics["iptm"]
    return None


def _slice_prediction_arrays(
    protein_states: ProteinStates,
    complex_shapes: tuple[tuple[str, tuple[str, ...], tuple[int, ...]], ...],
    state_source_names: dict[str, str],
    chain_source_names: dict[str, str],
    metric_source_names: dict[str, str],
    prediction_arrays_b: dict[str, tuple[Array, Array, dict]],
    slot_idx: int,
    *,
    fast_kernels: bool,
) -> StructurePredictions:
    from bindcraft.af2 import _LazyStructurePrediction, real_residue_positions, trim_padded_metrics

    preds: StructurePredictions = {}
    for canonical_state, canonical_chains, chain_lengths in complex_shapes:
        state_name = state_source_names[canonical_state]
        source_chains = tuple(chain_source_names[name] for name in canonical_chains)
        pos_b, mask_b, metrics_b = prediction_arrays_b[canonical_state]
        pos_i = pos_b[slot_idx]
        mask_i = mask_b[slot_idx]
        metrics_i = jax.tree_util.tree_map(lambda x, idx=slot_idx: x[idx], metrics_b)
        true_lengths = tuple(len(protein_states[state_name][name]) for name in source_chains)
        renamed_metrics = {metric_source_names.get(name, name): value for name, value in metrics_i.items()}
        if fast_kernels:
            pred = _LazyStructurePrediction.from_padded(
                protein_states[state_name],
                source_chains,
                canonical_chains,
                chain_lengths,
                true_lengths,
                pos_i,
                mask_i,
                renamed_metrics,
            )
            preds[state_name] = pred.materialize()
        else:
            predicted_chain_arrays = split_residue_arrays_by_chain(
                canonical_chains, chain_lengths, atoms=pos_i, atom_mask=mask_i
            )
            predicted_complex = {
                name: protein_states[state_name][name].replace(
                    **{field: value[:true_length] for field, value in predicted_chain_arrays[canonical_chain].items()}
                )
                for name, canonical_chain, true_length in zip(source_chains, canonical_chains, true_lengths)
            }
            trimmed = (
                trim_padded_metrics(renamed_metrics, real_residue_positions(chain_lengths, true_lengths))
                if chain_lengths != true_lengths
                else renamed_metrics
            )
            preds[state_name] = StructurePrediction(protein_complex=predicted_complex, metrics=trimmed)
    return preds


def _slice_scalar_metrics_for_recorder(
    complex_shapes: tuple[tuple[str, tuple[str, ...], tuple[int, ...]], ...],
    state_source_names: dict[str, str],
    metric_source_names: dict[str, str],
    prediction_arrays_b: dict[str, tuple[Array, Array, dict]],
    slot_idx: int,
) -> dict[str, Array]:
    scalars: dict[str, Array] = {}
    for canonical_state, _canonical_chains, _chain_lengths in complex_shapes:
        state_name = state_source_names[canonical_state]
        _pos_b, _mask_b, metrics_b = prediction_arrays_b[canonical_state]
        for raw_key, val_b in metrics_b.items():
            # Leading dim is batch T, so per-slot scalar has ndim == 1.
            if getattr(val_b, "ndim", 0) == 1:
                mname = metric_source_names.get(raw_key, raw_key)
                scalars[f"{state_name}.{mname}"] = val_b[slot_idx]
    return scalars


def _slice_predict_output(
    protein_complex: dict[str, Protein],
    chain_names: tuple[str, ...],
    chain_lengths: tuple[int, ...],
    true_lengths: tuple[int, ...],
    residue_count: int,
    positions_i: Array,
    mask_i: Array,
    metrics_i: dict[str, Array],
    *,
    fast_kernels: bool,
    atoms: Array,
    atom_mask: Array,
    flags: Array,
) -> StructurePrediction:
    from bindcraft.af2 import (
        align_prediction_to_target_template,
        real_residue_positions,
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
    predicted_chain_arrays = split_residue_arrays_by_chain(
        chain_names, chain_lengths, atoms=positions, atom_mask=mask
    )
    predicted_complex = {
        name: protein_complex[name].replace(
            **{field: value[:true_length] for field, value in predicted_chain_arrays[name].items()}
        )
        for name, true_length in zip(chain_names, true_lengths)
    }
    if chain_lengths != true_lengths:
        metrics = trim_padded_metrics(metrics, real_residue_positions(chain_lengths, true_lengths))
    return StructurePrediction(protein_complex=predicted_complex, metrics=metrics)


class BatchedSequenceOptimizer:
    """``jax.vmap``-batched sequence optimizer with strict per-slot finite/active isolation.

    Matches ``GradientSequenceOptimizer.update_sequence`` mathematically for
    every slot ``t`` while maintaining completely independent ``logits[t]`` and
    ``opt_state[t]``. A NaN/Inf loss or gradient (or ``active[t] == False``)
    skips ONLY slot ``t``'s update and preserves its prior logits and optimizer
    state untouched.
    """

    def __init__(
        self,
        gradient_transform: optax.GradientTransformation,
        designed_chain_names: tuple[str, ...],
        chain_lengths: tuple[int, ...],
        seq_dtypes: tuple[Any, ...],
        multi_chain_binders: tuple[tuple[str, ...], ...] = (),
        combine_state_gradients: Callable[[Array], Array] | None = None,
    ) -> None:
        self.gradient_transform = gradient_transform
        self.designed_chain_names = tuple(designed_chain_names)
        self.chain_lengths = tuple(chain_lengths)
        self.seq_dtypes = tuple(seq_dtypes)
        self.multi_chain_binders = tuple(multi_chain_binders)
        self.combine_state_gradients = (
            combine_state_gradients
            if combine_state_gradients is not None
            else (lambda state_gradients: jnp.sum(state_gradients, axis=0))
        )
        self._step_fn: Callable | None = None

    def init_state(self, batched_logits: dict[str, Array]) -> Any:
        logits_f32 = {name: batched_logits[name].astype(jnp.float32) for name in self.designed_chain_names}
        return jax.vmap(self.gradient_transform.init)(logits_f32)

    def _get_step_fn(self) -> Callable:
        if self._step_fn is not None:
            return self._step_fn
        designed_chain_names = self.designed_chain_names
        chain_lengths = self.chain_lengths
        dtype_map = dict(zip(designed_chain_names, self.seq_dtypes))
        multi_chain_binders = self.multi_chain_binders
        gradient_transform = self.gradient_transform
        combine_state_gradients = self.combine_state_gradients

        def _single_slot_update(
            seq_logits_t: dict[str, Array],
            grads_t: dict[str, Array],
            design_masks: dict[str, Array],
            opt_state_t: Any,
            loss_t: Array,
            active_t: Array,
            softmax_weight: Array,
            temperature: Array,
        ):
            # Match serial sequence_optimization.py:115-164: combine/share, apply
            # design_masks, check finiteness AFTER masking, and also verify
            # candidate logits and optimizer-state inexact leaves before commit.
            loss_finite_t = jnp.isfinite(loss_t)
            chain_gradients = {
                name: combine_state_gradients(grad_val[None, ...])
                for name, grad_val in grads_t.items()
            }
            for binder_chain_names in multi_chain_binders:
                shared_grad = combine_state_gradients(jnp.stack([chain_gradients[c] for c in binder_chain_names]))
                for c in binder_chain_names:
                    chain_gradients[c] = shared_grad
            masked_chain_gradients = {
                name: jnp.where(design_masks[name][:, None], chain_gradients[name].astype(jnp.float32), 0.0)
                for name in designed_chain_names
            }
            combined_masked_gradient = jnp.concatenate(
                [masked_chain_gradients[name] for name in designed_chain_names], axis=0
            )
            grad_finite_t = jnp.all(jnp.isfinite(combined_masked_gradient))
            safe_combined_gradient = jnp.where(
                active_t & loss_finite_t & grad_finite_t,
                combined_masked_gradient,
                jnp.zeros_like(combined_masked_gradient),
            )
            normalized_gradient = normalize_sequence_gradient(safe_combined_gradient)
            normalized_gradient = normalized_gradient * (1.0 - softmax_weight + softmax_weight * temperature)
            scaled_chain_gradients = {
                name: chain_arrays["flat"]
                for name, chain_arrays in split_residue_arrays_by_chain(
                    designed_chain_names, chain_lengths, flat=normalized_gradient
                ).items()
            }
            logits_f32 = {name: seq_logits_t[name].astype(jnp.float32) for name in designed_chain_names}
            updates, candidate_opt_state = gradient_transform.update(
                scaled_chain_gradients, opt_state_t, logits_f32
            )
            candidate_sequences = {
                name: jnp.where(
                    omitted_amino_acid_mask(logits_f32[name]),
                    OMITTED_AMINO_ACID_LOGIT,
                    logits_f32[name] + updates[name],
                ).astype(dtype_map[name])
                for name in designed_chain_names
            }
            seq_finite_checks = [jnp.all(jnp.isfinite(candidate_sequences[name])) for name in designed_chain_names]
            opt_finite_checks = [
                jnp.all(jnp.isfinite(leaf))
                for leaf in jax.tree_util.tree_leaves(candidate_opt_state)
                if hasattr(leaf, "dtype") and jnp.issubdtype(leaf.dtype, jnp.inexact)
            ]
            update_finite_t = jnp.all(jnp.stack(seq_finite_checks + opt_finite_checks))
            slot_valid_t = active_t & loss_finite_t & grad_finite_t & update_finite_t
            updated_sequences = {
                name: jnp.where(slot_valid_t, candidate_sequences[name], seq_logits_t[name].astype(dtype_map[name]))
                for name in designed_chain_names
            }
            new_opt_state = jax.tree_util.tree_map(
                lambda n, o: jnp.where(slot_valid_t, n, o),
                candidate_opt_state,
                opt_state_t,
            )
            return updated_sequences, new_opt_state, slot_valid_t, grad_finite_t

        self._step_fn = jax.jit(
            jax.vmap(_single_slot_update, in_axes=(0, 0, None, 0, 0, 0, None, None))
        )
        return self._step_fn

    def update(
        self,
        batched_sequences: dict[str, Array],
        batched_gradients: dict[str, Array],
        design_masks: dict[str, Array],
        batched_opt_state: Any,
        batched_losses: Array,
        slot_active: Array,
        softmax_weight: Array,
        temperature: Array,
    ) -> tuple[dict[str, Array], Any, Array, Array]:
        """Run one isolated ``T``-batched optimizer update.

        Returns ``(updated_sequences, new_opt_state, slot_valid, grad_finite)``.
        """
        step_fn = self._get_step_fn()
        return step_fn(
            batched_sequences,
            batched_gradients,
            design_masks,
            batched_opt_state,
            batched_losses,
            slot_active,
            jnp.asarray(softmax_weight, dtype=jnp.float32),
            jnp.asarray(temperature, dtype=jnp.float32),
        )


def _pad_chain_sequence(seq: Array, target_len: int) -> Array:
    pad_amt = int(target_len) - int(seq.shape[0])
    return jnp.pad(seq, ((0, pad_amt), (0, 0))) if pad_amt > 0 else seq


def _default_stage_best_update_fn() -> Callable:
    @jax.jit
    def _update_best(
        slot_valid: Array,
        losses_b: Array,
        cur_seqs_b: dict[str, Array],
        cur_preds_b: dict[str, tuple[Array, Array, dict]],
        best_losses_b: Array,
        best_seqs_b: dict[str, Array],
        best_preds_b: dict[str, tuple[Array, Array, dict]],
        has_finite_b: Array,
    ):
        is_better = slot_valid & (losses_b < best_losses_b)
        new_best_losses = jnp.where(is_better, losses_b, best_losses_b)
        new_best_seqs = _where_batch_tree(is_better, cur_seqs_b, best_seqs_b)
        new_best_preds = _where_batch_tree(is_better, cur_preds_b, best_preds_b)
        new_has_finite = has_finite_b | slot_valid
        return new_best_losses, new_best_seqs, new_best_preds, new_has_finite

    return _update_best


@dataclass
class TrajectoryBatchItem:
    """Single trajectory slot submitted to :class:`BatchedGradientDesignRunner`."""

    trajectory_number: int
    key: Array
    protein_states: ProteinStates
    losses: dict[str, DesignLoss]
    multi_chain_binders: tuple[tuple[str, ...], ...]
    target_names: tuple[str, ...]
    design_settings: Any
    trajectory_directory: str | None = None
    desperation_rung: int = 0
    active_autotune: bool = False
    recorder: Any = None
    early_exit_plan: Any = None


@dataclass
class TrajectoryBatchResult:
    """Per-trajectory outcome returned by :meth:`BatchedGradientDesignRunner.run_batch`."""

    trajectory_number: int
    protein_states: ProteinStates
    predictions: StructurePredictions
    failed_stage: str | None
    early_exit_info: dict = field(default_factory=dict)
    nonfinite_skips: int = 0
    stage_durations_s: dict[str, float] = field(default_factory=dict)


def items_templates_compatible(
    model: Any,
    items: Sequence[TrajectoryBatchItem],
) -> tuple[bool, str]:
    """Verify all items in a batch share identical padded templates, masks, and loss weights."""
    if len(items) <= 1:
        return True, ""
    ref = items[0]
    max_raw_0 = max((sum(len(p) for p in comp.values()) for comp in ref.protein_states.values()), default=0)
    bucket_0 = model._effective_length_bucket_size(max_raw_0)
    pack_0 = model._pack_gradient_inputs(ref.protein_states, bucket_0)
    state_names_0, chain_names_0, complex_shapes_0, _shared_names_0, shared_0, _seqs_0, templates_0 = pack_0
    losses_0 = renamed_state_losses(ref.losses, state_names_0)
    loss_sig_0 = model._grad_loss_signature(losses_0)
    weights_0 = {name: float(entry.weight) for name, entry in losses_0.items()}
    frozen_0 = frozen_interface_arguments(losses_0, shared_0)
    ref_designed_masks = {
        name: has_residue_flag(shared_0[name].flags, ResidueFlags.DESIGN)
        for name in shared_0
    }
    ref_seq_dtypes = {name: shared_0[name].sequence.dtype for name in shared_0}
    ref_chain_lens = {name: len(p) for name, p in collect_shared_chains(ref.protein_states)[1].items()}

    for idx, item in enumerate(items[1:], start=1):
        if item.multi_chain_binders != ref.multi_chain_binders:
            return False, f"slot {idx} multi_chain_binders mismatch"
        max_raw_i = max((sum(len(p) for p in comp.values()) for comp in item.protein_states.values()), default=0)
        bucket_i = model._effective_length_bucket_size(max_raw_i)
        if bucket_i != bucket_0:
            return False, f"slot {idx} bucket size mismatch ({bucket_i} != {bucket_0})"
        pack_i = model._pack_gradient_inputs(item.protein_states, bucket_i)
        state_names_i, chain_names_i, complex_shapes_i, _sn_i, shared_i, _seqs_i, templates_i = pack_i
        if complex_shapes_i != complex_shapes_0 or chain_names_i != chain_names_0:
            return False, f"slot {idx} complex shape mismatch"
        item_chain_lens = {name: len(p) for name, p in collect_shared_chains(item.protein_states)[1].items()}
        if item_chain_lens != ref_chain_lens:
            return False, f"slot {idx} unpadded chain length mismatch"
        losses_i = renamed_state_losses(item.losses, state_names_i)
        if model._grad_loss_signature(losses_i) != loss_sig_0:
            return False, f"slot {idx} loss signature mismatch"
        weights_i = {name: float(entry.weight) for name, entry in losses_i.items()}
        if weights_i != weights_0:
            return False, f"slot {idx} loss weights mismatch"
        if not _tree_content_equal(templates_i, templates_0):
            return False, f"slot {idx} state_templates mismatch"
        frozen_i = frozen_interface_arguments(losses_i, shared_i)
        if not _tree_content_equal(frozen_i, frozen_0):
            return False, f"slot {idx} frozen_interfaces mismatch"
        for cname in shared_0:
            if shared_i[cname].sequence.dtype != ref_seq_dtypes[cname]:
                return False, f"slot {idx} sequence dtype mismatch on {cname}"
            if not _array_content_equal(
                has_residue_flag(shared_i[cname].flags, ResidueFlags.DESIGN),
                ref_designed_masks[cname],
            ):
                return False, f"slot {idx} design mask mismatch on {cname}"
    return True, ""


def _transform_cache_sig(obj: Any, _depth: int = 0, _seen: set[int] | None = None) -> tuple[Any, bool]:
    """Build a structural cache signature for an optax transform/closure.

    Returns ``(sig, needs_ref_retention)``. Identical unmodified ``optax.sgd(lr)``
    instances yield identical signatures across stages/batches, while replacing
    ``gradient_transform`` (e.g. ``sgd(0.1)`` -> ``sgd(0.01)`` or a custom callable)
    always yields a distinct signature. Any non-primitive/cyclic leaf falls back
    to ``("id", id(obj))`` and requests retaining the transform reference so Python
    cannot recycle its address while cached.
    """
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
            closure_parts = []
            retain = False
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
            return ("fn", obj.__code__, tuple(closure_parts), defaults_sig, kw_sig), (retain or def_ret or kw_ret)
        finally:
            _seen.discard(oid)
    return ("id", oid), True


def _resolve_model_subbatch(model: Any, residue_total: int, *, is_inference: bool) -> int | None:
    from bindcraft.af2 import resolve_subbatch_size

    return resolve_subbatch_size(
        residue_total,
        model.subbatch_size,
        fast_kernels=bool(model.fast_kernels),
        attention_backend=model.attention_backend,
        is_inference=is_inference,
    )


class BatchedGradientDesignRunner:
    """Runs ``T in {1, 2, 4, 6, 8}`` fixed-length trajectories in lockstep via ``jax.vmap``.

    All active slots execute both the gradient stages (``screen``, ``refine``,
    ``anneal``, ``harden``) and the forward-only ``mutate`` stage (plus gate
    draws) through cached ``jax.jit(jax.vmap(...))`` executables that share one
    resident copy of ``model_parameters`` and static target templates.
    """

    # TPU shares the serial loop and owns its own fusion and packing policies.
    _metal_optimizations = True

    def __init__(
        self,
        design_model: Any,
        batch_size: int,
        *,
        model_schedule: Sequence[str] | None = None,
        optimizer_factory: Callable[[str, int, tuple[tuple[str, ...], ...]], SequenceOptimizer] | None = None,
        split_key_per_round: bool = True,
        seed: int = 0,
    ) -> None:
        bs = int(batch_size)
        if bs not in SUPPORTED_BATCH_SIZES:
            raise ValueError(f"batch_size must be one of {SUPPORTED_BATCH_SIZES}, got {batch_size!r}")
        self.design_model = design_model
        self.batch_size = bs
        self.model_schedule = tuple(model_schedule) if model_schedule is not None else None
        self.optimizer_factory = optimizer_factory
        self.split_key_per_round = bool(split_key_per_round)
        self.seed = int(seed)
        self._lock = threading.Lock()
        self._grad_cache: OrderedDict[tuple, Callable] = OrderedDict()
        self._predict_cache: OrderedDict[tuple, Callable] = OrderedDict()
        self._mutate_post_cache: OrderedDict[tuple, Callable] = OrderedDict()
        self._fused_step_cache: OrderedDict[tuple, tuple[Callable, Any, Any, Any]] = OrderedDict()
        self._compact_runners: OrderedDict[int, BatchedGradientDesignRunner] = OrderedDict()
        self._update_best_fn = _default_stage_best_update_fn()

    def _get_compact_runner(self, target_bs: int) -> BatchedGradientDesignRunner:
        """Return a cached child runner matching canonical compacted width ``target_bs``."""
        w = int(target_bs)
        if w == self.batch_size:
            return self
        if w not in SUPPORTED_BATCH_SIZES:
            raise ValueError(f"Compacted batch_size must be one of {SUPPORTED_BATCH_SIZES}, got {w!r}")
        with self._lock:
            runner = _lru_get(self._compact_runners, w)
            if runner is None:
                runner = BatchedGradientDesignRunner(
                    self.design_model,
                    w,
                    model_schedule=self.model_schedule,
                    optimizer_factory=self.optimizer_factory,
                    split_key_per_round=self.split_key_per_round,
                    seed=self.seed,
                )
                runner = _lru_set(self._compact_runners, w, runner, _max_runner_cache_entries())
            return runner

    def _get_vmapped_grad_fn(
        self,
        model_name: str,
        complex_shapes: tuple,
        reference_shapes: tuple,
        losses: dict[str, DesignLoss],
        *,
        num_recycle: int,
        target_flexibility: float,
        large_complex_initialization: bool,
        key_dtype: Any,
        key_shape: tuple[int, ...],
        has_static_embeds: bool = False,
        has_trunk_slabs: bool = False,
    ) -> Callable:
        model = self.design_model
        model_family = model.model_families[model_name]
        residue_total = sum(sum(clens) for _, _, clens in complex_shapes)
        subbatch = _resolve_model_subbatch(model, residue_total, is_inference=False)
        attention_backend = model.attention_backend
        param_sig = getattr(model, "_param_tree_sigs", {}).get(model_name)
        cache_key = (
            model_family,
            complex_shapes,
            reference_shapes,
            model._grad_loss_signature(losses),
            self.batch_size,
            attention_backend,
            subbatch,
            num_recycle,
            target_flexibility,
            large_complex_initialization,
            bool(model.fast_kernels),
            param_sig,
            str(key_dtype),
            key_shape,
            bool(has_static_embeds),
            bool(has_trunk_slabs),
            _model_env_cache_sig(model),
        )
        with self._lock:
            fn = _lru_get(self._grad_cache, cache_key)
        if fn is None:
            grad_kwargs: dict[str, Any] = dict(
                attention_backend=attention_backend,
                subbatch_size=subbatch,
                num_recycle=num_recycle,
                target_flexibility=target_flexibility,
                large_complex_initialization=large_complex_initialization,
                has_static_embeds=has_static_embeds,
            )
            if has_trunk_slabs:
                grad_kwargs["has_trunk_slabs"] = True
            single_grad = model._compiled_sequence_gradients(
                model_name,
                complex_shapes,
                reference_shapes,
                losses,
                **grad_kwargs,
            )
            fn = build_vmapped_sequence_gradients_fn(
                single_grad,
                has_static_embeds=has_static_embeds,
                has_trunk_slabs=has_trunk_slabs,
            )
            with self._lock:
                fn = _lru_set(self._grad_cache, cache_key, fn, _max_runner_cache_entries())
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
        key_dtype: Any,
        key_shape: tuple[int, ...],
        has_static_embeds: bool,
        extract_scalars: bool,
        return_pred_arrays: bool,
        dropout_dtype: Any,
        scalar_avals_sig: tuple,
        has_trunk_slabs: bool = False,
        strip_best_distogram: bool = False,
    ) -> tuple[Callable, tuple, Any]:
        """Build/retrieve a single-JIT fused (key_split + vmap_grad + opt + pad + best) step.

        ``params`` and optional ``state_static_embeds`` remain dynamic PyTree args
        so AF2 weights are never serialized as dense ``stablehlo.constant`` tables.
        """
        model = self.design_model
        model_family = model.model_families[model_name]
        residue_total = sum(sum(clens) for _, _, clens in complex_shapes)
        subbatch = _resolve_model_subbatch(model, residue_total, is_inference=False)
        attention_backend = model.attention_backend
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
            model_family,
            complex_shapes,
            reference_shapes,
            model._grad_loss_signature(renamed_losses),
            tuple(sorted(state_source_names.items())),
            tuple(sorted(metric_source_names.items())),
            self.batch_size,
            attention_backend,
            subbatch,
            num_recycle,
            target_flexibility,
            large_complex_initialization,
            bool(model.fast_kernels),
            param_sig,
            str(key_dtype),
            key_shape,
            bool(has_static_embeds),
            bool(has_trunk_slabs),
            _model_env_cache_sig(model),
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
            bool(strip_best_distogram),
        )
        with self._lock:
            entry = self._fused_step_cache.get(cache_key)
            if entry is not None:
                self._fused_step_cache.move_to_end(cache_key)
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
            has_static_embeds=has_static_embeds,
            has_trunk_slabs=has_trunk_slabs,
        )
        # Strip outer jax.jit so key_split, vmap(grad), opt, pad, and best-update fuse into one XLA exec.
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
            *grad_extra,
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
                *grad_extra,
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
            best_src_preds_b = _strip_best_distogram(pred_arrays_b) if strip_best_distogram else pred_arrays_b
            next_best_preds_b = _where_batch_tree(sel_mask, best_src_preds_b, best_preds_b)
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
            existing = self._fused_step_cache.get(cache_key)
            if existing is not None:
                self._fused_step_cache.move_to_end(cache_key)
                return existing[0], cache_key, existing[1]
            self._fused_step_cache[cache_key] = (fused_jit, None, opt_ref, combine_ref)
            while len(self._fused_step_cache) > _MAX_FUSED_STEP_CACHE:
                self._fused_step_cache.popitem(last=False)
        return fused_jit, cache_key, None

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
        has_static_embeds: bool = False,
        has_trunk_slabs: bool = False,
    ) -> Callable:
        model = self.design_model
        model_family = model.model_families[model_name]
        subbatch = _resolve_model_subbatch(model, padded_residue_count, is_inference=True)
        param_sig = getattr(model, "_param_tree_sigs", {}).get(model_name)
        cache_key = (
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
            bool(has_static_embeds),
            bool(has_trunk_slabs),
            _model_env_cache_sig(model),
        )
        with self._lock:
            fn = _lru_get(self._predict_cache, cache_key)
        if fn is None:
            pred_kwargs: dict[str, Any] = dict(
                num_recycle=num_recycle,
                target_flexibility=target_flexibility,
                large_complex_initialization=large_complex_initialization,
                static_no_dropout=static_no_dropout,
                subbatch_size=subbatch,
                has_static_embeds=has_static_embeds,
            )
            if has_trunk_slabs:
                pred_kwargs["has_trunk_slabs"] = True
            single_pred = model._compiled_complex_prediction(
                model_name,
                padded_residue_count,
                **pred_kwargs,
            )
            fn = build_vmapped_predict_fn(
                single_pred,
                batch_static_inputs=batch_static_inputs,
                has_static_embeds=has_static_embeds,
                has_trunk_slabs=has_trunk_slabs,
            )
            with self._lock:
                fn = _lru_set(self._predict_cache, cache_key, fn, _max_runner_cache_entries())
        return fn

    def _has_cached_vmapped_predict(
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
        has_static_embeds: bool = False,
        has_trunk_slabs: bool = False,
    ) -> bool:
        model = self.design_model
        model_family = model.model_families[model_name]
        subbatch = _resolve_model_subbatch(model, padded_residue_count, is_inference=True)
        param_sig = getattr(model, "_param_tree_sigs", {}).get(model_name)
        cache_key = (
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
            bool(has_static_embeds),
            bool(has_trunk_slabs),
            _model_env_cache_sig(model),
        )
        with self._lock:
            return cache_key in self._predict_cache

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
        """Build/retrieve cached ``jit(vmap(...))`` Stage-4 mutate loss + greedy select + propose kernel.

        Evaluates ``weighted_design_loss`` on-device with ``distogram`` still present,
        updates ``best_loss`` / ``best_seq`` / ``plddt`` / ``iface_w`` on-device without
        host syncs, optionally proposes the next mutation into ``seqs_b`` directly, and
        drops ``distogram`` immediately so it is never copied to host or retained across steps.
        """
        loss_sig = tuple(
            (name, losses_ref[name].function, losses_ref[name].required_states, losses_ref[name].interface_mask is not None)
            for name in active_loss_names
        )
        cache_key = (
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
        from bindcraft.protein import is_binder_chain
        from bindcraft.sequence_optimization import INTERFACE_CUTOFF, pseudo_beta_interface_mask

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
            # Slice padded tensors down to real residues (matching _slice_predict_output).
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
                loss_t = jnp.asarray(weighted_design_loss(traced_losses, traced_states, traced_preds), dtype=jnp.float32)
            else:
                loss_t = jnp.asarray(0.0, dtype=jnp.float32)

            # Match SemigreedySequenceSampler.select_best_sequence:
            # plddt & interface weights update on EVERY active step (not only on accept).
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
            compiled_fn = _lru_set(self._mutate_post_cache, cache_key, compiled_fn, _max_runner_cache_entries())
        return compiled_fn

    def _resolve_stage_models(
        self,
        total_rounds: int,
        *,
        round_offset: int = 0,
        seed_override: int | None = None,
    ) -> tuple[str, ...]:
        if self.model_schedule is not None:
            needed = round_offset + total_rounds
            if len(self.model_schedule) < needed:
                raise ValueError(
                    f"Provided model_schedule has {len(self.model_schedule)} entries, need at least {needed}."
                )
            return tuple(self.model_schedule[round_offset:needed])
        sched_seed = self.seed if seed_override is None else int(seed_override)
        full = build_shared_model_schedule(
            tuple(self.design_model.models),
            round_offset + total_rounds,
            seed=sched_seed,
        )
        return full[round_offset : round_offset + total_rounds]

    def run_gradient_stage(
        self,
        stage_name: str,
        slot_states_list: list[ProteinStates],
        slot_keys: Array,
        losses_ref: dict[str, DesignLoss],
        multi_chain_binders: tuple[tuple[str, ...], ...],
        sequence_optimizer: SequenceOptimizer,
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
        _stage_state_sink: dict[str, Any] | None = None,
    ) -> tuple[list[ProteinStates], list[StructurePredictions | None], Array, list[bool], list[str | None]]:
        """Execute one gradient design stage across all ``T`` slots simultaneously.

        Returns ``(winning_states, winning_predictions, next_slot_keys, active_mask, fail_reasons)``.
        """
        from bindcraft.af import accel

        bs = self.batch_size
        model = self.design_model
        iterations = len(stage_models)
        if iterations == 0 or not any(active_mask):
            return list(slot_states_list), [None] * bs, slot_keys, list(active_mask), [None] * bs

        with accel.fast_kernels_context(bool(model.fast_kernels)):
            ref_states = slot_states_list[0]
            _, orig_shared_0 = collect_shared_chains(ref_states)
            max_raw_len = max((sum(len(p) for p in comp.values()) for comp in ref_states.values()), default=0)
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

            # Pre-stack padded sequences [T, L_pad, 20] on device (updated in-place each round).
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

            # Per-slot early-exit checkpoint & shadow tracking (batched device_get only at due checkpoints).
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

            # Validate pure-template chain sequences match across slots before sharing static_embeds.
            shared_template_seqs_ok = self._metal_optimizations
            if shared_template_seqs_ok and bs > 1:
                for sn, s_chains, s_lens in complex_shapes:
                    tmpl = state_templates[sn]
                    flags_np = np.asarray(tmpl["flags"])
                    tmpl_mask = (flags_np & int(ResidueFlags.TEMPLATE)) != 0
                    if not bool(np.any(tmpl_mask)):
                        continue
                    design_mask = (flags_np & int(ResidueFlags.DESIGN)) != 0
                    if bool(np.any(tmpl_mask & design_mask)):
                        shared_template_seqs_ok = False
                        break
                    offset = 0
                    for canon, clen in zip(s_chains, s_lens):
                        c_tmpl = tmpl_mask[offset : offset + clen]
                        if bool(np.any(c_tmpl)):
                            src = chain_source_names[canon]
                            seq0_np = np.asarray(orig_shared_0[src].sequence)
                            for st_t in slot_states_list[1:]:
                                seq_t_np = np.asarray(collect_shared_chains(st_t)[1][src].sequence)
                                if seq_t_np.shape != seq0_np.shape or not bool(np.array_equal(seq_t_np, seq0_np)):
                                    shared_template_seqs_ok = False
                                    break
                        if not shared_template_seqs_ok:
                            break
                        offset += clen
                    if not shared_template_seqs_ok:
                        break
            use_fused_step = self._metal_optimizations and batched_fused_step_enabled()
            strip_best_dist = self._metal_optimizations and strip_best_distogram_enabled()
            step_sync_window = async_step_window_size() if self._metal_optimizations else 1
            init_best_true_arr = jnp.asarray(True)
            init_best_false_arr = jnp.asarray(False)
            scalar_arr_cache: dict[str, tuple[Any, Array]] = {}

            def _cached_weak_scalar(slot_name: str, py_val: Any) -> Array:
                if not isinstance(py_val, (bool, int, float, np.generic)):
                    return py_val if isinstance(py_val, jax.Array) else jnp.asarray(py_val)
                cached = scalar_arr_cache.get(slot_name)
                if cached is not None and type(cached[0]) is type(py_val) and cached[0] == py_val:
                    return cached[1]
                arr = jnp.asarray(py_val)
                scalar_arr_cache[slot_name] = (py_val, arr)
                return arr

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
                # Preserve weak_type=True on Python/schedule scalars.
                sw_arr = _cached_weak_scalar("sw", softmax_w)
                oh_arr = _cached_weak_scalar("oh", one_hot_w)
                temp_arr = _cached_weak_scalar("temp", temperature)
                ls_arr = _cached_weak_scalar("ls", logit_scale)
                # Delegate directly to af2.py's identity-verified L0/L1/L2 cache so weight
                # mutations or replacements between rounds never reuse stale embeddings.
                state_static_embeds = (
                    _maybe_static_embeds_for_grad(
                        model,
                        round_model,
                        complex_shapes,
                        _seqs_0,
                        state_templates,
                        target_flexibility,
                    )
                    if shared_template_seqs_ok
                    else {}
                )
                has_static_embeds = bool(state_static_embeds)
                trunk_slabs = _maybe_trunk_slabs(
                    model,
                    round_model,
                    is_validation=False,
                    num_recycle=num_recycle,
                    batched=True,
                ) if self._metal_optimizations else None
                has_trunk_slabs = trunk_slabs is not None
                params = model.model_parameters[round_model]
                grad_extra = ((state_static_embeds,) if has_static_embeds else ()) + (
                    (trunk_slabs,) if has_trunk_slabs else ()
                )

                # Snapshot current unpadded designed sequences BEFORE optimizer step (for best-round selection).
                pre_step_seqs_b = unpadded_designed_b
                if use_fused_step:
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
                        key_dtype=slot_keys.dtype,
                        key_shape=tuple(slot_keys.shape[1:]),
                        has_static_embeds=has_static_embeds,
                        extract_scalars=has_async_recorder,
                        return_pred_arrays=has_full_recorder,
                        dropout_dtype=dropout_arr.dtype,
                        scalar_avals_sig=scalar_avals_sig,
                        has_trunk_slabs=has_trunk_slabs,
                        strip_best_distogram=strip_best_dist,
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
                                has_static_embeds=has_static_embeds,
                                has_trunk_slabs=has_trunk_slabs,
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
                                *grad_extra,
                            )
                            if fused_cache_key is not None:
                                with self._lock:
                                    cached_e = self._fused_step_cache.get(fused_cache_key)
                                    if cached_e is not None:
                                        self._fused_step_cache[fused_cache_key] = (
                                            cached_e[0],
                                            pred_struct,
                                            cached_e[2],
                                            cached_e[3],
                                        )
                        best_pred_struct = _strip_best_distogram(pred_struct) if strip_best_dist else pred_struct
                        best_preds_arg = jax.tree_util.tree_map(
                            lambda a: jnp.zeros(a.shape, a.dtype), best_pred_struct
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
                        init_best_true_arr if init_best else init_best_false_arr,
                        *grad_extra,
                    )
                    if batched_opt is not None:
                        batched_opt_state = opt_state_arg
                    if step_hook is not None:
                        step_hook(step_idx, round_model, pre_step_seqs_b, losses_f32_b)
                else:
                    if self.split_key_per_round:
                        round_keys, slot_keys = _split_batched_keys(slot_keys)
                    else:
                        round_keys = slot_keys
                    vmapped_grad = self._get_vmapped_grad_fn(
                        round_model,
                        complex_shapes,
                        reference_shapes,
                        renamed_losses,
                        num_recycle=num_recycle,
                        target_flexibility=target_flexibility,
                        large_complex_initialization=large_complex_initialization,
                        key_dtype=round_keys.dtype,
                        key_shape=tuple(round_keys.shape[1:]),
                        **(dict(has_static_embeds=has_static_embeds, has_trunk_slabs=has_trunk_slabs)
                           if self._metal_optimizations else {}),
                    )
                    (losses_b, pred_arrays_b), shared_grads_b = vmapped_grad(
                        params,
                        round_keys,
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
                        *grad_extra,
                    )
                    losses_f32_b = losses_b.astype(jnp.float32)

                    if batched_opt is not None:
                        needed_src = set(designed_src_names)
                        for group in multi_chain_binders:
                            needed_src.update(group)
                        unpadded_grads_b = {
                            src: shared_grads_b[chain_names[src]][:, : orig_lengths[src]]
                            for src in sorted(needed_src)
                            if chain_names[src] in shared_grads_b
                        }
                        updated_unpadded_b, batched_opt_state, slot_valid_b, _grad_finite_b = batched_opt.update(
                            unpadded_designed_b,
                            unpadded_grads_b,
                            design_masks,
                            batched_opt_state,
                            losses_f32_b,
                            active_arr,
                            softmax_w,
                            temperature,
                        )
                        if nonfinite_skips is not None:
                            stage_skip_counts_b = stage_skip_counts_b + (active_arr & ~slot_valid_b).astype(jnp.int32)
                        unpadded_designed_b = updated_unpadded_b
                        next_padded_seqs_b = dict(padded_seqs_b)
                        for src in designed_src_names:
                            canon = chain_names[src]
                            pad_amt = padded_lengths[canon] - orig_lengths[src]
                            next_padded_seqs_b[canon] = (
                                jnp.pad(updated_unpadded_b[src], ((0, 0), (0, pad_amt), (0, 0)))
                                if pad_amt > 0
                                else updated_unpadded_b[src]
                            )
                        padded_seqs_b = next_padded_seqs_b
                    else:
                        slot_valid_b = active_arr & jnp.isfinite(losses_f32_b)

                    if step_hook is not None:
                        step_hook(step_idx, round_model, pre_step_seqs_b, losses_f32_b)

                    best_src_preds_b = _strip_best_distogram(pred_arrays_b) if strip_best_dist else pred_arrays_b
                    if best_preds_b is None:
                        # Initialize best buffers cleanly on step 0 without letting invalid slots poison values.
                        best_seqs_b = pre_step_seqs_b
                        best_preds_b = best_src_preds_b
                        best_losses_b = jnp.where(slot_valid_b, losses_f32_b, jnp.full((bs,), jnp.inf, dtype=jnp.float32))
                        has_finite_b = slot_valid_b
                    else:
                        best_losses_b, best_seqs_b, best_preds_b, has_finite_b = self._update_best_fn(
                            slot_valid_b,
                            losses_f32_b,
                            pre_step_seqs_b,
                            best_src_preds_b,
                            best_losses_b,
                            best_seqs_b,
                            best_preds_b,
                            has_finite_b,
                        )
                    scalar_metrics_per_slot = None
                    iptm_vec = _extract_state_iptm_vec(pred_arrays_b) if (max_ee_step or max_shadow_step) else None

                if hasattr(sequence_optimizer, "sequence_update_count"):
                    sequence_optimizer.sequence_update_count += 1
                if step_sync_window == 1:
                    jax.block_until_ready(losses_f32_b)

                # Per-slot recording (async scalar-only path avoids per-step host sync).
                if recorders is not None:
                    for t in range(bs):
                        rec = recorders[t] if t < len(recorders) else None
                        if rec is None or not cur_active[t]:
                            continue
                        if getattr(rec, "is_async_scalar_only", False) and accel.fast_kernels_enabled():
                            if scalar_metrics_per_slot is not None:
                                scalars = scalar_metrics_per_slot[t]
                            else:
                                scalars = _slice_scalar_metrics_for_recorder(
                                    complex_shapes, state_source_names, metric_source_names, pred_arrays_b, t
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

                # Early-exit checkpoint / shadow scalar capture (single batched transfer at due step).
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

            # Flush shadow checkpoint scalars once at end of stage (zero per-step sync).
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

            # Single end-of-stage device transfer for finiteness & non-finite skip counts.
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
                    # Early-exited during screen checkpoint; slice best available snapshot if any.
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
            if _stage_state_sink is not None:
                _stage_state_sink["best_losses_b"] = best_losses_b
                _stage_state_sink["best_seqs_b"] = best_seqs_b
                _stage_state_sink["opt_state"] = batched_opt_state
                _stage_state_sink["final_seqs_b"] = unpadded_designed_b
                _stage_state_sink["has_finite_b"] = has_finite_b
            return winning_states, winning_predictions, slot_keys, cur_active, fail_reasons

    def run_mutation_stage(
        self,
        slot_states_list: list[ProteinStates],
        slot_keys: Array,
        mutation_keys: Sequence[Array],
        losses_ref: dict[str, DesignLoss],
        multi_chain_binders: tuple[tuple[str, ...], ...],
        mutate_models: Sequence[str],
        *,
        active_mask: list[bool],
        gate_draws: int = 1,
        gate_models: Sequence[str] | None = None,
        recorders: Sequence[Any] | None = None,
    ) -> tuple[list[ProteinStates], list[StructurePredictions | None], Array]:
        """Execute forward-only ``mutate`` polish and independent gate draws across all ``T`` slots."""
        from bindcraft.af import accel

        bs = self.batch_size
        model = self.design_model
        mutate_steps = len(mutate_models)
        if mutate_steps == 0 or not any(active_mask):
            return list(slot_states_list), [None] * bs, slot_keys

        with accel.fast_kernels_context(bool(model.fast_kernels)):
            samplers = [
                SemigreedySequenceSampler(
                    key=_normalize_device_key(mutation_keys[t]),
                    multi_chain_binders=multi_chain_binders,
                    mutation_weighting="interface_iptm",
                )
                for t in range(bs)
            ]
            # Locate the single bound target state name.
            state_name = next(iter(slot_states_list[0]))
            ref_complex = slot_states_list[0][state_name]
            max_raw_len = sum(len(p) for p in ref_complex.values())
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

            # Preserve immutable original target/template states per slot (matches
            # serial trajectory.py:375,506 via transfer_binder_sequences).
            orig_states = list(slot_states_list)
            cur_states = list(slot_states_list)
            slot_preds: list[StructurePredictions | None] = [None] * bs

            # Hoist static-input equality & pure-template checks across mutate steps + gate draws.
            # Keyed by exact object identity (strong refs retained) ONLY for immutable concrete
            # jax.Arrays or read-only NumPy arrays so in-place mutation never reuses stale results.
            def _is_immutable_array(arr: Any) -> bool:
                if isinstance(arr, jax.Array):
                    return True
                if isinstance(arr, np.ndarray):
                    return not bool(arr.flags.writeable)
                return False

            _static_shared_cache: dict[str, Any] = {
                "key": None,
                "static_shared": False,
                "pure_tmpl_ok": False,
            }

            def _prepare_batch_predict_context(
                states_batch: list[ProteinStates],
                round_model: str,
            ):
                packed_all = [
                    model._pack_prediction_inputs(st[state_name], round_model, bucket_size)
                    for st in states_batch
                ]
                (
                    chain_names,
                    true_lengths,
                    chain_lengths,
                    residue_count,
                    padded_residue_count,
                    _seq0,
                    atoms0,
                    atom_mask0,
                    flags0,
                    residue_index0,
                    asym_id0,
                    entity_id0,
                    interface_asym_id0,
                    seq_mask0,
                ) = packed_all[0]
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
                all_static_immutable = all(
                    _is_immutable_array(a) for tup in static_refs for a in tup
                )
                cache_key_ref = (model_family, packed_all[0][:5], static_refs)
                prev_key = _static_shared_cache["key"]
                key_matches = (
                    all_static_immutable
                    and prev_key is not None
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
                    tmpl_chains = _static_shared_cache["tmpl_chains"]
                    tmpl_seq_refs = tuple(
                        st[state_name][cn].sequence
                        for st in states_batch
                        for cn in tmpl_chains
                    )
                    prev_tmpl_refs = _static_shared_cache["tmpl_seq_refs"]
                    tmpl_refs_match = (
                        all(_is_immutable_array(a) for a in tmpl_seq_refs)
                        and len(tmpl_seq_refs) == len(prev_tmpl_refs)
                        and all(a is b for a, b in zip(tmpl_seq_refs, prev_tmpl_refs))
                    )
                    static_shared = bool(_static_shared_cache["static_shared"])
                    if tmpl_refs_match:
                        pure_tmpl_ok = bool(_static_shared_cache["pure_tmpl_ok"])
                    else:
                        pure_tmpl_ok = (
                            _pure_template_seqs_match_batch(packed_all, flags0, chain_names, chain_lengths)
                            if static_shared
                            else False
                        )
                        if all(_is_immutable_array(a) for a in tmpl_seq_refs):
                            _static_shared_cache["tmpl_seq_refs"] = tmpl_seq_refs
                            _static_shared_cache["pure_tmpl_ok"] = pure_tmpl_ok
                else:
                    static_indices = (6, 7, 8, 9, 10, 11, 12, 13)
                    static_shared = all(
                        _array_content_equal(packed_all[t][i], packed_all[0][i])
                        for t in range(1, bs)
                        for i in static_indices
                    )
                    pure_tmpl_ok = (
                        _pure_template_seqs_match_batch(packed_all, flags0, chain_names, chain_lengths)
                        if static_shared
                        else False
                    )
                    if all_static_immutable:
                        tmpl_chains = tuple(
                            cn
                            for cn in chain_names
                            if bool(
                                np.any((np.asarray(states_batch[0][state_name][cn].flags) & int(ResidueFlags.TEMPLATE)) != 0)
                            )
                        )
                        tmpl_seq_refs = tuple(
                            st[state_name][cn].sequence
                            for st in states_batch
                            for cn in tmpl_chains
                        )
                        _static_shared_cache["key"] = cache_key_ref
                        _static_shared_cache["tmpl_chains"] = tmpl_chains
                        _static_shared_cache["tmpl_seq_refs"] = (
                            tmpl_seq_refs
                            if all(_is_immutable_array(a) for a in tmpl_seq_refs)
                            else ()
                        )
                        _static_shared_cache["static_shared"] = static_shared
                        _static_shared_cache["pure_tmpl_ok"] = pure_tmpl_ok
                    else:
                        _static_shared_cache["key"] = None
                if static_shared:
                    atoms_arg = atoms0
                    atom_mask_arg = atom_mask0
                    residue_index_arg = residue_index0
                    asym_id_arg = asym_id0
                    entity_id_arg = entity_id0
                    interface_asym_id_arg = interface_asym_id0
                    seq_mask_arg = seq_mask0
                    flags_arg = flags0
                else:
                    atoms_arg = jnp.stack([p[6] for p in packed_all], axis=0)
                    atom_mask_arg = jnp.stack([p[7] for p in packed_all], axis=0)
                    flags_arg = jnp.stack([p[8] for p in packed_all], axis=0)
                    residue_index_arg = jnp.stack([p[9] for p in packed_all], axis=0)
                    asym_id_arg = jnp.stack([p[10] for p in packed_all], axis=0)
                    entity_id_arg = jnp.stack([p[11] for p in packed_all], axis=0)
                    interface_asym_id_arg = jnp.stack([p[12] for p in packed_all], axis=0)
                    seq_mask_arg = jnp.stack([p[13] for p in packed_all], axis=0)
                return (
                    packed_all,
                    seqs_b,
                    static_shared,
                    pure_tmpl_ok,
                    (
                        atoms_arg,
                        atom_mask_arg,
                        residue_index_arg,
                        asym_id_arg,
                        entity_id_arg,
                        interface_asym_id_arg,
                        seq_mask_arg,
                        flags_arg,
                    ),
                )

            def _call_vmapped_predict_raw(
                states_batch: list[ProteinStates],
                round_model: str,
                keys_b: Array,
                seqs_b: Array,
                packed_all: list[tuple],
                static_shared: bool,
                pure_tmpl_ok: bool,
                static_args: tuple,
            ):
                chain_names, true_lengths, chain_lengths, residue_count, padded_residue_count = packed_all[0][:5]
                _seq0, atoms0, atom_mask0, flags0, residue_index0, asym_id0, entity_id0, _iface0, seq_mask0 = packed_all[0][5:]
                static_embeds = (
                    _maybe_static_embeds_for_predict(
                        model,
                        round_model,
                        states_batch[0][state_name],
                        chain_names,
                        chain_lengths,
                        _seq0,
                        atoms0,
                        atom_mask0,
                        flags0,
                        residue_index0,
                        asym_id0,
                        entity_id0,
                        seq_mask0,
                        target_flexibility,
                    )
                    if self._metal_optimizations and static_shared and pure_tmpl_ok
                    else None
                )
                has_static_embeds = static_embeds is not None
                trunk_slabs = _maybe_trunk_slabs(
                    model,
                    round_model,
                    is_validation=bool(getattr(model, "is_validation", False)),
                    num_recycle=num_recycle,
                    batched=True,
                ) if self._metal_optimizations else None
                has_trunk_slabs = trunk_slabs is not None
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
                    **(dict(has_static_embeds=has_static_embeds, has_trunk_slabs=has_trunk_slabs)
                       if self._metal_optimizations else {}),
                )
                params = model.model_parameters[round_model]
                (
                    atoms_arg,
                    atom_mask_arg,
                    residue_index_arg,
                    asym_id_arg,
                    entity_id_arg,
                    interface_asym_id_arg,
                    seq_mask_arg,
                    flags_arg,
                ) = static_args
                pred_extra = ((static_embeds,) if has_static_embeds else ()) + (
                    (trunk_slabs,) if has_trunk_slabs else ()
                )
                return vmapped_pred(
                    params,
                    keys_b,
                    seqs_b,
                    atoms_arg,
                    atom_mask_arg,
                    residue_index_arg,
                    asym_id_arg,
                    entity_id_arg,
                    interface_asym_id_arg,
                    seq_mask_arg,
                    flags_arg,
                    dropout_arr,
                    sw_arr,
                    oh_arr,
                    temp_arr,
                    ls_arr,
                    *pred_extra,
                )

            def _batched_predict(
                states_batch: list[ProteinStates],
                round_model: str,
                keys_b: Array,
            ) -> list[StructurePredictions]:
                packed_all, seqs_b, static_shared, pure_tmpl_ok, static_args = _prepare_batch_predict_context(
                    states_batch, round_model
                )
                chain_names, true_lengths, chain_lengths, residue_count, _padded_residue_count = packed_all[0][:5]
                pos_b, mask_b, metrics_b = _call_vmapped_predict_raw(
                    states_batch, round_model, keys_b, seqs_b, packed_all, static_shared, pure_tmpl_ok, static_args
                )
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

            def _single_predict(
                slot_states: ProteinStates,
                round_model: str,
                key_t: Array,
            ) -> StructurePredictions:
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
                subbatch = _resolve_model_subbatch(model, padded_residue_count, is_inference=True)
                static_embeds = _maybe_static_embeds_for_predict(
                    model,
                    round_model,
                    slot_states[state_name],
                    chain_names,
                    chain_lengths,
                    seq_t,
                    atoms_t,
                    atom_mask_t,
                    flags_t,
                    residue_index_t,
                    asym_id_t,
                    entity_id_t,
                    seq_mask_t,
                    target_flexibility,
                ) if self._metal_optimizations else None
                has_static_embeds = static_embeds is not None
                trunk_slabs = _maybe_trunk_slabs(
                    model,
                    round_model,
                    is_validation=bool(getattr(model, "is_validation", False)),
                    num_recycle=num_recycle,
                    batched=False,
                ) if self._metal_optimizations else None
                has_trunk_slabs = trunk_slabs is not None
                single_pred_kwargs: dict[str, Any] = dict(
                    num_recycle=num_recycle,
                    target_flexibility=target_flexibility,
                    large_complex_initialization=large_complex_initialization,
                    static_no_dropout=static_no_dropout,
                    subbatch_size=subbatch,
                )
                if has_static_embeds:
                    single_pred_kwargs["has_static_embeds"] = True
                if has_trunk_slabs:
                    single_pred_kwargs["has_trunk_slabs"] = True
                single_pred = model._compiled_complex_prediction(
                    round_model,
                    padded_residue_count,
                    **single_pred_kwargs,
                )
                pred_extra = ((static_embeds,) if has_static_embeds else ()) + (
                    (trunk_slabs,) if has_trunk_slabs else ()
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
                    *pred_extra,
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

            # Check eligibility for zero-sync on-device T=B mutate loop:
            # exact PRNG/proposal/selection parity with SemigreedySequenceSampler,
            # zero host syncs across all mutate steps, distogram never copied to host.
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
                self._metal_optimizations and batched_mutate_enabled()
                and compiled_weighted_design_loss is _ORIG_COMPILED_WEIGHTED_DESIGN_LOSS
                and not multi_chain_binders
                and not has_full_recorder
                and all(len(st) == 1 and state_name in st for st in cur_states)
                and all(_prng_supports_key_vmap(_normalize_device_key(mutation_keys[t])) for t in range(bs))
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
                # Pack static inputs ONCE for the entire mutate stage; sequences evolve on-device.
                packed_0, seqs_b, static_shared_0, pure_tmpl_ok_0, static_args_0 = _prepare_batch_predict_context(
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
                weights_arr = tuple(jnp.asarray(losses_ref[n].weight, dtype=jnp.float32) for n in active_loss_names)
                iface_mask_names = tuple(n for n in active_loss_names if losses_ref[n].interface_mask is not None)
                iface_masks_arr = tuple(losses_ref[n].interface_mask for n in iface_mask_names)
                active_arr_m = jnp.asarray(active_mask, dtype=bool)
                best_loss_b = jnp.full((bs,), jnp.inf, dtype=jnp.float32)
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
                # Ensure model family packing stays valid across mutate_models; only re-pack if family changes.
                cur_family_0 = getattr(model, "model_families", {}).get(mutate_models[0], mutate_models[0])
                post_fn_cache: dict[tuple, Callable] = {}
                for step_idx, round_model in enumerate(mutate_models):
                    round_family = getattr(model, "model_families", {}).get(round_model, round_model)
                    if round_family != cur_family_0:
                        # Repack static inputs for a different model family (e.g. multimer vs monomer).
                        cur_family_0 = round_family
                        packed_0, _seqs_tmp, static_shared_0, pure_tmpl_ok_0, static_args_0 = _prepare_batch_predict_context(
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
                        cur_states,
                        round_model,
                        round_keys,
                        seqs_b,
                        packed_0,
                        static_shared_0,
                        pure_tmpl_ok_0,
                        static_args_0,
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
                    # Release large [B, N, N, 64] distogram & raw predict buffers before next step.
                    pos_b = None
                    mask_b = None
                    metrics_b = None
                    if has_async_recorder and recorders is not None:
                        for t in range(bs):
                            rec = recorders[t] if t < len(recorders) else None
                            if rec is not None and active_mask[t]:
                                scalars_t = {mk: val[t] for mk, val in scalars_b.items()}
                                rec._pending_metric_rows.append((rec.design_stage, step_idx + 1, scalars_t))
                # Rebuild winning sequences onto immutable original target templates once at stage end.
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

                # Ensure final winning sequences sit on immutable original target templates.
                for t in range(bs):
                    if active_mask[t]:
                        cur_states[t] = transfer_binder_sequences(orig_states[t], cur_states[t])

            # Gate predictions (mutate_gate_draws >= 1): draw gate models independently
            # per slot & draw from model.models (matching serial gate_predictions) instead
            # of reusing mutate_models[-1].
            draws = max(1, int(gate_draws or 1))
            if gate_models is not None and len(gate_models) < draws:
                raise ValueError(f"Provided gate_models has {len(gate_models)} entries, need at least {draws}.")
            best_gate_loss: list[float | None] = [None] * bs
            gate_preds: list[StructurePredictions | None] = [None] * bs
            model_pool = tuple(model.models)
            use_grouped_gate = self._metal_optimizations and grouped_gate_draws_enabled()
            pad_singleton = self._metal_optimizations and pad_singleton_gate_enabled()
            strip_gate_dist = self._metal_optimizations and strip_best_distogram_enabled()
            for draw_idx in range(draws):
                if gate_models is not None:
                    chosen_gate_models = [gate_models[draw_idx]] * bs
                else:
                    gate_model_keys, slot_keys = _split_batched_keys(slot_keys)
                    if self._metal_optimizations and grouped_gate_draws_enabled() and bs > 1 and _prng_supports_key_vmap(gate_model_keys[0]):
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
                elif use_grouped_gate:
                    preds_by_slot = {}
                    for gate_model, group_slots in groups.items():
                        g_len = len(group_slots)
                        if g_len == bs:
                            preds_list = _batched_predict(cur_states, gate_model, round_keys)
                            for slot_t in group_slots:
                                preds_by_slot[slot_t] = preds_list[slot_t]
                            continue
                        if g_len >= 2 and g_len in SUPPORTED_BATCH_SIZES and not pad_singleton:
                            with self._lock:
                                compact_r = self._compact_runners.get(g_len)
                            if compact_r is not None:
                                g_states = [cur_states[i] for i in group_slots]
                                g_keys = round_keys[jnp.asarray(group_slots, dtype=jnp.int32)]
                                g_packed = [
                                    model._pack_prediction_inputs(st[state_name], gate_model, bucket_size)
                                    for st in g_states
                                ]
                                g_cn, g_tl, g_cl, g_rc, g_prc = g_packed[0][:5]
                                g_shared = all(
                                    _array_content_equal(g_packed[i][j], g_packed[0][j])
                                    for i in range(1, g_len)
                                    for j in range(6, 14)
                                )
                                g_pure = (
                                    _pure_template_seqs_match_batch(g_packed, g_packed[0][8], g_cn, g_cl)
                                    if g_shared
                                    else False
                                )
                                g_se = (
                                    _maybe_static_embeds_for_predict(
                                        model, gate_model, g_states[0][state_name],
                                        g_cn, g_cl, g_packed[0][5], g_packed[0][6], g_packed[0][7],
                                        g_packed[0][8], g_packed[0][9], g_packed[0][10], g_packed[0][11],
                                        g_packed[0][13], target_flexibility,
                                    )
                                    if (g_shared and g_pure)
                                    else None
                                )
                                g_ts = _maybe_trunk_slabs(
                                    model, gate_model,
                                    is_validation=bool(getattr(model, "is_validation", False)),
                                    num_recycle=num_recycle,
                                    batched=True,
                                )
                                if compact_r._has_cached_vmapped_predict(
                                    gate_model, g_prc,
                                    num_recycle=num_recycle,
                                    target_flexibility=target_flexibility,
                                    large_complex_initialization=large_complex_initialization,
                                    static_no_dropout=static_no_dropout,
                                    key_dtype=g_keys.dtype,
                                    key_shape=tuple(g_keys.shape[1:]),
                                    batch_static_inputs=not g_shared,
                                    has_static_embeds=g_se is not None,
                                    has_trunk_slabs=g_ts is not None,
                                ):
                                    g_vmapped = compact_r._get_vmapped_predict_fn(
                                        gate_model, g_prc,
                                        num_recycle=num_recycle,
                                        target_flexibility=target_flexibility,
                                        large_complex_initialization=large_complex_initialization,
                                        static_no_dropout=static_no_dropout,
                                        key_dtype=g_keys.dtype,
                                        key_shape=tuple(g_keys.shape[1:]),
                                        batch_static_inputs=not g_shared,
                                        has_static_embeds=g_se is not None,
                                        has_trunk_slabs=g_ts is not None,
                                    )
                                    g_seqs = jnp.stack([p[5] for p in g_packed], axis=0)
                                    if g_shared:
                                        g_a, g_am, g_fl, g_ri, g_ay, g_en, g_if, g_sm = g_packed[0][6:14]
                                    else:
                                        g_a = jnp.stack([p[6] for p in g_packed], axis=0)
                                        g_am = jnp.stack([p[7] for p in g_packed], axis=0)
                                        g_fl = jnp.stack([p[8] for p in g_packed], axis=0)
                                        g_ri = jnp.stack([p[9] for p in g_packed], axis=0)
                                        g_ay = jnp.stack([p[10] for p in g_packed], axis=0)
                                        g_en = jnp.stack([p[11] for p in g_packed], axis=0)
                                        g_if = jnp.stack([p[12] for p in g_packed], axis=0)
                                        g_sm = jnp.stack([p[13] for p in g_packed], axis=0)
                                    g_extra = ((g_se,) if g_se is not None else ()) + ((g_ts,) if g_ts is not None else ())
                                    g_pos, g_msk, g_met = g_vmapped(
                                        model.model_parameters[gate_model], g_keys, g_seqs,
                                        g_a, g_am, g_ri, g_ay, g_en, g_if, g_sm, g_fl,
                                        dropout_arr, sw_arr, oh_arr, temp_arr, ls_arr, *g_extra,
                                    )
                                    for local_i, slot_t in enumerate(group_slots):
                                        met_i = jax.tree_util.tree_map(lambda x, idx=local_i: x[idx], g_met)
                                        pred_i = _slice_predict_output(
                                            g_states[local_i][state_name], g_cn, g_cl, g_tl, g_rc,
                                            g_pos[local_i], g_msk[local_i], met_i,
                                            fast_kernels=bool(model.fast_kernels),
                                            atoms=g_packed[local_i][6],
                                            atom_mask=g_packed[local_i][7],
                                            flags=g_packed[local_i][8],
                                        )
                                        preds_by_slot[slot_t] = {state_name: pred_i}
                                    continue
                        if pad_singleton and bs > 1:
                            reuse_tb = False
                            p0 = model._pack_prediction_inputs(cur_states[group_slots[0]][state_name], gate_model, bucket_size)
                            padded_rc_g = p0[4]
                            has_se_g = (
                                _maybe_static_embeds_for_predict(
                                    model,
                                    gate_model,
                                    cur_states[group_slots[0]][state_name],
                                    p0[0], p0[2], p0[5], p0[6], p0[7], p0[8], p0[9], p0[10], p0[11], p0[13],
                                    target_flexibility,
                                )
                                is not None
                            )
                            has_ts_g = (
                                _maybe_trunk_slabs(
                                    model,
                                    gate_model,
                                    is_validation=bool(getattr(model, "is_validation", False)),
                                    num_recycle=num_recycle,
                                    batched=True,
                                )
                                is not None
                            )
                            reuse_tb = self._has_cached_vmapped_predict(
                                gate_model,
                                padded_rc_g,
                                num_recycle=num_recycle,
                                target_flexibility=target_flexibility,
                                large_complex_initialization=large_complex_initialization,
                                static_no_dropout=static_no_dropout,
                                key_dtype=round_keys.dtype,
                                key_shape=tuple(round_keys.shape[1:]),
                                batch_static_inputs=False,
                                has_static_embeds=has_se_g,
                                has_trunk_slabs=has_ts_g,
                            )
                            if reuse_tb:
                                padded_idx = group_slots + [group_slots[0]] * (bs - g_len)
                                g_states = [cur_states[i] for i in padded_idx]
                                g_keys = round_keys[jnp.asarray(padded_idx, dtype=jnp.int32)]
                                g_preds = _batched_predict(g_states, gate_model, g_keys)
                                for local_i, slot_t in enumerate(group_slots):
                                    preds_by_slot[slot_t] = g_preds[local_i]
                                continue
                        for slot_t in group_slots:
                            preds_by_slot[slot_t] = _single_predict(cur_states[slot_t], gate_model, round_keys[slot_t])
                else:
                    preds_by_slot = {
                        t: _single_predict(cur_states[t], chosen_gate_models[t], round_keys[t])
                        for t in range(bs)
                        if active_mask[t]
                    }
                for t, pred_t in preds_by_slot.items():
                    if draws <= 1:
                        gate_preds[t] = (
                            {sn: StructurePrediction(pr.protein_complex, {k: v for k, v in pr.metrics.items() if k != "distogram"}) for sn, pr in pred_t.items()}
                            if strip_gate_dist
                            else pred_t
                        )
                    else:
                        g_loss = float(compiled_weighted_design_loss(losses_ref, cur_states[t], pred_t))
                        if best_gate_loss[t] is None or g_loss < best_gate_loss[t]:
                            best_gate_loss[t] = g_loss
                            gate_preds[t] = (
                                {sn: StructurePrediction(pr.protein_complex, {k: v for k, v in pr.metrics.items() if k != "distogram"}) for sn, pr in pred_t.items()}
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
        """Run ``1 <= len(items) <= self.batch_size`` compatible trajectories in lockstep.

        Partial tail batches (``len(items) < self.batch_size``) are padded by
        cloning ``items[0]`` with ``active_mask=False`` so compiled shapes never
        change. Only the real ``len(items)`` results are returned.
        """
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
        # Shared batch model sampling policy: all slots in a batch step through
        # the same balanced permutation of model.models, seeded deterministically
        # from (campaign_seed, batch_identity) so resumed campaigns reproduce the
        # exact same schedule as uninterrupted runs.
        full_schedule = self._resolve_stage_models(total_rounds, round_offset=0, seed_override=batch_seed)

        # Build independent per-slot keys, recorders, early-exit states.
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

        round_cursor = 0
        design_dropout = bool(settings.get("design_dropout", DEFAULT_SETTINGS["design_dropout"]))
        compact_enabled = self._metal_optimizations and design_slot_compact_enabled()
        compacted_stage_widths: dict[str, int] = {}
        post_screen_slot_rounds = 0
        for stage_name in STAGE_NAMES:
            n_steps = int(stage_rounds[stage_name])
            stage_models = full_schedule[round_cursor : round_cursor + n_steps]
            round_cursor += n_steps
            active_idx = [t for t in range(bs) if active_mask[t]]
            if not active_idx or n_steps <= 0:
                continue
            stage_bs = canonical_compact_batch_size(len(active_idx), bs) if compact_enabled else bs
            compacted_stage_widths[stage_name] = stage_bs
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
                # Use FixedTargetSchedule-like dummy with no peak tracking (single-target only).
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

        # Batched forward-only mutate polish stage.
        mutate_models = full_schedule[round_cursor : round_cursor + mutate_steps]
        mut_active_idx = [t for t in range(bs) if active_mask[t]]
        if mut_active_idx and mutate_steps > 0:
            mut_stage_bs = canonical_compact_batch_size(len(mut_active_idx), bs) if compact_enabled else bs
            compacted_stage_widths["mutate"] = mut_stage_bs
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

            for t in range(bs):
                if not active_mask[t]:
                    continue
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

        # Final stage filters per surviving slot.
        from bindcraft.filters import design_stage_filters, evaluate_design_filters

        results: list[TrajectoryBatchResult] = []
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
