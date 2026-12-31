# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
# Governed by the Ariax Bio Source-Available License 1.2 (see LICENSE).

"""Native T-batched AlphaFold2 candidate validation helpers for Apple Silicon Metal.

Automatically activates on Metal when the loaded plugin advertises native
T-batched FFI kernels (``caps & 0x80``, i.e. ``fbc7``+) or when explicitly
overridden via ``TC2_METAL_VAL_BATCH_SIZE``. Falls back safely to ``B=1`` on
``fbc4``/``fbc6`` where FFI ``vmap_method`` is ``"sequential"``, and works
directly on CPU JAX for deterministic unit verification.
"""
from __future__ import annotations

from bindcraft._engine import metal as metal_engine
from collections.abc import Callable, Mapping, Sequence
import math
import os
import threading
from typing import Any
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from bindcraft.protein import Protein, ProteinStates, StructurePrediction, StructurePredictions

# Capability flag advertised by fbc7+ MetalJAX plugins with native T-batched FFI kernels.
CAP_BATCHED_FFI = 0x80

ENV_VAL_BATCH_SIZE = "TC2_METAL_VAL_BATCH_SIZE"
ENV_SLC_VAL_BATCH = "TC2_METAL_SLC_VAL_BATCH"
_MAX_EXPLICIT_BATCH_SIZE = 16
_FOOTPRINT_HEADROOM_FRACTION = 0.55
_COMPLEX_B10_MIN_AVAIL_GIB = 12.0
_PRESSURE_WARN_MAX_BATCH = 2
_TRUE_VALUES = frozenset({"1", "true", "t", "yes", "y", "on"})
_FALSE_VALUES = frozenset({"0", "false", "f", "no", "n", "off"})


def slc_val_batch_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return False when ``TC2_METAL_SLC_VAL_BATCH=0`` opts out of SLC-aware ``B_val(N)``."""
    mapping = os.environ if env is None else env
    raw = str(mapping.get(ENV_SLC_VAL_BATCH, "")).strip().lower()
    if not raw:
        return True
    return raw not in _FALSE_VALUES


def _estimate_val_footprint_gib(
    batch_size: int,
    padded_len: int,
    *,
    is_monomer: bool | None = None,
) -> float:
    """Estimate peak T0 validation unified-memory footprint in GiB.

    Calibrated on M5 Max (``num_recycle=3``):
      * ``complex_192``: ``B=8`` measured ``4.365 GiB``, ``B=10`` measured ``5.299 GiB``
        (model: ``2.2 + 0.35 * B * (pl / 192)^2`` -> ``5.00 GiB`` at ``B=8``, ``5.70 GiB`` at ``B=10``).
      * ``monomer_64``: ``B=10`` measured ``2.517 GiB`` lifetime total including Python+weights
        (model: ``1.0 + 0.08 * B * (pl / 64)^2`` -> ``1.80 GiB`` at ``B=10``).
    """
    b = max(1, int(batch_size))
    pl = max(1, int(padded_len))
    monomer = (pl <= 112) if is_monomer is None else bool(is_monomer)
    if monomer:
        return 1.0 + 0.08 * b * ((pl / 64.0) ** 2)
    return 2.2 + 0.35 * b * ((pl / 192.0) ** 2)


def _live_memory_headroom_and_pressure(
    *,
    budget_gib: float | None = None,
    available_ram_gib: float | None = None,
    pressure_level: int | None = None,
) -> tuple[float | None, int]:
    """Return ``(effective_avail_gib, pressure_level)`` combining governor budget and live OS telemetry.

    On live Metal queries (``budget_gib is None and available_ram_gib is None and
    pressure_level is None``), any failure or missing/non-finite live memory snapshot
    returns ``(None, pressure)`` rather than falling back to the cached governor budget
    so callers fail closed to ``B=1``.
    """
    eff_budget = _effective_budget_gib(budget_gib)
    live_avail: float | None = None
    if available_ram_gib is not None:
        val = float(available_ram_gib)
        if not math.isfinite(val):
            return None, (int(pressure_level) if pressure_level is not None else 1)
        live_avail = val
    pressure = int(pressure_level) if pressure_level is not None else 1
    if budget_gib is None and available_ram_gib is None and pressure_level is None:
        try:
            from bindcraft._engine.metal import memory as mem_policy

            snap = mem_policy.query_unified_memory()
            pressure = int(getattr(snap, "pressure_level", 1) or 1)
            total_bytes = int(getattr(snap, "total_bytes", 0) or 0)
            if total_bytes > 0:
                claimed_bytes = int(getattr(snap, "claimed_bytes", 0) or 0)
                cand_avail = float(max(0, total_bytes - claimed_bytes)) / float(1 << 30)
                if math.isfinite(cand_avail):
                    live_avail = cand_avail
        except Exception:
            live_avail = None
        if live_avail is None:
            return None, pressure
    if eff_budget is not None and live_avail is not None:
        eff_avail: float | None = min(eff_budget, live_avail)
    elif live_avail is not None:
        eff_avail = live_avail
    else:
        eff_avail = eff_budget
    return eff_avail, pressure


def _clamp_val_width_for_headroom(
    width: int,
    padded_len: int | None,
    *,
    effective_avail_gib: float | None,
    pressure_level: int = 1,
    is_monomer: bool | None = None,
    explicit: bool = False,
    missing_telemetry_fail_closed: bool = False,
) -> int:
    """Clamp ``width`` to fit ``<= 0.55 * effective_avail_gib`` and live OS memory pressure."""
    cur = max(1, int(width))
    if cur <= 1:
        return 1
    orig = cur
    reason: str | None = None
    pressure = int(pressure_level)
    if pressure >= 4:
        cur = 1
        reason = f"critical memory pressure (level={pressure})"
    elif pressure >= 2 and cur > _PRESSURE_WARN_MAX_BATCH:
        cur = _PRESSURE_WARN_MAX_BATCH
        reason = f"elevated memory pressure (level={pressure})"
    if cur > 1:
        if effective_avail_gib is None or not math.isfinite(float(effective_avail_gib)):
            if missing_telemetry_fail_closed:
                cur = 1
                reason = "missing available RAM telemetry"
        else:
            avail = max(0.0, float(effective_avail_gib))
            limit_gib = _FOOTPRINT_HEADROOM_FRACTION * avail
            pl = 192 if padded_len is None else int(padded_len)
            if _estimate_val_footprint_gib(cur, pl, is_monomer=is_monomer) > limit_gib:
                fit = 1
                for cand_b in range(cur - 1, 0, -1):
                    if _estimate_val_footprint_gib(cand_b, pl, is_monomer=is_monomer) <= limit_gib:
                        fit = cand_b
                        break
                cur = fit
                reason = (
                    f"estimated validation footprint "
                    f"{_estimate_val_footprint_gib(orig, pl, is_monomer=is_monomer):.2f} GiB "
                    f"> {_FOOTPRINT_HEADROOM_FRACTION:.2f} * {avail:.1f} GiB ({limit_gib:.2f} GiB) for pl={pl}"
                )
    if explicit and cur < orig and reason is not None:
        warnings.warn(
            f"Backing off explicit {ENV_VAL_BATCH_SIZE}={orig} to B={cur}: {reason}.",
            RuntimeWarning,
            stacklevel=3,
        )
    return cur

# Predict arg order matches AlphaFoldDesignModel._compiled_complex_prediction (16 args):
#   (params, key, sequence, atoms, atom_mask, residue_index, asym_id, entity_id,
#    interface_asym_id, seq_mask, flags, dropout, softmax_weight, one_hot_weight,
#    temperature, logit_scale)
_PREDICT_STATIC_IN_AXES = (None, 0, 0, None, None, None, None, None, None, None, None, None, None, None, None, None)
_PREDICT_DYNAMIC_SCALARS_IN_AXES = (None, 0, 0, None, None, None, None, None, None, None, None, None, 0, 0, 0, 0)

_RAW_TEMPLATE_FIELDS = ("atoms", "atom_mask", "flags", "residue_index")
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
    """Unwrap a ``jax.jit`` callable without stripping ``value_and_grad`` wrappers."""
    if hasattr(fn, "lower") and hasattr(fn, "__wrapped__"):
        return fn.__wrapped__
    return fn


def metal_plugin_has_batched_ffi(caps: int | None = None) -> bool:
    """Return True iff the active MetalJAX plugin advertises native T-batched FFI (``caps & 0x80``)."""
    if caps is None:
        try:

            caps = metal_engine.kernels.metal_plugin_capabilities()
        except Exception:
            return False
    return bool(int(caps) & CAP_BATCHED_FFI)


def _effective_budget_gib(budget_gib: float | None = None) -> float | None:
    if budget_gib is not None:
        val = float(budget_gib)
        return val if val > 0.0 else None
    candidates = [b for b in (metal_engine.system_memory_ceiling_bytes(), metal_engine.memory_budget_bytes()) if b]
    if not candidates:
        return None
    return float(min(candidates)) / float(1 << 30)


def parse_metal_val_batch_size(raw: str | None = None) -> int | str:
    """Parse ``TC2_METAL_VAL_BATCH_SIZE`` returning ``'auto'`` or an integer in ``[1, 16]``.

    Accepted values:
      * Unset / empty / ``'auto'``: ``'auto'``
      * ``'0'`` / ``'off'`` / ``'false'`` / ``'no'`` / ``'1'``: ``1`` (serial)
      * Positive integer ``2..16``: explicit fixed static batch width (clamped to ``<= 16``)
    """
    value = os.environ.get(ENV_VAL_BATCH_SIZE, "") if raw is None else raw
    norm = str(value).strip().lower()
    if not norm or norm == "auto":
        return "auto"
    if norm in _FALSE_VALUES:
        return 1
    try:
        parsed = int(norm)
    except ValueError as exc:
        raise ValueError(
            f"Invalid {ENV_VAL_BATCH_SIZE}={value!r}; expected 'auto', '1', '2', '4', '5', '10', or an integer in 1..{_MAX_EXPLICIT_BATCH_SIZE}."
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
    budget_gib: float | None,
    candidate_count: int = 1,
    available_ram_gib: float | None = None,
    pressure_level: int | None = None,
    is_monomer: bool | None = None,
    env: Mapping[str, str] | None = None,
) -> int:
    """Pick a footprint-aware static ``B_val`` per padded-length tier across 16–512 GiB Macs.

    Calibrated ABBA on M5 Max 128 GB (``num_recycle=3``):
      * ``complex_192`` (``model_1_ptm``, ``max_abs_diff=0.0``, ``pageouts_delta=0``):
        - 40 cands: ``B=8`` (14700.4 ms, 4.365 GiB) BEAT ``B=10`` (15059.7 ms, 5.299 GiB)
          by ``-359.3 ms`` (``-2.44%``) -> keep ``B=8`` for multiples of 8 (e.g. 40, 80).
        - 20 cands: ``B=10`` (7925.1 ms, 2 calls, 0% pad waste) BEAT ``B=8``
          (9146.7 ms, 3 calls, 16.7% pad waste) by ``-1221.6 ms`` (``-13.36%``) ->
          enable ``B=10`` on ``113..256`` when ``n_cands % 10 == 0 and n_cands % 8 != 0``
          (i.e. 10, 20, 30, 50, 60, 70) and ``effective_avail_gib >= 12.0 GiB``.
      * ``monomer_64`` (``model_1_ptm``): ``B=10`` beat ``B=8`` by
        ``-5.15%`` (``max_diff=0.0``, peak ``2.517 GiB`` lifetime total) ->
        enable ``B=10`` on ``<=112`` batches divisible by 10 even on 16 GiB Macs
        (opt-out via ``TC2_METAL_SLC_VAL_BATCH=0``).
    """
    eff_avail, eff_pressure = _live_memory_headroom_and_pressure(
        budget_gib=budget_gib,
        available_ram_gib=available_ram_gib,
        pressure_level=pressure_level,
    )
    if eff_pressure >= 4:
        return 1
    n_cands = int(candidate_count)
    slc_on = slc_val_batch_enabled(env)
    if padded_len is None:
        if eff_avail is None or not math.isfinite(float(eff_avail)):
            return 1
        elif eff_avail >= _COMPLEX_B10_MIN_AVAIL_GIB:
            base = 10 if (slc_on and n_cands >= 10 and n_cands % 10 == 0 and n_cands % 8 != 0) else 8
        elif eff_avail >= 6.55:
            # Allow collecting 10 monomer candidates at chunk level on 16 GiB Macs while
            # per-state metal_val_batch_size still sizes complex_192 down to B=4..5.
            base = 10 if (slc_on and n_cands >= 10 and n_cands % 10 == 0 and _estimate_val_footprint_gib(10, 64, is_monomer=True) <= _FOOTPRINT_HEADROOM_FRACTION * eff_avail and eff_pressure == 1) else (5 if (n_cands % 5 == 0 and _estimate_val_footprint_gib(5, 192, is_monomer=False) <= _FOOTPRINT_HEADROOM_FRACTION * eff_avail) else 4)
        else:
            base = 2 if eff_avail >= 5.27 else 1
        return min(base, _PRESSURE_WARN_MAX_BATCH) if eff_pressure >= 2 else base

    if eff_avail is None or not math.isfinite(float(eff_avail)):
        return 1
    pl = int(padded_len)
    monomer = (pl <= 112) if is_monomer is None else bool(is_monomer)
    if monomer and pl <= 128:
        if slc_on and n_cands >= 10 and (n_cands % 10 == 0):
            base = 10
        else:
            base = 8
    elif pl <= 256:
        if eff_avail < _COMPLEX_B10_MIN_AVAIL_GIB:
            # Typical 16 GiB Mac live headroom (< 12 GiB free): run complex_192 at B=4..5.
            base = 5 if (n_cands >= 5 and n_cands % 5 == 0) else 4
        elif slc_on and n_cands >= 10 and (n_cands % 10 == 0) and (n_cands % 8 != 0):
            base = 10
        else:
            base = 8
    elif pl <= 512:
        base = 2
    else:
        return 1

    return _clamp_val_width_for_headroom(
        base,
        pl,
        effective_avail_gib=eff_avail,
        pressure_level=eff_pressure,
        is_monomer=monomer,
        explicit=False,
        missing_telemetry_fail_closed=True,
    )


def metal_val_chunk_size(
    candidate_count: int = 1,
    *,
    caps: int | None = None,
    is_metal: bool | None = None,
    budget_gib: float | None = None,
    available_ram_gib: float | None = None,
    pressure_level: int | None = None,
    raw_mode: str | None = None,
    env: Mapping[str, str] | None = None,
) -> int:
    """Return candidate collection chunk size for batched validation (``1`` = serial)."""
    n_cands = int(candidate_count)
    if n_cands < 2:
        return 1
    environ = os.environ if env is None else env
    mode = parse_metal_val_batch_size(environ.get(ENV_VAL_BATCH_SIZE, "") if raw_mode is None else raw_mode)
    if isinstance(mode, int):
        if mode <= 1:
            return 1
        on_metal = metal_engine.is_metal_backend() if is_metal is None else bool(is_metal)
        enforce_safety = (
            on_metal
            or budget_gib is not None
            or available_ram_gib is not None
            or pressure_level is not None
        )
        if enforce_safety:
            eff_avail, eff_pressure = _live_memory_headroom_and_pressure(
                budget_gib=budget_gib,
                available_ram_gib=available_ram_gib,
                pressure_level=pressure_level,
            )
            mode = _clamp_val_width_for_headroom(
                mode,
                None,
                effective_avail_gib=eff_avail,
                pressure_level=eff_pressure,
                is_monomer=False,
                explicit=True,
                missing_telemetry_fail_closed=(on_metal or available_ram_gib is not None),
            )
        return 1 if mode <= 1 else min(n_cands, mode)
    on_metal = metal_engine.is_metal_backend() if is_metal is None else bool(is_metal)
    if not on_metal or not metal_plugin_has_batched_ffi(caps):
        return 1
    return min(
        n_cands,
        _auto_batch_width(
            None,
            budget_gib=budget_gib,
            candidate_count=n_cands,
            available_ram_gib=available_ram_gib,
            pressure_level=pressure_level,
            env=environ,
        ),
    )


def metal_val_batch_size(
    candidate_count: int = 1,
    *,
    padded_len: int | None = None,
    caps: int | None = None,
    is_metal: bool | None = None,
    budget_gib: float | None = None,
    available_ram_gib: float | None = None,
    pressure_level: int | None = None,
    is_monomer: bool | None = None,
    raw_mode: str | None = None,
    env: Mapping[str, str] | None = None,
) -> int:
    """Return effective static per-state validation batch width ``B_val`` (``1`` = serial).

    Policy:
      * ``TC2_METAL_VAL_BATCH_SIZE=auto`` (default):
          - Non-Metal backends: ``1`` (no behavioral change on CUDA/TPU/CPU).
          - Metal without ``caps & 0x80`` (``fbc4``/``fbc6`` sequential FFI): ``1``.
          - Metal with ``caps & 0x80`` (``fbc7``+ native T-batched FFI):
            footprint-aware width sized against ``0.55 * effective_avail_gib`` and
            live OS memory pressure (``<=2`` under WARNING, ``1`` under CRITICAL).
            Unlocks ``monomer_64 B=10`` on 16–512 GiB Macs, ``complex_192 B=4..5`` on
            16 GiB Macs, ``complex_192 B=8`` on 24–512 GiB Macs (and ``B=10`` for
            multiples of 10 not divisible by 8, e.g. 10/20/30).
      * Explicit integer override (e.g. ``2``, ``4``, ``5``, ``10``): clamped against
        live headroom and OS memory pressure on Metal (emitting ``RuntimeWarning``).
    """
    n_cands = int(candidate_count)
    if n_cands < 2:
        return 1
    environ = os.environ if env is None else env
    mode = parse_metal_val_batch_size(environ.get(ENV_VAL_BATCH_SIZE, "") if raw_mode is None else raw_mode)
    if isinstance(mode, int):
        if mode <= 1:
            return 1
        on_metal = metal_engine.is_metal_backend() if is_metal is None else bool(is_metal)
        enforce_safety = (
            on_metal
            or budget_gib is not None
            or available_ram_gib is not None
            or pressure_level is not None
        )
        if enforce_safety:
            eff_avail, eff_pressure = _live_memory_headroom_and_pressure(
                budget_gib=budget_gib,
                available_ram_gib=available_ram_gib,
                pressure_level=pressure_level,
            )
            mode = _clamp_val_width_for_headroom(
                mode,
                padded_len,
                effective_avail_gib=eff_avail,
                pressure_level=eff_pressure,
                is_monomer=is_monomer,
                explicit=True,
                missing_telemetry_fail_closed=(on_metal or available_ram_gib is not None),
            )
        return mode
    on_metal = metal_engine.is_metal_backend() if is_metal is None else bool(is_metal)
    if not on_metal or not metal_plugin_has_batched_ffi(caps):
        return 1
    return _auto_batch_width(
        padded_len,
        budget_gib=budget_gib,
        candidate_count=n_cands,
        available_ram_gib=available_ram_gib,
        pressure_level=pressure_level,
        is_monomer=is_monomer,
        env=environ,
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
    has_kv_perm: bool = False,
    has_static_embeds: bool = False,
    has_trunk_slabs: bool = False,
) -> Callable:
    """Wrap a single-complex predict function into ``jax.jit(jax.vmap(...))``.

    Shares frozen ``model_parameters``, target/template arrays, and optional
    ``tri_attn_kv_perm``/``static_embeds``/``trunk_slabs`` across ``B`` candidates while mapping
    ``key`` and ``sequence`` along axis 0.
    """
    inner = _unwrap_jit(predict_arrays_fn)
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
) -> dict[str, jax.Array] | None:
    fn = getattr(model, "_get_or_compute_trunk_slabs", None)
    if not callable(fn):
        return None
    return fn(model_name, is_validation=is_validation, num_recycle=num_recycle, batched=batched)


def _model_env_cache_sig(model: Any) -> tuple:
    fn = getattr(model, "_cuda_kernel_env_identity", None)
    return tuple(fn()) if callable(fn) else ()


def _maybe_static_embeds_for_predict(
    model: Any,
    model_name: str,
    protein_complex: dict[str, Protein],
    cnames: tuple[str, ...],
    clens: tuple[int, ...],
    arrs: dict[str, Any],
    target_flexibility: float,
) -> dict[str, jax.Array] | None:
    active_fn = getattr(model, "_static_embed_cache_active", None)
    get_fn = getattr(model, "_get_or_compute_static_embeds", None)
    if not (callable(active_fn) and callable(get_fn)):
        return None
    if not active_fn(model.model_families[model_name]):
        return None
    return get_fn(
        model_name,
        chain_names=cnames,
        chain_lengths=clens,
        sequence=arrs["sequence"],
        atoms=arrs["atoms"],
        atom_mask=arrs["atom_mask"],
        flags=arrs["flags"],
        residue_index=arrs["residue_index"],
        asym_id=arrs["asym_id"],
        entity_id=arrs["entity_id"],
        seq_mask=arrs["seq_mask"],
        target_flexibility=target_flexibility,
        cyclic_offset_mode=model.cyclic_offset_mode,
        raw_chain_seqs={name: protein_complex[name].sequence for name in cnames},
        layout_tag="pred",
    )


def _pure_template_seqs_match_chunk(
    prepared: Sequence[tuple],
    chunk: Sequence[int],
    flags_arr: Any,
    *,
    flags_np: np.ndarray | None = None,
    tmpl_seq_cache: dict[int, np.ndarray] | None = None,
    tmpl_idx: np.ndarray | None = None,
) -> bool:
    if len(chunk) <= 1:
        return True
    if tmpl_idx is None:
        from bindcraft.protein import ResidueFlags

        f_np = np.asarray(flags_arr) if flags_np is None else flags_np
        tmpl_mask = (f_np & int(ResidueFlags.TEMPLATE)) != 0
        if not bool(np.any(tmpl_mask)):
            return True
        design_mask = (f_np & int(ResidueFlags.DESIGN)) != 0
        if bool(np.any(tmpl_mask & design_mask)):
            return False
        tmpl_idx = np.flatnonzero(tmpl_mask)

    def _get_seq(p_idx: int) -> np.ndarray:
        if tmpl_seq_cache is not None and p_idx in tmpl_seq_cache:
            return tmpl_seq_cache[p_idx]
        arr = np.asarray(prepared[p_idx][2][5]["sequence"])
        if tmpl_seq_cache is not None:
            tmpl_seq_cache[p_idx] = arr
        return arr

    seq0_np = _get_seq(chunk[0])
    for p_idx in chunk[1:]:
        seq_i_np = _get_seq(p_idx)
        if seq_i_np.shape != seq0_np.shape or not bool(np.array_equal(seq_i_np[tmpl_idx], seq0_np[tmpl_idx])):
            return False
    return True


def _device_scalar_preserving_weak_type(model: Any, value: Any) -> jax.Array:
    """Reuse model._cached_device_scalar when present while preserving weak_type=True."""
    cached_fn = getattr(model, "_cached_device_scalar", None)
    if callable(cached_fn):
        return cached_fn(value)
    return jnp.asarray(value)


def _array_content_equal(a: Any, b: Any) -> bool:
    if a is b:
        return True
    na = np.asarray(a)
    nb = np.asarray(b)
    return na.shape == nb.shape and na.dtype == nb.dtype and bool(np.array_equal(na, nb))


def _raw_templates_match(
    comp_a: dict[str, Protein],
    comp_b: dict[str, Protein],
    chain_names: tuple[str, ...],
    *,
    ignore_non_template_atoms: bool = False,
) -> bool:
    from bindcraft.protein import ResidueFlags

    tmpl_bit = int(ResidueFlags.TEMPLATE)
    for cname in chain_names:
        pa, pb = comp_a[cname], comp_b[cname]
        if len(pa) != len(pb):
            return False
        if not _array_content_equal(pa.flags, pb.flags):
            return False
        if not _array_content_equal(pa.residue_index, pb.residue_index):
            return False
        if ignore_non_template_atoms:
            flags_np = np.asarray(pa.flags)
            tmpl_mask = (flags_np & tmpl_bit) != 0
            if not bool(np.all(tmpl_mask)):
                non_tmpl = ~tmpl_mask
                # Reject relaxed grouping if ignored non-template atoms contain NaN/Inf,
                # preventing 0.0 * non-finite = NaN contamination in shared Kabsch/reference ops.
                if not bool(np.all(np.isfinite(np.asarray(pa.atoms)[non_tmpl]))) or not bool(
                    np.all(np.isfinite(np.asarray(pb.atoms)[non_tmpl]))
                ):
                    return False
                if not bool(np.any(tmpl_mask)):
                    continue
                atoms_a, atoms_b = np.asarray(pa.atoms)[tmpl_mask], np.asarray(pb.atoms)[tmpl_mask]
                am_a, am_b = np.asarray(pa.atom_mask)[tmpl_mask], np.asarray(pb.atom_mask)[tmpl_mask]
                if atoms_a.dtype != atoms_b.dtype or not bool(np.array_equal(atoms_a, atoms_b)):
                    return False
                if am_a.dtype != am_b.dtype or not bool(np.array_equal(am_a, am_b)):
                    return False
                continue
        if not _array_content_equal(pa.atoms, pb.atoms):
            return False
        if not _array_content_equal(pa.atom_mask, pb.atom_mask):
            return False
    return True


def _effective_bucket_size(model: Any, protein_complex: dict[str, Protein]) -> int:
    fn = getattr(model, "_effective_length_bucket_size", None)
    if callable(fn):
        return int(fn(sum(len(p) for p in protein_complex.values())))
    return max(1, int(getattr(model, "length_bucket_size", 32)))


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


def _group_compatible_prediction_entries(
    prepared: list[tuple[int, dict[str, Protein], tuple]],
    *,
    ignore_non_template_atoms: bool = False,
) -> list[list[int]]:
    """Group candidate indices sharing identical shapes, dtypes, and target/template arrays."""
    groups: list[list[int]] = []
    group_meta: list[tuple[tuple, dict[str, Protein], dict[str, Any]]] = []
    for pos_idx, (_orig_idx, pcomp, meta) in enumerate(prepared):
        cnames, clens, tlens, res_cnt, pad_n, arrs = meta
        sig = (
            cnames,
            clens,
            tlens,
            res_cnt,
            pad_n,
            str(arrs["sequence"].dtype),
            str(arrs["atoms"].dtype),
            str(arrs["flags"].dtype),
        )
        matched = -1
        for g_idx, (g_sig, g_comp, g_arrs) in enumerate(group_meta):
            if g_sig != sig:
                continue
            if _raw_templates_match(
                g_comp,
                pcomp,
                cnames,
                ignore_non_template_atoms=ignore_non_template_atoms,
            ) or all(
                _array_content_equal(g_arrs[k], arrs[k]) for k in _PACKED_TEMPLATE_KEYS
            ):
                matched = g_idx
                break
        if matched >= 0:
            groups[matched].append(pos_idx)
        else:
            groups.append([pos_idx])
            group_meta.append((sig, pcomp, arrs))
    return groups


def _is_protein_complex(mapping: Any) -> bool:
    if not isinstance(mapping, dict) or not mapping:
        return False
    first_val = next(iter(mapping.values()))
    return isinstance(first_val, Protein)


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
) -> StructurePrediction:
    if key is not None:
        if supports_batched_validation(model):
            from bindcraft.af import accel

            lock = getattr(model, "_state_lock", None)
            ctx = lock if lock is not None else threading.Lock()
            with ctx:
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
                static_embeds = _maybe_static_embeds_for_predict(
                    model, model_name, protein_complex, cnames, clens, arrs, target_flexibility
                )
                has_static_embeds = static_embeds is not None
                trunk_slabs = _maybe_trunk_slabs(
                    model,
                    model_name,
                    is_validation=bool(getattr(model, "is_validation", False)),
                    num_recycle=num_recycle,
                    batched=False,
                )
                has_trunk_slabs = trunk_slabs is not None
                single_kwargs: dict[str, Any] = dict(
                    num_recycle=num_recycle,
                    target_flexibility=target_flexibility,
                    large_complex_initialization=large_complex_initialization,
                    static_no_dropout=static_no_dropout,
                    subbatch_size=subbatch_cfg,
                    has_static_embeds=has_static_embeds,
                )
                if has_trunk_slabs:
                    single_kwargs["has_trunk_slabs"] = True
                single_fn = model._compiled_complex_prediction(
                    model_name,
                    pad_n,
                    **single_kwargs,
                )
                pred_extra = ((static_embeds,) if has_static_embeds else ()) + (
                    (trunk_slabs,) if has_trunk_slabs else ()
                )
                pos, mask, metrics = single_fn(
                    model.model_parameters[model_name],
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
                    *pred_extra,
                )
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


def _has_compiled_val_width(
    cache: dict[tuple, Callable],
    base_prefix: tuple,
    target_bs: int,
    *,
    seq_dtype_str: str,
    atoms_dtype_str: str,
    flags_dtype_str: str,
    keys_dtype_str: str,
    keys_tail_shape: tuple[int, ...],
    has_static_embeds: bool,
    has_trunk_slabs: bool,
    env_sig: tuple,
) -> bool:
    """Return True if ``cache`` already holds a compiled fn for the exact key prefix with width ``target_bs``."""
    candidate_key = base_prefix[:2] + (int(target_bs),) + base_prefix[3:] + (
        seq_dtype_str,
        atoms_dtype_str,
        flags_dtype_str,
        keys_dtype_str,
        keys_tail_shape,
        bool(has_static_embeds),
        bool(has_trunk_slabs),
        env_sig,
    )
    return candidate_key in cache


def _batched_predict_complexes(
    model: Any,
    protein_complexes: Sequence[dict[str, Protein]],
    model_name: str,
    *,
    batch_size: int | None = None,
    keys: Sequence[jax.Array] | None = None,
    softmax_weight: float = 1.0,
    one_hot_weight: float = 1.0,
    temperature: float = 0.01,
    logit_scale: float = 2.0,
    max_batch_cap: int | None = None,
    allow_pad_to_compiled: bool = False,
) -> list[StructurePrediction]:
    n_items = len(protein_complexes)
    if n_items == 0:
        return []
    if keys is not None and len(keys) != n_items:
        raise ValueError(f"Expected {n_items} PRNG keys to match states_list, got {len(keys)}.")

    lock = getattr(model, "_state_lock", None)
    ctx = lock if lock is not None else threading.Lock()
    with ctx:
        num_recycle = model.num_recycle
        target_flexibility = model.target_flexibility
        large_complex_initialization = model.large_complex_initialization
        effective_dropout = bool(getattr(model, "dropout", False))
        static_no_dropout = (
            model._static_no_dropout(effective_dropout)
            if hasattr(model, "_static_no_dropout")
            else (
                not effective_dropout
                and bool(getattr(model, "fast_kernels", False))
                and bool(getattr(model, "is_validation", False))
            )
        )
        default_call_key = model._device_call_key(False) if keys is None else None

    if n_items == 1 or (effective_dropout and keys is None):
        return [
            _predict_single_complex_fallback(
                model,
                comp,
                model_name,
                softmax_weight,
                one_hot_weight,
                temperature,
                logit_scale,
                key=keys[i] if keys is not None else None,
            )
            for i, comp in enumerate(protein_complexes)
        ]

    # When batch_size is explicitly 1, bypass input packing/grouping completely.
    if batch_size is not None and int(batch_size) <= 1:
        return [
            _predict_single_complex_fallback(
                model,
                comp,
                model_name,
                softmax_weight,
                one_hot_weight,
                temperature,
                logit_scale,
                key=keys[i] if keys is not None else None,
            )
            for i, comp in enumerate(protein_complexes)
        ]

    from bindcraft.af import accel

    fast_kernels = bool(getattr(model, "fast_kernels", True))
    with accel.fast_kernels_context(fast_kernels):
        prepared = [
            (i, comp, _prepare_padded_prediction_inputs(model, comp, model_name))
            for i, comp in enumerate(protein_complexes)
        ]
        groups = _group_compatible_prediction_entries(
            prepared,
            ignore_non_template_atoms=(not bool(large_complex_initialization)),
        )
        outputs: list[StructurePrediction | None] = [None] * n_items
        params = model.model_parameters[model_name]
        model_family = model.model_families[model_name]
        subbatch_cfg = getattr(model, "subbatch_size", "auto")
        eff_backend = getattr(model, "attention_backend", "auto")
        param_sig = getattr(model, "_param_tree_sigs", {}).get(model_name)

        # Hoist per-call scalar device arrays (preserving weak_type=True) across all groups/chunks.
        shared_scalar_args = (
            _device_scalar_preserving_weak_type(model, effective_dropout),
            _device_scalar_preserving_weak_type(model, softmax_weight),
            _device_scalar_preserving_weak_type(model, one_hot_weight),
            _device_scalar_preserving_weak_type(model, temperature),
            _device_scalar_preserving_weak_type(model, logit_scale),
        )
        for grp in groups:
            if len(grp) == 1:
                orig_idx, comp, _meta = prepared[grp[0]]
                outputs[orig_idx] = _predict_single_complex_fallback(
                    model,
                    comp,
                    model_name,
                    softmax_weight,
                    one_hot_weight,
                    temperature,
                    logit_scale,
                    key=keys[orig_idx] if keys is not None else None,
                )
                continue
            grp_ref_meta = prepared[grp[0]][2]
            grp_cnames, grp_clens, grp_tlens, grp_res_cnt, grp_pad_n, grp_ref_arrs = grp_ref_meta
            grp_is_monomer = len(grp_cnames) == 1
            if batch_size is None:
                target_bs = metal_val_batch_size(len(grp), padded_len=grp_pad_n, is_monomer=grp_is_monomer)
                if max_batch_cap is not None and max_batch_cap >= 1:
                    target_bs = min(target_bs, int(max_batch_cap))
            else:
                target_bs = max(1, min(_MAX_EXPLICIT_BATCH_SIZE, int(batch_size)))
                if metal_engine.is_metal_backend():
                    eff_avail, eff_pressure = _live_memory_headroom_and_pressure()
                    target_bs = _clamp_val_width_for_headroom(
                        target_bs,
                        grp_pad_n,
                        effective_avail_gib=eff_avail,
                        pressure_level=eff_pressure,
                        is_monomer=grp_is_monomer,
                        explicit=True,
                        missing_telemetry_fail_closed=True,
                    )
            # Hoist group-invariant device buffers, template checks, and static_embeds across chunks.
            from bindcraft.protein import ResidueFlags

            grp_flags_np = np.asarray(grp_ref_arrs["flags"])
            grp_tmpl_mask = (grp_flags_np & int(ResidueFlags.TEMPLATE)) != 0
            grp_has_tmpl = bool(np.any(grp_tmpl_mask))
            grp_design_mask = (grp_flags_np & int(ResidueFlags.DESIGN)) != 0 if grp_has_tmpl else None
            grp_tmpl_mixed = bool(np.any(grp_tmpl_mask & grp_design_mask)) if grp_design_mask is not None else False
            grp_tmpl_idx = np.flatnonzero(grp_tmpl_mask) if (grp_has_tmpl and not grp_tmpl_mixed) else None
            grp_seq_tmpl_cache: dict[int, np.ndarray] = {}
            grp_all_tmpl_match = (not grp_has_tmpl) or (
                not grp_tmpl_mixed
                and _pure_template_seqs_match_chunk(
                    prepared,
                    grp,
                    grp_ref_arrs["flags"],
                    flags_np=grp_flags_np,
                    tmpl_seq_cache=grp_seq_tmpl_cache,
                    tmpl_idx=grp_tmpl_idx,
                )
            )
            # Right-size survivor batches unless a wider static width is already compiled
            # and padding avoids an extra JIT compile (e.g. 5..7 survivors reusing B=8).
            desired_bs = target_bs
            if len(grp) < target_bs:
                target_bs = len(grp)
                if allow_pad_to_compiled and len(grp) >= 2:
                    with ctx:
                        _peek_cache = model.__dict__.get("_tc2_metal_vmap_predict_cache") or {}
                    _sample_key = keys[prepared[grp[0]][0]] if keys is not None else default_call_key
                    if _sample_key is not None:
                        _probe_prefix = (
                            model_family,
                            grp_pad_n,
                            desired_bs,
                            num_recycle,
                            target_flexibility,
                            large_complex_initialization,
                            static_no_dropout,
                            subbatch_cfg,
                            eff_backend,
                            param_sig,
                        )
                        _probe_has_se = grp_all_tmpl_match and (
                            callable(getattr(model, "_static_embed_cache_active", None))
                            and bool(model._static_embed_cache_active(model_family))
                        )
                        _probe_has_ts = bool(
                            callable(getattr(model, "_metal_trunk_slabs_active", None))
                            and model._metal_trunk_slabs_active(
                                model_family,
                                is_validation=bool(getattr(model, "is_validation", False)),
                                num_recycle=num_recycle,
                                batched=True,
                            )
                        )
                        _probe_env = _model_env_cache_sig(model)
                        if (len(grp) * 2 > desired_bs) and _has_compiled_val_width(
                            _peek_cache,
                            _probe_prefix,
                            desired_bs,
                            seq_dtype_str=str(grp_ref_arrs["sequence"].dtype),
                            atoms_dtype_str=str(grp_ref_arrs["atoms"].dtype),
                            flags_dtype_str=str(grp_ref_arrs["flags"].dtype),
                            keys_dtype_str=str(_sample_key.dtype),
                            keys_tail_shape=tuple(_sample_key.shape),
                            has_static_embeds=_probe_has_se,
                            has_trunk_slabs=_probe_has_ts,
                            env_sig=_probe_env,
                        ):
                            target_bs = desired_bs
            if target_bs <= 1:
                for p_idx in grp:
                    orig_idx, comp, _meta = prepared[p_idx]
                    outputs[orig_idx] = _predict_single_complex_fallback(
                        model,
                        comp,
                        model_name,
                        softmax_weight,
                        one_hot_weight,
                        temperature,
                        logit_scale,
                        key=keys[orig_idx] if keys is not None else None,
                    )
                continue
            grp_static_embeds = (
                _maybe_static_embeds_for_predict(
                    model,
                    model_name,
                    prepared[grp[0]][1],
                    grp_cnames,
                    grp_clens,
                    grp_ref_arrs,
                    target_flexibility,
                )
                if grp_all_tmpl_match
                else None
            )
            ref_atoms_arg = grp_ref_arrs["atoms"]
            ref_atom_mask_arg = grp_ref_arrs["atom_mask"]
            if not bool(large_complex_initialization) and not bool(np.all(np.isfinite(np.asarray(ref_atoms_arg)))):
                tmpl_mask_j = jnp.asarray(grp_tmpl_mask)
                ref_atoms_arg = jnp.where(tmpl_mask_j[:, None, None], ref_atoms_arg, jnp.asarray(0.0, dtype=ref_atoms_arg.dtype))
                ref_atom_mask_arg = jnp.where(tmpl_mask_j[:, None], ref_atom_mask_arg, jnp.asarray(False, dtype=ref_atom_mask_arg.dtype))
            grp_base_rest_args = (
                ref_atoms_arg,
                ref_atom_mask_arg,
                grp_ref_arrs["residue_index"],
                grp_ref_arrs["asym_id"],
                grp_ref_arrs["entity_id"],
                grp_ref_arrs["interface_asym_id"],
                grp_ref_arrs["seq_mask"],
                grp_ref_arrs["flags"],
            ) + shared_scalar_args
            default_keys_batch = (
                jnp.stack([default_call_key] * target_bs, axis=0)
                if keys is None and default_call_key is not None
                else None
            )
            grp_env_sig = _model_env_cache_sig(model)
            grp_base_cache_prefix = (
                model_family,
                grp_pad_n,
                target_bs,
                num_recycle,
                target_flexibility,
                large_complex_initialization,
                static_no_dropout,
                subbatch_cfg,
                eff_backend,
                param_sig,
            )

            for start in range(0, len(grp), target_bs):
                chunk = grp[start : start + target_bs]
                real_count = len(chunk)
                if real_count == 1:
                    orig_idx, comp, _meta = prepared[chunk[0]]
                    outputs[orig_idx] = _predict_single_complex_fallback(
                        model,
                        comp,
                        model_name,
                        softmax_weight,
                        one_hot_weight,
                        temperature,
                        logit_scale,
                        key=keys[orig_idx] if keys is not None else None,
                    )
                    continue
                pad_count = target_bs - real_count
                padded_chunk = list(chunk) + ([chunk[-1]] * pad_count)
                ref_arrs = grp_ref_arrs
                seqs_batch = jnp.stack([prepared[p_idx][2][5]["sequence"] for p_idx in padded_chunk], axis=0)
                if keys is not None:
                    keys_batch = jnp.stack([keys[prepared[p_idx][0]] for p_idx in padded_chunk], axis=0)
                else:
                    assert default_keys_batch is not None
                    keys_batch = default_keys_batch
                if grp_all_tmpl_match:
                    static_embeds = grp_static_embeds
                elif not grp_tmpl_mixed and _pure_template_seqs_match_chunk(
                    prepared,
                    chunk,
                    ref_arrs["flags"],
                    flags_np=grp_flags_np,
                    tmpl_seq_cache=grp_seq_tmpl_cache,
                    tmpl_idx=grp_tmpl_idx,
                ):
                    static_embeds = _maybe_static_embeds_for_predict(
                        model,
                        model_name,
                        prepared[chunk[0]][1],
                        grp_cnames,
                        grp_clens,
                        prepared[chunk[0]][2][5],
                        target_flexibility,
                    )
                else:
                    static_embeds = None
                has_static_embeds = static_embeds is not None
                trunk_slabs = _maybe_trunk_slabs(
                    model,
                    model_name,
                    is_validation=bool(getattr(model, "is_validation", False)),
                    num_recycle=num_recycle,
                    batched=(target_bs > 1),
                )
                has_trunk_slabs = trunk_slabs is not None
                rest_args = (
                    grp_base_rest_args
                    + ((static_embeds,) if has_static_embeds else ())
                    + ((trunk_slabs,) if has_trunk_slabs else ())
                )
                cache_key = grp_base_cache_prefix + (
                    str(seqs_batch.dtype),
                    str(ref_arrs["atoms"].dtype),
                    str(ref_arrs["flags"].dtype),
                    str(keys_batch.dtype),
                    tuple(keys_batch.shape[1:]),
                    bool(has_static_embeds),
                    bool(has_trunk_slabs),
                    grp_env_sig,
                )
                with ctx:
                    cache = model.__dict__.setdefault("_tc2_metal_vmap_predict_cache", {})
                    fenced_set = model.__dict__.setdefault("_tc2_metal_vmap_fenced", set())
                    vmapped_fn = cache.get(cache_key)
                    is_fenced = cache_key in fenced_set
                if vmapped_fn is None:
                    single_kwargs = dict(
                        num_recycle=num_recycle,
                        target_flexibility=target_flexibility,
                        large_complex_initialization=large_complex_initialization,
                        static_no_dropout=static_no_dropout,
                        subbatch_size=subbatch_cfg,
                        has_static_embeds=has_static_embeds,
                    )
                    if has_trunk_slabs:
                        single_kwargs["has_trunk_slabs"] = True
                    single_fn = model._compiled_complex_prediction(
                        model_name,
                        grp_pad_n,
                        **single_kwargs,
                    )
                    vmapped_fn = build_vmapped_predict_fn(
                        single_fn,
                        batch_dynamic_scalars=False,
                        has_static_embeds=has_static_embeds,
                        has_trunk_slabs=has_trunk_slabs,
                    )
                    with ctx:
                        existing = cache.get(cache_key)
                        if existing is not None:
                            vmapped_fn = existing
                        else:
                            cache[cache_key] = vmapped_fn
                        is_fenced = cache_key in fenced_set
                b_pos, b_mask, b_metrics = vmapped_fn(params, keys_batch, seqs_batch, *rest_args)
                if not is_fenced:
                    jax.block_until_ready((b_pos, b_mask, b_metrics))
                    with ctx:
                        fenced_set.add(cache_key)
                metrics_is_flat = isinstance(b_metrics, dict) and all(
                    isinstance(v, (jax.Array, np.ndarray)) for v in b_metrics.values()
                )
                for local_i, p_idx in enumerate(chunk):
                    orig_idx, comp, _meta = prepared[p_idx]
                    metrics_i = (
                        {mk: mv[local_i] for mk, mv in b_metrics.items()}
                        if metrics_is_flat
                        else jax.tree_util.tree_map(lambda x, idx=local_i: x[idx], b_metrics)
                    )
                    outputs[orig_idx] = _slice_batched_prediction_output(
                        comp,
                        grp_cnames,
                        grp_clens,
                        grp_tlens,
                        grp_res_cnt,
                        b_pos[local_i],
                        b_mask[local_i],
                        metrics_i,
                        fast_kernels=fast_kernels,
                        atoms=ref_atoms_arg,
                        atom_mask=ref_atom_mask_arg,
                        flags=ref_arrs["flags"],
                    )
    if any(out is None for out in outputs):
        raise RuntimeError("Batched prediction failed to populate every output slot.")
    return outputs  # type: ignore[return-value]


def batched_predict_candidates(
    model: Any,
    states_list: Sequence[ProteinStates | dict[str, Protein]],
    model_name: str,
    *,
    batch_size: int | None = None,
    state_name: str | None = None,
    keys: Sequence[jax.Array] | None = None,
    softmax_weight: float = 1.0,
    one_hot_weight: float = 1.0,
    temperature: float = 0.01,
    logit_scale: float = 2.0,
    max_batch_cap: int | None = None,
    allow_pad_to_compiled: bool = False,
) -> list[Any]:
    """Run ``jax.vmap`` candidate predictions sharing frozen ``model_parameters``.

    Accepts:
      * A sequence of protein complexes (``dict[str, Protein]``) -> returns
        ``list[StructurePrediction]``.
      * A sequence of ``ProteinStates`` with ``state_name`` given -> extracts
        ``ps[state_name]`` for each candidate and returns ``list[StructurePrediction]``.
      * A sequence of ``ProteinStates`` with ``state_name=None`` -> groups by
        state name, batches each state independently, and returns
        ``list[StructurePredictions]`` preserving exact per-candidate key order.

    Final partial chunks are padded with the last real candidate to a fixed
    static ``batch_size`` and strictly sliced back to ``[:real_count]`` so only
    1-2 compiled signatures are ever produced per shape tier.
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
            batch_size=batch_size,
            keys=keys,
            softmax_weight=softmax_weight,
            one_hot_weight=one_hot_weight,
            temperature=temperature,
            logit_scale=logit_scale,
            max_batch_cap=max_batch_cap,
            allow_pad_to_compiled=allow_pad_to_compiled,
        )
    if state_name is not None:
        complexes = [ps[state_name] for ps in states_list]  # type: ignore[index]
        return _batched_predict_complexes(
            model,
            complexes,
            model_name,
            batch_size=batch_size,
            keys=keys,
            softmax_weight=softmax_weight,
            one_hot_weight=one_hot_weight,
            temperature=temperature,
            logit_scale=logit_scale,
            max_batch_cap=max_batch_cap,
            allow_pad_to_compiled=allow_pad_to_compiled,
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
            batch_size=batch_size,
            keys=st_keys,
            softmax_weight=softmax_weight,
            one_hot_weight=one_hot_weight,
            temperature=temperature,
            logit_scale=logit_scale,
            max_batch_cap=max_batch_cap,
            allow_pad_to_compiled=allow_pad_to_compiled,
        )
        for i, pred in zip(idxs, st_preds):
            per_candidate[i][st_name] = pred
    return [
        {st_name: per_candidate[i][st_name] for st_name in states_list[i]}
        for i in range(n_items)
    ]
