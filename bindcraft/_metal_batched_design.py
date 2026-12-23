# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
# Governed by the Ariax Bio Source-Available License 1.0 (see LICENSE).

"""Native ``T``-batched multi-trajectory design engine (``T in {2, 4, 8}``).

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
    ``TC2_METAL_DESIGN_BATCH_SIZE=2|4|8`` always overrides for benchmarking.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import math
import os
import threading
import time
from typing import Any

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
    normalize_sequence_gradient,
    omitted_amino_acid_mask,
)
from bindcraft.settings import (
    DEFAULT_SETTINGS,
    design_stage_rounds,
    merged_gradient_sequence_updates,
)
from bindcraft.trajectory import STAGE_NAMES, TrajectoryState, judge_stage, transfer_binder_sequences

# Native T-batched Metal FFI capability bit advertised by W4-K1/W4-K2 plugins.
CAP_NATIVE_BATCHED_FFI = 0x80
ENV_METAL_DESIGN_BATCH_SIZE = "TC2_METAL_DESIGN_BATCH_SIZE"
SUPPORTED_BATCH_SIZES: tuple[int, ...] = (1, 2, 4, 8)
AUTO_MIN_RAM_GIB = 64.0
AUTO_PRESSURE_WARN_MAX_BATCH = 2
AUTO_LOW_AVAIL_GIB_T1 = 32.0
AUTO_LOW_AVAIL_GIB_T2 = 48.0
AUTO_T4_MAX_LEN = 256
AUTO_T2_MAX_LEN = 384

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


def parse_design_batch_size_env(env: Mapping[str, str] | None = None) -> int | str:
    """Parse ``TC2_METAL_DESIGN_BATCH_SIZE`` returning ``'auto'`` or ``1|2|4|8``."""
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
        from bindcraft import _apple
        budget_bytes = _apple.memory_budget_bytes()
        if budget_bytes and budget_bytes > 0:
            budget_gib = float(budget_bytes) / float(1 << 30)
    except Exception:
        budget_gib = None

    live_avail_gib: float | None = None
    pressure = 1
    try:
        from bindcraft import _metal_memory_policy as mem_policy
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
    env: Mapping[str, str] | None = None,
) -> int:
    """Resolve effective ``T``-batched trajectory design width (1 = serial).

    Policy for ``TC2_METAL_DESIGN_BATCH_SIZE``:
      * Explicit ``1|2|4|8`` (or ``0|off|false`` -> ``1``): honored directly so
        benchmarking works even on legacy ``fbc4``/``fbc6`` plugins (where
        ``native_batched_ffi_available()`` still enforces ``caps & 0x80`` so
        unsupported native batched targets are never emitted).
      * Unset / ``auto``: enables ``T=4`` for ``N <= 256`` and ``T=2`` for
        ``257 <= N <= 384`` ONLY when running on a ``>= 64 GiB`` Metal Mac
        with ``fast_kernels=True``, fixed-length (``not variable_length``), and
        plugin capability bit ``0x80`` (``CAP_NATIVE_BATCHED_FFI``), further
        capped by live reclaim-aware memory pressure and ``remaining_trajectories``.
        Otherwise safely returns ``1``.
    """
    choice = parse_design_batch_size_env(env)
    if isinstance(choice, int):
        return choice

    if remaining_trajectories is not None and int(remaining_trajectories) <= 1:
        return 1

    if is_metal is None:
        from bindcraft import _apple
        is_metal = _apple.is_metal_backend()
    if not is_metal or not fast_kernels or variable_length:
        return 1

    if caps is None:
        from bindcraft import _accel_metal
        caps = _accel_metal.metal_plugin_capabilities()
    if not caps_has_native_batched_ffi(caps):
        return 1

    if system_ram_gib is None:
        system_ram_gib = _default_system_ram_gib()
    if system_ram_gib is None or not math.isfinite(float(system_ram_gib)) or float(system_ram_gib) < AUTO_MIN_RAM_GIB:
        return 1

    if padded_len is None:
        return 1
    n_res = int(padded_len)
    if n_res <= 0:
        return 1
    if n_res <= AUTO_T4_MAX_LEN:
        width = 4
    elif n_res <= AUTO_T2_MAX_LEN:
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
    if int(live_pressure) >= 4:
        return 1
    if int(live_pressure) >= 2:
        width = min(width, AUTO_PRESSURE_WARN_MAX_BATCH)
    if live_avail is not None and math.isfinite(float(live_avail)):
        avail = float(live_avail)
        if avail < AUTO_LOW_AVAIL_GIB_T1:
            return 1
        if avail < AUTO_LOW_AVAIL_GIB_T2:
            width = min(width, 2)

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
    batch_dynamic_scalars: bool = False,
    batch_templates: bool = False,
    batch_weights: bool = False,
) -> Callable:
    """Wrap a 12-arg ``AlphaFoldDesignModel._compiled_sequence_gradients`` callable in ``jit(vmap)``.

    Shares ``model_parameters``, ``reference_templates``, and ``frozen_interfaces``
    across all ``T`` slots (and shares ``state_templates``, ``weights``, and step
    scalars by default).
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
    return jax.jit(jax.vmap(inner, in_axes=tuple(in_axes)))


def build_vmapped_predict_fn(
    predict_fn: Callable,
    *,
    batch_dynamic_scalars: bool = False,
    batch_static_inputs: bool = False,
) -> Callable:
    """Wrap a 16-arg ``AlphaFoldDesignModel._compiled_complex_prediction`` callable in ``jit(vmap)``."""
    inner = _unwrap_jit(predict_fn)
    if batch_static_inputs:
        in_axes = (
            _PREDICT_BATCHED_STATIC_DYNAMIC_SCALARS_IN_AXES
            if batch_dynamic_scalars
            else _PREDICT_BATCHED_STATIC_IN_AXES
        )
    else:
        in_axes = _PREDICT_DYNAMIC_SCALARS_IN_AXES if batch_dynamic_scalars else _PREDICT_STATIC_IN_AXES
    return jax.jit(jax.vmap(inner, in_axes=in_axes))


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
    """Runs ``T in {1, 2, 4, 8}`` fixed-length trajectories in lockstep via ``jax.vmap``.

    All active slots execute both the gradient stages (``screen``, ``refine``,
    ``anneal``, ``harden``) and the forward-only ``mutate`` stage (plus gate
    draws) through cached ``jax.jit(jax.vmap(...))`` executables that share one
    resident copy of ``model_parameters`` and static target templates.
    """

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
        self._grad_cache: dict[tuple, Callable] = {}
        self._predict_cache: dict[tuple, Callable] = {}
        self._update_best_fn = _default_stage_best_update_fn()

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
        )
        with self._lock:
            fn = self._grad_cache.get(cache_key)
        if fn is None:
            single_grad = model._compiled_sequence_gradients(
                model_name,
                complex_shapes,
                reference_shapes,
                losses,
                attention_backend=attention_backend,
                subbatch_size=subbatch,
                num_recycle=num_recycle,
                target_flexibility=target_flexibility,
                large_complex_initialization=large_complex_initialization,
            )
            fn = build_vmapped_sequence_gradients_fn(single_grad)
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
        )
        with self._lock:
            fn = self._predict_cache.get(cache_key)
        if fn is None:
            single_pred = model._compiled_complex_prediction(
                model_name,
                padded_residue_count,
                num_recycle=num_recycle,
                target_flexibility=target_flexibility,
                large_complex_initialization=large_complex_initialization,
                static_no_dropout=static_no_dropout,
                subbatch_size=subbatch,
            )
            fn = build_vmapped_predict_fn(single_pred, batch_static_inputs=batch_static_inputs)
            with self._lock:
                fn = self._predict_cache.setdefault(cache_key, fn)
        return fn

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

            for step_idx, round_model in enumerate(stage_models):
                if not any(cur_active):
                    break
                update_num = step_idx + 1
                softmax_w, one_hot_w, temperature, logit_scale = sequence_optimizer.sequence_parameters()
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
                )
                params = model.model_parameters[round_model]
                (losses_b, pred_arrays_b), shared_grads_b = vmapped_grad(
                    params,
                    round_keys,
                    padded_seqs_b,
                    state_templates,
                    reference_templates,
                    weights,
                    frozen_interfaces,
                    dropout_arr,
                    jnp.asarray(softmax_w),
                    jnp.asarray(one_hot_w),
                    jnp.asarray(temperature),
                    jnp.asarray(logit_scale),
                )
                losses_f32_b = losses_b.astype(jnp.float32)

                # Snapshot current unpadded designed sequences BEFORE optimizer step (for best-round selection).
                pre_step_seqs_b = unpadded_designed_b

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

                if best_preds_b is None:
                    # Initialize best buffers cleanly on step 0 without letting invalid slots poison values.
                    best_seqs_b = pre_step_seqs_b
                    best_preds_b = pred_arrays_b
                    best_losses_b = jnp.where(slot_valid_b, losses_f32_b, jnp.full((bs,), jnp.inf, dtype=jnp.float32))
                    has_finite_b = slot_valid_b
                else:
                    best_losses_b, best_seqs_b, best_preds_b, has_finite_b = self._update_best_fn(
                        slot_valid_b,
                        losses_f32_b,
                        pre_step_seqs_b,
                        pred_arrays_b,
                        best_losses_b,
                        best_seqs_b,
                        best_preds_b,
                        has_finite_b,
                    )

                if hasattr(sequence_optimizer, "sequence_update_count"):
                    sequence_optimizer.sequence_update_count += 1

                # Per-slot recording (async scalar-only path avoids per-step host sync).
                if recorders is not None:
                    for t in range(bs):
                        rec = recorders[t] if t < len(recorders) else None
                        if rec is None or not cur_active[t]:
                            continue
                        if getattr(rec, "is_async_scalar_only", False) and accel.fast_kernels_enabled():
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
                    iptm_vec = _extract_state_iptm_vec(pred_arrays_b)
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

            def _batched_predict(
                states_batch: list[ProteinStates],
                round_model: str,
                keys_b: Array,
            ) -> list[StructurePredictions]:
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
                static_indices = (6, 7, 8, 9, 10, 11, 12, 13)
                static_shared = all(
                    _array_content_equal(packed_all[t][i], packed_all[0][i])
                    for t in range(1, bs)
                    for i in static_indices
                )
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
                params = model.model_parameters[round_model]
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
                pos_b, mask_b, metrics_b = vmapped_pred(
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
            for draw_idx in range(draws):
                if gate_models is not None:
                    chosen_gate_models = [gate_models[draw_idx]] * bs
                else:
                    gate_model_keys, slot_keys = _split_batched_keys(slot_keys)
                    chosen_gate_models = [
                        model_pool[int(jax.random.randint(gate_model_keys[t], (), 0, len(model_pool)))]
                        for t in range(bs)
                    ]
                if self.split_key_per_round:
                    round_keys, slot_keys = _split_batched_keys(slot_keys)
                else:
                    round_keys = slot_keys
                active_models = {chosen_gate_models[t] for t in range(bs) if active_mask[t]}
                if len(active_models) == 1:
                    gate_model = next(iter(active_models))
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
                        gate_preds[t] = pred_t
                    else:
                        g_loss = float(compiled_weighted_design_loss(losses_ref, cur_states[t], pred_t))
                        if best_gate_loss[t] is None or g_loss < best_gate_loss[t]:
                            best_gate_loss[t] = g_loss
                            gate_preds[t] = pred_t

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
        for stage_name in STAGE_NAMES:
            n_steps = int(stage_rounds[stage_name])
            stage_models = full_schedule[round_cursor : round_cursor + n_steps]
            round_cursor += n_steps
            if not any(active_mask) or n_steps <= 0:
                continue
            stage_t0 = time.perf_counter()
            seq_opt = _stage_sequence_optimizer(
                stage_name, n_steps, ref_item.multi_chain_binders, self.optimizer_factory
            )
            stage_dropout = (stage_name != "harden") and design_dropout
            for t in range(bs):
                if active_mask[t] and recorders[t] is not None:
                    recorders[t].design_stage = stage_name
                    recorders[t].sequence_parameters = seq_opt.sequence_parameters
            hook_for_stage = (
                (lambda sidx, mdl, seqs, lvec, _sn=stage_name: step_hook(_sn, sidx, mdl, seqs, lvec))
                if step_hook is not None
                else None
            )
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
        if any(active_mask) and mutate_steps > 0:
            mut_t0 = time.perf_counter()
            for t in range(bs):
                if active_mask[t] and recorders[t] is not None:
                    recorders[t].design_stage = "mutate"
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
