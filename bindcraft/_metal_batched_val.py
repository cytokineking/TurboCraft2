# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
# Governed by the Ariax Bio Source-Available License 1.0 (see LICENSE).

"""Native T-batched AlphaFold2 candidate validation helpers for Apple Silicon Metal.

Automatically activates on Metal when the loaded plugin advertises native
T-batched FFI kernels (``caps & 0x80``, i.e. ``fbc7``+) or when explicitly
overridden via ``TC2_METAL_VAL_BATCH_SIZE``. Falls back safely to ``B=1`` on
``fbc4``/``fbc6`` where FFI ``vmap_method`` is ``"sequential"``, and works
directly on CPU JAX for deterministic unit verification.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
import os
import threading
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from bindcraft import _apple
from bindcraft.protein import Protein, ProteinStates, StructurePrediction, StructurePredictions

# Capability flag advertised by fbc7+ MetalJAX plugins with native T-batched FFI kernels.
CAP_BATCHED_FFI = 0x80

ENV_VAL_BATCH_SIZE = "TC2_METAL_VAL_BATCH_SIZE"
_MAX_EXPLICIT_BATCH_SIZE = 16
_FALSE_VALUES = frozenset({"0", "false", "f", "no", "n", "off"})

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
            from bindcraft import _accel_metal

            caps = _accel_metal.metal_plugin_capabilities()
        except Exception:
            return False
    return bool(int(caps) & CAP_BATCHED_FFI)


def _effective_budget_gib(budget_gib: float | None = None) -> float | None:
    if budget_gib is not None:
        val = float(budget_gib)
        return val if val > 0.0 else None
    candidates = [b for b in (_apple.system_memory_ceiling_bytes(), _apple.memory_budget_bytes()) if b]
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


def _auto_batch_width(padded_len: int | None, *, budget_gib: float | None) -> int:
    """Pick a single fixed static ``B_val`` per padded-length tier to minimize compile count."""
    high_mem = budget_gib is not None and budget_gib >= 48.0
    low_mem = budget_gib is not None and budget_gib < 32.0
    if padded_len is None:
        return 10 if high_mem else 5
    pl = int(padded_len)
    if pl <= 128:
        return 10 if high_mem else 5
    if pl <= 256:
        # Live M5 Max data: B_val=2 (710.4 ms/c) beats B_val=5 (743.8 ms/c) by -4.5% on N=192.
        return 2
    if pl <= 512:
        if high_mem:
            return 2
        if low_mem:
            return 1
        return 1
    return 1


def metal_val_chunk_size(
    candidate_count: int = 1,
    *,
    caps: int | None = None,
    is_metal: bool | None = None,
    budget_gib: float | None = None,
    raw_mode: str | None = None,
) -> int:
    """Return candidate collection chunk size for batched validation (``1`` = serial)."""
    n_cands = int(candidate_count)
    if n_cands < 2:
        return 1
    mode = parse_metal_val_batch_size(raw_mode)
    if isinstance(mode, int):
        return 1 if mode <= 1 else min(n_cands, mode)
    on_metal = _apple.is_metal_backend() if is_metal is None else bool(is_metal)
    if not on_metal or not metal_plugin_has_batched_ffi(caps):
        return 1
    eff_gib = _effective_budget_gib(budget_gib)
    return min(n_cands, _auto_batch_width(None, budget_gib=eff_gib))


def metal_val_batch_size(
    candidate_count: int = 1,
    *,
    padded_len: int | None = None,
    caps: int | None = None,
    is_metal: bool | None = None,
    budget_gib: float | None = None,
    raw_mode: str | None = None,
) -> int:
    """Return effective static per-state validation batch width ``B_val`` (``1`` = serial).

    Policy:
      * ``TC2_METAL_VAL_BATCH_SIZE=auto`` (default):
          - Non-Metal backends: ``1`` (no behavioral change on CUDA/TPU/CPU).
          - Metal without ``caps & 0x80`` (``fbc4``/``fbc6`` sequential FFI): ``1``.
          - Metal with ``caps & 0x80`` (``fbc7``+ native T-batched FFI):
            fixed static tier width in ``{2, 4, 5, 10}`` chosen from ``padded_len``
            and per-worker memory ceiling (e.g. on M5 Max 128 GB: ``B=10`` for
            ``<=128``, ``B=2`` for ``129..256``, ``B=2`` for ``257..512``, ``B=1`` above).
      * Explicit integer override (e.g. ``2``, ``4``, ``5``, ``10``): returned directly
        (clamped to ``[1, 16]``) on both Metal and CPU for benchmarking/testing.
    """
    n_cands = int(candidate_count)
    if n_cands < 2:
        return 1
    mode = parse_metal_val_batch_size(raw_mode)
    if isinstance(mode, int):
        return 1 if mode <= 1 else mode
    on_metal = _apple.is_metal_backend() if is_metal is None else bool(is_metal)
    if not on_metal or not metal_plugin_has_batched_ffi(caps):
        return 1
    eff_gib = _effective_budget_gib(budget_gib)
    return _auto_batch_width(padded_len, budget_gib=eff_gib)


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
) -> Callable:
    """Wrap a single-complex predict function into ``jax.jit(jax.vmap(...))``.

    Shares frozen ``model_parameters`` and target/template arrays across ``B``
    candidates while mapping ``key`` and ``sequence`` along axis 0.
    """
    inner = _unwrap_jit(predict_arrays_fn)
    in_axes = _PREDICT_DYNAMIC_SCALARS_IN_AXES if batch_dynamic_scalars else _PREDICT_STATIC_IN_AXES
    return jax.jit(jax.vmap(inner, in_axes=in_axes))


def _array_content_equal(a: Any, b: Any) -> bool:
    if a is b:
        return True
    na = np.asarray(a)
    nb = np.asarray(b)
    return na.shape == nb.shape and na.dtype == nb.dtype and bool(np.array_equal(na, nb))


def _raw_templates_match(comp_a: dict[str, Protein], comp_b: dict[str, Protein], chain_names: tuple[str, ...]) -> bool:
    for cname in chain_names:
        pa, pb = comp_a[cname], comp_b[cname]
        if len(pa) != len(pb):
            return False
        for field in _RAW_TEMPLATE_FIELDS:
            if not _array_content_equal(getattr(pa, field), getattr(pb, field)):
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
            if _raw_templates_match(g_comp, pcomp, cnames) or all(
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
                single_fn = model._compiled_complex_prediction(
                    model_name,
                    pad_n,
                    num_recycle=num_recycle,
                    target_flexibility=target_flexibility,
                    large_complex_initialization=large_complex_initialization,
                    static_no_dropout=static_no_dropout,
                    subbatch_size=subbatch_cfg,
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
        groups = _group_compatible_prediction_entries(prepared)
        outputs: list[StructurePrediction | None] = [None] * n_items
        params = model.model_parameters[model_name]
        model_family = model.model_families[model_name]
        subbatch_cfg = getattr(model, "subbatch_size", "auto")
        eff_backend = getattr(model, "attention_backend", "auto")
        param_sig = getattr(model, "_param_tree_sigs", {}).get(model_name)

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
            grp_pad_n = prepared[grp[0]][2][4]
            if batch_size is None:
                target_bs = metal_val_batch_size(len(grp), padded_len=grp_pad_n)
                if max_batch_cap is not None and max_batch_cap >= 1:
                    target_bs = min(target_bs, int(max_batch_cap))
            else:
                target_bs = max(1, min(_MAX_EXPLICIT_BATCH_SIZE, int(batch_size)))
            # Right-size survivor batches so e.g. 2 survivors are never padded up to 5 or 10.
            target_bs = min(target_bs, len(grp))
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
                ref_meta = prepared[chunk[0]][2]
                cnames, clens, tlens, res_cnt, pad_n, ref_arrs = ref_meta
                seqs_batch = jnp.stack([prepared[p_idx][2][5]["sequence"] for p_idx in padded_chunk], axis=0)
                if keys is not None:
                    keys_batch = jnp.stack([keys[prepared[p_idx][0]] for p_idx in padded_chunk], axis=0)
                else:
                    assert default_call_key is not None
                    keys_batch = jnp.stack([default_call_key] * target_bs, axis=0)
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
                cache_key = (
                    model_family,
                    pad_n,
                    target_bs,
                    num_recycle,
                    target_flexibility,
                    large_complex_initialization,
                    static_no_dropout,
                    subbatch_cfg,
                    eff_backend,
                    param_sig,
                    str(seqs_batch.dtype),
                    str(ref_arrs["atoms"].dtype),
                    str(ref_arrs["flags"].dtype),
                    str(keys_batch.dtype),
                    tuple(keys_batch.shape[1:]),
                )
                with ctx:
                    cache = model.__dict__.setdefault("_tc2_metal_vmap_predict_cache", {})
                    fenced_set = model.__dict__.setdefault("_tc2_metal_vmap_fenced", set())
                    vmapped_fn = cache.get(cache_key)
                    is_fenced = cache_key in fenced_set
                if vmapped_fn is None:
                    single_fn = model._compiled_complex_prediction(
                        model_name,
                        pad_n,
                        num_recycle=num_recycle,
                        target_flexibility=target_flexibility,
                        large_complex_initialization=large_complex_initialization,
                        static_no_dropout=static_no_dropout,
                        subbatch_size=subbatch_cfg,
                    )
                    vmapped_fn = build_vmapped_predict_fn(single_fn, batch_dynamic_scalars=False)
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
                for local_i, p_idx in enumerate(chunk):
                    orig_idx, comp, _meta = prepared[p_idx]
                    metrics_i = jax.tree_util.tree_map(lambda x, idx=local_i: x[idx], b_metrics)
                    outputs[orig_idx] = _slice_batched_prediction_output(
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
        )
        for i, pred in zip(idxs, st_preds):
            per_candidate[i][st_name] = pred
    return [
        {st_name: per_candidate[i][st_name] for st_name in states_list[i]}
        for i in range(n_items)
    ]
