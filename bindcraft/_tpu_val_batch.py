# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
# Governed by the Ariax Bio Source-Available License 1.1 (see LICENSE).

"""Lean, VMEM-safe T-batched candidate validation helpers for Cloud TPU.

Defaults:
  * ``binder_alone (padded_len <= 128)``: ``{2, 3, 5}`` buckets (5 MiB pair tensor
    fits 128 MiB VMEM).
  * ``complex``:
    - ``v5e-1`` (``16 GiB``, ``< 28 GiB``): default ``{2, 3}`` for ``padded_len <= 256``.
    - ``v6e-1`` (``>= 28 GiB``) and ``v5p-1`` (``>= 80 GiB``): default
      ``{2, 3, 5}`` for ``padded_len <= 256`` (``10`` when ``pooled=True`` and
      ``num_candidates >= 10``), with HBM-admission / OOM step-down ladder
      ``10 -> 5 -> 3 -> 2 -> 1``.
    - Legacy / unreported-HBM ``v5p``: ``{2, 4}`` for ``N <= 256``, ``{2}`` for
      ``257..512``.
    - ``BC2_TPU_VAL_COMPLEX_VMAP_B`` overrides; ``BC2_TPU_VAL_COMPILE_AWARE_TAIL=1``
      (default) reuses an already-compiled wider executable ``W`` for a tail
      chunk of size ``r >= 2`` when ``r >= ceil(W / 2)`` (never pads ``r=1``).
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
import os
import threading
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from bindcraft._engine import tpu
from bindcraft.protein import Protein, ResidueFlags, StructurePrediction, has_residue_flag

ENV_COMPLEX_VMAP_B = "BC2_TPU_VAL_COMPLEX_VMAP_B"
ENV_COMPILE_AWARE_TAIL = "BC2_TPU_VAL_COMPILE_AWARE_TAIL"
DEFAULT_BINDER_ALONE_VMAP_B = 5
DEFAULT_COMPLEX_VMAP_B = 1
DEFAULT_V5E_V6E_COMPLEX_VMAP_B = 3
V5P_DEFAULT_COMPLEX_VMAP_B = 2
V6E_HIGH_HBM_MIN_GIB = 28.0
V5P_HIGH_HBM_MIN_GIB = 80.0
BINDER_ALONE_VMAP_BUCKETS: tuple[int, ...] = (2, 3, 5)
BINDER_ALONE_MAX_PADDED_LEN = 128
COMPLEX_VMAP_MAX_PADDED_LEN = 256
V5E_V6E_COMPLEX_VMAP_BUCKETS: tuple[int, ...] = (2, 3)
HIGH_HBM_COMPLEX_VMAP_BUCKETS: tuple[int, ...] = (2, 3, 5)
HIGH_HBM_POOLED_COMPLEX_VMAP_B = 10
_OOM_FALLBACK_LADDER: tuple[int, ...] = (5, 3, 2)
V5P_COMPLEX_VMAP_B4_MAX_PADDED_LEN = 256
V5P_COMPLEX_VMAP_MAX_PADDED_LEN = 512
V5P_COMPLEX_VMAP_BUCKETS_SMALL: tuple[int, ...] = (2, 4)
V5P_COMPLEX_VMAP_BUCKETS_MID: tuple[int, ...] = (2,)
_MAX_COMPLEX_VMAP_B = 10
_MAX_VMAP_CACHE_ENTRIES = 16
_VMAP_CACHE_LOCK = threading.Lock()
_FALSE_VALUES = frozenset({"0", "false", "f", "no", "n", "off"})

# Matches AlphaFoldDesignModel._compiled_complex_prediction 16-arg signature:
#   (params, key, sequence, atoms, atom_mask, residue_index, asym_id, entity_id,
#    interface_asym_id, seq_mask, flags, dropout, softmax_weight, one_hot_weight,
#    temperature, logit_scale)
_PREDICT_STATIC_IN_AXES = (
    None, 0, 0, None, None, None, None, None, None, None, None, None, None, None, None, None,
)
# Matches _tpu_val_template._body_impl 18-arg signature (appends hoisted_pair, hoisted_torsion):
_PREDICT_HOISTED_IN_AXES = _PREDICT_STATIC_IN_AXES + (None, None)


def select_binder_alone_bucket(
    candidate_count: int,
    *,
    buckets: tuple[int, ...] = BINDER_ALONE_VMAP_BUCKETS,
) -> int:
    """Pick smallest ``binder_alone`` vmap bucket ``>= candidate_count`` (``1`` = serial)."""
    n = int(candidate_count)
    if n < 2:
        return 1
    ordered = sorted(int(b) for b in buckets if int(b) >= 2)
    for b in ordered:
        if b >= n:
            return b
    return ordered[-1] if ordered else 1


def parse_tpu_complex_vmap_b(raw: str | None = None) -> int | None:
    """Parse ``BC2_TPU_VAL_COMPLEX_VMAP_B`` returning ``None`` for ``auto``/unset or ``1..10``."""
    if tpu.parse_tpu_complex_vmap_b is not None:
        return tpu.parse_tpu_complex_vmap_b(raw)
    value = os.environ.get(ENV_COMPLEX_VMAP_B, "") if raw is None else raw
    norm = str(value).strip().lower()
    if not norm or norm == "auto":
        return None
    if norm in _FALSE_VALUES or norm == "1":
        return 1
    try:
        parsed = int(norm)
    except ValueError as exc:
        raise ValueError(
            f"Invalid {ENV_COMPLEX_VMAP_B}={value!r}; expected 'auto' or integer in 1..{_MAX_COMPLEX_VMAP_B}."
        ) from exc
    if parsed < 0:
        raise ValueError(f"Invalid {ENV_COMPLEX_VMAP_B}={value!r}; must be non-negative.")
    return 1 if parsed <= 1 else min(_MAX_COMPLEX_VMAP_B, parsed)


def compile_aware_tail_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True unless ``BC2_TPU_VAL_COMPILE_AWARE_TAIL`` disables tail width reuse."""
    mapping = os.environ if env is None else env
    raw = str(mapping.get(ENV_COMPILE_AWARE_TAIL, "1")).strip().lower()
    if not raw:
        return True
    return raw not in _FALSE_VALUES


def _resolve_effective_hbm_gib(hbm_gib: float | None) -> float:
    if hbm_gib is not None:
        return max(0.0, float(hbm_gib))
    try:
        from bindcraft._engine import tpu

        return max(0.0, float(tpu.effective_tpu_hbm_gib() or 0.0))
    except Exception:
        return 0.0


def _has_compiled_val_width(
    cache: Mapping[tuple, Any],
    reference_key: tuple,
    target_width: int,
    *,
    width_index: int = 3,
) -> bool:
    """Return True if ``cache`` already holds a compiled executable for ``reference_key`` at ``target_width``."""
    if not cache or width_index < 0 or width_index >= len(reference_key):
        return False
    candidate_key = (
        reference_key[:width_index]
        + (int(target_width),)
        + reference_key[width_index + 1:]
    )
    return candidate_key in cache


def _select_compiled_tail_width(
    cache: Mapping[tuple, Any],
    reference_key: tuple,
    remainder: int,
    *,
    width_index: int,
    max_width: int,
    env: Mapping[str, str] | None = None,
) -> int | None:
    """Pick the smallest already-compiled width ``W > remainder`` satisfying ``remainder >= ceil(W / 2)``.

    Never pads singletons (``remainder < 2``).
    """
    r = int(remainder)
    if r < 2 or not compile_aware_tail_enabled(env):
        return None
    if reference_key in cache:
        return None
    for w in range(r + 1, int(max_width) + 1):
        if r * 2 >= w and _has_compiled_val_width(cache, reference_key, w, width_index=width_index):
            return w
    return None


def _fallback_widths_below(start_width: int, *, eff_hbm_gib: float = 0.0) -> tuple[int, ...]:
    """Return step-down batch widths strictly below ``start_width`` for OOM/admission retries."""
    w0 = int(start_width)
    if w0 <= 2:
        return ()
    if w0 <= 3 and eff_hbm_gib <= 0.0:
        # Preserve legacy unreported-HBM single-step fallback directly to serial B=1.
        return ()
    return tuple(w for w in _OOM_FALLBACK_LADDER if w < w0)


def _resolve_is_v5p(is_v5p: bool | None) -> bool:
    if is_v5p is not None:
        return bool(is_v5p)
    try:
        from bindcraft._engine import tpu

        return bool(tpu.is_tpu_v5p())
    except Exception:
        return False


def _resolve_is_v5e_or_v6e(is_v5e_or_v6e: bool | None) -> bool:
    if is_v5e_or_v6e is not None:
        return bool(is_v5e_or_v6e)
    try:
        from bindcraft._engine import tpu

        if not tpu.is_tpu_backend() or bool(tpu.is_tpu_v5p()):
            return False
        ti = tpu.tpu_info()
        if ti is not None:
            cv = getattr(ti, "chip_version", None)
            label = str(getattr(cv, "value", cv) or "").strip().lower()
            if any(tok in label for tok in ("v5e", "v6e")) or label in ("5e", "6e"):
                return True
        try:
            dk = str(getattr(jax.devices()[0], "device_kind", "") or "").strip().lower()
            if any(tok in dk for tok in ("v5e", "v6e", "v5 lite", "v6 lite")):
                return True
        except Exception:
            pass
        ck = str(tpu.resolve_chip_kind() or "").strip().lower()
        return any(tok in ck for tok in ("v5e", "v6e", "v5 lite", "v6 lite"))
    except Exception:
        return False


def resolve_tpu_complex_vmap_b(
    padded_len: int,
    *,
    num_candidates: int,
    is_v5p: bool | None = None,
    is_v5e_or_v6e: bool | None = None,
    hbm_gib: float | None = None,
    pooled: bool = False,
    env: Mapping[str, str] | None = None,
) -> int:
    """Resolve chip- and footprint-aware ``complex`` validation ``vmap`` width (``1`` = serial).

    Policy:
      * ``num_candidates <= 1`` always returns ``1`` (no padding waste).
      * Explicit ``BC2_TPU_VAL_COMPLEX_VMAP_B=2..10`` is honored up to ``N <= 256``
        on 1-core ``v5e``/``v6e`` (``N <= 512`` on ``v5p``), clamped by
        ``num_candidates``; ``0``/``off``/``1`` forces serial ``1``.
      * Default/``auto``:
        - High-HBM ``v6e-1`` (``>= 28 GiB``) and ``v5p-1`` (``>= 80 GiB``) for
          ``N <= 256``: ``10`` when ``pooled=True`` and ``num_candidates >= 10``,
          otherwise ``{2, 3, 5}`` (clamped by ``num_candidates``).
        - ``v5p`` for ``257..512``: ``{2}``; ``N > 512``: ``1``.
        - Legacy / unreported-HBM ``v5p`` for ``N <= 256``: ``{2, 4}``.
        - ``v5e-1`` (``16 GiB``) / unreported-HBM ``v5e``/``v6e``: ``{2, 3}`` for
          ``N <= 256``, ``1`` for ``N > 256``.
        - Non-TPU / unknown chip / explicit ``is_v5p=False`` without
          ``is_v5e_or_v6e=True``: returns ``1``.
    """
    n_cand = int(num_candidates)
    if n_cand < 2:
        return 1
    plen = int(padded_len)
    if plen <= 0:
        return 1
    eff_v5p = _resolve_is_v5p(is_v5p)
    max_len = V5P_COMPLEX_VMAP_MAX_PADDED_LEN if eff_v5p else COMPLEX_VMAP_MAX_PADDED_LEN

    environ = os.environ if env is None else env
    raw = str(environ.get("AFM_TPU_VAL_COMPLEX_VMAP_B") or environ.get(ENV_COMPLEX_VMAP_B, "")).strip().lower()
    parsed = parse_tpu_complex_vmap_b(raw)
    if parsed is not None:
        if parsed <= 1 or plen > max_len:
            return 1
        return min(parsed, n_cand)

    eff_hbm_gib = _resolve_effective_hbm_gib(hbm_gib)

    if eff_v5p:
        if plen > V5P_COMPLEX_VMAP_MAX_PADDED_LEN:
            return DEFAULT_COMPLEX_VMAP_B
        if plen <= V5P_COMPLEX_VMAP_B4_MAX_PADDED_LEN:
            if eff_hbm_gib >= V5P_HIGH_HBM_MIN_GIB:
                if pooled and n_cand >= HIGH_HBM_POOLED_COMPLEX_VMAP_B:
                    return HIGH_HBM_POOLED_COMPLEX_VMAP_B
                return max((b for b in HIGH_HBM_COMPLEX_VMAP_BUCKETS if b <= n_cand), default=DEFAULT_COMPLEX_VMAP_B)
            buckets = V5P_COMPLEX_VMAP_BUCKETS_SMALL
        else:
            buckets = V5P_COMPLEX_VMAP_BUCKETS_MID
        return max((b for b in buckets if b <= n_cand), default=DEFAULT_COMPLEX_VMAP_B)

    eff_v5e_v6e = (
        False
        if (is_v5p is False and is_v5e_or_v6e is None)
        else _resolve_is_v5e_or_v6e(is_v5e_or_v6e)
    )
    if eff_v5e_v6e and plen <= COMPLEX_VMAP_MAX_PADDED_LEN:
        if eff_hbm_gib >= V6E_HIGH_HBM_MIN_GIB:
            if pooled and n_cand >= HIGH_HBM_POOLED_COMPLEX_VMAP_B:
                return HIGH_HBM_POOLED_COMPLEX_VMAP_B
            return max((b for b in HIGH_HBM_COMPLEX_VMAP_BUCKETS if b <= n_cand), default=DEFAULT_COMPLEX_VMAP_B)
        return max((b for b in V5E_V6E_COMPLEX_VMAP_BUCKETS if b <= n_cand), default=DEFAULT_COMPLEX_VMAP_B)
    return DEFAULT_COMPLEX_VMAP_B


def tpu_val_batch_width(
    padded_len: int,
    *,
    is_binder_alone: bool = False,
    candidate_count: int = 1,
    complex_vmap_b: int | None = None,
    is_v5p: bool | None = None,
    is_v5e_or_v6e: bool | None = None,
    hbm_gib: float | None = None,
    pooled: bool = False,
    env: Mapping[str, str] | None = None,
) -> int:
    """Return static TPU validation ``vmap`` width (``1`` = serial)."""
    if int(candidate_count) < 2:
        return 1
    plen = int(padded_len)
    if is_binder_alone and plen <= BINDER_ALONE_MAX_PADDED_LEN:
        return select_binder_alone_bucket(candidate_count)
    if not is_binder_alone:
        if complex_vmap_b is None:
            return resolve_tpu_complex_vmap_b(
                plen,
                num_candidates=candidate_count,
                is_v5p=is_v5p,
                is_v5e_or_v6e=is_v5e_or_v6e,
                hbm_gib=hbm_gib,
                pooled=pooled,
                env=env,
            )
        eff_v5p = _resolve_is_v5p(is_v5p)
        max_len = V5P_COMPLEX_VMAP_MAX_PADDED_LEN if eff_v5p else COMPLEX_VMAP_MAX_PADDED_LEN
        if plen <= max_len:
            explicit = max(1, min(_MAX_COMPLEX_VMAP_B, int(complex_vmap_b)))
            return 1 if explicit <= 1 else min(explicit, int(candidate_count))
    return 1


def supports_batched_validation(predictor: Any) -> bool:
    from bindcraft.af import accel

    return bool(accel.fast_kernels_enabled() and getattr(predictor, "fast_kernels", False)
                and all(hasattr(predictor, attr) for attr in (
                    "model_parameters", "model_families", "_compiled_complex_prediction",
                    "_device_call_key", "_effective_length_bucket_size", "_pack_prediction_inputs",
                    "_static_no_dropout", "_predict_complex",
                )))


def build_vmapped_predict_fn(predict_arrays_fn: Callable) -> Callable:
    """Wrap a single-complex predict callable into ``jax.jit(jax.vmap(...))``."""
    inner = predict_arrays_fn.__wrapped__ if (hasattr(predict_arrays_fn, "lower") and hasattr(predict_arrays_fn, "__wrapped__")) else predict_arrays_fn
    return jax.jit(jax.vmap(inner, in_axes=_PREDICT_STATIC_IN_AXES))


def _pad_axis0(arr: jax.Array, target: int) -> jax.Array:
    n = int(arr.shape[0])
    if n == target:
        return arr
    pad_count = target - n
    filler = jnp.repeat(arr[:1], pad_count, axis=0)
    return jnp.concatenate([arr, filler], axis=0)


def predict_same_template_batch(
    compiled_vmapped_fn: Callable,
    model_parameters: Any,
    keys: jax.Array,
    sequences: jax.Array,
    static_args: tuple[Any, ...],
    *,
    batch_width: int,
) -> tuple[jax.Array, jax.Array, dict[str, jax.Array]]:
    """Run ``compiled_vmapped_fn`` on ``1..batch_width`` same-template candidates, slicing back to ``n``."""
    n = int(sequences.shape[0])
    if n == 0:
        raise ValueError("predict_same_template_batch requires at least 1 candidate")
    width = max(n, int(batch_width))
    positions, mask, metrics = compiled_vmapped_fn(
        model_parameters,
        _pad_axis0(keys, width),
        _pad_axis0(sequences, width),
        *static_args,
    )
    if width == n:
        return positions, mask, metrics
    return positions[:n], mask[:n], jax.tree_util.tree_map(lambda x: x[:n], metrics)


def _template_signature_matches(item_a: dict[str, Any], item_b: dict[str, Any]) -> bool:
    """Check strict template identity including non-DESIGN residue sequence identity."""
    if any(item_a[k] != item_b[k] for k in ("chain_names", "true_lengths", "chain_lengths", "padded_residue_count")):
        return False
    for key in ("atoms", "atom_mask", "flags", "residue_index", "asym_id", "entity_id", "interface_asym_id", "seq_mask"):
        a, b = np.asarray(item_a[key]), np.asarray(item_b[key])
        if a.shape != b.shape or a.dtype != b.dtype or not np.array_equal(a, b):
            return False
    non_design = ~np.asarray(has_residue_flag(item_a["flags"], ResidueFlags.DESIGN), dtype=bool)
    if non_design.any():
        sa, sb = np.asarray(item_a["sequence"])[non_design], np.asarray(item_b["sequence"])[non_design]
        if sa.shape != sb.shape or sa.dtype != sb.dtype or not np.array_equal(sa, sb):
            return False
    return True


def _unpack_prediction(
    protein_complex: dict[str, Protein],
    packed: dict[str, Any],
    positions: jax.Array,
    mask: jax.Array,
    metrics: dict[str, jax.Array],
) -> StructurePrediction:
    from bindcraft.af2 import real_residue_positions, split_residue_arrays_by_chain, trim_padded_metrics, trim_prediction_padding

    rc = packed["residue_count"]
    chain_names, chain_lengths, true_lengths = packed["chain_names"], packed["chain_lengths"], packed["true_lengths"]
    positions = positions[:rc]
    mask = mask[:rc]
    trimmed = {name: trim_prediction_padding(value, rc) for name, value in metrics.items()}
    split = split_residue_arrays_by_chain(chain_names, chain_lengths, atoms=positions, atom_mask=mask)
    pred_complex = {
        name: protein_complex[name].replace(**{f: v[:tlen] for f, v in split[name].items()})
        for name, tlen in zip(chain_names, true_lengths)
    }
    if chain_lengths != true_lengths:
        trimmed = trim_padded_metrics(trimmed, real_residue_positions(chain_lengths, true_lengths))
    return StructurePrediction(protein_complex=pred_complex, metrics=trimmed)


def _predict_single_or_hoisted(
    structure_predictor: Any,
    comp: dict[str, Protein],
    model_name: str,
    softmax_weight: float,
    one_hot_weight: float,
    temperature: float,
    logit_scale: float,
    *,
    dropout: bool,
) -> StructurePrediction:
    if not dropout:
        from bindcraft import _tpu_val_template
        hoisted_pred = _tpu_val_template.try_predict_complex_with_hoisted_template(
            structure_predictor, comp, model_name, softmax_weight, one_hot_weight, temperature, logit_scale, dropout=False
        )
        if hoisted_pred is not None:
            return hoisted_pred
    return structure_predictor._predict_complex(
        comp, model_name, softmax_weight, one_hot_weight, temperature, logit_scale, dropout=dropout
    )


def _predict_serial_with_key(
    structure_predictor: Any,
    comp: dict[str, Protein],
    model_name: str,
    softmax_weight: float,
    one_hot_weight: float,
    temperature: float,
    logit_scale: float,
    *,
    dropout: bool,
    key: Any = None,
) -> StructurePrediction:
    if key is not None:
        if not dropout:
            from bindcraft import _tpu_val_template

            hoisted_pred = _tpu_val_template.try_predict_complex_with_hoisted_template(
                structure_predictor, comp, model_name,
                softmax_weight, one_hot_weight, temperature, logit_scale,
                dropout=False, key=key,
            )
            if hoisted_pred is not None:
                return hoisted_pred
        try:
            return structure_predictor._predict_complex(
                comp, model_name, softmax_weight, one_hot_weight, temperature, logit_scale,
                dropout=dropout, key=key,
            )
        except TypeError as exc:
            if "unexpected keyword argument 'key'" not in str(exc):
                raise
            prev_key = getattr(structure_predictor, "key", None)
            has_key = hasattr(structure_predictor, "key")
            if has_key:
                structure_predictor.key = key
            try:
                return structure_predictor._predict_complex(
                    comp, model_name, softmax_weight, one_hot_weight, temperature, logit_scale,
                    dropout=dropout,
                )
            finally:
                if has_key:
                    structure_predictor.key = prev_key
    return structure_predictor._predict_complex(
        comp, model_name, softmax_weight, one_hot_weight, temperature, logit_scale, dropout=dropout
    )


def _is_vmap_safe_key(key: Any) -> bool:
    """Return True only for counter-based Threefry keys (rejects ``rbg`` / ``unsafe_rbg``)."""
    try:
        if (
            hasattr(jax.dtypes, "prng_key")
            and jnp.issubdtype(key.dtype, jax.dtypes.prng_key)
            and hasattr(jax.random, "key_impl")
        ):
            name = str(jax.random.key_impl(key)).strip().lower()
        else:
            name = str(getattr(jax.config, "jax_default_prng_impl", "threefry2x32") or "threefry2x32").strip().lower()
    except Exception:
        return False
    return name.startswith("threefry")


def _keys_vmap_safe(keys: Sequence[Any]) -> bool:
    """Return True when all keys share identical ``(shape, dtype)`` and use Threefry PRNG."""
    if not keys:
        return True
    try:
        arrs = [jnp.asarray(k) for k in keys]
    except Exception:
        return False
    ref_shape, ref_dtype = arrs[0].shape, arrs[0].dtype
    for arr in arrs:
        if arr.shape != ref_shape or arr.dtype != ref_dtype or not _is_vmap_safe_key(arr):
            return False
    return True


def _is_batch_fallback_error(exc: BaseException) -> bool:
    if tpu.is_vmem_compile_error(exc) or isinstance(exc, MemoryError):
        return True
    try:
        from bindcraft import af2

        return bool(af2.is_out_of_memory(exc))
    except Exception:
        text = str(exc).lower()
        return "resource_exhausted" in text or "out of memory" in text


def batched_predict_candidates(
    structure_predictor: Any,
    complexes: list[dict[str, Protein]],
    model_name: str,
    *,
    batch_size: int | None = None,
    is_binder_alone: bool = False,
    dropout: bool = False,
    softmax_weight: float = 1.0,
    one_hot_weight: float = 1.0,
    temperature: float = 0.01,
    logit_scale: float = 2.0,
    pooled: bool = False,
    item_keys: Sequence[jax.Array] | None = None,
    is_v5p: bool | None = None,
    template_matcher: Callable[[dict[str, Any], dict[str, Any]], bool] | None = None,
) -> list[StructurePrediction]:
    """Predict same-template candidates via VMEM-safe ``jax.vmap`` with step-down OOM fallback."""
    n = len(complexes)
    if n == 0:
        return []
    if item_keys is not None and len(item_keys) != n:
        raise ValueError(f"item_keys length {len(item_keys)} does not match complexes length {n}")
    policy = getattr(structure_predictor, "tpu_runtime_policy", None)
    complex_b = getattr(policy, "tpu_val_complex_vmap_b", None)
    frozen = hasattr(policy, "tpu_val_complex_vmap_b")
    if not is_binder_alone and not frozen:
        complex_b = parse_tpu_complex_vmap_b()
    eff_b = batch_size if batch_size is not None else complex_b
    serial = not is_binder_alone and (
        eff_b == 1
        or (
            eff_b is None
            and not _resolve_is_v5p(is_v5p)
            and (is_v5p is False or not _resolve_is_v5e_or_v6e(None))
        )
    )
    if (
        serial
        or n == 1
        or bool(dropout)
        or not bool(getattr(structure_predictor, "fast_kernels", True))
        or (item_keys is not None and not _keys_vmap_safe(item_keys))
    ):
        if item_keys is not None:
            return [
                _predict_serial_with_key(
                    structure_predictor, c, model_name, softmax_weight, one_hot_weight, temperature, logit_scale,
                    dropout=dropout, key=k,
                )
                for c, k in zip(complexes, item_keys)
            ]
        return [
            _predict_single_or_hoisted(
                structure_predictor, c, model_name, softmax_weight, one_hot_weight, temperature, logit_scale, dropout=dropout
            )
            for c in complexes
        ]

    packed_items: list[dict[str, Any]] = []
    _pnames = (
        "chain_names", "true_lengths", "chain_lengths", "residue_count", "padded_residue_count",
        "sequence", "atoms", "atom_mask", "flags", "residue_index", "asym_id", "entity_id",
        "interface_asym_id", "seq_mask",
    )
    for comp in complexes:
        bsize = structure_predictor._effective_length_bucket_size(sum(len(p) for p in comp.values()))
        packed_items.append(dict(zip(_pnames, structure_predictor._pack_prediction_inputs(comp, model_name, bsize))))

    # Partition into exact same-template groups preserving original indices.
    match_fn = _template_signature_matches if template_matcher is None else template_matcher
    groups: list[list[int]] = []
    for idx in range(n):
        matched = next((g for g in groups if match_fn(packed_items[g[0]], packed_items[idx])), None)
        if matched is None:
            groups.append([idx])
        else:
            matched.append(idx)

    outputs: list[StructurePrediction | None] = [None] * n
    with _VMAP_CACHE_LOCK:
        cache = structure_predictor.__dict__.get("_tpu_val_vmap_cache")
        if not isinstance(cache, OrderedDict):
            cache = OrderedDict(cache) if cache else OrderedDict()
            structure_predictor.__dict__["_tpu_val_vmap_cache"] = cache
    static_no_dropout = structure_predictor._static_no_dropout(bool(dropout))
    model_params = structure_predictor.model_parameters[model_name]
    scalar_args = (
        jnp.asarray(bool(dropout)), jnp.asarray(softmax_weight),
        jnp.asarray(one_hot_weight), jnp.asarray(temperature), jnp.asarray(logit_scale),
    )

    from bindcraft import _tpu_val_template
    use_hoisted_vmap = _tpu_val_template._supports_trajectory_template_hoist(
        structure_predictor, model_name, bool(dropout)
    )

    eff_hbm_gib = _resolve_effective_hbm_gib(None)
    tail_env = {} if frozen else None

    for group in groups:
        head = packed_items[group[0]]
        plen = head["padded_residue_count"]
        if batch_size is not None:
            explicit_bs = max(1, min(_MAX_COMPLEX_VMAP_B, int(batch_size)))
            max_group_width = explicit_bs if is_binder_alone else min(explicit_bs, len(group))
        else:
            max_group_width = tpu_val_batch_width(
                plen, is_binder_alone=is_binder_alone, candidate_count=len(group), complex_vmap_b=complex_b,
                is_v5p=is_v5p, hbm_gib=eff_hbm_gib, pooled=pooled, env=tail_env,
            )
        if max_group_width < 2 or len(group) < 2:
            for idx in group:
                outputs[idx] = (
                    _predict_serial_with_key(
                        structure_predictor, complexes[idx], model_name, softmax_weight, one_hot_weight,
                        temperature, logit_scale, dropout=dropout, key=item_keys[idx],
                    )
                    if item_keys is not None
                    else _predict_single_or_hoisted(
                        structure_predictor, complexes[idx], model_name, softmax_weight, one_hot_weight,
                        temperature, logit_scale, dropout=dropout,
                    )
                )
            continue

        # Attempt trajectory-level hoisted template vmap once per group when eligible.
        hoisted_res = None
        tri_kv_enabled = False
        tri_kv_perm = None
        if use_hoisted_vmap:
            sm90_mode, tri_kv_perm = structure_predictor._cached_sm90_tri_attn_layout(head["seq_mask"], is_flags=False)
            tri_kv_enabled = sm90_mode == "kv_perm" and tri_kv_perm is not None
            try:
                hoisted_res = _tpu_val_template.get_or_compute_hoisted_template(
                    structure_predictor, model_name, head,
                    protein_complex=complexes[group[0]],
                    tri_attn_kv_perm=tri_kv_perm,
                    contiguous_prefix_mask=(sm90_mode == "prefix"),
                    tri_attn_kv_perm_enabled=tri_kv_enabled,
                    static_no_dropout=static_no_dropout,
                    scalar_args=scalar_args,
                )
            except Exception as exc:
                if not _is_batch_fallback_error(exc):
                    raise
                hoisted_res = None

        chunk_step = max(BINDER_ALONE_VMAP_BUCKETS) if (batch_size is None and is_binder_alone and plen <= BINDER_ALONE_MAX_PADDED_LEN) else max_group_width
        tail_width_cap = chunk_step
        static_args = (
            head["atoms"], head["atom_mask"], head["residue_index"], head["asym_id"],
            head["entity_id"], head["interface_asym_id"], head["seq_mask"], head["flags"], *scalar_args,
        )
        compiled_single_ref = None
        if hoisted_res is None:
            compiled_single_ref = structure_predictor._compiled_complex_prediction(
                model_name, plen, num_recycle=structure_predictor.num_recycle,
                target_flexibility=structure_predictor.target_flexibility,
                large_complex_initialization=structure_predictor.large_complex_initialization,
                static_no_dropout=static_no_dropout,
            )

        def _make_ckey(width: int) -> tuple:
            if hoisted_res is not None:
                _body_jit, body_raw, _hp, _ht = hoisted_res
                return (
                    "hoisted", structure_predictor.model_families[model_name], plen,
                    structure_predictor.num_recycle, int(width),
                    bool(getattr(structure_predictor, "bfloat16", True)),
                    bool(getattr(jax.config, "jax_enable_x64", False)),
                    tri_kv_enabled, id(body_raw),
                )
            return (
                structure_predictor.model_families[model_name], plen, structure_predictor.num_recycle,
                int(width), bool(getattr(structure_predictor, "bfloat16", True)),
                bool(getattr(jax.config, "jax_enable_x64", False)), id(compiled_single_ref),
            )

        ckey_width_index = 4 if hoisted_res is not None else 3

        def _cached_exec_admission_allowed(exec_fn: Any, call_args: tuple[Any, ...]) -> tuple[bool, tuple | None]:
            """Re-validate a cached compiled executable via ``af2._cached_admission_allowed``."""
            from bindcraft import af2, _tpu_val_template

            param_sigs = getattr(structure_predictor, "_param_tree_sigs", None)
            param_sig = param_sigs.get(model_name) if isinstance(param_sigs, dict) else None
            exec_key: tuple | None = None
            if hasattr(structure_predictor, "__dict__"):
                arg_sig = af2._args_signature(param_sig, call_args[1:])
                ctx_key = af2._jax_compile_context_key()
                exec_key = (id(exec_fn), arg_sig, ctx_key)
                with _tpu_val_template._TRAJ_FN_CACHE_LOCK:
                    ecache = structure_predictor.__dict__.get("_tpu_hoisted_exec_cache")
                    cached_entry = ecache.get(exec_key) if isinstance(ecache, OrderedDict) else None
                if cached_entry is not None:
                    _compiled_exec, cached_fn, adm, _fits = cached_entry[:4]
                    cached_override = bool(cached_entry[4]) if len(cached_entry) > 4 else False
                    if cached_fn is exec_fn and not af2._fits_monkeypatched():
                        allowed = bool(
                            af2._cached_admission_allowed(
                                None,
                                adm,
                                bool(cached_override),
                                on_tpu=af2._default_backend_is_tpu_fail_closed(),
                            )
                        )
                        return allowed, exec_key
            return True, exec_key

        def _evict_failed_exec(ckey: tuple, vmapped: Any, *, exec_cache_key: tuple | None = None) -> None:
            with _VMAP_CACHE_LOCK:
                cache.pop(ckey, None)
            if hasattr(structure_predictor, "__dict__"):
                from bindcraft import _tpu_val_template

                ecache = structure_predictor.__dict__.get("_tpu_hoisted_exec_cache")
                if isinstance(ecache, OrderedDict):
                    with _tpu_val_template._TRAJ_FN_CACHE_LOCK:
                        if exec_cache_key is not None:
                            ecache.pop(exec_cache_key, None)
                        if vmapped is not None:
                            stale_keys = [
                                k for k, v in ecache.items()
                                if isinstance(v, tuple) and len(v) >= 2 and v[1] is vmapped
                            ]
                            for k in stale_keys:
                                ecache.pop(k, None)

        def _tail_width_admitted(chunk_idxs: list[int], width: int) -> bool:
            ckey = _make_ckey(width)
            with _VMAP_CACHE_LOCK:
                entry = cache.get(ckey)
            if entry is None:
                return False
            vmapped = entry[0]
            # Build zero-cost shape-matched placeholders using existing packed sequence
            # (never consumes _device_call_key for admission probing).
            probe_seq = _pad_axis0(packed_items[chunk_idxs[0]]["sequence"][None], width)
            base_key = getattr(structure_predictor, "key", None)
            if base_key is None:
                base_key = jax.random.PRNGKey(0)
            probe_key = _pad_axis0(jnp.expand_dims(base_key, 0), width)
            if hoisted_res is not None:
                _body_jit, _body_raw, hoisted_pair, hoisted_torsion = hoisted_res
                h_static = (
                    static_args + (tri_kv_perm, hoisted_pair, hoisted_torsion)
                    if tri_kv_enabled
                    else static_args + (hoisted_pair, hoisted_torsion)
                )
                probe_args = (model_params, probe_key, probe_seq, *h_static)
            else:
                probe_args = (model_params, probe_key, probe_seq, *static_args)
            allowed, exec_key = _cached_exec_admission_allowed(vmapped, probe_args)
            if not allowed:
                _evict_failed_exec(ckey, vmapped, exec_cache_key=exec_key)
                return False
            return True

        def _run_chunk_at_width(chunk_idxs: list[int], chunk_key_list: list[Any], width: int) -> None:
            if len(chunk_idxs) > int(width):
                raise ValueError(f"Chunk size {len(chunk_idxs)} exceeds batch width {width}")
            keys = jnp.stack(chunk_key_list, axis=0)
            seqs = jnp.stack([packed_items[i]["sequence"] for i in chunk_idxs], axis=0)
            ckey = _make_ckey(width)
            with _VMAP_CACHE_LOCK:
                entry = cache.get(ckey)
                if entry is not None:
                    cache.move_to_end(ckey)
                    vmapped = entry[0]
                else:
                    vmapped = None
            exec_cache_key: tuple | None = None
            if hoisted_res is not None:
                _body_jit, body_raw, hoisted_pair, hoisted_torsion = hoisted_res
                in_axes = (
                    _PREDICT_STATIC_IN_AXES + (None, None, None)
                    if tri_kv_enabled
                    else _PREDICT_HOISTED_IN_AXES
                )
                if entry is None:
                    vmapped = jax.jit(jax.vmap(body_raw, in_axes=in_axes))
                h_static = (
                    static_args + (tri_kv_perm, hoisted_pair, hoisted_torsion)
                    if tri_kv_enabled
                    else static_args + (hoisted_pair, hoisted_torsion)
                )
                call_args = (model_params, _pad_axis0(keys, width), _pad_axis0(seqs, width), *h_static)
                if entry is not None:
                    allowed, exec_cache_key = _cached_exec_admission_allowed(vmapped, call_args)
                    if not allowed:
                        _evict_failed_exec(ckey, vmapped, exec_cache_key=exec_cache_key)
                        raise MemoryError(f"Cached TPU validation executable width={width} no longer fits HBM budget.")
                try:
                    admitted_vmapped, _ = _tpu_val_template._compile_and_admit_exec(
                        structure_predictor,
                        model_name,
                        vmapped,
                        call_args,
                        padded_residue_count=plen,
                        raise_on_reject=True,
                    )
                    if entry is None:
                        with _VMAP_CACHE_LOCK:
                            cache[ckey] = (vmapped, body_raw)
                            while len(cache) > _MAX_VMAP_CACHE_ENTRIES:
                                cache.popitem(last=False)
                    pos_b, mask_b, met_b = predict_same_template_batch(admitted_vmapped, model_params, keys, seqs, h_static, batch_width=width)
                    jax.block_until_ready((pos_b, mask_b, met_b))
                except Exception as exc:
                    if _is_batch_fallback_error(exc):
                        _evict_failed_exec(ckey, vmapped, exec_cache_key=exec_cache_key)
                    raise
            else:
                if entry is None:
                    vmapped = build_vmapped_predict_fn(compiled_single_ref)
                call_args = (model_params, _pad_axis0(keys, width), _pad_axis0(seqs, width), *static_args)
                if entry is not None:
                    allowed, exec_cache_key = _cached_exec_admission_allowed(vmapped, call_args)
                    if not allowed:
                        _evict_failed_exec(ckey, vmapped, exec_cache_key=exec_cache_key)
                        raise MemoryError(f"Cached TPU validation executable width={width} no longer fits HBM budget.")
                try:
                    admitted_vmapped, _ = _tpu_val_template._compile_and_admit_exec(
                        structure_predictor,
                        model_name,
                        vmapped,
                        call_args,
                        padded_residue_count=plen,
                        raise_on_reject=True,
                    )
                    if entry is None:
                        with _VMAP_CACHE_LOCK:
                            cache[ckey] = (vmapped, compiled_single_ref)
                            while len(cache) > _MAX_VMAP_CACHE_ENTRIES:
                                cache.popitem(last=False)
                    pos_b, mask_b, met_b = predict_same_template_batch(admitted_vmapped, model_params, keys, seqs, static_args, batch_width=width)
                    jax.block_until_ready((pos_b, mask_b, met_b))
                except Exception as exc:
                    if _is_batch_fallback_error(exc):
                        _evict_failed_exec(ckey, vmapped, exec_cache_key=exec_cache_key)
                    raise

            for offset, idx in enumerate(chunk_idxs):
                met_i = jax.tree_util.tree_map(lambda x, o=offset: x[o], met_b)
                outputs[idx] = _unpack_prediction(complexes[idx], packed_items[idx], pos_b[offset], mask_b[offset], met_i)

        group_abort_to_serial = False
        cursor = 0
        while cursor < len(group):
            remaining_n = len(group) - cursor
            if batch_size is not None:
                explicit_bs = max(1, min(_MAX_COMPLEX_VMAP_B, int(batch_size)))
                target_w = explicit_bs if is_binder_alone else min(explicit_bs, remaining_n)
            else:
                target_w = tpu_val_batch_width(
                    plen, is_binder_alone=is_binder_alone, candidate_count=remaining_n, complex_vmap_b=complex_b,
                    is_v5p=is_v5p, hbm_gib=eff_hbm_gib, pooled=pooled, env=tail_env,
                )
            eff_step = min(chunk_step, tail_width_cap, remaining_n)
            if target_w < 2 or eff_step < 2 or tail_width_cap < 2:
                idx = group[cursor]
                outputs[idx] = (
                    _predict_serial_with_key(
                        structure_predictor, complexes[idx], model_name, softmax_weight, one_hot_weight,
                        temperature, logit_scale, dropout=dropout, key=item_keys[idx],
                    )
                    if item_keys is not None
                    else _predict_single_or_hoisted(
                        structure_predictor, complexes[idx], model_name, softmax_weight, one_hot_weight,
                        temperature, logit_scale, dropout=dropout,
                    )
                )
                cursor += 1
                continue

            # Compile-aware tail reuse: check if remaining_n (when 2 <= remaining_n < tail_width_cap)
            # can directly reuse an already-compiled, HBM-admitted wider executable W with 2*r >= W.
            reused_w: int | None = None
            take_n = min(eff_step, target_w)
            chunk_idxs = group[cursor:cursor + take_n]
            if 2 <= remaining_n < tail_width_cap:
                cand_idxs = group[cursor:cursor + remaining_n]
                with _VMAP_CACHE_LOCK:
                    probe_w = _select_compiled_tail_width(
                        cache,
                        _make_ckey(remaining_n),
                        remaining_n,
                        width_index=ckey_width_index,
                        max_width=tail_width_cap,
                        env=None,
                    )
                if probe_w is not None and _tail_width_admitted(cand_idxs, probe_w):
                    chunk_idxs = cand_idxs
                    take_n = remaining_n
                    reused_w = probe_w
            elif 2 <= len(chunk_idxs) < tail_width_cap:
                with _VMAP_CACHE_LOCK:
                    probe_w = _select_compiled_tail_width(
                        cache,
                        _make_ckey(len(chunk_idxs)),
                        len(chunk_idxs),
                        width_index=ckey_width_index,
                        max_width=tail_width_cap,
                        env=None,
                    )
                if probe_w is not None and _tail_width_admitted(chunk_idxs, probe_w):
                    reused_w = probe_w

            if reused_w is not None:
                chunk_width = reused_w
            elif is_binder_alone and batch_size is None:
                chunk_width = min(target_w, tail_width_cap)
                if chunk_width < len(chunk_idxs):
                    chunk_idxs = group[cursor:cursor + chunk_width]
                    take_n = chunk_width
            else:
                chunk_width = max(len(chunk_idxs), min(target_w, tail_width_cap)) if is_binder_alone else len(chunk_idxs)

            # Draw keys ONLY for the real items in this chunk (never for dummy tail padding).
            chunk_key_list = (
                [item_keys[i] for i in chunk_idxs]
                if item_keys is not None
                else [structure_predictor._device_call_key(False) for _ in chunk_idxs]
            )
            if not _keys_vmap_safe(chunk_key_list):
                for idx, key in zip(chunk_idxs, chunk_key_list):
                    outputs[idx] = _predict_serial_with_key(
                        structure_predictor, complexes[idx], model_name,
                        softmax_weight, one_hot_weight, temperature, logit_scale,
                        dropout=dropout, key=key,
                    )
                group_abort_to_serial = True
                break
            fallback_ladder = (chunk_width,) + _fallback_widths_below(chunk_width, eff_hbm_gib=eff_hbm_gib)
            chunk_succeeded = False
            min_failed_width = chunk_width + 1
            for attempt_i, attempt_w in enumerate(fallback_ladder):
                if attempt_w >= min_failed_width:
                    continue
                if attempt_i > 0 and len(chunk_idxs) < 2:
                    break
                cur_w = attempt_w
                try:
                    if attempt_i == 0:
                        _run_chunk_at_width(chunk_idxs, chunk_key_list, cur_w)
                    else:
                        # Split rejected chunk into sub-chunks of at most attempt_w preserving exact keys.
                        for sub_start in range(0, len(chunk_idxs), attempt_w):
                            sub_idxs = chunk_idxs[sub_start:sub_start + attempt_w]
                            sub_keys = chunk_key_list[sub_start:sub_start + attempt_w]
                            if len(sub_idxs) < 2:
                                outputs[sub_idxs[0]] = _predict_serial_with_key(
                                    structure_predictor, complexes[sub_idxs[0]], model_name,
                                    softmax_weight, one_hot_weight, temperature, logit_scale,
                                    dropout=dropout, key=sub_keys[0],
                                )
                            else:
                                cur_w = len(sub_idxs)
                                _run_chunk_at_width(sub_idxs, sub_keys, cur_w)
                        tail_width_cap = min(tail_width_cap, attempt_w)
                    chunk_succeeded = True
                    break
                except Exception as exc:
                    if not _is_batch_fallback_error(exc):
                        raise
                    min_failed_width = min(min_failed_width, cur_w)
                    tail_width_cap = min(tail_width_cap, max(1, min_failed_width - 1))
                    # Only keep un-computed items for the next narrower attempt (preserving keys).
                    remaining = [(idx, key) for idx, key in zip(chunk_idxs, chunk_key_list) if outputs[idx] is None]
                    chunk_idxs = [idx for idx, _ in remaining]
                    chunk_key_list = [key for _, key in remaining]
                    if not chunk_idxs:
                        chunk_succeeded = True
                        break

            if not chunk_succeeded:
                # Final serial B=1 retry with EXACT unchanged per-candidate keys,
                # then run any remaining unvisited candidates in this group serially.
                for idx, key in zip(chunk_idxs, chunk_key_list):
                    if outputs[idx] is None:
                        outputs[idx] = _predict_serial_with_key(
                            structure_predictor, complexes[idx], model_name,
                            softmax_weight, one_hot_weight, temperature, logit_scale,
                            dropout=dropout, key=key,
                        )
                group_abort_to_serial = True
                break
            cursor += take_n

        if group_abort_to_serial:
            for idx in group:
                if outputs[idx] is None:
                    outputs[idx] = _predict_serial_with_key(
                        structure_predictor, complexes[idx], model_name,
                        softmax_weight, one_hot_weight, temperature, logit_scale,
                        dropout=dropout, key=(item_keys[idx] if item_keys is not None else None),
                    )

    return [o for o in outputs if o is not None]
