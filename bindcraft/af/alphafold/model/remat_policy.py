# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
# Governed by the Ariax Bio Source-Available License 1.0 (see LICENSE).

"""CUDA selective Evoformer rematerialization policies and split-stack execution seam.

Provides VRAM-bounded rematerialization strategies for the 48-block AlphaFold 2
Evoformer trunk while preserving 100% identical Haiku parameter keys, ``(count, ...)``
stacked shapes, and per-layer ``hk.scan`` PRNG advancement so existing AF2 checkpoints
load verbatim:

  * ``full`` (default until Wave 2 live ``cuda_async`` calibration): wrap the entire
    ``EvoformerIteration`` in ``hk.remat`` inside ``layer_stack``.
  * ``save_cueq_attn`` (also aliased as ``split_save_cueq_attn``): wrap blocks in
    ``hk.remat(..., policy=cuda_save_cueq_attn_policy)`` which explicitly saves the
    ``triangle_attention_fwd`` primitive outputs (``O + LSE``, NOT QKV projections)
    so the forward attention kernel is not replayed inside backward ``remat2``.
    Supports split-stack tail placement via ``BC2_CUDA_REMAT_TAIL_BLOCKS=M`` (first
    ``count - M`` blocks full ``hk.remat``, last ``M`` blocks ``save_cueq_attn``).
  * ``split``: first ``count - M`` blocks full ``hk.remat`` and last ``M`` blocks
    un-rematted over the exact same ``(count, ...)`` parameter stack.
  * ``submod``: outer ``EvoformerIteration`` un-rematted on the last ``M`` blocks
    (all blocks when ``M`` is unset) with inner ``hk.remat`` on high-VRAM / low-compute
    submodules (``OuterProductMean``, ``MSATransition``, ``TriangleMultiplication``
    outgoing/incoming, ``PairTransition``).
  * ``nested_submod``: opt-in / OOM-gated capacity mode keeping outer
    ``hk.remat(evoformer_fn)`` AND wrapping the 6 heavy pair/MSA submodules
    (``OuterProductMean``, ``TriangleMultiplication`` outgoing/incoming,
    ``TriangleAttention`` starting/ending node, ``PairTransition``) in inner
    ``hk.remat`` to shrink active single-block backward tape for 16-24 GB / giant-N.
  * ``auto``: consults ``CUDA_ASYNC_CALIBRATION_TABLE`` (intentionally empty until
    Wave 2 live RTX 6000 / H100 / 24 GB ``cuda_async`` measurements land; conservatively
    resolves to ``full`` until calibrated).

All selective/split/nested policies are strictly DISABLED when ``use_remat=False``
(e.g. ``stop_gradient`` intermediate recycles) or ``validation_mode=True``.
"""
from __future__ import annotations

import contextlib
import contextvars
from dataclasses import dataclass
import functools
import os
from typing import Any, Callable, Optional, Tuple
import warnings

import haiku as hk
import jax.numpy as jnp

from bindcraft import _accel_cuda
from bindcraft.af import accel
from bindcraft.af.alphafold.model import layer_stack

ENV_REMAT_MODE = 'BC2_CUDA_REMAT_MODE'
ENV_REMAT_TAIL_BLOCKS = 'BC2_CUDA_REMAT_TAIL_BLOCKS'

CUDA_TRI_ATTN_CHECKPOINT_NAME = 'cuda_tri_attn_out'

VALID_REMAT_MODES = frozenset({
    'full',
    'save_cueq_attn',
    'split',
    'submod',
    'nested_submod',
    'auto',
})
_MODE_ALIASES = {
    'full': 'full',
    'stock': 'full',
    'save_cueq_attn': 'save_cueq_attn',
    'split_save_cueq_attn': 'save_cueq_attn',
    'split': 'split',
    'adaptive': 'split',
    'submod': 'submod',
    'submodule': 'submod',
    'nested_submod': 'nested_submod',
    'auto': 'auto',
}

_SUBMOD_WRAP_NAMES = frozenset({
    'outer_product_mean',
    'msa_transition',
    'triangle_multiplication_outgoing',
    'triangle_multiplication_incoming',
    'pair_transition',
})

_NESTED_SUBMOD_WRAP_NAMES = frozenset({
    'outer_product_mean',
    'triangle_multiplication_outgoing',
    'triangle_multiplication_incoming',
    'triangle_attention_starting_node',
    'triangle_attention_ending_node',
    'pair_transition',
})


@dataclass(frozen=True)
class CudaAsyncCalibrationRule:
  """Verified ``cuda_async`` remat rule for a VRAM tier and residue-length band."""

  min_vram_gib: float
  max_vram_gib: Optional[float]
  max_n_res: int
  mode: str
  tail_blocks: Optional[int] = None
  source: str = ''


# Intentionally empty until Wave 2 live `cuda_async` measurements on RTX 6000 (96 GB),
# H100 (80 GB), and consumer 16-24 GB GPUs populate verified entries. Do NOT copy
# unverified BFC-era quadratic curves from `hc/w1-e-adaptive-remat` as active defaults.
# Target Wave 2 calibration slots (for reference only, inactive here):
#   - 80-96 GB, N <= 640: save_cueq_attn (tail_blocks=48)
#   - 80-96 GB, N >= 768: save_cueq_attn (smaller M calibrated under cuda_async)
#   - 16-24 GB, N >= 480: full (M=0) or nested_submod when OOM-gated
CUDA_ASYNC_CALIBRATION_TABLE: tuple[CudaAsyncCalibrationRule, ...] = ()

_INNER_REMAT_CTX: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    'tc2_cuda_inner_remat_mode', default=None
)
_TRI_ATTN_TAG_CTX: contextvars.ContextVar[Optional[bool]] = contextvars.ContextVar(
    'tc2_cuda_tri_attn_tag', default=None
)
_IN_TRI_ATTN_SCOPE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    'tc2_cuda_in_tri_attn_scope', default=False
)


def _gc_get(global_config: Any, key: str, default: Any) -> Any:
  if global_config is None:
    return default
  if hasattr(global_config, 'get'):
    return global_config.get(key, default)
  return getattr(global_config, key, default)


def canonicalize_remat_mode(raw: Optional[str], *, default: str = 'full') -> str:
  """Normalize a CUDA remat mode string to ``VALID_REMAT_MODES`` (invalid warns -> ``'full'``)."""
  if raw is None or not str(raw).strip():
    return default
  key = str(raw).strip().lower()
  if key in _MODE_ALIASES:
    return _MODE_ALIASES[key]
  warnings.warn(
      f'Unknown {ENV_REMAT_MODE}={raw!r}; falling back to stock full rematerialization.',
      RuntimeWarning,
  )
  return 'full'


def auto_select_remat_mode(
    *,
    n_res: Optional[int] = None,
    vram_gib: Optional[float] = None,
    count: int = 48,
    table: tuple[CudaAsyncCalibrationRule, ...] = CUDA_ASYNC_CALIBRATION_TABLE,
) -> Tuple[str, Optional[int]]:
  """Resolve ``'auto'`` against a ``cuda_async`` calibration table.

  Returns ``('full', 0)`` whenever the table is empty (default before Wave 2 live
  calibration) or when ``n_res`` / ``vram_gib`` is unknown.
  """
  if not table or n_res is None or int(n_res) <= 0:
    return 'full', 0
  gib = _accel_cuda.effective_cuda_vram_gib() if vram_gib is None else float(vram_gib)
  if gib <= 0.0:
    return 'full', 0
  n = int(n_res)

  matches = [
      rule for rule in table
      if gib >= rule.min_vram_gib
      and (rule.max_vram_gib is None or gib < rule.max_vram_gib)
      and n <= rule.max_n_res
  ]
  if not matches:
    return 'full', 0

  # Prefer the most specific VRAM lower bound and tightest sequence-length ceiling.
  best = max(matches, key=lambda r: (r.min_vram_gib, -r.max_n_res))
  mode = canonicalize_remat_mode(best.mode, default='full')
  if mode == 'auto':
    return 'full', 0
  if best.tail_blocks is None:
    return mode, None
  return mode, max(0, min(int(count), int(best.tail_blocks)))


def _parse_tail_blocks_override(
    count: int,
    tail_blocks_override: Optional[int] = None,
) -> Optional[int]:
  total_blocks = int(count)
  if total_blocks <= 0:
    return 0
  if tail_blocks_override is not None:
    return max(0, min(total_blocks, int(tail_blocks_override)))
  raw = os.environ.get(ENV_REMAT_TAIL_BLOCKS, '').strip()
  if not raw:
    return None
  try:
    return max(0, min(total_blocks, int(raw)))
  except ValueError:
    warnings.warn(
        f'Invalid integer {ENV_REMAT_TAIL_BLOCKS}={raw!r}; ignoring override.',
        RuntimeWarning,
    )
    return None


def resolve_remat_mode(
    *,
    use_remat: bool,
    fast_kernels: bool = True,
    validation_mode: bool = False,
    global_config: Any = None,
    mode_override: Optional[str] = None,
    n_res: Optional[int] = None,
    vram_gib: Optional[float] = None,
    count: int = 48,
    table: tuple[CudaAsyncCalibrationRule, ...] = CUDA_ASYNC_CALIBRATION_TABLE,
) -> str:
  """Resolve effective Evoformer remat mode.

  Returns:
    One of ``{'none', 'full', 'save_cueq_attn', 'split', 'submod', 'nested_submod'}``.

  Safety gates:
    * ``use_remat=False`` (including ``stop_gradient`` intermediate recycles) -> ``'none'``.
    * ``validation_mode=True`` -> ``'full'`` (strictly disables all selective/split/nested
      modes so zero selective training residuals are ever saved on forward-only passes).
    * ``fast_kernels=False`` or ``BC2_FAST_KERNELS=0`` -> ``'full'``.
    * Non-CUDA backends without explicit ``mode_override`` -> ``'full'``.
  """
  if not use_remat:
    return 'none'
  if validation_mode:
    return 'full'
  if not fast_kernels or not accel.fast_kernels_enabled():
    return 'full'

  if mode_override is not None:
    mode = canonicalize_remat_mode(mode_override, default='full')
  else:
    if not _accel_cuda.is_cuda_backend():
      return 'full'
    raw = _gc_get(global_config, 'cuda_remat_mode', None)
    if raw is None or not str(raw).strip():
      raw = os.environ.get(ENV_REMAT_MODE, '')
    mode = canonicalize_remat_mode(raw, default='full')

  if mode == 'auto':
    mode, _ = auto_select_remat_mode(
        n_res=n_res,
        vram_gib=vram_gib,
        count=count,
        table=table,
    )
  return mode


def recommended_tail_blocks(
    n_res: int,
    count: int,
    *,
    mode: str = 'save_cueq_attn',
    vram_gib: Optional[float] = None,
    tail_blocks_override: Optional[int] = None,
    table: tuple[CudaAsyncCalibrationRule, ...] = CUDA_ASYNC_CALIBRATION_TABLE,
) -> int:
  """Select trailing Evoformer block count ``M`` in ``[0, count]`` for split/tail policies."""
  total_blocks = int(count)
  if total_blocks <= 0:
    return 0

  canon = canonicalize_remat_mode(mode, default='full')
  if canon == 'none':
    return total_blocks
  if canon in ('full', 'nested_submod'):
    return 0

  explicit = _parse_tail_blocks_override(total_blocks, tail_blocks_override)
  if explicit is not None:
    return explicit

  if canon == 'auto':
    resolved_mode, cal_tail = auto_select_remat_mode(
        n_res=n_res,
        vram_gib=vram_gib,
        count=total_blocks,
        table=table,
    )
    if resolved_mode in ('full', 'nested_submod'):
      return 0
    if cal_tail is not None:
      return cal_tail
    return total_blocks if resolved_mode in ('save_cueq_attn', 'submod') else 0

  # Explicit `save_cueq_attn` / `submod` applies to all blocks unless M is overridden.
  if canon in ('save_cueq_attn', 'submod'):
    return total_blocks

  # `split` has no active unverified BFC curve; consult calibration table or stay M=0.
  resolved_mode, cal_tail = auto_select_remat_mode(
      n_res=n_res,
      vram_gib=vram_gib,
      count=total_blocks,
      table=table,
  )
  if resolved_mode == 'split' and cal_tail is not None:
    return cal_tail
  return 0


def _is_cueq_tri_attn_fwd_name(raw_name: Any) -> bool:
  """Return True if a primitive/FFI/Pallas target name is a cuEq/CUDA tri-attn fwd kernel."""
  name = str(raw_name or '').strip().lower()
  if not name or '_bwd' in name or 'backward' in name:
    return False
  is_fwd = ('_fwd' in name) or ('forward' in name)
  if 'triangle_attention_fwd' in name or 'tri_attn_fwd' in name:
    return True
  if name.startswith(('tc2_cuda_tri_', 'tc2_tri_')) and is_fwd:
    return True
  if is_fwd and ('triangle_attention' in name or 'tri_attn' in name):
    if any(tok in name for tok in ('cueq', 'cuex', 'cue_')):
      return True
  return False


def cuda_save_cueq_attn_policy(prim, *avals, **params) -> bool:
  """JAX 0.11.2 remat policy saving cuEq triangle attention fwd outputs (``O + LSE``).

  Explicitly matches the forward primitive directly (custom ``triangle_attention_fwd``
  primitive, ``ffi_call`` target name, legacy custom call target, or ``pallas_call``
  kernel name) so XLA/JAX ``remat2`` does not replay the forward attention kernel
  during backward while still recomputing QKV projections (avoiding ``+21-38 GiB`` QKV).

  Also accepts ``checkpoint_name(..., 'cuda_tri_attn_out')`` as a fallback marker for
  CPU tests and non-cuEq attention fallback paths.
  """
  del avals
  pname = str(getattr(prim, 'name', '') or '')
  pname_l = pname.lower()

  # 1. Direct custom primitive (e.g. `triangle_attention_fwd`).
  if _is_cueq_tri_attn_fwd_name(pname_l):
    return True

  # 2. JAX FFI / legacy XLA custom call target match.
  if pname_l in ('ffi_call', 'custom_call', 'xla_custom_call'):
    target = (
        params.get('target_name')
        or params.get('call_target_name')
        or params.get('name')
        or ''
    )
    if _is_cueq_tri_attn_fwd_name(target):
      return True

  # 3. Pallas kernel call target match.
  if pname_l == 'pallas_call':
    kname = params.get('name', '')
    if _is_cueq_tri_attn_fwd_name(kname):
      return True

  # 4. Fallback marker for tests and non-cuEq CPU attention paths.
  if pname == 'name' and params.get('name', '') == CUDA_TRI_ATTN_CHECKPOINT_NAME:
    return True

  return False


cuda_save_cueq_attn_policy.__name__ = 'cuda_save_cueq_attn_policy'


@contextlib.contextmanager
def inner_remat_context(mode: str):
  """Scoped override informing ``EvoformerIteration`` which inner remat mode is active."""
  norm = str(mode or 'none').strip().lower()
  if norm not in ('none', 'submod', 'nested_submod'):
    norm = 'none'
  token = _INNER_REMAT_CTX.set(norm)
  try:
    yield
  finally:
    _INNER_REMAT_CTX.reset(token)


@contextlib.contextmanager
def tri_attn_tag_context(enabled: bool):
  """Scoped toggle enabling ``cuda_tri_attn_out`` fallback checkpoint tagging."""
  token = _TRI_ATTN_TAG_CTX.set(bool(enabled))
  try:
    yield
  finally:
    _TRI_ATTN_TAG_CTX.reset(token)


@contextlib.contextmanager
def tri_attn_checkpoint_scope(global_config: Any = None):
  """Mark entry into ``TriangleAttention`` so fallback ``Attention`` can tag its output."""
  if not should_tag_tri_attn_out(global_config):
    yield
    return
  token = _IN_TRI_ATTN_SCOPE.set(True)
  try:
    yield
  finally:
    _IN_TRI_ATTN_SCOPE.reset(token)


def active_inner_remat_mode(global_config: Any = None) -> str:
  """Return ``'none'``, ``'submod'``, or ``'nested_submod'`` for ``EvoformerIteration``."""
  if global_config is not None:
    if not bool(_gc_get(global_config, 'use_remat', False)):
      return 'none'
    if bool(_gc_get(global_config, 'validation_mode', False)):
      return 'none'
  override = _INNER_REMAT_CTX.get()
  if override is not None:
    return override
  if global_config is None:
    return 'none'
  mode = resolve_remat_mode(
      use_remat=bool(_gc_get(global_config, 'use_remat', False)),
      fast_kernels=bool(_gc_get(global_config, 'fast_kernels', True)),
      validation_mode=bool(_gc_get(global_config, 'validation_mode', False)),
      global_config=global_config,
  )
  return mode if mode in ('submod', 'nested_submod') else 'none'


def should_remat_submodule(submod_name: str, inner_remat_mode: str) -> bool:
  """Return True if ``submod_name`` should be wrapped in inner ``hk.remat``."""
  if inner_remat_mode == 'submod':
    return submod_name in _SUBMOD_WRAP_NAMES
  if inner_remat_mode == 'nested_submod':
    return submod_name in _NESTED_SUBMOD_WRAP_NAMES
  return False


def should_tag_tri_attn_out(global_config: Any = None) -> bool:
  """Return True when ``save_cueq_attn`` fallback tagging is allowed in this pass."""
  if global_config is not None:
    if not bool(_gc_get(global_config, 'use_remat', False)):
      return False
    if bool(_gc_get(global_config, 'validation_mode', False)):
      return False
  override = _TRI_ATTN_TAG_CTX.get()
  if override is not None:
    return bool(override)
  if global_config is None:
    return False
  mode = resolve_remat_mode(
      use_remat=bool(_gc_get(global_config, 'use_remat', False)),
      fast_kernels=bool(_gc_get(global_config, 'fast_kernels', True)),
      validation_mode=bool(_gc_get(global_config, 'validation_mode', False)),
      global_config=global_config,
  )
  return mode == 'save_cueq_attn'


def should_tag_tri_attn_checkpoint(global_config: Any = None) -> bool:
  """Return True inside ``TriangleAttention`` when stock/fallback ``Attention`` should tag output."""
  return _IN_TRI_ATTN_SCOPE.get() and should_tag_tri_attn_out(global_config)


def is_submod_remat_active(global_config: Any = None) -> bool:
  """Return True when ``submod`` (un-rematted outer) rematerialization is active."""
  return active_inner_remat_mode(global_config) == 'submod'


def is_nested_submod_remat_active(global_config: Any = None) -> bool:
  """Return True when ``nested_submod`` (outer + inner ``hk.remat``) mode is active."""
  return active_inner_remat_mode(global_config) == 'nested_submod'


def _resolve_mode_and_tail_override(
    *,
    use_remat: bool,
    fast_kernels: bool,
    validation_mode: bool,
    global_config: Any,
    mode_override: Optional[str],
    tail_blocks_override: Optional[int],
    n_res: Optional[int],
    vram_gib: Optional[float],
    count: int,
    table: tuple[CudaAsyncCalibrationRule, ...],
) -> Tuple[str, Optional[int]]:
  """Resolve effective mode and optional auto tail override in a single pass."""
  if not use_remat:
    return 'none', tail_blocks_override
  if validation_mode:
    return 'full', tail_blocks_override
  if not fast_kernels or not accel.fast_kernels_enabled():
    return 'full', tail_blocks_override

  if mode_override is not None:
    mode = canonicalize_remat_mode(mode_override, default='full')
  else:
    if not _accel_cuda.is_cuda_backend():
      return 'full', tail_blocks_override
    raw = _gc_get(global_config, 'cuda_remat_mode', None)
    if raw is None or not str(raw).strip():
      raw = os.environ.get(ENV_REMAT_MODE, '')
    mode = canonicalize_remat_mode(raw, default='full')

  if mode == 'auto':
    mode, auto_tail = auto_select_remat_mode(
        n_res=n_res,
        vram_gib=vram_gib,
        count=count,
        table=table,
    )
    eff_tail = auto_tail if tail_blocks_override is None else tail_blocks_override
    return mode, eff_tail
  return mode, tail_blocks_override


def describe_remat_policy(
    n_res: int,
    count: int = 48,
    *,
    use_remat: bool = True,
    fast_kernels: bool = True,
    validation_mode: bool = False,
    global_config: Any = None,
    mode_override: Optional[str] = None,
    tail_blocks_override: Optional[int] = None,
    vram_gib: Optional[float] = None,
    table: tuple[CudaAsyncCalibrationRule, ...] = CUDA_ASYNC_CALIBRATION_TABLE,
) -> dict[str, Any]:
  """Return a structured summary of the resolved CUDA Evoformer remat policy."""
  mode, effective_tail_override = _resolve_mode_and_tail_override(
      use_remat=use_remat,
      fast_kernels=fast_kernels,
      validation_mode=validation_mode,
      global_config=global_config,
      mode_override=mode_override,
      tail_blocks_override=tail_blocks_override,
      n_res=n_res,
      vram_gib=vram_gib,
      count=count,
      table=table,
  )

  if mode == 'none':
    tail_blocks = int(count)
    rematted_blocks = 0
  elif mode in ('full', 'nested_submod'):
    tail_blocks = 0
    rematted_blocks = int(count)
  else:
    tail_blocks = recommended_tail_blocks(
        n_res,
        count,
        mode=mode,
        vram_gib=vram_gib,
        tail_blocks_override=effective_tail_override,
        table=table,
    )
    rematted_blocks = max(0, int(count) - tail_blocks)

  return {
      'mode': mode,
      'count': int(count),
      'rematted_blocks': rematted_blocks,
      'tail_blocks': tail_blocks,
      'submod_remat': (mode == 'submod' and tail_blocks > 0),
      'nested_submod_remat': (mode == 'nested_submod'),
      'save_cueq_attn': (mode == 'save_cueq_attn' and tail_blocks > 0),
      'validation_mode': bool(validation_mode),
  }


def run_evoformer_stack(
    evoformer_iteration_fn: Callable[[Tuple[dict[str, Any], Any]], Tuple[dict[str, Any], Any]],
    count: int,
    msa_act: jnp.ndarray,
    pair_act: jnp.ndarray,
    safe_key: Any,
    *,
    global_config: Any = None,
    use_remat: Optional[bool] = None,
    fast_kernels: Optional[bool] = None,
    validation_mode: Optional[bool] = None,
    unroll: int = 1,
    name: Optional[str] = None,
    mode_override: Optional[str] = None,
    tail_blocks_override: Optional[int] = None,
    vram_gib: Optional[float] = None,
    table: tuple[CudaAsyncCalibrationRule, ...] = CUDA_ASYNC_CALIBRATION_TABLE,
) -> Tuple[jnp.ndarray, jnp.ndarray, Any]:
  """Execute the Evoformer trunk stack with the active CUDA rematerialization policy.

  Preserves the exact ``(count, ...)`` Haiku parameter stack, global block indices,
  ``hk.running_init()`` behavior, and ``hk.scan`` RNG carry across all modes.
  """
  eff_use_remat = bool(_gc_get(global_config, 'use_remat', False)) if use_remat is None else bool(use_remat)
  eff_fast_kernels = bool(_gc_get(global_config, 'fast_kernels', True)) if fast_kernels is None else bool(fast_kernels)
  eff_validation = bool(_gc_get(global_config, 'validation_mode', False)) if validation_mode is None else bool(validation_mode)

  n_res = int(pair_act.shape[0])
  mode, eff_tail_override = _resolve_mode_and_tail_override(
      use_remat=eff_use_remat,
      fast_kernels=eff_fast_kernels,
      validation_mode=eff_validation,
      global_config=global_config,
      mode_override=mode_override,
      tail_blocks_override=tail_blocks_override,
      n_res=n_res,
      vram_gib=vram_gib,
      count=count,
      table=table,
  )

  evoformer_input = {'msa': msa_act, 'pair': pair_act}

  if mode == 'none':
    with inner_remat_context('none'), tri_attn_tag_context(False):
      stack = layer_stack.layer_stack(count, unroll=unroll, name=name)(evoformer_iteration_fn)
      evoformer_output, safe_key = stack((evoformer_input, safe_key))
  elif mode == 'full':
    with inner_remat_context('none'), tri_attn_tag_context(False):
      remat_fn = hk.remat(evoformer_iteration_fn)
      stack = layer_stack.layer_stack(count, unroll=unroll, name=name)(remat_fn)
      evoformer_output, safe_key = stack((evoformer_input, safe_key))
  elif mode == 'nested_submod':
    with inner_remat_context('nested_submod'), tri_attn_tag_context(False):
      remat_fn = hk.remat(evoformer_iteration_fn)
      stack = layer_stack.layer_stack(count, unroll=unroll, name=name)(remat_fn)
      evoformer_output, safe_key = stack((evoformer_input, safe_key))
  elif mode == 'save_cueq_attn':
    m_tail = recommended_tail_blocks(
        n_res,
        count,
        mode='save_cueq_attn',
        vram_gib=vram_gib,
        tail_blocks_override=eff_tail_override,
        table=table,
    )
    tail_remat = functools.partial(hk.remat, policy=cuda_save_cueq_attn_policy)
    if m_tail <= 0:
      with inner_remat_context('none'), tri_attn_tag_context(False):
        stack = layer_stack.layer_stack(count, unroll=unroll, name=name)(
            hk.remat(evoformer_iteration_fn)
        )
        evoformer_output, safe_key = stack((evoformer_input, safe_key))
    elif m_tail >= count:
      with inner_remat_context('none'), tri_attn_tag_context(True):
        stack = layer_stack.layer_stack(count, unroll=unroll, name=name)(
            tail_remat(evoformer_iteration_fn)
        )
        evoformer_output, safe_key = stack((evoformer_input, safe_key))
    else:
      @contextlib.contextmanager
      def _head_ctx():
        with inner_remat_context('none'), tri_attn_tag_context(False):
          yield

      @contextlib.contextmanager
      def _tail_ctx():
        with inner_remat_context('none'), tri_attn_tag_context(True):
          yield

      stack = layer_stack.split_layer_stack(
          count,
          tail_count=m_tail,
          unroll=unroll,
          head_wrapper=hk.remat,
          tail_wrapper=tail_remat,
          head_context=_head_ctx,
          tail_context=_tail_ctx,
          name=name,
      )(evoformer_iteration_fn)
      evoformer_output, safe_key = stack((evoformer_input, safe_key))
  elif mode == 'submod':
    m_tail = recommended_tail_blocks(
        n_res,
        count,
        mode='submod',
        vram_gib=vram_gib,
        tail_blocks_override=eff_tail_override,
        table=table,
    )
    if m_tail <= 0:
      with inner_remat_context('none'), tri_attn_tag_context(False):
        stack = layer_stack.layer_stack(count, unroll=unroll, name=name)(
            hk.remat(evoformer_iteration_fn)
        )
        evoformer_output, safe_key = stack((evoformer_input, safe_key))
    elif m_tail >= count:
      with inner_remat_context('submod'), tri_attn_tag_context(False):
        stack = layer_stack.layer_stack(count, unroll=unroll, name=name)(evoformer_iteration_fn)
        evoformer_output, safe_key = stack((evoformer_input, safe_key))
    else:
      @contextlib.contextmanager
      def _head_ctx():
        with inner_remat_context('none'), tri_attn_tag_context(False):
          yield

      @contextlib.contextmanager
      def _tail_ctx():
        with inner_remat_context('submod'), tri_attn_tag_context(False):
          yield

      stack = layer_stack.split_layer_stack(
          count,
          tail_count=m_tail,
          unroll=unroll,
          head_wrapper=hk.remat,
          tail_wrapper=None,
          head_context=_head_ctx,
          tail_context=_tail_ctx,
          name=name,
      )(evoformer_iteration_fn)
      evoformer_output, safe_key = stack((evoformer_input, safe_key))
  elif mode == 'split':
    m_tail = recommended_tail_blocks(
        n_res,
        count,
        mode='split',
        vram_gib=vram_gib,
        tail_blocks_override=eff_tail_override,
        table=table,
    )
    with inner_remat_context('none'), tri_attn_tag_context(False):
      if m_tail <= 0:
        stack = layer_stack.layer_stack(count, unroll=unroll, name=name)(
            hk.remat(evoformer_iteration_fn)
        )
      elif m_tail >= count:
        stack = layer_stack.layer_stack(count, unroll=unroll, name=name)(evoformer_iteration_fn)
      else:
        stack = layer_stack.split_layer_stack(
            count,
            tail_count=m_tail,
            unroll=unroll,
            head_wrapper=hk.remat,
            tail_wrapper=None,
            name=name,
        )(evoformer_iteration_fn)
      evoformer_output, safe_key = stack((evoformer_input, safe_key))
  else:
    raise ValueError(f'Unknown CUDA Evoformer remat mode: {mode!r}')

  return evoformer_output['msa'], evoformer_output['pair'], safe_key
