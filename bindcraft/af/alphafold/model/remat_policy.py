# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
# Governed by the Ariax Bio Source-Available License 1.0 (see LICENSE).

"""CUDA selective Evoformer rematerialization policies and split/alternating stacks.

Provides VRAM-bounded rematerialization strategies for the 48-block AlphaFold 2
Evoformer trunk while preserving 100% identical Haiku parameter keys, ``(count, ...)``
stacked shapes, and per-layer ``hk.scan`` PRNG advancement so existing AF2 checkpoints
load verbatim:

  * ``full`` (default outside Hopper): wrap the entire ``EvoformerIteration`` in ``hk.remat`` inside
    ``layer_stack``.
  * ``save_cueq_attn`` (alias ``split_save_cueq_attn``): wrap blocks in
    ``hk.remat(..., policy=cuda_save_cueq_attn_policy)`` saving ``triangle_attention_fwd``
    outputs (``O + LSE``). Supports ``BC2_CUDA_REMAT_TAIL_BLOCKS=M``.
  * ``foldjet_triattn``: save FoldJet ``tc2_fj_triattn_fwd`` FFI outputs/residuals
    so backward never replays FoldJet ``TriAttn_fwd``. Supports ``TAIL_BLOCKS=M``.
  * ``foldjet_trimul``: save FoldJet ``tc2_fj_trimul_fwd`` FFI outputs/residuals
    so backward never replays FoldJet ``TriMul_fwd``. Supports ``TAIL_BLOCKS=M``.
  * ``foldjet_all``: save both FoldJet ``TriAttn_fwd`` and ``TriMul_fwd`` FFI
    outputs/residuals so backward never replays either kernel. Supports ``TAIL_BLOCKS=M``.
  * ``foldjet_all_pair``: ``foldjet_all`` plus the ``[N, N, 128]`` pair entry tensor
    before ``TriMul_out`` (avoiding ``MSA+OPM`` replay just to feed ``TriMul_out_bwd``).
  * ``foldjet_stride2``: alternating even/odd layer stack saving ``foldjet_all``
    checkpoints on every 2nd layer (even layers ``2k``) and ``full`` on odd layers
    (halving saved-checkpoint VRAM and FoldJet replay).
  * ``foldjet_triattn_stride2``: alternating even/odd layer stack saving
    ``foldjet_triattn`` checkpoints on every 2nd layer and ``full`` on odd layers.
  * ``layer_stride2``: alternating even/odd layer stack leaving even layers un-rematted
    and odd layers under full ``hk.remat``.
  * ``save_pair_only``: save only ``[N, N, 128]`` pair boundary tensors between pair
    sub-blocks (testing whether XLA avoids replay without saving FFI residuals).
  * ``split``: first ``count - M`` blocks full ``hk.remat`` and last ``M`` blocks
    un-rematted over the exact same ``(count, ...)`` parameter stack.
  * ``submod``: outer ``EvoformerIteration`` un-rematted on the last ``M`` blocks
    with inner ``hk.remat`` on high-VRAM / low-compute submodules.
  * ``nested_submod``: outer ``hk.remat`` AND inner ``hk.remat`` on 6 heavy submodules.
  * ``auto``: uses the Hopper length bands or an explicit calibration table.

All selective/split/alternating/nested policies are strictly DISABLED when
``use_remat=False`` (e.g. ``stop_gradient`` intermediate recycles) or
``validation_mode=True``.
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
ENV_REMAT_POLICY_ALIAS = 'BC2_CUDA_REMAT_POLICY'
ENV_REMAT_TAIL_BLOCKS = 'BC2_CUDA_REMAT_TAIL_BLOCKS'
ENV_REMAT_PREVENT_CSE = 'BC2_CUDA_REMAT_PREVENT_CSE'
ENV_REMAT_VRAM_SAFE = 'BC2_CUDA_REMAT_VRAM_SAFE'

_TRUE_ENV_VALUES = frozenset({'1', 'true', 't', 'yes', 'y', 'on'})
_FALSE_ENV_VALUES = frozenset({'0', 'false', 'f', 'no', 'n', 'off'})

CUDA_TRI_ATTN_CHECKPOINT_NAME = 'cuda_tri_attn_out'
CUDA_FOLDJET_TRIATTN_CHECKPOINT_NAME = 'cuda_fj_triattn_res'
CUDA_FOLDJET_TRIMUL_CHECKPOINT_NAME = 'cuda_fj_trimul_res'
CUDA_PAIR_BOUNDARY_CHECKPOINT_NAME = 'cuda_pair_boundary'

FOLDJET_TRIATTN_FWD_TARGETS = frozenset({
    'tc2_fj_triattn_fwd', 'tc2_fj_triattn_fwd_cmd',
    'tc2_fj_triattn_fwd_arena', 'tc2_fj_triattn_fwd_arena_cmd',
})
FOLDJET_TRIMUL_FWD_TARGETS = frozenset({'tc2_fj_trimul_fwd', 'tc2_fj_trimul_fwd_cmd'})

_PAIR_ENTRY_STAGES = frozenset({'pre_tm_out'})
_PAIR_ALL_STAGES = frozenset({
    'pre_tm_out',
    'post_tm_out',
    'post_tm_in',
    'post_ta_start',
    'post_ta_end',
})

VALID_REMAT_MODES = frozenset({
    'full',
    'save_cueq_attn',
    'foldjet_triattn',
    'foldjet_trimul',
    'foldjet_all',
    'foldjet_all_pair',
    'foldjet_stride2',
    'foldjet_triattn_stride2',
    'layer_stride2',
    'save_pair_only',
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
    'foldjet_triattn': 'foldjet_triattn',
    'fj_triattn': 'foldjet_triattn',
    'foldjet_trimul': 'foldjet_trimul',
    'fj_trimul': 'foldjet_trimul',
    'foldjet_all': 'foldjet_all',
    'fj_all': 'foldjet_all',
    'foldjet_all_pair': 'foldjet_all_pair',
    'fj_all_pair': 'foldjet_all_pair',
    'foldjet_stride2': 'foldjet_stride2',
    'fj_stride2': 'foldjet_stride2',
    'foldjet_triattn_stride2': 'foldjet_triattn_stride2',
    'fj_triattn_stride2': 'foldjet_triattn_stride2',
    'layer_stride2': 'layer_stride2',
    'save_pair_only': 'save_pair_only',
    'pair_only': 'save_pair_only',
    'split': 'split',
    'adaptive': 'split',
    'submod': 'submod',
    'submodule': 'submod',
    'nested_submod': 'nested_submod',
    'auto': 'auto',
}

_TAIL_SELECTIVE_MODES = frozenset({
    'save_cueq_attn',
    'foldjet_triattn',
    'foldjet_trimul',
    'foldjet_all',
    'foldjet_all_pair',
    'save_pair_only',
    'submod',
})

_VRAM_GATED_MODES = frozenset({
    'split',
    'submod',
    'save_pair_only',
    'foldjet_triattn',
    'foldjet_trimul',
    'foldjet_all',
    'foldjet_all_pair',
    'foldjet_stride2',
    'foldjet_triattn_stride2',
    'layer_stride2',
})

_VRAM_FALLBACK_CHAIN: dict[str, tuple[str, ...]] = {
    'foldjet_all_pair': ('foldjet_all', 'foldjet_stride2', 'foldjet_triattn_stride2', 'full'),
    'foldjet_all': ('foldjet_stride2', 'foldjet_triattn_stride2', 'full'),
    'foldjet_triattn': ('foldjet_triattn_stride2', 'full'),
    'foldjet_trimul': ('full',),
    'foldjet_stride2': ('foldjet_triattn_stride2', 'full'),
    'foldjet_triattn_stride2': ('full',),
    'layer_stride2': ('full',),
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


CUDA_ASYNC_CALIBRATION_TABLE: tuple[CudaAsyncCalibrationRule, ...] = ()

_SPLIT_CTX: contextvars.ContextVar[Optional[bool]] = contextvars.ContextVar(
    'tc2_cuda_split_remat', default=None
)
_INNER_REMAT_CTX: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    'tc2_cuda_inner_remat_mode', default=None
)
_INNER_PREVENT_CSE_CTX: contextvars.ContextVar[Optional[bool]] = contextvars.ContextVar(
    'tc2_cuda_inner_prevent_cse', default=None
)
_TRI_ATTN_TAG_CTX: contextvars.ContextVar[Optional[bool]] = contextvars.ContextVar(
    'tc2_cuda_tri_attn_tag', default=None
)
_IN_TRI_ATTN_SCOPE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    'tc2_cuda_in_tri_attn_scope', default=False
)
_PAIR_BOUNDARY_TAG_CTX: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    'tc2_cuda_pair_boundary_tag', default=None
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


def default_remat_mode(compute_capability: Optional[Tuple[int, int]] = None) -> str:
  cc = compute_capability or _accel_cuda.cuda_compute_capability()
  return 'auto' if cc == (9, 0) else 'full'


def read_remat_mode_env() -> Tuple[str, Optional[str]]:
  """Read canonical ``BC2_CUDA_REMAT_MODE`` or legacy alias ``BC2_CUDA_REMAT_POLICY``.

  Returns ``(raw_value, source_env_name)``. When both env vars are set and resolve
  to different canonical modes, emits a ``RuntimeWarning`` and prefers the canonical
  ``BC2_CUDA_REMAT_MODE``.
  """
  primary = os.environ.get(ENV_REMAT_MODE, '').strip()
  alias = os.environ.get(ENV_REMAT_POLICY_ALIAS, '').strip()
  if primary:
    if alias:
      p_canon = _MODE_ALIASES.get(primary.lower(), primary.lower())
      a_canon = _MODE_ALIASES.get(alias.lower(), alias.lower())
      if p_canon != a_canon:
        warnings.warn(
            f'Conflicting {ENV_REMAT_MODE}={primary!r} and {ENV_REMAT_POLICY_ALIAS}={alias!r}; '
            f'preferring canonical {ENV_REMAT_MODE}.',
            RuntimeWarning,
        )
    return primary, ENV_REMAT_MODE
  if alias:
    return alias, ENV_REMAT_POLICY_ALIAS
  return '', None


def resolve_prevent_cse(
    *,
    global_config: Any = None,
    prevent_cse_override: Optional[bool] = None,
) -> bool:
  """Resolve ``prevent_cse`` flag for ``hk.remat`` (off on CUDA, on elsewhere)."""
  if prevent_cse_override is not None:
    return bool(prevent_cse_override)
  gc_val = _gc_get(global_config, 'cuda_remat_prevent_cse', None)
  if gc_val is not None:
    return bool(gc_val)
  raw = os.environ.get(ENV_REMAT_PREVENT_CSE, '').strip().lower()
  if not raw:
    return not _accel_cuda.is_cuda_backend()
  if raw in _TRUE_ENV_VALUES:
    return True
  if raw in _FALSE_ENV_VALUES:
    return False
  warnings.warn(
      f'Invalid boolean {ENV_REMAT_PREVENT_CSE}={raw!r}; defaulting to True.',
      RuntimeWarning,
  )
  return True


def resolve_vram_safe(
    *,
    global_config: Any = None,
    vram_safe_override: Optional[bool] = None,
) -> bool:
  """Resolve VRAM-safe auto-gating toggle (default ``True`` to prevent OOMs)."""
  if vram_safe_override is not None:
    return bool(vram_safe_override)
  gc_val = _gc_get(global_config, 'cuda_remat_vram_safe', None)
  if gc_val is not None:
    return bool(gc_val)
  raw = os.environ.get(ENV_REMAT_VRAM_SAFE, '').strip().lower()
  if not raw:
    return True
  if raw in _TRUE_ENV_VALUES:
    return True
  if raw in _FALSE_ENV_VALUES:
    return False
  warnings.warn(
      f'Invalid boolean {ENV_REMAT_VRAM_SAFE}={raw!r}; defaulting to True.',
      RuntimeWarning,
  )
  return True


def parse_tail_blocks_env() -> Optional[int]:
  """Parse non-negative ``BC2_CUDA_REMAT_TAIL_BLOCKS`` integer override if set."""
  raw = os.environ.get(ENV_REMAT_TAIL_BLOCKS, '').strip()
  if not raw:
    return None
  try:
    return max(0, int(raw))
  except ValueError:
    warnings.warn(
        f'Invalid integer {ENV_REMAT_TAIL_BLOCKS}={raw!r}; ignoring override.',
        RuntimeWarning,
    )
    return None


def auto_select_remat_mode(
    *,
    n_res: Optional[int] = None,
    vram_gib: Optional[float] = None,
    count: int = 48,
    compute_capability: Optional[Tuple[int, int]] = None,
    table: tuple[CudaAsyncCalibrationRule, ...] = CUDA_ASYNC_CALIBRATION_TABLE,
) -> Tuple[str, Optional[int]]:
  """Select a candidate mode. The caller applies the checkpoint headroom gate."""
  if n_res is None or int(n_res) <= 0:
    return 'full', 0
  gib = _accel_cuda.effective_cuda_vram_gib() if vram_gib is None else float(vram_gib)
  if gib <= 0.0:
    return 'full', 0
  n = int(n_res)
  if not table:
    if default_remat_mode(compute_capability) == 'auto':
      if 321 <= n <= 599:
        return 'layer_stride2', 0
    return 'full', 0

  matches = [
      rule for rule in table
      if gib >= rule.min_vram_gib
      and (rule.max_vram_gib is None or gib < rule.max_vram_gib)
      and n <= rule.max_n_res
  ]
  if not matches:
    return 'full', 0

  best = max(matches, key=lambda r: (r.min_vram_gib, -r.max_n_res))
  mode = canonicalize_remat_mode(best.mode, default='full')
  if mode == 'auto':
    return 'full', 0
  if best.tail_blocks is None:
    return mode, None
  return mode, max(0, min(int(count), int(best.tail_blocks)))


def _parse_tail_blocks_override(
    count: Optional[int],
    tail_blocks_override: Optional[int] = None,
    global_config: Any = None,
) -> Optional[int]:
  if count is None:
    total_blocks = None
  else:
    total_blocks = int(count)
    if total_blocks <= 0:
      return 0

  def _clamp(val: int) -> int:
    if total_blocks is None:
      return max(0, val)
    return max(0, min(total_blocks, val))

  if tail_blocks_override is not None:
    return _clamp(int(tail_blocks_override))
  gc_val = _gc_get(global_config, 'cuda_remat_tail_blocks', None)
  if gc_val is not None:
    return _clamp(int(gc_val))
  env_val = parse_tail_blocks_env()
  if env_val is not None:
    return _clamp(env_val)
  return None


def _round_up(val: int, align: int) -> int:
  return ((int(val) + align - 1) // align) * align


def checkpoint_budget_gib(vram_gib: Optional[float] = None) -> float:
  """Return conservative GiB budget for saved selective-remat residuals.

  Calibrated against ``_accel_cuda.effective_cuda_vram_gib()``, which already
  applies the worker fraction (typically ``0.75 * total``: ``~23.9 GiB`` on a
  32 GiB RTX 5090, ``~60.0 GiB`` on an 80 GiB H100, ``~72.0 GiB`` on a 96 GiB
  RTX PRO 6000). Reserves ``3.5 GiB + 15%`` of that worker budget for weights,
  cuBLAS/FFI workspaces, and single-layer backward replay tape.
  """
  gib = _accel_cuda.effective_cuda_vram_gib() if vram_gib is None else float(vram_gib)
  if gib <= 0.0:
    return 0.0
  # 32 GiB RTX 5090 (eff=23.9) -> ~16.8 GiB; 80 GiB H100 (eff=60.0) -> ~47.5 GiB;
  # 96 GiB PRO 6000 (eff=72.0) -> ~57.7 GiB.
  return max(0.0, 0.85 * gib - 3.5)


def estimate_selective_ckpt_gib(
    mode: str,
    n_res: Optional[int],
    count: int = 48,
    *,
    saved_blocks: Optional[int] = None,
    compute_capability: Optional[Tuple[int, int]] = None,
    foldjet_trimul_active: Optional[bool] = None,
    foldjet_triattn_active: Optional[bool] = None,
) -> float:
  """Estimate saved residual VRAM (GiB) across the Evoformer stack for ``mode``."""
  if n_res is None or int(n_res) <= 0 or int(count) <= 0:
    return 0.0
  canon = canonicalize_remat_mode(mode, default='full')
  if canon in ('full', 'nested_submod', 'auto'):
    return 0.0

  n = int(n_res)
  cc = tuple(compute_capability) if compute_capability is not None else _accel_cuda.cuda_compute_capability()
  is_sm90 = (cc == (9, 0))
  tm_on = _accel_cuda.foldjet_trimul_enabled() if foldjet_trimul_active is None else bool(foldjet_trimul_active)
  ta_on = _accel_cuda.foldjet_triattn_enabled() if foldjet_triattn_active is None else bool(foldjet_triattn_active)

  if saved_blocks is not None:
    eff_blocks = max(0, min(int(count), int(saved_blocks)))
  elif canon in ('foldjet_stride2', 'foldjet_triattn_stride2', 'layer_stride2'):
    eff_blocks = (int(count) + 1) // 2
  else:
    eff_blocks = int(count)

  if eff_blocks <= 0:
    return 0.0

  # Pad lengths match foldjet_ops.py alignment rules.
  l_ta = _round_up(n, 128)
  l_tm = _round_up(n, 64 if is_sm90 else 16)
  pair_b = 256.0 * n * n  # [N, N, 128] bf16

  # Exact live saved outputs (out + backward residuals, excluding unused scratch):
  #   SM80/SM120 TriAttn: out(256) + y(1040) + bias(8) + o(256) + lse(16) + stats(8) = 1584 * L_ta^2
  #   SM90 TriAttn:       out(256) + q(256) + k(256) + v(256) + g(256) + sbias(8) + o(256) + lse(16) = 1560 * L_ta^2
  #   SM80/SM120 TriMul:  out(256) + planes(512) + x(256) + st_in(8) + st_out(8) + ps(256) + gs(256) = 1552 * L_tm^2
  #   SM90 TriMul:        out(256) + planes(512) + tri(256) + xn(256) = 1280 * L_tm^2
  ta_call_b = (1560.0 if is_sm90 else 1584.0) * l_ta * l_ta if ta_on else 0.0
  tm_call_b = (1280.0 if is_sm90 else 1552.0) * l_tm * l_tm if tm_on else 0.0

  per_block_b = 0.0
  if canon in ('foldjet_triattn', 'foldjet_triattn_stride2'):
    per_block_b = 2.0 * ta_call_b
  elif canon == 'foldjet_trimul':
    per_block_b = 2.0 * tm_call_b
  elif canon in ('foldjet_all', 'foldjet_stride2'):
    per_block_b = 2.0 * (ta_call_b + tm_call_b)
  elif canon == 'foldjet_all_pair':
    per_block_b = 2.0 * (ta_call_b + tm_call_b) + pair_b
  elif canon == 'save_pair_only':
    per_block_b = 5.0 * pair_b
  elif canon == 'save_cueq_attn':
    per_block_b = 2.0 * 272.0 * n * n  # O + LSE approx
  elif canon == 'layer_stride2':
    # Conservative un-rematted layer activation estimate (~24x pair tensor plus MSA).
    per_block_b = 24.0 * pair_b
  elif canon == 'split':
    # Un-rematted split blocks retain full dropout/template/pair activations
    # (~30.3 GiB measured at 248 aa on H100 VHH before async-step overlap).
    per_block_b = 48.0 * pair_b
  elif canon == 'submod':
    per_block_b = 10.0 * pair_b

  return (eff_blocks * per_block_b) / float(1024 ** 3)


def apply_vram_safe_gate(
    mode: str,
    n_res: Optional[int],
    count: int = 48,
    *,
    vram_gib: Optional[float] = None,
    tail_blocks_override: Optional[int] = None,
    vram_safe: bool = True,
    compute_capability: Optional[Tuple[int, int]] = None,
    foldjet_trimul_active: Optional[bool] = None,
    foldjet_triattn_active: Optional[bool] = None,
    warn_on_downgrade: bool = False,
) -> Tuple[str, bool, float, float]:
  """Downgrade VRAM-gated selective modes if estimated checkpoints exceed budget.

  Returns ``(effective_mode, downgraded, est_gib, budget_gib)``.
  """
  budget = checkpoint_budget_gib(vram_gib)
  if mode not in _VRAM_GATED_MODES:
    return mode, False, 0.0, budget
  if vram_safe and budget <= 0.0:
    if warn_on_downgrade:
      warnings.warn(f'No checkpoint budget for {mode!r}; using full remat.', RuntimeWarning)
    return 'full', True, 0.0, budget
  if n_res is None or int(n_res) <= 0:
    return mode, False, 0.0, budget

  est = estimate_selective_ckpt_gib(
      mode,
      n_res,
      count,
      saved_blocks=tail_blocks_override if mode in _TAIL_SELECTIVE_MODES or mode == 'split' else None,
      compute_capability=compute_capability,
      foldjet_trimul_active=foldjet_trimul_active,
      foldjet_triattn_active=foldjet_triattn_active,
  )
  if not vram_safe or est <= budget:
    return mode, False, est, budget

  for cand in _VRAM_FALLBACK_CHAIN.get(mode, ('full',)):
    if cand == 'full':
      if warn_on_downgrade:
        warnings.warn(
            f'Remat mode {mode!r} at n_res={n_res} est={est:.2f} GiB exceeds '
            f'VRAM budget={budget:.2f} GiB; downgrading to {cand!r}.',
            RuntimeWarning,
        )
      return 'full', True, 0.0, budget
    cand_est = estimate_selective_ckpt_gib(
        cand,
        n_res,
        count,
        saved_blocks=tail_blocks_override if cand in _TAIL_SELECTIVE_MODES else None,
        compute_capability=compute_capability,
        foldjet_trimul_active=foldjet_trimul_active,
        foldjet_triattn_active=foldjet_triattn_active,
    )
    if cand_est <= budget:
      if warn_on_downgrade:
        warnings.warn(
            f'Remat mode {mode!r} at n_res={n_res} est={est:.2f} GiB exceeds '
            f'VRAM budget={budget:.2f} GiB; downgrading to {cand!r} ({cand_est:.2f} GiB).',
            RuntimeWarning,
        )
      return cand, True, cand_est, budget
  return 'full', True, 0.0, budget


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
    tail_blocks_override: Optional[int] = None,
    vram_safe_override: Optional[bool] = None,
    compute_capability: Optional[Tuple[int, int]] = None,
    foldjet_trimul_active: Optional[bool] = None,
    foldjet_triattn_active: Optional[bool] = None,
    table: tuple[CudaAsyncCalibrationRule, ...] = CUDA_ASYNC_CALIBRATION_TABLE,
) -> str:
  """Resolve effective Evoformer remat mode with safety & VRAM gates."""
  mode, _, _, _, _, _ = _resolve_mode_full(
      use_remat=use_remat,
      fast_kernels=fast_kernels,
      validation_mode=validation_mode,
      global_config=global_config,
      mode_override=mode_override,
      tail_blocks_override=tail_blocks_override,
      vram_safe_override=vram_safe_override,
      n_res=n_res,
      vram_gib=vram_gib,
      count=count,
      compute_capability=compute_capability,
      foldjet_trimul_active=foldjet_trimul_active,
      foldjet_triattn_active=foldjet_triattn_active,
      table=table,
      warn_on_downgrade=False,
  )
  return mode


def recommended_tail_blocks(
    n_res: int,
    count: int,
    *,
    mode: str = 'save_cueq_attn',
    vram_gib: Optional[float] = None,
    tail_blocks_override: Optional[int] = None,
    global_config: Any = None,
    table: tuple[CudaAsyncCalibrationRule, ...] = CUDA_ASYNC_CALIBRATION_TABLE,
) -> int:
  """Select trailing Evoformer block count ``M`` in ``[0, count]`` for split/tail policies."""
  total_blocks = int(count)
  if total_blocks <= 0:
    return 0

  canon = canonicalize_remat_mode(mode, default='full')
  if canon == 'none':
    return total_blocks
  if canon in ('full', 'nested_submod', 'foldjet_stride2', 'foldjet_triattn_stride2', 'layer_stride2'):
    return 0

  explicit = _parse_tail_blocks_override(total_blocks, tail_blocks_override, global_config=global_config)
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
    return total_blocks if resolved_mode in _TAIL_SELECTIVE_MODES else 0

  if canon in _TAIL_SELECTIVE_MODES:
    return total_blocks
  if canon == 'split' and not table:
    return min(total_blocks, 48)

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


def _ffi_target_name(prim, params: dict[str, Any]) -> str:
  pname_l = str(getattr(prim, 'name', '') or '').lower()
  if pname_l in ('ffi_call', 'custom_call', 'xla_custom_call'):
    return str(
        params.get('target_name')
        or params.get('call_target_name')
        or params.get('name')
        or ''
    ).strip().lower()
  return ''


def cuda_save_cueq_attn_policy(prim, *avals, **params) -> bool:
  """JAX 0.11.2 remat policy saving cuEq triangle attention fwd outputs (``O + LSE``)."""
  del avals
  pname = str(getattr(prim, 'name', '') or '')
  pname_l = pname.lower()
  if _is_cueq_tri_attn_fwd_name(pname_l):
    return True
  target = _ffi_target_name(prim, params)
  if target and _is_cueq_tri_attn_fwd_name(target):
    return True
  if pname_l == 'pallas_call' and _is_cueq_tri_attn_fwd_name(params.get('name', '')):
    return True
  if pname == 'name' and params.get('name', '') == CUDA_TRI_ATTN_CHECKPOINT_NAME:
    return True
  return False


cuda_save_cueq_attn_policy.__name__ = 'cuda_save_cueq_attn_policy'


def cuda_save_foldjet_triattn_policy(prim, *avals, **params) -> bool:
  """Save FoldJet ``tc2_fj_triattn_fwd`` FFI outputs/residuals (prevents TriAttn replay)."""
  del avals
  pname = str(getattr(prim, 'name', '') or '')
  if pname in FOLDJET_TRIATTN_FWD_TARGETS:
    return True
  if _ffi_target_name(prim, params) in FOLDJET_TRIATTN_FWD_TARGETS:
    return True
  if pname == 'name' and params.get('name', '') == CUDA_FOLDJET_TRIATTN_CHECKPOINT_NAME:
    return True
  return False


cuda_save_foldjet_triattn_policy.__name__ = 'cuda_save_foldjet_triattn_policy'


def cuda_save_foldjet_trimul_policy(prim, *avals, **params) -> bool:
  """Save FoldJet ``tc2_fj_trimul_fwd`` FFI outputs/residuals (prevents TriMul replay)."""
  del avals
  pname = str(getattr(prim, 'name', '') or '')
  if pname in FOLDJET_TRIMUL_FWD_TARGETS:
    return True
  if _ffi_target_name(prim, params) in FOLDJET_TRIMUL_FWD_TARGETS:
    return True
  if pname == 'name' and params.get('name', '') == CUDA_FOLDJET_TRIMUL_CHECKPOINT_NAME:
    return True
  return False


cuda_save_foldjet_trimul_policy.__name__ = 'cuda_save_foldjet_trimul_policy'


def cuda_save_foldjet_all_policy(prim, *avals, **params) -> bool:
  """Save both FoldJet ``TriAttn_fwd`` and ``TriMul_fwd`` FFI outputs/residuals."""
  return (
      cuda_save_foldjet_triattn_policy(prim, *avals, **params)
      or cuda_save_foldjet_trimul_policy(prim, *avals, **params)
  )


cuda_save_foldjet_all_policy.__name__ = 'cuda_save_foldjet_all_policy'


def cuda_save_foldjet_all_pair_policy(prim, *avals, **params) -> bool:
  """Save FoldJet ``TriAttn_fwd`` + ``TriMul_fwd`` FFI outputs plus ``pair_boundary`` entry."""
  if cuda_save_foldjet_all_policy(prim, *avals, **params):
    return True
  pname = str(getattr(prim, 'name', '') or '')
  return pname == 'name' and params.get('name', '') == CUDA_PAIR_BOUNDARY_CHECKPOINT_NAME


cuda_save_foldjet_all_pair_policy.__name__ = 'cuda_save_foldjet_all_pair_policy'


def cuda_save_pair_only_policy(prim, *avals, **params) -> bool:
  """Save only ``[N, N, 128]`` pair boundary tensors between pair sub-blocks."""
  del avals
  pname = str(getattr(prim, 'name', '') or '')
  return pname == 'name' and params.get('name', '') == CUDA_PAIR_BOUNDARY_CHECKPOINT_NAME


cuda_save_pair_only_policy.__name__ = 'cuda_save_pair_only_policy'


_MODE_POLICY_MAP: dict[str, Callable[..., bool]] = {
    'save_cueq_attn': cuda_save_cueq_attn_policy,
    'foldjet_triattn': cuda_save_foldjet_triattn_policy,
    'foldjet_trimul': cuda_save_foldjet_trimul_policy,
    'foldjet_all': cuda_save_foldjet_all_policy,
    'foldjet_all_pair': cuda_save_foldjet_all_pair_policy,
    'save_pair_only': cuda_save_pair_only_policy,
}


def split_active() -> bool:
  """Use the admitted stack policy, including OOM retries and VRAM downgrades."""
  active = _SPLIT_CTX.get()
  return active if active is not None else read_remat_mode_env()[0].lower() == 'split'


@contextlib.contextmanager
def inner_remat_context(mode: str, *, prevent_cse: Optional[bool] = None, split: bool = False):
  """Scoped override informing ``EvoformerIteration`` of inner remat mode & ``prevent_cse``."""
  norm = str(mode or 'none').strip().lower()
  if norm not in ('none', 'submod', 'nested_submod'):
    norm = 'none'
  t_split = _SPLIT_CTX.set(split)
  t_mode = _INNER_REMAT_CTX.set(norm)
  t_cse = _INNER_PREVENT_CSE_CTX.set(None if prevent_cse is None else bool(prevent_cse))
  try:
    yield
  finally:
    _INNER_PREVENT_CSE_CTX.reset(t_cse)
    _INNER_REMAT_CTX.reset(t_mode)
    _SPLIT_CTX.reset(t_split)


@contextlib.contextmanager
def tri_attn_tag_context(enabled: bool):
  """Scoped toggle enabling ``cuda_tri_attn_out`` fallback checkpoint tagging."""
  token = _TRI_ATTN_TAG_CTX.set(bool(enabled))
  try:
    yield
  finally:
    _TRI_ATTN_TAG_CTX.reset(token)


@contextlib.contextmanager
def pair_boundary_tag_context(scope: str):
  """Scoped toggle controlling pair-boundary ``checkpoint_name`` tagging ('none'/'entry'/'all')."""
  norm = str(scope or 'none').strip().lower()
  if norm not in ('none', 'entry', 'all'):
    norm = 'none'
  token = _PAIR_BOUNDARY_TAG_CTX.set(norm)
  try:
    yield
  finally:
    _PAIR_BOUNDARY_TAG_CTX.reset(token)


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


def active_inner_prevent_cse(global_config: Any = None) -> bool:
  """Return effective ``prevent_cse`` flag for inner submodule ``hk.remat`` calls."""
  override = _INNER_PREVENT_CSE_CTX.get()
  if override is not None:
    return bool(override)
  return resolve_prevent_cse(global_config=global_config)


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


def should_tag_pair_boundary(global_config: Any = None, stage: str = 'pre_tm_out') -> bool:
  """Return True if ``pair_act`` at ``stage`` should be tagged for selective remat."""
  if global_config is not None:
    if not bool(_gc_get(global_config, 'use_remat', False)):
      return False
    if bool(_gc_get(global_config, 'validation_mode', False)):
      return False
  override = _PAIR_BOUNDARY_TAG_CTX.get()
  if override is None:
    if global_config is None:
      return False
    mode = resolve_remat_mode(
        use_remat=bool(_gc_get(global_config, 'use_remat', False)),
        fast_kernels=bool(_gc_get(global_config, 'fast_kernels', True)),
        validation_mode=bool(_gc_get(global_config, 'validation_mode', False)),
        global_config=global_config,
    )
    if mode == 'save_pair_only':
      override = 'all'
    elif mode == 'foldjet_all_pair':
      override = 'entry'
    else:
      override = 'none'
  if override == 'all':
    return stage in _PAIR_ALL_STAGES
  if override == 'entry':
    return stage in _PAIR_ENTRY_STAGES
  return False


def maybe_tag_pair_boundary(pair_act: jnp.ndarray, global_config: Any, stage: str) -> jnp.ndarray:
  """Zero-overhead helper wrapping ``pair_act`` in ``checkpoint_name`` when active."""
  if not should_tag_pair_boundary(global_config, stage):
    return pair_act
  from jax.ad_checkpoint import checkpoint_name

  return checkpoint_name(pair_act, CUDA_PAIR_BOUNDARY_CHECKPOINT_NAME)


def is_submod_remat_active(global_config: Any = None) -> bool:
  return active_inner_remat_mode(global_config) == 'submod'


def is_nested_submod_remat_active(global_config: Any = None) -> bool:
  return active_inner_remat_mode(global_config) == 'nested_submod'


def _resolve_mode_full(
    *,
    use_remat: bool,
    fast_kernels: bool,
    validation_mode: bool,
    global_config: Any,
    mode_override: Optional[str],
    tail_blocks_override: Optional[int],
    vram_safe_override: Optional[bool],
    n_res: Optional[int],
    vram_gib: Optional[float],
    count: int,
    compute_capability: Optional[Tuple[int, int]] = None,
    foldjet_trimul_active: Optional[bool] = None,
    foldjet_triattn_active: Optional[bool] = None,
    table: tuple[CudaAsyncCalibrationRule, ...] = CUDA_ASYNC_CALIBRATION_TABLE,
    warn_on_downgrade: bool = False,
) -> Tuple[str, Optional[int], str, bool, float, float]:
  """Resolve ``(effective_mode, tail_override, requested_mode, downgraded, est_gib, budget_gib)``."""
  budget = checkpoint_budget_gib(vram_gib)
  if not use_remat:
    return 'none', tail_blocks_override, 'none', False, 0.0, budget
  if validation_mode:
    return 'full', tail_blocks_override, 'full', False, 0.0, budget
  if not fast_kernels or not accel.fast_kernels_enabled():
    return 'full', tail_blocks_override, 'full', False, 0.0, budget

  if mode_override is not None:
    req_mode = canonicalize_remat_mode(mode_override, default='full')
  else:
    if not _accel_cuda.is_cuda_backend():
      return 'full', tail_blocks_override, 'full', False, 0.0, budget
    raw = _gc_get(global_config, 'cuda_remat_mode', None)
    if raw is None or not str(raw).strip():
      raw, _ = read_remat_mode_env()
    req_mode = canonicalize_remat_mode(raw, default=default_remat_mode(compute_capability))

  eff_tail = _parse_tail_blocks_override(count, tail_blocks_override, global_config=global_config)
  mode = req_mode
  if mode == 'auto':
    mode, auto_tail = auto_select_remat_mode(
        n_res=n_res,
        vram_gib=vram_gib,
        count=count,
        compute_capability=compute_capability,
        table=table,
    )
    eff_tail = auto_tail if eff_tail is None else eff_tail

  if mode == 'split' and eff_tail is None and n_res is not None:
    eff_tail = recommended_tail_blocks(
        n_res, count, mode=mode, vram_gib=vram_gib, global_config=global_config, table=table)
  eff_vram_safe = resolve_vram_safe(global_config=global_config, vram_safe_override=vram_safe_override)
  eff_mode, downgraded, est_gib, budget_gib = apply_vram_safe_gate(
      mode,
      n_res,
      count,
      vram_gib=vram_gib,
      tail_blocks_override=eff_tail,
      vram_safe=eff_vram_safe,
      compute_capability=compute_capability,
      foldjet_trimul_active=foldjet_trimul_active,
      foldjet_triattn_active=foldjet_triattn_active,
      warn_on_downgrade=warn_on_downgrade,
  )
  # If a tail-selective mode downgraded to a stride2 mode, drop any stale tail override.
  if downgraded and eff_mode in ('foldjet_stride2', 'foldjet_triattn_stride2', 'layer_stride2', 'full'):
    eff_tail = None
  return eff_mode, eff_tail, req_mode, downgraded, est_gib, budget_gib


def describe_remat_policy(
    n_res: Optional[int],
    count: int = 48,
    *,
    use_remat: bool = True,
    fast_kernels: bool = True,
    validation_mode: bool = False,
    global_config: Any = None,
    mode_override: Optional[str] = None,
    tail_blocks_override: Optional[int] = None,
    prevent_cse_override: Optional[bool] = None,
    vram_safe_override: Optional[bool] = None,
    vram_gib: Optional[float] = None,
    compute_capability: Optional[Tuple[int, int]] = None,
    foldjet_trimul_active: Optional[bool] = None,
    foldjet_triattn_active: Optional[bool] = None,
    table: tuple[CudaAsyncCalibrationRule, ...] = CUDA_ASYNC_CALIBRATION_TABLE,
) -> dict[str, Any]:
  """Return a structured summary of the resolved CUDA Evoformer remat policy."""
  raw_env, env_src = read_remat_mode_env()
  gc_mode = _gc_get(global_config, 'cuda_remat_mode', None)
  if mode_override is not None:
    src = 'override'
  elif gc_mode is not None and str(gc_mode).strip():
    src = 'global_config'
  elif env_src is not None:
    src = env_src
  else:
    src = 'default'

  mode, eff_tail_override, req_mode, downgraded, est_gib, budget_gib = _resolve_mode_full(
      use_remat=use_remat,
      fast_kernels=fast_kernels,
      validation_mode=validation_mode,
      global_config=global_config,
      mode_override=mode_override,
      tail_blocks_override=tail_blocks_override,
      vram_safe_override=vram_safe_override,
      n_res=n_res,
      vram_gib=vram_gib,
      count=count,
      compute_capability=compute_capability,
      foldjet_trimul_active=foldjet_trimul_active,
      foldjet_triattn_active=foldjet_triattn_active,
      table=table,
      warn_on_downgrade=False,
  )
  prevent_cse = resolve_prevent_cse(
      global_config=global_config,
      prevent_cse_override=prevent_cse_override,
  )
  vram_safe = resolve_vram_safe(
      global_config=global_config,
      vram_safe_override=vram_safe_override,
  )

  if mode == 'none':
    tail_blocks = int(count)
    rematted_blocks = 0
  elif mode in ('full', 'nested_submod'):
    tail_blocks = 0
    rematted_blocks = int(count)
  elif mode in ('foldjet_stride2', 'foldjet_triattn_stride2', 'layer_stride2'):
    tail_blocks = (int(count) + 1) // 2
    rematted_blocks = int(count) - tail_blocks if mode == 'layer_stride2' else int(count)
  else:
    tail_blocks = recommended_tail_blocks(
        int(n_res) if n_res is not None else 0,
        count,
        mode=mode,
        vram_gib=vram_gib,
        tail_blocks_override=eff_tail_override,
        global_config=global_config,
        table=table,
    )
    rematted_blocks = max(0, int(count) - tail_blocks)

  return {
      'mode': mode,
      'requested_mode': req_mode,
      'effective_mode': mode,
      'vram_safe': bool(vram_safe),
      'vram_downgraded': bool(downgraded),
      'estimated_ckpt_gib': round(est_gib, 3),
      'ckpt_budget_gib': round(budget_gib, 3),
      'count': int(count),
      'rematted_blocks': rematted_blocks,
      'tail_blocks': tail_blocks,
      'tail_blocks_override': eff_tail_override,
      'prevent_cse': bool(prevent_cse),
      'env_source': src,
      'raw_mode_env': raw_env or None,
      'submod_remat': (mode == 'submod' and tail_blocks > 0),
      'nested_submod_remat': (mode == 'nested_submod'),
      'save_cueq_attn': (mode == 'save_cueq_attn' and tail_blocks > 0),
      'save_foldjet': mode in (
          'foldjet_triattn',
          'foldjet_trimul',
          'foldjet_all',
          'foldjet_all_pair',
          'foldjet_stride2',
          'foldjet_triattn_stride2',
      ),
      'stride2': mode in ('foldjet_stride2', 'foldjet_triattn_stride2', 'layer_stride2'),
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
    use_rng: bool = True,
    mode_override: Optional[str] = None,
    tail_blocks_override: Optional[int] = None,
    prevent_cse_override: Optional[bool] = None,
    vram_safe_override: Optional[bool] = None,
    vram_gib: Optional[float] = None,
    table: tuple[CudaAsyncCalibrationRule, ...] = CUDA_ASYNC_CALIBRATION_TABLE,
) -> Tuple[jnp.ndarray, jnp.ndarray, Any]:
  """Execute the Evoformer trunk stack with the active CUDA rematerialization policy."""
  eff_use_remat = bool(_gc_get(global_config, 'use_remat', False)) if use_remat is None else bool(use_remat)
  eff_fast_kernels = bool(_gc_get(global_config, 'fast_kernels', True)) if fast_kernels is None else bool(fast_kernels)
  eff_validation = bool(_gc_get(global_config, 'validation_mode', False)) if validation_mode is None else bool(validation_mode)
  eff_prevent_cse = resolve_prevent_cse(
      global_config=global_config,
      prevent_cse_override=prevent_cse_override,
  )

  n_res = int(pair_act.shape[0])
  mode, eff_tail_override, _, _, _, _ = _resolve_mode_full(
      use_remat=eff_use_remat,
      fast_kernels=eff_fast_kernels,
      validation_mode=eff_validation,
      global_config=global_config,
      mode_override=mode_override,
      tail_blocks_override=tail_blocks_override,
      vram_safe_override=vram_safe_override,
      n_res=n_res,
      vram_gib=vram_gib,
      count=count,
      table=table,
      warn_on_downgrade=True,
  )

  remat_wrap = functools.partial(hk.remat, prevent_cse=eff_prevent_cse)
  evoformer_input = {'msa': msa_act, 'pair': pair_act}

  if mode == 'none':
    with inner_remat_context('none', prevent_cse=eff_prevent_cse), tri_attn_tag_context(False), pair_boundary_tag_context('none'):
      stack = layer_stack.layer_stack(count, unroll=unroll, name=name, use_rng=use_rng)(evoformer_iteration_fn)
      evoformer_output, safe_key = stack((evoformer_input, safe_key))
  elif mode == 'full':
    with inner_remat_context('none', prevent_cse=eff_prevent_cse), tri_attn_tag_context(False), pair_boundary_tag_context('none'):
      stack = layer_stack.layer_stack(count, unroll=unroll, name=name, use_rng=use_rng)(remat_wrap(evoformer_iteration_fn))
      evoformer_output, safe_key = stack((evoformer_input, safe_key))
  elif mode == 'nested_submod':
    with inner_remat_context('nested_submod', prevent_cse=eff_prevent_cse), tri_attn_tag_context(False), pair_boundary_tag_context('none'):
      stack = layer_stack.layer_stack(count, unroll=unroll, name=name, use_rng=use_rng)(remat_wrap(evoformer_iteration_fn))
      evoformer_output, safe_key = stack((evoformer_input, safe_key))
  elif mode in ('foldjet_stride2', 'foldjet_triattn_stride2', 'layer_stride2'):
    if mode == 'foldjet_stride2':
      even_wrap = functools.partial(
          hk.remat, policy=cuda_save_foldjet_all_policy, prevent_cse=eff_prevent_cse
      )
      odd_wrap = remat_wrap
    elif mode == 'foldjet_triattn_stride2':
      even_wrap = functools.partial(
          hk.remat, policy=cuda_save_foldjet_triattn_policy, prevent_cse=eff_prevent_cse
      )
      odd_wrap = remat_wrap
    else:
      even_wrap = None
      odd_wrap = remat_wrap

    @contextlib.contextmanager
    def _stride_ctx():
      with inner_remat_context('none', prevent_cse=eff_prevent_cse), tri_attn_tag_context(False), pair_boundary_tag_context('none'):
        yield

    stack = layer_stack.alternating_layer_stack(
        count,
        unroll=unroll,
        even_wrapper=even_wrap,
        odd_wrapper=odd_wrap,
        even_context=_stride_ctx,
        odd_context=_stride_ctx,
        name=name,
        use_rng=use_rng,
    )(evoformer_iteration_fn)
    evoformer_output, safe_key = stack((evoformer_input, safe_key))
  elif mode in _MODE_POLICY_MAP:
    policy_fn = _MODE_POLICY_MAP[mode]
    m_tail = recommended_tail_blocks(
        n_res,
        count,
        mode=mode,
        vram_gib=vram_gib,
        tail_blocks_override=eff_tail_override,
        global_config=global_config,
        table=table,
    )
    tail_remat = functools.partial(hk.remat, policy=policy_fn, prevent_cse=eff_prevent_cse)
    use_tri_tag = (mode == 'save_cueq_attn')
    pair_scope = (
        'entry' if mode == 'foldjet_all_pair' else
        'all' if mode == 'save_pair_only' else
        'none'
    )
    if m_tail <= 0:
      with inner_remat_context('none', prevent_cse=eff_prevent_cse), tri_attn_tag_context(False), pair_boundary_tag_context('none'):
        stack = layer_stack.layer_stack(count, unroll=unroll, name=name, use_rng=use_rng)(
            remat_wrap(evoformer_iteration_fn)
        )
        evoformer_output, safe_key = stack((evoformer_input, safe_key))
    elif m_tail >= count:
      with inner_remat_context('none', prevent_cse=eff_prevent_cse), tri_attn_tag_context(use_tri_tag), pair_boundary_tag_context(pair_scope):
        stack = layer_stack.layer_stack(count, unroll=unroll, name=name, use_rng=use_rng)(
            tail_remat(evoformer_iteration_fn)
        )
        evoformer_output, safe_key = stack((evoformer_input, safe_key))
    else:
      @contextlib.contextmanager
      def _head_ctx():
        with inner_remat_context('none', prevent_cse=eff_prevent_cse), tri_attn_tag_context(False), pair_boundary_tag_context('none'):
          yield

      @contextlib.contextmanager
      def _tail_ctx():
        with inner_remat_context('none', prevent_cse=eff_prevent_cse), tri_attn_tag_context(use_tri_tag), pair_boundary_tag_context(pair_scope):
          yield

      stack = layer_stack.split_layer_stack(
          count,
          tail_count=m_tail,
          unroll=unroll,
          head_wrapper=remat_wrap,
          tail_wrapper=tail_remat,
          head_context=_head_ctx,
          tail_context=_tail_ctx,
          name=name,
          use_rng=use_rng,
      )(evoformer_iteration_fn)
      evoformer_output, safe_key = stack((evoformer_input, safe_key))
  elif mode == 'submod':
    m_tail = recommended_tail_blocks(
        n_res,
        count,
        mode='submod',
        vram_gib=vram_gib,
        tail_blocks_override=eff_tail_override,
        global_config=global_config,
        table=table,
    )
    if m_tail <= 0:
      with inner_remat_context('none', prevent_cse=eff_prevent_cse), tri_attn_tag_context(False), pair_boundary_tag_context('none'):
        stack = layer_stack.layer_stack(count, unroll=unroll, name=name, use_rng=use_rng)(
            remat_wrap(evoformer_iteration_fn)
        )
        evoformer_output, safe_key = stack((evoformer_input, safe_key))
    elif m_tail >= count:
      with inner_remat_context('submod', prevent_cse=eff_prevent_cse), tri_attn_tag_context(False), pair_boundary_tag_context('none'):
        stack = layer_stack.layer_stack(count, unroll=unroll, name=name, use_rng=use_rng)(evoformer_iteration_fn)
        evoformer_output, safe_key = stack((evoformer_input, safe_key))
    else:
      @contextlib.contextmanager
      def _head_ctx():
        with inner_remat_context('none', prevent_cse=eff_prevent_cse), tri_attn_tag_context(False), pair_boundary_tag_context('none'):
          yield

      @contextlib.contextmanager
      def _tail_ctx():
        with inner_remat_context('submod', prevent_cse=eff_prevent_cse), tri_attn_tag_context(False), pair_boundary_tag_context('none'):
          yield

      stack = layer_stack.split_layer_stack(
          count,
          tail_count=m_tail,
          unroll=unroll,
          head_wrapper=remat_wrap,
          tail_wrapper=None,
          head_context=_head_ctx,
          tail_context=_tail_ctx,
          name=name,
          use_rng=use_rng,
      )(evoformer_iteration_fn)
      evoformer_output, safe_key = stack((evoformer_input, safe_key))
  elif mode == 'split':
    m_tail = recommended_tail_blocks(
        n_res,
        count,
        mode='split',
        vram_gib=vram_gib,
        tail_blocks_override=eff_tail_override,
        global_config=global_config,
        table=table,
    )
    with inner_remat_context('none', prevent_cse=eff_prevent_cse, split=m_tail > 0), tri_attn_tag_context(False), pair_boundary_tag_context('none'):
      if m_tail <= 0:
        stack = layer_stack.layer_stack(count, unroll=unroll, name=name, use_rng=use_rng)(
            remat_wrap(evoformer_iteration_fn)
        )
      elif m_tail >= count:
        stack = layer_stack.layer_stack(count, unroll=unroll, name=name, use_rng=use_rng)(evoformer_iteration_fn)
      else:
        stack = layer_stack.split_layer_stack(
            count,
            tail_count=m_tail,
            unroll=unroll,
            head_wrapper=remat_wrap,
            tail_wrapper=None,
            name=name,
            use_rng=use_rng,
        )(evoformer_iteration_fn)
      evoformer_output, safe_key = stack((evoformer_input, safe_key))
  else:
    raise ValueError(f'Unknown CUDA Evoformer remat mode: {mode!r}')

  return evoformer_output['msa'], evoformer_output['pair'], safe_key
