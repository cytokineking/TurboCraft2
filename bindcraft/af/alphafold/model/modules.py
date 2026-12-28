# Copyright 2021 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modifications Copyright (c) 2026 Ariax Bio, LLC.
# SPDX-License-Identifier: Apache-2.0 AND LicenseRef-AriaxBio-SAL-1.1
# Modified for TurboCraft2 (accelerated kernel dispatch hooks, dead extra-MSA
# short-circuit, and cuEquivariance TriangleMultiplication fixes); Ariax Bio, LLC
# modifications are governed by LICENSE; underlying AlphaFold 2 code
# remains governed by the Apache License, Version 2.0 above.

"""Modules and code used in the core part of AlphaFold.

The structure generation code is in 'folding.py'.
"""
from bindcraft._engine import kernel_env
from bindcraft._engine import cuda as cuda_engine
from bindcraft import _gpu_memory
from bindcraft.af import cuda_fallback
from bindcraft._engine import metal as metal_engine
import copy
import functools
import math
import numbers
from bindcraft.af.alphafold.common import residue_constants
from bindcraft.af.alphafold.model import all_atom
from bindcraft.af.alphafold.model import common_modules
from bindcraft.af.alphafold.model import folding
from bindcraft.af.alphafold.model import layer_stack
from bindcraft.af.alphafold.model import lddt
from bindcraft.af.alphafold.model import mapping
from bindcraft.af import accel
from bindcraft.af.alphafold.model import prng
from bindcraft.af.alphafold.model import quat_affine
from bindcraft.af.alphafold.model import remat_policy
from bindcraft.af.alphafold.model import utils
import haiku as hk
import jax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp
import numpy as np

from bindcraft._engine import tpu
from bindcraft.af.alphafold.model.r3 import Rigids, Rots, Vecs

_resolve_tpu_remat_policy = tpu.resolve_tpu_remat_policy
_wrap_tpu_remat = tpu.wrap_tpu_remat
_run_tpu_layer_stack = tpu.run_tpu_layer_stack

METAL_MONOMER_TEMPLATE_HOIST_ENV = 'TC2_METAL_MONOMER_TEMPLATE_HOIST'
MONOMER_TEMPLATE_HOIST_ENV = 'TC2_CUDA_MONOMER_TEMPLATE_HOIST'
MONOMER_SUBBATCH_ELIM_ENV = 'TC2_CUDA_MONOMER_SUBBATCH_ELIM'
_FALSE_ENV_VALUES = frozenset({'0', 'false', 'f', 'no', 'n', 'off'})

MONOMER_STATIC_EMBED_EXACT_SUFFIXES = (
    'template_single_embedding',
    'template_projection',
)
MONOMER_STATIC_EMBED_PREFIXES = (
    'template_embedding',
)

# Conservative unchunked ceilings (residues) for CUDA monomer subbatch elimination.
_CUDA_SUBBATCH_ELIM_MIN_VRAM_GIB = 12.0
_CUDA_OPM_UNCHUNKED_MAX_RES_SMALL = 256
_CUDA_OPM_UNCHUNKED_MAX_RES_LARGE = 512
_CUDA_TMPL_PW_UNCHUNKED_MAX_RES = 512
_CUDA_STOCK_ATTN_MAX_RES_SMALL = 192
_CUDA_STOCK_ATTN_MAX_RES_MID = 256
_CUDA_STOCK_ATTN_MAX_RES_LARGE = 384
# Default AF2 monomer subbatch/chunk sizes; explicitly narrowed values (e.g. 1, 2, 32, 64)
# are treated as OOM-recovery or caller overrides and are never overridden.
_DEFAULT_MONOMER_SUBBATCH_SIZES = frozenset({4, 128, 256})
_DEFAULT_MONOMER_OPM_TMPL_SIZES = frozenset({128, 256})


def monomer_template_hoist_enabled() -> bool:
  """Return True when AF2-Monomer static template hoisting is enabled.

  Default-ON on CUDA; opt out with ``TC2_CUDA_MONOMER_TEMPLATE_HOIST=0``
  (or opt in explicitly on CPU for deterministic testing with ``=1``).
  """
  if metal_engine.is_metal_backend():
    return kernel_env(METAL_MONOMER_TEMPLATE_HOIST_ENV, '1').strip().lower() not in _FALSE_ENV_VALUES
  raw = kernel_env(MONOMER_TEMPLATE_HOIST_ENV, '').strip().lower()
  if raw:
    return raw not in _FALSE_ENV_VALUES
  return cuda_engine.is_cuda_backend()


def static_monomer_relpos_enabled() -> bool:
  return metal_engine.is_metal_backend() and monomer_template_hoist_enabled()


def monomer_subbatch_elim_enabled() -> bool:
  """Return True when CUDA monomer Evoformer/template subbatch elimination is enabled.

  Default-ON on CUDA when ``fast_kernels=True`` and VRAM fits; opt out with
  ``TC2_CUDA_MONOMER_SUBBATCH_ELIM=0``.
  """
  raw = kernel_env(MONOMER_SUBBATCH_ELIM_ENV, '').strip().lower()
  if raw:
    return raw not in _FALSE_ENV_VALUES
  return cuda_engine.is_cuda_backend()


def _cuda_monomer_vram_gib() -> float:
  """Return live/effective CUDA VRAM GiB for subbatch gating (0.0 if unavailable)."""
  try:
    if not cuda_engine.is_cuda_backend():
      return 0.0
    return max(0.0, float(_gpu_memory.effective_cuda_vram_gib()))
  except Exception:
    return 0.0


def _resolve_monomer_subbatch(
    configured_size,
    global_config,
    *,
    kind: str = 'generic',
    n_res: int | None = None,
) -> tuple[object, bool]:
  """Return ``(effective_subbatch_size, low_memory)`` eliminating chunking when safe on CUDA.

  Strictly scoped to AF2-Monomer (never touches multimer models). Preserves stock
  ``mapping.inference_subbatch`` behavior whenever ``multimer_mode=True``,
  ``hk.running_init()``, ``fast_kernels=False``, ``use_remat=True``, explicitly
  narrowed recovery subbatches, non-CUDA (unless explicitly enabled), or when
  VRAM / attention-backend ceilings do not fit comfortably.
  """
  default_low_mem = True if kind == 'opm' else (configured_size is not None)
  if configured_size is None:
    return None, False
  if global_config is None:
    return configured_size, default_low_mem
  # Never alter AF2-Multimer subbatching.
  if bool(global_config.get('multimer_mode', False)):
    return configured_size, default_low_mem
  try:
    if hk.running_init():
      return configured_size, default_low_mem
  except ValueError:
    pass
  if not bool(global_config.get('fast_kernels', True)):
    return configured_size, default_low_mem
  if not accel.fast_kernels_enabled():
    return configured_size, default_low_mem
  if not monomer_subbatch_elim_enabled():
    return configured_size, default_low_mem
  # Never override explicitly narrowed / OOM-recovery subbatch or chunk sizes.
  if isinstance(configured_size, bool) or not isinstance(configured_size, numbers.Integral):
    return configured_size, default_low_mem
  allowed_defaults = (
      _DEFAULT_MONOMER_OPM_TMPL_SIZES
      if kind in ('opm', 'tmpl_pw')
      else _DEFAULT_MONOMER_SUBBATCH_SIZES
  )
  if int(configured_size) not in allowed_defaults:
    return configured_size, default_low_mem
  on_cuda = cuda_engine.is_cuda_backend()
  if not on_cuda:
    # Only bypass on non-CUDA when explicitly forced via env var (e.g. CPU tests).
    raw = kernel_env(MONOMER_SUBBATCH_ELIM_ENV, '').strip().lower()
    if not raw or raw in _FALSE_ENV_VALUES:
      return configured_size, default_low_mem
    return None, False
  if bool(global_config.get('use_remat', False)):
    return configured_size, default_low_mem
  vram_gib = _cuda_monomer_vram_gib()
  if vram_gib < _CUDA_SUBBATCH_ELIM_MIN_VRAM_GIB:
    return configured_size, default_low_mem
  if kind == 'opm':
    max_res = (
        _CUDA_OPM_UNCHUNKED_MAX_RES_LARGE
        if vram_gib >= 48.0
        else _CUDA_OPM_UNCHUNKED_MAX_RES_SMALL
    )
    if n_res is not None and int(n_res) > max_res:
      return configured_size, default_low_mem
    return None, False
  if kind == 'tmpl_pw':
    if n_res is not None and int(n_res) > _CUDA_TMPL_PW_UNCHUNKED_MAX_RES:
      return configured_size, default_low_mem
    return None, False
  attn_backend = str(global_config.get('attention_backend', 'stock') or 'stock').strip().lower()
  use_cueq = bool(global_config.get('use_cueq', False))
  has_flash_attn = (
      attn_backend not in ('stock', 'xla')
      and (
          attn_backend in ('cudnn', 'cueq', 'flash')
          or (attn_backend == 'auto' and (use_cueq or cuda_fallback.cueq_tri_attn_available()))
      )
  )
  if has_flash_attn:
    max_unchunked = cuda_fallback.recommended_cuda_unchunked_max_len(
        effective_vram_gib=vram_gib, is_inference=True)
  else:
    if vram_gib >= 48.0:
      max_unchunked = _CUDA_STOCK_ATTN_MAX_RES_LARGE
    elif vram_gib >= 24.0:
      max_unchunked = _CUDA_STOCK_ATTN_MAX_RES_MID
    else:
      max_unchunked = _CUDA_STOCK_ATTN_MAX_RES_SMALL
  if n_res is not None and int(n_res) > max_unchunked:
    return configured_size, default_low_mem
  return None, False


def _batch_has_nonzero_target_flexibility(batch) -> bool:
  """Return True if ``target_flexibility`` is > 0, non-finite, array > 0, or traced."""
  if 'target_flexibility' not in batch:
    return False
  tf = batch['target_flexibility']
  if tf is None:
    return False
  if isinstance(tf, jax.core.Tracer):
    return True
  if isinstance(tf, (bool, int, float, numbers.Real)):
    val = float(tf)
    return (not math.isfinite(val)) or val > 0.0
  try:
    arr = np.asarray(tf)
    if arr.dtype == np.bool_:
      return bool(np.any(arr))
    return bool(np.any(~np.isfinite(arr)) or np.any(arr > 0.0))
  except Exception:
    return True


def extract_monomer_static_embed_params(
    params,
    param_prefix: str = 'alphafold/alphafold_iteration/evoformer',
) -> dict:
  """Extract AF2-Monomer static embedding parameter sub-dicts normalized to ``evoformer/...``."""
  prefix = f'{param_prefix}/' if param_prefix else ''
  exact_keys = {f'{prefix}{s}' for s in MONOMER_STATIC_EMBED_EXACT_SUFFIXES}
  if static_monomer_relpos_enabled():
    exact_keys.add(f'{prefix}pair_activiations')
  scope_prefixes = tuple(f'{prefix}{p}' for p in MONOMER_STATIC_EMBED_PREFIXES)
  out = {}
  for key, val in params.items():
    if key in exact_keys or any(key == p or key.startswith(f'{p}/') for p in scope_prefixes):
      rel = key[len(prefix):] if prefix else key
      out[f'evoformer/{rel}'] = val
  return out


def _maybe_run_metal_evo_trunk(
    activations,
    masks,
    safe_key,
    *,
    num_blocks: int,
    evo_config,
    global_config,
    use_dropout,
    skip_all_dropout: bool,
    bf16_slab,
    f32_slab,
    pair_only: bool,
    opm_first: bool,
):
  """Run native Metal Evoformer trunk (T0 or EvoTrunkGrad) bypassing hk.remat.

  Returns ``(output_dict, next_safe_key)`` when dispatched, or ``None`` to fall
  back cleanly to stock Haiku ``layer_stack``.
  """
  if hk.running_init() or bf16_slab is None or f32_slab is None:
    return None
  if not (bool(global_config.get('fast_kernels', True)) and accel.fast_kernels_enabled()):
    return None
  if bool(global_config.get('use_cueq', False)):
    return None
  if not metal_engine.metal_native_available():
    return None

  msa_act = activations['msa']
  pair_act = activations['pair']
  if pair_act.ndim != 3 or pair_act.dtype != jnp.bfloat16 or int(pair_act.shape[-1]) != 128:
    return None
  if int(num_blocks) <= 0:
    return None

  caps = metal_engine.kernels.metal_plugin_capabilities()
  has_t0 = metal_engine.trunk.trunk_t0_enabled(caps)
  has_grad = metal_engine.trunk.trunk_grad_enabled(caps)
  is_no_grad_pass = bool(
      global_config.get('validation_mode', False)
      or global_config.get('intermediate_recycle', False)
  )

  # Legacy caps=0x4000 only supports opm_first=True, pair_only=False, T=1 no-grad.
  if pair_only:
    if not bool(global_config.get('empty_extra_msa', False)):
      return None
    # The AF2 input builder supplies an all-zero mask for empty_extra_msa.
    if not isinstance(masks['msa'], jax.core.Tracer):
      metal_engine.trunk.validate_empty_extra_msa_mask(masks['msa'])
    if not metal_engine.trunk.native_trunk_grad_available(caps):
      return None
  if not opm_first and not metal_engine.trunk.native_trunk_grad_available(caps):
    return None

  if is_no_grad_pass:
    if not has_t0:
      return None
  else:
    if not has_grad:
      return None

  seq_len = int(pair_act.shape[0])
  if pair_only:
    if msa_act.ndim != 3 or int(msa_act.shape[-1]) != 256 or int(msa_act.shape[1]) != seq_len:
      msa_act = jnp.zeros((1, seq_len, 256), dtype=jnp.bfloat16)
      msa_mask = jnp.zeros((1, seq_len), dtype=jnp.bfloat16)
    else:
      msa_mask = masks['msa'].astype(jnp.bfloat16)
  else:
    if msa_act.ndim != 3 or msa_act.dtype != jnp.bfloat16 or int(msa_act.shape[-1]) != 256:
      return None
    msa_mask = masks['msa'].astype(jnp.bfloat16)
  pair_mask = masks['pair'].astype(jnp.bfloat16)

  backend = metal_engine.backend
  stage = 'extra_msa' if pair_only else 'evo_trunk'
  if not backend.is_eligible(
      stage, caps=caps, num_blocks=num_blocks, pair_only=pair_only, opm_first=opm_first,
      use_dropout=False if skip_all_dropout else use_dropout,
      require_grad=not is_no_grad_pass, dtype=msa_act.dtype,
  ):
    return None

  # Dual-RNG invariant (560/560): consume hk.maybe_next_rng_key() ONCE exactly
  # like layer_stack._LayerStack.__call__ when use_rng=True, and carry the exact
  # 2-way SafeKey split across all num_blocks.
  if skip_all_dropout:
    rng_keys = jnp.zeros((int(num_blocks), 10, 2), dtype=jnp.uint32)
    next_safe_key = None
    eff_use_dropout = False
  else:
    hk.maybe_next_rng_key()
    root_key = safe_key.get() if safe_key is not None else None
    rng_keys, carry_u32 = metal_engine.trunk.pack_evoformer_rng_keys(
        root_key, num_blocks=int(num_blocks), use_dropout=use_dropout
    )
    next_safe_key = prng.SafeKey(carry_u32)
    eff_use_dropout = use_dropout

  dropout_rate_msa = float(
      getattr(evo_config.msa_row_attention_with_pair_bias, 'dropout_rate', 0.15)
  )
  dropout_rate_pair = float(
      getattr(evo_config.triangle_multiplication_outgoing, 'dropout_rate', 0.25)
  )
  dispatch = backend.extra_msa if pair_only else backend.evo_trunk
  msa_out, pair_out = dispatch(
      msa_act, pair_act, msa_mask, pair_mask, bf16_slab, f32_slab, rng_keys, eff_use_dropout,
      num_blocks=int(num_blocks), caps=caps, pair_only=pair_only, proven_empty=pair_only,
      opm_first=opm_first, require_grad=not is_no_grad_pass, consume_once=True,
      dropout_rate_msa=dropout_rate_msa, dropout_rate_pair=dropout_rate_pair, eps=1e-5,
  )
  return {'msa': msa_out, 'pair': pair_out}, next_safe_key


def _run_evoformer_layer_stack(
    num_blocks, evoformer_fn, init_x, global_config, *, use_rng: bool = True
):
  """Run Evoformer ``layer_stack`` with the active backend's remat policy."""
  if (
      not metal_engine.is_metal_backend()
      and jax.default_backend().lower() != 'tpu'
      and cuda_engine.is_cuda_backend()
      and isinstance(init_x, tuple)
      and len(init_x) == 2
      and isinstance(init_x[0], dict)
      and 'msa' in init_x[0]
      and 'pair' in init_x[0]
  ):
    evoformer_input, safe_key = init_x
    msa_act, pair_act, safe_key = remat_policy.run_evoformer_stack(
        evoformer_fn,
        num_blocks,
        evoformer_input['msa'],
        evoformer_input['pair'],
        safe_key,
        global_config=global_config,
        use_rng=use_rng,
    )
    return {'msa': msa_act, 'pair': pair_act}, safe_key
  seq_len = None
  if isinstance(init_x, tuple) and init_x and isinstance(init_x[0], dict):
    pair = init_x[0].get('pair')
    if pair is not None and getattr(pair, 'ndim', 0) >= 1:
      seq_len = int(pair.shape[0])
  return _run_tpu_layer_stack(
      num_blocks,
      evoformer_fn,
      init_x,
      global_config,
      seq_len=seq_len,
      use_rng=use_rng,
      stack_kind='evoformer',
  )

def apply_dropout(*, tensor, safe_key, rate, broadcast_dim=None):
  """Applies dropout to a tensor."""
  shape = list(tensor.shape)
  if broadcast_dim is not None:
    shape[broadcast_dim] = 1
  keep_rate = 1.0 - rate
  keep = jax.random.bernoulli(safe_key.get(), keep_rate, shape=shape)
  return keep * tensor / keep_rate

def dropout_wrapper(module,
                    input_act,
                    mask,
                    safe_key,
                    global_config,
                    use_dropout,
                    output_act=None,
                    **kwargs):
  """Applies module + dropout + residual update."""
  if output_act is None:
    output_act = input_act

  gc = global_config
  dropout_rate = getattr(module.config, 'dropout_rate', 0.0)
  skip_drop = prng.should_skip_dropout(dropout_rate, gc, use_dropout)

  if isinstance(module, OuterProductMean) and not hk.running_init():
    fused = tpu.tpu_outer_product_mean_forward(
        module, input_act, mask, output_act, safe_key, use_dropout, **kwargs)
    if fused is not None:
      return fused

  if output_act is input_act and isinstance(module, (TriangleMultiplication, TriangleAttention, Transition)):
    fused = tpu.tpu_fused_pair_residual(module, input_act, mask, safe_key, use_dropout, **kwargs)
    if fused is not None:
      return fused

  if not skip_drop and bool(gc.get('fast_kernels', True)) and accel.fast_kernels_enabled():
    if metal_engine.metal_native_available() and input_act.ndim == 3 and input_act.dtype == jnp.bfloat16:
      if metal_engine.kernels.evo_post_op_enabled():
        if module.config.shared_dropout:
          broadcast_dim = 0 if module.config.orientation == 'per_row' else 1
        else:
          broadcast_dim = None
        bcast_mode = metal_engine.kernels.dropout_bcast_mode(broadcast_dim)
        eff_rate = jnp.where(
            use_dropout, module.config.dropout_rate, 0.0
        ).astype(jnp.float32).reshape((1,))
        if (
            isinstance(module, TriangleMultiplication)
            and not kwargs
            and not bool(gc.get('use_cueq', False))
        ):
          fused_out = module(
              input_act,
              mask,
              fused_gate_post_op=(output_act, safe_key, eff_rate, bcast_mode),
          )
          if getattr(safe_key, '_used', False):
            return fused_out
          residual = fused_out
        else:
          residual = module(input_act, mask, **kwargs)
        if (
            residual.ndim == 3
            and residual.shape == output_act.shape
            and residual.dtype == output_act.dtype
        ):
          raw_key = metal_engine.kernels.raw_rng_key_u32(
              safe_key.get() if hasattr(safe_key, 'get') else safe_key
          )
          zeros_bias = jnp.zeros((int(residual.shape[-1]),), dtype=residual.dtype)
          metal_engine.kernels.record_kernel_dispatch('evo_fused_drop_res_add')
          return metal_engine.kernels.metal_fused_drop_res_add(
              output_act,
              residual,
              zeros_bias,
              raw_key,
              eff_rate,
              bcast_mode=bcast_mode,
              has_bias=False,
          )
        return output_act + apply_dropout(
            tensor=residual,
            safe_key=safe_key,
            rate=jnp.where(use_dropout, module.config.dropout_rate, 0),
            broadcast_dim=broadcast_dim,
        )

  residual = module(input_act, mask, **kwargs)
  pair_pass = None
  if kwargs.get('return_pair_passthrough') and isinstance(residual, tuple):
    pair_pass, residual = residual
  if isinstance(module, (MSARowAttentionWithPairBias, MSAColumnAttention, MSAColumnGlobalAttention)):
    residual = remat_policy.maybe_tag_tpu_msa(residual, gc)

  if not skip_drop:
    if module.config.shared_dropout:
      if module.config.orientation == 'per_row':
        broadcast_dim = 0
      else:
        broadcast_dim = 1
    else:
      broadcast_dim = None

    residual = apply_dropout(tensor=residual,
                             safe_key=safe_key,
                             rate=jnp.where(use_dropout, module.config.dropout_rate, 0),
                             broadcast_dim=broadcast_dim)

  new_act = output_act + residual

  return new_act if pair_pass is None else (pair_pass, new_act)


def create_extra_msa_feature(batch):
  """Expand extra_msa into 1hot and concat with other extra msa features.

  We do this as late as possible as the one_hot extra msa can be very large.

  Arguments:
    batch: a dictionary with the following keys:
     * 'extra_msa': [N_extra_seq, N_res] MSA that wasn't selected as a cluster
       centre. Note, that this is not one-hot encoded.
     * 'extra_has_deletion': [N_extra_seq, N_res] Whether there is a deletion to
       the left of each position in the extra MSA.
     * 'extra_deletion_value': [N_extra_seq, N_res] The number of deletions to
       the left of each position in the extra MSA.

  Returns:
    Concatenated tensor of extra MSA features.
  """
  # 23 = 20 amino acids + 'X' for unknown + gap + bert mask
  msa_1hot = jax.nn.one_hot(batch['extra_msa'], 23)
  msa_feat = [msa_1hot,
              jnp.expand_dims(batch['extra_has_deletion'], axis=-1),
              jnp.expand_dims(batch['extra_deletion_value'], axis=-1)]
  return jnp.concatenate(msa_feat, axis=-1)

class AlphaFoldIteration(hk.Module):
  """A single recycling iteration of AlphaFold architecture.
  Jumper et al. (2021) Suppl. Alg. 2 "Inference" lines 3-22
  """
  def __init__(self, config, global_config, name='alphafold_iteration'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, batch, **kwargs):

    # Compute representations for each batch element and average.
    evoformer_module = EmbeddingsAndEvoformer(self.config.embeddings_and_evoformer, self.global_config)
    representations = evoformer_module(batch, is_training=kwargs.get('is_training', False))
    
    head_factory = {
          'masked_msa': MaskedMsaHead,
          'distogram': DistogramHead,
          'structure_module': folding.StructureModule,
          'predicted_lddt': PredictedLDDTHead,
          'predicted_aligned_error': PredictedAlignedErrorHead,
          'experimentally_resolved': ExperimentallyResolvedHead} 

    heads = {}
    for name, head_config in sorted(self.config.heads.items()):
      if not head_config.weight: continue
      heads[name] = head_factory[name](head_config, self.global_config)
    
    ret = {'representations':representations}
    for name, head in heads.items():
      if name in ('predicted_lddt', 'predicted_aligned_error'):
        continue
      else:
        ret[name] = head(representations, batch)
        if 'representations' in ret[name]:
          representations.update(ret[name].pop('representations'))

    for name in ('predicted_lddt', 'predicted_aligned_error'):
      if name in heads:
        ret[name] = heads[name](representations, batch)
    return ret

class AlphaFold(hk.Module):
  """AlphaFold Jumper et al. (2021) Suppl. Alg. 2 "Inference"""
  def __init__(self, config, name='alphafold'):
    super().__init__(name=name)
    self.config = config
    self.global_config = config.global_config

  def __call__(self, batch, **kwargs):
    """Run the AlphaFold model."""
    impl = AlphaFoldIteration(self.config, self.global_config)

    def get_prev(ret):
      new_prev = {
          'prev_msa_first_row': ret['representations']['msa_first_row'],
          'prev_pair': ret['representations']['pair'],
          'prev_pos': ret['structure_module']['final_atom_positions']
      }
      if self.global_config.use_dgram:
        new_prev['prev_dgram'] = ret["distogram"]["logits"]
      return new_prev    

    prev = batch.pop("prev")
    with accel.fast_kernels_context(bool(self.global_config.get('fast_kernels', True))):
      ret = impl(batch={**batch, **prev}, **kwargs)
    ret["prev"] = get_prev(ret)
    return ret

class TemplatePairStack(hk.Module):
  """Pair stack for the templates.

  Jumper et al. (2021) Suppl. Alg. 16 "TemplatePairStack"
  """

  def __init__(self, config, global_config, name='template_pair_stack'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, pair_act, pair_mask, use_dropout, safe_key=None, kv_perm=None):
    """Builds TemplatePairStack module.

    Arguments:
      pair_act: Pair activations for single template, shape [N_res, N_res, c_t].
      pair_mask: Pair mask, shape [N_res, N_res].
      safe_key: Safe key object encapsulating the random number generation key.

    Returns:
      Updated pair_act, shape [N_res, N_res, c_t].
    """

    gc = self.global_config
    c = self.config
    skip_all_dropout = (
        prng.should_skip_dropout(None, gc, use_dropout)
        and not hk.running_init()
    )

    if safe_key is None:
      safe_key = None if skip_all_dropout else prng.SafeKey(hk.next_rng_key())

    if not c.num_block:
      return pair_act

    def block(x):
      """One block of the template pair stack."""
      pair_act, safe_key = x

      dropout_wrapper_fn = functools.partial(
          dropout_wrapper, global_config=gc, use_dropout=use_dropout)

      safe_key, *sub_keys = prng.safe_split(safe_key, 6, skip=skip_all_dropout)
      sub_keys = iter(sub_keys)

      use_tmpl_seams = False
      if (
          not hk.running_init()
          and bool(gc.get('fast_kernels', True))
          and accel.fast_kernels_enabled()
          and pair_act.ndim == 3
          and pair_act.dtype == jnp.bfloat16
          and not bool(gc.get('use_cueq', False))
      ):
        if metal_engine.metal_native_available():
          use_tmpl_seams = metal_engine.post.drop_res_add_ln_enabled()

      if use_tmpl_seams:
        from types import SimpleNamespace

        def _tmpl_skip(cfg):
          return prng.should_skip_dropout(getattr(cfg, 'dropout_rate', 0.0), gc, use_dropout)

        pending = None
        pair_act, pending = metal_engine.metal_tri_attn_seam(
            SimpleNamespace(config=c.triangle_attention_starting_node, global_config=gc,
                            name='triangle_attention_starting_node'),
            pair_act, pair_mask, pending, next(sub_keys), use_dropout,
            skip_drop=_tmpl_skip(c.triangle_attention_starting_node), kv_perm=kv_perm)
        pair_act, pending = metal_engine.metal_tri_attn_seam(
            SimpleNamespace(config=c.triangle_attention_ending_node, global_config=gc,
                            name='triangle_attention_ending_node'),
            pair_act, pair_mask, pending, next(sub_keys), use_dropout,
            skip_drop=_tmpl_skip(c.triangle_attention_ending_node), kv_perm=kv_perm)
        for tm_name, tm_cfg in (
            ('triangle_multiplication_outgoing', c.triangle_multiplication_outgoing),
            ('triangle_multiplication_incoming', c.triangle_multiplication_incoming),
        ):
          tm_spec = SimpleNamespace(config=tm_cfg, global_config=gc, name=tm_name)
          tm_sk = next(sub_keys)
          tm_res = metal_engine.post.metal_tri_mul_seam(
              tm_spec, pair_act, pair_mask, pending, tm_sk, use_dropout,
              skip_drop=_tmpl_skip(tm_cfg))
          if tm_res is not None:
            pair_act, pending = tm_res
          else:
            pair_act = metal_engine.post.materialize_pair_seam(pair_act, pending)
            tm_mod = TriangleMultiplication(tm_cfg, gc, name=tm_name)
            pending = metal_engine.post.make_drop_seam(
                tm_mod(pair_act, pair_mask), None, False, tm_sk,
                getattr(tm_cfg, 'dropout_rate', 0.0), use_dropout,
                skip_drop=_tmpl_skip(tm_cfg),
                orientation=str(tm_cfg.orientation),
                shared_dropout=bool(tm_cfg.shared_dropout))
        pt_sk = next(sub_keys)
        if _tmpl_skip(c.pair_transition):
          pt_spec = SimpleNamespace(config=c.pair_transition, global_config=gc, name='pair_transition')
          pair_act = metal_engine.metal_pair_transition_seam(pt_spec, pair_act, pair_mask, pending)
        else:
          pair_act = metal_engine.post.materialize_pair_seam(pair_act, pending)
          pt_mod = Transition(c.pair_transition, gc, name='pair_transition')
          pair_act = dropout_wrapper_fn(pt_mod, pair_act, pair_mask, pt_sk)
        return pair_act, safe_key

      pair_act = dropout_wrapper_fn(
          TriangleAttention(c.triangle_attention_starting_node, gc,
                            name='triangle_attention_starting_node'),
          pair_act,
          pair_mask,
          next(sub_keys),
          kv_perm=kv_perm)
      pair_act = dropout_wrapper_fn(
          TriangleAttention(c.triangle_attention_ending_node, gc,
                            name='triangle_attention_ending_node'),
          pair_act,
          pair_mask,
          next(sub_keys),
          kv_perm=kv_perm)
      pair_act = dropout_wrapper_fn(
          TriangleMultiplication(c.triangle_multiplication_outgoing, gc,
                                 name='triangle_multiplication_outgoing'),
          pair_act,
          pair_mask,
          next(sub_keys))
      pair_act = dropout_wrapper_fn(
          TriangleMultiplication(c.triangle_multiplication_incoming, gc,
                                 name='triangle_multiplication_incoming'),
          pair_act,
          pair_mask,
          next(sub_keys))
      pair_act = dropout_wrapper_fn(
          Transition(c.pair_transition, gc, name='pair_transition'),
          pair_act,
          pair_mask,
          next(sub_keys))

      return pair_act, safe_key

    pair_act, safe_key = _run_tpu_layer_stack(
        c.num_block,
        block,
        (pair_act, safe_key),
        gc,
        seq_len=int(pair_act.shape[0]),
        use_rng=not skip_all_dropout,
        stack_kind='template',
    )
    return pair_act


class Transition(hk.Module):
  """Transition layer.

  Jumper et al. (2021) Suppl. Alg. 9 "MSATransition"
  Jumper et al. (2021) Suppl. Alg. 15 "PairTransition"
  """

  def __init__(self, config, global_config, name='transition_block'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, act, mask, *, pre_delta=None, return_updated_act=False):
    """Builds Transition module.

    Arguments:
      act: A tensor of queries of size [batch_size, N_res, N_channel].
      mask: A tensor denoting the mask of size [batch_size, N_res].

    Returns:
      A float32 tensor of size [batch_size, N_res, N_channel] (or
      ``(updated_act, delta)`` when ``return_updated_act=True``).
    """
    _, _, nc = act.shape
    if self.global_config.get('fast_kernels', True):
      if pre_delta is not None or return_updated_act:
        if metal_engine.metal_native_available() and accel.fast_kernels_enabled():
          fast = metal_engine.kernels.metal_transition_forward(
              self, act, mask, pre_delta=pre_delta, return_updated_act=return_updated_act
          )
          if fast is not None:
            return fast
      else:
        fast = accel.fast_transition_forward(self, act, mask)
        if fast is not None:
          return fast

    updated_act = act if pre_delta is None else (act + pre_delta)
    num_intermediate = int(nc * self.config.num_intermediate_factor)

    act = common_modules.LayerNorm(
        axis=[-1],
        create_scale=True,
        create_offset=True,
        name='input_layer_norm')(
            updated_act)

    transition_module = hk.Sequential([
        common_modules.Linear(
            num_intermediate,
            initializer='relu',
            name='transition1'), jax.nn.relu,
        common_modules.Linear(
            nc,
            initializer=utils.final_init(self.global_config),
            name='transition2')
    ])

    sb_size, sb_low_mem = _resolve_monomer_subbatch(
        self.global_config.subbatch_size,
        self.global_config,
        kind='transition',
        n_res=int(act.shape[1]) if act.ndim == 3 else None)
    act = mapping.inference_subbatch(
        transition_module,
        sb_size,
        batched_args=[act],
        nonbatched_args=[],
        low_memory=sb_low_mem)

    return (updated_act, act) if return_updated_act else act


def glorot_uniform():
  return hk.initializers.VarianceScaling(scale=1.0,
                                         mode='fan_avg',
                                         distribution='uniform')


class Attention(hk.Module):
  """Multihead attention."""

  def __init__(self, config, global_config, output_dim, name='attention', role=None):
    super().__init__(name=name)

    self.config = config
    self.global_config = global_config
    self.output_dim = output_dim
    self.role = role

  def __call__(self, q_data, m_data, bias, nonbatched_bias=None, kv_perm=None):
    """Builds Attention module.

    Arguments:
      q_data: A tensor of queries, shape [batch_size, N_queries, q_channels].
      m_data: A tensor of memories from which the keys and values are
        projected, shape [batch_size, N_keys, m_channels].
      bias: A bias for the attention, shape [batch_size, N_queries, N_keys].
      nonbatched_bias: Shared bias, shape [N_queries, N_keys].
      kv_perm: Optional 1D int32 permutation compacting the key/value axis for
        SM90 cuDNN triangle attention (ignored by stock/chunked/Metal paths).

    Returns:
      A float32 tensor of shape [batch_size, N_queries, output_dim].
    """
    if self.global_config.get('fast_kernels', True):
      if kv_perm is None:
        fast = accel.fast_attention_forward(
            self, q_data, m_data, bias, nonbatched_bias, role=self.role)
      elif accel.fast_kernels_enabled():
        if (
            not metal_engine.is_metal_backend()
            and jax.default_backend().lower() != 'tpu'
            and cuda_engine.is_cuda_backend()
        ):
          fast = cuda_fallback.cuda_attention_forward(
              self, q_data, m_data, bias, nonbatched_bias, kv_perm=kv_perm
          )
        else:
          fast = accel.fast_attention_forward(
              self, q_data, m_data, bias, nonbatched_bias, role=self.role)
      else:
        fast = None
      if fast is not None:
        return fast
    # Sensible default for when the config keys are missing
    key_dim = self.config.get('key_dim', int(q_data.shape[-1]))
    value_dim = self.config.get('value_dim', int(m_data.shape[-1]))
    num_head = self.config.num_head
    assert key_dim % num_head == 0
    assert value_dim % num_head == 0
    key_dim = key_dim // num_head
    value_dim = value_dim // num_head

    q_weights = hk.get_parameter(
        'query_w', shape=(q_data.shape[-1], num_head, key_dim),
        dtype=q_data.dtype,
        init=glorot_uniform())
    k_weights = hk.get_parameter(
        'key_w', shape=(m_data.shape[-1], num_head, key_dim),
        dtype=q_data.dtype,
        init=glorot_uniform())
    v_weights = hk.get_parameter(
        'value_w', shape=(m_data.shape[-1], num_head, value_dim),
        dtype=q_data.dtype,
        init=glorot_uniform())

    q = jnp.einsum('bqa,ahc->bqhc', q_data, q_weights) * key_dim**(-0.5)
    k = jnp.einsum('bka,ahc->bkhc', m_data, k_weights)
    v = jnp.einsum('bka,ahc->bkhc', m_data, v_weights)
    weighted_avg = accel.attend(
        q, k, v, bias, nonbatched_bias,
        backend=self.global_config.get('attention_backend', 'stock'),
        chunk_size=self.global_config.get('attention_chunk_size', 256))
    if remat_policy.should_tag_tri_attn_checkpoint(self.global_config):
      weighted_avg = checkpoint_name(
          weighted_avg, remat_policy.CUDA_TRI_ATTN_CHECKPOINT_NAME)

    if self.global_config.zero_init:
      init = hk.initializers.Constant(0.0)
    else:
      init = glorot_uniform()

    if self.config.gating:
      gating_weights = hk.get_parameter(
          'gating_w',
          shape=(q_data.shape[-1], num_head, value_dim),
          dtype=q_data.dtype,
          init=hk.initializers.Constant(0.0))
      gating_bias = hk.get_parameter(
          'gating_b',
          shape=(num_head, value_dim),
          dtype=q_data.dtype,
          init=hk.initializers.Constant(1.0))

      gate_values = jnp.einsum('bqc, chv->bqhv', q_data,
                               gating_weights) + gating_bias

      gate_values = jax.nn.sigmoid(gate_values)

      weighted_avg *= gate_values

    o_weights = hk.get_parameter(
        'output_w', shape=(num_head, value_dim, self.output_dim),
        dtype=q_data.dtype,
        init=init)
    o_bias = hk.get_parameter('output_b', shape=(self.output_dim,),
                              dtype=q_data.dtype,
                              init=hk.initializers.Constant(0.0))

    output = jnp.einsum('bqhc,hco->bqo', weighted_avg, o_weights) + o_bias

    return output


class GlobalAttention(hk.Module):
  """Global attention.

  Jumper et al. (2021) Suppl. Alg. 19 "MSAColumnGlobalAttention" lines 2-7
  """

  def __init__(self, config, global_config, output_dim, name='attention'):
    super().__init__(name=name)

    self.config = config
    self.global_config = global_config
    self.output_dim = output_dim

  def __call__(self, q_data, m_data, q_mask, bias):
    """Builds GlobalAttention module.

    Arguments:
      q_data: A tensor of queries with size [batch_size, N_queries,
        q_channels]
      m_data: A tensor of memories from which the keys and values
        projected. Size [batch_size, N_keys, m_channels]
      q_mask: A binary mask for q_data with zeros in the padded sequence
        elements and ones otherwise. Size [batch_size, N_queries, q_channels]
        (or broadcastable to this shape).
      bias: A bias for the attention.

    Returns:
      A float32 tensor of size [batch_size, N_queries, output_dim].
    """
    # Sensible default for when the config keys are missing
    key_dim = self.config.get('key_dim', int(q_data.shape[-1]))
    value_dim = self.config.get('value_dim', int(m_data.shape[-1]))
    num_head = self.config.num_head
    assert key_dim % num_head == 0
    assert value_dim % num_head == 0
    key_dim = key_dim // num_head
    value_dim = value_dim // num_head

    q_weights = hk.get_parameter(
        'query_w', shape=(q_data.shape[-1], num_head, key_dim),
        dtype=q_data.dtype,
        init=glorot_uniform())
    k_weights = hk.get_parameter(
        'key_w', shape=(m_data.shape[-1], key_dim),
        dtype=q_data.dtype,
        init=glorot_uniform())
    v_weights = hk.get_parameter(
        'value_w', shape=(m_data.shape[-1], value_dim),
        dtype=q_data.dtype,
        init=glorot_uniform())

    v = jnp.einsum('bka,ac->bkc', m_data, v_weights)

    q_avg = utils.mask_mean(q_mask, q_data, axis=1)

    q = jnp.einsum('ba,ahc->bhc', q_avg, q_weights) * key_dim**(-0.5)
    k = jnp.einsum('bka,ac->bkc', m_data, k_weights)
    bias = (1e9 * (q_mask[:, None, :, 0] - 1.))
    logits = jnp.einsum('bhc,bkc->bhk', q, k) + bias
    weights = jax.nn.softmax(logits)
    weighted_avg = jnp.einsum('bhk,bkc->bhc', weights, v)

    if self.global_config.zero_init:
      init = hk.initializers.Constant(0.0)
    else:
      init = glorot_uniform()

    o_weights = hk.get_parameter(
        'output_w', shape=(num_head, value_dim, self.output_dim),
        dtype=q_data.dtype,
        init=init)
    o_bias = hk.get_parameter('output_b', shape=(self.output_dim,),
                              dtype=q_data.dtype,
                              init=hk.initializers.Constant(0.0))

    if self.config.gating:
      gating_weights = hk.get_parameter(
          'gating_w',
          shape=(q_data.shape[-1], num_head, value_dim),
          dtype=q_data.dtype,
          init=hk.initializers.Constant(0.0))
      gating_bias = hk.get_parameter(
          'gating_b',
          shape=(num_head, value_dim),
          dtype=q_data.dtype,
          init=hk.initializers.Constant(1.0))

      gate_values = jnp.einsum('bqc, chv->bqhv', q_data, gating_weights)
      gate_values = jax.nn.sigmoid(gate_values + gating_bias)
      weighted_avg = weighted_avg[:, None] * gate_values
      output = jnp.einsum('bqhc,hco->bqo', weighted_avg, o_weights) + o_bias
    else:
      output = jnp.einsum('bhc,hco->bo', weighted_avg, o_weights) + o_bias
      output = output[:, None]
    return output


class MSARowAttentionWithPairBias(hk.Module):
  """MSA per-row attention biased by the pair representation.

  Jumper et al. (2021) Suppl. Alg. 7 "MSARowAttentionWithPairBias"
  """

  def __init__(self, config, global_config,
               name='msa_row_attention_with_pair_bias'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self,
               msa_act,
               msa_mask,
               pair_act,
               *,
               return_pair_passthrough: bool = False):
    """Builds MSARowAttentionWithPairBias module.

    Arguments:
      msa_act: [N_seq, N_res, c_m] MSA representation.
      msa_mask: [N_seq, N_res] mask of non-padded regions.
      pair_act: [N_res, N_res, c_z] pair representation.

    Returns:
      Update to msa_act, shape [N_seq, N_res, c_m].
    """
    c = self.config

    assert len(msa_act.shape) == 3
    assert len(msa_mask.shape) == 2
    assert c.orientation == 'per_row'

    bias = (1e9 * (msa_mask - 1.))[:, None, None, :]
    assert len(bias.shape) == 4

    msa_act = common_modules.LayerNorm(
        axis=[-1], create_scale=True, create_offset=True, name='query_norm')(
            msa_act)

    use_tpu_bias = False
    if (
        not hk.running_init()
        and bool(self.global_config.get('fast_kernels', True))
        and accel.fast_kernels_enabled()
        and pair_act.dtype == jnp.bfloat16
    ):
      use_tpu_bias = tpu.tpu_ln_proj_bias_enabled(
          self.global_config, pair_act, c.num_head, msa_row=True)

    # Resolve the path first so Haiku allocates the feat_2d_norm name once.
    if use_tpu_bias:
      with hk.experimental.name_scope('feat_2d_norm'):
        p_scale = hk.get_parameter(
            'scale', (int(pair_act.shape[-1]),), jnp.float32,
            init=hk.initializers.Constant(1.0))
        p_offset = hk.get_parameter(
            'offset', (int(pair_act.shape[-1]),), jnp.float32,
            init=hk.initializers.Constant(0.0))
    else:
      pair_act = common_modules.LayerNorm(
          axis=[-1],
          create_scale=True,
          create_offset=True,
          name='feat_2d_norm')(
              pair_act)

    init_factor = 1. / jnp.sqrt(int(pair_act.shape[-1]))
    weights = hk.get_parameter(
        'feat_2d_weights',
        shape=(pair_act.shape[-1], c.num_head),
        dtype=msa_act.dtype,
        init=hk.initializers.RandomNormal(stddev=init_factor))
    if use_tpu_bias:
      bias_out = tpu.pallas_ln_proj_bias_bf16(
          pair_act, p_scale, p_offset, weights,
          return_pair_passthrough=bool(return_pair_passthrough),
          use_fast_variance=bool(tpu.active_ln_fast_variance_arg()))
      if return_pair_passthrough:
        pair_act, nonbatched_bias = bias_out
      else:
        nonbatched_bias = bias_out
    else:
      nonbatched_bias = jnp.einsum('qkc,ch->hqk', pair_act, weights)
    nonbatched_bias = remat_policy.maybe_tag_tpu_msa(
        nonbatched_bias, self.global_config, 'tpu_msa_pair_bias')

    attn_mod = Attention(
        c, self.global_config, msa_act.shape[-1], role='msa_row')
    sb_size, sb_low_mem = _resolve_monomer_subbatch(
        self.global_config.subbatch_size,
        self.global_config,
        kind='msa_row',
        n_res=int(msa_act.shape[1]))
    msa_act = mapping.inference_subbatch(
        attn_mod,
        sb_size,
        batched_args=[msa_act, msa_act, bias],
        nonbatched_args=[nonbatched_bias],
        low_memory=sb_low_mem)

    return (pair_act, msa_act) if return_pair_passthrough else msa_act


class MSAColumnAttention(hk.Module):
  """MSA per-column attention.

  Jumper et al. (2021) Suppl. Alg. 8 "MSAColumnAttention"
  """

  def __init__(self, config, global_config, name='msa_column_attention'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self,
               msa_act,
               msa_mask):
    """Builds MSAColumnAttention module.

    Arguments:
      msa_act: [N_seq, N_res, c_m] MSA representation.
      msa_mask: [N_seq, N_res] mask of non-padded regions.

    Returns:
      Update to msa_act, shape [N_seq, N_res, c_m]
    """
    c = self.config

    assert len(msa_act.shape) == 3
    assert len(msa_mask.shape) == 2
    assert c.orientation == 'per_column'

    if (
        not hk.running_init()
        and msa_act.shape[0] == 1
        and bool(self.global_config.get('fast_kernels', True))
        and accel.fast_kernels_enabled()
    ):
      # Exact N_seq == 1 collapse: softmax([logit], axis=-1) == [1.0] identically
      # for every finite logit (including masked -1e9 clipped to -1e8), with zero
      # gradient w.r.t. query_w, key_w, and bias. Skip swapaxes + Q/K projections +
      # attention softmax while preserving AF2 Haiku parameter names on apply().
      key_dim = c.get('key_dim', int(msa_act.shape[-1]))
      value_dim = c.get('value_dim', int(msa_act.shape[-1]))
      num_head = c.num_head
      assert key_dim % num_head == 0
      assert value_dim % num_head == 0
      value_dim_per_head = value_dim // num_head
      n_res = int(msa_act.shape[1])
      c_m = int(msa_act.shape[2])

      norm_act = common_modules.LayerNorm(
          axis=[-1], create_scale=True, create_offset=True, name='query_norm')(
              msa_act)
      x_2d = norm_act.reshape((n_res, c_m))
      init = (hk.initializers.Constant(0.0)
              if self.global_config.zero_init else glorot_uniform())
      v_2d_shape = (c_m, num_head * value_dim_per_head)
      with hk.experimental.name_scope('attention'):
        v_weights = hk.get_parameter(
            'value_w', shape=(c_m, num_head, value_dim_per_head),
            dtype=norm_act.dtype, init=glorot_uniform())
        if c.gating:
          gating_weights = hk.get_parameter(
              'gating_w', shape=(c_m, num_head, value_dim_per_head),
              dtype=norm_act.dtype, init=hk.initializers.Constant(0.0))
          gating_bias = hk.get_parameter(
              'gating_b', shape=(num_head, value_dim_per_head),
              dtype=norm_act.dtype, init=hk.initializers.Constant(1.0))
          vg_w = jnp.concatenate(
              [v_weights.reshape(v_2d_shape), gating_weights.reshape(v_2d_shape)],
              axis=1)
          v, g = jnp.split(jnp.matmul(x_2d, vg_w), 2, axis=-1)
          weighted_avg = v * jax.nn.sigmoid(g + gating_bias.reshape((-1,)))
        else:
          weighted_avg = jnp.matmul(x_2d, v_weights.reshape(v_2d_shape))
        o_weights = hk.get_parameter(
            'output_w', shape=(num_head, value_dim_per_head, c_m),
            dtype=norm_act.dtype, init=init)
        o_bias = hk.get_parameter(
            'output_b', shape=(c_m,),
            dtype=norm_act.dtype, init=hk.initializers.Constant(0.0))
        out = jnp.matmul(
            weighted_avg,
            o_weights.reshape((num_head * value_dim_per_head, c_m))) + o_bias
      from bindcraft._engine.metal import record_kernel_dispatch
      record_kernel_dispatch('msacol_nseq1_collapse')
      return out.reshape((1, n_res, c_m))

    if (
        not hk.running_init()
        and msa_act.shape[0] == 2
        and bool(self.global_config.get('fast_kernels', True))
        and accel.fast_kernels_enabled()
    ):
      if accel.msacol2_opt_enabled():
        # Exact N_seq == 2 collapse: native [2, N_res, C_m] layout (zero swapaxes),
        # fused QKVG flat-2D GEMM, and exact 2-key sigmoid(l0 - l1) lerp matching
        # AF2 bias = 1e9 * (mask - 1) clipped to [-1e8, 1e8] with zero grad on
        # masked keys.
        key_dim = c.get('key_dim', int(msa_act.shape[-1]))
        value_dim = c.get('value_dim', int(msa_act.shape[-1]))
        num_head = c.num_head
        assert key_dim % num_head == 0
        assert value_dim % num_head == 0
        kd = key_dim // num_head
        vd = value_dim // num_head
        n_res = int(msa_act.shape[1])
        c_m = int(msa_act.shape[2])

        # Preserve finite masked rows for the all-masked average. Nonfinite
        # padding must never enter LayerNorm or its parameter gradients.
        valid = msa_mask > 0.5
        msa_act = jnp.where(valid[..., None] | jnp.isfinite(msa_act), msa_act, 0.)
        norm_act = common_modules.LayerNorm(
            axis=[-1], create_scale=True, create_offset=True, name='query_norm')(
                msa_act)
        x_2d = norm_act.reshape((2 * n_res, c_m))
        init = (hk.initializers.Constant(0.0)
                if self.global_config.zero_init else glorot_uniform())
        with hk.experimental.name_scope('attention'):
          q_weights = hk.get_parameter(
              'query_w', shape=(c_m, num_head, kd),
              dtype=norm_act.dtype, init=glorot_uniform())
          k_weights = hk.get_parameter(
              'key_w', shape=(c_m, num_head, kd),
              dtype=norm_act.dtype, init=glorot_uniform())
          v_weights = hk.get_parameter(
              'value_w', shape=(c_m, num_head, vd),
              dtype=norm_act.dtype, init=glorot_uniform())
          if c.gating:
            gating_weights = hk.get_parameter(
                'gating_w', shape=(c_m, num_head, vd),
                dtype=norm_act.dtype, init=hk.initializers.Constant(0.0))
            gating_bias = hk.get_parameter(
                'gating_b', shape=(num_head, vd),
                dtype=norm_act.dtype, init=hk.initializers.Constant(1.0))
            if kd == vd:
              w_qkvg = jnp.concatenate(
                  [q_weights, k_weights, v_weights, gating_weights], axis=1
              ).reshape((c_m, 4 * num_head * kd))
              qkvg = jnp.matmul(x_2d, w_qkvg).reshape((2, n_res, 4, num_head, kd))
              q, k, v, g = jnp.unstack(qkvg, axis=2)
            else:
              w_qk = jnp.concatenate([q_weights, k_weights], axis=1).reshape(
                  (c_m, 2 * num_head * kd))
              w_vg = jnp.concatenate([v_weights, gating_weights], axis=1).reshape(
                  (c_m, 2 * num_head * vd))
              q, k = jnp.split(
                  jnp.matmul(x_2d, w_qk).reshape((2, n_res, 2, num_head, kd)),
                  2, axis=2)
              v, g = jnp.split(
                  jnp.matmul(x_2d, w_vg).reshape((2, n_res, 2, num_head, vd)),
                  2, axis=2)
              q, k, v, g = q[:, :, 0], k[:, :, 0], v[:, :, 0], g[:, :, 0]
          else:
            w_qk = jnp.concatenate([q_weights, k_weights], axis=1).reshape(
                (c_m, 2 * num_head * kd))
            q, k = jnp.split(
                jnp.matmul(x_2d, w_qk).reshape((2, n_res, 2, num_head, kd)),
                2, axis=2)
            q, k = q[:, :, 0], k[:, :, 0]
            v = jnp.matmul(x_2d, v_weights.reshape((c_m, num_head * vd))).reshape(
                (2, n_res, num_head, vd))
            g = None

          scale = jnp.asarray(kd ** (-0.5), dtype=jnp.float32)
          qf = q.astype(jnp.float32) * scale
          k_diff = k[0].astype(jnp.float32) - k[1].astype(jnp.float32)  # [N, H, kd]
          d_raw = jnp.sum(qf * k_diff[None, ...], axis=-1)  # [2, N, H]

          m0, m1 = valid[:, :, None, None]  # each [N, 1, 1]
          # Two clipped, masked logits give equal weights and zero Q/K gradients.
          logits = jnp.clip(d_raw, -accel.LOGIT_CLIP, accel.LOGIT_CLIP)
          p0 = jnp.where(m0 & m1, jax.nn.sigmoid(logits)[..., None], 0.5)
          v0, v1 = v.astype(jnp.float32)
          blend = (p0 * v0 + (1. - p0) * v1).astype(v.dtype)
          # Select the sole live value directly to avoid BF16 cancellation.
          singleton = jnp.where(m0, v[0], v[1])
          weighted_avg = jnp.where(m0 ^ m1, singleton, blend)

          if c.gating and g is not None:
            weighted_avg = weighted_avg * jax.nn.sigmoid(g + gating_bias)

          o_weights = hk.get_parameter(
              'output_w', shape=(num_head, vd, c_m),
              dtype=norm_act.dtype, init=init)
          o_bias = hk.get_parameter(
              'output_b', shape=(c_m,),
              dtype=norm_act.dtype, init=hk.initializers.Constant(0.0))
          out = jnp.matmul(
              weighted_avg.reshape((2 * n_res, num_head * vd)),
              o_weights.reshape((num_head * vd, c_m))) + o_bias
        from bindcraft._engine.metal import record_kernel_dispatch
        record_kernel_dispatch('msacol_nseq2_collapse')
        return out.reshape((2, n_res, c_m))

    msa_act = jnp.swapaxes(msa_act, -2, -3)
    msa_mask = jnp.swapaxes(msa_mask, -1, -2)

    bias = (1e9 * (msa_mask - 1.))[:, None, None, :]
    assert len(bias.shape) == 4

    msa_act = common_modules.LayerNorm(
        axis=[-1], create_scale=True, create_offset=True, name='query_norm')(
            msa_act)

    attn_mod = Attention(
        c, self.global_config, msa_act.shape[-1], role='msa_col')
    sb_size, sb_low_mem = _resolve_monomer_subbatch(
        self.global_config.subbatch_size,
        self.global_config,
        kind='msa_col',
        n_res=int(msa_act.shape[0]))
    msa_act = mapping.inference_subbatch(
        attn_mod,
        sb_size,
        batched_args=[msa_act, msa_act, bias],
        nonbatched_args=[],
        low_memory=sb_low_mem)

    msa_act = jnp.swapaxes(msa_act, -2, -3)

    return msa_act


class MSAColumnGlobalAttention(hk.Module):
  """MSA per-column global attention.

  Jumper et al. (2021) Suppl. Alg. 19 "MSAColumnGlobalAttention"
  """

  def __init__(self, config, global_config, name='msa_column_global_attention'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self,
               msa_act,
               msa_mask):
    """Builds MSAColumnGlobalAttention module.

    Arguments:
      msa_act: [N_seq, N_res, c_m] MSA representation.
      msa_mask: [N_seq, N_res] mask of non-padded regions.

    Returns:
      Update to msa_act, shape [N_seq, N_res, c_m].
    """
    c = self.config

    assert len(msa_act.shape) == 3
    assert len(msa_mask.shape) == 2
    assert c.orientation == 'per_column'

    if (
        not hk.running_init()
        and msa_act.shape[0] == 1
        and bool(self.global_config.get('fast_kernels', True))
        and accel.fast_kernels_enabled()
    ):
      # Exact N_seq == 1 collapse for GlobalAttention: softmax([logit], axis=-1) == [1.0]
      # identically with zero gradient w.r.t. query_w, key_w, and mask/bias.
      key_dim = c.get('key_dim', int(msa_act.shape[-1]))
      value_dim = c.get('value_dim', int(msa_act.shape[-1]))
      num_head = c.num_head
      assert key_dim % num_head == 0
      assert value_dim % num_head == 0
      value_dim_per_head = value_dim // num_head
      n_res = int(msa_act.shape[1])
      c_m = int(msa_act.shape[2])

      norm_act = common_modules.LayerNorm(
          axis=[-1], create_scale=True, create_offset=True, name='query_norm')(
              msa_act)
      x_2d = norm_act.reshape((n_res, c_m))
      init = (hk.initializers.Constant(0.0)
              if self.global_config.zero_init else glorot_uniform())
      with hk.experimental.name_scope('attention'):
        v_weights = hk.get_parameter(
            'value_w', shape=(c_m, value_dim_per_head),
            dtype=norm_act.dtype, init=glorot_uniform())
        v = jnp.matmul(x_2d, v_weights)  # [N_res, vd]
        o_weights = hk.get_parameter(
            'output_w', shape=(num_head, value_dim_per_head, c_m),
            dtype=norm_act.dtype, init=init)
        o_bias = hk.get_parameter(
            'output_b', shape=(c_m,),
            dtype=norm_act.dtype, init=hk.initializers.Constant(0.0))
        if c.gating:
          gating_weights = hk.get_parameter(
              'gating_w', shape=(c_m, num_head, value_dim_per_head),
              dtype=norm_act.dtype, init=hk.initializers.Constant(0.0))
          gating_bias = hk.get_parameter(
              'gating_b', shape=(num_head, value_dim_per_head),
              dtype=norm_act.dtype, init=hk.initializers.Constant(1.0))
          gate_values = jax.nn.sigmoid(
              jnp.matmul(
                  x_2d, gating_weights.reshape((c_m, num_head * value_dim_per_head))
              ).reshape((n_res, num_head, value_dim_per_head))
              + gating_bias)
          weighted_avg = v[:, None, :] * gate_values
          out = jnp.matmul(
              weighted_avg.reshape((n_res, num_head * value_dim_per_head)),
              o_weights.reshape((num_head * value_dim_per_head, c_m))) + o_bias
        else:
          out = jnp.einsum('qc,hco->qo', v, o_weights) + o_bias
      from bindcraft._engine.metal import record_kernel_dispatch
      record_kernel_dispatch('msacol_global_nseq1_collapse')
      return out.reshape((1, n_res, c_m))

    msa_act = jnp.swapaxes(msa_act, -2, -3)
    msa_mask = jnp.swapaxes(msa_mask, -1, -2)

    bias = (1e9 * (msa_mask - 1.))[:, None, None, :]
    assert len(bias.shape) == 4

    msa_act = common_modules.LayerNorm(
        axis=[-1], create_scale=True, create_offset=True, name='query_norm')(
            msa_act)

    attn_mod = GlobalAttention(
        c, self.global_config, msa_act.shape[-1],
        name='attention')
    # [N_seq, N_res, 1]
    msa_mask = jnp.expand_dims(msa_mask, axis=-1)
    sb_size, sb_low_mem = _resolve_monomer_subbatch(
        self.global_config.subbatch_size,
        self.global_config,
        kind='msa_col_global',
        n_res=int(msa_act.shape[0]))
    msa_act = mapping.inference_subbatch(
        attn_mod,
        sb_size,
        batched_args=[msa_act, msa_act, msa_mask, bias],
        nonbatched_args=[],
        low_memory=sb_low_mem)

    msa_act = jnp.swapaxes(msa_act, -2, -3)

    return msa_act


class TriangleAttention(hk.Module):
  """Triangle Attention.

  Jumper et al. (2021) Suppl. Alg. 13 "TriangleAttentionStartingNode"
  Jumper et al. (2021) Suppl. Alg. 14 "TriangleAttentionEndingNode"
  """

  def __init__(self, config, global_config, name='triangle_attention'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, pair_act, pair_mask, kv_perm=None, *, pre_delta=None,
               return_updated_act=False, tpu_update=None, tpu_residual_add=False, tpu_drop_scale=None):
    """Builds TriangleAttention module.

    Arguments:
      pair_act: [N_res, N_res, c_z] pair activations tensor
      pair_mask: [N_res, N_res] mask of non-padded regions in the tensor.
      kv_perm: Optional [N_res] int32 permutation compacting the key/value axis
        for SM90 cuDNN triangle attention (passed unsharded through subbatching).

    Returns:
      Update to pair_act, shape [N_res, N_res, c_z] (or ``(updated_pair_act, delta)``
      when ``return_updated_act=True``).
    """
    c = self.config

    assert len(pair_act.shape) == 3
    assert len(pair_mask.shape) == 2
    assert c.orientation in ['per_row', 'per_column']

    updated_pair_act = pair_act
    normed_pair_act = None
    nonbatched_bias = None
    init_factor = 1. / jnp.sqrt(int(pair_act.shape[-1]))
    weights = hk.get_parameter(
        'feat_2d_weights',
        shape=(pair_act.shape[-1], c.num_head),
        dtype=pair_act.dtype,
        init=hk.initializers.RandomNormal(stddev=init_factor))
    fused = None
    if pre_delta is None and not hk.running_init():
      fused = tpu.tpu_triangle_ln_bias(
          self.global_config, pair_act, weights, tpu_update, c.orientation == 'per_column')
    if fused is not None:
      updated_pair_act, normed_pair_act, nonbatched_bias = fused
    elif tpu_update is not None:
      updated_pair_act, normed_pair_act = tpu.tpu_pair_boundary(
          pair_act, tpu_update, 'query_norm', transpose_norm_out=c.orientation == 'per_column')
    elif pre_delta is not None:
      use_res_ln = (
          bool(self.global_config.get('fast_kernels', True))
          and accel.fast_kernels_enabled()
          and pair_act.dtype == jnp.bfloat16
      )
      if use_res_ln:
        if metal_engine.metal_native_available():
          if metal_engine.kernels.evo_post_op_enabled():
            with hk.experimental.name_scope('query_norm'):
              ln_scale = hk.get_parameter(
                  'scale', (int(pair_act.shape[-1]),), jnp.float32,
                  init=hk.initializers.Constant(1.0))
              ln_offset = hk.get_parameter(
                  'offset', (int(pair_act.shape[-1]),), jnp.float32,
                  init=hk.initializers.Constant(0.0))
            updated_pair_act, normed_pair_act = metal_engine.kernels.metal_fused_res_ln(
                pair_act, pre_delta, ln_scale, ln_offset,
                jnp.asarray([1e-5], dtype=jnp.float32))
            metal_engine.kernels.record_kernel_dispatch('evo_fused_res_ln')
      if normed_pair_act is None:
        updated_pair_act = pair_act + pre_delta

    if normed_pair_act is not None:
      pair_act = normed_pair_act
      if c.orientation == 'per_column':
        if tpu_update is None and fused is None:
          pair_act = jnp.swapaxes(pair_act, -2, -3)
        pair_mask = jnp.swapaxes(pair_mask, -1, -2)
      bias = (1e9 * (pair_mask - 1.))[:, None, None, :]
      assert len(bias.shape) == 4
    else:
      pair_act = updated_pair_act
      if c.orientation == 'per_column':
        pair_act = jnp.swapaxes(pair_act, -2, -3)
        pair_mask = jnp.swapaxes(pair_mask, -1, -2)

      bias = (1e9 * (pair_mask - 1.))[:, None, None, :]
      assert len(bias.shape) == 4

      pair_act = common_modules.LayerNorm(
          axis=[-1], create_scale=True, create_offset=True, name='query_norm')(
              pair_act)

    if nonbatched_bias is None:
      nonbatched_bias = jnp.einsum('qkc,ch->hqk', pair_act, weights)

    if not hk.running_init() and pair_act.dtype == jnp.bfloat16:
      with remat_policy.tri_attn_checkpoint_scope(self.global_config):
        out = tpu.tpu_triattn_fused_forward(
            self, pair_act, nonbatched_bias, pair_mask,
            x_res=updated_pair_act if tpu_residual_add else None, drop_scale=tpu_drop_scale)
      if out is not None:
        if c.orientation == 'per_column':
          out = jnp.swapaxes(out, 0, 1)
        return (updated_pair_act, out) if return_updated_act else out
    assert not tpu_residual_add, "tpu_residual_add=True requires tpu_triattn_fused_forward to handle the call"

    attn_mod = Attention(
        c, self.global_config, pair_act.shape[-1], role='tri_attn')
    nonbatched_args = (
        [nonbatched_bias] if kv_perm is None else [nonbatched_bias, kv_perm]
    )
    sb_size, sb_low_mem = _resolve_monomer_subbatch(
        self.global_config.subbatch_size,
        self.global_config,
        kind='tri_attn',
        n_res=int(pair_act.shape[0]))
    with remat_policy.tri_attn_checkpoint_scope(self.global_config):
      pair_act = mapping.inference_subbatch(
          attn_mod,
          sb_size,
          batched_args=[pair_act, pair_act, bias],
          nonbatched_args=nonbatched_args,
          low_memory=sb_low_mem)

    if c.orientation == 'per_column':
      pair_act = jnp.swapaxes(pair_act, -2, -3)

    return (updated_pair_act, pair_act) if return_updated_act else pair_act


class MaskedMsaHead(hk.Module):
  """Head to predict MSA at the masked locations.

  The MaskedMsaHead employs a BERT-style objective to reconstruct a masked
  version of the full MSA, based on a linear projection of
  the MSA representation.
  Jumper et al. (2021) Suppl. Sec. 1.9.9 "Masked MSA prediction"
  """

  def __init__(self, config, global_config, name='masked_msa_head'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

    if global_config.multimer_mode:
      self.num_output = len(residue_constants.restypes_with_x_and_gap)
    else:
      self.num_output = config.num_output

  def __call__(self, representations, batch):
    """Builds MaskedMsaHead module.

    Arguments:
      representations: Dictionary of representations, must contain:
        * 'msa': MSA representation, shape [N_seq, N_res, c_m].
      batch: Batch, unused.

    Returns:
      Dictionary containing:
        * 'logits': logits of shape [N_seq, N_res, N_aatype] with
            (unnormalized) log probabilies of predicted aatype at position.
    """
    del batch
    logits = common_modules.Linear(
        self.num_output,
        initializer=utils.final_init(self.global_config),
        name='logits')(
            representations['msa'])
    return dict(logits=logits)

class PredictedLDDTHead(hk.Module):
  """Head to predict the per-residue LDDT to be used as a confidence measure.

  Jumper et al. (2021) Suppl. Sec. 1.9.6 "Model confidence prediction (pLDDT)"
  Jumper et al. (2021) Suppl. Alg. 29 "predictPerResidueLDDT_Ca"
  """

  def __init__(self, config, global_config, name='predicted_lddt_head'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, representations, batch):
    """Builds ExperimentallyResolvedHead module.

    Arguments:
      representations: Dictionary of representations, must contain:
        * 'structure_module': Single representation from the structure module,
             shape [N_res, c_s].
      batch: Batch, unused.

    Returns:
      Dictionary containing :
        * 'logits': logits of shape [N_res, N_bins] with
            (unnormalized) log probabilies of binned predicted lDDT.
    """
    act = utils.ensure_fp32_head_input(representations['structure_module'], self.global_config)

    act = common_modules.LayerNorm(
        axis=[-1],
        create_scale=True,
        create_offset=True,
        name='input_layer_norm')(
            act)

    act = common_modules.Linear(
        self.config.num_channels,
        initializer='relu',
        name='act_0')(
            act)
    act = jax.nn.relu(act)

    act = common_modules.Linear(
        self.config.num_channels,
        initializer='relu',
        name='act_1')(
            act)
    act = jax.nn.relu(act)

    logits = common_modules.Linear(
        self.config.num_bins,
        initializer=utils.final_init(self.global_config),
        name='logits')(
            act)
    # Shape (batch_size, num_res, num_bins)
    return dict(logits=logits)


class PredictedAlignedErrorHead(hk.Module):
  """Head to predict the distance errors in the backbone alignment frames.

  Can be used to compute predicted TM-Score.
  Jumper et al. (2021) Suppl. Sec. 1.9.7 "TM-score prediction"
  """

  def __init__(self, config, global_config,
               name='predicted_aligned_error_head'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, representations, batch):
    """Builds PredictedAlignedErrorHead module.

    Arguments:
      representations: Dictionary of representations, must contain:
        * 'pair': pair representation, shape [N_res, N_res, c_z].
      batch: Batch, unused.

    Returns:
      Dictionary containing:
        * logits: logits for aligned error, shape [N_res, N_res, N_bins].
        * bin_breaks: array containing bin breaks, shape [N_bins - 1].
    """

    act = utils.ensure_fp32_head_input(representations['pair'], self.global_config)

    # Shape (num_res, num_res, num_bins)
    logits = common_modules.Linear(
        self.config.num_bins,
        initializer=utils.final_init(self.global_config),
        name='logits')(act)
    # Shape (num_bins,)
    breaks = jnp.linspace(
        0., self.config.max_error_bin, self.config.num_bins - 1)
    return dict(logits=logits, breaks=breaks)


class ExperimentallyResolvedHead(hk.Module):
  """Predicts if an atom is experimentally resolved in a high-res structure.

  Only trained on high-resolution X-ray crystals & cryo-EM.
  Jumper et al. (2021) Suppl. Sec. 1.9.10 '"Experimentally resolved" prediction'
  """

  def __init__(self, config, global_config,
               name='experimentally_resolved_head'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, representations, batch):
    """Builds ExperimentallyResolvedHead module.

    Arguments:
      representations: Dictionary of representations, must contain:
        * 'single': Single representation, shape [N_res, c_s].
      batch: Batch, unused.

    Returns:
      Dictionary containing:
        * 'logits': logits of shape [N_res, 37],
            log probability that an atom is resolved in atom37 representation,
            can be converted to probability by applying sigmoid.
    """
    logits = common_modules.Linear(
        37,  # atom_exists.shape[-1]
        initializer=utils.final_init(self.global_config),
        name='logits')(representations['single'])
    return dict(logits=logits)


def _layer_norm(axis=-1, name='layer_norm'):
  return common_modules.LayerNorm(
      axis=axis,
      create_scale=True,
      create_offset=True,
      eps=1e-5,
      use_fast_variance=True,
      scale_init=hk.initializers.Constant(1.),
      offset_init=hk.initializers.Constant(0.),
      param_axis=axis,
      name=name)

class TriangleMultiplication(hk.Module):
  """Triangle multiplication layer ("outgoing" or "incoming").
  Jumper et al. (2021) Suppl. Alg. 11 "TriangleMultiplicationOutgoing"
  Jumper et al. (2021) Suppl. Alg. 12 "TriangleMultiplicationIncoming"
  """

  def __init__(self, config, global_config, name='triangle_multiplication'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, left_act, left_mask, *, pre_delta=None, return_updated_act=False,
               fused_gate_post_op=None, tpu_update=None):
    """Builds TriangleMultiplication module.
    Arguments:
      left_act: Pair activations, shape [N_res, N_res, c_z]
      left_mask: Pair mask, shape [N_res, N_res].
    Returns:
      Outputs, same shape/type as left_act (or ``(updated_left_act, delta)`` when
      ``return_updated_act=True``).
    """

    if tpu_update is not None:
      fused = self.config.fuse_projection_weights
      updated, normalized = tpu.tpu_pair_boundary(
          left_act, tpu_update, 'left_norm_input' if fused else 'layer_norm_input')
      multiply = self._fused_triangle_multiplication if fused else self._triangle_multiplication
      return updated, multiply(normalized, left_mask, normalized=True)

    if self.global_config.get('fast_kernels', True):
      if pre_delta is not None or return_updated_act or fused_gate_post_op is not None:
        if metal_engine.metal_native_available() and accel.fast_kernels_enabled():
          fast = metal_engine.kernels.metal_tri_mul_forward(
              self,
              left_act,
              left_mask,
              pre_delta=pre_delta,
              return_updated_act=return_updated_act,
              fused_gate_post_op=fused_gate_post_op,
          )
          if fast is not None:
            return fast
      else:
        fast = accel.fast_tri_mul_forward(self, left_act, left_mask)
        if fast is not None:
          return fast

    updated_left_act = left_act if pre_delta is None else (left_act + pre_delta)
    if self.config.fuse_projection_weights:
      delta = self._fused_triangle_multiplication(updated_left_act, left_mask)
    else:
      delta = self._triangle_multiplication(updated_left_act, left_mask)
    return (updated_left_act, delta) if return_updated_act else delta

  @hk.transparent
  def _triangle_multiplication(self, left_act, left_mask, *, normalized=False):
    """Implementation of TriangleMultiplication used in AF2 and AF-M<2.3."""
    c = self.config
    gc = self.global_config

    mask = left_mask[..., None]

    act = left_act if normalized else common_modules.LayerNorm(
        axis=[-1], create_scale=True, create_offset=True, name='layer_norm_input')(left_act)
    input_act = act
    output_channel = int(input_act.shape[-1])
    c_mid = int(c.num_intermediate_channel)

    left_projection = common_modules.Linear(
        c.num_intermediate_channel,
        name='left_projection')
    left_proj_act = mask * left_projection(act)

    right_projection = common_modules.Linear(
        c.num_intermediate_channel,
        name='right_projection')
    right_proj_act = mask * right_projection(act)

    left_gate_values = jax.nn.sigmoid(common_modules.Linear(
        c.num_intermediate_channel,
        bias_init=1.,
        initializer=utils.final_init(gc),
        name='left_gate')(act))

    right_gate_values = jax.nn.sigmoid(common_modules.Linear(
        c.num_intermediate_channel,
        bias_init=1.,
        initializer=utils.final_init(gc),
        name='right_gate')(act))

    left_proj_act *= left_gate_values
    right_proj_act *= right_gate_values

    # "Outgoing" edges equation: 'ikc,jkc->ijc'
    # "Incoming" edges equation: 'kjc,kic->ijc'
    # Note on the Suppl. Alg. 11 & 12 notation:
    # For the "outgoing" edges, a = left_proj_act and b = right_proj_act
    # For the "incoming" edges, it's swapped:
    #   b = left_proj_act and a = right_proj_act
    act = jnp.einsum(c.equation, left_proj_act, right_proj_act)

    act = common_modules.LayerNorm(
        axis=[-1],
        create_scale=True,
        create_offset=True,
        name='center_layer_norm')(
            act)

    act = common_modules.Linear(
        output_channel,
        initializer=utils.final_init(gc),
        name='output_projection')(act)

    gate_values = jax.nn.sigmoid(common_modules.Linear(
        output_channel,
        bias_init=1.,
        initializer=utils.final_init(gc),
        name='gating_linear')(input_act))
    act *= gate_values

    return act

  @hk.transparent
  def _cueq_triangle_multiplication(self, left_act, left_mask):
    """The fused update evaluated by cuEquivariance's kernel instead of by XLA.

    The parameters are fetched under the same name scopes the stock path defines, so the AF2
    checkpoint binds identically and Haiku's layer_stack still maps them. Each scope is
    entered exactly once -- re-entering one would auto-uniquify the name and lose the weights.
    """
    channels = int(left_act.shape[-1])
    intermediate = int(self.config.num_intermediate_channel)
    dtype = left_act.dtype

    def scope(name, *specification, param_dtype=dtype):
      with hk.experimental.name_scope(name):
        return {field: hk.get_parameter(field, shape, param_dtype, init=initializer)
                for field, shape, initializer in specification}

    norm_dtype = jnp.float32 if dtype == jnp.bfloat16 else dtype
    ones, zeros = hk.initializers.Constant(1.0), hk.initializers.Constant(0.0)
    parameters = {
        'left_norm_input': scope('left_norm_input', ('scale', (channels,), ones), ('offset', (channels,), zeros), param_dtype=norm_dtype),
        'projection': scope('projection', ('weights', (channels, 2 * intermediate), zeros), ('bias', (2 * intermediate,), zeros)),
        'gate': scope('gate', ('weights', (channels, 2 * intermediate), zeros), ('bias', (2 * intermediate,), ones)),
        'center_norm': scope('center_norm', ('scale', (intermediate,), ones), ('offset', (intermediate,), zeros), param_dtype=norm_dtype),
        'output_projection': scope('output_projection', ('weights', (intermediate, channels), zeros), ('bias', (channels,), zeros)),
        'gating_linear': scope('gating_linear', ('weights', (channels, channels), zeros), ('bias', (channels,), ones)),
    }
    return accel.fused_triangle_multiplicative_update(
        left_act, left_mask.astype(dtype), parameters, outgoing=self.config.equation == 'ikc,jkc->ijc')

  @hk.transparent
  def _fused_triangle_multiplication(self, left_act, left_mask, *, normalized=False):
    """TriangleMultiplication with fused projection weights."""
    mask = left_mask[..., None]
    c = self.config
    gc = self.global_config

    if (int(c.num_intermediate_channel) == int(left_act.shape[-1])
        and cuda_fallback.should_use_cueq_tri_mul(
            int(left_act.shape[0]),
            gc,
            fast_kernels_enabled=bool(gc.get('fast_kernels', True)),
        )):
      return self._cueq_triangle_multiplication(left_act, left_mask)

    if not normalized:
      left_act = _layer_norm(axis=-1, name='left_norm_input')(left_act)
    output_channel = int(left_act.shape[-1])
    c_mid = int(c.num_intermediate_channel)

    # Both left and right projections are fused into projection.
    projection = common_modules.Linear(
        2*c.num_intermediate_channel, name='projection')
    proj_act = mask * projection(left_act)

    # Both left + right gate are fused into gate_values.
    gate_values = common_modules.Linear(
        2 * c.num_intermediate_channel,
        name='gate',
        bias_init=1.,
        initializer=utils.final_init(gc))(left_act)
    proj_act *= jax.nn.sigmoid(gate_values)

    left_proj_act = proj_act[:, :, :c.num_intermediate_channel]
    right_proj_act = proj_act[:, :, c.num_intermediate_channel:]
    act = jnp.einsum(c.equation, left_proj_act, right_proj_act)

    act = _layer_norm(axis=-1, name='center_norm')(act)

    act = common_modules.Linear(
        output_channel,
        initializer=utils.final_init(gc),
        name='output_projection')(act)

    gate_values = common_modules.Linear(
        output_channel,
        bias_init=1.,
        initializer=utils.final_init(gc),
        name='gating_linear')(left_act)
    act *= jax.nn.sigmoid(gate_values)

    return act


class DistogramHead(hk.Module):
  """Head to predict a distogram.

  Jumper et al. (2021) Suppl. Sec. 1.9.8 "Distogram prediction"
  """

  def __init__(self, config, global_config, name='distogram_head'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, representations, batch):
    """Builds DistogramHead module.

    Arguments:
      representations: Dictionary of representations, must contain:
        * 'pair': pair representation, shape [N_res, N_res, c_z].
      batch: Batch, unused.

    Returns:
      Dictionary containing:
        * logits: logits for distogram, shape [N_res, N_res, N_bins].
        * bin_breaks: array containing bin breaks, shape [N_bins - 1,].
    """
    act = utils.ensure_fp32_head_input(representations['pair'], self.global_config)
    half_logits = common_modules.Linear(
        self.config.num_bins,
        initializer=utils.final_init(self.global_config),
        name='half_logits')(act)

    logits = half_logits + jnp.swapaxes(half_logits, -2, -3)
    breaks = jnp.linspace(self.config.first_break, self.config.last_break,
                          self.config.num_bins - 1)

    return dict(logits=logits, bin_edges=breaks)


class OuterProductMean(hk.Module):
  """Computes mean outer product.

  Jumper et al. (2021) Suppl. Alg. 10 "OuterProductMean"
  """

  def __init__(self,
               config,
               global_config,
               num_output_channel,
               name='outer_product_mean'):
    super().__init__(name=name)
    self.global_config = global_config
    self.config = config
    self.num_output_channel = num_output_channel

  def __call__(self, act, mask, opm_inv_norm=None, *, tpu_residual=None, tpu_drop_scale=None):
    """Builds OuterProductMean module.

    Arguments:
      act: MSA representation, shape [N_seq, N_res, c_m].
      mask: MSA mask, shape [N_seq, N_res].

    Returns:
      Update to pair representation, shape [N_res, N_res, c_z].
    """
    gc = self.global_config
    c = self.config

    mosaic = tpu.can_use_pallas_opm_epilogue(
        gc, act, mask, c.num_outer_channel, self.num_output_channel)
    if gc.get('fast_kernels', True) and not mosaic:
      fast = accel.fast_opm_forward(self, act, mask, opm_inv_norm=opm_inv_norm)
      if fast is not None:
        return fast
    if getattr(mask, 'dtype', None) == jnp.bool_:
      mask = mask.astype(jnp.float32)

    mask = mask[..., None]
    projection_mask = mask.astype(act.dtype) if mosaic else mask
    act = common_modules.LayerNorm([-1], True, True, name='layer_norm_input')(act)

    left_act = projection_mask * common_modules.Linear(
        c.num_outer_channel,
        initializer='linear',
        name='left_projection')(
            act)

    right_act = projection_mask * common_modules.Linear(
        c.num_outer_channel,
        initializer='linear',
        name='right_projection')(
            act)

    if gc.zero_init:
      init_w = hk.initializers.Constant(0.0)
    else:
      init_w = hk.initializers.VarianceScaling(scale=2., mode='fan_in')

    output_w = hk.get_parameter(
        'output_w',
        shape=(c.num_outer_channel, c.num_outer_channel,
               self.num_output_channel),
        dtype=act.dtype,
        init=init_w)
    output_b = hk.get_parameter(
        'output_b', shape=(self.num_output_channel,),
        dtype=act.dtype,
        init=hk.initializers.Constant(0.0))

    if mosaic:
      return tpu.tpu_opm_epilogue_forward(
          left_act, right_act, output_w, output_b, mask, opm_inv_norm,
          x_res=tpu_residual, drop_scale=tpu_drop_scale)

    def compute_chunk(left_act):
      # This is equivalent to
      #
      # act = jnp.einsum('abc,ade->dceb', left_act, right_act)
      # act = jnp.einsum('dceb,cef->bdf', act, output_w) + output_b
      #
      # but faster.
      left_act = jnp.transpose(left_act, [0, 2, 1])
      act = jnp.einsum('acb,ade->dceb', left_act, right_act)
      act = jnp.einsum('dceb,cef->dbf', act, output_w) + output_b
      return jnp.transpose(act, [1, 0, 2])

    sb_size, sb_low_mem = _resolve_monomer_subbatch(
        c.chunk_size,
        gc,
        kind='opm',
        n_res=int(left_act.shape[1]))
    if not sb_low_mem:
      act = compute_chunk(left_act)
    else:
      act = mapping.inference_subbatch(
          compute_chunk,
          sb_size,
          batched_args=[left_act],
          nonbatched_args=[],
          low_memory=True,
          input_subbatch_dim=1,
          output_subbatch_dim=0)

    epsilon = 1e-3
    norm = jnp.einsum('abc,adc->bdc', mask, mask)
    act /= epsilon + norm

    return act

def dgram_from_positions(positions, num_bins, min_bin, max_bin):
  """Compute distogram from amino acid positions.
  Arguments:
    positions: [N_res, 3] Position coordinates.
    num_bins: The number of bins in the distogram.
    min_bin: The left edge of the first bin.
    max_bin: The left edge of the final bin. The final bin catches
        everything larger than `max_bin`.
  Returns:
    Distogram with the specified number of bins.
  """
  def squared_difference(x, y):
    return jnp.square(x - y)

  lower_breaks = jnp.linspace(min_bin, max_bin, num_bins)
  lower_breaks = jnp.square(lower_breaks)
  upper_breaks = jnp.concatenate([lower_breaks[1:],jnp.array([1e8], dtype=jnp.float32)], axis=-1)
  dist2 = jnp.sum(
      squared_difference(
          jnp.expand_dims(positions, axis=-2),
          jnp.expand_dims(positions, axis=-3)),
      axis=-1, keepdims=True)

  return ((dist2 > lower_breaks).astype(jnp.float32) * (dist2 < upper_breaks).astype(jnp.float32))

def dgram_from_positions_soft(positions, num_bins, min_bin, max_bin, temp=2.0):
  '''soft positions to dgram converter'''
  lower_breaks = jnp.append(-1e8,jnp.linspace(min_bin, max_bin, num_bins))
  upper_breaks = jnp.append(lower_breaks[1:],1e8)
  dist = jnp.sqrt(jnp.square(positions[...,:,None,:] - positions[...,None,:,:]).sum(-1,keepdims=True) + 1e-8)
  o = jax.nn.sigmoid((dist - lower_breaks)/temp) * jax.nn.sigmoid((upper_breaks - dist)/temp)
  o = o/(o.sum(-1,keepdims=True) + 1e-8)
  return o[...,1:]

def pseudo_beta_fn(aatype, all_atom_positions, all_atom_mask):
  """Create pseudo beta features."""
  
  ca_idx = residue_constants.atom_order['CA']
  cb_idx = residue_constants.atom_order['CB']

  is_gly = jnp.equal(aatype, residue_constants.restype_order['G'])
  is_gly_tile = jnp.tile(is_gly[..., None], [1] * len(is_gly.shape) + [3])
  pseudo_beta = jnp.where(is_gly_tile, all_atom_positions[..., ca_idx, :], all_atom_positions[..., cb_idx, :])

  if all_atom_mask is not None:
    pseudo_beta_mask = jnp.where(is_gly, all_atom_mask[..., ca_idx], all_atom_mask[..., cb_idx])
    pseudo_beta_mask = pseudo_beta_mask.astype(jnp.float32)
    return pseudo_beta, pseudo_beta_mask
  else:
    return pseudo_beta

class EvoformerIteration(hk.Module):
  """Single iteration (block) of Evoformer stack.
  Jumper et al. (2021) Suppl. Alg. 6 "EvoformerStack" lines 2-10
  """

  def __init__(self, config, global_config, is_extra_msa,
               name='evoformer_iteration'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config
    self.is_extra_msa = is_extra_msa

  def __call__(self, activations, masks, use_dropout, safe_key=None, kv_perm=None):
    """Builds EvoformerIteration module.

    Arguments:
      activations: Dictionary containing activations:
        * 'msa': MSA activations, shape [N_seq, N_res, c_m].
        * 'pair': pair activations, shape [N_res, N_res, c_z].
      masks: Dictionary of masks:
        * 'msa': MSA mask, shape [N_seq, N_res].
        * 'pair': pair mask, shape [N_res, N_res].
      safe_key: prng.SafeKey encapsulating rng key.

    Returns:
      Outputs, same shape/type as act.
    """
    c = self.config
    gc = self.global_config

    msa_act, pair_act = activations['msa'], activations['pair']
    skip_all_dropout = (
        prng.should_skip_dropout(None, gc, use_dropout)
        and not hk.running_init()
    )

    if safe_key is None:
      safe_key = None if skip_all_dropout else prng.SafeKey(hk.next_rng_key())

    msa_mask, pair_mask = masks['msa'], masks['pair']

    dropout_wrapper_fn = functools.partial(
        dropout_wrapper,
        global_config=gc,
        use_dropout=use_dropout)

    inner_remat_mode = (
        'none' if self.is_extra_msa else remat_policy.active_inner_remat_mode(gc)
    )

    def _submod_dropout_wrapper(submod_name, module, input_act, mask, safe_key, output_act=None, **kwargs):
      if remat_policy.should_remat_submodule(submod_name, inner_remat_mode):
        def _rematted(inp, msk, sk, out_act, kw):
          return dropout_wrapper_fn(
              module, inp, msk, safe_key=sk, output_act=out_act, **kw)
        return hk.remat(_rematted, prevent_cse=remat_policy.active_inner_prevent_cse(gc))(
            input_act, mask, safe_key, output_act, kwargs
        )
      return dropout_wrapper_fn(
          module, input_act, mask, safe_key=safe_key, output_act=output_act, **kwargs)

    safe_key, *sub_keys = prng.safe_split(safe_key, 10, skip=skip_all_dropout)
    sub_keys = iter(sub_keys)

    use_pair_seams = False
    use_res_ln = False
    opm_skip_drop = prng.should_skip_dropout(
        getattr(c.outer_product_mean, 'dropout_rate', 0.0), gc, use_dropout)
    if (
        not hk.running_init()
        and bool(gc.get('fast_kernels', True))
        and accel.fast_kernels_enabled()
        and pair_act.ndim == 3
        and pair_act.dtype == jnp.bfloat16
        and not bool(gc.get('use_cueq', False))
    ):
      if metal_engine.metal_native_available():
        use_pair_seams = (
            inner_remat_mode == 'none'
            and metal_engine.post.drop_res_add_ln_enabled()
        )
        use_res_ln = skip_all_dropout and metal_engine.kernels.evo_post_op_enabled()
    can_defer_opm = (
        not c.outer_product_mean.first
        or (self.is_extra_msa and bool(gc.get('empty_extra_msa', False)) and not hk.running_init())
    )
    defer_opm_add = can_defer_opm and (use_res_ln or (use_pair_seams and opm_skip_drop))

    tpu_defer = (tpu.tpu_deferred_pair_updates(gc, pair_act, c, use_dropout)
                 if inner_remat_mode == 'none' else ())
    resident = (tpu.tpu_resident_trimul_inputs(gc, pair_act, pair_mask, c, use_dropout)
                if inner_remat_mode == 'none' and not use_res_ln else None)
    defer_opm = defer_opm_add or (resident is None and 'outer_product_mean' in tpu_defer)
    pending_pair_delta = None
    if self.is_extra_msa and gc.get('empty_extra_msa', False) and not hk.running_init():
      # Mathematically identical specialization when extra_msa_mask == 0 everywhere:
      # skip dead MSA attention/transition while preserving exact RNG advancement and
      # each layer's OPM output_b / 1e-3 residual contribution.
      opm_key = next(sub_keys) if c.outer_product_mean.first else None
      next(sub_keys)  # msa_row_attention_with_pair_bias
      next(sub_keys)  # msa_column_global_attention
      next(sub_keys)  # msa_transition
      if not c.outer_product_mean.first:
        opm_key = next(sub_keys)
      with hk.experimental.name_scope('outer_product_mean'):
        output_b = hk.get_parameter(
            'output_b',
            shape=(int(pair_act.shape[-1]),),
            dtype=pair_act.dtype,
            init=hk.initializers.Constant(0.0))
      opm_denom = jnp.asarray(1e-3, dtype=msa_mask.dtype)
      opm_residual = jnp.broadcast_to(
          (output_b / opm_denom).astype(pair_act.dtype), pair_act.shape)
      opm_rate = getattr(c.outer_product_mean, 'dropout_rate', 0.0)
      if not prng.should_skip_dropout(opm_rate, gc, use_dropout):
        if c.outer_product_mean.shared_dropout:
          opm_broadcast = 0 if c.outer_product_mean.orientation == 'per_row' else 1
        else:
          opm_broadcast = None
        opm_residual = apply_dropout(
            tensor=opm_residual,
            safe_key=opm_key,
            rate=jnp.where(use_dropout, c.outer_product_mean.dropout_rate, 0),
            broadcast_dim=opm_broadcast)
      if defer_opm:
        pending_pair_delta = opm_residual
      else:
        pair_act = pair_act + opm_residual
    else:
      outer_module = OuterProductMean(
          config=c.outer_product_mean,
          global_config=self.global_config,
          num_output_channel=int(pair_act.shape[-1]),
          name='outer_product_mean')
      if c.outer_product_mean.first:
        if defer_opm:
          next(sub_keys)
          pending_pair_delta = outer_module(msa_act, msa_mask, opm_inv_norm=masks.get('opm_inv_norm'))
        else:
          pair_act = _submod_dropout_wrapper(
              'outer_product_mean',
              outer_module,
              msa_act,
              msa_mask,
              safe_key=next(sub_keys),
              output_act=pair_act,
              opm_inv_norm=masks.get('opm_inv_norm'))

      use_msa_pass = (
          pending_pair_delta is None
          and not hk.running_init()
          and bool(gc.get('fast_kernels', True))
          and accel.fast_kernels_enabled()
          and pair_act.dtype == jnp.bfloat16
          and tpu.tpu_ln_proj_bias_passthrough_enabled()
          and tpu.tpu_ln_proj_bias_enabled(
              gc, pair_act, c.msa_row_attention_with_pair_bias.num_head, msa_row=True)
      )
      msa_res = dropout_wrapper_fn(
          MSARowAttentionWithPairBias(
              c.msa_row_attention_with_pair_bias, gc,
              name='msa_row_attention_with_pair_bias'),
          msa_act,
          msa_mask,
          safe_key=next(sub_keys),
          pair_act=pair_act if pending_pair_delta is None else (pair_act + pending_pair_delta),
          **({'return_pair_passthrough': True} if use_msa_pass else {}))
      if use_msa_pass:
        pair_act, msa_act = msa_res
      else:
        msa_act = msa_res

      if not self.is_extra_msa:
        attn_mod = MSAColumnAttention(
            c.msa_column_attention, gc, name='msa_column_attention')
      else:
        attn_mod = MSAColumnGlobalAttention(
            c.msa_column_attention, gc, name='msa_column_global_attention')
      msa_act = dropout_wrapper_fn(
          attn_mod,
          msa_act,
          msa_mask,
          safe_key=next(sub_keys))

      msa_act = _submod_dropout_wrapper(
          'msa_transition',
          Transition(c.msa_transition, gc, name='msa_transition'),
          msa_act,
          msa_mask,
          safe_key=next(sub_keys))

      if not c.outer_product_mean.first:
        if defer_opm:
          next(sub_keys)
          pending_pair_delta = outer_module(msa_act, msa_mask, opm_inv_norm=masks.get('opm_inv_norm'))
        else:
          pair_act = _submod_dropout_wrapper(
              'outer_product_mean',
              outer_module,
              msa_act,
              msa_mask,
              safe_key=next(sub_keys),
              output_act=pair_act,
              opm_inv_norm=masks.get('opm_inv_norm'))

    if use_pair_seams:
      from types import SimpleNamespace

      def _evo_skip(cfg):
        return prng.should_skip_dropout(getattr(cfg, 'dropout_rate', 0.0), gc, use_dropout)

      def _run_evo_tm(tm_name, tm_cfg, cur_act, pending, sk):
        tm_spec = SimpleNamespace(config=tm_cfg, global_config=gc, name=tm_name)
        out = metal_engine.post.metal_tri_mul_seam(
            tm_spec, cur_act, pair_mask, pending, sk, use_dropout, skip_drop=_evo_skip(tm_cfg))
        if out is not None:
          return out
        flushed = metal_engine.post.materialize_pair_seam(cur_act, pending)
        mod = TriangleMultiplication(tm_cfg, gc, name=tm_name)
        return flushed, metal_engine.post.make_drop_seam(
            mod(flushed, pair_mask), None, False, sk,
            getattr(tm_cfg, 'dropout_rate', 0.0), use_dropout,
            skip_drop=_evo_skip(tm_cfg),
            orientation=str(tm_cfg.orientation),
            shared_dropout=bool(tm_cfg.shared_dropout))

      pending = (
          metal_engine.post.make_res_seam(pending_pair_delta)
          if pending_pair_delta is not None
          else None
      )
      pair_act, pending = _run_evo_tm(
          'triangle_multiplication_outgoing', c.triangle_multiplication_outgoing,
          pair_act, pending, next(sub_keys))
      pair_act, pending = _run_evo_tm(
          'triangle_multiplication_incoming', c.triangle_multiplication_incoming,
          pair_act, pending, next(sub_keys))
      pair_act, pending = metal_engine.metal_tri_attn_seam(
          SimpleNamespace(config=c.triangle_attention_starting_node, global_config=gc,
                          name='triangle_attention_starting_node'),
          pair_act, pair_mask, pending, next(sub_keys), use_dropout,
          skip_drop=_evo_skip(c.triangle_attention_starting_node), kv_perm=kv_perm)
      pair_act, pending = metal_engine.metal_tri_attn_seam(
          SimpleNamespace(config=c.triangle_attention_ending_node, global_config=gc,
                          name='triangle_attention_ending_node'),
          pair_act, pair_mask, pending, next(sub_keys), use_dropout,
          skip_drop=_evo_skip(c.triangle_attention_ending_node), kv_perm=kv_perm)
      pt_key = next(sub_keys)
      if _evo_skip(c.pair_transition):
        pt_spec = SimpleNamespace(config=c.pair_transition, global_config=gc, name='pair_transition')
        pair_act = metal_engine.metal_pair_transition_seam(pt_spec, pair_act, pair_mask, pending)
      else:
        pair_act = metal_engine.post.materialize_pair_seam(pair_act, pending)
        pt_mod = Transition(c.pair_transition, gc, name='pair_transition')
        pair_act = dropout_wrapper_fn(pt_mod, pair_act, pair_mask, safe_key=pt_key)
    elif use_res_ln:
      next(sub_keys)
      pair_act, pending_pair_delta = TriangleMultiplication(
          c.triangle_multiplication_outgoing, gc,
          name='triangle_multiplication_outgoing')(
              pair_act, pair_mask, pre_delta=pending_pair_delta, return_updated_act=True)
      next(sub_keys)
      pair_act, pending_pair_delta = TriangleMultiplication(
          c.triangle_multiplication_incoming, gc,
          name='triangle_multiplication_incoming')(
              pair_act, pair_mask, pre_delta=pending_pair_delta, return_updated_act=True)
      next(sub_keys)
      pair_act, pending_pair_delta = TriangleAttention(
          c.triangle_attention_starting_node, gc,
          name='triangle_attention_starting_node')(
              pair_act, pair_mask, pre_delta=pending_pair_delta, return_updated_act=True)
      next(sub_keys)
      pair_act, pending_pair_delta = TriangleAttention(
          c.triangle_attention_ending_node, gc,
          name='triangle_attention_ending_node')(
              pair_act, pair_mask, pre_delta=pending_pair_delta, return_updated_act=True)
      next(sub_keys)
      if metal_engine.post.pair_trans_addres_enabled():
        from types import SimpleNamespace
        pt_spec = SimpleNamespace(config=c.pair_transition, global_config=gc, name='pair_transition')
        pair_act = metal_engine.metal_pair_transition_seam(
            pt_spec, pair_act, pair_mask, metal_engine.post.make_res_seam(pending_pair_delta))
      else:
        pt_mod = Transition(c.pair_transition, gc, name='pair_transition')
        pair_act, pt_delta = pt_mod(
            pair_act, pair_mask, pre_delta=pending_pair_delta, return_updated_act=True)
        pair_act = pair_act + pt_delta
    else:
      tpu_pending = None if pending_pair_delta is None else (pending_pair_delta, None)

      def _submod_residual(submod_name, make_module, input_act, mask, safe_key, **kwargs):
        nonlocal tpu_pending
        if tpu_pending is not None or submod_name in tpu_defer:
          updated, tpu_pending = tpu.tpu_pair_step(
              make_module(), input_act, mask, safe_key, use_dropout, tpu_pending,
              submod_name in tpu_defer, **kwargs)
          return updated
        return _submod_dropout_wrapper(submod_name, make_module(), input_act, mask, safe_key=safe_key, **kwargs)

      res = None
      if resident is not None:
        # The resident pair owns both input norms, both dropouts and both adds.
        res = tpu.tpu_resident_trimul_forward(
            gc, pair_act, pair_mask, c, resident, sub_keys, use_dropout)
      if res is not None:
        pair_act = res
      else:
        pair_act = remat_policy.maybe_tag_pair_boundary(pair_act, gc, 'pre_tm_out')
        pair_act = _submod_residual(
            'triangle_multiplication_outgoing',
            lambda: TriangleMultiplication(c.triangle_multiplication_outgoing, gc,
                                           name='triangle_multiplication_outgoing'),
            pair_act,
            pair_mask,
            safe_key=next(sub_keys))
        pair_act = remat_policy.maybe_tag_pair_boundary(pair_act, gc, 'post_tm_out')
        pair_act = _submod_residual(
            'triangle_multiplication_incoming',
            lambda: TriangleMultiplication(c.triangle_multiplication_incoming, gc,
                                           name='triangle_multiplication_incoming'),
            pair_act,
            pair_mask,
            safe_key=next(sub_keys))
      pair_act = remat_policy.maybe_tag_pair_boundary(pair_act, gc, 'post_tm_in')

      pair_act = _submod_residual(
          'triangle_attention_starting_node',
          lambda: TriangleAttention(c.triangle_attention_starting_node, gc,
                                    name='triangle_attention_starting_node'),
          pair_act,
          pair_mask,
          safe_key=next(sub_keys),
          kv_perm=kv_perm)
      pair_act = remat_policy.maybe_tag_pair_boundary(pair_act, gc, 'post_ta_start')
      pair_act = _submod_residual(
          'triangle_attention_ending_node',
          lambda: TriangleAttention(c.triangle_attention_ending_node, gc,
                                    name='triangle_attention_ending_node'),
          pair_act,
          pair_mask,
          safe_key=next(sub_keys),
          kv_perm=kv_perm)
      pair_act = remat_policy.maybe_tag_pair_boundary(pair_act, gc, 'post_ta_end')

      pt_key = next(sub_keys)
      if (
          not hk.running_init()
          and bool(gc.get('fast_kernels', True))
          and accel.fast_kernels_enabled()
          and pair_act.ndim == 3
          and pair_act.dtype == jnp.bfloat16
          and not bool(gc.get('use_cueq', False))
          and inner_remat_mode == 'none'
          and prng.should_skip_dropout(getattr(c.pair_transition, 'dropout_rate', 0.0), gc, use_dropout)
      ):
        if metal_engine.metal_native_available():
          if metal_engine.post.pair_trans_addres_enabled():
            from types import SimpleNamespace
            pt_spec = SimpleNamespace(config=c.pair_transition, global_config=gc, name='pair_transition')
            pair_act = metal_engine.metal_pair_transition_seam(pt_spec, pair_act, pair_mask, None)
          else:
            pair_act = _submod_dropout_wrapper(
                'pair_transition',
                Transition(c.pair_transition, gc, name='pair_transition'),
                pair_act,
                pair_mask,
                safe_key=pt_key)
        else:
          pair_act = _submod_dropout_wrapper(
              'pair_transition',
              Transition(c.pair_transition, gc, name='pair_transition'),
              pair_act,
              pair_mask,
              safe_key=pt_key)
      else:
        pair_act = _submod_dropout_wrapper(
            'pair_transition',
            Transition(c.pair_transition, gc, name='pair_transition'),
            pair_act,
            pair_mask,
            safe_key=pt_key)

    return {'msa': msa_act, 'pair': pair_act}


def _is_training_flag_active(*flags) -> bool:
  """Return True if any training flag is truthy OR a dynamic JAX tracer (fail closed)."""
  for flag in flags:
    if flag is None or flag is False:
      continue
    if isinstance(flag, jax.core.Tracer):
      return True
    if isinstance(flag, (bool, np.bool_, int, float, np.integer, np.floating)):
      if bool(flag):
        return True
      continue
    try:
      if bool(np.any(np.asarray(flag))):
        return True
    except Exception:
      return True
  return False


def _extract_haiku_subparams(child_name: str):
  """Extract current Haiku frame params under ``<current_scope>/<child_name>`` re-rooted at ``<child_name>``."""
  try:
    from haiku._src import base as hk_base
    frame = hk_base.current_frame()
    cur_params = getattr(frame, 'params', None)
    if cur_params is None:
      return None
    cur_name = hk.experimental.current_name()
    full_prefix = f'{cur_name}/{child_name}' if cur_name and cur_name != '~' else child_name
    strip_len = len(cur_name) + 1 if cur_name and cur_name != '~' else 0
    prefix_slash = full_prefix + '/'
    sub = {}
    for mod_name, mod_params in cur_params.items():
      if mod_name == full_prefix or mod_name.startswith(prefix_slash):
        rel = mod_name[strip_len:] if strip_len else mod_name
        sub[rel] = mod_params
    return sub if sub else None
  except Exception:
    return None


class EmbeddingsAndEvoformer(hk.Module):
  """Embeds the input data and runs Evoformer.

  Produces the MSA, single and pair representations.
  Jumper et al. (2021) Suppl. Alg. 2 "Inference" line 5-18
  """

  def __init__(self, config, global_config, name='evoformer'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, batch, safe_key=None, *, is_training=False):

    c = self.config
    gc = self.global_config
    dtype = jnp.bfloat16 if gc.bfloat16 else jnp.float32
    effective_is_training = _is_training_flag_active(
        is_training, batch.get('is_training', False), gc.get('is_training', False)
    )
    skip_all_dropout = (
        prng.should_skip_dropout(None, gc, batch.get('use_dropout', False))
        and not hk.running_init()
    )

    if safe_key is None:
      safe_key = None if skip_all_dropout else prng.SafeKey(hk.next_rng_key())
    
    with utils.bfloat16_context():

      # Embed clustered MSA.
      # Jumper et al. (2021) Suppl. Alg. 2 "Inference" line 5
      # Jumper et al. (2021) Suppl. Alg. 3 "InputEmbedder"

      msa_feat = batch['msa_feat'].astype(dtype)
      target_feat = jnp.pad(batch["target_feat"].astype(dtype),[[0,0],[1,1]])
      preprocess_1d = common_modules.Linear(c.msa_channel, name='preprocess_1d')(target_feat)
      preprocess_msa = common_modules.Linear(c.msa_channel, name='preprocess_msa')(msa_feat)
      msa_activations = preprocess_1d[None] + preprocess_msa

      left_single = common_modules.Linear(c.pair_channel, name='left_single')(target_feat)
      right_single = common_modules.Linear(c.pair_channel, name='right_single')(target_feat)
      pair_activations = left_single[:, None] + right_single[None]

      mask_2d = batch['seq_mask'][:, None] * batch['seq_mask'][None, :]
      mask_2d = mask_2d.astype(dtype)
      tri_attn_kv_perm = (
          batch.get('tri_attn_kv_perm')
          if gc.get('tri_attn_kv_perm_enabled', False)
          else None
      )

      # Inject previous outputs for recycling.
      # Jumper et al. (2021) Suppl. Alg. 2 "Inference" line 6
      # Jumper et al. (2021) Suppl. Alg. 32 "RecyclingEmbedder"

      if gc.use_dgram:
        # use predicted distogram input (from Sergey)
        dgram = jax.nn.softmax(batch["prev_dgram"])
        dgram_map = jax.nn.one_hot(jnp.repeat(jnp.append(0,jnp.arange(15)),4),15).at[:,0].set(0)
        dgram = dgram @ dgram_map

      else:
        # use predicted position input
        prev_pseudo_beta = pseudo_beta_fn(batch['aatype'], batch['prev_pos'], None)
        if c.backprop_dgram:
          dgram = dgram_from_positions_soft(prev_pseudo_beta, temp=c.backprop_dgram_temp, **c.prev_pos)
        else:
          dgram = dgram_from_positions(prev_pseudo_beta, **c.prev_pos)    
      dgram = dgram.astype(dtype)    
      pair_activations += common_modules.Linear(c.pair_channel, name='prev_pos_linear')(dgram)

      if c.recycle_features:
        if 'prev_msa_first_row' in batch:
          prev_msa_first_row = common_modules.LayerNorm(
            axis=[-1], create_scale=True, create_offset=True,
            name='prev_msa_first_row_norm')(batch['prev_msa_first_row']).astype(dtype)
          msa_activations = msa_activations.at[0].add(prev_msa_first_row)

        if 'prev_pair' in batch:
          pair_activations += common_modules.LayerNorm(
            axis=[-1], create_scale=True, create_offset=True,
            name='prev_pair_norm')(batch['prev_pair']).astype(dtype)

      # Relative position encoding.
      # Jumper et al. (2021) Suppl. Alg. 4 "relpos"
      # Jumper et al. (2021) Suppl. Alg. 5 "one_hot"
      hoist_allowed = (
          not hk.running_init()
          and monomer_template_hoist_enabled()
          and (static_monomer_relpos_enabled()
               or (bool(gc.get('fast_kernels', True)) and accel.fast_kernels_enabled()))
          and not _batch_has_nonzero_target_flexibility(batch)
      )
      if c.max_relative_feature:
        static_relpos = batch.get('static_relpos') if hoist_allowed else None
        if static_relpos is not None:
          if (
              static_relpos.shape != pair_activations.shape
              or static_relpos.dtype != dtype
          ):
            raise ValueError(
                f'static_relpos mismatch: expected '
                f'{pair_activations.shape} {dtype}, got '
                f'{static_relpos.shape} {static_relpos.dtype}'
            )
        # Validate the shared input contract even on devices that recompute
        # relative positions. Only Metal qualifies the precomputed projection.
        if static_relpos is not None and static_monomer_relpos_enabled():
          pair_activations += static_relpos
        else:
          # Add one-hot-encoded clipped residue distances to the pair activations.
          if "rel_pos" in batch:
            rel_pos = batch['rel_pos'].astype(dtype)
          else:
            if "offset" in batch:
              offset = batch['offset']
            else:
              pos = batch['residue_index']
              offset = pos[:, None] - pos[None, :]
            rel_pos = jax.nn.one_hot(
                jnp.clip(
                    offset + c.max_relative_feature,
                    min=0,
                    max=2 * c.max_relative_feature),
                2 * c.max_relative_feature + 1).astype(dtype)
          pair_activations += common_modules.Linear(c.pair_channel, name='pair_activiations')(rel_pos)

      # Embed templates into the pair activations.
      # Jumper et al. (2021) Suppl. Alg. 2 "Inference" lines 9-13

      if c.template.enabled and 'hoisted_template_pair' in batch:
        pair_activations += batch['hoisted_template_pair']
      elif c.template.enabled:
        static_tmpl_pair_out = (
            batch.get('static_tmpl_pair_out')
            if (
                hoist_allowed
                and skip_all_dropout
                and tri_attn_kv_perm is None
            )
            else None
        )
        if static_tmpl_pair_out is not None:
          if (
              static_tmpl_pair_out.shape != pair_activations.shape
              or static_tmpl_pair_out.dtype != dtype
          ):
            raise ValueError(
                f'static_tmpl_pair_out mismatch: expected '
                f'{pair_activations.shape} {dtype}, got '
                f'{static_tmpl_pair_out.shape} {static_tmpl_pair_out.dtype}'
            )
          pair_activations += static_tmpl_pair_out
        else:
          template_batch = {k: batch[k] for k in batch if k.startswith('template_')}

          multichain_mask = batch['asym_id'][:, None] == batch['asym_id'][None, :]
          multichain_mask = jnp.where(batch["mask_template_interchain"], multichain_mask, True)

          template_pair_representation = TemplateEmbedding(c.template, gc)(
              pair_activations,
              template_batch,
              mask_2d,
              multichain_mask,
              use_dropout=batch["use_dropout"],
              kv_perm=tri_attn_kv_perm)

          pair_activations += template_pair_representation

      # Embed extra MSA features.
      # Jumper et al. (2021) Suppl. Alg. 2 "Inference" lines 14-16
      if c.use_extra_msa:
        _ran_native_extra = False
        if (
            not hk.running_init()
            and not effective_is_training
            and bool(gc.get('bfloat16', False))
            and bool(gc.get('fast_kernels', True))
            and not bool(gc.get('multimer_mode', False))
            and bool(gc.get('empty_extra_msa', False))
        ):
          if cuda_engine.monomer_native_extra_enabled():
            _extra_subparams = _extract_haiku_subparams('extra_msa_stack')

            def _jax_extra_fallback(z_in_fb, fb_params, s_mask_fb, e_mask_fb, raw_key_fb, use_drop_fb, kv_perm_fb):
              def _pure_extra(zi, smi, emi, rk, udrop, kvp):
                with utils.bfloat16_context():
                  m2d_fb = (smi[:, None] * smi[None, :]).astype(dtype)
                  extra_msa_act_fb = jnp.zeros((1, 1, 1), dtype=dtype)
                  sk_fb = None if skip_all_dropout else prng.SafeKey(rk)
                  extra_iter_fb = EvoformerIteration(
                      c.evoformer, gc, is_extra_msa=True, name='extra_msa_stack'
                  )
                  def _extra_step_fb(x):
                    act_fb, sk_cur = x
                    sk_cur, sk_sub = prng.safe_split(sk_cur, 2, skip=skip_all_dropout)
                    out_fb = extra_iter_fb(
                        activations=act_fb,
                        masks={'msa': emi.astype(dtype), 'pair': m2d_fb},
                        safe_key=sk_sub,
                        use_dropout=udrop,
                        kv_perm=kvp,
                    )
                    return (out_fb, sk_cur)
                  _extra_step_fb = _wrap_tpu_remat(_extra_step_fb, gc)
                  _extra_stack_fb = layer_stack.layer_stack(
                      c.extra_msa_stack_num_block, use_rng=not skip_all_dropout
                  )(_extra_step_fb)
                  extra_out_fb, sk_end_fb = _extra_stack_fb(
                      ({'msa': extra_msa_act_fb, 'pair': zi}, sk_fb)
                  )
                  carry_out_fb = None if skip_all_dropout else sk_end_fb.get()
                  return extra_out_fb['pair'], carry_out_fb
              return hk.transform(_pure_extra).apply(
                  fb_params, None, z_in_fb, s_mask_fb, e_mask_fb, raw_key_fb, use_drop_fb, kv_perm_fb
              )

            try:
              _nat_extra = cuda_engine.api.try_run_native_monomer_extra_msa_stack(
                  pair_activations,
                  batch['seq_mask'],
                  batch['extra_msa_mask'],
                  evoformer_config=c.evoformer,
                  global_config=gc,
                  num_blocks=int(c.extra_msa_stack_num_block),
                  safe_key=safe_key,
                  use_dropout=batch['use_dropout'],
                  skip_all_dropout=skip_all_dropout,
                  prepacked_slab=batch.get('_tc2_extra_slab'),
                  extra_mask_proven_empty=batch.get('_tc2_extra_mask_proven_empty'),
                  is_training=effective_is_training,
                  jax_fallback=_jax_extra_fallback,
                  fallback_params=_extra_subparams,
                  tri_attn_kv_perm=tri_attn_kv_perm,
              )
            except RuntimeError as _exc:
              if 'tape plan failed' not in str(_exc).lower():
                raise
              _nat_extra = None
            if _nat_extra is not None:
              pair_activations, _carried_extra_sk = _nat_extra
              if not skip_all_dropout:
                hk.maybe_next_rng_key()
                safe_key = _carried_extra_sk
              _ran_native_extra = True
        if not _ran_native_extra:
          if gc.get('empty_extra_msa', False) and not hk.running_init():
            extra_msa_activations = jnp.zeros((1, 1, 1), dtype=dtype)
          else:
            extra_msa_feat = create_extra_msa_feature(batch)
            extra_msa_activations = common_modules.Linear(c.extra_msa_channel,
                                                          name='extra_msa_activations')(extra_msa_feat).astype(dtype)
          # Extra MSA Stack.
          # Jumper et al. (2021) Suppl. Alg. 18 "ExtraMsaStack"
          extra_msa_stack_input = {'msa': extra_msa_activations,
                                   'pair': pair_activations}
          extra_masks = {'msa': batch['extra_msa_mask'].astype(dtype),
                         'pair': mask_2d}
          metal_extra_res = _maybe_run_metal_evo_trunk(
              extra_msa_stack_input,
              extra_masks,
              safe_key,
              num_blocks=c.extra_msa_stack_num_block,
              evo_config=c.evoformer,
              global_config=gc,
              use_dropout=batch['use_dropout'],
              skip_all_dropout=skip_all_dropout,
              bf16_slab=None if hk.running_init() else batch.get('metal_extra_bf16'),
              f32_slab=None if hk.running_init() else batch.get('metal_extra_f32'),
              pair_only=True,
              opm_first=bool(c.evoformer.outer_product_mean.first),
          )
          if metal_extra_res is not None:
            extra_msa_output, safe_key = metal_extra_res
          else:
            extra_msa_stack_iteration = EvoformerIteration(c.evoformer, gc,
                                                           is_extra_msa=True, name='extra_msa_stack')
            def extra_msa_stack_fn(x):
              act, safe_key = x
              safe_key, safe_subkey = prng.safe_split(safe_key, 2, skip=skip_all_dropout)
              extra_evoformer_output = extra_msa_stack_iteration(
                  activations=act,
                  masks={'msa': batch['extra_msa_mask'].astype(dtype),
                         'pair': mask_2d},
                  safe_key=safe_subkey,
                  use_dropout=batch["use_dropout"],
                  kv_perm=tri_attn_kv_perm)
              return (extra_evoformer_output, safe_key)
            extra_msa_output, safe_key = _run_tpu_layer_stack(
                c.extra_msa_stack_num_block,
                extra_msa_stack_fn,
                (extra_msa_stack_input, safe_key),
                gc,
                seq_len=int(pair_activations.shape[0]),
                use_rng=not skip_all_dropout,
                stack_kind='extra_msa',
            )
          pair_activations = extra_msa_output['pair']

      evoformer_input = {'msa': msa_activations,'pair': pair_activations}
      evoformer_masks = {'msa': batch['msa_mask'].astype(dtype),
                         'pair': mask_2d}
      ####################################################################

      # Append num_templ rows to msa_activations with template embeddings.
      # Jumper et al. (2021) Suppl. Alg. 2 "Inference" lines 7-8
      if c.template.enabled and c.template.embed_torsion_angles:
        num_templ, num_res = batch['template_aatype'].shape
        static_tmpl_1d = batch.get('static_tmpl_1d') if hoist_allowed else None
        static_tmpl_mask = batch.get('static_tmpl_mask') if hoist_allowed else None
        if static_tmpl_1d is not None and static_tmpl_mask is not None:
          if (
              static_tmpl_1d.shape != (num_templ, num_res, c.msa_channel)
              or static_tmpl_1d.dtype != dtype
              or static_tmpl_mask.shape != (num_templ, num_res)
              or static_tmpl_mask.dtype != evoformer_masks['msa'].dtype
          ):
            raise ValueError(
                f'static_tmpl_1d/mask mismatch: expected '
                f'({num_templ}, {num_res}, {c.msa_channel})/({num_templ}, {num_res}) '
                f'{dtype}/{evoformer_masks["msa"].dtype}, got '
                f'{static_tmpl_1d.shape} {static_tmpl_1d.dtype} / '
                f'{static_tmpl_mask.shape} {static_tmpl_mask.dtype}'
            )
          template_activations = static_tmpl_1d
          torsion_angle_mask = static_tmpl_mask
        elif (static_tmpl_1d is None) != (static_tmpl_mask is None):
          raise ValueError(
              'static_tmpl_1d and static_tmpl_mask must both be provided or both be None'
          )
        elif 'hoisted_template_torsion' in batch:
          template_activations, torsion_angle_mask = batch['hoisted_template_torsion']
        else:
          # Embed the templates aatypes.
          aatype = batch['template_aatype']
          aatype_one_hot = jax.nn.one_hot(batch['template_aatype'], 22, axis=-1)

          # Embed the templates aatype, torsion angles and masks.
          # Shape (templates, residues, msa_channels)
          ret = all_atom.atom37_to_torsion_angles(
              aatype=aatype,
              all_atom_pos=batch['template_all_atom_positions'],
              all_atom_mask=batch['template_all_atom_mask'],
              # Ensure consistent behaviour during testing:
              placeholder_for_undefined=not gc.zero_init)

          template_features = jnp.concatenate([
              aatype_one_hot,
              jnp.reshape(ret['torsion_angles_sin_cos'], [num_templ, num_res, 14]),
              jnp.reshape(ret['alt_torsion_angles_sin_cos'], [num_templ, num_res, 14]),
              ret['torsion_angles_mask']], axis=-1).astype(dtype)

          template_activations = common_modules.Linear(
              c.msa_channel,
              initializer='relu',
              name='template_single_embedding')(template_features)
          template_activations = jax.nn.relu(template_activations)
          template_activations = common_modules.Linear(
              c.msa_channel,
              initializer='relu',
              name='template_projection')(template_activations)

          # Use mask from the psi angle, as it only depends on the backbone atoms
          # from a single residue.
          torsion_angle_mask = ret['torsion_angles_mask'][:, :, 2]

        # Concatenate the templates to the msa.
        evoformer_input['msa'] = jnp.concatenate([evoformer_input['msa'], template_activations], axis=0)

        # Concatenate templates masks to the msa masks.
        # Use mask from the psi angle, as it only depends on the backbone atoms
        # from a single residue.
        torsion_angle_mask = torsion_angle_mask.astype(evoformer_masks['msa'].dtype)
        evoformer_masks['msa'] = jnp.concatenate([evoformer_masks['msa'], torsion_angle_mask], axis=0)    
      ####################################################################
      if c.use_msa:
        # Main trunk of the network
        # Jumper et al. (2021) Suppl. Alg. 2 "Inference" lines 17-18
        _ran_native_evo = False
        if (
            not hk.running_init()
            and not effective_is_training
            and bool(gc.get('bfloat16', False))
            and bool(gc.get('fast_kernels', True))
            and not bool(gc.get('multimer_mode', False))
        ):
          if cuda_engine.monomer_native_trunk_enabled():
            _evo_subparams = _extract_haiku_subparams('evoformer_iteration')

            def _jax_evo_fallback(m_in_fb, z_in_fb, fb_params, s_mask_fb, m_mask_fb, raw_key_fb, use_drop_fb, kv_perm_fb):
              def _pure_evo(mi, zi, smi, mmi, rk, udrop, kvp):
                with utils.bfloat16_context():
                  m2d_fb = (smi[:, None] * smi[None, :]).astype(dtype)
                  sk_fb = None if skip_all_dropout else prng.SafeKey(rk)
                  evo_iter_fb = EvoformerIteration(
                      c.evoformer, gc, is_extra_msa=False, name='evoformer_iteration'
                  )
                  def _evo_step_fb(x):
                    act_fb, sk_cur = x
                    sk_cur, sk_sub = prng.safe_split(sk_cur, 2, skip=skip_all_dropout)
                    out_fb = evo_iter_fb(
                        activations=act_fb,
                        masks={'msa': mmi.astype(dtype), 'pair': m2d_fb},
                        safe_key=sk_sub,
                        use_dropout=udrop,
                        kv_perm=kvp,
                    )
                    return (out_fb, sk_cur)
                  evo_out_fb, sk_end_fb = _run_evoformer_layer_stack(
                      c.evoformer_num_block, _evo_step_fb, ({'msa': mi, 'pair': zi}, sk_fb), gc,
                      use_rng=not skip_all_dropout,
                  )
                  carry_out_fb = None if skip_all_dropout else sk_end_fb.get()
                  return (evo_out_fb['msa'], evo_out_fb['pair']), carry_out_fb
              return hk.transform(_pure_evo).apply(
                  fb_params, None, m_in_fb, z_in_fb, s_mask_fb, m_mask_fb, raw_key_fb, use_drop_fb, kv_perm_fb
              )

            try:
              _nat_evo = cuda_engine.api.try_run_native_monomer_evoformer_stack(
                  evoformer_input['msa'],
                  evoformer_input['pair'],
                  batch['seq_mask'],
                  evoformer_masks['msa'],
                  evoformer_config=c.evoformer,
                  global_config=gc,
                  num_blocks=int(c.evoformer_num_block),
                  safe_key=safe_key,
                  use_dropout=batch['use_dropout'],
                  skip_all_dropout=skip_all_dropout,
                  prepacked_slab=batch.get('_tc2_trunk_slab'),
                  is_training=effective_is_training,
                  jax_fallback=_jax_evo_fallback,
                  fallback_params=_evo_subparams,
                  tri_attn_kv_perm=tri_attn_kv_perm,
              )
            except RuntimeError as _exc:
              if 'tape plan failed' not in str(_exc).lower():
                raise
              _nat_evo = None
            if _nat_evo is not None:
              msa_activations, pair_activations, _carried_evo_sk = _nat_evo
              if not skip_all_dropout:
                hk.maybe_next_rng_key()
                safe_key = _carried_evo_sk
              _ran_native_evo = True
        if not _ran_native_evo:
          metal_main_res = _maybe_run_metal_evo_trunk(
              evoformer_input,
              evoformer_masks,
              safe_key,
              num_blocks=c.evoformer_num_block,
              evo_config=c.evoformer,
              global_config=gc,
              use_dropout=batch['use_dropout'],
              skip_all_dropout=skip_all_dropout,
              bf16_slab=None if hk.running_init() else batch.get('metal_trunk_bf16'),
              f32_slab=None if hk.running_init() else batch.get('metal_trunk_f32'),
              pair_only=False,
              opm_first=bool(c.evoformer.outer_product_mean.first),
          )
          if metal_main_res is not None:
            evoformer_output, safe_key = metal_main_res
            msa_activations = evoformer_output['msa']
            pair_activations = evoformer_output['pair']
            _ran_native_evo = True
        if not _ran_native_evo:
          evoformer_iteration = EvoformerIteration(c.evoformer, gc, is_extra_msa=False, name='evoformer_iteration')
          def evoformer_fn(x):
            act, safe_key = x
            safe_key, safe_subkey = prng.safe_split(safe_key, 2, skip=skip_all_dropout)
            evoformer_output = evoformer_iteration(
                activations=act,
                masks=evoformer_masks,
                safe_key=safe_subkey,
                use_dropout=batch["use_dropout"],
                kv_perm=tri_attn_kv_perm)
            return (evoformer_output, safe_key)
          evoformer_output, safe_key = _run_evoformer_layer_stack(
              c.evoformer_num_block, evoformer_fn, (evoformer_input, safe_key), gc,
              use_rng=not skip_all_dropout,
          )
          msa_activations = evoformer_output['msa']
          pair_activations = evoformer_output['pair']

      single_activations = common_modules.Linear(c.seq_channel, name='single_activations')(msa_activations[0])
      num_sequences = batch['msa_feat'].shape[0]
      
    output = {
        'single': single_activations,
        'pair': pair_activations,
        # Crop away template rows such that they are not used in MaskedMsaHead.
        'msa': msa_activations[:num_sequences, :, :],
        'msa_first_row': msa_activations[0],
    }
    
    # Convert back to float32 if we're not saving memory (optionally keeping pair in BF16).
    if not gc.bfloat16_output:
      keep_pair_bf16 = utils.bf16_pair_output_enabled(gc)
      for k, v in output.items():
        if v.dtype == jnp.bfloat16 and not (keep_pair_bf16 and k == 'pair'):
          output[k] = v.astype(jnp.float32)
    return output
  
####################################################################
####################################################################
class SingleTemplateEmbedding(hk.Module):
  """Embeds a single template.
  Jumper et al. (2021) Suppl. Alg. 2 "Inference" lines 9+11
  """

  def __init__(self, config, global_config, name='single_template_embedding'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, query_embedding, batch, mask_2d, multichain_mask_2d, use_dropout, kv_perm=None):
    """Build the single template embedding.
    Arguments:
      query_embedding: Query pair representation, shape [N_res, N_res, c_z].
      batch: A batch of template features (note the template dimension has been
        stripped out as this module only runs over a single template).
      mask_2d: Padding mask (Note: this doesn't care if a template exists,
        unlike the template_pseudo_beta_mask).
    Returns:
      A template embedding [N_res, N_res, c_z].
    """
    assert mask_2d.dtype == query_embedding.dtype
    dtype = query_embedding.dtype
    num_res = batch['template_aatype'].shape[0]
    num_channels = (self.config.template_pair_stack
                    .triangle_attention_ending_node.value_dim)

    if "template_dgram" in batch:
      template_dgram = batch["template_dgram"]
      template_mask_2d = batch["template_dgram"].sum(-1)

    else:
      template_mask = batch['template_pseudo_beta_mask']
      template_mask_2d = template_mask[:, None] * template_mask[None, :]
      if self.config.backprop_dgram:
        template_dgram = dgram_from_positions_soft(batch['template_pseudo_beta'],
                                                   temp=self.config.backprop_dgram_temp,
                                                   **self.config.dgram_features)
      else:
        template_dgram = dgram_from_positions(batch['template_pseudo_beta'],
                                              **self.config.dgram_features)

    template_mask_2d = template_mask_2d * multichain_mask_2d
    template_mask_2d = template_mask_2d.astype(dtype)

    template_dgram *= template_mask_2d[..., None]
    template_dgram = template_dgram.astype(dtype)
    to_concat = [template_dgram, template_mask_2d[:, :, None]]

    aatype = jax.nn.one_hot(batch['template_aatype'], 22, axis=-1, dtype=dtype)

    to_concat.append(jnp.tile(aatype[None, :, :], [num_res, 1, 1]))
    to_concat.append(jnp.tile(aatype[:, None, :], [1, num_res, 1]))

    if "template_dgram" in batch:
      unit_vector = [jnp.zeros((num_res,num_res,1))] * 3

    else:
      # Backbone affine mask: whether the residue has C, CA, N
      # (the template mask defined above only considers pseudo CB).
      n, ca, c = [residue_constants.atom_order[a] for a in ('N', 'CA', 'C')]
      template_mask = (
          batch['template_all_atom_mask'][..., n] *
          batch['template_all_atom_mask'][..., ca] *
          batch['template_all_atom_mask'][..., c])
      template_mask_2d = template_mask[:, None] * template_mask[None, :]
      template_mask_2d = template_mask_2d * multichain_mask_2d

      # compute unit_vector (not used by default)
      if self.config.use_template_unit_vector:
        raw_atom_pos = batch["template_all_atom_positions"]
        if self.global_config.bfloat16:
          raw_atom_pos = raw_atom_pos.astype(jnp.float32)

        rot, trans = quat_affine.make_transform_from_reference(
            n_xyz=raw_atom_pos[:, n],
            ca_xyz=raw_atom_pos[:, ca],
            c_xyz=raw_atom_pos[:, c])
        affines = quat_affine.QuatAffine(
            quaternion=quat_affine.rot_to_quat(rot, unstack_inputs=True),
            translation=trans,
            rotation=rot,
            unstack_inputs=True)
        points = [jnp.expand_dims(x, axis=-2) for x in affines.translation]
        affine_vec = affines.invert_point(points, extra_dims=1)
        inv_distance_scalar = jax.lax.rsqrt(1e-6 + sum([jnp.square(x) for x in affine_vec]))
        inv_distance_scalar *= template_mask_2d.astype(inv_distance_scalar.dtype)
        unit_vector = [(x * inv_distance_scalar)[..., None] for x in affine_vec]
      else:      
        unit_vector = [jnp.zeros((num_res,num_res,1))] * 3
      
    unit_vector = [x.astype(dtype) for x in unit_vector]
    to_concat.extend(unit_vector)

    template_mask_2d = template_mask_2d.astype(dtype)
    to_concat.append(template_mask_2d[..., None])

    act = jnp.concatenate(to_concat, axis=-1)

    # Mask out non-template regions so we don't get arbitrary values in the
    # distogram for these regions.
    act *= template_mask_2d[..., None]

    # Jumper et al. (2021) Suppl. Alg. 2 "Inference" line 9
    act = common_modules.Linear(
        num_channels,
        initializer='relu',
        name='embedding2d')(act)

    # Jumper et al. (2021) Suppl. Alg. 2 "Inference" line 11
    act = TemplatePairStack(
        self.config.template_pair_stack, self.global_config)(
            act, mask_2d, use_dropout=use_dropout, kv_perm=kv_perm)

    act = common_modules.LayerNorm([-1], True, True, name='output_layer_norm')(act)
    return act


class _SingleTemplatePointwiseProjection(hk.Module):
  """Exact 0-ULP specialization of ungated TemplatePointwiseAttention for T=1.

  For a single key (``num_templates == 1``) with ``gating == False``, softmax
  over a length-1 finite logit vector is identically ``1.0``, so ``query_w``,
  ``key_w``, bias addition, softmax, and ``inference_subbatch`` collapse to the
  exact ``value_w`` -> ``output_w`` + ``output_b`` projection. The caller still
  multiplies by ``(jnp.sum(template_mask) > 0.).astype(dtype)``.
  """

  def __init__(self, config, global_config, output_dim, name='attention'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config
    self.output_dim = output_dim

  def __call__(self, tmpl_pair_0, dtype):
    num_res_0, num_res_1, num_channels = tmpl_pair_0.shape
    num_channels = int(num_channels)
    value_dim = self.config.get('value_dim', num_channels)
    num_head = self.config.num_head
    assert value_dim % num_head == 0
    value_dim_per_head = value_dim // num_head

    v_weights = hk.get_parameter(
        'value_w',
        shape=(num_channels, num_head, value_dim_per_head),
        dtype=dtype,
        init=glorot_uniform())
    init = (
        hk.initializers.Constant(0.0)
        if self.global_config.zero_init
        else glorot_uniform()
    )
    o_weights = hk.get_parameter(
        'output_w',
        shape=(num_head, value_dim_per_head, self.output_dim),
        dtype=dtype,
        init=init)
    o_bias = hk.get_parameter(
        'output_b',
        shape=(self.output_dim,),
        dtype=dtype,
        init=hk.initializers.Constant(0.0))

    # Match Attention.__call__ contraction shape exactly (0-ULP in FP32 & BF16).
    flat_templates = jnp.reshape(tmpl_pair_0, [num_res_0 * num_res_1, 1, num_channels])
    v = jnp.einsum('bka,ahc->bkhc', flat_templates, v_weights)
    output = jnp.einsum('bqhc,hco->bqo', v, o_weights) + o_bias
    return jnp.reshape(output, [num_res_0, num_res_1, self.output_dim])


class TemplateEmbedding(hk.Module):
  """Embeds a set of templates.
  Jumper et al. (2021) Suppl. Alg. 2 "Inference" lines 9-12
  Jumper et al. (2021) Suppl. Alg. 17 "TemplatePointwiseAttention"
  """

  def __init__(self, config, global_config, name='template_embedding'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, query_embedding, template_batch, mask_2d, multichain_mask_2d, use_dropout, kv_perm=None, *, _collapse_single_template=False):
    """Build TemplateEmbedding module.
    Arguments:
      query_embedding: Query pair representation, shape [N_res, N_res, c_z].
      template_batch: A batch of template features.
      mask_2d: Padding mask (Note: this doesn't care if a template exists,
        unlike the template_pseudo_beta_mask).
    Returns:
      A template embedding [N_res, N_res, c_z].
    """

    num_templates = template_batch['template_mask'].shape[0]
    if not hk.running_init() and num_templates == 0:
      return jnp.zeros_like(query_embedding)
    num_channels = (self.config.template_pair_stack
                    .triangle_attention_ending_node.value_dim)
    num_res = query_embedding.shape[0]

    dtype = query_embedding.dtype
    template_mask = template_batch['template_mask']
    template_mask = template_mask.astype(dtype)

    query_num_channels = query_embedding.shape[-1]

    # Make sure the weights are shared across templates by constructing the
    # embedder here.
    # Jumper et al. (2021) Suppl. Alg. 2 "Inference" lines 9-12
    template_embedder = SingleTemplateEmbedding(self.config, self.global_config)

    use_single_tmpl_fast = (
        not hk.running_init()
        and num_templates == 1
        and not bool(self.config.attention.gating)
        and bool(self.global_config.get('fast_kernels', True))
        and accel.fast_kernels_enabled()
        and (_collapse_single_template or monomer_template_hoist_enabled())
    )
    if use_single_tmpl_fast:
      single_template_batch = jax.tree_util.tree_map(lambda x: x[0], template_batch)
      tmpl_pair_0 = template_embedder(
          query_embedding,
          single_template_batch,
          mask_2d,
          multichain_mask_2d,
          use_dropout=use_dropout,
          kv_perm=kv_perm)
      embedding = _SingleTemplatePointwiseProjection(
          self.config.attention, self.global_config, query_num_channels)(
              tmpl_pair_0, dtype)
    else:
      def map_fn(batch):
        return template_embedder(query_embedding, batch, mask_2d, multichain_mask_2d,
          use_dropout=use_dropout, kv_perm=kv_perm)

      template_pair_representation = mapping.sharded_map(map_fn, in_axes=0)(template_batch)

      # Cross attend from the query to the templates along the residue
      # dimension by flattening everything else into the batch dimension.
      # Jumper et al. (2021) Suppl. Alg. 17 "TemplatePointwiseAttention"
      flat_query = jnp.reshape(query_embedding,[num_res * num_res, 1, query_num_channels])

      flat_templates = jnp.reshape(
          jnp.transpose(template_pair_representation, [1, 2, 0, 3]),
          [num_res * num_res, num_templates, num_channels])

      bias = (1e9 * (template_mask[None, None, None, :] - 1.))

      template_pointwise_attention_module = Attention(
          self.config.attention, self.global_config, query_num_channels)
      if tpu.is_tpu_backend() and accel.fast_kernels_enabled():
        from bindcraft import _tpu_val_template
        collapsed = _tpu_val_template.tpu_t1_template_pointwise_attention(
            template_pointwise_attention_module, query_embedding, template_pair_representation, template_mask)
        if collapsed is not None:
          return collapsed
      nonbatched_args = [bias]
      batched_args = [flat_query, flat_templates]

      sb_size, sb_low_mem = _resolve_monomer_subbatch(
          self.config.subbatch_size,
          self.global_config,
          kind='tmpl_pw',
          n_res=int(num_res))
      embedding = mapping.inference_subbatch(
          template_pointwise_attention_module,
          sb_size,
          batched_args=batched_args,
          nonbatched_args=nonbatched_args,
          low_memory=sb_low_mem)
      embedding = jnp.reshape(embedding,[num_res, num_res, query_num_channels])

    # No gradients if no templates.
    embedding *= (jnp.sum(template_mask) > 0.).astype(embedding.dtype)

    return embedding


class _StaticMonomerEvoformerPrecomputer(hk.Module):
  """Compute recycle- and candidate-invariant AF2-Monomer embedding tensors.

  Matches exact Haiku parameter paths, op order, and BF16/FP32 rounding of
  :class:`EmbeddingsAndEvoformer`.
  """

  def __init__(self, config, global_config, name='evoformer'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, batch):
    c = self.config
    gc = self.global_config
    dtype = jnp.bfloat16 if gc.bfloat16 else jnp.float32
    out = {}
    with utils.bfloat16_context():
      # Intentionally leave relpos inline inside EmbeddingsAndEvoformer: hoisting
      # static_relpos into a separate BF16 operand broke XLA dot+add fusion on
      # CUDA RTX 5090 (pair_maxdiff=16, CA RMSD=2.30 A), whereas template pair
      # and torsion embeddings are bitwise 0.0 exact across 3 recycles + scan.
      if c.max_relative_feature and static_monomer_relpos_enabled():
        if 'rel_pos' in batch:
          rel_pos = batch['rel_pos'].astype(dtype)
        else:
          if 'offset' in batch:
            offset = batch['offset']
          else:
            pos = batch['residue_index']
            offset = pos[:, None] - pos[None, :]
          rel_pos = jax.nn.one_hot(
              jnp.clip(
                  offset + c.max_relative_feature,
                  min=0,
                  max=2 * c.max_relative_feature),
              2 * c.max_relative_feature + 1).astype(dtype)
        out['static_relpos'] = common_modules.Linear(
            c.pair_channel, name='pair_activiations')(rel_pos)

      if c.template.enabled:
        num_templ = int(batch['template_mask'].shape[0])
        if (
            num_templ == 1
            and not bool(c.template.attention.gating)
            and not bool(c.template.use_template_unit_vector)
        ):
          template_batch = {k: batch[k] for k in batch if k.startswith('template_')}
          mask_2d = (batch['seq_mask'][:, None] * batch['seq_mask'][None, :]).astype(dtype)
          multichain_mask = batch['asym_id'][:, None] == batch['asym_id'][None, :]
          multichain_mask = jnp.where(
              batch['mask_template_interchain'], multichain_mask, True)
          num_res = batch['seq_mask'].shape[0]
          dummy_query = jnp.zeros((num_res, num_res, c.pair_channel), dtype=dtype)
          out['static_tmpl_pair_out'] = TemplateEmbedding(c.template, gc)(
              dummy_query,
              template_batch,
              mask_2d,
              multichain_mask,
              use_dropout=False,
              kv_perm=None,
              _collapse_single_template=True)

        if c.template.embed_torsion_angles:
          num_templ, num_res = batch['template_aatype'].shape
          aatype = batch['template_aatype']
          aatype_one_hot = jax.nn.one_hot(aatype, 22, axis=-1)
          ret = all_atom.atom37_to_torsion_angles(
              aatype=aatype,
              all_atom_pos=batch['template_all_atom_positions'],
              all_atom_mask=batch['template_all_atom_mask'],
              placeholder_for_undefined=not gc.zero_init)
          template_features = jnp.concatenate([
              aatype_one_hot,
              jnp.reshape(ret['torsion_angles_sin_cos'], [num_templ, num_res, 14]),
              jnp.reshape(ret['alt_torsion_angles_sin_cos'], [num_templ, num_res, 14]),
              ret['torsion_angles_mask']], axis=-1).astype(dtype)
          template_activations = common_modules.Linear(
              c.msa_channel,
              initializer='relu',
              name='template_single_embedding')(template_features)
          template_activations = jax.nn.relu(template_activations)
          template_activations = common_modules.Linear(
              c.msa_channel,
              initializer='relu',
              name='template_projection')(template_activations)
          out['static_tmpl_1d'] = template_activations
          out['static_tmpl_mask'] = ret['torsion_angles_mask'][:, :, 2].astype(dtype)
    return out


def build_monomer_static_embed_precomputer(evo_config, global_config):
  """Return a pure JAX ``jit``-able ``fn(static_params, static_batch) -> dict`` for AF2-Monomer."""
  cfg = copy.deepcopy(evo_config)
  gc = copy.deepcopy(global_config)
  gc.deterministic = True

  def _apply(batch):
    return _StaticMonomerEvoformerPrecomputer(cfg, gc, name='evoformer')(batch)

  return jax.jit(hk.without_apply_rng(hk.transform(_apply)).apply)
####################################################################
