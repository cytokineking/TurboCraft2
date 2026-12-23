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
# SPDX-License-Identifier: Apache-2.0 AND LicenseRef-AriaxBio-SAL-1.0
# Modified for TurboCraft2 (CPU-side BF16 parameter preparation and selective
# BF16 pair output controls); Ariax Bio, LLC modifications are governed by
# LICENSE; underlying AlphaFold 2 code remains governed by Apache-2.0
# (see LICENSES/Apache-2.0.txt).

"""A collection of JAX utility functions for use in protein folding."""

import collections
import contextlib
import functools
import logging
import numbers
import os
from typing import Mapping

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

logger = logging.getLogger(__name__)

BF16_WEIGHT_RESIDENCY_ENV = 'BC2_BF16_WEIGHT_RESIDENCY'
BF16_PAIR_OUTPUT_ENV = 'BC2_CUDA_BF16_PAIR_OUTPUT'
_FALSE_VALUES = frozenset({'0', 'false', 'f', 'no', 'n', 'off'})
_TRUE_VALUES = frozenset({'1', 'true', 't', 'yes', 'y', 'on'})

_PAIR_STACK_BF16_LEAVES = frozenset({
    ('pair_transition/transition1', 'weights'),
    ('pair_transition/transition2', 'weights'),
    ('triangle_attention_starting_node', 'feat_2d_weights'),
    ('triangle_attention_starting_node/attention', 'query_w'),
    ('triangle_attention_starting_node/attention', 'key_w'),
    ('triangle_attention_starting_node/attention', 'value_w'),
    ('triangle_attention_starting_node/attention', 'gating_w'),
    ('triangle_attention_starting_node/attention', 'output_w'),
    ('triangle_attention_ending_node', 'feat_2d_weights'),
    ('triangle_attention_ending_node/attention', 'query_w'),
    ('triangle_attention_ending_node/attention', 'key_w'),
    ('triangle_attention_ending_node/attention', 'value_w'),
    ('triangle_attention_ending_node/attention', 'gating_w'),
    ('triangle_attention_ending_node/attention', 'output_w'),
    ('triangle_multiplication_incoming/projection', 'weights'),
    ('triangle_multiplication_incoming/gate', 'weights'),
    ('triangle_multiplication_incoming/left_projection', 'weights'),
    ('triangle_multiplication_incoming/right_projection', 'weights'),
    ('triangle_multiplication_incoming/left_gate', 'weights'),
    ('triangle_multiplication_incoming/right_gate', 'weights'),
    ('triangle_multiplication_incoming/output_projection', 'weights'),
    ('triangle_multiplication_incoming/gating_linear', 'weights'),
    ('triangle_multiplication_outgoing/projection', 'weights'),
    ('triangle_multiplication_outgoing/gate', 'weights'),
    ('triangle_multiplication_outgoing/left_projection', 'weights'),
    ('triangle_multiplication_outgoing/right_projection', 'weights'),
    ('triangle_multiplication_outgoing/left_gate', 'weights'),
    ('triangle_multiplication_outgoing/right_gate', 'weights'),
    ('triangle_multiplication_outgoing/output_projection', 'weights'),
    ('triangle_multiplication_outgoing/gating_linear', 'weights'),
})

_COMMON_MSA_BF16_LEAVES = frozenset({
    ('msa_row_attention_with_pair_bias', 'feat_2d_weights'),
    ('msa_row_attention_with_pair_bias/attention', 'query_w'),
    ('msa_row_attention_with_pair_bias/attention', 'key_w'),
    ('msa_row_attention_with_pair_bias/attention', 'value_w'),
    ('msa_row_attention_with_pair_bias/attention', 'gating_w'),
    ('msa_row_attention_with_pair_bias/attention', 'output_w'),
    ('msa_transition/transition1', 'weights'),
    ('msa_transition/transition2', 'weights'),
    ('outer_product_mean', 'output_w'),
    ('outer_product_mean/left_projection', 'weights'),
    ('outer_product_mean/right_projection', 'weights'),
})

_EVOFORMER_BF16_LEAVES = _PAIR_STACK_BF16_LEAVES | _COMMON_MSA_BF16_LEAVES | frozenset({
    ('msa_column_attention/attention', 'query_w'),
    ('msa_column_attention/attention', 'key_w'),
    ('msa_column_attention/attention', 'value_w'),
    ('msa_column_attention/attention', 'gating_w'),
    ('msa_column_attention/attention', 'output_w'),
})

_EXTRA_MSA_BF16_LEAVES = _PAIR_STACK_BF16_LEAVES | _COMMON_MSA_BF16_LEAVES | frozenset({
    ('msa_column_global_attention/attention', 'query_w'),
    ('msa_column_global_attention/attention', 'key_w'),
    ('msa_column_global_attention/attention', 'value_w'),
    ('msa_column_global_attention/attention', 'gating_w'),
    ('msa_column_global_attention/attention', 'output_w'),
})

# Exact allowlist of Evoformer/extra-MSA/template stack scopes whose weight matrices
# are exclusively consumed under ``bfloat16_context()`` when ``global_config.bfloat16=True``.
# LayerNorm scale/offset, all biases, ``extra_msa_activations``, input/single/template
# embeddings, StructureModule/IPA, and all output heads are intentionally excluded.
_BF16_RESIDENT_ALLOWED_BY_STACK = (
    ('alphafold/alphafold_iteration/evoformer/evoformer_iteration/', _EVOFORMER_BF16_LEAVES),
    ('alphafold/alphafold_iteration/evoformer/extra_msa_stack/', _EXTRA_MSA_BF16_LEAVES),
    (
        'alphafold/alphafold_iteration/evoformer/template_embedding/single_template_embedding/template_embedding_iteration/',
        _PAIR_STACK_BF16_LEAVES,
    ),
    (
        'alphafold/alphafold_iteration/evoformer/template_embedding/single_template_embedding/template_pair_stack/__layer_stack_no_state/',
        _PAIR_STACK_BF16_LEAVES,
    ),
)

def _gc_get(global_config, key: str, default=False):
  if global_config is None:
    return default
  getter = getattr(global_config, 'get', None)
  if callable(getter):
    return getter(key, default)
  return getattr(global_config, key, default)

def bf16_pair_output_env_enabled() -> bool:
  """Return True iff ``BC2_CUDA_BF16_PAIR_OUTPUT`` is explicitly opted in."""
  return os.environ.get(BF16_PAIR_OUTPUT_ENV, '0').strip().lower() in _TRUE_VALUES

def bf16_pair_output_enabled(global_config=None) -> bool:
  """Return True when selective BF16 Evoformer pair output is enabled.

  Defaults strictly to False unless ``global_config.bf16_pair_output`` is True
  or ``BC2_CUDA_BF16_PAIR_OUTPUT`` is set to a truthy value. Disabled whenever
  ``global_config.bfloat16`` is False or full ``global_config.bfloat16_output``
  is already True.
  """
  if global_config is not None:
    if not bool(_gc_get(global_config, 'bfloat16', False)):
      return False
    if bool(_gc_get(global_config, 'bfloat16_output', False)):
      return False
    if bool(_gc_get(global_config, 'bf16_pair_output', False)):
      return True
  return bf16_pair_output_env_enabled()

def ensure_fp32_head_input(x, global_config):
  """Cast BF16 tensor to FP32 at precision-sensitive heads unless full bfloat16_output is enabled."""
  if getattr(x, 'dtype', None) == jnp.bfloat16 and not bool(_gc_get(global_config, 'bfloat16_output', False)):
    return x.astype(jnp.float32)
  return x

def bf16_weight_residency_enabled() -> bool:
  """Return True when BF16 residency for verified Evoformer weight matrices is enabled.

  Defaults to enabled on NVIDIA CUDA backends unless ``BC2_BF16_WEIGHT_RESIDENCY`` is set
  to a false value (e.g. ``0``). Non-CUDA backends default to False unless callers pass
  ``bf16_residency=True`` explicitly.
  """
  raw = os.environ.get(BF16_WEIGHT_RESIDENCY_ENV, '1').strip().lower()
  if raw in _FALSE_VALUES:
    return False
  from bindcraft import _accel_cuda
  return bool(_accel_cuda.is_cuda_backend())

def is_bf16_resident_param(scope: str, name: str, value=None) -> bool:
  """Return True iff ``(scope, name)`` is a verified BF16-only Evoformer stack weight matrix."""
  for prefix, allowed in _BF16_RESIDENT_ALLOWED_BY_STACK:
    if scope.startswith(prefix):
      rel_scope = scope[len(prefix):]
      if (rel_scope, name) not in allowed:
        return False
      if value is not None:
        if getattr(value, 'dtype', None) != jnp.float32 or getattr(value, 'ndim', 0) < 2:
          return False
      return True
  return False

def convert_evoformer_weights_to_bfloat16(params):
  """Downcast verified BF16-only Evoformer stack FP32 weight matrices to jnp.bfloat16.

  Mutates leaf entries in ``params`` in place using ``value.astype(jnp.bfloat16)`` so
  rounding is identical to ``bfloat16_getter``. Returns ``(params, bytes_saved)``.
  """
  bytes_saved = 0
  for scope, leaf_map in params.items():
    if not isinstance(leaf_map, dict):
      continue
    for name, value in leaf_map.items():
      if is_bf16_resident_param(scope, name, value):
        converted = value.astype(jnp.bfloat16)
        bytes_saved += int(value.nbytes) - int(converted.nbytes)
        leaf_map[name] = converted
  return params, bytes_saved

def bf16_resident_bfloat16_bytes(params) -> int:
  """Return total bytes currently held by BF16-resident Evoformer stack weight matrices."""
  total = 0
  for scope, leaf_map in params.items():
    if not isinstance(leaf_map, dict):
      continue
    for name, value in leaf_map.items():
      if (
          getattr(value, 'dtype', None) == jnp.bfloat16
          and getattr(value, 'ndim', 0) >= 2
          and is_bf16_resident_param(scope, name)
      ):
        total += int(value.nbytes)
  return total

def bfloat16_creator(next_creator, shape, dtype, init, context):
  """Creates float32 variables when bfloat16 is requested."""
  if context.original_dtype == jnp.bfloat16:
    dtype = jnp.float32
  return next_creator(shape, dtype, init)

def bfloat16_getter(next_getter, value, context):
  """Casts float32 to bfloat16 (or passes through preconverted bfloat16) when requested."""
  if context.original_dtype == jnp.bfloat16:
    if value.dtype == jnp.float32:
      value = value.astype(jnp.bfloat16)
    elif value.dtype != jnp.bfloat16:
      raise AssertionError(
          f'Expected float32 or bfloat16 parameter for {getattr(context, "full_name", "<unknown>")}, got {value.dtype}'
      )
  return next_getter(value)

@contextlib.contextmanager
def bfloat16_context():
  with hk.custom_creator(bfloat16_creator), hk.custom_getter(bfloat16_getter):
    yield

def final_init(config):
  if config.zero_init:
    return 'zeros'
  else:
    return 'linear'

def batched_gather(params, indices, axis=0, batch_dims=0):
  """Implements a JAX equivalent of `tf.gather` with `axis` and `batch_dims`."""
  take_fn = lambda p, i: jnp.take(p, i, axis=axis, mode="clip")
  for _ in range(batch_dims):
    take_fn = jax.vmap(take_fn)
  return take_fn(params, indices)


def mask_mean(mask, value, axis=None, drop_mask_channel=False, eps=1e-10):
  """Masked mean."""
  if drop_mask_channel:
    mask = mask[..., 0]

  mask_shape = mask.shape
  value_shape = value.shape

  assert len(mask_shape) == len(value_shape)

  if isinstance(axis, numbers.Integral):
    axis = [axis]
  elif axis is None:
    axis = list(range(len(mask_shape)))

  broadcast_factor = 1.
  for axis_ in axis:
    value_size = value_shape[axis_]
    mask_size = mask_shape[axis_]
    if mask_size == 1:
      broadcast_factor *= value_size
    else:
      assert mask_size == value_size

  return (jnp.sum(mask * value, axis=axis) /
          (jnp.sum(mask, axis=axis) * broadcast_factor + eps))

def _cast_cpu_array_to_bf16(array, *, x64_enabled: bool):
  """Cast a CPU array to ml_dtypes.bfloat16 matching jnp.array(x).astype(jnp.bfloat16)."""
  arr = np.asarray(array)
  if arr.dtype == np.float64 and not x64_enabled:
    arr = arr.astype(np.float32)
  if arr.dtype != np.float32 or arr.ndim < 2:
    return None, 0
  val_f32_nbytes = int(arr.nbytes)
  converted = np.asarray(arr, dtype=jnp.bfloat16)
  return converted, val_f32_nbytes - int(converted.nbytes)

def _concat_last_axis(left, right):
  if isinstance(left, jax.Array) or isinstance(right, jax.Array):
    return jnp.concatenate([left, right], -1)
  return np.concatenate([np.asarray(left), np.asarray(right)], axis=-1)

def prepare_haiku_params_cpu(
    params,
    fuse=None,
    bf16_residency=None,
    *,
    consume_input: bool = False,
    x64_enabled: bool | None = None,
):
  """Group flat params into Haiku scopes, fuse/unfuse TriMul, and downcast on CPU pre-H2D.

  Performs ``left_``/``right_`` concatenation/splitting and eligible Evoformer
  ``float32 -> bfloat16`` casting using NumPy before any ``jnp.array`` host-to-device
  transfer so GPU memory never spikes with discarded FP32 staging buffers.
  Already-resident ``jax.Array`` leaves stay on device.
  Returns ``(param_tree, bytes_saved)``.
  """
  use_bf16 = bool(bf16_residency)
  x64_flag = (
      (bool(jax.config.jax_enable_x64) if x64_enabled is None else bool(x64_enabled))
      if use_bf16
      else False
  )
  bytes_saved = 0
  P = {}
  if consume_input and isinstance(params, dict):
    items = ((path, params.pop(path)) for path in list(params.keys()))
  else:
    items = params.items()
  for path, array in items:
    scope, name = path.split('//')
    if scope not in P:
      P[scope] = {}
    if use_bf16 and is_bf16_resident_param(scope, name):
      if isinstance(array, jax.Array):
        if array.dtype == jnp.float32 and array.ndim >= 2:
          converted = array.astype(jnp.bfloat16)
          bytes_saved += int(array.nbytes) - int(converted.nbytes)
          array = converted
      else:
        converted, saved = _cast_cpu_array_to_bf16(array, x64_enabled=x64_flag)
        if converted is not None:
          bytes_saved += saved
          array = converted
    P[scope][name] = array
  if fuse is not None:
    for a in ["evoformer_iteration",
              "extra_msa_stack",
              "template_embedding/single_template_embedding/template_embedding_iteration",
              "template_embedding/single_template_embedding/template_pair_stack/__layer_stack_no_state"]:
      for b in ["triangle_multiplication_incoming","triangle_multiplication_outgoing"]:
        k = f"alphafold/alphafold_iteration/evoformer/{a}/{b}"

        if fuse and f"{k}/center_layer_norm" in P:
          for c in ["gate","projection"]:
            L = P.pop(f"{k}/left_{c}")
            R = P.pop(f"{k}/right_{c}")
            P[f"{k}/{c}"] = {}
            for d in ["bias","weights"]:
              P[f"{k}/{c}"][d] = _concat_last_axis(L[d], R[d])
          P[f"{k}/center_norm"] = P.pop(f"{k}/center_layer_norm")
          P[f"{k}/left_norm_input"] = P.pop(f"{k}/layer_norm_input")

        if not fuse and f"{k}/center_norm" in P:
          for c in ["gate","projection"]:
            LR = P.pop(f"{k}/{c}")
            P[f"{k}/left_{c}"] = {}
            P[f"{k}/right_{c}"] = {}
            for d in ["bias","weights"]:
              half = LR[d].shape[-1] // 2
              if isinstance(LR[d], jax.Array):
                P[f"{k}/left_{c}"][d] = LR[d][...,:half]
                P[f"{k}/right_{c}"][d] = LR[d][...,half:]
              else:
                arr = np.asarray(LR[d])
                P[f"{k}/left_{c}"][d] = np.ascontiguousarray(arr[...,:half])
                P[f"{k}/right_{c}"][d] = np.ascontiguousarray(arr[...,half:])
          P[f"{k}/center_layer_norm"] = P.pop(f"{k}/center_norm")
          P[f"{k}/layer_norm_input"] = P.pop(f"{k}/left_norm_input")
  return P, bytes_saved

def haiku_params_to_device(params, bytes_saved: int = 0, *, model_name=None):
  """Upload prepared CPU Haiku parameter leaves to device via ``jnp.array``."""
  for leaf_map in params.values():
    if not isinstance(leaf_map, dict):
      continue
    for name, value in leaf_map.items():
      if not isinstance(value, jax.Array):
        leaf_map[name] = jnp.array(value)
  if bytes_saved:
    logger.info(
        'bindcraft: BF16 weight residency [%s] saved %.2f MiB (%d bytes)',
        model_name or 'model',
        bytes_saved / (1024.0 ** 2),
        bytes_saved,
    )
  return params

def flat_params_to_haiku(params, fuse=None, bf16_residency=None, *, model_name=None):
  """Convert a dictionary of NumPy arrays to Haiku parameters.

  Defaults to FP32 when ``bf16_residency`` is ``None`` or ``False`` so standalone
  FP32 callers never receive downcast weights. BF16-configured runners should pass
  ``bf16_residency=bf16_weight_residency_enabled()`` explicitly to fuse
  ``left_``/``right_`` parameters and convert verified BF16-only
  Evoformer/extra-MSA/template stack weight matrices to ``jnp.bfloat16`` on CPU
  before H2D transfer.
  """
  P, bytes_saved = prepare_haiku_params_cpu(
      params,
      fuse=fuse,
      bf16_residency=bf16_residency,
      consume_input=False,
  )
  return haiku_params_to_device(P, bytes_saved, model_name=model_name)