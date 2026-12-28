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
# Modified for TurboCraft2 (hoisted IPA pair bias and structure-module optimizations);
# Ariax Bio, LLC modifications are governed by LICENSE; underlying AlphaFold 2
# code remains governed by Apache-2.0 (see LICENSES/Apache-2.0.txt).

"""Modules and utilities for the structure module."""

from bindcraft._engine import kernel_env
from bindcraft._engine import cuda as cuda_engine
from bindcraft._engine import metal as metal_engine
import functools
from typing import Dict
from bindcraft.af import accel
from bindcraft.af.alphafold.common import residue_constants
from bindcraft.af.alphafold.model import all_atom
from bindcraft.af.alphafold.model import common_modules
from bindcraft.af.alphafold.model import prng
from bindcraft.af.alphafold.model import quat_affine
from bindcraft.af.alphafold.model import r3
from bindcraft.af.alphafold.model import utils
import haiku as hk
import jax
from bindcraft._engine import tpu
import jax.numpy as jnp
import ml_collections
import numpy as np


MONOMER_FAST_SM_ENV = 'TC2_CUDA_MONOMER_FAST_SM'
_FALSE_ENV_VALUES = frozenset({'0', 'false', 'f', 'no', 'n', 'off'})
_INV_SQRT3 = float(np.sqrt(1.0 / 3.0))


METAL_MONOMER_FAST_SM_ENV = 'TC2_METAL_MONOMER_FAST_SM'
TPU_MONOMER_FAST_SM_ENV = 'BC2_TPU_FAST_MONOMER_SM'


def _tpu_monomer_sm_active() -> bool:
  return tpu.is_tpu_backend() or (
      not metal_engine.is_metal_backend() and not cuda_engine.is_cuda_backend()
      and bool(kernel_env(TPU_MONOMER_FAST_SM_ENV, '').strip())
  )


def monomer_fast_sm_enabled(global_config=None) -> bool:
  """Respect the active backend's strict FP32 monomer SM policy."""
  if global_config is not None and not bool(global_config.get('fast_kernels', False)):
    return False
  if not accel.fast_kernels_enabled():
    return False
  try:
    if hk.running_init():
      return False
  except ValueError:
    pass
  if metal_engine.is_metal_backend():
    return kernel_env(METAL_MONOMER_FAST_SM_ENV, '1').strip().lower() not in _FALSE_ENV_VALUES
  if _tpu_monomer_sm_active():
    policy = tpu.active_tpu_runtime_policy()
    if policy is not None and not policy.fast_kernels:
      return False
    return kernel_env(TPU_MONOMER_FAST_SM_ENV, '1').strip().lower() not in _FALSE_ENV_VALUES
  raw = kernel_env(MONOMER_FAST_SM_ENV, '').strip().lower()
  if raw:
    return raw not in _FALSE_ENV_VALUES
  if cuda_engine.is_cuda_backend():
    return True
  return kernel_env(METAL_MONOMER_FAST_SM_ENV, '0').strip().lower() not in _FALSE_ENV_VALUES


def squared_difference(x, y):
  return jnp.square(x - y)


class InvariantPointAttention(hk.Module):
  """Invariant Point attention module.

  The high-level idea is that this attention module works over a set of points
  and associated orientations in 3D space (e.g. protein residues).

  Each residue outputs a set of queries and keys as points in their local
  reference frame.  The attention is then defined as the euclidean distance
  between the queries and keys in the global frame.

  Jumper et al. (2021) Suppl. Alg. 22 "InvariantPointAttention"
  """

  def __init__(self,
               config,
               global_config,
               dist_epsilon=1e-8,
               name='invariant_point_attention'):
    """Initialize.

    Args:
      config: Structure Module Config
      global_config: Global Config of Model.
      dist_epsilon: Small value to avoid NaN in distance calculation.
      name: Haiku Module name.
    """
    super().__init__(name=name)

    self._dist_epsilon = dist_epsilon
    self._zero_initialize_last = global_config.zero_init

    self.config = config

    self.global_config = global_config

  def __call__(self,
               inputs_1d,
               inputs_2d,
               mask,
               affine,
               attention_2d_bias=None,
               only_attention_2d_bias=False,
               pair_ln_bundle=None,
               attention_2d_bias_scaled=False):
    """Compute geometry-aware attention.

    Given a set of query residues (defined by affines and associated scalar
    features), this function computes geometry-aware attention between the
    query residues and target residues.

    The residues produce points in their local reference frame, which
    are converted into the global frame in order to compute attention via
    euclidean distance.

    Equivalently, the target residues produce points in their local frame to be
    used as attention values, which are converted into the query residues'
    local frames.

    Args:
      inputs_1d: (N, C) 1D input embedding that is the basis for the
        scalar queries.
      inputs_2d: (N, M, C') 2D input embedding, used for biases and values.
      mask: (N, 1) mask to indicate which elements of inputs_1d participate
        in the attention.
      affine: QuatAffine object describing the position and orientation of
        every element in inputs_1d.
      attention_2d_bias: Optional precomputed (H, N, N) pair attention bias.
      only_attention_2d_bias: If True, compute and return only (H, N, N) bias.
      attention_2d_bias_scaled: True if ``attention_2d_bias`` already includes
        the ``sqrt(1/3)`` logit scale factor.

    Returns:
      Transformation of the input embedding (or (H, N, N) bias if
      ``only_attention_2d_bias`` is True).
    """
    # Improve readability by removing a large number of 'self's.
    num_head = self.config.num_head
    num_scalar_qk = self.config.num_scalar_qk
    num_point_qk = self.config.num_point_qk
    num_scalar_v = self.config.num_scalar_v
    num_point_v = self.config.num_point_v
    num_output = self.config.num_channel

    assert num_scalar_qk > 0
    assert num_point_qk > 0
    assert num_point_v > 0

    if metal_engine.is_metal_backend():
      if only_attention_2d_bias:
        if pair_ln_bundle is not None:
          raw_p, ln_mu, ln_rs, p_scale, p_offset = pair_ln_bundle
          c_in_2d = int(raw_p.shape[-1])
          with hk.experimental.name_scope('attention_2d'):
            w_init = common_modules.get_initializer_scale('linear', (c_in_2d,))
            w_2d = hk.get_parameter('weights', (c_in_2d, num_head), jnp.float32, init=w_init)
            b_2d = hk.get_parameter('bias', (num_head,), jnp.float32, init=hk.initializers.Constant(0.0))
          if ln_mu is None and ln_rs is None:
            return metal_engine.ipa.metal_flash_ipa_pair_ln_bias(raw_p, p_scale, p_offset, w_2d, b_2d)
          return metal_engine.ipa.remat_pair_ln_linear(raw_p, p_scale, p_offset, w_2d, b_2d)
        return common_modules.Linear(
            num_head, name='attention_2d')(
                utils.ensure_fp32_head_input(inputs_2d, self.global_config))

      use_fast_ipa = (
          not hk.running_init()
          and metal_engine.is_metal_backend()
          and bool(self.global_config.get('fast_kernels', True))
          and accel.fast_ipa_enabled()
      )
      if use_fast_ipa:
        use_fused_ln_ipa = (
            pair_ln_bundle is not None
            and metal_engine.flash_ipa_fused_ln_enabled()
        )
        return self._fast_ipa_call(
            inputs_1d, inputs_2d, mask, affine,
            attention_2d_bias=attention_2d_bias,
            pair_ln_bundle=pair_ln_bundle if use_fused_ln_ipa else None,
            attention_2d_bias_scaled=attention_2d_bias_scaled)

    tpu_ipa_mode = 'off'
    if (
        not hk.running_init()
        and bool(self.global_config.get('fast_kernels', True))
    ):
      tpu_ipa_mode = tpu.tpu_ipa_mode(self.global_config)
    use_tpu_ipa = tpu_ipa_mode != 'off'
    fast_sm = monomer_fast_sm_enabled(self.global_config)
    tpu_fast_sm = fast_sm and _tpu_monomer_sm_active()
    dot_prec = jax.lax.Precision.HIGHEST if (use_tpu_ipa or tpu_fast_sm) else None

    if only_attention_2d_bias:
      inputs_2d = utils.ensure_fp32_head_input(inputs_2d, self.global_config)
      attention_2d = common_modules.Linear(
          num_head, precision=dot_prec, name='attention_2d')(inputs_2d)
      return jnp.transpose(attention_2d, [2, 0, 1])

    num_residues, _ = inputs_1d.shape

    if fast_sm and tpu_fast_sm:
      c_in = int(inputs_1d.shape[-1])
      in_dtype = inputs_1d.dtype

      def _get_lin_params(scope_name, out_dim):
        with hk.experimental.name_scope(scope_name):
          w_init = common_modules.get_initializer_scale('linear', (c_in,))
          w = hk.get_parameter('weights', (c_in, out_dim), in_dtype, init=w_init)
          b = hk.get_parameter(
              'bias', (out_dim,), in_dtype, init=hk.initializers.Constant(0.0))
          return w, b

      s_q_dim = num_head * num_scalar_qk
      s_kv_dim = num_head * (num_scalar_v + num_scalar_qk)
      p_q_dim = num_head * 3 * num_point_qk
      p_kv_dim = num_head * 3 * (num_point_qk + num_point_v)
      wq_s, bq_s = _get_lin_params('q_scalar', s_q_dim)
      wkv_s, bkv_s = _get_lin_params('kv_scalar', s_kv_dim)
      wq_p, bq_p = _get_lin_params('q_point_local', p_q_dim)
      wkv_p, bkv_p = _get_lin_params('kv_point_local', p_kv_dim)

      # Single fused wider FP32 scalar+point GEMM and single affine.apply_to_point,
      # preserving exact Haiku parameter scopes and strict IEEE-FP32 precision.
      w_all = jnp.concatenate([wq_s, wkv_s, wq_p, wkv_p], axis=1)
      b_all = jnp.concatenate([bq_s, bkv_s, bq_p, bkv_p], axis=0)
      proj_all = jnp.matmul(
          inputs_1d, w_all, precision=jax.lax.Precision.HIGHEST) + b_all

      off_skv = s_q_dim
      off_pq = off_skv + s_kv_dim
      off_pkv = off_pq + p_q_dim
      q_scalar = jnp.reshape(
          proj_all[:, :off_skv], [num_residues, num_head, num_scalar_qk])
      kv_scalar = jnp.reshape(
          proj_all[:, off_skv:off_pq],
          [num_residues, num_head, num_scalar_v + num_scalar_qk])
      k_scalar, v_scalar = jnp.split(kv_scalar, [num_scalar_qk], axis=-1)

      q_loc = jnp.split(proj_all[:, off_pq:off_pkv], 3, axis=-1)
      kv_loc = jnp.split(proj_all[:, off_pkv:], 3, axis=-1)
      qkv_loc = [
          jnp.concatenate([ql, kvl], axis=-1) for ql, kvl in zip(q_loc, kv_loc)
      ]
      qkv_global = affine.apply_to_point(qkv_loc, extra_dims=1)
      q_pt_split = num_head * num_point_qk
      q_point = [
          jnp.reshape(x[:, :q_pt_split], [num_residues, num_head, num_point_qk])
          for x in qkv_global
      ]
      kv_point_global = [
          jnp.reshape(
              x[:, q_pt_split:],
              [num_residues, num_head, num_point_qk + num_point_v])
          for x in qkv_global
      ]
      k_point, v_point = list(zip(*[
          jnp.split(x, [num_point_qk], axis=-1)
          for x in kv_point_global
      ]))
    else:
      # Construct scalar queries of shape:
      # [num_query_residues, num_head, num_points]
      q_scalar = common_modules.Linear(
          num_head * num_scalar_qk, precision=dot_prec, name='q_scalar')(
              inputs_1d)
      q_scalar = jnp.reshape(
          q_scalar, [num_residues, num_head, num_scalar_qk])

      # Construct scalar keys/values of shape:
      # [num_target_residues, num_head, num_points]
      kv_scalar = common_modules.Linear(
          num_head * (num_scalar_v + num_scalar_qk), precision=dot_prec, name='kv_scalar')(
              inputs_1d)
      kv_scalar = jnp.reshape(kv_scalar,
                              [num_residues, num_head,
                               num_scalar_v + num_scalar_qk])
      k_scalar, v_scalar = jnp.split(kv_scalar, [num_scalar_qk], axis=-1)

      # Construct query points of shape:
      # [num_residues, num_head, num_point_qk]

      # First construct query points in local frame.
      q_point_local = common_modules.Linear(
          num_head * 3 * num_point_qk, precision=dot_prec, name='q_point_local')(
              inputs_1d)
      q_point_local = jnp.split(q_point_local, 3, axis=-1)
      # Project query points into global frame.
      q_point_global = affine.apply_to_point(q_point_local, extra_dims=1)
      # Reshape query point for later use.
      q_point = [
          jnp.reshape(x, [num_residues, num_head, num_point_qk])
          for x in q_point_global]

      # Construct key and value points.
      # Key points have shape [num_residues, num_head, num_point_qk]
      # Value points have shape [num_residues, num_head, num_point_v]

      # Construct key and value points in local frame.
      kv_point_local = common_modules.Linear(
          num_head * 3 * (num_point_qk + num_point_v), precision=dot_prec, name='kv_point_local')(
              inputs_1d)
      kv_point_local = jnp.split(kv_point_local, 3, axis=-1)
      # Project key and value points into global frame.
      kv_point_global = affine.apply_to_point(kv_point_local, extra_dims=1)
      kv_point_global = [
          jnp.reshape(x, [num_residues,
                          num_head, (num_point_qk + num_point_v)])
          for x in kv_point_global]
      # Split key and value points.
      k_point, v_point = list(
          zip(*[
              jnp.split(x, [num_point_qk,], axis=-1)
              for x in kv_point_global
          ]))

    # We assume that all queries and keys come iid from N(0, 1) distribution
    # and compute the variances of the attention logits.
    # Each scalar pair (q, k) contributes Var q*k = 1
    scalar_variance = max(num_scalar_qk, 1) * 1.
    # Each point pair (q, k) contributes Var [0.5 ||q||^2 - <q, k>] = 9 / 2
    point_variance = max(num_point_qk, 1) * 9. / 2

    # Allocate equal variance to scalar, point and attention 2d parts so that
    # the sum is 1.

    num_logit_terms = 3

    scalar_weights = np.sqrt(1.0 / (num_logit_terms * scalar_variance))
    point_weights = np.sqrt(1.0 / (num_logit_terms * point_variance))
    attention_2d_weights = _INV_SQRT3

    # Trainable per-head weights for points.
    trainable_point_weights = jax.nn.softplus(hk.get_parameter(
        'trainable_point_weights', shape=[num_head],
        # softplus^{-1} (1)
        init=hk.initializers.Constant(np.log(np.exp(1.) - 1.))))
    point_weights_1d = np.sqrt(1.0 / (num_logit_terms * point_variance)) * trainable_point_weights
    point_weights = jnp.expand_dims(point_weights_1d, axis=1)

    v_point = [jnp.swapaxes(x, -2, -3) for x in v_point]

    if use_tpu_ipa:
      attn_qk_point = tpu.compute_ipa_attn_qk_point_hqk(
          q_point[0], q_point[1], q_point[2],
          k_point[0], k_point[1], k_point[2],
          point_weights_1d,
          mask=mask,
          mode=tpu_ipa_mode)
    else:
      q_point = [jnp.swapaxes(x, -2, -3) for x in q_point]
      k_point = [jnp.swapaxes(x, -2, -3) for x in k_point]
      dist2 = [
          squared_difference(qx[:, :, None, :], kx[:, None, :, :])
          for qx, kx in zip(q_point, k_point)
      ]
      dist2 = sum(dist2)
      attn_qk_point = -0.5 * jnp.sum(
          point_weights[:, None, None, :] * dist2, axis=-1)

    v = jnp.swapaxes(v_scalar, -2, -3)
    q = jnp.swapaxes(scalar_weights * q_scalar, -2, -3)
    k = jnp.swapaxes(k_scalar, -2, -3)
    attn_qk_scalar = jnp.matmul(q, jnp.swapaxes(k, -2, -1), precision=dot_prec)
    attn_logits = attn_qk_scalar + attn_qk_point

    inputs_2d = utils.ensure_fp32_head_input(inputs_2d, self.global_config)
    if attention_2d_bias is None:
      attention_2d = common_modules.Linear(
          num_head, precision=dot_prec, name='attention_2d')(inputs_2d)
      attention_2d = jnp.transpose(attention_2d, [2, 0, 1])
      attention_2d = attention_2d_weights * attention_2d
    else:
      attention_2d = (
          attention_2d_bias
          if attention_2d_bias_scaled
          else attention_2d_weights * attention_2d_bias
      )
    attn_logits += attention_2d

    mask_2d = mask * jnp.swapaxes(mask, -1, -2)
    attn_logits -= 1e5 * (1. - mask_2d)

    # [num_head, num_query_residues, num_target_residues]
    attn = jax.nn.softmax(attn_logits)

    # [num_head, num_query_residues, num_head * num_scalar_v]
    result_scalar = jnp.matmul(attn, v, precision=dot_prec)

    # For point result, implement matmul manually so that it will be a float32
    # on TPU.  This is equivalent to
    # result_point_global = [jnp.einsum('bhqk,bhkc->bhqc', attn, vx)
    #                        for vx in v_point]
    # but on the TPU, doing the multiply and reduce_sum ensures the
    # computation happens in float32 instead of bfloat16.
    if use_tpu_ipa or tpu_fast_sm:
      result_point_global = [
          jnp.matmul(attn, vx, precision=jax.lax.Precision.HIGHEST)
          for vx in v_point]
    else:
      result_point_global = [jnp.sum(
          attn[:, :, :, None] * vx[:, None, :, :],
          axis=-2) for vx in v_point]

    # [num_query_residues, num_head, num_head * num_(scalar|point)_v]
    result_scalar = jnp.swapaxes(result_scalar, -2, -3)
    result_point_global = [
        jnp.swapaxes(x, -2, -3)
        for x in result_point_global]

    # Features used in the linear output projection. Should have the size
    # [num_query_residues, ?]
    output_features = []

    result_scalar = jnp.reshape(
        result_scalar, [num_residues, num_head * num_scalar_v])
    output_features.append(result_scalar)

    result_point_global = [
        jnp.reshape(r, [num_residues, num_head * num_point_v])
        for r in result_point_global]
    result_point_local = affine.invert_point(result_point_global, extra_dims=1)
    output_features.extend(result_point_local)

    output_features.append(jnp.sqrt(self._dist_epsilon +
                                    jnp.square(result_point_local[0]) +
                                    jnp.square(result_point_local[1]) +
                                    jnp.square(result_point_local[2])))

    # Dimensions: h = heads, i and j = residues,
    # c = inputs_2d channels
    # Contraction happens over the second residue dimension, similarly to how
    # the usual attention is performed.
    if use_tpu_ipa or tpu_fast_sm:
      result_attention_over_2d = jnp.matmul(
          jnp.swapaxes(attn, 0, 1), inputs_2d, precision=jax.lax.Precision.HIGHEST)
    else:
      result_attention_over_2d = jnp.einsum('hij, ijc->ihc', attn, inputs_2d)
    num_out = num_head * result_attention_over_2d.shape[-1]
    output_features.append(
        jnp.reshape(result_attention_over_2d,
                    [num_residues, num_out]))

    final_init = 'zeros' if self._zero_initialize_last else 'linear'

    final_act = jnp.concatenate(output_features, axis=-1)

    return common_modules.Linear(
        num_output,
        initializer=final_init,
        precision=dot_prec,
        name='output_projection')(final_act)


  @hk.transparent
  def _fast_ipa_call(
      self,
      inputs_1d,
      inputs_2d,
      mask,
      affine,
      *,
      attention_2d_bias=None,
      pair_ln_bundle=None,
      attention_2d_bias_scaled=False,
  ):
    """Exact IEEE-FP32 monomer IPA (Metal Flash-IPA / fused-LN or algebraic fallback).

    Preserves exact monomer AlphaFold 2 Haiku parameter names (`q_scalar`, `kv_scalar`,
    `q_point_local`, `kv_point_local`, `trainable_point_weights`, `attention_2d`,
    `output_projection`) so existing `model_*_ptm` checkpoints load identically.
    """
    num_residues, _ = inputs_1d.shape
    num_head = self.config.num_head
    num_scalar_qk = self.config.num_scalar_qk
    num_point_qk = self.config.num_point_qk
    num_scalar_v = self.config.num_scalar_v
    num_point_v = self.config.num_point_v
    num_output = self.config.num_channel

    assert num_scalar_qk > 0
    assert num_point_qk > 0
    assert num_point_v > 0

    use_flash = (pair_ln_bundle is not None) or metal_engine.flash_ipa_enabled()
    if not use_flash and inputs_2d is not None:
      inputs_2d = utils.ensure_fp32_head_input(inputs_2d, self.global_config)

    fast_sm = monomer_fast_sm_enabled(self.global_config)
    if fast_sm:
      c_in = int(inputs_1d.shape[-1])
      in_dtype = inputs_1d.dtype

      def _get_lin_params(scope_name, out_dim):
        with hk.experimental.name_scope(scope_name):
          w_init = common_modules.get_initializer_scale('linear', (c_in,))
          w = hk.get_parameter('weights', (c_in, out_dim), in_dtype, init=w_init)
          b = hk.get_parameter(
              'bias', (out_dim,), in_dtype, init=hk.initializers.Constant(0.0))
          return w, b

      s_q_dim = num_head * num_scalar_qk
      s_kv_dim = num_head * (num_scalar_v + num_scalar_qk)
      p_q_dim = num_head * 3 * num_point_qk
      p_kv_dim = num_head * 3 * (num_point_qk + num_point_v)
      wq_s, bq_s = _get_lin_params('q_scalar', s_q_dim)
      wkv_s, bkv_s = _get_lin_params('kv_scalar', s_kv_dim)
      wq_p, bq_p = _get_lin_params('q_point_local', p_q_dim)
      wkv_p, bkv_p = _get_lin_params('kv_point_local', p_kv_dim)

      # Single fused scalar+point GEMM and single affine.apply_to_point, preserving
      # exact monomer Haiku parameter scopes and precision=HIGHEST.
      w_all = jnp.concatenate([wq_s, wkv_s, wq_p, wkv_p], axis=1)
      b_all = jnp.concatenate([bq_s, bkv_s, bq_p, bkv_p], axis=0)
      proj_all = jnp.matmul(
          inputs_1d, w_all, precision=jax.lax.Precision.HIGHEST) + b_all

      off_skv = s_q_dim
      off_pq = off_skv + s_kv_dim
      off_pkv = off_pq + p_q_dim
      q_scalar = jnp.reshape(
          proj_all[:, :off_skv], [num_residues, num_head, num_scalar_qk])
      kv_scalar = jnp.reshape(
          proj_all[:, off_skv:off_pq],
          [num_residues, num_head, num_scalar_v + num_scalar_qk])
      k_scalar, v_scalar = jnp.split(kv_scalar, [num_scalar_qk], axis=-1)

      q_loc = jnp.split(proj_all[:, off_pq:off_pkv], 3, axis=-1)
      kv_loc = jnp.split(proj_all[:, off_pkv:], 3, axis=-1)
      qkv_loc = [
          jnp.concatenate([ql, kvl], axis=-1) for ql, kvl in zip(q_loc, kv_loc)
      ]
      qkv_global = affine.apply_to_point(qkv_loc, extra_dims=1)
      q_pt_split = num_head * num_point_qk
      q_point = [
          jnp.reshape(x[:, :q_pt_split], [num_residues, num_head, num_point_qk])
          for x in qkv_global
      ]
      kv_point_global = [
          jnp.reshape(
              x[:, q_pt_split:],
              [num_residues, num_head, num_point_qk + num_point_v])
          for x in qkv_global
      ]
      k_point, v_point = list(zip(*[
          jnp.split(x, [num_point_qk], axis=-1)
          for x in kv_point_global
      ]))
    else:
      q_scalar = common_modules.Linear(
          num_head * num_scalar_qk, name='q_scalar')(inputs_1d)
      q_scalar = jnp.reshape(q_scalar, [num_residues, num_head, num_scalar_qk])

      kv_scalar = common_modules.Linear(
          num_head * (num_scalar_v + num_scalar_qk), name='kv_scalar')(inputs_1d)
      kv_scalar = jnp.reshape(
          kv_scalar, [num_residues, num_head, num_scalar_v + num_scalar_qk])
      k_scalar, v_scalar = jnp.split(kv_scalar, [num_scalar_qk], axis=-1)

      q_point_local = common_modules.Linear(
          num_head * 3 * num_point_qk, name='q_point_local')(inputs_1d)
      q_point_local = jnp.split(q_point_local, 3, axis=-1)
      q_point_global = affine.apply_to_point(q_point_local, extra_dims=1)
      q_point = [
          jnp.reshape(x, [num_residues, num_head, num_point_qk])
          for x in q_point_global]

      kv_point_local = common_modules.Linear(
          num_head * 3 * (num_point_qk + num_point_v), name='kv_point_local')(inputs_1d)
      kv_point_local = jnp.split(kv_point_local, 3, axis=-1)
      kv_point_global = affine.apply_to_point(kv_point_local, extra_dims=1)
      kv_point_global = [
          jnp.reshape(x, [num_residues, num_head, num_point_qk + num_point_v])
          for x in kv_point_global]
      k_point, v_point = list(zip(*[
          jnp.split(x, [num_point_qk], axis=-1)
          for x in kv_point_global
      ]))

    scalar_variance = max(num_scalar_qk, 1) * 1.
    point_variance = max(num_point_qk, 1) * 9. / 2
    num_logit_terms = 3
    w_s = float(np.sqrt(1.0 / (num_logit_terms * scalar_variance)))
    w_c = float(np.sqrt(1.0 / (num_logit_terms * point_variance)))
    w_b = _INV_SQRT3

    trainable_point_weights = jax.nn.softplus(hk.get_parameter(
        'trainable_point_weights', shape=[num_head],
        init=hk.initializers.Constant(np.log(np.exp(1.) - 1.))))

    bias_was_precomputed = attention_2d_bias is not None
    if not bias_was_precomputed:
      if pair_ln_bundle is not None:
        raw_p, _, _, p_scale, p_offset = pair_ln_bundle
        c_in_2d = int(raw_p.shape[-1])
        with hk.experimental.name_scope('attention_2d'):
          w_init = common_modules.get_initializer_scale('linear', (c_in_2d,))
          w_2d = hk.get_parameter('weights', (c_in_2d, num_head), jnp.float32, init=w_init)
          b_2d = hk.get_parameter('bias', (num_head,), jnp.float32, init=hk.initializers.Constant(0.0))
        attention_2d_bias = metal_engine.ipa.remat_pair_ln_linear(raw_p, p_scale, p_offset, w_2d, b_2d)
      else:
        attention_2d_bias = common_modules.Linear(
            num_head, name='attention_2d')(
                utils.ensure_fp32_head_input(inputs_2d, self.global_config))

    mask_2d = mask * jnp.swapaxes(mask, -1, -2)
    # Apply monomer sqrt(1/3) scaling per logit term and pass w_l=1.0 so the
    # -1e5 mask penalty remains unscaled (matching stock folding.py:224).
    scaled_bias = (
        attention_2d_bias
        if (bias_was_precomputed and attention_2d_bias_scaled)
        else attention_2d_bias * w_b
    )

    if use_flash:
      q_pt_vec = jnp.stack(q_point, axis=-1)
      k_pt_vec = jnp.stack(k_point, axis=-1)
      v_pt_vec = jnp.stack(v_point, axis=-1)
      if pair_ln_bundle is not None:
        raw_p, ln_mean, ln_rstd, p_scale, p_offset = pair_ln_bundle
        result_scalar, res_pt, result_attention_over_2d = metal_engine.backend.structure_module(
            q_scalar * w_s,
            k_scalar,
            v_scalar,
            q_pt_vec,
            k_pt_vec,
            v_pt_vec,
            raw_p,
            scaled_bias,
            mask_2d,
            trainable_point_weights,
            pair_ln_mean=ln_mean, pair_ln_rstd=ln_rstd,
            pair_ln_scale=p_scale, pair_ln_offset=p_offset,
            w_c=w_c,
            w_l=1.0,
        )
      else:
        result_scalar, res_pt, result_attention_over_2d = metal_engine.backend.structure_module(
            q_scalar * w_s,
            k_scalar,
            v_scalar,
            q_pt_vec,
            k_pt_vec,
            v_pt_vec,
            inputs_2d,
            scaled_bias,
            mask_2d,
            trainable_point_weights,
            w_c=w_c,
            w_l=1.0,
        )
      result_point_global = [
          jnp.reshape(res_pt[..., d], [num_residues, num_head * num_point_v])
          for d in range(3)
      ]
    else:
      qx, qy, qz = q_point
      kx, ky, kz = k_point
      vx, vy, vz = v_point
      pw = w_c * trainable_point_weights
      k_norm2 = jnp.sum(kx * kx + ky * ky + kz * kz, axis=-1)
      k_bias = (-0.5 * pw[None, :] * k_norm2)[None, :, :]
      pw_b = pw[None, :, None]
      q_pt = jnp.concatenate([qx, qy, qz], axis=-1) * pw_b
      k_pt = jnp.concatenate([kx, ky, kz], axis=-1)
      attn_logits = (
          jnp.einsum('qhc,khc->qkh', q_scalar * w_s, k_scalar, precision=jax.lax.Precision.HIGHEST)
          + jnp.einsum('qhp,khp->qkh', q_pt, k_pt, precision=jax.lax.Precision.HIGHEST)
          + k_bias
          + scaled_bias
      )
      attn_logits = attn_logits - 1e5 * (1. - mask_2d[..., None])
      attn = jax.nn.softmax(attn_logits, axis=-2)

      result_scalar = jnp.einsum('qkh,khc->qhc', attn, v_scalar, precision=jax.lax.Precision.HIGHEST)
      v_xyz = jnp.concatenate([vx, vy, vz], axis=-1)
      res_xyz = jnp.einsum('qkh,khp->qhp', attn, v_xyz, precision=jax.lax.Precision.HIGHEST)
      result_point_global = [
          jnp.reshape(res_xyz[:, :, :num_point_v], [num_residues, num_head * num_point_v]),
          jnp.reshape(res_xyz[:, :, num_point_v:2 * num_point_v], [num_residues, num_head * num_point_v]),
          jnp.reshape(res_xyz[:, :, 2 * num_point_v:], [num_residues, num_head * num_point_v]),
      ]
      result_attention_over_2d = jnp.einsum('ijh,ijc->ihc', attn, inputs_2d, precision=jax.lax.Precision.HIGHEST)

    output_features = [jnp.reshape(result_scalar, [num_residues, num_head * num_scalar_v])]
    result_point_local = affine.invert_point(result_point_global, extra_dims=1)
    output_features.extend(result_point_local)
    output_features.append(jnp.sqrt(self._dist_epsilon +
                                    jnp.square(result_point_local[0]) +
                                    jnp.square(result_point_local[1]) +
                                    jnp.square(result_point_local[2])))
    num_out = num_head * result_attention_over_2d.shape[-1]
    output_features.append(jnp.reshape(result_attention_over_2d, [num_residues, num_out]))

    final_init = 'zeros' if self._zero_initialize_last else 'linear'
    final_act = jnp.concatenate(output_features, axis=-1)
    return common_modules.Linear(
        num_output,
        initializer=final_init,
        name='output_projection')(final_act)


class FoldIteration(hk.Module):
  """A single iteration of the main structure module loop.

  Jumper et al. (2021) Suppl. Alg. 20 "StructureModule" lines 6-21

  First, each residue attends to all residues using InvariantPointAttention.
  Then, we apply transition layers to update the hidden representations.
  Finally, we use the hidden representations to produce an update to the
  affine of each residue.
  """

  def __init__(self, config, global_config,
               name='fold_iteration'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config
    self._ipa_module = None

  def __call__(self,
               activations,
               sequence_mask,
               update_affine,
               initial_act,
               use_dropout,
               safe_key=None,
               static_feat_2d=None,
               aatype=None,
               *,
               attention_2d_bias=None,
               only_attention_2d_bias=False,
               pair_ln_bundle=None,
               attention_2d_bias_scaled=False,
               compute_sidechain: bool = True):
    c = self.config
    if self._ipa_module is None:
      self._ipa_module = InvariantPointAttention(self.config, self.global_config)
    attention_module = self._ipa_module
    if only_attention_2d_bias:
      return attention_module(
          inputs_1d=None,
          inputs_2d=static_feat_2d,
          mask=None,
          affine=None,
          only_attention_2d_bias=True,
          pair_ln_bundle=pair_ln_bundle)

    skip_all_dropout = (
        monomer_fast_sm_enabled(self.global_config)
        and prng.should_skip_dropout(
            getattr(c, 'dropout', 0.0), self.global_config, use_dropout)
    )
    if safe_key is None:
      safe_key = None if skip_all_dropout else prng.SafeKey(hk.next_rng_key())

    def safe_dropout_fn(tensor, safe_key):
      if prng.should_skip_dropout(getattr(c, 'dropout', 0.0), self.global_config, use_dropout):
        return tensor
      return prng.safe_dropout(
          tensor=tensor,
          safe_key=safe_key,
          rate=jnp.where(use_dropout, c.dropout, 0))

    affine = quat_affine.QuatAffine.from_tensor(activations['affine'])

    act = activations['act']
    # Attention
    attn = attention_module(
        inputs_1d=act,
        inputs_2d=static_feat_2d,
        mask=sequence_mask,
        affine=affine,
        attention_2d_bias=attention_2d_bias,
        pair_ln_bundle=pair_ln_bundle,
        attention_2d_bias_scaled=attention_2d_bias_scaled)
    act += attn
    safe_key, *sub_keys = prng.safe_split(safe_key, 3, skip=skip_all_dropout)
    sub_keys = iter(sub_keys)
    act = safe_dropout_fn(act, next(sub_keys))
    act = common_modules.LayerNorm(
        axis=[-1],
        create_scale=True,
        create_offset=True,
        name='attention_layer_norm')(
            act)

    final_init = 'zeros' if self.global_config.zero_init else 'linear'

    # Transition
    input_act = act
    for i in range(c.num_layer_in_transition):
      init = 'relu' if i < c.num_layer_in_transition - 1 else final_init
      act = common_modules.Linear(
          c.num_channel,
          initializer=init,
          name='transition')(
              act)
      if i < c.num_layer_in_transition - 1:
        act = jax.nn.relu(act)
    act += input_act
    act = safe_dropout_fn(act, next(sub_keys))
    act = common_modules.LayerNorm(
        axis=[-1],
        create_scale=True,
        create_offset=True,
        name='transition_layer_norm')(act)

    if update_affine:
      # This block corresponds to
      # Jumper et al. (2021) Alg. 23 "Backbone update"
      affine_update_size = 6

      # Affine update
      affine_update = common_modules.Linear(
          affine_update_size,
          initializer=final_init,
          name='affine_update')(
              act)

      affine = affine.pre_compose(affine_update)

    outputs = {'affine': affine.to_tensor()}
    if compute_sidechain:
      outputs['sc'] = MultiRigidSidechain(c.sidechain, self.global_config)(
          affine.scale_translation(c.position_scale), [act, initial_act], aatype)

    # affine = affine.apply_rotation_tensor_fn(jax.lax.stop_gradient)

    new_activations = {
        'act': act,
        'affine': affine.to_tensor()
    }
    return new_activations, outputs


def generate_affines(representations, batch, config, global_config, safe_key):
  """Generate predicted affines for a single chain.

  Jumper et al. (2021) Suppl. Alg. 20 "StructureModule"

  This is the main part of the structure module - it iteratively applies
  folding to produce a set of predicted residue positions.

  Args:
    representations: Representations dictionary.
    batch: Batch dictionary.
    config: Config for the structure module.
    global_config: Global config.
    safe_key: A prng.SafeKey object that wraps a PRNG key.

  Returns:
    A dictionary containing residue affines and sidechain positions.
  """
  c = config
  sequence_mask = batch['seq_mask'][:, None]

  act = common_modules.LayerNorm(
      axis=[-1],
      create_scale=True,
      create_offset=True,
      name='single_layer_norm')(
          representations['single'])

  initial_act = act
  act = common_modules.Linear(
      c.num_channel, name='initial_projection')(
          act)

  if "initial_atom_pos" in batch:
    atom = residue_constants.atom_order
    atom_pos = batch["initial_atom_pos"]
    if global_config.bfloat16:
      atom_pos = atom_pos.astype(jnp.float32)
    rot, trans = quat_affine.make_transform_from_reference(
        n_xyz=atom_pos[:, atom["N"]],
        ca_xyz=atom_pos[:, atom["CA"]],
        c_xyz=atom_pos[:, atom["C"]])
    
    affine = quat_affine.QuatAffine(
        quaternion=quat_affine.rot_to_quat(rot, unstack_inputs=True),
        translation=trans,
        rotation=rot,
        unstack_inputs=True).scale_translation(1/c.position_scale)
  else:
    affine = generate_new_affine(sequence_mask)

  fold_iteration = FoldIteration(
      c, global_config, name='fold_iteration')

  assert len(batch['seq_mask'].shape) == 1

  activations = {'act': act,
                 'affine': affine.to_tensor(),
                 }

  gc_training = bool(global_config.get('is_training', False))
  batch_training = batch.get('is_training', False)
  if isinstance(batch_training, jax.core.Tracer):
    bt_flag = True
  elif batch_training is None:
    bt_flag = False
  elif isinstance(batch_training, (bool, np.bool_)):
    bt_flag = bool(batch_training)
  else:
    try:
      bt_arr = np.asarray(batch_training)
      bt_flag = bool(np.any(bt_arr)) if bt_arr.dtype == np.bool_ else bool(
          np.any(~np.isfinite(bt_arr)) or np.any(bt_arr > 0)
      )
    except Exception:
      bt_flag = True
  is_training = gc_training or bt_flag
  raw_pair = representations['pair']
  use_metal_fast_ipa = (
      not hk.running_init()
      and not is_training
      and metal_engine.is_metal_backend()
      and bool(global_config.get('fast_kernels', True))
      and accel.fast_ipa_enabled()
  )
  use_fused_ln_ipa = (
      use_metal_fast_ipa
      and not bool(global_config.get('bfloat16_output', False))
      and raw_pair.dtype == jnp.bfloat16
      and metal_engine.flash_ipa_fused_ln_enabled()
  )
  hoist_ipa_pair_bias = use_metal_fast_ipa or (
      not is_training and not metal_engine.is_metal_backend()
      and monomer_fast_sm_enabled(global_config)
      and _tpu_monomer_sm_active()
  )
  use_pair_ln_bias = (
      use_fused_ln_ipa
      and hoist_ipa_pair_bias
      and metal_engine.ipa.ipa_pair_ln_bias_enabled()
  )
  if use_fused_ln_ipa:
    c_z = int(raw_pair.shape[-1])
    with hk.experimental.name_scope('pair_layer_norm'):
      pair_ln_scale = hk.get_parameter(
          'scale', (c_z,), jnp.float32, init=hk.initializers.Constant(1.0))
      pair_ln_offset = hk.get_parameter(
          'offset', (c_z,), jnp.float32, init=hk.initializers.Constant(0.0))
    if use_pair_ln_bias:
      pair_ln_bundle = (
          raw_pair,
          None,
          None,
          pair_ln_scale,
          pair_ln_offset,
      )
    else:
      ln_mean, ln_rstd = metal_engine.ipa.compute_pair_ln_stats(raw_pair)
      pair_ln_bundle = (
          raw_pair,
          jax.lax.stop_gradient(ln_mean),
          jax.lax.stop_gradient(ln_rstd),
          pair_ln_scale,
          pair_ln_offset,
      )
    act_2d = None
  else:
    pair_ln_bundle = None
    act_2d = common_modules.LayerNorm(
        axis=[-1],
        create_scale=True,
        create_offset=True,
        name='pair_layer_norm')(
            utils.ensure_fp32_head_input(raw_pair, global_config))

  fast_sm = monomer_fast_sm_enabled(global_config)
  use_dropout = batch.get('use_dropout', False)
  skip_all_dropout = (
      fast_sm
      and prng.should_skip_dropout(
          getattr(c, 'dropout', 0.0), global_config, use_dropout)
  )
  final_iter_sidechain_only = fast_sm and (not is_training) and c.num_layer >= 1
  skip_sc_rec0 = False
  if (
      fast_sm
      and (not is_training)
      and bool(global_config.get('intermediate_recycle', False))
      and bool(global_config.get('fast_kernels', False))
      and not bool(global_config.get('use_dgram', False))
      and c.num_layer >= 1
  ):
    skip_sc_rec0 = accel.rec0_bb_only_enabled()

  if use_pair_ln_bias:
    ln_mean, ln_rstd, attention_2d_bias = fold_iteration(
        None,
        sequence_mask=None,
        update_affine=False,
        initial_act=None,
        use_dropout=use_dropout,
        safe_key=None,
        static_feat_2d=act_2d,
        aatype=None,
        only_attention_2d_bias=True,
        pair_ln_bundle=pair_ln_bundle)
    pair_ln_bundle = (
        raw_pair,
        jax.lax.stop_gradient(ln_mean),
        jax.lax.stop_gradient(ln_rstd),
        pair_ln_scale,
        pair_ln_offset,
    )
  else:
    attention_2d_bias = (
        fold_iteration(
            None,
            sequence_mask=None,
            update_affine=False,
            initial_act=None,
            use_dropout=use_dropout,
            safe_key=None,
            static_feat_2d=act_2d,
            aatype=None,
            only_attention_2d_bias=True,
            pair_ln_bundle=pair_ln_bundle)
        if hoist_ipa_pair_bias
        else None
    )

  attention_2d_bias_scaled = False
  if fast_sm and attention_2d_bias is not None:
    attention_2d_bias = attention_2d_bias * _INV_SQRT3
    attention_2d_bias_scaled = True

  def _run_iter(act, key, *, compute_sidechain: bool):
    return fold_iteration(
        act,
        initial_act=initial_act,
        static_feat_2d=act_2d,
        safe_key=None if key is None else prng.SafeKey(key),
        sequence_mask=sequence_mask,
        update_affine=True,
        aatype=batch['aatype'],
        use_dropout=use_dropout,
        attention_2d_bias=attention_2d_bias,
        pair_ln_bundle=pair_ln_bundle,
        attention_2d_bias_scaled=attention_2d_bias_scaled,
        compute_sidechain=compute_sidechain)

  def _scan_fn(fn, init_carry, xs, length: int):
    if skip_all_dropout:
      return jax.lax.scan(fn, init_carry, xs, length=length)
    return hk.scan(fn, init_carry, xs, length=length)

  if skip_all_dropout:
    keys = None
  else:
    if safe_key is None:
      safe_key = prng.SafeKey(hk.next_rng_key())
    keys = jax.random.split(safe_key.get(), c.num_layer)

  if final_iter_sidechain_only or skip_sc_rec0:
    num_head_layers = c.num_layer - 1
    head_keys = None if keys is None else keys[:-1]
    final_key = None if keys is None else keys[-1]
    if num_head_layers > 0:
      def fold_iter_no_sc(act, key):
        return _run_iter(act, key, compute_sidechain=False)
      activations, head_outputs = _scan_fn(
          fold_iter_no_sc, activations, head_keys, length=num_head_layers)
    else:
      head_outputs = None
    activations, final_output = _run_iter(
        activations, final_key, compute_sidechain=(not skip_sc_rec0))
    if head_outputs is not None:
      all_affines = jnp.concatenate(
          [head_outputs['affine'], final_output['affine'][None]], axis=0)
    else:
      all_affines = final_output['affine'][None]
    if skip_sc_rec0:
      output = {
          'affine': all_affines,
          'sc': None,
      }
    else:
      output = {
          'affine': all_affines,
          'sc': jax.tree_util.tree_map(lambda x: x[None], final_output['sc']),
      }
  else:
    def fold_iter(act, key):
      return _run_iter(act, key, compute_sidechain=True)
    activations, output = _scan_fn(
        fold_iter, activations, keys, length=c.num_layer)

  # Include the activations in the output dict for use by the LDDT-Head.
  output['act'] = activations['act']

  return output


class dummy(hk.Module):
  def __init__(self, config, global_config):
    super().__init__(name="dummy")
  def __call__(self, representations, batch, safe_key=None):
    if safe_key is None:
      safe_key = prng.SafeKey(hk.next_rng_key())
    return {}

class StructureModule(hk.Module):
  """StructureModule as a network head.

  Jumper et al. (2021) Suppl. Alg. 20 "StructureModule"
  """

  def __init__(self, config, global_config,
               name='structure_module'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, representations, batch, safe_key=None):
    c = self.config
    ret = {}

    skip_all_dropout = (
        monomer_fast_sm_enabled(self.global_config)
        and prng.should_skip_dropout(
            getattr(c, 'dropout', 0.0),
            self.global_config,
            batch.get('use_dropout', False))
    )
    if safe_key is None:
      if skip_all_dropout:
        # Preserve stock Haiku entry RNG consumption for downstream modules
        # sharing the transform while still bypassing all per-layer splits in scan.
        if not metal_engine.is_metal_backend():
          hk.maybe_next_rng_key()
        safe_key = None
      else:
        safe_key = prng.SafeKey(hk.next_rng_key())

    output = generate_affines(
        representations=representations,
        batch=batch,
        config=self.config,
        global_config=self.global_config,
        safe_key=safe_key)

    ret['representations'] = {'structure_module': output['act']}

    ret['traj'] = output['affine'] * jnp.array([1.] * 4 + [c.position_scale] * 3)
    if output['sc'] is None:
      # Exact rigid-group-0 backbone atoms (N=0, CA=1, C=2, CB=3) for rec0:
      # zero MultiRigidSidechain MLP, zero chi torsions, zero 14->37 scatter.
      final_affine = quat_affine.QuatAffine.from_tensor(
          output['affine'][-1], normalize=False).scale_translation(c.position_scale)
      aatype = batch['aatype']
      lit_all = jnp.asarray(
          residue_constants.restype_atom14_rigid_group_positions,
          dtype=jnp.float32)  # [21, 14, 3]
      lit_ncacb = lit_all[aatype][:, (0, 1, 2, 4), :]  # [N, 4, 3]
      ncacb_vec = jnp.stack(
          final_affine.apply_to_point(
              [lit_ncacb[..., 0], lit_ncacb[..., 1], lit_ncacb[..., 2]],
              extra_dims=1),
          axis=-1)  # [N, 4, 3]
      lit_mask_ncacb = jnp.asarray(
          residue_constants.restype_atom14_mask,
          dtype=jnp.float32)[aatype][:, (0, 1, 2, 4)]  # [N, 4]
      atom37_mask = batch['atom37_atom_exists']
      ncacb_vec = ncacb_vec * (
          lit_mask_ncacb * atom37_mask[:, :4].astype(lit_mask_ncacb.dtype)
      )[:, :, None]
      atom37_pred_positions = jnp.zeros(
          (aatype.shape[0], 37, 3), dtype=ncacb_vec.dtype
      ).at[:, :4, :].set(ncacb_vec)
      ret['final_atom14_positions'] = jnp.zeros(
          (aatype.shape[0], 14, 3), dtype=ncacb_vec.dtype)
      ret['final_atom14_mask'] = batch['atom14_atom_exists']  # (N, 14)
      ret['final_atom_positions'] = atom37_pred_positions  # (N, 37, 3)
      ret['final_atom_mask'] = atom37_mask  # (N, 37)
      ret['final_affines'] = ret['traj'][-1]
      return ret

    ret['sidechains'] = output['sc']
    atom14_pred_positions = r3.vecs_to_tensor(output['sc']['atom_pos'])[-1]
    ret['final_atom14_positions'] = atom14_pred_positions  # (N, 14, 3)
    ret['final_atom14_mask'] = batch['atom14_atom_exists']  # (N, 14)
    
    atom37_pred_positions = all_atom.atom14_to_atom37(atom14_pred_positions, batch)
    atom37_pred_positions *= batch['atom37_atom_exists'][:, :, None]
    ret['final_atom_positions'] = atom37_pred_positions  # (N, 37, 3)
    ret['final_atom_mask'] = batch['atom37_atom_exists']  # (N, 37)
    ret['final_affines'] = ret['traj'][-1]

    return ret


def compute_renamed_ground_truth(
    batch: Dict[str, jnp.ndarray],
    atom14_pred_positions: jnp.ndarray,
    ) -> Dict[str, jnp.ndarray]:
  """Find optimal renaming of ground truth based on the predicted positions.

  Jumper et al. (2021) Suppl. Alg. 26 "renameSymmetricGroundTruthAtoms"

  This renamed ground truth is then used for all losses,
  such that each loss moves the atoms in the same direction.
  Shape (N).

  Args:
    batch: Dictionary containing:
      * atom14_gt_positions: Ground truth positions.
      * atom14_alt_gt_positions: Ground truth positions with renaming swaps.
      * atom14_atom_is_ambiguous: 1.0 for atoms that are affected by
          renaming swaps.
      * atom14_gt_exists: Mask for which atoms exist in ground truth.
      * atom14_alt_gt_exists: Mask for which atoms exist in ground truth
          after renaming.
      * atom14_atom_exists: Mask for whether each atom is part of the given
          amino acid type.
    atom14_pred_positions: Array of atom positions in global frame with shape
      (N, 14, 3).
  Returns:
    Dictionary containing:
      alt_naming_is_better: Array with 1.0 where alternative swap is better.
      renamed_atom14_gt_positions: Array of optimal ground truth positions
        after renaming swaps are performed.
      renamed_atom14_gt_exists: Mask after renaming swap is performed.
  """
  alt_naming_is_better = all_atom.find_optimal_renaming(
      atom14_gt_positions=batch['atom14_gt_positions'],
      atom14_alt_gt_positions=batch['atom14_alt_gt_positions'],
      atom14_atom_is_ambiguous=batch['atom14_atom_is_ambiguous'],
      atom14_gt_exists=batch['atom14_gt_exists'],
      atom14_pred_positions=atom14_pred_positions,
      atom14_atom_exists=batch['atom14_atom_exists'])

  renamed_atom14_gt_positions = (
      (1. - alt_naming_is_better[:, None, None])
      * batch['atom14_gt_positions']
      + alt_naming_is_better[:, None, None]
      * batch['atom14_alt_gt_positions'])

  renamed_atom14_gt_mask = (
      (1. - alt_naming_is_better[:, None]) * batch['atom14_gt_exists']
      + alt_naming_is_better[:, None] * batch['atom14_alt_gt_exists'])

  return {
      'alt_naming_is_better': alt_naming_is_better,  # (N)
      'renamed_atom14_gt_positions': renamed_atom14_gt_positions,  # (N, 14, 3)
      'renamed_atom14_gt_exists': renamed_atom14_gt_mask,  # (N, 14)
  }


def backbone_loss(batch, value, config):
  """Backbone FAPE Loss.

  Jumper et al. (2021) Suppl. Alg. 20 "StructureModule" line 17

  Args:
    ret: Dictionary to write outputs into, needs to contain 'loss'.
    batch: Batch, needs to contain 'backbone_affine_tensor',
      'backbone_affine_mask'.
    value: Dictionary containing structure module output, needs to contain
      'traj', a trajectory of rigids.
    config: Configuration of loss, should contain 'fape.clamp_distance' and
      'fape.loss_unit_distance'.
  """
  affine_trajectory = quat_affine.QuatAffine.from_tensor(value['traj'])
  rigid_trajectory = r3.rigids_from_quataffine(affine_trajectory)

  if 'backbone_affine_tensor' in batch:
    gt_affine = quat_affine.QuatAffine.from_tensor(batch['backbone_affine_tensor'])
    backbone_mask = batch['backbone_affine_mask']
  else:
    n_xyz = batch['all_atom_positions'][...,0,:]
    ca_xyz = batch['all_atom_positions'][...,1,:]
    c_xyz = batch['all_atom_positions'][...,2,:]
    rot, trans = quat_affine.make_transform_from_reference(n_xyz, ca_xyz, c_xyz)
    gt_affine = quat_affine.QuatAffine(quaternion=None,
                                    translation=trans,
                                    rotation=rot,
                                    unstack_inputs=True)
    backbone_mask = batch['all_atom_mask'][...,0]

  gt_rigid = r3.rigids_from_quataffine(gt_affine)

  fape_loss_fn = functools.partial(
      all_atom.frame_aligned_point_error,
      l1_clamp_distance=config.fape.clamp_distance,
      length_scale=config.fape.loss_unit_distance)

  fape_loss_fn = jax.vmap(fape_loss_fn, (0, None, None, 0, None, None))
  fape_loss = fape_loss_fn(rigid_trajectory, gt_rigid, backbone_mask,
                           rigid_trajectory.trans, gt_rigid.trans,
                           backbone_mask)

  if 'use_clamped_fape' in batch:
    # Jumper et al. (2021) Suppl. Sec. 1.11.5 "Loss clamping details"
    use_clamped_fape = jnp.asarray(batch['use_clamped_fape'], jnp.float32)
    unclamped_fape_loss_fn = functools.partial(
        all_atom.frame_aligned_point_error,
        l1_clamp_distance=None,
        length_scale=config.fape.loss_unit_distance)
    unclamped_fape_loss_fn = jax.vmap(unclamped_fape_loss_fn,
                                      (0, None, None, 0, None, None))
    fape_loss_unclamped = unclamped_fape_loss_fn(rigid_trajectory, gt_rigid,
                                                 backbone_mask,
                                                 rigid_trajectory.trans,
                                                 gt_rigid.trans,
                                                 backbone_mask)

    fape_loss = (fape_loss * use_clamped_fape + fape_loss_unclamped * (1 - use_clamped_fape))
  
  return jnp.mean(fape_loss), fape_loss[-1]


def sidechain_loss(batch, value, config):
  """All Atom FAPE Loss using renamed rigids."""
  # Rename Frames
  # Jumper et al. (2021) Suppl. Alg. 26 "renameSymmetricGroundTruthAtoms" line 7
  alt_naming_is_better = value['alt_naming_is_better']
  renamed_gt_frames = (
      (1. - alt_naming_is_better[:, None, None])
      * batch['rigidgroups_gt_frames']
      + alt_naming_is_better[:, None, None]
      * batch['rigidgroups_alt_gt_frames'])

  flat_gt_frames = r3.rigids_from_tensor_flat12(jnp.reshape(renamed_gt_frames, [-1, 12]))
  flat_frames_mask = jnp.reshape(batch['rigidgroups_gt_exists'], [-1])

  flat_gt_positions = r3.vecs_from_tensor(jnp.reshape(value['renamed_atom14_gt_positions'], [-1, 3]))
  flat_positions_mask = jnp.reshape(value['renamed_atom14_gt_exists'], [-1])

  # Compute frame_aligned_point_error score for the final layer.
  pred_frames = value['sidechains']['frames']
  pred_positions = value['sidechains']['atom_pos']

  def _slice_last_layer_and_flatten(x):
    return jnp.reshape(x[-1], [-1])
  
  flat_pred_frames = jax.tree_util.tree_map(_slice_last_layer_and_flatten, pred_frames)
  flat_pred_positions = jax.tree_util.tree_map(_slice_last_layer_and_flatten, pred_positions)
  # FAPE Loss on sidechains
  fape = all_atom.frame_aligned_point_error(
      pred_frames=flat_pred_frames,
      target_frames=flat_gt_frames,
      frames_mask=flat_frames_mask,
      pred_positions=flat_pred_positions,
      target_positions=flat_gt_positions,
      positions_mask=flat_positions_mask,
      l1_clamp_distance=config.sidechain.atom_clamp_distance,
      length_scale=config.sidechain.length_scale)

  return {
      'fape': fape,
      'loss': fape}


def structural_violation_loss(ret, batch, value, config):
  """Computes loss for structural violations."""
  assert config.sidechain.weight_frac

  # Put all violation losses together to one large loss.
  violations = value['violations']
  num_atoms = jnp.sum(batch['atom14_atom_exists']).astype(jnp.float32)
  ret['loss'] += (config.structural_violation_loss_weight * (
      violations['between_residues']['bonds_c_n_loss_mean'] +
      violations['between_residues']['angles_ca_c_n_loss_mean'] +
      violations['between_residues']['angles_c_n_ca_loss_mean'] +
      jnp.sum(
          violations['between_residues']['clashes_per_atom_loss_sum'] +
          violations['within_residues']['per_atom_loss_sum']) /
      (1e-6 + num_atoms)))


def find_structural_violations(
    batch: Dict[str, jnp.ndarray],
    atom14_pred_positions: jnp.ndarray,  # (N, 14, 3)
    config: ml_collections.ConfigDict
    ):
  """Computes several checks for structural violations."""

  # Compute between residue backbone violations of bonds and angles.
  connection_violations = all_atom.between_residue_bond_loss(
      pred_atom_positions=atom14_pred_positions,
      pred_atom_mask=batch['atom14_atom_exists'].astype(jnp.float32),
      residue_index=batch['residue_index'].astype(jnp.float32),
      aatype=batch['aatype'],
      tolerance_factor_soft=config.violation_tolerance_factor,
      tolerance_factor_hard=config.violation_tolerance_factor)

  # Compute the Van der Waals radius for every atom
  # (the first letter of the atom name is the element type).
  # Shape: (N, 14).
  atomtype_radius = [
      residue_constants.van_der_waals_radius[name[0]]
      for name in residue_constants.atom_types
  ]
  atom14_atom_radius = batch['atom14_atom_exists'] * utils.batched_gather(
      atomtype_radius, batch['residx_atom14_to_atom37'])

  # Compute the between residue clash loss.
  between_residue_clashes = all_atom.between_residue_clash_loss(
      atom14_pred_positions=atom14_pred_positions,
      atom14_atom_exists=batch['atom14_atom_exists'],
      atom14_atom_radius=atom14_atom_radius,
      residue_index=batch['residue_index'],
      overlap_tolerance_soft=config.clash_overlap_tolerance,
      overlap_tolerance_hard=config.clash_overlap_tolerance)

  # Compute all within-residue violations (clashes,
  # bond length and angle violations).
  restype_atom14_bounds = residue_constants.make_atom14_dists_bounds(
      overlap_tolerance=config.clash_overlap_tolerance,
      bond_length_tolerance_factor=config.violation_tolerance_factor)
  atom14_dists_lower_bound = utils.batched_gather(
      restype_atom14_bounds['lower_bound'], batch['aatype'])
  atom14_dists_upper_bound = utils.batched_gather(
      restype_atom14_bounds['upper_bound'], batch['aatype'])
  within_residue_violations = all_atom.within_residue_violations(
      atom14_pred_positions=atom14_pred_positions,
      atom14_atom_exists=batch['atom14_atom_exists'],
      atom14_dists_lower_bound=atom14_dists_lower_bound,
      atom14_dists_upper_bound=atom14_dists_upper_bound,
      tighten_bounds_for_loss=0.0)

  # Combine them to a single per-residue violation mask (used later for LDDT).
  per_residue_violations_mask = jnp.max(jnp.stack([
      connection_violations['per_residue_violation_mask'],
      jnp.max(between_residue_clashes['per_atom_clash_mask'], axis=-1),
      jnp.max(within_residue_violations['per_atom_violations'],
              axis=-1)]), axis=0)

  return {
      'between_residues': {
          'bonds_c_n_loss_mean':
              connection_violations['c_n_loss_mean'],  # ()
          'angles_ca_c_n_loss_mean':
              connection_violations['ca_c_n_loss_mean'],  # ()
          'angles_c_n_ca_loss_mean':
              connection_violations['c_n_ca_loss_mean'],  # ()
          'connections_per_residue_loss_sum':
              connection_violations['per_residue_loss_sum'],  # (N)
          'connections_per_residue_violation_mask':
              connection_violations['per_residue_violation_mask'],  # (N)
          'clashes_mean_loss':
              between_residue_clashes['mean_loss'],  # ()
          'clashes_per_atom_loss_sum':
              between_residue_clashes['per_atom_loss_sum'],  # (N, 14)
          'clashes_per_atom_clash_mask':
              between_residue_clashes['per_atom_clash_mask'],  # (N, 14)
      },
      'within_residues': {
          'per_atom_loss_sum':
              within_residue_violations['per_atom_loss_sum'],  # (N, 14)
          'per_atom_violations':
              within_residue_violations['per_atom_violations'],  # (N, 14),
      },
      'total_per_residue_violations_mask':
          per_residue_violations_mask,  # (N)
  }


def compute_violation_metrics(
    batch: Dict[str, jnp.ndarray],
    atom14_pred_positions: jnp.ndarray,  # (N, 14, 3)
    violations: Dict[str, jnp.ndarray],
    ) -> Dict[str, jnp.ndarray]:
  """Compute several metrics to assess the structural violations."""

  ret = {}
  extreme_ca_ca_violations = all_atom.extreme_ca_ca_distance_violations(
      pred_atom_positions=atom14_pred_positions,
      pred_atom_mask=batch['atom14_atom_exists'].astype(jnp.float32),
      residue_index=batch['residue_index'].astype(jnp.float32))
  ret['violations_extreme_ca_ca_distance'] = extreme_ca_ca_violations
  ret['violations_between_residue_bond'] = utils.mask_mean(
      mask=batch['seq_mask'],
      value=violations['between_residues'][
          'connections_per_residue_violation_mask'])
  ret['violations_between_residue_clash'] = utils.mask_mean(
      mask=batch['seq_mask'],
      value=jnp.max(
          violations['between_residues']['clashes_per_atom_clash_mask'],
          axis=-1))
  ret['violations_within_residue'] = utils.mask_mean(
      mask=batch['seq_mask'],
      value=jnp.max(
          violations['within_residues']['per_atom_violations'], axis=-1))
  ret['violations_per_residue'] = utils.mask_mean(
      mask=batch['seq_mask'],
      value=violations['total_per_residue_violations_mask'])
  return ret


def supervised_chi_loss(ret, batch, value, config):
  """Computes loss for direct chi angle supervision.

  Jumper et al. (2021) Suppl. Alg. 27 "torsionAngleLoss"

  Args:
    ret: Dictionary to write outputs into, needs to contain 'loss'.
    batch: Batch, needs to contain 'seq_mask', 'chi_mask', 'chi_angles'.
    value: Dictionary containing structure module output, needs to contain
      value['sidechains']['angles_sin_cos'] for angles and
      value['sidechains']['unnormalized_angles_sin_cos'] for unnormalized
      angles.
    config: Configuration of loss, should contain 'chi_weight' and
      'angle_norm_weight', 'angle_norm_weight' scales angle norm term,
      'chi_weight' scales torsion term.
  """
  eps = 1e-6

  sequence_mask = batch['seq_mask']
  num_res = sequence_mask.shape[0]
  chi_mask = batch['chi_mask'].astype(jnp.float32)
  pred_angles = jnp.reshape(
      value['sidechains']['angles_sin_cos'], [-1, num_res, 7, 2])
  pred_angles = pred_angles[:, :, 3:]

  residue_type_one_hot = jax.nn.one_hot(
      batch['aatype'], residue_constants.restype_num + 1,
      dtype=jnp.float32)[None]
  chi_pi_periodic = jnp.einsum('ijk, kl->ijl', residue_type_one_hot,
                               jnp.asarray(residue_constants.chi_pi_periodic))

  true_chi = batch['chi_angles'][None]
  sin_true_chi = jnp.sin(true_chi)
  cos_true_chi = jnp.cos(true_chi)
  sin_cos_true_chi = jnp.stack([sin_true_chi, cos_true_chi], axis=-1)

  # This is -1 if chi is pi-periodic and +1 if it's 2pi-periodic
  shifted_mask = (1 - 2 * chi_pi_periodic)[..., None]
  sin_cos_true_chi_shifted = shifted_mask * sin_cos_true_chi

  sq_chi_error = jnp.sum(
      squared_difference(sin_cos_true_chi, pred_angles), -1)
  sq_chi_error_shifted = jnp.sum(
      squared_difference(sin_cos_true_chi_shifted, pred_angles), -1)
  sq_chi_error = jnp.minimum(sq_chi_error, sq_chi_error_shifted)

  sq_chi_loss = utils.mask_mean(mask=chi_mask[None], value=sq_chi_error)
  ret['chi_loss'] = sq_chi_loss
  ret['loss'] += config.chi_weight * sq_chi_loss
  unnormed_angles = jnp.reshape(
      value['sidechains']['unnormalized_angles_sin_cos'], [-1, num_res, 7, 2])
  angle_norm = jnp.sqrt(jnp.sum(jnp.square(unnormed_angles), axis=-1) + eps)
  norm_error = jnp.abs(angle_norm - 1.)
  angle_norm_loss = utils.mask_mean(mask=sequence_mask[None, :, None],
                                    value=norm_error)

  ret['angle_norm_loss'] = angle_norm_loss
  ret['loss'] += config.angle_norm_weight * angle_norm_loss


def generate_new_affine(sequence_mask):
  num_residues, _ = sequence_mask.shape
  quaternion = jnp.tile(
      jnp.reshape(jnp.asarray([1., 0., 0., 0.]), [1, 4]),
      [num_residues, 1])

  translation = jnp.zeros([num_residues, 3])
  return quat_affine.QuatAffine(quaternion, translation, unstack_inputs=True)


def l2_normalize(x, axis=-1, epsilon=1e-12):
  return x / jnp.sqrt(
      jnp.maximum(jnp.sum(x**2, axis=axis, keepdims=True), epsilon))


class MultiRigidSidechain(hk.Module):
  """Class to make side chain atoms."""

  def __init__(self, config, global_config, name='rigid_sidechain'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, affine, representations_list, aatype):
    """Predict side chains using multi-rigid representations.

    Args:
      affine: The affines for each residue (translations in angstroms).
      representations_list: A list of activations to predict side chains from.
      aatype: Amino acid types.

    Returns:
      Dict containing atom positions and frames (in angstroms).
    """
    act = [
        common_modules.Linear(  # pylint: disable=g-complex-comprehension
            self.config.num_channel,
            name='input_projection')(jax.nn.relu(x))
        for x in representations_list
    ]
    # Sum the activation list (equivalent to concat then Linear).
    act = sum(act)

    final_init = 'zeros' if self.global_config.zero_init else 'linear'

    # Mapping with some residual blocks.
    for _ in range(self.config.num_residual_block):
      old_act = act
      act = common_modules.Linear(
          self.config.num_channel,
          initializer='relu',
          name='resblock1')(
              jax.nn.relu(act))
      act = common_modules.Linear(
          self.config.num_channel,
          initializer=final_init,
          name='resblock2')(
              jax.nn.relu(act))
      act += old_act

    # Map activations to torsion angles. Shape: (num_res, 14).
    num_res = act.shape[0]
    unnormalized_angles = common_modules.Linear(
        14, name='unnormalized_angles')(
            jax.nn.relu(act))
    unnormalized_angles = jnp.reshape(
        unnormalized_angles, [num_res, 7, 2])
    angles = l2_normalize(unnormalized_angles, axis=-1)

    outputs = {
        'angles_sin_cos': angles,  # jnp.ndarray (N, 7, 2)
        'unnormalized_angles_sin_cos':
            unnormalized_angles,  # jnp.ndarray (N, 7, 2)
    }

    # Map torsion angles to frames.
    backb_to_global = r3.rigids_from_quataffine(affine)

    # Jumper et al. (2021) Suppl. Alg. 24 "computeAllAtomCoordinates"

    # r3.Rigids with shape (N, 8).
    all_frames_to_global = all_atom.torsion_angles_to_frames(
        aatype,
        backb_to_global,
        angles)

    # Use frames and literature positions to create the final atom coordinates.
    # r3.Vecs with shape (N, 14).
    pred_positions = all_atom.frames_and_literature_positions_to_atom14_pos(
        aatype, all_frames_to_global)

    outputs.update({
        'atom_pos': pred_positions,  # r3.Vecs (N, 14)
        'frames': all_frames_to_global,  # r3.Rigids (N, 8)
        'angles': angles,
        'backb_to_global': backb_to_global
    })
    return outputs
