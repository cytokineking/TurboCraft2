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
# SPDX-License-Identifier: Apache-2.0 AND LicenseRef-AriaxBio-SAL-1.2
# Modified for TurboCraft2 (hoisted IPA pair bias and final-iteration sidechain
# computation); Ariax Bio, LLC modifications are governed by LICENSE; underlying
# AlphaFold 2 code remains governed by Apache-2.0 (see LICENSES/Apache-2.0.txt).

"""Modules and utilities for the structure module in the multimer system."""

from bindcraft._engine import cuda as cuda_engine
from bindcraft._engine import metal as metal_engine
import functools
import numbers
import os
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple, Union

from bindcraft.af import accel
from bindcraft.af.alphafold.common import residue_constants
from bindcraft.af.alphafold.model import all_atom_multimer
from bindcraft.af.alphafold.model import common_modules
from bindcraft.af.alphafold.model import geometry
from bindcraft.af.alphafold.model import modules
from bindcraft.af.alphafold.model import prng
from bindcraft.af.alphafold.model import utils
from bindcraft.af.alphafold.model.geometry import utils as geometry_utils
import haiku as hk
import jax
from bindcraft._engine import tpu
import jax.numpy as jnp
import ml_collections
import numpy as np


EPSILON = 1e-8
Float = Union[float, jnp.ndarray]
_FALSE_ENV_VALUES = frozenset({'0', 'false', 'no', 'off'})


def _sm_fast_sidechain_ipa_enabled(
    global_config: ml_collections.ConfigDict,
) -> bool:
  """Enable hoisted IPA pair bias and final-iter-only sidechains."""
  if not bool(global_config.get('fast_kernels', False)):
    return False
  if hk.running_init():
    return False
  raw = os.environ.get('BC2_SM_FAST_SIDECHAIN_IPA', '1').strip().lower()
  return raw not in _FALSE_ENV_VALUES


def squared_difference(x: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
  """Computes Squared difference between two arrays."""
  return jnp.square(x - y)


def make_backbone_affine(
    positions: geometry.Vec3Array,
    mask: jnp.ndarray,
    aatype: jnp.ndarray,
    ) -> Tuple[geometry.Rigid3Array, jnp.ndarray]:
  """Make backbone Rigid3Array and mask."""
  del aatype
  a = residue_constants.atom_order['N']
  b = residue_constants.atom_order['CA']
  c = residue_constants.atom_order['C']

  rigid_mask = (mask[:, a] * mask[:, b] * mask[:, c]).astype(
      jnp.float32)

  rigid = all_atom_multimer.make_transform_from_reference(
      a_xyz=positions[:, a], b_xyz=positions[:, b], c_xyz=positions[:, c])

  return rigid, rigid_mask


class QuatRigid(hk.Module):
  """Module for projecting Rigids via a quaternion."""

  def __init__(self,
               global_config: ml_collections.ConfigDict,
               rigid_shape: Union[int, Iterable[int]] = tuple(),
               full_quat: bool = False,
               init: str = 'zeros',
               name: str = 'quat_rigid'):
    """Module projecting a Rigid Object.

    For this Module the Rotation is parametrized as a quaternion,
    If 'full_quat' is True a 4 vector is produced for the rotation which is
    normalized and treated as a quaternion.
    When 'full_quat' is False a 3 vector is produced and the 1st component of
    the quaternion is set to 1.

    Args:
      global_config: Global Config, used to set certain properties of underlying
        Linear module, see common_modules.Linear for details.
      rigid_shape: Shape of Rigids relative to shape of activations, e.g. when
        activations have shape (n,) and this is (m,) output will be (n, m)
      full_quat: Whether to parametrize rotation using full quaternion.
      init: initializer to use, see common_modules.Linear for details
      name: Name to use for module.
    """
    self.init = init
    self.global_config = global_config
    if isinstance(rigid_shape, int):
      self.rigid_shape = (rigid_shape,)
    else:
      self.rigid_shape = tuple(rigid_shape)
    self.full_quat = full_quat
    super(QuatRigid, self).__init__(name=name)

  def __call__(self, activations: jnp.ndarray) -> geometry.Rigid3Array:
    """Executes Module.

    This returns a set of rigid with the same shape as activations, projecting
    the channel dimension, rigid_shape controls the trailing dimensions.
    For example when activations is shape (12, 5) and rigid_shape is (3, 2)
    then the shape of the output rigids will be (12, 3, 2).
    This also supports passing in an empty tuple for rigid shape, in that case
    the example would produce a rigid of shape (12,).

    Args:
      activations: Activations to use for projection, shape [..., num_channel]
    Returns:
      Rigid transformations with shape [...] + rigid_shape
    """
    if self.full_quat:
      rigid_dim = 7
    else:
      rigid_dim = 6
    linear_dims = self.rigid_shape + (rigid_dim,)
    rigid_flat = common_modules.Linear(
        linear_dims,
        initializer=self.init,
        precision=jax.lax.Precision.HIGHEST,
        name='rigid')(
            activations)
    rigid_flat = geometry_utils.unstack(rigid_flat)
    if self.full_quat:
      qw, qx, qy, qz = rigid_flat[:4]
      translation = rigid_flat[4:]
    else:
      qx, qy, qz = rigid_flat[:3]
      qw = jnp.ones_like(qx)
      translation = rigid_flat[3:]
    rotation = geometry.Rot3Array.from_quaternion(
        qw, qx, qy, qz, normalize=True)
    translation = geometry.Vec3Array(*translation)
    return geometry.Rigid3Array(rotation, translation)


class PointProjection(hk.Module):
  """Given input reprensentation and frame produces points in global frame."""

  def __init__(self,
               num_points: Union[Iterable[int], int],
               global_config: ml_collections.ConfigDict,
               return_local_points: bool = False,
               name: str = 'point_projection'):
    """Constructs Linear Module.

    Args:
      num_points: number of points to project. Can be tuple when outputting
          multiple dimensions
      global_config: Global Config, passed through to underlying Linear
      return_local_points: Whether to return points in local frame as well.
      name: name of module, used for name scopes.
    """
    if isinstance(num_points, numbers.Integral):
      self.num_points = (num_points,)
    else:
      self.num_points = tuple(num_points)

    self.return_local_points = return_local_points

    self.global_config = global_config

    super().__init__(name=name)

  def __call__(
      self, activations: jnp.ndarray, rigids: geometry.Rigid3Array
  ) -> Union[geometry.Vec3Array, Tuple[geometry.Vec3Array, geometry.Vec3Array]]:
    output_shape = self.num_points
    output_shape = output_shape[:-1] + (3 * output_shape[-1],)
    points_local = common_modules.Linear(
        output_shape,
        precision=jax.lax.Precision.HIGHEST,
        name='point_projection')(
            activations)
    points_local = jnp.split(points_local, 3, axis=-1)
    points_local = geometry.Vec3Array(*points_local)
    rigids = rigids[(...,) + (None,) * len(output_shape)]
    points_global = rigids.apply_to_point(points_local)
    if self.return_local_points:
      return points_global, points_local
    else:
      return points_global


class InvariantPointAttention(hk.Module):
  """Invariant point attention module.

  The high-level idea is that this attention module works over a set of points
  and associated orientations in 3D space (e.g. protein residues).

  Each residue outputs a set of queries and keys as points in their local
  reference frame.  The attention is then defined as the euclidean distance
  between the queries and keys in the global frame.
  """

  def __init__(self,
               config: ml_collections.ConfigDict,
               global_config: ml_collections.ConfigDict,
               dist_epsilon: float = 1e-8,
               name: str = 'invariant_point_attention'):
    """Initialize.

    Args:
      config: iterative Fold Head Config
      global_config: Global Config of Model.
      dist_epsilon: Small value to avoid NaN in distance calculation.
      name: Sonnet name.
    """
    super().__init__(name=name)

    self._dist_epsilon = dist_epsilon
    self._zero_initialize_last = global_config.zero_init

    self.config = config

    self.global_config = global_config

  def __call__(
      self,
      inputs_1d: Optional[jnp.ndarray],
      inputs_2d: Optional[jnp.ndarray],
      mask: Optional[jnp.ndarray],
      rigid: Optional[geometry.Rigid3Array],
      attention_2d_bias: Optional[jnp.ndarray] = None,
      only_attention_2d_bias: bool = False,
      pair_ln_bundle: Optional[Tuple[jnp.ndarray, ...]] = None,
      ) -> jnp.ndarray:
    """Compute geometric aware attention.

    Given a set of query residues (defined by affines and associated scalar
    features), this function computes geometric aware attention between the
    query residues and target residues.

    The residues produce points in their local reference frame, which
    are converted into the global frame to get attention via euclidean distance.

    Equivalently the target residues produce points in their local frame to be
    used as attention values, which are converted into the query residues local
    frames.

    Args:
      inputs_1d: (N, C) 1D input embedding that is the basis for the
        scalar queries.
      inputs_2d: (N, M, C') 2D input embedding, used for biases values in the
        attention between query_inputs_1d and target_inputs_1d.
      mask: (N, 1) mask to indicate query_inputs_1d that participate in
        the attention.
      rigid: Rigid object describing the position and orientation of
        every element in query_inputs_1d.

    Returns:
      Transformation of the input embedding.
    """

    num_head = self.config.num_head
    if only_attention_2d_bias:
      bias_prec = None
      if bool(self.global_config.get('fast_kernels', True)):
        if tpu.tpu_fast_ipa_enabled(self.global_config):
          bias_prec = jax.lax.Precision.HIGHEST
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
          num_head, precision=bias_prec, name='attention_2d')(
              utils.ensure_fp32_head_input(inputs_2d, self.global_config))

    use_fast_ipa = (
        not hk.running_init()
        and bool(self.global_config.get('fast_kernels', True))
    )
    tpu_mode = 'off'
    if use_fast_ipa and tpu.is_tpu_backend():
      tpu_mode = tpu.tpu_ipa_mode(self.global_config)
    use_fast_ipa = use_fast_ipa and (tpu_mode != 'off' or accel.fast_ipa_enabled())
    use_fused_ln_ipa = (
        use_fast_ipa
        and pair_ln_bundle is not None
        and metal_engine.flash_ipa_fused_ln_enabled()
    )
    use_flash_ipa = use_fast_ipa and (use_fused_ln_ipa or metal_engine.flash_ipa_enabled())
    if not use_flash_ipa and inputs_2d is not None:
      inputs_2d = utils.ensure_fp32_head_input(inputs_2d, self.global_config)
    attn_logits = 0.

    if use_fast_ipa:
      return self._fast_ipa_call(
          inputs_1d, inputs_2d, mask, rigid,
          attention_2d_bias=attention_2d_bias,
          tpu_ipa_mode=tpu_mode,
          pair_ln_bundle=pair_ln_bundle if use_fused_ln_ipa else None)

    num_point_qk = self.config.num_point_qk
    # Each point pair (q, k) contributes Var [0.5 ||q||^2 - <q, k>] = 9 / 2
    point_variance = max(num_point_qk, 1) * 9. / 2
    point_weights = np.sqrt(1.0 / point_variance)

    # This is equivalent to jax.nn.softplus, but avoids a bug in the test...
    softplus = lambda x: jnp.logaddexp(x, jnp.zeros_like(x))
    raw_point_weights = hk.get_parameter(
        'trainable_point_weights',
        shape=[num_head],
        # softplus^{-1} (1)
        init=hk.initializers.Constant(np.log(np.exp(1.) - 1.)))

    # Trainable per-head weights for points.
    trainable_point_weights = softplus(raw_point_weights)
    point_weights *= trainable_point_weights
    q_point = PointProjection([num_head, num_point_qk],
                              self.global_config,
                              name='q_point_projection')(inputs_1d,
                                                         rigid)

    k_point = PointProjection([num_head, num_point_qk],
                              self.global_config,
                              name='k_point_projection')(inputs_1d,
                                                         rigid)

    dist2 = geometry.square_euclidean_distance(
        q_point[:, None, :, :], k_point[None, :, :, :], epsilon=0.)
    attn_qk_point = -0.5 * jnp.sum(point_weights[:, None] * dist2, axis=-1)
    attn_logits += attn_qk_point

    num_scalar_qk = self.config.num_scalar_qk
    # We assume that all queries and keys come iid from N(0, 1) distribution
    # and compute the variances of the attention logits.
    # Each scalar pair (q, k) contributes Var q*k = 1
    scalar_variance = max(num_scalar_qk, 1) * 1.
    scalar_weights = np.sqrt(1.0 / scalar_variance)
    q_scalar = common_modules.Linear([num_head, num_scalar_qk],
                                     use_bias=False,
                                     name='q_scalar_projection')(
                                         inputs_1d)

    k_scalar = common_modules.Linear([num_head, num_scalar_qk],
                                     use_bias=False,
                                     name='k_scalar_projection')(
                                         inputs_1d)
    q_scalar *= scalar_weights
    attn_logits += jnp.einsum('qhc,khc->qkh', q_scalar, k_scalar)

    if attention_2d_bias is None:
      attention_2d_bias = common_modules.Linear(
          num_head, name='attention_2d')(
              utils.ensure_fp32_head_input(inputs_2d, self.global_config))
    attn_logits += attention_2d_bias

    mask_2d = mask * jnp.swapaxes(mask, -1, -2)
    attn_logits -= 1e5 * (1. - mask_2d[..., None])

    attn_logits *= np.sqrt(1. / 3)     # Normalize by number of logit terms (3)
    attn = jax.nn.softmax(attn_logits, axis=-2)

    num_scalar_v = self.config.num_scalar_v

    v_scalar = common_modules.Linear([num_head, num_scalar_v],
                                     use_bias=False,
                                     name='v_scalar_projection')(
                                         inputs_1d)

    # [num_query_residues, num_head, num_scalar_v]
    result_scalar = jnp.einsum('qkh, khc->qhc', attn, v_scalar)

    num_point_v = self.config.num_point_v
    v_point = PointProjection([num_head, num_point_v],
                              self.global_config,
                              name='v_point_projection')(inputs_1d,
                                                         rigid)

    result_point_global = jax.tree_util.tree_map(
        lambda x: jnp.sum(attn[..., None] * x, axis=-3), v_point[None])

    # Features used in the linear output projection. Should have the size
    # [num_query_residues, ?]
    output_features = []
    num_query_residues, _ = inputs_1d.shape

    flat_shape = [num_query_residues, -1]

    result_scalar = jnp.reshape(result_scalar, flat_shape)
    output_features.append(result_scalar)

    result_point_global = jax.tree_util.tree_map(lambda r: jnp.reshape(r, flat_shape),
                                       result_point_global)
    result_point_local = rigid[..., None].apply_inverse_to_point(
        result_point_global)
    output_features.extend(
        [result_point_local.x, result_point_local.y, result_point_local.z])

    point_norms = result_point_local.norm(self._dist_epsilon)
    output_features.append(point_norms)

    # Dimensions: h = heads, i and j = residues,
    # c = inputs_2d channels
    # Contraction happens over the second residue dimension, similarly to how
    # the usual attention is performed.
    result_attention_over_2d = jnp.einsum('ijh, ijc->ihc', attn, inputs_2d)
    output_features.append(jnp.reshape(result_attention_over_2d, flat_shape))

    final_init = 'zeros' if self._zero_initialize_last else 'linear'

    final_act = jnp.concatenate(output_features, axis=-1)

    return common_modules.Linear(
        self.config.num_channel,
        initializer=final_init,
        name='output_projection')(final_act)

  @hk.transparent
  def _fast_ipa_call(
      self,
      inputs_1d: jnp.ndarray,
      inputs_2d: Optional[jnp.ndarray],
      mask: jnp.ndarray,
      rigid: geometry.Rigid3Array,
      *,
      attention_2d_bias: Optional[jnp.ndarray] = None,
      tpu_ipa_mode: str = 'off',
      pair_ln_bundle: Optional[Tuple[jnp.ndarray, ...]] = None,
  ) -> jnp.ndarray:
    """Exact algebraic IPA avoiding [N, N, H, P, 3] dist2 and v_point broadcasts.

    Uses:
      - CUDA: -0.5 * w_h * ||q_i - k_j||^2 dropping row-constant -0.5 * w_h * ||q_i||^2
        (cancels identically in softmax).
      - TPU (``tpu_ipa_mode`` in ``{'centered', 'mosaic'}``): exact IEEE-FP32
        (``Precision.HIGHEST``) on every dot/matmul/einsum in padding-free
        ``[H, N, N]`` layout, via coordinate-centered norm expansion (``'centered'``)
        or tiled FP32 Mosaic kernel (``'mosaic'``).
      - Fused q/k/v scalar projection (3 -> 1 GEMM) and fused q/k/v point projection
        (3 -> 1 GEMM + single rigid.apply_to_point), preserving exact AF2 Haiku
        parameter scopes and precision=HIGHEST for point projections.
      - Matrix-multiply contraction for result_point_global (no [N, N, H, P_v, 3] tensor).
    """
    use_tpu = tpu_ipa_mode != 'off'
    dot_prec = jax.lax.Precision.HIGHEST if use_tpu else None

    num_head = self.config.num_head
    num_point_qk = self.config.num_point_qk
    num_point_v = self.config.num_point_v
    num_scalar_qk = self.config.num_scalar_qk
    num_scalar_v = self.config.num_scalar_v
    num_query_residues, c_in = int(inputs_1d.shape[0]), int(inputs_1d.shape[1])

    point_variance = max(num_point_qk, 1) * 9. / 2
    point_weights = np.sqrt(1.0 / point_variance)
    softplus = lambda x: jnp.logaddexp(x, jnp.zeros_like(x))
    raw_point_weights = hk.get_parameter(
        'trainable_point_weights',
        shape=[num_head],
        init=hk.initializers.Constant(np.log(np.exp(1.) - 1.)))
    point_weights = point_weights * softplus(raw_point_weights)  # [H]

    scalar_variance = max(num_scalar_qk, 1) * 1.
    scalar_weights = np.sqrt(1.0 / scalar_variance)

    def _get_lin_params(scope_name, out_shape, *, use_bias=True, init='linear'):
      with hk.experimental.name_scope(scope_name):
        w_init = common_modules.get_initializer_scale(init, (c_in,))
        w = hk.get_parameter('weights', (c_in,) + tuple(out_shape), inputs_1d.dtype, init=w_init)
        if not use_bias:
          return w, None
        b = hk.get_parameter('bias', tuple(out_shape), inputs_1d.dtype, init=hk.initializers.Constant(0.0))
        return w, b

    # Fused q/k/v point projection (precision=HIGHEST, single rigid transform).
    wq_p, bq_p = _get_lin_params('q_point_projection/point_projection', (num_head, 3 * num_point_qk))
    wk_p, bk_p = _get_lin_params('k_point_projection/point_projection', (num_head, 3 * num_point_qk))
    wv_p, bv_p = _get_lin_params('v_point_projection/point_projection', (num_head, 3 * num_point_v))
    p_qk_dim = 3 * num_point_qk
    p_v_dim = 3 * num_point_v
    w_p_all = jnp.concatenate([
        wq_p.reshape((c_in, num_head * p_qk_dim)),
        wk_p.reshape((c_in, num_head * p_qk_dim)),
        wv_p.reshape((c_in, num_head * p_v_dim)),
    ], axis=1)
    b_p_all = jnp.concatenate([
        bq_p.reshape((num_head * p_qk_dim,)),
        bk_p.reshape((num_head * p_qk_dim,)),
        bv_p.reshape((num_head * p_v_dim,)),
    ], axis=0)
    p_all = jnp.matmul(inputs_1d, w_p_all, precision=jax.lax.Precision.HIGHEST) + b_p_all
    off_k = num_head * p_qk_dim
    off_v = 2 * off_k
    q_loc = p_all[:, :off_k].reshape((num_query_residues, num_head, 3, num_point_qk))
    k_loc = p_all[:, off_k:off_v].reshape((num_query_residues, num_head, 3, num_point_qk))
    v_loc = p_all[:, off_v:].reshape((num_query_residues, num_head, 3, num_point_v))
    qkv_loc = jnp.concatenate([q_loc, k_loc, v_loc], axis=-1)  # [N, H, 3, 2*P_qk + P_v]
    qkv_vec = geometry.Vec3Array(qkv_loc[:, :, 0, :], qkv_loc[:, :, 1, :], qkv_loc[:, :, 2, :])
    qkv_glob = rigid[..., None, None].apply_to_point(qkv_vec)

    # Split back into [N, H, P] components for q, k, v.
    p_qk = num_point_qk
    qx = qkv_glob.x[:, :, :p_qk]
    qy = qkv_glob.y[:, :, :p_qk]
    qz = qkv_glob.z[:, :, :p_qk]
    kx = qkv_glob.x[:, :, p_qk:2 * p_qk]
    ky = qkv_glob.y[:, :, p_qk:2 * p_qk]
    kz = qkv_glob.z[:, :, p_qk:2 * p_qk]
    vx = qkv_glob.x[:, :, 2 * p_qk:]
    vy = qkv_glob.y[:, :, 2 * p_qk:]
    vz = qkv_glob.z[:, :, 2 * p_qk:]

    # Fused q/k/v scalar projection (3 -> 1 GEMM).
    wq_s, _ = _get_lin_params('q_scalar_projection', (num_head, num_scalar_qk), use_bias=False)
    wk_s, _ = _get_lin_params('k_scalar_projection', (num_head, num_scalar_qk), use_bias=False)
    wv_s, _ = _get_lin_params('v_scalar_projection', (num_head, num_scalar_v), use_bias=False)
    s_qk = num_head * num_scalar_qk
    s_v = num_head * num_scalar_v
    w_s_all = jnp.concatenate([
        wq_s.reshape((c_in, s_qk)),
        wk_s.reshape((c_in, s_qk)),
        wv_s.reshape((c_in, s_v)),
    ], axis=1)
    s_all = jnp.matmul(inputs_1d, w_s_all, precision=dot_prec)
    q_scalar = s_all[:, :s_qk].reshape((num_query_residues, num_head, num_scalar_qk)) * scalar_weights
    k_scalar = s_all[:, s_qk:2 * s_qk].reshape((num_query_residues, num_head, num_scalar_qk))
    v_scalar = s_all[:, 2 * s_qk:].reshape((num_query_residues, num_head, num_scalar_v))

    # Exact IEEE-FP32 native Metal Flash-IPA path (caps 0x10000 / fused-LN 0x100000).
    if pair_ln_bundle is not None or metal_engine.flash_ipa_enabled():
      if attention_2d_bias is None:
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
      w_c = float(np.sqrt(1.0 / point_variance))
      w_l = float(np.sqrt(1.0 / 3))
      pw = softplus(raw_point_weights)
      q_pt_vec = jnp.stack([qx, qy, qz], axis=-1)
      k_pt_vec = jnp.stack([kx, ky, kz], axis=-1)
      v_pt_vec = jnp.stack([vx, vy, vz], axis=-1)
      if pair_ln_bundle is not None:
        raw_p, ln_mean, ln_rstd, p_scale, p_offset = pair_ln_bundle
        result_scalar, res_pt, result_attention_over_2d = metal_engine.backend.structure_module(
            q_scalar,
            k_scalar,
            v_scalar,
            q_pt_vec,
            k_pt_vec,
            v_pt_vec,
            raw_p,
            attention_2d_bias,
            mask_2d,
            pw,
            pair_ln_mean=ln_mean, pair_ln_rstd=ln_rstd,
            pair_ln_scale=p_scale, pair_ln_offset=p_offset,
            w_c=w_c,
            w_l=w_l,
        )
      else:
        result_scalar, res_pt, result_attention_over_2d = metal_engine.backend.structure_module(
            q_scalar,
            k_scalar,
            v_scalar,
            q_pt_vec,
            k_pt_vec,
            v_pt_vec,
            inputs_2d,
            attention_2d_bias,
            mask_2d,
            pw,
            w_c=w_c,
            w_l=w_l,
        )
      flat_shape = [num_query_residues, -1]
      result_point_global = geometry.Vec3Array(
          res_pt[..., 0].reshape(flat_shape),
          res_pt[..., 1].reshape(flat_shape),
          res_pt[..., 2].reshape(flat_shape),
      )
      output_features = [jnp.reshape(result_scalar, flat_shape)]
      result_point_local = rigid[..., None].apply_inverse_to_point(result_point_global)
      output_features.extend(
          [result_point_local.x, result_point_local.y, result_point_local.z])
      output_features.append(result_point_local.norm(self._dist_epsilon))
      output_features.append(jnp.reshape(result_attention_over_2d, flat_shape))
      final_init = 'zeros' if self._zero_initialize_last else 'linear'
      final_act = jnp.concatenate(output_features, axis=-1)
      return common_modules.Linear(
          self.config.num_channel,
          initializer=final_init,
          name='output_projection')(final_act)

    flat_shape = [num_query_residues, -1]
    p_v = num_point_v
    v_xyz = jnp.concatenate([vx, vy, vz], axis=-1)  # [K, H, 3*P_v]

    if use_tpu:
      attn_qk_point_hqk = tpu.compute_ipa_attn_qk_point_hqk(
          qx, qy, qz, kx, ky, kz, point_weights, mask=mask, mode=tpu_ipa_mode)
      attn_qk_scalar_hqk = jnp.matmul(
          jnp.swapaxes(q_scalar, 0, 1),
          jnp.transpose(k_scalar, (1, 2, 0)),
          precision=jax.lax.Precision.HIGHEST,
      )
      attn_logits = attn_qk_scalar_hqk + attn_qk_point_hqk
      if attention_2d_bias is None:
        attention_2d_bias = common_modules.Linear(
            num_head, precision=jax.lax.Precision.HIGHEST, name='attention_2d')(inputs_2d)
      attn_logits = attn_logits + jnp.transpose(attention_2d_bias, (2, 0, 1))
      mask_2d = mask * jnp.swapaxes(mask, -1, -2)
      attn_logits = attn_logits - 1e5 * (1. - mask_2d[None, :, :])
      attn_logits = attn_logits * np.sqrt(1. / 3)
      attn_hqk = jax.nn.softmax(attn_logits, axis=-1)  # [H, Q, K]

      result_scalar = jnp.swapaxes(
          jnp.matmul(attn_hqk, jnp.swapaxes(v_scalar, 0, 1), precision=jax.lax.Precision.HIGHEST),
          0, 1)
      res_xyz = jnp.swapaxes(
          jnp.matmul(attn_hqk, jnp.swapaxes(v_xyz, 0, 1), precision=jax.lax.Precision.HIGHEST),
          0, 1)
      result_attention_over_2d = jnp.matmul(
          jnp.swapaxes(attn_hqk, 0, 1), inputs_2d, precision=jax.lax.Precision.HIGHEST)
    else:
      # Exact point distance expansion: drop row-constant -0.5 * w_h * ||q_i||^2 (cancels in softmax).
      k_norm2 = jnp.sum(kx * kx + ky * ky + kz * kz, axis=-1)  # [N, H]
      k_bias = (-0.5 * point_weights[None, :] * k_norm2)[None, :, :]  # [1, N, H]

      pw_b = point_weights[None, :, None]
      q_pt = jnp.concatenate([qx, qy, qz], axis=-1) * pw_b  # [N, H, 3*P_qk]
      k_pt = jnp.concatenate([kx, ky, kz], axis=-1)  # [N, H, 3*P_qk]

      # Single fused QK logit contraction over (scalar_qk + 3*point_qk) with exact FP32 dot for points.
      attn_logits = (
          jnp.einsum('qhc,khc->qkh', q_scalar, k_scalar)
          + jnp.einsum('qhp,khp->qkh', q_pt, k_pt, precision=jax.lax.Precision.HIGHEST)
          + k_bias
      )

      if attention_2d_bias is None:
        attention_2d_bias = common_modules.Linear(
            num_head, name='attention_2d')(inputs_2d)
      attn_logits = attn_logits + attention_2d_bias

      mask_2d = mask * jnp.swapaxes(mask, -1, -2)
      attn_logits = attn_logits - 1e5 * (1. - mask_2d[..., None])
      attn_logits = attn_logits * np.sqrt(1. / 3)
      attn = jax.nn.softmax(attn_logits, axis=-2)  # [Q, K, H]

      # Scalar + point value aggregations via matrix multiplies (zero [N, N, H, P_v, 3] tensor).
      result_scalar = jnp.einsum('qkh,khc->qhc', attn, v_scalar)
      res_xyz = jnp.einsum('qkh,khp->qhp', attn, v_xyz, precision=jax.lax.Precision.HIGHEST)

      ijh_mode = accel.fast_ipa_ijh_mode()
      if ijh_mode == 'matmul':
        result_attention_over_2d = jnp.matmul(
            jnp.swapaxes(attn, -1, -2), inputs_2d)  # [N, H, C_2d]
      elif (
          ijh_mode == 'bf16_matmul'
          and not metal_engine.is_metal_backend()
          and not metal_engine.is_metal_device_active()
      ):
        result_attention_over_2d = jnp.matmul(
            jnp.swapaxes(attn, -1, -2).astype(jnp.bfloat16),
            inputs_2d.astype(jnp.bfloat16)).astype(inputs_2d.dtype)
      else:
        result_attention_over_2d = jnp.einsum('ijh,ijc->ihc', attn, inputs_2d)

    result_point_global = geometry.Vec3Array(
        res_xyz[:, :, :p_v].reshape(flat_shape),
        res_xyz[:, :, p_v:2 * p_v].reshape(flat_shape),
        res_xyz[:, :, 2 * p_v:].reshape(flat_shape),
    )

    output_features = [jnp.reshape(result_scalar, flat_shape)]
    result_point_local = rigid[..., None].apply_inverse_to_point(result_point_global)
    output_features.extend(
        [result_point_local.x, result_point_local.y, result_point_local.z])
    output_features.append(result_point_local.norm(self._dist_epsilon))
    output_features.append(jnp.reshape(result_attention_over_2d, flat_shape))

    final_init = 'zeros' if self._zero_initialize_last else 'linear'
    final_act = jnp.concatenate(output_features, axis=-1)
    return common_modules.Linear(
        self.config.num_channel,
        initializer=final_init,
        precision=dot_prec,
        name='output_projection')(final_act)


class FoldIteration(hk.Module):
  """A single iteration of iterative folding.

  First, each residue attends to all residues using InvariantPointAttention.
  Then, we apply transition layers to update the hidden representations.
  Finally, we use the hidden representations to produce an update to the
  affine of each residue.
  """

  def __init__(self,
               config: ml_collections.ConfigDict,
               global_config: ml_collections.ConfigDict,
               name: str = 'fold_iteration'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config
    self._ipa_module: Optional[InvariantPointAttention] = None

  def __call__(
      self,
      activations: Optional[Mapping[str, Any]],
      aatype: Optional[jnp.ndarray],
      sequence_mask: Optional[jnp.ndarray],
      update_rigid: bool,
      initial_act: Optional[jnp.ndarray],
      use_dropout: Any,
      safe_key: Optional[prng.SafeKey] = None,
      static_feat_2d: Optional[jnp.ndarray] = None,
      *,
      attention_2d_bias: Optional[jnp.ndarray] = None,
      only_attention_2d_bias: bool = False,
      compute_sidechain: bool = True,
      pair_ln_bundle: Optional[Tuple[jnp.ndarray, ...]] = None,
  ) -> Any:

    c = self.config
    if self._ipa_module is None:
      self._ipa_module = InvariantPointAttention(self.config, self.global_config)
    attention_module = self._ipa_module
    if only_attention_2d_bias:
      return attention_module(
          inputs_1d=None,
          inputs_2d=static_feat_2d,
          mask=None,
          rigid=None,
          only_attention_2d_bias=True,
          pair_ln_bundle=pair_ln_bundle)

    skip_all_dropout = (
        prng.should_skip_dropout(getattr(c, 'dropout', 0.0), self.global_config, use_dropout)
        and not hk.running_init()
    )

    if safe_key is None:
      safe_key = None if skip_all_dropout else prng.SafeKey(hk.next_rng_key())

    def safe_dropout_fn(tensor, safe_key):
      if prng.should_skip_dropout(getattr(c, 'dropout', 0.0), self.global_config, use_dropout):
        return tensor
      return modules.apply_dropout(
          tensor=tensor,
          safe_key=safe_key,
          rate=jnp.where(use_dropout, c.dropout, 0))

    rigid = activations['rigid']

    act = activations['act']
    # Attention
    act += attention_module(
        inputs_1d=act,
        inputs_2d=static_feat_2d,
        mask=sequence_mask,
        rigid=rigid,
        attention_2d_bias=attention_2d_bias,
        pair_ln_bundle=pair_ln_bundle)

    safe_key, *sub_keys = prng.safe_split(safe_key, 3, skip=skip_all_dropout)
    sub_keys = iter(sub_keys)
    act = safe_dropout_fn(act, next(sub_keys))
    act = common_modules.LayerNorm(
        axis=-1,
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
        axis=-1,
        create_scale=True,
        create_offset=True,
        name='transition_layer_norm')(act)
    if update_rigid:
      # Rigid update
      rigid_update = QuatRigid(
          self.global_config, init=final_init)(
              act)
      rigid = rigid @ rigid_update

    outputs: Dict[str, Any] = {'rigid': rigid}
    if compute_sidechain:
      outputs['sc'] = MultiRigidSidechain(c.sidechain, self.global_config)(
          rigid.scale_translation(c.position_scale), [act, initial_act], aatype)

    rotation = rigid.rotation #jax.tree_util.tree_map(jax.lax.stop_gradient, rigid.rotation)
    rigid = geometry.Rigid3Array(rotation, rigid.translation)

    new_activations = {
        'act': act,
        'rigid': rigid
    }
    return new_activations, outputs


def generate_monomer_rigids(representations: Mapping[str, jnp.ndarray],
                            batch: Mapping[str, jnp.ndarray],
                            config: ml_collections.ConfigDict,
                            global_config: ml_collections.ConfigDict,
                            safe_key: Optional[prng.SafeKey]
                            ) -> Dict[str, Any]:
  """Generate predicted Rigid's for a single chain.

  This is the main part of the iterative fold head - it iteratively applies
  folding to produce a set of predicted residue positions.

  Args:
    representations: Embeddings dictionary.
    batch: Batch dictionary.
    config: config for the iterative fold head.
    global_config: global config.
    safe_key: A prng.SafeKey object that wraps a PRNG key.

  Returns:
    A dictionary containing residue Rigid's and sidechain positions.
  """
  c = config
  sequence_mask = batch['seq_mask'][:, None]
  act = common_modules.LayerNorm(
      axis=-1, create_scale=True, create_offset=True, name='single_layer_norm')(
          representations['single'])

  initial_act = act
  act = common_modules.Linear(
      c.num_channel, name='initial_projection')(act)

  if "initial_atom_pos" in batch:
    atom = residue_constants.atom_order
    atom_pos = batch["initial_atom_pos"]
    if global_config.bfloat16: atom_pos = atom_pos.astype(jnp.float32)
    atom_pos = geometry.Vec3Array.from_array(atom_pos)
    rigid = all_atom_multimer.make_transform_from_reference(
      a_xyz=atom_pos[:, atom["N"]],
      b_xyz=atom_pos[:, atom["CA"]],
      c_xyz=atom_pos[:, atom["C"]]).scale_translation(1/c.position_scale)

  else:
    # Sequence Mask has extra 1 at the end.
    rigid = geometry.Rigid3Array.identity(sequence_mask.shape[:-1])

  fold_iteration = FoldIteration(c, global_config, name='fold_iteration')

  assert len(batch['seq_mask'].shape) == 1

  activations = {
      'act':
          act,
      'rigid':
          rigid
  }

  raw_pair = representations['pair']
  use_dropout = batch.get('use_dropout', False)
  skip_all_dropout = (
      prng.should_skip_dropout(getattr(c, 'dropout', 0.0), global_config, use_dropout)
      and not hk.running_init()
  )
  fast_sidechain_ipa = _sm_fast_sidechain_ipa_enabled(global_config)
  final_only_sc_cfg = c.get('final_iter_sidechain_only', None)
  final_iter_sidechain_only = (
      fast_sidechain_ipa
      if final_only_sc_cfg is None
      else bool(final_only_sc_cfg)
  ) and not hk.running_init() and c.num_layer >= 1
  hoist_bias_cfg = c.get('hoist_ipa_pair_bias', None)
  hoist_ipa_pair_bias = (
      fast_sidechain_ipa
      if hoist_bias_cfg is None
      else bool(hoist_bias_cfg)
  ) and not hk.running_init()

  use_fused_ln_ipa = (
      not hk.running_init()
      and bool(global_config.get('fast_kernels', True))
      and not bool(global_config.get('bfloat16_output', False))
      and raw_pair.dtype == jnp.bfloat16
      and accel.fast_ipa_enabled()
      and metal_engine.flash_ipa_fused_ln_enabled()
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
        axis=-1,
        create_scale=True,
        create_offset=True,
        name='pair_layer_norm')(
            utils.ensure_fp32_head_input(raw_pair, global_config))

  # Hoist loop-invariant IPA pair bias projection outside the fold_iteration scan
  # via self._ipa_module to preserve exact Haiku checkpoint parameter paths.
  if use_pair_ln_bias:
    ln_mean, ln_rstd, attention_2d_bias = fold_iteration(
        None,
        aatype=None,
        sequence_mask=None,
        update_rigid=False,
        initial_act=None,
        use_dropout=use_dropout,
        safe_key=None,
        static_feat_2d=act_2d,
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
            aatype=None,
            sequence_mask=None,
            update_rigid=False,
            initial_act=None,
            use_dropout=use_dropout,
            safe_key=None,
            static_feat_2d=act_2d,
            only_attention_2d_bias=True,
            pair_ln_bundle=pair_ln_bundle)
        if hoist_ipa_pair_bias
        else None
    )

  def _run_iter(act, key, *, compute_sidechain: bool):
    return fold_iteration(
        act,
        initial_act=initial_act,
        static_feat_2d=act_2d,
        aatype=batch['aatype'],
        safe_key=None if key is None else prng.SafeKey(key),
        sequence_mask=sequence_mask,
        update_rigid=True,
        use_dropout=use_dropout,
        attention_2d_bias=attention_2d_bias,
        compute_sidechain=compute_sidechain,
        pair_ln_bundle=pair_ln_bundle)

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

  skip_sc_rec0 = False
  if (
      bool(global_config.get('intermediate_recycle', False))
      and bool(global_config.get('fast_kernels', False))
      and not hk.running_init()
  ):
    skip_sc_rec0 = accel.rec0_bb_only_enabled()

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
      all_rigids = jax.tree_util.tree_map(
          lambda h, l: jnp.concatenate([h, l[None]], axis=0),
          head_outputs['rigid'],
          final_output['rigid'])
    else:
      all_rigids = jax.tree_util.tree_map(
          lambda l: l[None], final_output['rigid'])
    if skip_sc_rec0:
      output = {
          'rigid': all_rigids,
          'sc': None,
      }
    else:
      output = {
          'rigid': all_rigids,
          'sc': jax.tree_util.tree_map(lambda x: x[None], final_output['sc']),
      }
  else:
    def fold_iter(act, key):
      return _run_iter(act, key, compute_sidechain=True)
    activations, output = _scan_fn(
        fold_iter, activations, keys, length=c.num_layer)
  output['act'] = activations['act']
  return output


class StructureModule(hk.Module):
  """StructureModule as a network head.

  Jumper et al. (2021) Suppl. Alg. 20 "StructureModule"
  """

  def __init__(self,
               config: ml_collections.ConfigDict,
               global_config: ml_collections.ConfigDict,
               name: str = 'structure_module'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self,
               representations: Mapping[str, jnp.ndarray],
               batch: Mapping[str, Any],
               safe_key: Optional[prng.SafeKey] = None,
               prepacked_keep_sm: Optional[jnp.ndarray] = None,
               prepacked_sm_kr: Optional[jnp.ndarray] = None,
               ) -> Dict[str, Any]:
    c = self.config
    ret = {}

    skip_all_dropout = (
        prng.should_skip_dropout(
            getattr(c, 'dropout', 0.0),
            self.global_config,
            batch.get('use_dropout', False))
        and not hk.running_init()
    )
    if safe_key is None:
      safe_key = None if skip_all_dropout else prng.SafeKey(hk.next_rng_key())

    skip_sc_rec0 = False
    if (
        bool(self.global_config.get('intermediate_recycle', False))
        and bool(self.global_config.get('fast_kernels', False))
        and not hk.running_init()
    ):
      skip_sc_rec0 = accel.rec0_bb_only_enabled()

    # Native reduced-output SM path emits traj, final_atom14_positions/mask, final_atom_positions/mask,
    # final_rigids, and act (no sidechains dict; BindCraft2 consumes none). Guarded to initial_atom_pos is None
    # so gradients through differentiable initial_atom_pos are never silently dropped.
    if (not hk.running_init()
        and 'initial_atom_pos' not in batch
        and batch.get('_tc2_sm_slab') is not None):
      if cuda_engine.native_trunk_enabled() and cuda_engine.native_sm_enabled():
        _nat_sm = cuda_engine.api.try_run_native_structure_module(
            representations['single'],
            utils.ensure_fp32_head_input(representations['pair'], self.global_config),
            batch['aatype'],
            batch['seq_mask'],
            sm_config=c,
            global_config=self.global_config,
            safe_key=safe_key,
            use_dropout=batch.get('use_dropout', False),
            skip_all_dropout=skip_all_dropout,
            rec0_bb_only=skip_sc_rec0,
            init_rigid_in=None,
            prepacked_slab=batch.get('_tc2_sm_slab'),
            prepacked_keep_sm=prepacked_keep_sm,
            prepacked_sm_kr=prepacked_sm_kr,
        )
        if _nat_sm is not None:
          traj, atom14_pos, atom37_pos, _angles, act_out = _nat_sm
          aatype = batch['aatype']
          seq_mask = batch['seq_mask']
          ret['traj'] = traj
          ret['final_atom14_positions'] = atom14_pos
          ret['final_atom14_mask'] = all_atom_multimer.get_atom14_mask(aatype) * seq_mask[:, None]
          ret['final_atom_positions'] = atom37_pos
          ret['final_atom_mask'] = all_atom_multimer.get_atom37_mask(aatype) * seq_mask[:, None]
          ret['final_rigids'] = traj[-1]
          ret['act'] = act_out
          return ret

    output = generate_monomer_rigids(
        representations=representations,
        batch=batch,
        config=self.config,
        global_config=self.global_config,
        safe_key=safe_key)

    ret['traj'] = output['rigid'].scale_translation(c.position_scale).to_array()
    aatype = batch['aatype']
    seq_mask = batch['seq_mask']
    atom14_pred_mask = all_atom_multimer.get_atom14_mask(
        aatype) * seq_mask[:, None]
    atom37_mask = all_atom_multimer.get_atom37_mask(aatype) * seq_mask[:, None]
    if output['sc'] is None:
      # Exact rigid-group-0 backbone atoms (N=0, CA=1, C=2, CB=3) for rec0:
      # zero MultiRigidSidechain MLP, zero chi torsions, zero 14->37 scatter.
      final_rigid = output['rigid'][-1].scale_translation(c.position_scale)
      lit_all = jnp.asarray(
          residue_constants.restype_atom14_rigid_group_positions,
          dtype=jnp.float32)  # [21, 14, 3]
      lit_ncacb = lit_all[aatype][:, (0, 1, 2, 4), :]  # [N, 4, 3]
      ncacb_vec = final_rigid[:, None].apply_to_point(
          geometry.Vec3Array.from_array(lit_ncacb)).to_array()  # [N, 4, 3]
      ncacb_vec = ncacb_vec * atom37_mask[:, :4, None]
      atom37_pred_positions = jnp.zeros(
          (aatype.shape[0], 37, 3), dtype=ncacb_vec.dtype
      ).at[:, :4, :].set(ncacb_vec)
      ret['final_atom14_positions'] = jnp.zeros(
          (aatype.shape[0], 14, 3), dtype=ncacb_vec.dtype)
      ret['final_atom14_mask'] = atom14_pred_mask
      ret['final_atom_positions'] = atom37_pred_positions  # (N, 37, 3)
      ret['final_atom_mask'] = atom37_mask  # (N, 37)
      ret['final_rigids'] = ret['traj'][-1]
      ret['act'] = output['act']
      return ret

    ret['sidechains'] = output['sc']
    ret['sidechains']['atom_pos'] = ret['sidechains']['atom_pos'].to_array()
    ret['sidechains']['frames'] = ret['sidechains']['frames'].to_array()
    if 'local_atom_pos' in ret['sidechains']:
      ret['sidechains']['local_atom_pos'] = ret['sidechains'][
          'local_atom_pos'].to_array()
      ret['sidechains']['local_frames'] = ret['sidechains'][
          'local_frames'].to_array()

    atom14_pred_positions = output['sc']['atom_pos'][-1]
    ret['final_atom14_positions'] = atom14_pred_positions  # (N, 14, 3)
    ret['final_atom14_mask'] = atom14_pred_mask  # (N, 14)

    atom37_pred_positions = all_atom_multimer.atom14_to_atom37(
        atom14_pred_positions, aatype)
    atom37_pred_positions *= atom37_mask[:, :, None]
    ret['final_atom_positions'] = atom37_pred_positions  # (N, 37, 3)
    ret['final_atom_mask'] = atom37_mask  # (N, 37)
    ret['final_rigids'] = ret['traj'][-1]

    ret['act'] = output['act']

    return ret


def compute_atom14_gt(
    aatype: jnp.ndarray,
    all_atom_positions: geometry.Vec3Array,
    all_atom_mask: jnp.ndarray,
    pred_pos: geometry.Vec3Array
) -> Tuple[geometry.Vec3Array, jnp.ndarray, jnp.ndarray]:
  """Find atom14 positions, this includes finding the correct renaming."""
  gt_positions, gt_mask = all_atom_multimer.atom37_to_atom14(
      aatype, all_atom_positions,
      all_atom_mask)
  alt_gt_positions, alt_gt_mask = all_atom_multimer.get_alt_atom14(
      aatype, gt_positions, gt_mask)
  atom_is_ambiguous = all_atom_multimer.get_atom14_is_ambiguous(aatype)

  alt_naming_is_better = all_atom_multimer.find_optimal_renaming(
      gt_positions=gt_positions,
      alt_gt_positions=alt_gt_positions,
      atom_is_ambiguous=atom_is_ambiguous,
      gt_exists=gt_mask,
      pred_positions=pred_pos)

  use_alt = alt_naming_is_better[:, None]

  gt_mask = (1. - use_alt) * gt_mask + use_alt * alt_gt_mask
  gt_positions = (1. - use_alt) * gt_positions + use_alt * alt_gt_positions

  return gt_positions, alt_gt_mask, alt_naming_is_better


def backbone_loss(gt_rigid: geometry.Rigid3Array,
                  gt_frames_mask: jnp.ndarray,
                  gt_positions_mask: jnp.ndarray,
                  target_rigid: geometry.Rigid3Array,
                  config: ml_collections.ConfigDict,
                  pair_mask: jnp.ndarray
                  ) -> Tuple[Float, jnp.ndarray]:
  """Backbone FAPE Loss."""
  loss_fn = functools.partial(
      all_atom_multimer.frame_aligned_point_error,
      l1_clamp_distance=config.atom_clamp_distance,
      length_scale=config.loss_unit_distance)

  loss_fn = jax.vmap(loss_fn, (0, None, None, 0, None, None, None))
  fape = loss_fn(target_rigid, gt_rigid, gt_frames_mask,
                 target_rigid.translation, gt_rigid.translation,
                 gt_positions_mask, pair_mask)

  return jnp.mean(fape), fape[-1]


def compute_frames(
    aatype: jnp.ndarray,
    all_atom_positions: geometry.Vec3Array,
    all_atom_mask: jnp.ndarray,
    use_alt: jnp.ndarray
    ) -> Tuple[geometry.Rigid3Array, jnp.ndarray]:
  """Compute Frames from all atom positions.

  Args:
    aatype: array of aatypes, int of [N]
    all_atom_positions: Vector of all atom positions, shape [N, 37]
    all_atom_mask: mask, shape [N]
    use_alt: whether to use alternative orientation for ambiguous aatypes
             shape [N]
  Returns:
    Rigid corresponding to Frames w shape [N, 8],
    mask which Rigids are present w shape [N, 8]
  """
  frames_batch = all_atom_multimer.atom37_to_frames(aatype, all_atom_positions,
                                                    all_atom_mask)
  gt_frames = frames_batch['rigidgroups_gt_frames']
  alt_gt_frames = frames_batch['rigidgroups_alt_gt_frames']
  use_alt = use_alt[:, None]

  renamed_gt_frames = jax.tree_util.tree_map(
      lambda x, y: (1. - use_alt) * x + use_alt * y, gt_frames, alt_gt_frames)

  return renamed_gt_frames, frames_batch['rigidgroups_gt_exists']


def sidechain_loss(gt_frames: geometry.Rigid3Array,
                   gt_frames_mask: jnp.ndarray,
                   gt_positions: geometry.Vec3Array,
                   gt_mask: jnp.ndarray,
                   pred_frames: geometry.Rigid3Array,
                   pred_positions: geometry.Vec3Array,
                   config: ml_collections.ConfigDict
                   ) -> Dict[str, jnp.ndarray]:
  """Sidechain Loss using cleaned up rigids."""

  flat_gt_frames = jax.tree_util.tree_map(jnp.ravel, gt_frames)
  flat_frames_mask = jnp.ravel(gt_frames_mask)

  flat_gt_positions = jax.tree_util.tree_map(jnp.ravel, gt_positions)
  flat_positions_mask = jnp.ravel(gt_mask)

  # Compute frame_aligned_point_error score for the final layer.
  def _slice_last_layer_and_flatten(x):
    return jnp.ravel(x[-1])

  flat_pred_frames = jax.tree_util.tree_map(_slice_last_layer_and_flatten, pred_frames)
  flat_pred_positions = jax.tree_util.tree_map(_slice_last_layer_and_flatten,
                                     pred_positions)
  fape = all_atom_multimer.frame_aligned_point_error(
      pred_frames=flat_pred_frames,
      target_frames=flat_gt_frames,
      frames_mask=flat_frames_mask,
      pred_positions=flat_pred_positions,
      target_positions=flat_gt_positions,
      positions_mask=flat_positions_mask,
      pair_mask=None,
      length_scale=config.sidechain.loss_unit_distance,
      l1_clamp_distance=config.sidechain.atom_clamp_distance)

  return {
      'fape': fape,
      'loss': fape}


def structural_violation_loss(mask: jnp.ndarray,
                              violations: Mapping[str, Float],
                              config: ml_collections.ConfigDict
                              ) -> Float:
  """Computes Loss for structural Violations."""
  # Put all violation losses together to one large loss.
  num_atoms = jnp.sum(mask).astype(jnp.float32) + 1e-6
  between_residues = violations['between_residues']
  within_residues = violations['within_residues']
  return (config.structural_violation_loss_weight *
          (between_residues['bonds_c_n_loss_mean'] +
           between_residues['angles_ca_c_n_loss_mean']  +
           between_residues['angles_c_n_ca_loss_mean'] +
           jnp.sum(between_residues['clashes_per_atom_loss_sum'] +
                   within_residues['per_atom_loss_sum']) / num_atoms
           ))


def find_structural_violations(
    aatype: jnp.ndarray,
    residue_index: jnp.ndarray,
    mask: jnp.ndarray,
    pred_positions: geometry.Vec3Array,  # (N, 14)
    config: ml_collections.ConfigDict,
    asym_id: jnp.ndarray,
    ) -> Dict[str, Any]:
  """Computes several checks for structural Violations."""

  # Compute between residue backbone violations of bonds and angles.
  connection_violations = all_atom_multimer.between_residue_bond_loss(
      pred_atom_positions=pred_positions,
      pred_atom_mask=mask.astype(jnp.float32),
      residue_index=residue_index.astype(jnp.float32),
      aatype=aatype,
      tolerance_factor_soft=config.violation_tolerance_factor,
      tolerance_factor_hard=config.violation_tolerance_factor)

  # Compute the van der Waals radius for every atom
  # (the first letter of the atom name is the element type).
  # shape (N, 14)
  atomtype_radius = jnp.array([
      residue_constants.van_der_waals_radius[name[0]]
      for name in residue_constants.atom_types
  ])
  residx_atom14_to_atom37 = all_atom_multimer.get_atom14_to_atom37_map(aatype)
  atom_radius = mask * utils.batched_gather(atomtype_radius,
                                            residx_atom14_to_atom37)

  # Compute the between residue clash loss.
  between_residue_clashes = all_atom_multimer.between_residue_clash_loss(
      pred_positions=pred_positions,
      atom_exists=mask,
      atom_radius=atom_radius,
      residue_index=residue_index,
      overlap_tolerance_soft=config.clash_overlap_tolerance,
      overlap_tolerance_hard=config.clash_overlap_tolerance,
      asym_id=asym_id)

  # Compute all within-residue violations (clashes,
  # bond length and angle violations).
  restype_atom14_bounds = residue_constants.make_atom14_dists_bounds(
      overlap_tolerance=config.clash_overlap_tolerance,
      bond_length_tolerance_factor=config.violation_tolerance_factor)
  dists_lower_bound = utils.batched_gather(restype_atom14_bounds['lower_bound'],
                                           aatype)
  dists_upper_bound = utils.batched_gather(restype_atom14_bounds['upper_bound'],
                                           aatype)
  within_residue_violations = all_atom_multimer.within_residue_violations(
      pred_positions=pred_positions,
      atom_exists=mask,
      dists_lower_bound=dists_lower_bound,
      dists_upper_bound=dists_upper_bound,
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
    residue_index: jnp.ndarray,
    mask: jnp.ndarray,
    seq_mask: jnp.ndarray,
    pred_positions: geometry.Vec3Array,  # (N, 14)
    violations: Mapping[str, jnp.ndarray],
) -> Dict[str, jnp.ndarray]:
  """Compute several metrics to assess the structural violations."""
  ret = {}
  between_residues = violations['between_residues']
  within_residues = violations['within_residues']
  extreme_ca_ca_violations = all_atom_multimer.extreme_ca_ca_distance_violations(
      positions=pred_positions,
      mask=mask.astype(jnp.float32),
      residue_index=residue_index.astype(jnp.float32))
  ret['violations_extreme_ca_ca_distance'] = extreme_ca_ca_violations
  ret['violations_between_residue_bond'] = utils.mask_mean(
      mask=seq_mask,
      value=between_residues['connections_per_residue_violation_mask'])
  ret['violations_between_residue_clash'] = utils.mask_mean(
      mask=seq_mask,
      value=jnp.max(between_residues['clashes_per_atom_clash_mask'], axis=-1))
  ret['violations_within_residue'] = utils.mask_mean(
      mask=seq_mask,
      value=jnp.max(within_residues['per_atom_violations'], axis=-1))
  ret['violations_per_residue'] = utils.mask_mean(
      mask=seq_mask, value=violations['total_per_residue_violations_mask'])
  return ret


def supervised_chi_loss(
    sequence_mask: jnp.ndarray,
    target_chi_mask: jnp.ndarray,
    aatype: jnp.ndarray,
    target_chi_angles: jnp.ndarray,
    pred_angles: jnp.ndarray,
    unnormed_angles: jnp.ndarray,
    config: ml_collections.ConfigDict) -> Tuple[Float, Float, Float]:
  """Computes loss for direct chi angle supervision."""
  eps = 1e-6
  chi_mask = target_chi_mask.astype(jnp.float32)

  pred_angles = pred_angles[:, :, 3:]

  residue_type_one_hot = jax.nn.one_hot(
      aatype, residue_constants.restype_num + 1, dtype=jnp.float32)[None]
  chi_pi_periodic = jnp.einsum('ijk, kl->ijl', residue_type_one_hot,
                               jnp.asarray(residue_constants.chi_pi_periodic))

  true_chi = target_chi_angles[None]
  sin_true_chi = jnp.sin(true_chi)
  cos_true_chi = jnp.cos(true_chi)
  sin_cos_true_chi = jnp.stack([sin_true_chi, cos_true_chi], axis=-1)

  # This is -1 if chi is pi periodic and +1 if it's 2 pi periodic
  shifted_mask = (1 - 2 * chi_pi_periodic)[..., None]
  sin_cos_true_chi_shifted = shifted_mask * sin_cos_true_chi

  sq_chi_error = jnp.sum(
      squared_difference(sin_cos_true_chi, pred_angles), -1)
  sq_chi_error_shifted = jnp.sum(
      squared_difference(sin_cos_true_chi_shifted, pred_angles), -1)
  sq_chi_error = jnp.minimum(sq_chi_error, sq_chi_error_shifted)

  sq_chi_loss = utils.mask_mean(mask=chi_mask[None], value=sq_chi_error)
  angle_norm = jnp.sqrt(jnp.sum(jnp.square(unnormed_angles), axis=-1) + eps)
  norm_error = jnp.abs(angle_norm - 1.)
  angle_norm_loss = utils.mask_mean(mask=sequence_mask[None, :, None],
                                    value=norm_error)
  loss = (config.chi_weight * sq_chi_loss
          + config.angle_norm_weight * angle_norm_loss)
  return loss, sq_chi_loss, angle_norm_loss


def l2_normalize(x: jnp.ndarray,
                 axis: int = -1,
                 epsilon: float = 1e-12
                 ) -> jnp.ndarray:
  return x / jnp.sqrt(
      jnp.maximum(jnp.sum(x**2, axis=axis, keepdims=True), epsilon))


def get_renamed_chi_angles(aatype: jnp.ndarray,
                           chi_angles: jnp.ndarray,
                           alt_is_better: jnp.ndarray
                           ) -> jnp.ndarray:
  """Return renamed chi angles."""
  chi_angle_is_ambiguous = utils.batched_gather(
      jnp.array(residue_constants.chi_pi_periodic, dtype=jnp.float32), aatype)
  alt_chi_angles = chi_angles + np.pi * chi_angle_is_ambiguous
  # Map back to [-pi, pi].
  alt_chi_angles = alt_chi_angles - 2 * np.pi * (alt_chi_angles > np.pi).astype(
      jnp.float32)
  alt_is_better = alt_is_better[:, None]
  return (1. - alt_is_better) * chi_angles + alt_is_better * alt_chi_angles


class MultiRigidSidechain(hk.Module):
  """Class to make side chain atoms."""

  def __init__(self,
               config: ml_collections.ConfigDict,
               global_config: ml_collections.ConfigDict,
               name: str = 'rigid_sidechain'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self,
               rigid: geometry.Rigid3Array,
               representations_list: Iterable[jnp.ndarray],
               aatype: jnp.ndarray
               ) -> Dict[str, Any]:
    """Predict sidechains using multi-rigid representations.

    Args:
      rigid: The Rigid's for each residue (translations in angstoms)
      representations_list: A list of activations to predict sidechains from.
      aatype: amino acid types.

    Returns:
      dict containing atom positions and frames (in angstrom)
    """
    act = [
        common_modules.Linear(  # pylint: disable=g-complex-comprehension
            self.config.num_channel,
            name='input_projection')(jax.nn.relu(x))
        for x in representations_list]
    # Sum the activation list (equivalent to concat then Conv1D)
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

    # Map activations to torsion angles.
    # [batch_size, num_res, 14]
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
    # geometry.Rigid3Array with shape (N, 8)
    all_frames_to_global = all_atom_multimer.torsion_angles_to_frames(
        aatype,
        rigid,
        angles)

    # Use frames and literature positions to create the final atom coordinates.
    # geometry.Vec3Array with shape (N, 14)
    pred_positions = all_atom_multimer.frames_and_literature_positions_to_atom14_pos(
        aatype, all_frames_to_global)

    outputs.update({
        'atom_pos': pred_positions,  # geometry.Vec3Array (N, 14)
        'frames': all_frames_to_global,  # geometry.Rigid3Array (N, 8)
    })
    return outputs
