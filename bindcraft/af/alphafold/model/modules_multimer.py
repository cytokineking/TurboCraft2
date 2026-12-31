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
# Modified for TurboCraft2 (dead extra-MSA short-circuit); Ariax Bio, LLC
# modifications are governed by LICENSE; underlying AlphaFold 2 code
# remains governed by the Apache License, Version 2.0 above.

"""Core modules, which have been refactored in AlphaFold-Multimer.

The main difference is that MSA sampling pipeline is moved inside the JAX model
for easier implementation of recycling and ensembling.

Lower-level modules up to EvoformerIteration are reused from modules.py.
"""

from bindcraft._engine import cuda as cuda_engine
from bindcraft._engine import metal as metal_engine
import functools
import os
from typing import Sequence

from bindcraft.af import accel
from bindcraft.af.alphafold.common import residue_constants
from bindcraft.af.alphafold.model import all_atom_multimer
from bindcraft.af.alphafold.model import common_modules
from bindcraft.af.alphafold.model import folding_multimer
from bindcraft.af.alphafold.model import geometry
from bindcraft.af.alphafold.model import layer_stack
from bindcraft.af.alphafold.model import modules
from bindcraft.af.alphafold.model import prng
from bindcraft.af.alphafold.model import remat_policy
from bindcraft.af.alphafold.model import utils

import haiku as hk
import jax
from bindcraft._engine import tpu
import jax.numpy as jnp
import numpy as np

STATIC_EMBED_KEYS = (
    'static_relpos',
    'static_tmpl_pair_0_7',
    'static_tmpl_1d',
    'static_tmpl_mask',
    'static_opm_inv_norm',
)

STATIC_EMBED_PARAM_SUFFIXES = (
    '~_relative_encoding/position_activations',
    *(
        f'template_embedding/single_template_embedding/template_pair_embedding_{i}'
        for i in range(8)
    ),
    'template_single_embedding',
    'template_projection',
)


def extract_static_embed_params(
    params,
    param_prefix: str = 'alphafold/alphafold_iteration/evoformer',
) -> dict:
  """Extract the static embedding parameter sub-dicts normalized to ``evoformer/...``."""
  prefix = f'{param_prefix}/' if param_prefix else ''
  out = {}
  for suffix in STATIC_EMBED_PARAM_SUFFIXES:
    full_key = f'{prefix}{suffix}'
    if full_key in params:
      out[f'evoformer/{suffix}'] = params[full_key]
  return out


def _static_embed_lookup(batch, key: str):
  """Look up a dynamic static-embedding operand from ``batch['_tc2_static_embeds']`` or top-level."""
  if hk.running_init():
    return None
  nested = batch.get('_tc2_static_embeds')
  if nested is not None and key in nested:
    return nested[key]
  return batch.get(key)


def _template_pair_static_features_0_7(
    template_batch, multichain_mask_2d, config, global_config, dtype):
  """Compute the 8 static template pair feature components (indices 0..7)."""
  gc = global_config
  c = config
  if "template_dgram" in template_batch:
    template_dgram = template_batch["template_dgram"].astype(dtype)
    template_dgram *= multichain_mask_2d[..., None]
    pseudo_beta_mask_2d = template_dgram.sum(-1)
  else:
    # Compute distogram feature for the template.
    template_positions, pseudo_beta_mask = modules.pseudo_beta_fn(
        template_batch["template_aatype"],
        template_batch["template_all_atom_positions"],
        template_batch["template_all_atom_mask"])
    pseudo_beta_mask_2d = (pseudo_beta_mask[:, None] *
                           pseudo_beta_mask[None, :])
    pseudo_beta_mask_2d *= multichain_mask_2d
    template_dgram = modules.dgram_from_positions(
        template_positions, **c.dgram_features)
    template_dgram *= pseudo_beta_mask_2d[..., None]
    template_dgram = template_dgram.astype(dtype)
    pseudo_beta_mask_2d = pseudo_beta_mask_2d.astype(dtype)

  to_concat = [(template_dgram, 1), (pseudo_beta_mask_2d, 0)]
  aatype = jax.nn.one_hot(template_batch["template_aatype"], 22, axis=-1, dtype=dtype)
  to_concat.append((aatype[None, :, :], 1))
  to_concat.append((aatype[:, None, :], 1))

  # Compute a feature representing the normalized vector between each
  # backbone affine - i.e. in each residues local frame, what direction are
  # each of the other residues.
  raw_atom_pos = template_batch["template_all_atom_positions"]
  if gc.bfloat16:
    raw_atom_pos = raw_atom_pos.astype(jnp.float32)

  atom_pos = geometry.Vec3Array.from_array(raw_atom_pos)
  rigid, backbone_mask = folding_multimer.make_backbone_affine(
      atom_pos,
      template_batch["template_all_atom_mask"],
      template_batch["template_aatype"])
  points = rigid.translation
  rigid_vec = rigid[:, None].inverse().apply_to_point(points)
  unit_vector = rigid_vec.normalized()
  unit_vector = [unit_vector.x, unit_vector.y, unit_vector.z]

  if gc.bfloat16:
    unit_vector = [x.astype(jnp.bfloat16) for x in unit_vector]
    backbone_mask = backbone_mask.astype(jnp.bfloat16)

  backbone_mask_2d = jnp.sqrt(backbone_mask[:, None] * backbone_mask[None, :])
  backbone_mask_2d *= multichain_mask_2d
  unit_vector = [x * backbone_mask_2d for x in unit_vector]

  # Note that the backbone_mask takes into account C, CA and N (unlike
  # pseudo beta mask which just needs CB) so we add both masks as features.
  to_concat.extend([(x, 0) for x in unit_vector])
  to_concat.append((backbone_mask_2d, 0))
  return to_concat


def _compute_template_pair_static_0_7(
    template_batch, multichain_mask_2d, config, global_config, dtype):
  """Sum template_pair_embedding_0..7 in exact original order and dtype."""
  num_channels = config.num_channels
  to_concat = _template_pair_static_features_0_7(
      template_batch, multichain_mask_2d, config, global_config, dtype)
  act = 0
  for i, (x, n_input_dims) in enumerate(to_concat):
    act += common_modules.Linear(
        num_channels,
        num_input_dims=n_input_dims,
        initializer='relu',
        name=f'template_pair_embedding_{i}')(x)
  return act


_wrap_tpu_remat = modules._wrap_tpu_remat
_run_tpu_layer_stack = modules._run_tpu_layer_stack
_run_evoformer_layer_stack = modules._run_evoformer_layer_stack

_FALSE_ENV_VALUES = frozenset({'0', 'false', 'f', 'no', 'n', 'off'})


def _opm_fast_enabled() -> bool:
  """Enable hoisted opm_inv_norm via accel.opm_fast_enabled() (default-ON on Metal)."""
  return accel.opm_fast_enabled()

def create_extra_msa_feature(batch, num_extra_msa):
  """Expand extra_msa into 1hot and concat with other extra msa features.
  We do this as late as possible as the one_hot extra msa can be very large.
  Args:
    batch: a dictionary with the following keys:
     * 'extra_msa': [num_seq, num_res] MSA that wasn't selected as a cluster
       centre. Note - This isn't one-hotted.
     * 'extra_deletion_matrix': [num_seq, num_res] Number of deletions at given
        position.
    num_extra_msa: Number of extra msa to use.
  Returns:
    Concatenated tensor of extra MSA features.
  """
  # 23 = 20 amino acids + 'X' for unknown + gap + bert mask
  extra_msa = batch['extra_msa'][:num_extra_msa]
  deletion_matrix = batch['extra_deletion_value'][:num_extra_msa]
  msa_1hot = jax.nn.one_hot(extra_msa, 23)
  has_deletion = jnp.clip(deletion_matrix, 0., 1.)[..., None]
  deletion_value = (jnp.arctan(deletion_matrix / 3.) * (2. / jnp.pi))[..., None]
  extra_msa_mask = batch['extra_msa_mask'][:num_extra_msa]
  return jnp.concatenate([msa_1hot, has_deletion, deletion_value],
                         axis=-1), extra_msa_mask

class AlphaFoldIteration(hk.Module):
  """A single recycling iteration of AlphaFold architecture.

  Computes ensembled (averaged) representations from the provided features.
  These representations are then passed to the various heads
  that have been requested by the configuration file.
  """

  def __init__(self, config, global_config, name='alphafold_iteration'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self,
               batch,
               return_representations=False,
               safe_key=None):


    # Compute representations for each MSA sample and average.
    embedding_module = EmbeddingsAndEvoformer(
        self.config.embeddings_and_evoformer, self.global_config)

    prepacked_dropouts = None
    prepacked_sm_key = None
    prepacked_fallback_evo_key = None
    prepacked_hk_consumed = False
    if (
        not hk.running_init()
        and safe_key is not None
        and batch.get('_tc2_trunk_slab') is not None
        and cuda_engine.native_trunk_enabled()
        and bool(self.global_config.get('bfloat16', False))
        and not prng.should_skip_dropout(None, self.global_config, batch.get('use_dropout', False))
        and not prng.should_skip_dropout(
            getattr(self.config.heads.get('structure_module'), 'dropout', 0.0),
            self.global_config,
            batch.get('use_dropout', False),
        )
    ):
      _pp_spec = cuda_engine.api.can_prepack_multimer_pass_dropouts(
          self.config, self.global_config, batch, skip_all_dropout=False)
      if _pp_spec is not None:
        # Consume the exact same Haiku PRNG keys in identical submodule order:
        # Template (num_templates) -> ExtraMSA (1) -> MainEvoformer (1) -> StructureModule (1).
        if _pp_spec['template_enabled'] and _pp_spec['num_templates'] > 0:
          for _ in range(int(_pp_spec['num_templates'])):
            _ = hk.next_rng_key()
        if _pp_spec['num_extra_blocks'] > 0:
          _ = hk.next_rng_key()
        if _pp_spec['num_main_blocks'] > 0:
          _ = hk.next_rng_key()
        _sm_root = hk.next_rng_key()
        prepacked_fallback_evo_key = safe_key.get()
        prepacked_sm_key = prng.SafeKey(_sm_root)
        prepacked_hk_consumed = True
        prepacked_dropouts = cuda_engine.api.pack_pass_dropouts(
            prepacked_fallback_evo_key,
            L=_pp_spec['L'],
            use_dropout=batch['use_dropout'],
            sm_root_key=_sm_root,
            opm_first=_pp_spec['opm_first'],
            multimer_mode=True,
            include_alphafold_iteration_split=True,
            template_enabled=_pp_spec['template_enabled'],
            num_templates=_pp_spec['num_templates'],
            num_tmpl_blocks=_pp_spec['num_tmpl_blocks'],
            num_extra_blocks=_pp_spec['num_extra_blocks'],
            num_main_blocks=_pp_spec['num_main_blocks'],
            num_sm_layers=_pp_spec['num_sm_layers'],
            empty_extra_msa=_pp_spec['empty_extra_msa'],
        )
    if prepacked_dropouts is not None:
      representations = embedding_module(
          batch,
          safe_key=None,
          prepacked_dropouts=prepacked_dropouts,
          prepacked_fallback_evo_key=prepacked_fallback_evo_key,
          prepacked_hk_consumed=prepacked_hk_consumed,
      )
    else:
      safe_key, safe_subkey = safe_key.split()
      representations = embedding_module(batch, safe_key=safe_subkey)

    self.representations = representations
    self.batch = batch
    self.heads = {}
    for head_name, head_config in sorted(self.config.heads.items()):
      if not head_config.weight:
        continue  # Do not instantiate zero-weight heads.

      head_factory = {
          'masked_msa':
              modules.MaskedMsaHead,
          'distogram':
              modules.DistogramHead,
          'structure_module':
              folding_multimer.StructureModule,
          'predicted_aligned_error':
              modules.PredictedAlignedErrorHead,
          'predicted_lddt':
              modules.PredictedLDDTHead,
          'experimentally_resolved':
              modules.ExperimentallyResolvedHead,
      }[head_name]
      self.heads[head_name] = (head_config,
                               head_factory(head_config, self.global_config))

    structure_module_output = None
    if 'entity_id' in batch and 'all_atom_positions' in batch:
      _, fold_module = self.heads['structure_module']
      if prepacked_dropouts is not None and prepacked_dropouts.keep_sm_u8 is not None:
        structure_module_output = fold_module(
            representations,
            batch,
            safe_key=prepacked_sm_key,
            prepacked_keep_sm=prepacked_dropouts.keep_sm_u8,
        )
      else:
        structure_module_output = fold_module(representations, batch)


    ret = {}
    ret['representations'] = representations

    for name, (head_config, module) in self.heads.items():
      if name == 'structure_module' and structure_module_output is not None:
        ret[name] = structure_module_output
        representations['structure_module'] = structure_module_output.pop('act')
      # Skip confidence heads until StructureModule is executed.
      elif name in {'predicted_lddt', 'predicted_aligned_error',
                    'experimentally_resolved'}:
        continue
      else:
        ret[name] = module(representations, batch)


    # Add confidence heads after StructureModule is executed.
    if self.config.heads.get('predicted_lddt.weight', 0.0):
      name = 'predicted_lddt'
      head_config, module = self.heads[name]
      ret[name] = module(representations, batch)

    if self.config.heads.experimentally_resolved.weight:
      name = 'experimentally_resolved'
      head_config, module = self.heads[name]
      ret[name] = module(representations, batch)

    if self.config.heads.get('predicted_aligned_error.weight', 0.0):
      name = 'predicted_aligned_error'
      head_config, module = self.heads[name]
      ret[name] = module(representations, batch)
      # Will be used for ipTM computation.
      ret[name]['asym_id'] = batch['asym_id']

    return ret

class AlphaFold(hk.Module):
  """AlphaFold-Multimer model with recycling.
  """

  def __init__(self, config, name='alphafold'):
    super().__init__(name=name)
    self.config = config
    self.global_config = config.global_config

  def __call__(
      self,
      batch,
      return_representations=False,
      safe_key=None):

    c = self.config
    impl = AlphaFoldIteration(c, self.global_config)

    if safe_key is None:
      safe_key = prng.SafeKey(hk.next_rng_key())
    elif isinstance(safe_key, jnp.ndarray):
      safe_key = prng.SafeKey(safe_key)

    assert isinstance(batch, dict)
    num_res = batch['aatype'].shape[0]
    
    def get_prev(ret):
      new_prev = {
          'prev_pos': ret['structure_module']['final_atom_positions'],
          'prev_msa_first_row': ret['representations']['msa_first_row'],
          'prev_pair': ret['representations']['pair'],
      }
      return new_prev

    def apply_network(prev, safe_key):
      recycled_batch = {**batch, **prev}
      return impl(
          batch=recycled_batch,
          safe_key=safe_key)
        
    with accel.fast_kernels_context(bool(self.global_config.get('fast_kernels', True))):
      ret = apply_network(prev=batch.pop("prev"), safe_key=safe_key)
    ret["prev"] = get_prev(ret)
    
    if not return_representations:
      del ret['representations']
    return ret

class EmbeddingsAndEvoformer(hk.Module):
  """Embeds the input data and runs Evoformer.

  Produces the MSA, single and pair representations.
  """

  def __init__(self, config, global_config, name='evoformer'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def _relative_encoding(self, batch):
    """Add relative position encodings.

    For position (i, j), the value is (i-j) clipped to [-k, k] and one-hotted.

    When not using 'use_chain_relative' the residue indices are used as is, e.g.
    for heteromers relative positions will be computed using the positions in
    the corresponding chains.

    When using 'use_chain_relative' we add an extra bin that denotes
    'different chain'. Furthermore we also provide the relative chain index
    (i.e. sym_id) clipped and one-hotted to the network. And an extra feature
    which denotes whether they belong to the same chain type, i.e. it's 0 if
    they are in different heteromer chains and 1 otherwise.

    Args:
      batch: batch.
    Returns:
      Feature embedding using the features as described before.
    """
    c = self.config
    gc = self.global_config
    rel_feats = []
    asym_id = batch['asym_id']
    asym_id_same = jnp.equal(asym_id[:, None], asym_id[None, :])

    if "offset" in batch:
      offset = batch['offset']
    else:
      pos = batch['residue_index']
      offset = pos[:, None] - pos[None, :]

    clipped_offset = jnp.clip(
        offset + c.max_relative_idx, min=0, max=2 * c.max_relative_idx)

    dtype = jnp.bfloat16 if gc.bfloat16 else jnp.float32

    if c.use_chain_relative:

      final_offset = jnp.where(asym_id_same, clipped_offset,
                               (2 * c.max_relative_idx + 1) *
                               jnp.ones_like(clipped_offset))

      rel_pos = jax.nn.one_hot(final_offset, 2 * c.max_relative_idx + 2)

      rel_feats.append(rel_pos)

      entity_id = batch['entity_id']
      entity_id_same = jnp.equal(entity_id[:, None], entity_id[None, :])
      rel_feats.append(entity_id_same.astype(rel_pos.dtype)[..., None])

      sym_id = batch['sym_id']
      rel_sym_id = sym_id[:, None] - sym_id[None, :]

      max_rel_chain = c.max_relative_chain

      clipped_rel_chain = jnp.clip(
          rel_sym_id + max_rel_chain, min=0, max=2 * max_rel_chain)

      final_rel_chain = jnp.where(entity_id_same, clipped_rel_chain,
                                  (2 * max_rel_chain + 1) *
                                  jnp.ones_like(clipped_rel_chain))
      rel_chain = jax.nn.one_hot(final_rel_chain, 2 * c.max_relative_chain + 2)

      rel_feats.append(rel_chain)

    else:
      rel_pos = jax.nn.one_hot(clipped_offset, 2 * c.max_relative_idx + 1)
      rel_feats.append(rel_pos)

    rel_feat = jnp.concatenate(rel_feats, axis=-1)

    rel_feat = rel_feat.astype(dtype)
    return common_modules.Linear(
        c.pair_channel,
        name='position_activations')(rel_feat)

  def __call__(self, batch, safe_key=None, prepacked_dropouts=None,
               prepacked_fallback_evo_key=None, prepacked_hk_consumed=False):

    c = self.config
    gc = self.global_config

    batch = dict(batch)
    dtype = jnp.bfloat16 if gc.bfloat16 else jnp.float32

    skip_all_dropout = (
        prng.should_skip_dropout(None, gc, batch["use_dropout"])
        and not hk.running_init()
    )
    _pp_pair_kr_f32 = None
    _pp_msa_kr_f32 = None
    _pp_cur_fb = None
    _pp_tmpl_fb = None
    if prepacked_dropouts is not None and not skip_all_dropout:
      _pp_pair_kr_f32 = prepacked_dropouts.pair_kr_bf16.astype(jnp.float32).reshape((1,))
      _pp_msa_kr_f32 = prepacked_dropouts.main_msa_kr_bf16.astype(jnp.float32).reshape((1,))
      if prepacked_fallback_evo_key is not None:
        _, _pp_cur_fb = jax.random.split(prepacked_fallback_evo_key, 2)
    elif safe_key is None:
      safe_key = None if skip_all_dropout else prng.SafeKey(hk.next_rng_key())

    output = {}
    with utils.bfloat16_context():
      
      msa_feat = batch['msa_feat'].astype(dtype)
      target_feat = jnp.pad(batch["target_feat"].astype(dtype),[[0,0],[0,1]])
      preprocess_1d = common_modules.Linear(c.msa_channel, name='preprocess_1d')(target_feat)
      preprocess_msa = common_modules.Linear(c.msa_channel, name='preprocess_msa')(msa_feat)
      msa_activations = preprocess_1d[None] + preprocess_msa
      num_msa_sequences = msa_activations.shape[0]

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

      if c.recycle_pos:
        prev_pseudo_beta = modules.pseudo_beta_fn(batch['aatype'], batch['prev_pos'], None)
        dgram = modules.dgram_from_positions(prev_pseudo_beta, **self.config.prev_pos)
        dgram = dgram.astype(dtype)
        pair_activations += common_modules.Linear(c.pair_channel, name='prev_pos_linear')(dgram)

      if c.recycle_features:
        prev_msa_first_row = common_modules.LayerNorm(
            axis=[-1],
            create_scale=True,
            create_offset=True,
            name='prev_msa_first_row_norm')(batch['prev_msa_first_row']).astype(dtype)
        
        msa_activations = msa_activations.at[0].add(prev_msa_first_row)

        pair_activations += common_modules.LayerNorm(
            axis=[-1],
            create_scale=True,
            create_offset=True,
            name='prev_pair_norm')(batch['prev_pair']).astype(dtype)

      if c.max_relative_idx:
        static_relpos = _static_embed_lookup(batch, 'static_relpos')
        if static_relpos is not None:
          expected_shape = (
              pair_activations.shape[0],
              pair_activations.shape[1],
              c.pair_channel,
          )
          if static_relpos.shape != expected_shape or static_relpos.dtype != dtype:
            raise ValueError(
                f'static_relpos must have shape {expected_shape} and dtype {dtype}, '
                f'got shape {static_relpos.shape} and dtype {static_relpos.dtype}'
            )
          pair_activations += static_relpos
        else:
          pair_activations += self._relative_encoding(batch)

      if c.template.enabled:
        template_module = TemplateEmbedding(c.template, gc)
        static_tmpl_pair_0_7 = _static_embed_lookup(batch, 'static_tmpl_pair_0_7')
        if static_tmpl_pair_0_7 is not None:
          template_batch = {'template_aatype': batch['template_aatype']}
          multichain_mask = None
        else:
          template_batch = {
              'template_aatype': batch['template_aatype'],
              'template_all_atom_positions': batch['template_all_atom_positions'],
              'template_all_atom_mask': batch['template_all_atom_mask']
          }
          if "template_dgram" in batch:
            template_batch["template_dgram"] = batch["template_dgram"]

          # Construct a mask such that only intra-chain template features are
          # computed, since all templates are for each chain individually.
          multichain_mask = batch['asym_id'][:, None] == batch['asym_id'][None, :]
          multichain_mask = jnp.where(batch["mask_template_interchain"], multichain_mask, True)

        if prepacked_dropouts is not None and not skip_all_dropout:
          _pp_tmpl_sk = None
          if _pp_cur_fb is not None:
            _pp_cur_fb, _pp_tmpl_fb = jax.random.split(_pp_cur_fb, 2)
            _pp_tmpl_sk = prng.SafeKey(_pp_tmpl_fb)
          template_act = template_module(
              query_embedding=pair_activations,
              template_batch=template_batch,
              padding_mask_2d=mask_2d,
              multichain_mask_2d=multichain_mask,
              use_dropout=batch["use_dropout"],
              safe_key=_pp_tmpl_sk,
              kv_perm=tri_attn_kv_perm,
              precomputed_pair_0_7=static_tmpl_pair_0_7,
              seq_mask=batch['seq_mask'],
              native_tmpl_slab=batch.get('_tc2_tmpl_slab'),
              prepacked_keep_tmpl=prepacked_dropouts.keep_tmpl_u8,
              prepacked_pair_kr=_pp_pair_kr_f32,
              prepacked_hk_consumed=prepacked_hk_consumed)
        else:
          safe_key, safe_subkey = prng.safe_split(safe_key, skip=skip_all_dropout)
          template_act = template_module(
              query_embedding=pair_activations,
              template_batch=template_batch,
              padding_mask_2d=mask_2d,
              multichain_mask_2d=multichain_mask,
              use_dropout=batch["use_dropout"],
              safe_key=safe_subkey,
              kv_perm=tri_attn_kv_perm,
              precomputed_pair_0_7=static_tmpl_pair_0_7,
              seq_mask=batch['seq_mask'],
              native_tmpl_slab=batch.get('_tc2_tmpl_slab'))
        pair_activations += template_act

      # Extra MSA stack.
      _raw_em = batch['extra_msa_mask'][:c.num_extra_msa]
      _em_is_tracer = isinstance(_raw_em, jax.core.Tracer)
      _em_proof = batch.get('_tc2_extra_mask_proven_empty')
      _em_has_static_proof = False
      if _em_proof is not None and not isinstance(_em_proof, jax.core.Tracer):
        if type(_em_proof).__name__ == '_ExtraMaskProvenEmpty':
          _em_has_static_proof = cuda_engine.valid_mask_proof(_em_proof)
        elif isinstance(_em_proof, bool):
          _em_has_static_proof = _em_proof
      _extra_mask_proven_empty = (
          bool(int(_raw_em.shape[0]) == 1)
          and (
              _em_has_static_proof
              if _em_is_tracer
              else (not bool(np.any(np.asarray(_raw_em) != 0)))
          )
      )
      _use_empty_extra = (
          bool(gc.get('empty_extra_msa', False))
          and not hk.running_init()
          and _extra_mask_proven_empty
      )
      if _use_empty_extra:
        extra_msa_activations = jnp.zeros((1, 1, 1), dtype=dtype)
        extra_msa_mask = _raw_em.astype(dtype)
      else:
        (extra_msa_feat, extra_msa_mask) = create_extra_msa_feature(batch, c.num_extra_msa)
        extra_msa_activations = common_modules.Linear(c.extra_msa_channel,
                                                      name='extra_msa_activations')(extra_msa_feat).astype(dtype)
        extra_msa_mask = extra_msa_mask.astype(dtype)
      extra_evoformer_input = {'msa': extra_msa_activations, 'pair': pair_activations}
      extra_masks = {'msa': extra_msa_mask, 'pair': mask_2d, 'pair_seq': batch['seq_mask']}
      extra_evoformer_iteration = modules.EvoformerIteration(c.evoformer, gc, is_extra_msa=True, name='extra_msa_stack')

      def extra_evoformer_fn(x):
        act, safe_key = x
        safe_key, safe_subkey = prng.safe_split(safe_key, skip=skip_all_dropout)
        extra_evoformer_output = extra_evoformer_iteration(
            activations=act,
            masks=extra_masks,
            use_dropout=batch["use_dropout"],
            safe_key=safe_subkey,
            kv_perm=tri_attn_kv_perm)
        return (extra_evoformer_output, safe_key)


      _pp_extra_fb = None
      if prepacked_dropouts is not None and not skip_all_dropout:
        safe_subkey = None
        if _pp_cur_fb is not None:
          _pp_cur_fb, _pp_extra_fb = jax.random.split(_pp_cur_fb, 2)
          safe_subkey = prng.SafeKey(_pp_extra_fb)
      else:
        safe_key, safe_subkey = prng.safe_split(safe_key, skip=skip_all_dropout)
      def run_extra_msa(pair_in, safe_key_in, safe_subkey_in):
        metal_extra_res = modules._maybe_run_metal_evo_trunk(
            extra_evoformer_input,
            extra_masks,
            safe_subkey_in,
            num_blocks=c.extra_msa_stack_num_block,
            evo_config=c.evoformer,
            global_config=gc,
            use_dropout=batch["use_dropout"],
            skip_all_dropout=skip_all_dropout,
            bf16_slab=None if hk.running_init() else batch.get('metal_extra_bf16'),
            f32_slab=None if hk.running_init() else batch.get('metal_extra_f32'),
            pair_only=True,
            opm_first=bool(c.evoformer.outer_product_mean.first),
        )
        if metal_extra_res is not None:
          return metal_extra_res[0]['pair'], metal_extra_res[1]
        if (not hk.running_init()
            and bool(gc.get('bfloat16', False))
            and _use_empty_extra
            and batch.get('_tc2_extra_slab') is not None):
          if cuda_engine.native_trunk_enabled() and cuda_engine.native_aux_enabled():
            _nat = cuda_engine.api.try_run_native_extra_msa_stack(
                pair_in, batch['seq_mask'], extra_msa_mask,
                evoformer_config=c.evoformer, global_config=gc,
                num_blocks=int(c.extra_msa_stack_num_block),
                safe_subkey=safe_subkey_in, use_dropout=batch['use_dropout'],
                skip_all_dropout=skip_all_dropout,
                prepacked_slab=batch.get('_tc2_extra_slab'),
                extra_mask_proven_empty=_extra_mask_proven_empty,
                prepacked_keep_extra_pair=(prepacked_dropouts.keep_extra_pair_u8 if prepacked_dropouts is not None else None),
                prepacked_pair_kr=_pp_pair_kr_f32,
            )
            if _nat is not None:
              if not skip_all_dropout and not prepacked_hk_consumed:
                hk.maybe_next_rng_key()
              return _nat[0], (_nat[1] if not skip_all_dropout else safe_key_in)
        _fb_sk = safe_subkey_in
        if _fb_sk is None and _pp_extra_fb is not None:
          _fb_sk = prng.SafeKey(_pp_extra_fb)
        extra_evoformer_output, next_sk = _run_tpu_layer_stack(
            c.extra_msa_stack_num_block,
            extra_evoformer_fn,
            (extra_evoformer_input, _fb_sk),
            gc,
            seq_len=int(pair_activations.shape[0]),
            use_rng=not skip_all_dropout and not prepacked_hk_consumed,
            stack_kind='extra_msa',
        )

        return extra_evoformer_output['pair'], next_sk

      pair_activations, safe_key = run_extra_msa(pair_activations, safe_key, safe_subkey)
      # Get the size of the MSA before potentially adding templates, so we
      # can crop out the templates later.
      num_msa_sequences = msa_activations.shape[0]
      evoformer_input = {
          'msa': msa_activations,
          'pair': pair_activations,
      }
      evoformer_masks = {'msa': batch['msa_mask'].astype(dtype), 'pair': mask_2d, 'pair_seq': batch['seq_mask']}
      if c.template.enabled:
        static_tmpl_1d = _static_embed_lookup(batch, 'static_tmpl_1d')
        static_tmpl_mask = _static_embed_lookup(batch, 'static_tmpl_mask')
        if static_tmpl_1d is not None and static_tmpl_mask is not None:
          num_tmpl = batch['template_aatype'].shape[0]
          num_res = pair_activations.shape[0]
          if (
              static_tmpl_1d.shape != (num_tmpl, num_res, c.msa_channel)
              or static_tmpl_1d.dtype != dtype
              or static_tmpl_mask.shape != (num_tmpl, num_res)
              or static_tmpl_mask.dtype != dtype
          ):
            raise ValueError(
                f'static_tmpl_1d/mask mismatch: expected '
                f'({num_tmpl}, {num_res}, {c.msa_channel})/({num_tmpl}, {num_res}) {dtype}, '
                f'got {static_tmpl_1d.shape} {static_tmpl_1d.dtype} / '
                f'{static_tmpl_mask.shape} {static_tmpl_mask.dtype}'
            )
          template_features, template_masks = static_tmpl_1d, static_tmpl_mask
        elif (static_tmpl_1d is None) != (static_tmpl_mask is None):
          raise ValueError(
              'static_tmpl_1d and static_tmpl_mask must both be provided or both be None'
          )
        else:
          template_features, template_masks = (
              template_embedding_1d(batch=batch, num_channel=c.msa_channel, global_config=gc))

        evoformer_input['msa'] = jnp.concatenate([evoformer_input['msa'], template_features], axis=0)
        evoformer_masks['msa'] = jnp.concatenate([evoformer_masks['msa'], template_masks], axis=0)

      if bool(gc.get('fast_kernels', True)) and accel.fast_kernels_enabled():
        if accel.opm_fast_enabled() or tpu.can_use_pallas_opm_epilogue(
            gc, evoformer_input['msa'], evoformer_masks['msa'],
            c.evoformer.outer_product_mean.num_outer_channel, pair_activations.shape[-1]):
          static_opm_inv_norm = _static_embed_lookup(batch, 'static_opm_inv_norm')
          if static_opm_inv_norm is not None:
            num_res = pair_activations.shape[0]
            if (
                static_opm_inv_norm.shape != (num_res, num_res, 1)
                or static_opm_inv_norm.dtype != dtype
            ):
              raise ValueError(
                  f'static_opm_inv_norm must have shape {(num_res, num_res, 1)} and dtype {dtype}, '
                  f'got shape {static_opm_inv_norm.shape} and dtype {static_opm_inv_norm.dtype}'
              )
            evoformer_masks['opm_inv_norm'] = static_opm_inv_norm
          else:
            mm_f = evoformer_masks['msa'].astype(jnp.float32)
            opm_norm = jnp.einsum('si,sj->ij', mm_f, mm_f)[..., None]
            evoformer_masks['opm_inv_norm'] = (jnp.float32(1.0) / (jnp.float32(1e-3) + opm_norm)).astype(dtype)
        
      evoformer_iteration = modules.EvoformerIteration(
          c.evoformer, gc, is_extra_msa=False, name='evoformer_iteration')
    
      def evoformer_fn(x):
        act, safe_key = x
        safe_key, safe_subkey = prng.safe_split(safe_key, skip=skip_all_dropout)
        evoformer_output = evoformer_iteration(
            activations=act,
            masks=evoformer_masks,
            use_dropout=batch["use_dropout"],
            safe_key=safe_subkey,
            kv_perm=tri_attn_kv_perm)
        return (evoformer_output, safe_key)

      if prepacked_dropouts is not None and not skip_all_dropout:
        safe_subkey = None
        if safe_key is not None:
          _, safe_subkey = prng.safe_split(safe_key, skip=False)
      else:
        safe_key, safe_subkey = prng.safe_split(safe_key, skip=skip_all_dropout)

      def run_evoformer(evoformer_input):
        metal_main_res = modules._maybe_run_metal_evo_trunk(
            evoformer_input,
            evoformer_masks,
            safe_subkey,
            num_blocks=c.evoformer_num_block,
            evo_config=c.evoformer,
            global_config=gc,
            use_dropout=batch["use_dropout"],
            skip_all_dropout=skip_all_dropout,
            bf16_slab=None if hk.running_init() else batch.get('metal_trunk_bf16'),
            f32_slab=None if hk.running_init() else batch.get('metal_trunk_f32'),
            pair_only=False,
            opm_first=bool(c.evoformer.outer_product_mean.first),
        )
        if metal_main_res is not None:
          return metal_main_res[0]
        if not hk.running_init() and bool(gc.get('bfloat16', False)):
          if cuda_engine.native_trunk_enabled():
            _nat = cuda_engine.api.try_run_native_evoformer_stack(
                evoformer_input['msa'], evoformer_input['pair'],
                batch['seq_mask'], evoformer_masks['msa'],
                evoformer_config=c.evoformer, global_config=gc,
                num_blocks=int(c.evoformer_num_block),
                safe_subkey=safe_subkey, use_dropout=batch['use_dropout'],
                skip_all_dropout=skip_all_dropout,
                prepacked_slab=batch.get('_tc2_trunk_slab'),
                prepacked_keep_msa=(prepacked_dropouts.keep_main_msa_u8 if prepacked_dropouts is not None else None),
                prepacked_keep_pair=(prepacked_dropouts.keep_main_pair_u8 if prepacked_dropouts is not None else None),
                prepacked_msa_kr=_pp_msa_kr_f32,
                prepacked_pair_kr=_pp_pair_kr_f32,
            )
            if _nat is not None:
              if not skip_all_dropout and not prepacked_hk_consumed:
                hk.maybe_next_rng_key()
              return {'msa': _nat[0], 'pair': _nat[1]}
        _fb_main_sk = safe_subkey
        if _fb_main_sk is None and prepacked_dropouts is not None and not skip_all_dropout and _pp_extra_fb is not None:
          _carry = cuda_engine.extra_stack_carry(_pp_extra_fb, int(c.extra_msa_stack_num_block), opm_first=bool(c.evoformer.outer_product_mean.first))
          _, _fb_main_raw = jax.random.split(_carry, 2)
          _fb_main_sk = prng.SafeKey(_fb_main_raw)
        evoformer_output, _ = _run_evoformer_layer_stack(
            c.evoformer_num_block,
            evoformer_fn,
            (evoformer_input, _fb_main_sk),
            gc,
            use_rng=(not skip_all_dropout and not prepacked_hk_consumed),
        )
        return evoformer_output

      evoformer_output = run_evoformer(evoformer_input)

      msa_activations = evoformer_output['msa']
      pair_activations = evoformer_output['pair']
      
      single_activations = common_modules.Linear(
          c.seq_channel, name='single_activations')(msa_activations[0])
    output.update({
        'single':
            single_activations,
        'pair':
            pair_activations,
        # Crop away template rows such that they are not used in MaskedMsaHead.
        'msa':
            msa_activations[:num_msa_sequences, :, :],
        'msa_first_row':
            msa_activations[0],
    })

    # Convert back to float32 if we're not saving memory (optionally keeping pair in BF16).
    if not gc.bfloat16_output:
      keep_pair_bf16 = utils.bf16_pair_output_enabled(gc)
      for k, v in output.items():
        if v.dtype == jnp.bfloat16 and not (keep_pair_bf16 and k == 'pair'):
          output[k] = v.astype(jnp.float32)

    return output


class TemplateEmbedding(hk.Module):
  """Embed a set of templates."""

  def __init__(self, config, global_config, name='template_embedding'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, query_embedding, template_batch, padding_mask_2d,
               multichain_mask_2d, use_dropout, safe_key=None, kv_perm=None,
               precomputed_pair_0_7=None, seq_mask=None, native_tmpl_slab=None,
               prepacked_keep_tmpl=None, prepacked_pair_kr=None,
               prepacked_hk_consumed=False):
    """Generate an embedding for a set of templates.

    Args:
      query_embedding: [num_res, num_res, num_channel] a query tensor that will
        be used to attend over the templates to remove the num_templates
        dimension.
      template_batch: A dictionary containing:
        `template_aatype`: [num_templates, num_res] aatype for each template.
        `template_all_atom_positions`: [num_templates, num_res, 37, 3] atom
          positions for all templates.
        `template_all_atom_mask`: [num_templates, num_res, 37] mask for each
          template.
      padding_mask_2d: [num_res, num_res] Pair mask for attention operations.
      multichain_mask_2d: [num_res, num_res] Mask indicating which residue pairs
        are intra-chain, used to mask out residue distance based features
        between chains.
      safe_key: random key generator.

    Returns:
      An embedding of size [num_res, num_res, num_channels]
    """
    c = self.config
    skip_all_dropout = (
        prng.should_skip_dropout(None, self.global_config, use_dropout)
        and not hk.running_init()
    )
    if safe_key is None and prepacked_keep_tmpl is None:
      safe_key = None if skip_all_dropout else prng.SafeKey(hk.next_rng_key())

    num_templates = template_batch['template_aatype'].shape[0]
    num_res, _, query_num_channels = query_embedding.shape

    use_precomputed = precomputed_pair_0_7 is not None and not hk.running_init()
    if use_precomputed:
      expected_shape = (num_templates, num_res, num_res, c.num_channels)
      if (
          precomputed_pair_0_7.shape != expected_shape
          or precomputed_pair_0_7.dtype != query_embedding.dtype
      ):
        raise ValueError(
            f'precomputed_pair_0_7 must have shape {expected_shape} and dtype '
            f'{query_embedding.dtype}, got shape {precomputed_pair_0_7.shape} '
            f'and dtype {precomputed_pair_0_7.dtype}'
        )
      scan_pair_0_7 = precomputed_pair_0_7
    else:
      scan_pair_0_7 = None

    # Embed each template separately.
    template_embedder = SingleTemplateEmbedding(self.config, self.global_config)
    if (not hk.running_init()
        and seq_mask is not None
        and native_tmpl_slab is not None
        and bool(self.global_config.get('bfloat16', False))):
      if cuda_engine.native_trunk_enabled() and cuda_engine.native_aux_enabled():
        if use_precomputed:
          q_proj = template_embedder(
              query_embedding, template_batch, padding_mask_2d, multichain_mask_2d,
              use_dropout, None, precomputed_pair_0_7=scan_pair_0_7[0],
              return_acts_only='q_proj')
          acts_in = scan_pair_0_7 + q_proj[None]
        elif num_templates == 1:
          tb0 = jax.tree_util.tree_map(lambda x: x[0], template_batch)
          acts_in = template_embedder(
              query_embedding, tb0, padding_mask_2d, multichain_mask_2d,
              use_dropout, None, return_acts_only=True)[None]
        else:
          def _build_one(_, tb_i):
            return None, template_embedder(
                query_embedding, tb_i, padding_mask_2d, multichain_mask_2d,
                use_dropout, None, return_acts_only=True)
          _, acts_in = jax.lax.scan(_build_one, None, template_batch)
        _nat_tmpl = cuda_engine.api.try_run_native_template_stack(
            acts_in, seq_mask, padding_mask_2d,
            template_config=c, global_config=self.global_config,
            safe_key=safe_key, use_dropout=use_dropout,
            skip_all_dropout=skip_all_dropout,
            prepacked_slab=native_tmpl_slab,
            prepacked_keep_tmpl=prepacked_keep_tmpl,
            prepacked_pair_kr=prepacked_pair_kr,
        )
        if _nat_tmpl is not None:
          if not skip_all_dropout and not prepacked_hk_consumed:
            for _ in range(int(num_templates)):
              hk.maybe_next_rng_key()
          return _nat_tmpl

    def partial_template_embedder(template_batch, unsafe_key, pair_0_7):
      safe_key = None if unsafe_key is None else prng.SafeKey(unsafe_key)
      return template_embedder(query_embedding,
                               template_batch,
                               padding_mask_2d,
                               multichain_mask_2d,
                               use_dropout,
                               safe_key,
                               kv_perm=kv_perm,
                               precomputed_pair_0_7=pair_0_7,
                               prepacked_hk_consumed=prepacked_hk_consumed)

    safe_key, unsafe_key = prng.safe_split(safe_key, skip=skip_all_dropout)
    if skip_all_dropout or unsafe_key is None:
      unsafe_keys = None
    else:
      unsafe_keys = jax.random.split(unsafe_key._key, num_templates)

    def scan_fn(carry, x):
      return carry + partial_template_embedder(*x), None

    scan_init = jnp.zeros((num_res, num_res, c.num_channels), dtype=query_embedding.dtype)
    summed_template_embeddings, _ = hk.scan(
        scan_fn, scan_init, (template_batch, unsafe_keys, scan_pair_0_7))

    embedding = summed_template_embeddings / num_templates
    embedding = jax.nn.relu(embedding)
    embedding = common_modules.Linear(
        query_num_channels,
        initializer='relu',
        name='output_linear')(embedding)

    return embedding


class SingleTemplateEmbedding(hk.Module):
  """Embed a single template."""

  def __init__(self, config, global_config, name='single_template_embedding'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, query_embedding, template_batch,               
               padding_mask_2d, multichain_mask_2d, use_dropout, safe_key,
               kv_perm=None, precomputed_pair_0_7=None, return_acts_only=False,
               prepacked_hk_consumed=False):
    """Build the single template embedding graph.

    Args:
      query_embedding: (num_res, num_res, num_channels) - embedding of the
        query sequence/msa.
      template_aatype: [num_res] aatype for each template.
      template_all_atom_positions: [num_res, 37, 3] atom positions for all
        templates.
      template_all_atom_mask: [num_res, 37] mask for each template.
      padding_mask_2d: Padding mask (Note: this doesn't care if a template
        exists, unlike the template_pseudo_beta_mask).
      multichain_mask_2d: A mask indicating intra-chain residue pairs, used
        to mask out between chain distances/features when templates are for
        single chains.
      safe_key: Random key generator.

    Returns:
      A template embedding (num_res, num_res, num_channels).
    """
    gc = self.global_config
    c = self.config
    assert padding_mask_2d.dtype == query_embedding.dtype
    dtype = query_embedding.dtype
    num_channels = self.config.num_channels
    
    def construct_input(query_embedding, template_batch, multichain_mask_2d):
      to_concat = _template_pair_static_features_0_7(
          template_batch, multichain_mask_2d, c, gc, dtype)
      query_embedding = common_modules.LayerNorm(
          axis=[-1],
          create_scale=True,
          create_offset=True,
          name='query_embedding_norm')(query_embedding)
      # Allow the template embedder to see the query embedding.  Note this
      # contains the position relative feature, so this is how the network knows
      # which residues are next to each other.
      to_concat.append((query_embedding, 1))

      act = 0

      for i, (x, n_input_dims) in enumerate(to_concat):
        act += common_modules.Linear(
            num_channels,
            num_input_dims=n_input_dims,
            initializer='relu',
            name=f'template_pair_embedding_{i}')(x)
      return act

    if precomputed_pair_0_7 is not None and not hk.running_init():
      expected_shape = (query_embedding.shape[0], query_embedding.shape[1], num_channels)
      if precomputed_pair_0_7.shape != expected_shape or precomputed_pair_0_7.dtype != dtype:
        raise ValueError(
            f'precomputed_pair_0_7 must have shape {expected_shape} and dtype {dtype}, '
            f'got shape {precomputed_pair_0_7.shape} and dtype {precomputed_pair_0_7.dtype}'
        )
      query_embedding = common_modules.LayerNorm(
          axis=[-1],
          create_scale=True,
          create_offset=True,
          name='query_embedding_norm')(query_embedding)
      q_proj = common_modules.Linear(
          num_channels,
          num_input_dims=1,
          initializer='relu',
          name='template_pair_embedding_8')(query_embedding)
      if return_acts_only == 'q_proj':
        return q_proj
      act = precomputed_pair_0_7 + q_proj
    else:
      act = construct_input(query_embedding, template_batch, multichain_mask_2d)
    if return_acts_only:
      return act

    skip_all_dropout = (
        prng.should_skip_dropout(None, gc, use_dropout)
        and not hk.running_init()
    )

    if (
        not hk.running_init()
        and metal_engine.metal_native_available()
        and accel.fast_kernels_enabled()
    ):
      use_native_tmpl, tmpl_dr = metal_engine.template.can_use_native_template_stack(
          c.template_pair_stack, gc, act, kv_perm=kv_perm
      )
      if use_native_tmpl and metal_engine.backend.is_eligible(
          'template_stack', num_blocks=int(c.template_pair_stack.num_block),
          dtype=act.dtype, c_dim=int(act.shape[-1]), model_family='multimer',
      ):
        # Preserve exact Haiku RNG consumption of _LayerStack.__call__ and exact
        # SafeKey splits (modules_multimer.py:889-904, 949; raw slots 1..4).
        # Note: MUST run before instantiating TemplateEmbeddingIteration so
        # name_scope('template_embedding_iteration') is not suffixed with '_1'.
        with hk.experimental.name_scope('output_layer_norm'):
          out_ln_s = hk.get_parameter(
              'scale', (num_channels,), jnp.float32,
              init=hk.initializers.Constant(1.0))
          out_ln_o = hk.get_parameter(
              'offset', (num_channels,), jnp.float32,
              init=hk.initializers.Constant(0.0))
        bf16_slab, f32_slab = metal_engine.template.pack_template_stack_weights_from_haiku(
            c.template_pair_stack,
            out_ln_scale=out_ln_s,
            out_ln_offset=out_ln_o,
        )
        safe_key, safe_subkey = prng.safe_split(safe_key, skip=skip_all_dropout)
        if skip_all_dropout:
          rng_keys = jnp.zeros(
              (int(c.template_pair_stack.num_block),
               metal_engine.template.RNG_SPLIT_COUNT, 2),
              dtype=jnp.uint32,
          )
          eff_use_dropout = False
        else:
          hk.maybe_next_rng_key()
          root_key = safe_subkey.get() if safe_subkey is not None else None
          rng_keys, _carry_u32 = metal_engine.template.pack_template_rng_keys(
              root_key,
              num_blocks=int(c.template_pair_stack.num_block),
              use_dropout=use_dropout,
          )
          eff_use_dropout = use_dropout
        act = metal_engine.backend.template_stack(
            act,
            padding_mask_2d,
            bf16_slab,
            f32_slab,
            rng_keys,
            eff_use_dropout,
            num_blocks=int(c.template_pair_stack.num_block),
            dropout_rate=tmpl_dr,
            eps=1e-5,
            apply_output_ln=True,
            consume_once=True,
        )
        return act

    template_iteration = TemplateEmbeddingIteration(
        c.template_pair_stack, gc, name='template_embedding_iteration')

    def template_iteration_fn(x):
      act, safe_key = x

      safe_key, safe_subkey = prng.safe_split(safe_key, skip=skip_all_dropout)
      act = template_iteration(
          act=act,
          pair_mask=padding_mask_2d,
          use_dropout=use_dropout,
          safe_key=safe_subkey,
          kv_perm=kv_perm)
      return (act, safe_key)

    safe_key, safe_subkey = prng.safe_split(safe_key, skip=skip_all_dropout)
    act, safe_key = _run_tpu_layer_stack(
        c.template_pair_stack.num_block,
        template_iteration_fn,
        (act, safe_subkey),
        gc,
        seq_len=int(act.shape[0]),
        use_rng=not skip_all_dropout and not prepacked_hk_consumed,
        stack_kind='template',
    )

    act = common_modules.LayerNorm(
        axis=[-1],
        create_scale=True,
        create_offset=True,
        name='output_layer_norm')(
            act)
    return act

class TemplateEmbeddingIteration(hk.Module):
  """Single Iteration of Template Embedding."""

  def __init__(self, config, global_config,
               name='template_embedding_iteration'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, act, pair_mask, use_dropout, safe_key=None, kv_perm=None):
    """Build a single iteration of the template embedder.

    Args:
      act: [num_res, num_res, num_channel] Input pairwise activations.
      pair_mask: [num_res, num_res] padding mask.
      safe_key: Safe pseudo-random generator key.

    Returns:
      [num_res, num_res, num_channel] tensor of activations.
    """
    c = self.config
    gc = self.global_config

    skip_all_dropout = (
        prng.should_skip_dropout(None, gc, use_dropout)
        and not hk.running_init()
    )
    if safe_key is None:
      safe_key = None if skip_all_dropout else prng.SafeKey(hk.next_rng_key())

    dropout_wrapper_fn = functools.partial(
        modules.dropout_wrapper,
        use_dropout=use_dropout,
        global_config=gc)

    safe_key, *sub_keys = prng.safe_split(safe_key, 20, skip=skip_all_dropout)
    sub_keys = iter(sub_keys)

    use_pair_seams = False
    use_res_ln = False
    if (
        not hk.running_init()
        and bool(gc.get('fast_kernels', True))
        and accel.fast_kernels_enabled()
        and act.ndim == 3
        and act.dtype == jnp.bfloat16
        and not bool(gc.get('use_cueq', False))
        and metal_engine.metal_native_available()
    ):
      use_pair_seams = metal_engine.post.drop_res_add_ln_enabled()
      use_res_ln = skip_all_dropout and metal_engine.kernels.evo_post_op_enabled()

    if use_pair_seams:
      from types import SimpleNamespace

      def _skip_for(cfg):
        return prng.should_skip_dropout(getattr(cfg, 'dropout_rate', 0.0), gc, use_dropout)

      def _run_tm(tm_name, tm_cfg, pending, sk):
        tm_spec = SimpleNamespace(config=tm_cfg, global_config=gc, name=tm_name)
        out = metal_engine.post.metal_tri_mul_seam(
            tm_spec, act, pair_mask, pending, sk, use_dropout, skip_drop=_skip_for(tm_cfg))
        if out is not None:
          return out
        flushed = metal_engine.post.materialize_pair_seam(act, pending)
        mod = modules.TriangleMultiplication(tm_cfg, gc, name=tm_name)
        return flushed, metal_engine.post.make_drop_seam(
            mod(flushed, pair_mask), None, False, sk,
            getattr(tm_cfg, 'dropout_rate', 0.0), use_dropout,
            skip_drop=_skip_for(tm_cfg),
            orientation=str(tm_cfg.orientation),
            shared_dropout=bool(tm_cfg.shared_dropout))

      def _run_ta(ta_name, ta_cfg, cur_act, pending, sk):
        ta_spec = SimpleNamespace(config=ta_cfg, global_config=gc, name=ta_name)
        return metal_engine.metal_tri_attn_seam(
            ta_spec, cur_act, pair_mask, pending, sk, use_dropout,
            skip_drop=_skip_for(ta_cfg), kv_perm=kv_perm)

      pending = None
      act, pending = _run_tm(
          'triangle_multiplication_outgoing', c.triangle_multiplication_outgoing,
          pending, next(sub_keys))
      act, pending = _run_tm(
          'triangle_multiplication_incoming', c.triangle_multiplication_incoming,
          pending, next(sub_keys))
      act, pending = _run_ta(
          'triangle_attention_starting_node', c.triangle_attention_starting_node,
          act, pending, next(sub_keys))
      act, pending = _run_ta(
          'triangle_attention_ending_node', c.triangle_attention_ending_node,
          act, pending, next(sub_keys))
      pt_key = next(sub_keys)
      if _skip_for(c.pair_transition):
        pt_spec = SimpleNamespace(config=c.pair_transition, global_config=gc, name='pair_transition')
        return metal_engine.metal_pair_transition_seam(pt_spec, act, pair_mask, pending)
      act = metal_engine.post.materialize_pair_seam(act, pending)
      pt_mod = modules.Transition(c.pair_transition, gc, name='pair_transition')
      return dropout_wrapper_fn(pt_mod, act, pair_mask, safe_key=pt_key)

    if use_res_ln:
      next(sub_keys)
      act, pending_delta = modules.TriangleMultiplication(
          c.triangle_multiplication_outgoing, gc,
          name='triangle_multiplication_outgoing')(
              act, pair_mask, pre_delta=None, return_updated_act=True)
      next(sub_keys)
      act, pending_delta = modules.TriangleMultiplication(
          c.triangle_multiplication_incoming, gc,
          name='triangle_multiplication_incoming')(
              act, pair_mask, pre_delta=pending_delta, return_updated_act=True)
      next(sub_keys)
      act, pending_delta = modules.TriangleAttention(
          c.triangle_attention_starting_node, gc,
          name='triangle_attention_starting_node')(
              act, pair_mask, pre_delta=pending_delta, return_updated_act=True)
      next(sub_keys)
      act, pending_delta = modules.TriangleAttention(
          c.triangle_attention_ending_node, gc,
          name='triangle_attention_ending_node')(
              act, pair_mask, pre_delta=pending_delta, return_updated_act=True)
      next(sub_keys)
      if metal_engine.post.pair_trans_addres_enabled():
        from types import SimpleNamespace
        pt_spec = SimpleNamespace(config=c.pair_transition, global_config=gc, name='pair_transition')
        return metal_engine.metal_pair_transition_seam(
            pt_spec, act, pair_mask, metal_engine.post.make_res_seam(pending_delta))
      pt_mod = modules.Transition(c.pair_transition, gc, name='pair_transition')
      act, pt_delta = pt_mod(
          act, pair_mask, pre_delta=pending_delta, return_updated_act=True)
      act = act + pt_delta
      return act

    act = dropout_wrapper_fn(
        modules.TriangleMultiplication(c.triangle_multiplication_outgoing, gc,
                                       name='triangle_multiplication_outgoing'),
        act,
        pair_mask,
        safe_key=next(sub_keys))

    act = dropout_wrapper_fn(
        modules.TriangleMultiplication(c.triangle_multiplication_incoming, gc,
                                       name='triangle_multiplication_incoming'),
        act,
        pair_mask,
        safe_key=next(sub_keys))

    act = dropout_wrapper_fn(
        modules.TriangleAttention(c.triangle_attention_starting_node, gc,
                                  name='triangle_attention_starting_node'),
        act,
        pair_mask,
        safe_key=next(sub_keys),
        kv_perm=kv_perm)

    act = dropout_wrapper_fn(
        modules.TriangleAttention(c.triangle_attention_ending_node, gc,
                                  name='triangle_attention_ending_node'),
        act,
        pair_mask,
        safe_key=next(sub_keys),
        kv_perm=kv_perm)

    act = dropout_wrapper_fn(
        modules.Transition(c.pair_transition, gc,
                           name='pair_transition'),
        act,
        pair_mask,
        safe_key=next(sub_keys))

    return act


def template_embedding_1d(batch, num_channel, global_config):
  """Embed templates into an (num_res, num_templates, num_channels) embedding.

  Args:
    batch: A batch containing:
      template_aatype, (num_templates, num_res) aatype for the templates.
      template_all_atom_positions, (num_templates, num_residues, 37, 3) atom
        positions for the templates.
      template_all_atom_mask, (num_templates, num_residues, 37) atom mask for
        each template.
    num_channel: The number of channels in the output.

  Returns:
    An embedding of shape (num_templates, num_res, num_channels) and a mask of
    shape (num_templates, num_res).
  """

  # Embed the templates aatypes.
  aatype_one_hot = jax.nn.one_hot(batch['template_aatype'], 22, axis=-1)

  num_templates = batch['template_aatype'].shape[0]
  all_chi_angles = []
  all_chi_masks = []
  for i in range(num_templates):
    atom_pos = geometry.Vec3Array.from_array(
        batch['template_all_atom_positions'][i, :, :, :])
    template_chi_angles, template_chi_mask = all_atom_multimer.compute_chi_angles(
        atom_pos,
        batch['template_all_atom_mask'][i, :, :],
        batch['template_aatype'][i, :])
    all_chi_angles.append(template_chi_angles)
    all_chi_masks.append(template_chi_mask)
  chi_angles = jnp.stack(all_chi_angles, axis=0)
  chi_mask = jnp.stack(all_chi_masks, axis=0)

  template_features = jnp.concatenate([
      aatype_one_hot,
      jnp.sin(chi_angles) * chi_mask,
      jnp.cos(chi_angles) * chi_mask,
      chi_mask], axis=-1)

  template_mask = chi_mask[:, :, 0]

  if global_config.bfloat16:
    template_features = template_features.astype(jnp.bfloat16)
    template_mask = template_mask.astype(jnp.bfloat16)

  template_activations = common_modules.Linear(
      num_channel,
      initializer='relu',
      name='template_single_embedding')(
          template_features)
  template_activations = jax.nn.relu(template_activations)
  template_activations = common_modules.Linear(
      num_channel,
      initializer='relu',
      name='template_projection')(
          template_activations)
  return template_activations, template_mask


class _StaticSingleTemplatePrecomputer(hk.Module):
  """Compute only template_pair_embedding_0..7 for one template."""

  def __init__(self, config, global_config, name='single_template_embedding'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, template_batch, multichain_mask_2d, dtype):
    return _compute_template_pair_static_0_7(
        template_batch, multichain_mask_2d, self.config, self.global_config, dtype)


class _StaticTemplatePrecomputer(hk.Module):
  """Scan _StaticSingleTemplatePrecomputer over num_templates."""

  def __init__(self, config, global_config, name='template_embedding'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, template_batch, multichain_mask_2d, dtype):
    single = _StaticSingleTemplatePrecomputer(
        self.config, self.global_config, name='single_template_embedding')

    def scan_fn(carry, tmpl_b):
      return carry, single(tmpl_b, multichain_mask_2d, dtype)

    _, stacked = hk.scan(scan_fn, (), template_batch)
    return stacked


class _StaticEvoformerPrecomputer(EmbeddingsAndEvoformer):
  """Compute static EmbeddingsAndEvoformer tensors matching exact Haiku paths."""

  def __init__(self, config, global_config, *, include_opm_inv_norm=False, name='evoformer'):
    super().__init__(config, global_config, name=name)
    self.include_opm_inv_norm = bool(include_opm_inv_norm)

  def __call__(self, batch):
    c = self.config
    gc = self.global_config
    dtype = jnp.bfloat16 if gc.bfloat16 else jnp.float32
    out = {}
    with utils.bfloat16_context():
      if c.max_relative_idx:
        out['static_relpos'] = self._relative_encoding(batch)
      if c.template.enabled:
        tmpl_batch = {
            'template_aatype': batch['template_aatype'],
            'template_all_atom_positions': batch['template_all_atom_positions'],
            'template_all_atom_mask': batch['template_all_atom_mask'],
        }
        if 'template_dgram' in batch:
          tmpl_batch['template_dgram'] = batch['template_dgram']
        multichain_mask = batch['asym_id'][:, None] == batch['asym_id'][None, :]
        multichain_mask = jnp.where(batch['mask_template_interchain'], multichain_mask, True)
        out['static_tmpl_pair_0_7'] = _StaticTemplatePrecomputer(
            c.template, gc, name='template_embedding')(tmpl_batch, multichain_mask, dtype)
        tmpl_1d, tmpl_mask = template_embedding_1d(
            batch=batch, num_channel=c.msa_channel, global_config=gc)
        out['static_tmpl_1d'] = tmpl_1d
        out['static_tmpl_mask'] = tmpl_mask
      else:
        tmpl_mask = None
      if self.include_opm_inv_norm:
        msa_mask = batch['msa_mask'].astype(dtype)
        if tmpl_mask is not None:
          msa_mask = jnp.concatenate([msa_mask, tmpl_mask], axis=0)
        mm_f = msa_mask.astype(jnp.float32)
        opm_norm = jnp.einsum('si,sj->ij', mm_f, mm_f)[..., None]
        out['static_opm_inv_norm'] = (
            jnp.float32(1.0) / (jnp.float32(1e-3) + opm_norm)
        ).astype(dtype)
    return out


def build_static_embed_precomputer(
    evo_config,
    global_config,
    *,
    include_opm_inv_norm: bool = False,
):
  """Return a pure JAX ``jit``-able ``fn(static_params, static_batch) -> dict``.

  ``static_params`` must be extracted via :func:`extract_static_embed_params`.
  The returned tensors preserve exact op order and BF16/FP32 rounding of
  :class:`EmbeddingsAndEvoformer`.
  """
  def _apply(batch):
    return _StaticEvoformerPrecomputer(
        evo_config,
        global_config,
        include_opm_inv_norm=include_opm_inv_norm,
        name='evoformer',
    )(batch)

  return jax.jit(hk.without_apply_rng(hk.transform(_apply)).apply)
