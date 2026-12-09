# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
# Governed by the Ariax Bio Source-Available License 1.0 (see LICENSE).
"""Regression tests for monomer_chain_break_indices across padding."""
import functools
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bindcraft import af2
from bindcraft.loss import DesignLoss, plddt_loss
from bindcraft.protein import Protein, ResidueFlags


@pytest.mark.parametrize('model_name', ['model_1_ptm', 'model_1_multimer_v3'])
@pytest.mark.parametrize('multiple_chains', [False, True])
@pytest.mark.parametrize('target_padding', [0, 8])
def test_forward_and_gradient_real_input_indices_preserve_chain_gaps_and_metadata(
        monkeypatch, model_name, multiple_chains, target_padding):
    captures = []

    def capture(indices, mask):
        captures.append((np.asarray(indices).copy(), np.asarray(mask).astype(bool)))

    def runner(config, **kwargs):
        def apply(params, key, inputs):
            jax.debug.callback(capture, inputs['residue_index'], inputs['seq_mask'])
            length = inputs['aatype'].shape[0]
            logits = inputs['target_feat'][:, :1] * jnp.linspace(-2, 2, 50)
            return {'structure_module': {'final_atom_positions': jnp.zeros((length, 37, 3)),
                                         'final_atom_mask': jnp.ones((length, 37))},
                    'predicted_lddt': {'logits': logits}}
        return SimpleNamespace(config=config, apply=apply)

    monkeypatch.setattr(af2.af_model, 'RunModel', runner)
    monkeypatch.setattr(af2.af_data, 'get_model_haiku_params', lambda **kwargs: {})
    model = af2.AlphaFoldDesignModel(model_name, data_dir='fixture-only', num_recycle=0, dropout=False,
                                     length_bucket_size=4, target_pad_length=target_padding,
                                     attention_backend='chunked', subbatch_size=None)
    binder = Protein.empty(5, jax.random.PRNGKey(1)).replace(residue_index=jnp.asarray([3, 4, 9, 10, 11]))
    target = Protein.empty(4, jax.random.PRNGKey(2)).replace(
        residue_index=jnp.asarray([101, 102, 109, 110]),
        flags=jnp.full((4,), int(ResidueFlags.SEQUENCE), dtype=jnp.uint8))
    complex_ = {'binder': binder, **({'target_complex': target} if multiple_chains else {})}
    states = {'complex': complex_}
    source_indices = {name: np.asarray(protein.residue_index).copy() for name, protein in complex_.items()}
    losses = {'plddt_probe': DesignLoss(functools.partial(plddt_loss, prediction_state='complex', chain='binder'),
                                 1., frozenset({'complex'}))}
    kwargs = dict(model=model_name, softmax_weight=1., one_hot_weight=0., temperature=1., logit_scale=2.)
    forward = model.predict(states, **kwargs)
    jax.block_until_ready(forward['complex'].metrics)
    jax.effects_barrier()
    forward_indices, forward_mask = captures.pop()
    assert captures == []
    predictions, gradients, loss = model.sequence_gradients(states, losses, **kwargs)
    jax.block_until_ready((gradients, loss))
    jax.effects_barrier()
    gradient_indices, gradient_mask = captures.pop()
    assert captures == []
    if model_name == 'model_1_ptm' and multiple_chains:
        expected = [0, 1, 6, 7, 8, 58, 59, 66, 67]
    else:
        expected = list(source_indices['binder']) + (list(source_indices['target_complex']) if multiple_chains else [])
    np.testing.assert_array_equal(forward_indices[forward_mask], expected)
    np.testing.assert_array_equal(gradient_indices[gradient_mask], expected)
    assert len(forward_indices) % 4 == 0
    assert (gradient_mask == 0).sum() >= 3  # binder padded 5 -> 8
    for name, indices in source_indices.items():
        np.testing.assert_array_equal(complex_[name].residue_index, indices)
        np.testing.assert_array_equal(predictions['complex'].protein_complex[name].residue_index, indices)
        np.testing.assert_array_equal(forward['complex'].protein_complex[name].residue_index, indices)


def test_padding_does_not_move_later_chain_breaks_with_three_chains():
    indices = jnp.asarray([10, 15, 16, 17, 80, 87, 88, 89, 100, 103, 104, 105])
    mask = jnp.asarray([1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0])
    result = jax.jit(lambda x, m: af2.monomer_chain_break_indices((4, 4, 4), x, m))(indices, mask)
    np.testing.assert_array_equal(np.asarray(result)[np.asarray(mask).astype(bool)], [0, 5, 55, 62, 112, 115])
