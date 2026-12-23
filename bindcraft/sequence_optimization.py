# Portions Copyright (c) 2026 Martin Pacesa, University of Zurich, and the BindCraft2 contributors (see LICENSES/BindCraft2-SAL.txt).
# Modifications and additions Copyright (c) 2026 Ariax Bio, LLC (see LICENSE).
# SPDX-License-Identifier: LicenseRef-BindCraft2-SAL AND LicenseRef-AriaxBio-SAL-1.0
from collections import OrderedDict
import os
import threading
from typing import Callable, Protocol, runtime_checkable
import jax
import jax.numpy as jnp
import optax
from jax import Array
from bindcraft.loss import pairwise_atom_distances, pseudo_beta_coordinates
from bindcraft.prediction import residue_chain_ids, update_shared_sequences, concatenate_chain_arrays, collect_shared_chains, split_residue_arrays_by_chain
from bindcraft.protein import StructurePrediction, StructurePredictions, Protein, ResidueFlags, ProteinStates, has_residue_flag, is_binder_chain, real_residue_mask

_sum_state_gradients: Callable[[Array], Array] = lambda state_gradients: jnp.sum(state_gradients, axis=0)

@runtime_checkable
class SequenceOptimizer(Protocol):
    def update_sequence(self, protein_states: ProteinStates, accumulated_gradients: dict[str, list[Array]]) -> ProteinStates:
        ...

    def sequence_parameters(self) -> tuple[Array, Array, Array, Array]:
        ...

@runtime_checkable
class SequenceMutationSampler(Protocol):
    best_protein_states: ProteinStates | None

    def propose_sequence_mutation(self, protein_states: ProteinStates) -> ProteinStates:
        ...

    def select_best_sequence(self, design_loss: Array, predictions: StructurePredictions) -> ProteinStates:
        ...

def combine_sequence_gradients(accumulated_gradients: dict[str, list[Array]], combine_state_gradients: Callable[[Array], Array]=_sum_state_gradients) -> dict[str, Array]:
    return {name: combine_state_gradients(jnp.stack(state_gradients)) for name, state_gradients in accumulated_gradients.items()}

OMITTED_AMINO_ACID_LOGIT = -10000.0

def omitted_amino_acid_mask(sequence: Array) -> Array:
    return sequence <= OMITTED_AMINO_ACID_LOGIT / 2

def straight_through_one_hot(probabilities: Array) -> Array:
    one_hot_sequence = jax.nn.one_hot(jnp.argmax(probabilities, axis=-1), probabilities.shape[-1])
    return jax.lax.stop_gradient(one_hot_sequence - probabilities) + probabilities

def sequence_features_from_logits(logits: Array, softmax_weight: Array, one_hot_weight: Array, temperature: Array, logit_scale: Array, amino_acid_bias: Array | None=None) -> Array:
    #a composition bias belongs to the distribution the stage samples, not to the features AlphaFold reads: below
    #softmax_weight the linear path hands its logits to target_feat verbatim, where a one-hot is expected and an
    #offset of a few tenths is hundreds of times the 0.01 the logits start at, so the bias rides the softmax alone.
    #it is added after the scaling rather than before it, so one propensity is one log-odds shift at every stage:
    #inside, logit_scale 2.0 would square it and the anneal temperature would raise it to the hundredth power.
    scaled_logits = logits * logit_scale / temperature
    sequence_probabilities = jax.nn.softmax(scaled_logits if amino_acid_bias is None else scaled_logits + amino_acid_bias)
    blended_logits = jnp.where(omitted_amino_acid_mask(logits), 0.0, logits)
    sequence_features = softmax_weight * sequence_probabilities + (1 - softmax_weight) * blended_logits
    return one_hot_weight * straight_through_one_hot(sequence_probabilities) + (1 - one_hot_weight) * sequence_features

def normalize_sequence_gradient(sequence_gradient: Array) -> Array:
    designed_residue_count = (jnp.square(sequence_gradient).sum(-1, keepdims=True) > 0).sum(-2, keepdims=True)
    return sequence_gradient * jnp.sqrt(designed_residue_count) / (jnp.linalg.norm(sequence_gradient) + 1e-07)

def _linear_sequence_schedule(start_weight: float, end_weight: float, iteration: int, iterations: int) -> Array:
    return jnp.asarray(start_weight + (end_weight - start_weight) * ((iteration + 1) / iterations))

def _quadratic_temperature_schedule(start_temperature: float, end_temperature: float, iteration: int, iterations: int) -> Array:
    return jnp.asarray(end_temperature + (start_temperature - end_temperature) * (1 - (iteration + 1) / iterations) ** 2)

_FALSE_VALUES = frozenset({'0', 'false', 'f', 'no', 'n', 'off'})


def finite_grad_guard_enabled() -> bool:
    return os.environ.get('BC2_FINITE_GRAD_GUARD', '1').strip().lower() not in _FALSE_VALUES


def _apply_masked_sequence_update(
    gradient_transform: optax.GradientTransformation,
    combine_state_gradients: Callable[[Array], Array],
    designed_chain_names: tuple[str, ...],
    chain_lengths: tuple[int, ...],
    dtype_map: dict[str, object],
    active_multi_chain_binders: tuple[tuple[str, ...], ...],
    sequence_logits: dict[str, Array],
    fallback_sequences: dict[str, Array] | None,
    stacked_gradients: dict[str, Array],
    design_masks: dict[str, Array],
    optimizer_state,
    softmax_weight: Array,
    temperature: Array,
    guard_enabled: bool,
):
    chain_gradients = {name: combine_state_gradients(grad_stack) for name, grad_stack in stacked_gradients.items()}
    for binder_chain_names in active_multi_chain_binders:
        shared_grad = combine_state_gradients(jnp.stack([chain_gradients[c] for c in binder_chain_names]))
        for c in binder_chain_names:
            chain_gradients[c] = shared_grad
    masked_chain_gradients = {
        name: jnp.where(design_masks[name][:, None], chain_gradients[name].astype(jnp.float32), 0.0)
        for name in designed_chain_names
    }
    combined_masked_gradient = jnp.concatenate([masked_chain_gradients[name] for name in designed_chain_names], axis=0)
    if guard_enabled:
        grad_finite = jnp.all(jnp.isfinite(combined_masked_gradient))
        safe_combined_gradient = jnp.where(
            grad_finite, combined_masked_gradient, jnp.zeros_like(combined_masked_gradient)
        )
    else:
        grad_finite = None
        safe_combined_gradient = combined_masked_gradient
    normalized_gradient = normalize_sequence_gradient(safe_combined_gradient)
    normalized_gradient = normalized_gradient * (1.0 - softmax_weight + softmax_weight * temperature)
    scaled_chain_gradients = {
        name: chain_arrays['flat']
        for name, chain_arrays in split_residue_arrays_by_chain(designed_chain_names, chain_lengths, flat=normalized_gradient).items()
    }
    updates, candidate_optimizer_state = gradient_transform.update(scaled_chain_gradients, optimizer_state, sequence_logits)
    candidate_sequences = {
        name: jnp.where(
            omitted_amino_acid_mask(sequence_logits[name]),
            OMITTED_AMINO_ACID_LOGIT,
            sequence_logits[name] + updates[name],
        ).astype(dtype_map[name])
        for name in designed_chain_names
    }
    if not guard_enabled:
        return candidate_sequences, candidate_optimizer_state, None
    seq_finite_checks = [jnp.all(jnp.isfinite(candidate_sequences[name])) for name in designed_chain_names]
    opt_finite_checks = [
        jnp.all(jnp.isfinite(leaf))
        for leaf in jax.tree_util.tree_leaves(candidate_optimizer_state)
        if hasattr(leaf, 'dtype') and jnp.issubdtype(leaf.dtype, jnp.inexact)
    ]
    update_finite = jnp.all(jnp.stack(seq_finite_checks + opt_finite_checks))
    step_valid = grad_finite & update_finite
    updated_sequences = {
        name: jnp.where(
            step_valid,
            candidate_sequences[name],
            fallback_sequences[name] if fallback_sequences is not None else sequence_logits[name].astype(dtype_map[name]),
        )
        for name in designed_chain_names
    }
    new_optimizer_state = jax.tree_util.tree_map(
        lambda new_leaf, old_leaf: jnp.where(step_valid, new_leaf, old_leaf),
        candidate_optimizer_state,
        optimizer_state,
    )
    return updated_sequences, new_optimizer_state, step_valid


_MODULE_COMPILED_UPDATE_FNS: OrderedDict[tuple, Callable] = OrderedDict()
_MODULE_COMPILED_UPDATE_LOCK = threading.Lock()
_MAX_MODULE_UPDATE_CACHE = 64


def _guarded_optimizer_step(
    sequence_logits: dict[str, Array],
    stacked_gradients: dict[str, Array],
    design_masks: dict[str, Array],
    optimizer_state,
    softmax_weight: Array,
    temperature: Array,
    *,
    gradient_transform: optax.GradientTransformation,
    combine_state_gradients: Callable[[Array], Array],
    designed_chain_names: tuple[str, ...],
    chain_lengths: tuple[int, ...],
    dtype_map: dict[str, object],
    active_multi_chain_binders: tuple[tuple[str, ...], ...],
    fallback_sequences: dict[str, Array] | None=None,
):
    return _apply_masked_sequence_update(
        gradient_transform,
        combine_state_gradients,
        designed_chain_names,
        chain_lengths,
        dtype_map,
        active_multi_chain_binders,
        sequence_logits,
        fallback_sequences,
        stacked_gradients,
        design_masks,
        optimizer_state,
        softmax_weight,
        temperature,
        True,
    )


class GradientSequenceOptimizer(SequenceOptimizer):
    def __init__(self, iterations: int, sequence_optimizer: optax.GradientTransformation | None=None, learning_rate: float=0.1, logit_scale: float=2.0, multi_chain_binders: tuple[tuple[str, ...], ...]=(), combine_state_gradients: Callable[[Array], Array]=_sum_state_gradients):
        self.iterations = iterations
        self._default_sgd_lr: float | None = float(learning_rate) if (sequence_optimizer is None and isinstance(learning_rate, (int, float))) else None
        self.gradient_transform = sequence_optimizer if sequence_optimizer is not None else optax.sgd(learning_rate)
        self.logit_scale = jnp.asarray(logit_scale)
        self.optimizer_state = None
        self.sequence_update_count = 0
        self.last_update_valid: Array | None = None
        self.multi_chain_binders = multi_chain_binders
        self.combine_state_gradients = combine_state_gradients
        self.designed_chain_cache: dict[tuple[str, ...], tuple[str, ...]] = {}
        self._compiled_update_fns: dict[tuple, Callable] = {}

    def _sequence_parameters_at_step(self, sequence_update_count: int) -> tuple[Array, Array, Array]:
        raise NotImplementedError

    def sequence_parameters(self) -> tuple[Array, Array, Array, Array]:
        softmax_weight, one_hot_weight, temperature = self._sequence_parameters_at_step(self.sequence_update_count)
        return softmax_weight, one_hot_weight, temperature, self.logit_scale

    def _get_compiled_update_fn(self, designed_chain_names: tuple[str, ...], chain_lengths: tuple[int, ...], seq_dtypes: tuple, active_multi_chain_binders: tuple[tuple[str, ...], ...], *, _guard_enabled: bool | None=None) -> Callable:
        guard_enabled = finite_grad_guard_enabled() if _guard_enabled is None else _guard_enabled
        use_shared_cache = self._default_sgd_lr is not None and self.combine_state_gradients is _sum_state_gradients
        key = (designed_chain_names, chain_lengths, seq_dtypes, active_multi_chain_binders, guard_enabled)
        if use_shared_cache:
            shared_key = ('sgd', self._default_sgd_lr, key)
            with _MODULE_COMPILED_UPDATE_LOCK:
                fn = _MODULE_COMPILED_UPDATE_FNS.get(shared_key)
                if fn is not None:
                    _MODULE_COMPILED_UPDATE_FNS.move_to_end(shared_key)
                    return fn
        else:
            fn = self._compiled_update_fns.get(key)
            if fn is not None:
                return fn

        gradient_transform = self.gradient_transform
        combine_state_gradients = self.combine_state_gradients
        dtype_map = dict(zip(designed_chain_names, seq_dtypes))

        @jax.jit
        def _jit_step(sequence_logits, stacked_gradients, design_masks, optimizer_state, softmax_weight, temperature):
            fallback_sequences = (
                {name: sequence_logits[name].astype(dtype_map[name]) for name in designed_chain_names}
                if guard_enabled
                else None
            )
            updated_sequences, new_optimizer_state, step_valid = _apply_masked_sequence_update(
                gradient_transform,
                combine_state_gradients,
                designed_chain_names,
                chain_lengths,
                dtype_map,
                active_multi_chain_binders,
                sequence_logits,
                fallback_sequences,
                stacked_gradients,
                design_masks,
                optimizer_state,
                softmax_weight,
                temperature,
                guard_enabled,
            )
            if guard_enabled:
                return updated_sequences, new_optimizer_state, step_valid
            return updated_sequences, new_optimizer_state

        if use_shared_cache:
            with _MODULE_COMPILED_UPDATE_LOCK:
                existing = _MODULE_COMPILED_UPDATE_FNS.get(shared_key)
                if existing is not None:
                    _MODULE_COMPILED_UPDATE_FNS.move_to_end(shared_key)
                    return existing
                _MODULE_COMPILED_UPDATE_FNS[shared_key] = _jit_step
                while len(_MODULE_COMPILED_UPDATE_FNS) > _MAX_MODULE_UPDATE_CACHE:
                    _MODULE_COMPILED_UPDATE_FNS.popitem(last=False)
        else:
            self._compiled_update_fns[key] = _jit_step
        return _jit_step

    def update_sequence(self, protein_states: ProteinStates, accumulated_gradients: dict[str, list[Array]]) -> ProteinStates:
        chain_names, shared_chains = collect_shared_chains(protein_states)
        designed_chain_names = self.designed_chain_cache.get(chain_names)
        if designed_chain_names is None:
            designed_chain_names = tuple(name for name in chain_names if bool(has_residue_flag(shared_chains[name].flags, ResidueFlags.DESIGN).any()))
            self.designed_chain_cache[chain_names] = designed_chain_names
        if not designed_chain_names:
            self.last_update_valid = None
            self.sequence_update_count += 1
            return protein_states
        sequence_logits = {name: shared_chains[name].sequence.astype(jnp.float32) for name in designed_chain_names}
        if self.optimizer_state is None:
            self.optimizer_state = self.gradient_transform.init(sequence_logits)
        softmax_weight, _, temperature = self._sequence_parameters_at_step(self.sequence_update_count)
        needed_grad_names = set(designed_chain_names)
        for binder_chain_names in self.multi_chain_binders:
            needed_grad_names.update(binder_chain_names)
        stacked_gradients = {
            name: jnp.stack(accumulated_gradients[name])
            for name in sorted(needed_grad_names)
            if name in accumulated_gradients
        }
        design_masks = {name: has_residue_flag(shared_chains[name].flags, ResidueFlags.DESIGN) for name in designed_chain_names}
        chain_lengths = tuple(len(shared_chains[name]) for name in designed_chain_names)
        seq_dtypes = tuple(shared_chains[name].sequence.dtype for name in designed_chain_names)
        from bindcraft.af import accel
        guard_enabled = finite_grad_guard_enabled()
        if accel.fast_kernels_enabled():
            step_fn = self._get_compiled_update_fn(designed_chain_names, chain_lengths, seq_dtypes, self.multi_chain_binders, _guard_enabled=guard_enabled)
            step_out = step_fn(
                sequence_logits, stacked_gradients, design_masks, self.optimizer_state, softmax_weight, temperature
            )
            if guard_enabled:
                updated_sequences, self.optimizer_state, step_valid = step_out
            else:
                updated_sequences, self.optimizer_state = step_out
                step_valid = None
        else:
            dtype_map = dict(zip(designed_chain_names, seq_dtypes))
            fallback_sequences = {name: shared_chains[name].sequence for name in designed_chain_names} if guard_enabled else None
            updated_sequences, self.optimizer_state, step_valid = _apply_masked_sequence_update(
                self.gradient_transform,
                self.combine_state_gradients,
                designed_chain_names,
                chain_lengths,
                dtype_map,
                self.multi_chain_binders,
                sequence_logits,
                fallback_sequences,
                stacked_gradients,
                design_masks,
                self.optimizer_state,
                softmax_weight,
                temperature,
                guard_enabled,
            )
        self.last_update_valid = step_valid
        self.sequence_update_count += 1
        updated_chains = {name: shared_chains[name].replace(sequence=updated_sequences[name]) for name in designed_chain_names}
        return update_shared_sequences(protein_states, updated_chains)

class LogitSequenceOptimizer(GradientSequenceOptimizer):
    def __init__(self, iterations: int, start_softmax_weight: float=0.0, end_softmax_weight: float=1.0, **kwargs):
        super().__init__(iterations=iterations, **kwargs)
        self.start_softmax_weight, self.end_softmax_weight = start_softmax_weight, end_softmax_weight

    def _sequence_parameters_at_step(self, sequence_update_count: int) -> tuple[Array, Array, Array]:
        iteration = min(sequence_update_count, self.iterations - 1)
        return _linear_sequence_schedule(self.start_softmax_weight, self.end_softmax_weight, iteration, self.iterations), jnp.asarray(0.0), jnp.asarray(1.0)

class SequenceAnnealingOptimizer(GradientSequenceOptimizer):
    def __init__(self, iterations: int, start_temperature: float=1.0, end_temperature: float=0.01, **kwargs):
        super().__init__(iterations=iterations, **kwargs)
        self.start_temperature, self.end_temperature = start_temperature, end_temperature

    def _sequence_parameters_at_step(self, sequence_update_count: int) -> tuple[Array, Array, Array]:
        iteration = min(sequence_update_count, self.iterations - 1)
        return jnp.asarray(1.0), jnp.asarray(0.0), _quadratic_temperature_schedule(self.start_temperature, self.end_temperature, iteration, self.iterations)

class OneHotSequenceOptimizer(GradientSequenceOptimizer):
    def __init__(self, iterations: int, temperature: float=0.01, **kwargs):
        super().__init__(iterations=iterations, **kwargs)
        self.temperature = temperature

    def _sequence_parameters_at_step(self, sequence_update_count: int) -> tuple[Array, Array, Array]:
        return jnp.asarray(1.0), jnp.asarray(1.0), jnp.asarray(self.temperature)

def split_chain_confidence(prediction: StructurePrediction, key: str) -> dict[str, Array]:
    chain_names = tuple(sorted(prediction.protein_complex))
    chain_lengths = tuple(len(prediction.protein_complex[name]) for name in chain_names)
    chain_confidence_arrays = split_residue_arrays_by_chain(chain_names, chain_lengths, metric=prediction.metrics[key])
    return {name: chain_arrays['metric'] for name, chain_arrays in chain_confidence_arrays.items()}

INTERFACE_CUTOFF = 8.0

def pseudo_beta_interface_mask(protein_complex: dict[str, Protein], cutoff: float=INTERFACE_CUTOFF) -> Array:
    binder_chains = tuple(name for name in sorted(protein_complex) if is_binder_chain(name))
    target_chains = tuple(name for name in sorted(protein_complex) if not is_binder_chain(name))
    target_coordinates, target_mask = (jnp.concatenate(atom_arrays) for atom_arrays in zip(*(pseudo_beta_coordinates(protein_complex[name]) for name in target_chains)))
    facing_target = {name: ((pairwise_atom_distances(pseudo_beta_coordinates(protein_complex[name])[0], target_coordinates) < cutoff) * target_mask[None, :]).any(-1) & real_residue_mask(protein_complex[name].flags) for name in binder_chains}
    return jnp.concatenate([facing_target.get(name, jnp.zeros(len(protein_complex[name]), dtype=bool)) for name in sorted(protein_complex)])

_INTERFACE_WEIGHTS_FNS: OrderedDict[tuple, Callable] = OrderedDict()
_INTERFACE_WEIGHTS_LOCK = threading.Lock()
_SEMIGREEDY_PROPOSE_FNS: OrderedDict[tuple, Callable] = OrderedDict()
_SEMIGREEDY_PROPOSE_LOCK = threading.Lock()
_MAX_SAMPLER_CACHE = 64


def interface_confidence_weights(prediction: StructurePrediction, cutoff: float=INTERFACE_CUTOFF) -> dict[str, Array] | None:
    protein_complex = prediction.protein_complex
    binder_chains = tuple(name for name in protein_complex if is_binder_chain(name))
    if 'iptm_per_residue' not in prediction.metrics or not binder_chains or len(binder_chains) == len(protein_complex):
        return None
    from bindcraft.af import accel
    chain_names = tuple(sorted(protein_complex))
    chain_lengths = tuple(len(protein_complex[name]) for name in chain_names)
    if accel.fast_kernels_enabled():
        iptm_per_res = prediction.metrics['iptm_per_residue']
        chain_fields = tuple(
            (protein_complex[n].sequence, protein_complex[n].atoms, protein_complex[n].atom_mask, protein_complex[n].flags, protein_complex[n].residue_index)
            for n in chain_names
        )
        if not any(isinstance(v, jax.core.Tracer) for v in jax.tree_util.tree_leaves((chain_fields, iptm_per_res))):
            cache_key = (chain_names, chain_lengths, float(cutoff))
            with _INTERFACE_WEIGHTS_LOCK:
                fn = _INTERFACE_WEIGHTS_FNS.get(cache_key)
                if fn is not None:
                    _INTERFACE_WEIGHTS_FNS.move_to_end(cache_key)
            if fn is None:
                cut_val = float(cutoff)

                @jax.jit
                def _compute_iface_weights(fields_tuple, iptm_res):
                    comp = {n: Protein(*f) for n, f in zip(chain_names, fields_tuple)}
                    imask = pseudo_beta_interface_mask(comp, cut_val)
                    iconf = jnp.where(imask, 1.0 - iptm_res, 0.0)
                    imean = iconf.sum() / jnp.maximum(imask.sum(), 1.0)
                    w = jnp.where(imask & (imean > 0), iconf / jnp.maximum(imean, 1e-08), 1.0)
                    return {n: arrs['weights'] for n, arrs in split_residue_arrays_by_chain(chain_names, chain_lengths, weights=w).items()}

                with _INTERFACE_WEIGHTS_LOCK:
                    existing = _INTERFACE_WEIGHTS_FNS.get(cache_key)
                    if existing is not None:
                        _INTERFACE_WEIGHTS_FNS.move_to_end(cache_key)
                        fn = existing
                    else:
                        _INTERFACE_WEIGHTS_FNS[cache_key] = _compute_iface_weights
                        while len(_INTERFACE_WEIGHTS_FNS) > _MAX_SAMPLER_CACHE:
                            _INTERFACE_WEIGHTS_FNS.popitem(last=False)
                        fn = _compute_iface_weights
            return fn(chain_fields, iptm_per_res)
    interface_mask = pseudo_beta_interface_mask(protein_complex, cutoff)
    interface_confidence = jnp.where(interface_mask, 1.0 - prediction.metrics['iptm_per_residue'], 0.0)
    interface_mean = interface_confidence.sum() / jnp.maximum(interface_mask.sum(), 1.0)
    weights = jnp.where(interface_mask & (interface_mean > 0), interface_confidence / jnp.maximum(interface_mean, 1e-08), 1.0)
    return {name: chain_arrays['weights'] for name, chain_arrays in split_residue_arrays_by_chain(chain_names, chain_lengths, weights=weights).items()}

class SemigreedySequenceSampler(SequenceMutationSampler):
    def __init__(self, key: Array | None=None, multi_chain_binders: tuple[tuple[str, ...], ...]=(), mutation_weighting: str='plddt'):
        self.key = jax.random.PRNGKey(0) if key is None else key
        self.best_protein_states: ProteinStates | None = None
        self.best_design_loss: Array | None = None
        self.chain_plddt: dict[str, Array] = {}
        self.chain_interface_weights: dict[str, Array] = {}
        self.omitted_amino_acid_masks: dict[str, Array] = {}
        self.multi_chain_binders = multi_chain_binders
        self.mutation_weighting = mutation_weighting
        self._single_designed_chain_cache: tuple[tuple, tuple[str, int] | None, tuple] | None = None

    def multi_chain_binder_group(self, chain_name: str) -> tuple[str, ...]:
        return next((group for group in self.multi_chain_binders if chain_name in group), (chain_name,))

    def interface_weights(self, chain_names: tuple[str, ...], shared_chains: dict[str, Protein]) -> Array:
        if self.mutation_weighting != 'interface_iptm' or not self.chain_interface_weights:
            return jnp.asarray(1.0)
        weights = {name: self.chain_interface_weights.get(name, jnp.ones(len(shared_chains[name]), dtype=jnp.float32)) for name in chain_names}
        for binder_chain_names in self.multi_chain_binders:
            protomer_weights = jnp.mean(jnp.stack([weights[name] for name in binder_chain_names]), axis=0)
            weights.update({name: protomer_weights if name == binder_chain_names[0] else jnp.ones_like(protomer_weights) for name in binder_chain_names})
        return jnp.concatenate([weights[name] for name in chain_names])

    @staticmethod
    def _get_compiled_single_chain_propose_fn(total_len: int, binder_offset: int, aa_count: int, seq_dtype) -> Callable:
        key = (total_len, binder_offset, aa_count, str(seq_dtype))
        with _SEMIGREEDY_PROPOSE_LOCK:
            fn = _SEMIGREEDY_PROPOSE_FNS.get(key)
            if fn is not None:
                _SEMIGREEDY_PROPOSE_FNS.move_to_end(key)
                return fn

        @jax.jit
        def _propose(rng_key, flags, plddt, iface_w, binder_seq, omitted_mask):
            designed_mask = has_residue_flag(flags, ResidueFlags.DESIGN)
            probs = jnp.where(designed_mask, (1.0 - plddt) * iface_w, 0.0)
            probs = probs / (probs.sum() + 1e-08)
            next_key, res_key, aa_key = jax.random.split(rng_key, 3)
            mut_res_idx = jax.random.choice(res_key, total_len, p=probs)
            chain_mut_idx = mut_res_idx - binder_offset
            cur_aa = jnp.argmax(binder_seq[chain_mut_idx])
            exclude_cur = jax.nn.one_hot(cur_aa, aa_count) * -100000000.0
            mut_probs = jax.nn.softmax(jnp.where(omitted_mask, OMITTED_AMINO_ACID_LOGIT, binder_seq[chain_mut_idx] + exclude_cur))
            mut_aa = jax.random.choice(aa_key, aa_count, p=mut_probs)
            mut_oh = jax.nn.one_hot(mut_aa, aa_count).astype(binder_seq.dtype)
            return next_key, binder_seq.at[chain_mut_idx].set(mut_oh)

        with _SEMIGREEDY_PROPOSE_LOCK:
            existing = _SEMIGREEDY_PROPOSE_FNS.get(key)
            if existing is not None:
                _SEMIGREEDY_PROPOSE_FNS.move_to_end(key)
                return existing
            _SEMIGREEDY_PROPOSE_FNS[key] = _propose
            while len(_SEMIGREEDY_PROPOSE_FNS) > _MAX_SAMPLER_CACHE:
                _SEMIGREEDY_PROPOSE_FNS.popitem(last=False)
        return _propose

    def propose_sequence_mutation(self, protein_states: ProteinStates) -> ProteinStates:
        from bindcraft.af import accel
        chain_names, shared_chains = collect_shared_chains(protein_states)
        chain_lengths = tuple(len(shared_chains[name]) for name in chain_names)
        if accel.fast_kernels_enabled() and not self.multi_chain_binders:
            layout_key = tuple((name, length, id(shared_chains[name].flags)) for name, length in zip(chain_names, chain_lengths))
            if self._single_designed_chain_cache is not None and self._single_designed_chain_cache[0] == layout_key:
                single_info = self._single_designed_chain_cache[1]
            else:
                designed = [
                    (name, sum(chain_lengths[:idx]))
                    for idx, name in enumerate(chain_names)
                    if bool(has_residue_flag(shared_chains[name].flags, ResidueFlags.DESIGN).any())
                ]
                single_info = designed[0] if len(designed) == 1 else None
                # Hold strong references to the keyed flags arrays so id() cannot be recycled while cached.
                self._single_designed_chain_cache = (layout_key, single_info, tuple(shared_chains[n].flags for n in chain_names))
            if single_info is not None:
                binder_name, binder_offset = single_info
                flags = concatenate_chain_arrays(chain_names, shared_chains, 'flags')['flags']
                plddt = jnp.concatenate([self.chain_plddt.get(name, jnp.zeros(len(shared_chains[name]), dtype=jnp.float32)) for name in chain_names])
                iface_w = self.interface_weights(chain_names, shared_chains)
                binder_seq = shared_chains[binder_name].sequence
                omitted_mask = self.omitted_amino_acid_masks.setdefault(binder_name, omitted_amino_acid_mask(binder_seq).any(0))
                propose_fn = self._get_compiled_single_chain_propose_fn(sum(chain_lengths), binder_offset, binder_seq.shape[-1], binder_seq.dtype)
                self.key, updated_seq = propose_fn(self.key, flags, plddt, iface_w, binder_seq, omitted_mask)
                return update_shared_sequences(protein_states, {binder_name: shared_chains[binder_name].replace(sequence=updated_seq)})
        flags = concatenate_chain_arrays(chain_names, shared_chains, 'flags')['flags']
        designed_residue_mask = has_residue_flag(flags, ResidueFlags.DESIGN)
        chain_plddt = {name: self.chain_plddt.get(name, jnp.zeros(len(shared_chains[name]), dtype=jnp.float32)) for name in chain_names}
        #for oligomers and multi-chain binders
        for binder_chain_names in self.multi_chain_binders:
            protomer_plddt = jnp.mean(jnp.stack([chain_plddt[name] for name in binder_chain_names]), axis=0)
            chain_plddt.update({name: protomer_plddt if name == binder_chain_names[0] else jnp.ones_like(protomer_plddt) for name in binder_chain_names})
        plddt = jnp.concatenate([chain_plddt[name] for name in chain_names])
        residue_mutation_probabilities = jnp.where(designed_residue_mask, (1.0 - plddt) * self.interface_weights(chain_names, shared_chains), 0.0)
        residue_mutation_probabilities = residue_mutation_probabilities / (residue_mutation_probabilities.sum() + 1e-08)
        self.key, residue_random_key, amino_acid_random_key = jax.random.split(self.key, 3)
        mutation_residue_index = int(jax.random.choice(residue_random_key, residue_mutation_probabilities.shape[0], p=residue_mutation_probabilities))
        mutation_chain_index = int(residue_chain_ids(chain_lengths)[mutation_residue_index])
        mutation_chain_name = chain_names[mutation_chain_index]
        chain_mutation_index = mutation_residue_index - sum(chain_lengths[:mutation_chain_index])
        sequence = shared_chains[mutation_chain_name].sequence
        amino_acid_count = sequence.shape[-1]
        chain_omitted_amino_acid_mask = self.omitted_amino_acid_masks.setdefault(mutation_chain_name, omitted_amino_acid_mask(sequence).any(0))
        current_amino_acid = jnp.argmax(sequence[chain_mutation_index])
        exclude_current_amino_acid = jax.nn.one_hot(current_amino_acid, amino_acid_count) * -100000000.0
        mutation_probabilities = jax.nn.softmax(jnp.where(chain_omitted_amino_acid_mask, OMITTED_AMINO_ACID_LOGIT, sequence[chain_mutation_index] + exclude_current_amino_acid))
        mutated_amino_acid = jax.random.choice(amino_acid_random_key, amino_acid_count, p=mutation_probabilities)
        mutated_residue_sequence = jax.nn.one_hot(mutated_amino_acid, amino_acid_count).astype(sequence.dtype)
        mutated_chains = {name: shared_chains[name].replace(sequence=shared_chains[name].sequence.at[chain_mutation_index].set(mutated_residue_sequence)) for name in self.multi_chain_binder_group(mutation_chain_name)}
        return update_shared_sequences(protein_states, mutated_chains)

    def select_best_sequence(self, design_loss: Array, predictions: StructurePredictions) -> ProteinStates:
        predicted_chain_confidence: dict[str, list[Array]] = {}
        for prediction in predictions.values():
            for name, plddt in split_chain_confidence(prediction, 'plddt').items():
                predicted_chain_confidence.setdefault(name, []).append(plddt)
        self.chain_plddt.update({chain_name: jnp.mean(jnp.stack(state_confidence), axis=0) for chain_name, state_confidence in predicted_chain_confidence.items()})
        if self.mutation_weighting == 'interface_iptm':
            predicted_interface_weights: dict[str, list[Array]] = {}
            for prediction in predictions.values():
                for name, weights in (interface_confidence_weights(prediction) or {}).items():
                    predicted_interface_weights.setdefault(name, []).append(weights)
            self.chain_interface_weights.update({chain_name: jnp.mean(jnp.stack(state_weights), axis=0) for chain_name, state_weights in predicted_interface_weights.items()})
        if self.best_design_loss is None or design_loss < self.best_design_loss:
            self.best_protein_states = {name: prediction.protein_complex for name, prediction in predictions.items()}
            self.best_design_loss = design_loss
        return self.best_protein_states
