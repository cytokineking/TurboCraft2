# Portions Copyright (c) 2026 Martin Pacesa, University of Zurich, and the BindCraft2 contributors (see LICENSES/BindCraft2-SAL.txt).
# Modifications and additions Copyright (c) 2026 Ariax Bio, LLC (see LICENSE).
# SPDX-License-Identifier: LicenseRef-BindCraft2-SAL AND LicenseRef-AriaxBio-SAL-1.2
import os
import threading
import time
import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
from typing import Callable
from jax import Array
from bindcraft.prediction import ProteinPredictor, CompiledModelCache, residue_chain_ids, concatenate_chain_arrays, split_residue_arrays_by_chain
from bindcraft.model_weights import MPNN_WEIGHT_VARIANTS, mpnn_variant_directory
from bindcraft.af2 import DEFAULT_LENGTH_BUCKET, one_worker_compiles, padded_prediction_complex, padded_prediction_length
from bindcraft.mpnn.modules import ProteinMPNN
from bindcraft.sequence_optimization import OMITTED_AMINO_ACID_LOGIT
from bindcraft.protein import AMINO_ACIDS, ATOM_NAMES, StructurePrediction, StructurePredictions, Protein, ResidueFlags, ProteinStates, has_residue_flag, has_resolved_atom

_PROTEIN_ALPHABET = AMINO_ACIDS + 'X'
_MPNN_ALPHABET = 'ACDEFGHIKLMNPQRSTVWYX'
_TO_MPNN = np.asarray([_PROTEIN_ALPHABET.index(a) for a in _MPNN_ALPHABET])
_FROM_MPNN = np.asarray([_MPNN_ALPHABET.index(a) for a in _PROTEIN_ALPHABET])
_BACKBONE_ATOMS = tuple(ATOM_NAMES.index(name) for name in ('N', 'CA', 'C', 'O'))
TIED_STATE_SEPARATION_ANGSTROMS = 1000.0
CHECKPOINT_PARAMETER_SEPARATOR = '|'

def sequence_to_mpnn_alphabet(sequence_values: Array) -> Array:
    if sequence_values.shape[-1] == 20:
        sequence_values = jnp.pad(sequence_values, [(0, 0)] * (sequence_values.ndim - 1) + [(0, 1)])
    return sequence_values[..., _TO_MPNN]

def sequence_from_mpnn_alphabet(sequence_values: Array) -> Array:
    return sequence_values[..., _FROM_MPNN]

def proteinmpnn_input_features(atoms: Array, resolved_residue_mask: Array, residue_index: Array, chain_indices: Array, fixed_residue_mask: Array, sequence: Array, temperature: Array, key: Array, tied_residue_groups: Array | None=None, redesigned_amino_acid_bias: Array | None=None) -> dict[str, Array]:
    decoding_priorities = jax.random.uniform(key, resolved_residue_mask.shape)
    decoding_priorities = jnp.where(resolved_residue_mask.astype(bool), decoding_priorities, decoding_priorities + 1)
    decoding_priorities = jnp.where(fixed_residue_mask, decoding_priorities - 1, decoding_priorities)
    #the sampler divides the summed logits by temperature, so an unscaled bias arrives as log(w)/temperature and a
    #propensity of 0.3 lands as 0.3**10; scaling by the temperature here leaves exactly the log-odds shift asked for
    redesigned_sequence_bias = 0.0 if redesigned_amino_acid_bias is None else sequence_to_mpnn_alphabet(redesigned_amino_acid_bias) * temperature
    sequence_bias = jnp.where(fixed_residue_mask[:, None], 10000000.0 * sequence_to_mpnn_alphabet(sequence), redesigned_sequence_bias)
    features = {'X': atoms[:, _BACKBONE_ATOMS, :].astype(jnp.float32), 'mask': resolved_residue_mask, 'residue_idx': residue_index, 'chain_idx': chain_indices, 'bias': sequence_bias, 'temperature': temperature}
    if tied_residue_groups is None:
        return {**features, 'decoding_order': decoding_priorities.argsort()}
    decoding_order = tied_residue_groups[decoding_priorities[tied_residue_groups[:, 0]].argsort()]
    decoding_step = jnp.zeros(resolved_residue_mask.shape, dtype=jnp.int32).at[decoding_order].set(jnp.arange(decoding_order.shape[0], dtype=jnp.int32)[:, None])
    return {**features, 'decoding_order': decoding_order, 'ar_mask': (decoding_step[:, None] > decoding_step[None, :]).astype(jnp.float32)}

def tied_chain_residue_groups(
    chain_names: tuple[str, ...],
    chain_lengths: tuple[int, ...],
    chain_groups: tuple[tuple[str, ...], ...],
    chain_true_lengths: tuple[int, ...] | None = None,
) -> tuple[tuple[int, ...], ...]:
    if len(chain_names) != len(chain_lengths):
        raise ValueError(f'chain_names and chain_lengths must match in length ({len(chain_names)} vs {len(chain_lengths)})')
    if chain_true_lengths is not None and len(chain_true_lengths) != len(chain_names):
        raise ValueError(f'chain_true_lengths and chain_names must match in length ({len(chain_true_lengths)} vs {len(chain_names)})')
    chain_offsets, residue_count = {}, 0
    chain_true_length_map: dict[str, int] = {}
    effective_true_lengths = chain_lengths if chain_true_lengths is None else chain_true_lengths
    for name, length, true_length in zip(chain_names, chain_lengths, effective_true_lengths):
        if length < 0 or true_length < 0:
            raise ValueError(f'Chain {name!r} has negative length (padded={length}, true={true_length})')
        if true_length > length:
            raise ValueError(f'Chain {name!r} true length {true_length} exceeds padded length {length}')
        chain_offsets[name], residue_count = residue_count, residue_count + length
        chain_true_length_map[name] = true_length
    chain_name_set = set(chain_names)
    tied_group_list: list[tuple[int, ...]] = []
    for group in chain_groups:
        if not group or not (set(group) <= chain_name_set):
            continue
        if chain_true_lengths is not None:
            group_true_lengths = {name: chain_true_length_map[name] for name in group}
            if len(set(group_true_lengths.values())) > 1:
                raise ValueError(f'Tied MPNN chains {group} have mismatched unpadded lengths: {group_true_lengths}')
        group_span = min(chain_true_length_map[name] for name in group)
        for position in range(group_span):
            rows = tuple(chain_offsets[name] + position for name in group)
            for name, row in zip(group, rows):
                start = chain_offsets[name]
                stop = start + chain_true_length_map[name]
                if not (start <= row < stop):
                    raise AssertionError(f'Tied residue index {row} for chain {name!r} fell outside [{start}, {stop})')
            tied_group_list.append(rows)
    tied_groups = tuple(tied_group_list)
    if not tied_groups:
        return ()
    tied_rows = {row for group in tied_groups for row in group}
    group_width = max((len(group) for group in tied_groups))
    return tuple(sorted(tied_groups + tuple((row,) * group_width for row in range(residue_count) if row not in tied_rows)))

def _pad_tied_mpnn_complex(
    protein_complex: dict[str, Protein],
    bucket_size: int,
    target_pad_length: int,
    chain_groups: tuple[tuple[str, ...], ...] = (),
) -> dict[str, Protein]:
    if not protein_complex:
        return {}
    chain_name_set = set(protein_complex)
    active_groups = tuple(group for group in chain_groups if group and set(group) <= chain_name_set)
    member_to_group: dict[str, tuple[str, ...]] = {}
    for group in active_groups:
        true_lens = {name: len(protein_complex[name]) for name in group}
        if len(set(true_lens.values())) > 1:
            raise ValueError(f'Tied MPNN chains {group} have mismatched unpadded lengths: {true_lens}')
        for name in group:
            if name in member_to_group and member_to_group[name] != group:
                raise ValueError(f'Chain {name!r} belongs to overlapping MPNN tie groups: {member_to_group[name]} and {group}')
            member_to_group[name] = group
    multi_chain_groups = tuple(group for group in active_groups if len(set(group)) > 1)
    if not multi_chain_groups:
        return padded_prediction_complex(protein_complex, bucket_size, target_pad_length)
    group_designed = {
        group: any(bool(has_residue_flag(protein_complex[name].flags, ResidueFlags.DESIGN).any()) for name in group)
        for group in active_groups
    }
    target_lengths: dict[str, int] = {}
    designed_chains: list[str] = []
    untied_non_designed: list[str] = []
    untied_designed: list[str] = []
    for name, protein in protein_complex.items():
        group = member_to_group.get(name)
        is_tied_multi = group is not None and len(set(group)) > 1
        is_designed = group_designed[group] if group is not None else bool(has_residue_flag(protein.flags, ResidueFlags.DESIGN).any())
        if is_designed:
            designed_chains.append(name)
            target_lengths[name] = padded_prediction_length(len(protein), bucket_size) if bucket_size > 1 else len(protein)
            if not is_tied_multi:
                untied_designed.append(name)
        else:
            target_lengths[name] = max(len(protein), target_pad_length) if target_pad_length else len(protein)
            if not is_tied_multi:
                untied_non_designed.append(name)
    if bucket_size > 1 and designed_chains:
        raw_total = sum(target_lengths.values())
        aligned_total = padded_prediction_length(raw_total, bucket_size)
        remainder = aligned_total - raw_total
        if remainder > 0:
            if untied_non_designed:
                target_lengths[sorted(untied_non_designed)[-1]] += remainder
            elif len(untied_designed) == 1:
                target_lengths[untied_designed[0]] += remainder
    for group in active_groups:
        padded_lens = {name: target_lengths[name] for name in group}
        if len(set(padded_lens.values())) > 1:
            raise AssertionError(f'Tied MPNN chains {group} received unequal padded lengths: {padded_lens}')
    return {name: protein.padded_to(target_lengths[name]) for name, protein in protein_complex.items()}

def read_mpnn_checkpoint(path: str) -> tuple[dict[str, dict[str, np.ndarray]], int]:
    with np.load(path, allow_pickle=False) as checkpoint:
        model_parameters: dict[str, dict[str, np.ndarray]] = {}
        for key in checkpoint.files:
            module_name, separator, parameter_name = key.rpartition(CHECKPOINT_PARAMETER_SEPARATOR)
            if separator:
                model_parameters.setdefault(module_name, {})[parameter_name] = checkpoint[key]
        return model_parameters, int(checkpoint['num_edges'])


_TRUE_VALUES = frozenset({'1', 'true', 't', 'yes', 'y', 'on'})
_FALSE_VALUES = frozenset({'0', 'false', 'f', 'no', 'n', 'off'})
ENV_MPNN_SHARED_ENCODER = 'BC2_TPU_MPNN_SHARED_ENCODER'


def mpnn_shared_encoder_enabled(*, env=None) -> bool:
    """Return True when encoder-shared batched FP32 ProteinMPNN is enabled.

    Default-ON on Cloud TPU (opt out with ``BC2_TPU_MPNN_SHARED_ENCODER=0``);
    CUDA also reuses a deterministic, unmodified encoder by default.
    """
    mapping = os.environ if env is None else env
    raw = str(mapping.get(ENV_MPNN_SHARED_ENCODER, '')).strip().lower()
    if raw:
        return raw not in _FALSE_VALUES
    return True


def _prng_supports_key_vmap(key: Array) -> bool:
    """Return False for non-Threefry PRNG impls (e.g. rbg/unsafe_rbg) unsafe under outer key vmap."""
    try:
        if hasattr(jax.dtypes, 'prng_key') and jnp.issubdtype(key.dtype, jax.dtypes.prng_key) and hasattr(jax.random, 'key_impl'):
            impl = jax.random.key_impl(key)
            name = str(getattr(impl, 'name', impl)).lower()
        else:
            name = str(jax.config.jax_default_prng_impl).lower()
    except Exception:
        return False
    return 'rbg' not in name


def compile_logging_enabled() -> bool:
    """Return True when opt-in compile timing instrumentation (BC2_LOG_COMPILES=1) is enabled."""
    return os.environ.get('BC2_LOG_COMPILES', '').strip().lower() in _TRUE_VALUES


def expected_predicted_atoms_dtype(*, is_tpu: bool | None = None):
    """Return the dtype of AF2 predicted atom coordinates for the active backend.

    Matches ``bindcraft/af2.py`` (``jnp.float32`` on TPU, ``jnp.float16`` otherwise).
    """
    from bindcraft._engine import tpu
    on_tpu = tpu.is_tpu_backend() if is_tpu is None else bool(is_tpu)
    return jnp.dtype(jnp.float32 if on_tpu else jnp.float16)


def expected_mpnn_sequence_dtype(*, is_tpu: bool | None = None):
    """Return the dtype of ProteinMPNN redesigned one-hot binder sequences for the active backend.

    On TPU, ProteinMPNN emits ``jnp.bfloat16``; on CUDA/Metal/CPU it emits ``jnp.float16``.
    """
    from bindcraft._engine import tpu
    on_tpu = tpu.is_tpu_backend() if is_tpu is None else bool(is_tpu)
    return jnp.dtype(jnp.bfloat16 if on_tpu else jnp.float16)


def expected_validation_dtypes(
    target_complex: dict[str, Protein] | None = None,
    *,
    unbound: bool = False,
    is_tpu: bool | None = None,
) -> tuple:
    """Return ``(atoms_dtype, sequence_dtype)`` passed to ``validation_model.predict()``.

    - Unbound binder: ``(af2_pred_atoms_dtype, mpnn_binder_seq_dtype)``
      (``(float32, bfloat16)`` on TPU, ``(float16, float16)`` otherwise).
    - Bound complex: promoted dtypes of target template chains concatenated with
      predicted binder atoms and ProteinMPNN binder sequence
      (``(float32, float32)`` on TPU for fp16 targets, ``(float16, float16)`` otherwise).
    """
    pred_atoms = expected_predicted_atoms_dtype(is_tpu=is_tpu)
    mpnn_seq = expected_mpnn_sequence_dtype(is_tpu=is_tpu)
    if unbound or not target_complex:
        return (pred_atoms, mpnn_seq)
    target_atoms = jnp.result_type(*(p.atoms.dtype for p in target_complex.values()))
    target_seq = jnp.result_type(*(p.sequence.dtype for p in target_complex.values()))
    return (jnp.result_type(target_atoms, pred_atoms), jnp.result_type(target_seq, mpnn_seq))


class ProteinMPNNSequenceModel(ProteinPredictor):
    def __init__(self, data_dir: str, model_name: str='v_48_020', temperature: float=0.1, key: Array | None=None, max_cache_size: int=8, variant: str='neutral', omitted_amino_acids: str='', amino_acid_bias: dict[str, float] | None=None, multi_chain_binders: tuple[tuple[str, ...], ...]=(), length_bucket_size: int=DEFAULT_LENGTH_BUCKET, target_pad_length: int=0):
        self.model_name = model_name
        self.variant = variant
        self.length_bucket_size = length_bucket_size
        self.target_pad_length = target_pad_length
        self.multi_chain_binders = multi_chain_binders
        self.temperature = temperature
        self.key = jax.random.PRNGKey(0) if key is None else key
        amino_acid_bias = amino_acid_bias or {}
        self.redesigned_amino_acid_bias = jnp.asarray([OMITTED_AMINO_ACID_LOGIT if amino_acid in omitted_amino_acids else amino_acid_bias.get(amino_acid, 0.0) for amino_acid in AMINO_ACIDS], dtype=jnp.float32)
        path = os.path.join(mpnn_variant_directory(data_dir, variant), f'{model_name}.npz')
        if not os.path.exists(path):
            raise FileNotFoundError(f'MPNN weights not found: {path}')
        checkpoint_parameters, neighbor_count = read_mpnn_checkpoint(path)
        self.model_parameters = jax.tree_util.tree_map(jnp.asarray, checkpoint_parameters)
        self.mpnn_config = {'num_letters': 21, 'node_features': 128, 'edge_features': 128, 'hidden_dim': 128, 'num_encoder_layers': 3, 'num_decoder_layers': 3, 'augment_eps': 0.0, 'k_neighbors': neighbor_count, 'dropout': 0.0}
        def sample_backbone_sequence(inputs: dict[str, Array]):
            return ProteinMPNN(**self.mpnn_config).sample(inputs)
        def encode_backbone(inputs: dict[str, Array]):
            return ProteinMPNN(**self.mpnn_config).encode(inputs)
        def decode_backbone_from_encoded(inputs: dict[str, Array], enc: dict[str, Array]):
            return ProteinMPNN(**self.mpnn_config).decode_from_encoded(inputs, enc)
        self.mpnn_sampler = hk.transform(sample_backbone_sequence)
        self._default_sampler_apply = self.mpnn_sampler.apply
        self.mpnn_encoder = hk.transform(encode_backbone)
        self.mpnn_decoder = hk.transform(decode_backbone_from_encoded)
        self.prediction_compile_cache = CompiledModelCache(max_cache_size)
        self._batch_encoded_cache = CompiledModelCache(max_cache_size)
        self._cache_lock = threading.Lock()
        self._compile_locks: dict[tuple, threading.Lock] = {}
        self._compiled_signatures: dict[tuple, Callable] = {}

    def _finalize_decoded_candidate(
        self,
        mpnn_prediction: dict[str, Array],
        resolved_ca_mask: Array,
        fixed_residue_mask: Array,
        sequence: Array,
        seq_out_dtype,
    ) -> tuple[Array, Array, Array]:
        sampled_amino_acids = sequence_from_mpnn_alphabet(mpnn_prediction['S'])[..., :20].argmax(-1)
        amino_acid_log_probabilities = jax.nn.log_softmax(sequence_from_mpnn_alphabet(mpnn_prediction['logits']), axis=-1)[..., :20]
        redesigned_residue_mask = jnp.logical_not(fixed_residue_mask)
        original_amino_acids = sequence.argmax(-1)
        selected_amino_acids = jnp.where(redesigned_residue_mask, sampled_amino_acids, original_amino_acids)
        residue_negative_log_likelihood = -jnp.take_along_axis(amino_acid_log_probabilities, selected_amino_acids[:, None], axis=-1)[:, 0]
        sequence_negative_log_likelihood = (residue_negative_log_likelihood * resolved_ca_mask).sum() / (resolved_ca_mask.sum() + 1e-08)
        recovered_residue_mask = (selected_amino_acids == original_amino_acids).astype(jnp.float32)
        sequence_recovery = (recovered_residue_mask * resolved_ca_mask).sum() / (resolved_ca_mask.sum() + 1e-08)
        updated_sequence = jax.nn.one_hot(selected_amino_acids, 20).astype(seq_out_dtype)
        return updated_sequence, sequence_negative_log_likelihood, sequence_recovery

    def _can_share_encoder(self) -> bool:
        return (
            self.mpnn_config.get('dropout', 0.0) == 0.0
            and self.mpnn_config.get('augment_eps', 0.0) == 0.0
            and self.mpnn_sampler.apply is getattr(self, '_default_sampler_apply', None)
            and hasattr(ProteinMPNN, 'encode')
            and hasattr(ProteinMPNN, 'decode_from_encoded')
        )

    def _compiled_complex_prediction(self, chain_lengths: tuple[int, ...], tied_residue_groups: tuple=(), *, shared_encoder: bool | None=None) -> Callable:
        use_shared_encoder = (
            mpnn_shared_encoder_enabled() if shared_encoder is None else bool(shared_encoder)
        ) and self._can_share_encoder()
        cache_key = chain_lengths, tied_residue_groups, use_shared_encoder
        with self._cache_lock:
            compiled_sequence_prediction = self.prediction_compile_cache.get(cache_key)
        if compiled_sequence_prediction is None:
            # Materialize static topology arrays on host NumPy so cold-cache tracing
            # inside jax.jit never captures an outer tracer in the cached callable.
            chain_indices_np = np.concatenate([
                np.full((int(cl),), ci, dtype=np.int32)
                for ci, cl in enumerate(chain_lengths)
            ])
            chain_indices_np.setflags(write=False)
            grouped_residues_np = np.asarray(tied_residue_groups, dtype=np.int32) if tied_residue_groups else None
            if grouped_residues_np is not None:
                grouped_residues_np.setflags(write=False)
            seq_out_dtype = expected_mpnn_sequence_dtype()
            if use_shared_encoder:
                def predict_shared_encoder(model_parameters: Array, keys: Array, atoms: Array, atom_mask: Array, residue_index: Array, sequence: Array, fixed_residue_mask: Array, temperature: Array):
                    chain_indices = jnp.asarray(chain_indices_np)
                    grouped_residues = None if grouped_residues_np is None else jnp.asarray(grouped_residues_np)
                    resolved_ca_mask = has_resolved_atom(atom_mask, 'CA').astype(jnp.float32)
                    enc_inputs = proteinmpnn_input_features(atoms, resolved_ca_mask, residue_index, chain_indices, fixed_residue_mask, sequence, temperature, keys[0], grouped_residues, self.redesigned_amino_acid_bias)
                    enc = self.mpnn_encoder.apply(model_parameters, keys[0], enc_inputs)
                    def _decode_one(key: Array):
                        mpnn_inputs = proteinmpnn_input_features(atoms, resolved_ca_mask, residue_index, chain_indices, fixed_residue_mask, sequence, temperature, key, grouped_residues, self.redesigned_amino_acid_bias)
                        mpnn_prediction = self.mpnn_decoder.apply(model_parameters, key, mpnn_inputs, enc)
                        return self._finalize_decoded_candidate(mpnn_prediction, resolved_ca_mask, fixed_residue_mask, sequence, seq_out_dtype)
                    return jax.vmap(_decode_one)(keys)
                compiled_sequence_prediction = jax.jit(predict_shared_encoder)
            else:
                def predict_mpnn_sequence(model_parameters: Array, key: Array, atoms: Array, atom_mask: Array, residue_index: Array, sequence: Array, fixed_residue_mask: Array, temperature: Array):
                    chain_indices = jnp.asarray(chain_indices_np)
                    grouped_residues = None if grouped_residues_np is None else jnp.asarray(grouped_residues_np)
                    resolved_ca_mask = has_resolved_atom(atom_mask, 'CA').astype(jnp.float32)
                    mpnn_inputs = proteinmpnn_input_features(atoms, resolved_ca_mask, residue_index, chain_indices, fixed_residue_mask, sequence, temperature, key, grouped_residues, self.redesigned_amino_acid_bias)
                    mpnn_prediction = self.mpnn_sampler.apply(model_parameters, key, mpnn_inputs)
                    return self._finalize_decoded_candidate(mpnn_prediction, resolved_ca_mask, fixed_residue_mask, sequence, seq_out_dtype)
                compiled_sequence_prediction = jax.jit(jax.vmap(predict_mpnn_sequence, in_axes=(None, 0, None, None, None, None, None, None)))
            with self._cache_lock:
                existing = self.prediction_compile_cache.get(cache_key)
                if existing is not None:
                    compiled_sequence_prediction = existing
                else:
                    self.prediction_compile_cache.set(cache_key, compiled_sequence_prediction)
        return compiled_sequence_prediction

    def _compiled_batch_encoded_fn(self, chain_lengths: tuple[int, ...], tied_residue_groups: tuple=()) -> Callable:
        cache_key = chain_lengths, tied_residue_groups, 'batch_encoded'
        with self._cache_lock:
            compiled_fn = self._batch_encoded_cache.get(cache_key)
        if compiled_fn is None:
            # Materialize static topology arrays on host NumPy so cold-cache tracing
            # inside jax.jit never captures an outer tracer in the cached callable.
            chain_indices_np = np.concatenate([
                np.full((int(cl),), ci, dtype=np.int32)
                for ci, cl in enumerate(chain_lengths)
            ])
            chain_indices_np.setflags(write=False)
            grouped_residues_np = np.asarray(tied_residue_groups, dtype=np.int32) if tied_residue_groups else None
            if grouped_residues_np is not None:
                grouped_residues_np.setflags(write=False)
            seq_out_dtype = expected_mpnn_sequence_dtype()
            def _one_slot(model_parameters: Array, slot_keys: Array, atoms: Array, atom_mask: Array, residue_index: Array, sequence: Array, fixed_residue_mask: Array, temperature: Array):
                chain_indices = jnp.asarray(chain_indices_np)
                grouped_residues = None if grouped_residues_np is None else jnp.asarray(grouped_residues_np)
                resolved_ca_mask = has_resolved_atom(atom_mask, 'CA').astype(jnp.float32)
                enc_inputs = proteinmpnn_input_features(atoms, resolved_ca_mask, residue_index, chain_indices, fixed_residue_mask, sequence, temperature, slot_keys[0], grouped_residues, self.redesigned_amino_acid_bias)
                enc = self.mpnn_encoder.apply(model_parameters, slot_keys[0], enc_inputs)
                def _decode_one(key: Array):
                    mpnn_inputs = proteinmpnn_input_features(atoms, resolved_ca_mask, residue_index, chain_indices, fixed_residue_mask, sequence, temperature, key, grouped_residues, self.redesigned_amino_acid_bias)
                    mpnn_prediction = self.mpnn_decoder.apply(model_parameters, key, mpnn_inputs, enc)
                    return self._finalize_decoded_candidate(mpnn_prediction, resolved_ca_mask, fixed_residue_mask, sequence, seq_out_dtype)
                return jax.vmap(_decode_one)(slot_keys)
            compiled_fn = jax.jit(jax.vmap(_one_slot, in_axes=(None, 0, 0, 0, 0, 0, 0, None)))
            with self._cache_lock:
                existing = self._batch_encoded_cache.get(cache_key)
                if existing is not None:
                    compiled_fn = existing
                else:
                    self._batch_encoded_cache.set(cache_key, compiled_fn)
        return compiled_fn

    def sample_batch_encoded(
        self,
        atoms_batch: Array,
        atom_mask_batch: Array,
        residue_index_batch: Array,
        sequence_batch: Array,
        fixed_residue_mask_batch: Array,
        keys_batch: Array,
        *,
        chain_lengths: tuple[int, ...],
        tied_residue_groups: tuple=(),
        temperature: Array | float | None=None,
    ) -> tuple[Array, Array, Array]:
        """Sample ``K`` candidates across ``B`` compatible slots, encoding each slot once.

        ``keys_batch`` has shape ``(B, K, *key_shape)`` and all residue arrays have
        leading slot dimension ``B``. Falls back cleanly to per-slot execution when
        the active PRNG implementation is unsafe under outer key ``vmap`` (e.g.
        ``rbg`` / ``unsafe_rbg``) or when ``BC2_TPU_MPNN_SHARED_ENCODER=0``.
        """
        # Cast to FP32 before either dispatch branch (matching _predict_complex)
        # so FP16 one-hot sequences never overflow fixed-position bias into Inf/NaN.
        sequence_batch = sequence_batch.astype(jnp.float32)
        eff_temp = jnp.asarray(self.temperature if temperature is None else temperature)
        num_slots = int(atoms_batch.shape[0])
        if num_slots == 0:
            raise ValueError('sample_batch_encoded requires at least 1 slot.')
        if (
            mpnn_shared_encoder_enabled()
            and self._can_share_encoder()
            and (num_slots == 1 or _prng_supports_key_vmap(keys_batch))
        ):
            fn = self._compiled_batch_encoded_fn(chain_lengths, tied_residue_groups)
            return fn(
                self.model_parameters,
                keys_batch,
                atoms_batch,
                atom_mask_batch,
                residue_index_batch,
                sequence_batch,
                fixed_residue_mask_batch,
                eff_temp,
            )
        # Non-Threefry multi-slot or shared-encoder opt-out fallback: run each slot independently.
        single_fn = self._compiled_complex_prediction(chain_lengths, tied_residue_groups, shared_encoder=False)
        slot_outs = [
            single_fn(
                self.model_parameters,
                keys_batch[i],
                atoms_batch[i],
                atom_mask_batch[i],
                residue_index_batch[i],
                sequence_batch[i],
                fixed_residue_mask_batch[i],
                eff_temp,
            )
            for i in range(num_slots)
        ]
        return (
            jnp.stack([o[0] for o in slot_outs], axis=0),
            jnp.stack([o[1] for o in slot_outs], axis=0),
            jnp.stack([o[2] for o in slot_outs], axis=0),
        )

    def _signature_lock(self, compile_sig: tuple) -> threading.Lock:
        with self._cache_lock:
            lock = self._compile_locks.get(compile_sig)
            if lock is None:
                lock = threading.Lock()
                self._compile_locks[compile_sig] = lock
            return lock

    @staticmethod
    def plan_candidate_shapes(
        binder_chain_lengths: tuple[int, ...],
        target_lengths: tuple[tuple[str, int], ...],
        *,
        bucket_size: int = DEFAULT_LENGTH_BUCKET,
        target_pad_length: int = 0,
        tied: bool = False,
        binder_chain_designed: tuple[bool, ...] | None = None,
    ) -> tuple[tuple, int]:
        """Return (shape_key, max_padded_residues) matching _pad_mpnn_complex for BG admission & dedup."""
        bucket = int(bucket_size)
        tpad = int(target_pad_length)
        designed_flags = (
            tuple(bool(flag) for flag in binder_chain_designed)
            if binder_chain_designed is not None and len(binder_chain_designed) == len(binder_chain_lengths)
            else (True,) * len(binder_chain_lengths)
        )
        designed_lens = [int(cl) for cl, is_des in zip(binder_chain_lengths, designed_flags) if is_des]
        held_lens = [int(cl) for cl, is_des in zip(binder_chain_lengths, designed_flags) if not is_des]
        eff_held_total = sum((max(cl, tpad) if tpad else cl) for cl in held_lens)
        if bucket > 1 and len(designed_lens) == 1 and not tied:
            b_len = designed_lens[0]
            shapes = tuple(
                (
                    t_name,
                    padded_prediction_length(b_len + eff_held_total + (max(tl, tpad) if tpad else tl), bucket)
                    - (eff_held_total + (max(tl, tpad) if tpad else tl)),
                    eff_held_total + (max(tl, tpad) if tpad else tl),
                )
                for t_name, tl in target_lengths
            )
            max_res = max((b_pad + non_des for _, b_pad, non_des in shapes), default=padded_prediction_length(b_len + eff_held_total, bucket))
            return shapes, max_res
        padded_b_lens = tuple(
            (padded_prediction_length(int(cl), bucket) if bucket > 1 else int(cl))
            if is_des
            else (max(int(cl), tpad) if tpad else int(cl))
            for cl, is_des in zip(binder_chain_lengths, designed_flags)
        )
        eff_t_lens = tuple((t_name, max(tl, tpad) if tpad else tl) for t_name, tl in target_lengths)
        raw_total = sum(padded_b_lens) * (len(eff_t_lens) if tied else 1) + (
            sum(tl for _, tl in eff_t_lens) if tied else max((tl for _, tl in eff_t_lens), default=0)
        )
        max_res = padded_prediction_length(raw_total, bucket) if bucket > 1 else raw_total
        shape_key = (padded_b_lens, eff_t_lens, tuple(int(cl) for cl in binder_chain_lengths)) if tied else (padded_b_lens, eff_t_lens)
        return shape_key, max_res

    @staticmethod
    def shape_signature(decode_states: ProteinStates, *, bucket_size: int = DEFAULT_LENGTH_BUCKET, target_pad_length: int = 0, tied: bool = False, candidate_count: int = 1, multi_chain_binders: tuple[tuple[str, ...], ...] = ()) -> tuple:
        """Exact ProteinMPNN padded chain-length signature per state, tie mode, and candidate batch count."""
        if tied:
            if not decode_states:
                return ('tied', candidate_count, (), ())
            state_names = tuple(sorted(decode_states))
            shared_chain_names = tuple(sorted(set.intersection(*(set(protein_complex) for protein_complex in decode_states.values()))))
            separated = {
                f'{chain_name}.{state_name}': protein
                for state_name in state_names
                for chain_name, protein in decode_states[state_name].items()
            }
            decode_chain_groups = tuple(
                tuple(f'{chain_name}.{state_name}' for chain_name in chain_group for state_name in state_names)
                for chain_group in (multi_chain_binders or tuple((name,) for name in shared_chain_names))
            )
            padded = _pad_tied_mpnn_complex(separated, bucket_size, target_pad_length, decode_chain_groups)
            chain_lens = tuple(len(padded[name]) for name in sorted(padded))
            tied_true_lens = tuple(
                tuple(len(separated[name]) for name in group)
                for group in decode_chain_groups
                if len(set(group)) > 1 and set(group) <= set(separated)
            )
            return ('tied', candidate_count, chain_lens, tied_true_lens)
        rotation = tuple(decode_states)
        assigned = [rotation[i % len(rotation)] for i in range(candidate_count)]
        per_state = []
        for state_name in sorted(decode_states):
            cnt = assigned.count(state_name)
            if cnt > 0:
                padded = padded_prediction_complex(decode_states[state_name], bucket_size, target_pad_length)
                per_state.append((state_name, cnt, tuple(len(padded[name]) for name in sorted(padded))))
        return ('untied', tuple(per_state))

    def _pad_mpnn_complex(self, protein_complex: dict[str, Protein], chain_groups: tuple[tuple[str, ...], ...]=()) -> dict[str, Protein]:
        effective_groups = chain_groups or self.multi_chain_binders
        padded = _pad_tied_mpnn_complex(protein_complex, self.length_bucket_size, self.target_pad_length, effective_groups)
        if (
            self.length_bucket_size > 1
            and not effective_groups
            and 'binder' in padded
            and not any(bool(has_residue_flag(p.flags, ResidueFlags.DESIGN).any()) for p in protein_complex.values())
        ):
            raw_total = sum(len(p) for p in padded.values())
            aligned_total = padded_prediction_length(raw_total, self.length_bucket_size)
            if aligned_total > raw_total:
                padded = {
                    **padded,
                    'binder': padded['binder'].padded_to(len(padded['binder']) + (aligned_total - raw_total)),
                }
        return padded

    def _build_compile_sig(
        self,
        chain_lengths: tuple[int, ...],
        resolved_tied_groups: tuple,
        candidate_count: int,
        eff_atoms_dtype,
        mask_dtype=None,
        residx_dtype=None,
        atom_slots: int = len(ATOM_NAMES),
    ) -> tuple:
        eff_mask_dt = jnp.dtype(jnp.bool_) if mask_dtype is None else jnp.dtype(mask_dtype)
        eff_residx_dt = jnp.dtype(jnp.int32) if residx_dtype is None else jnp.dtype(residx_dtype)
        key_shape, key_dtype = self.key.shape, self.key.dtype
        temp_spec = jax.eval_shape(jnp.asarray, self.temperature)
        return (
            chain_lengths,
            resolved_tied_groups,
            int(candidate_count),
            jnp.dtype(eff_atoms_dtype),
            eff_mask_dt,
            eff_residx_dt,
            int(atom_slots),
            key_shape,
            key_dtype,
            temp_spec.dtype,
            temp_spec.weak_type,
        )

    def compile_complex_only(self, protein_complex: dict[str, Protein], tied_residue_groups: tuple=(), chain_groups: tuple[tuple[str, ...], ...]=(), candidate_count: int=1, *, atoms_dtype=None, compile_blocking: bool=True) -> bool:
        if candidate_count <= 0 or not protein_complex:
            return True
        chain_names = tuple(sorted(protein_complex))
        true_lengths = tuple(len(protein_complex[name]) for name in chain_names)
        padded_complex = self._pad_mpnn_complex(protein_complex, chain_groups)
        chain_lengths = tuple(len(padded_complex[name]) for name in chain_names)
        resolved_tied_groups = tied_residue_groups or tied_chain_residue_groups(chain_names, chain_lengths, chain_groups or self.multi_chain_binders, chain_true_lengths=true_lengths)
        eff_atoms_dtype = jnp.dtype(atoms_dtype) if atoms_dtype is not None else jnp.result_type(*(padded_complex[name].atoms.dtype for name in chain_names))
        mask_dtype = jnp.result_type(*(padded_complex[name].atom_mask.dtype for name in chain_names))
        residx_dtype = jnp.result_type(*(padded_complex[name].residue_index.dtype for name in chain_names))
        atom_slots = int(padded_complex[chain_names[0]].atoms.shape[1])
        total_residues = sum(chain_lengths)
        key_shape, key_dtype = self.key.shape, self.key.dtype
        temp_spec = jax.eval_shape(jnp.asarray, self.temperature)
        compile_sig = self._build_compile_sig(
            chain_lengths,
            resolved_tied_groups,
            candidate_count,
            eff_atoms_dtype,
            mask_dtype=mask_dtype,
            residx_dtype=residx_dtype,
            atom_slots=atom_slots,
        )
        compiled_sequence_prediction = self._compiled_complex_prediction(chain_lengths, resolved_tied_groups)
        with self._cache_lock:
            if self._compiled_signatures.get(compile_sig) is compiled_sequence_prediction:
                if compile_logging_enabled():
                    print(f'[tc2-compile] mpnn_compile cache_hit=1 model={self.model_name} variant={self.variant} chains={chain_lengths} cands={candidate_count} atoms_dtype={eff_atoms_dtype} seq_out_dtype={expected_mpnn_sequence_dtype()}', flush=True)
                return True
        with self._signature_lock(compile_sig):
            compiled_sequence_prediction = self._compiled_complex_prediction(chain_lengths, resolved_tied_groups)
            with self._cache_lock:
                if self._compiled_signatures.get(compile_sig) is compiled_sequence_prediction:
                    if compile_logging_enabled():
                        print(f'[tc2-compile] mpnn_compile cache_hit=1 model={self.model_name} variant={self.variant} chains={chain_lengths} cands={candidate_count} atoms_dtype={eff_atoms_dtype} seq_out_dtype={expected_mpnn_sequence_dtype()}', flush=True)
                    return True
            with one_worker_compiles(('mpnn', self.model_name, self.variant, compile_sig), blocking=compile_blocking) as compiling:
                if not compiling:
                    if compile_logging_enabled():
                        print(f'[tc2-compile] mpnn_compile skipped_lock_busy=1 chains={chain_lengths} cands={candidate_count} atoms_dtype={eff_atoms_dtype}', flush=True)
                    return False
                t0 = time.perf_counter()
                compiled_sequence_prediction.lower(
                    self.model_parameters,
                    jax.ShapeDtypeStruct((candidate_count, *key_shape), key_dtype),
                    jax.ShapeDtypeStruct((total_residues, atom_slots, 3), eff_atoms_dtype),
                    jax.ShapeDtypeStruct((total_residues, atom_slots), mask_dtype),
                    jax.ShapeDtypeStruct((total_residues,), residx_dtype),
                    jax.ShapeDtypeStruct((total_residues, 20), jnp.float32),
                    jax.ShapeDtypeStruct((total_residues,), jnp.bool_),
                    temp_spec,
                ).compile()
                if compile_logging_enabled():
                    print(f'[tc2-compile] mpnn_compile cache_hit=0 model={self.model_name} variant={self.variant} chains={chain_lengths} cands={candidate_count} atoms_dtype={eff_atoms_dtype} seq_out_dtype={expected_mpnn_sequence_dtype()} elapsed={time.perf_counter() - t0:.3f}s', flush=True)
                with self._cache_lock:
                    live_fns = set(self.prediction_compile_cache.compiled_functions.values())
                    self._compiled_signatures = {k: v for k, v in self._compiled_signatures.items() if v in live_fns}
                    self._compiled_signatures[compile_sig] = compiled_sequence_prediction
                return True

    def compile_candidates(self, protein_states: ProteinStates, model: str | None=None, candidate_count: int=1, *, atoms_dtype=None, compile_blocking: bool=True) -> bool:
        if model not in (None, self.model_name):
            raise ValueError(f'ProteinMPNN loaded {self.model_name!r} and cannot redesign with {model!r}')
        if candidate_count <= 0:
            return True
        eff_atoms_dtype = expected_predicted_atoms_dtype() if atoms_dtype is None else atoms_dtype
        all_ready = True
        for protein_complex in protein_states.values():
            if not self.compile_complex_only(protein_complex, candidate_count=candidate_count, atoms_dtype=eff_atoms_dtype, compile_blocking=compile_blocking):
                all_ready = False
        return all_ready

    def compile_tied_candidates(self, protein_states: ProteinStates, candidate_count: int=1, *, compile_blocking: bool=True) -> bool:
        if candidate_count <= 0 or not protein_states:
            return True
        state_names = tuple(sorted(protein_states))
        shared_chain_names = tuple(sorted(set.intersection(*(set(protein_complex) for protein_complex in protein_states.values()))))
        separated_complex = {
            f'{chain_name}.{state_name}': protein
            for state_name in state_names
            for chain_name, protein in protein_states[state_name].items()
        }
        decode_chain_groups = tuple(
            tuple(f'{chain_name}.{state_name}' for chain_name in chain_group for state_name in state_names)
            for chain_group in (self.multi_chain_binders or tuple((name,) for name in shared_chain_names))
        )
        return self.compile_complex_only(
            separated_complex,
            chain_groups=decode_chain_groups,
            candidate_count=candidate_count,
            atoms_dtype=jnp.float32,
            compile_blocking=compile_blocking,
        )

    def predict(self, protein_states: ProteinStates, model: str | None=None) -> StructurePredictions:
        return self.predict_candidates(protein_states, model)[0]

    def predict_candidates(self, protein_states: ProteinStates, model: str | None=None, candidate_count: int=1) -> list[StructurePredictions]:
        if model not in (None, self.model_name):
            raise ValueError(f'ProteinMPNN loaded {self.model_name!r} and cannot redesign with {model!r}')
        if candidate_count <= 0:
            return []
        decoded = {name: self._predict_complex(protein_complex, candidate_count=candidate_count) for name, protein_complex in protein_states.items()}
        return [{name: candidates[candidate_index] for name, candidates in decoded.items()} for candidate_index in range(candidate_count)]

    def predict_tied_candidates(self, protein_states: ProteinStates, candidate_count: int=1) -> list[StructurePredictions]:
        if candidate_count <= 0:
            return []
        state_names = tuple(sorted(protein_states))
        shared_chain_names = tuple(sorted(set.intersection(*(set(protein_complex) for protein_complex in protein_states.values()))))
        separated_complex = {f'{chain_name}.{state_name}': protein.replace(atoms=protein.atoms.astype(jnp.float32) + jnp.asarray([state_index * TIED_STATE_SEPARATION_ANGSTROMS, 0.0, 0.0], dtype=jnp.float32)) for state_index, state_name in enumerate(state_names) for chain_name, protein in protein_states[state_name].items()}
        decode_chain_groups = tuple(tuple(f'{chain_name}.{state_name}' for chain_name in chain_group for state_name in state_names) for chain_group in (self.multi_chain_binders or tuple((name,) for name in shared_chain_names)))
        decoded = self._predict_complex(separated_complex, chain_groups=decode_chain_groups, candidate_count=candidate_count)
        return [{state_name: StructurePrediction(protein_complex={chain_name: protein.replace(sequence=candidate.protein_complex[f'{chain_name}.{state_name}'].sequence) for chain_name, protein in protein_states[state_name].items()}, metrics=candidate.metrics) for state_name in state_names} for candidate in decoded]

    def _predict_complex(self, protein_complex: dict[str, Protein], tied_residue_groups: tuple=(), chain_groups: tuple[tuple[str, ...], ...]=(), candidate_count: int=1) -> list[StructurePrediction]:
        chain_names = tuple(sorted(protein_complex))
        true_lengths = tuple(len(protein_complex[name]) for name in chain_names)
        padded_complex = self._pad_mpnn_complex(protein_complex, chain_groups)
        chain_lengths = tuple(len(padded_complex[name]) for name in chain_names)
        chain_arrays = concatenate_chain_arrays(chain_names, padded_complex, 'atoms', 'atom_mask', 'residue_index', 'flags', 'sequence')
        atoms, atom_mask, residue_index, flags = chain_arrays['atoms'], chain_arrays['atom_mask'], chain_arrays['residue_index'], chain_arrays['flags']
        sequence = chain_arrays['sequence'].astype(jnp.float32)
        fixed_residue_mask = jnp.logical_not(has_residue_flag(flags, ResidueFlags.DESIGN))
        self.key, *sampling_random_keys = jax.random.split(self.key, candidate_count + 1)
        compiled_sequence_prediction = self._compiled_complex_prediction(chain_lengths, tied_residue_groups or tied_chain_residue_groups(chain_names, chain_lengths, chain_groups or self.multi_chain_binders, chain_true_lengths=true_lengths))
        updated_sequence, sequence_negative_log_likelihood, sequence_recovery = compiled_sequence_prediction(self.model_parameters, jnp.stack(sampling_random_keys), atoms, atom_mask, residue_index, sequence, fixed_residue_mask, jnp.asarray(self.temperature))
        redesigned_chain_arrays = [split_residue_arrays_by_chain(chain_names, chain_lengths, sequence=updated_sequence[candidate_index]) for candidate_index in range(candidate_count)]
        return [StructurePrediction(protein_complex={name: protein_complex[name].replace(sequence=candidate[name]['sequence'][:true_length]) for name, true_length in zip(chain_names, true_lengths)}, metrics={'score': sequence_negative_log_likelihood[candidate_index], 'seqid': sequence_recovery[candidate_index]}) for candidate_index, candidate in enumerate(redesigned_chain_arrays)]
