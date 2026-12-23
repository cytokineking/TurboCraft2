# Portions Copyright (c) 2026 Martin Pacesa, University of Zurich, and the BindCraft2 contributors (see LICENSES/BindCraft2-SAL.txt).
# Modifications and additions Copyright (c) 2026 Ariax Bio, LLC (see LICENSE).
# SPDX-License-Identifier: LicenseRef-BindCraft2-SAL AND LicenseRef-AriaxBio-SAL-1.0
import copy
import platform
import threading
import time
import hashlib
import os
from collections import OrderedDict
from collections.abc import MutableMapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from bindcraft import _apple
from bindcraft.af.alphafold.common import confidence, residue_constants
from bindcraft.af.alphafold.model import config as af_config, data as af_data, model as af_model, modules as af_modules, prng as af_prng
from bindcraft.af import accel
from bindcraft.model_weights import load_alphafold_model_parameters
from bindcraft.prediction import DifferentiableProteinPredictor, CompiledModelCache, residue_chain_ids, concatenate_chain_arrays, collect_shared_chains, split_residue_arrays_by_chain
from bindcraft.loss import DesignLoss, chain_residue_slices, frozen_interface_arguments, renamed_loss_name, renamed_state_losses
from bindcraft.sequence_optimization import sequence_features_from_logits
from bindcraft.protein import AMINO_ACIDS, ATOM_INDEX, ATOM_NAMES, BINDER_ALONE, BINDER_CHAIN_PREFIX, StructurePrediction, StructurePredictions, Protein, ResidueFlags, ProteinStates, has_residue_flag, is_binder_chain, is_target_chain, kabsch, real_residue_weights

COMPILE_LOCK_HEARTBEAT_SECONDS = 30.0
COMPILE_LOCK_STALE_SECONDS = 120.0
COMPILE_LOCK_PATIENCE_SECONDS = 600.0

def compile_lock_owner_is_gone(lock_path: str) -> bool:
    try:
        node, pid = open(lock_path).read().split()[:2]
    except (OSError, ValueError):
        return False
    if node != platform.node():
        return False
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return True
    except (OSError, ValueError):
        return False
    return False


@contextmanager
def one_worker_compiles(compile_shape: tuple, blocking: bool=True):
    if _apple.is_metal_backend():
        yield True
        return
    cache_directory = os.environ.get('JAX_COMPILATION_CACHE_DIR')
    if not cache_directory:
        yield True
        return
    os.makedirs(cache_directory, exist_ok=True)
    shape_digest = hashlib.sha256(repr(compile_shape).encode()).hexdigest()[:16]
    lock_path = os.path.join(cache_directory, f'compile_{shape_digest}.lock')
    waiting_since = time.time()
    while True:
        try:
            lock_handle = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if not blocking:
                yield False
                return
            if time.time() - waiting_since > COMPILE_LOCK_PATIENCE_SECONDS:
                print(f'compiling without the lock, {lock_path} has been held for {COMPILE_LOCK_PATIENCE_SECONDS:.0f}s', flush=True)
                yield True
                return
            time.sleep(1.0)
            try:
                if compile_lock_owner_is_gone(lock_path) or time.time() - os.path.getmtime(lock_path) > COMPILE_LOCK_STALE_SECONDS:
                    os.replace(lock_path, f'{lock_path}.stale')
                    os.unlink(f'{lock_path}.stale')
            except OSError:
                pass
    os.write(lock_handle, f'{platform.node()} {os.getpid()}\n'.encode())
    finished = threading.Event()
    def keep_the_lock_alive() -> None:
        while not finished.wait(COMPILE_LOCK_HEARTBEAT_SECONDS):
            try:
                os.utime(lock_path, None)
            except FileNotFoundError:
                return
    heartbeat = threading.Thread(target=keep_the_lock_alive, daemon=True)
    heartbeat.start()
    try:
        yield True
    finally:
        finished.set()
        os.close(lock_handle)
        try:
            os.unlink(lock_path)
        except FileNotFoundError:
            pass

def align_prediction_to_target_template(predicted_atom_positions: Array, predicted_atom_mask: Array, template_atom_positions: Array, template_atom_mask: Array, flags: Array) -> Array:
    ca_atom_index = ATOM_INDEX['CA']
    template_residue_mask = has_residue_flag(flags, ResidueFlags.TEMPLATE) & ~has_residue_flag(flags, ResidueFlags.DESIGN)
    alignment_weights = (template_residue_mask & template_atom_mask[:, ca_atom_index]).astype(jnp.float32)
    predicted_ca_coordinates = jax.lax.stop_gradient(predicted_atom_positions[:, ca_atom_index]).astype(jnp.float32)
    template_ca_coordinates = template_atom_positions[:, ca_atom_index].astype(jnp.float32)
    alignment_rotation, prediction_center, template_center = kabsch(predicted_ca_coordinates, template_ca_coordinates, alignment_weights)
    aligned_atom_positions = (predicted_atom_positions.astype(jnp.float32) - prediction_center) @ alignment_rotation.T + template_center
    return jnp.where(predicted_atom_mask[:, :, None], aligned_atom_positions, 0.0).astype(predicted_atom_positions.dtype)

def prepare_design_sequence_features(sequence: Array, flags: Array, softmax_weight: Array, one_hot_weight: Array, temperature: Array, logit_scale: Array, amino_acid_bias: Array | None=None) -> tuple[Array, Array]:
    designed_residue_mask = has_residue_flag(flags, ResidueFlags.DESIGN)[:, None]
    sequence_features = jnp.where(designed_residue_mask, sequence_features_from_logits(sequence, softmax_weight, one_hot_weight, temperature, logit_scale, amino_acid_bias), sequence)
    one_hot_weight_value = jnp.ones((), dtype=jnp.result_type(softmax_weight))
    sequence_profile = jnp.where(designed_residue_mask, sequence_features_from_logits(sequence, softmax_weight, one_hot_weight_value, temperature, logit_scale, amino_acid_bias), sequence)
    return sequence_features, sequence_profile

DEFAULT_LENGTH_BUCKET = 32
METAL_DEFAULT_LENGTH_BUCKET = DEFAULT_LENGTH_BUCKET
METAL_ALIGN4_LENGTH_BUCKET = 4
METAL_FIXED_LENGTH_BUCKET = METAL_DEFAULT_LENGTH_BUCKET  # Flip to METAL_ALIGN4_LENGTH_BUCKET after N=180 Metal verification.
METAL_SMALL_LENGTH_BUCKET = 8
METAL_SMALL_FIXED_MAX_LEN = 256
_STATIC_PACK_CACHE_MAX_SIZE = 4

def _settings_variable_length(settings: dict) -> bool:
    if settings.get('idr_crop_count') or settings.get('crop_fasta_sequence'):
        return True
    edits = str(settings.get('scaffold_edits') or '')
    if '(' in edits and (',' in edits or '-' in edits):
        import re as _re
        if _re.search(r'\([^)]*[,-][^)]*\)', edits):
            return True
    raw_lengths = settings.get('binder_lengths')
    if raw_lengths is None:
        return False
    try:
        from bindcraft.settings import resolve_binder_lengths
        resolved = resolve_binder_lengths(raw_lengths)
        return len(set(resolved)) > 1
    except (TypeError, ValueError):
        return False

def metal_length_bucket_size(
    real_len: int | None = None,
    *,
    variable_length: bool = False,
    base_bucket_size: int = METAL_DEFAULT_LENGTH_BUCKET,
) -> int:
    """Resolve padding bucket size on Metal, controlled by TC2_METAL_LENGTH_BUCKET_SIZE.

    Supported env values:
      - Positive integer (e.g. '1', '4', '8', '16', '32'): explicit bucket size override.
      - 'align4' / 'align_4': METAL_ALIGN4_LENGTH_BUCKET (4) for fixed-length complexes
                              (preserves bf16x4 TriMul/Flash alignment while cutting padding),
                              base_bucket_size for variable-length.
      - 'tight' / 'exact': 1 for fixed-length complexes, base_bucket_size for variable-length.
      - 'auto': METAL_SMALL_LENGTH_BUCKET for fixed-length <= METAL_SMALL_FIXED_MAX_LEN,
                base_bucket_size otherwise (preserving variable-length bucket reuse).
      - Unset / empty: METAL_FIXED_LENGTH_BUCKET for fixed-length when base == default,
                       otherwise base_bucket_size.
    """
    base = max(1, int(base_bucket_size))
    raw = os.environ.get('TC2_METAL_LENGTH_BUCKET_SIZE', '').strip().lower()
    if not raw:
        if not variable_length and base == METAL_DEFAULT_LENGTH_BUCKET:
            return METAL_FIXED_LENGTH_BUCKET
        return base
    if raw in ('align4', 'align_4'):
        return base if variable_length else METAL_ALIGN4_LENGTH_BUCKET
    if raw in ('tight', 'exact'):
        return base if variable_length else 1
    if raw == 'auto':
        if variable_length:
            return base
        if real_len is not None and int(real_len) <= METAL_SMALL_FIXED_MAX_LEN:
            return METAL_SMALL_LENGTH_BUCKET
        return base
    try:
        parsed = int(raw)
        if parsed >= 1:
            return parsed
    except ValueError:
        pass
    return base

def campaign_length_bucket(settings: dict) -> int:
    explicit = settings.get('length_bucket_size')
    if explicit:
        return int(explicit)
    if _apple.is_metal_backend():
        return metal_length_bucket_size(variable_length=_settings_variable_length(settings))
    return DEFAULT_LENGTH_BUCKET

def padded_prediction_length(residue_count: int, bucket_size: int=DEFAULT_LENGTH_BUCKET) -> int:
    return -(-residue_count // bucket_size) * bucket_size

def padded_prediction_complex(protein_complex: dict[str, Protein], bucket_size: int=DEFAULT_LENGTH_BUCKET, target_pad_length: int=0) -> dict[str, Protein]:
    if not protein_complex:
        return {}
    designed_chains = [
        chain_name
        for chain_name, protein in protein_complex.items()
        if bool(has_residue_flag(protein.flags, ResidueFlags.DESIGN).any())
    ]
    non_designed_lengths = {
        chain_name: (max(len(protein), target_pad_length) if target_pad_length else len(protein))
        for chain_name, protein in protein_complex.items()
        if chain_name not in designed_chains
    }
    if bucket_size > 1 and len(designed_chains) == 1:
        design_name = designed_chains[0]
        design_protein = protein_complex[design_name]
        raw_total = sum(non_designed_lengths.values()) + len(design_protein)
        aligned_total = padded_prediction_length(raw_total, bucket_size)
        design_pad_length = len(design_protein) + (aligned_total - raw_total)
        return {
            chain_name: protein.padded_to(design_pad_length if chain_name == design_name else non_designed_lengths[chain_name])
            for chain_name, protein in protein_complex.items()
        }
    target_lengths: dict[str, int] = dict(non_designed_lengths)
    for chain_name in designed_chains:
        protein = protein_complex[chain_name]
        target_lengths[chain_name] = padded_prediction_length(len(protein), bucket_size) if bucket_size > 1 else len(protein)
    if bucket_size > 1 and designed_chains and non_designed_lengths:
        raw_total = sum(target_lengths.values())
        aligned_total = padded_prediction_length(raw_total, bucket_size)
        remainder = aligned_total - raw_total
        if remainder > 0:
            target_lengths[sorted(non_designed_lengths)[-1]] += remainder
    return {chain_name: protein.padded_to(target_lengths[chain_name]) for chain_name, protein in protein_complex.items()}

def pad_design_chains(protein_states: ProteinStates, bucket_size: int=DEFAULT_LENGTH_BUCKET, target_pad_length: int=0) -> ProteinStates:
    padded = {state_name: padded_prediction_complex(protein_complex, bucket_size, target_pad_length) for state_name, protein_complex in protein_states.items()}
    if len(padded) <= 1:
        return padded
    chain_padded_lengths: dict[str, set[int]] = {}
    chain_state_counts: dict[str, int] = {}
    for state_complex in padded.values():
        for chain_name, protein in state_complex.items():
            chain_padded_lengths.setdefault(chain_name, set()).add(len(protein))
            chain_state_counts[chain_name] = chain_state_counts.get(chain_name, 0) + 1
    if all(len(lengths) <= 1 for lengths in chain_padded_lengths.values()):
        return padded
    # Assign ONE global padded length to every shared chain (appearing in >1 state) so reconciling
    # one chain can never introduce a new mismatch on another shared chain across overlapping states.
    shared_lengths: dict[str, int] = {}
    for name, count in chain_state_counts.items():
        if count <= 1:
            continue
        raw_proteins = [state_complex[name] for state_complex in protein_states.values() if name in state_complex]
        max_raw_len = max(len(protein) for protein in raw_proteins)
        is_designed = any(bool(has_residue_flag(protein.flags, ResidueFlags.DESIGN).any()) for protein in raw_proteins)
        if bucket_size > 1:
            if is_designed:
                shared_lengths[name] = padded_prediction_length(max_raw_len, bucket_size)
            else:
                eff_raw = max(max_raw_len, target_pad_length) if target_pad_length else max_raw_len
                shared_lengths[name] = padded_prediction_length(eff_raw, bucket_size)
        else:
            shared_lengths[name] = max(max_raw_len, target_pad_length) if (not is_designed and target_pad_length) else max_raw_len
    rebuilt: ProteinStates = {}
    for state_name, orig_complex in protein_states.items():
        designed_in_state = {
            chain_name
            for chain_name, protein in orig_complex.items()
            if bool(has_residue_flag(protein.flags, ResidueFlags.DESIGN).any())
        }
        target_lengths: dict[str, int] = {}
        for chain_name, protein in orig_complex.items():
            if chain_name in shared_lengths:
                target_lengths[chain_name] = shared_lengths[chain_name]
            elif chain_name in designed_in_state:
                target_lengths[chain_name] = padded_prediction_length(len(protein), bucket_size) if bucket_size > 1 else len(protein)
            else:
                target_lengths[chain_name] = max(len(protein), target_pad_length) if target_pad_length else len(protein)
        if bucket_size > 1 and designed_in_state:
            state_total = sum(target_lengths.values())
            aligned_total = padded_prediction_length(state_total, bucket_size)
            remainder = aligned_total - state_total
            if remainder > 0:
                private_non_designed = sorted(
                    chain_name for chain_name in orig_complex
                    if chain_state_counts[chain_name] == 1 and chain_name not in designed_in_state
                )
                if private_non_designed:
                    target_lengths[private_non_designed[-1]] += remainder
                elif len(designed_in_state) == 1:
                    only_designed = next(iter(designed_in_state))
                    if chain_state_counts[only_designed] == 1:
                        target_lengths[only_designed] += remainder
        rebuilt[state_name] = {chain_name: protein.padded_to(target_lengths[chain_name]) for chain_name, protein in orig_complex.items()}
    # Post-condition invariant: every shared chain must have identical padded length across all states.
    verified: dict[str, set[int]] = {}
    for state_complex in rebuilt.values():
        for chain_name, protein in state_complex.items():
            verified.setdefault(chain_name, set()).add(len(protein))
    inconsistent = {name: sorted(lens) for name, lens in verified.items() if len(lens) > 1}
    if inconsistent:
        raise AssertionError(f'pad_design_chains produced inconsistent shared chain lengths: {inconsistent}')
    return rebuilt

def shared_target_pad_length(target_states: ProteinStates, target_chain: str='target', bucket_size: int=DEFAULT_LENGTH_BUCKET) -> int:
    target_lengths = [len(protein) for protein_complex in target_states.values() for name, protein in protein_complex.items() if is_target_chain(name, target_chain)]
    return padded_prediction_length(max(target_lengths), bucket_size) if len(set(target_lengths)) > 1 else 0

def canonical_state_names(protein_states: ProteinStates) -> dict[str, str]:
    return {name: name if name == BINDER_ALONE else f'state_{index}' for index, name in enumerate(sorted(protein_states))}

def canonical_chain_names(protein_states: ProteinStates, state_names: dict[str, str]) -> dict[str, str]:
    chain_names = {}
    for state_name, protein_complex in protein_states.items():
        suffix = f'_{state_name}'
        for chain_name in protein_complex:
            chain_names[chain_name] = f'{chain_name[:-len(suffix)]}_{state_names[state_name]}' if chain_name.endswith(suffix) else chain_name
    return chain_names

def renamed_protein_states(protein_states: ProteinStates, state_names: dict[str, str], chain_names: dict[str, str]) -> ProteinStates:
    return {state_names[state_name]: {chain_names[chain_name]: protein for chain_name, protein in protein_complex.items()} for state_name, protein_complex in protein_states.items()}

def real_residue_positions(chain_lengths: tuple[int, ...], true_lengths: tuple[int, ...]) -> Array:
    positions, chain_start = [], 0
    for chain_length, true_length in zip(chain_lengths, true_lengths):
        positions.append(jnp.arange(chain_start, chain_start + true_length, dtype=jnp.int32))
        chain_start += chain_length
    return jnp.concatenate(positions)

def trim_padded_metrics(metrics: dict[str, Array], real_positions: Array) -> dict[str, Array]:
    return {name: value if value.ndim == 0 else value[real_positions] if value.ndim == 1 else value[real_positions[:, None], real_positions[None, :]] for name, value in metrics.items()}

SIDECHAIN_ATOMS = tuple(atom_name not in ('N', 'CA', 'C', 'CB', 'O') for atom_name in ATOM_NAMES)

def flexible_target_residues(residue_index: Array, target_template_mask: Array, target_flexibility: float) -> Array:
    return target_template_mask & (jnp.floor((residue_index + 1) * target_flexibility) > jnp.floor(residue_index * target_flexibility))

def target_template_features(aatype: Array, atoms: Array, atom_mask: Array, flags: Array, residue_index: Array, target_flexibility: float=0.0) -> dict[str, Array]:
    template_residue_mask = has_residue_flag(flags, ResidueFlags.TEMPLATE)
    flexible_mask = flexible_target_residues(residue_index, template_residue_mask & ~has_residue_flag(flags, ResidueFlags.DESIGN), target_flexibility) if target_flexibility else jnp.zeros_like(template_residue_mask)
    template_aatype = jnp.where(template_residue_mask & ~flexible_mask, aatype, 21)
    template_all_atom_mask = atom_mask & template_residue_mask[:, None] & ~(flexible_mask[:, None] & jnp.asarray(SIDECHAIN_ATOMS))
    template_all_atom_positions = jnp.where(template_residue_mask[:, None, None], atoms, 0.0)
    template_beta_coordinates, template_beta_mask = af_modules.pseudo_beta_fn(template_aatype, template_all_atom_positions, template_all_atom_mask)
    return {'template_aatype': template_aatype[None].astype(jnp.int32), 'template_all_atom_positions': template_all_atom_positions[None].astype(jnp.float32), 'template_all_atom_mask': template_all_atom_mask[None].astype(jnp.float32), 'template_pseudo_beta': template_beta_coordinates[None].astype(jnp.float32), 'template_pseudo_beta_mask': template_beta_mask[None].astype(jnp.float32), 'template_mask': jnp.ones((1,), dtype=jnp.float32), 'mask_template_interchain': jnp.asarray(True)}

def residue_entity_ids(chain_names: tuple[str, ...], chain_lengths: tuple[int, ...], multi_chain_binders: tuple[tuple[str, ...], ...]=()) -> Array:
    shared_entity = {name: min(group) for group in multi_chain_binders for name in group}
    entity_names = sorted({shared_entity.get(name, name) for name in chain_names})
    return jnp.concatenate([jnp.full((length,), entity_names.index(shared_entity.get(name, name)), dtype=jnp.int32) for name, length in zip(chain_names, chain_lengths)])

def interface_asym_ids(chain_names: tuple[str, ...], chain_lengths: tuple[int, ...]) -> Array:
    assembly_name = lambda chain_name: BINDER_CHAIN_PREFIX if is_binder_chain(chain_name) else chain_name
    assembly_names = sorted({assembly_name(name) for name in chain_names})
    if len(assembly_names) < 2:
        return residue_chain_ids(chain_lengths)
    return jnp.concatenate([jnp.full((length,), assembly_names.index(assembly_name(name)), dtype=jnp.int32) for name, length in zip(chain_names, chain_lengths)])

def cyclic_sequence_offsets(residue_index: Array, asym_id: Array, flags: Array, seq_mask: Array, offset_mode: str='direction') -> Array:
    offsets = residue_index[:, None] - residue_index[None, :]
    same_chain = asym_id[:, None] == asym_id[None, :]
    chain_lengths = (same_chain * seq_mask[None, :]).sum(-1)
    cyclic_mask = has_residue_flag(flags, ResidueFlags.CYCLIC) * seq_mask
    cyclic_pairs = same_chain * cyclic_mask[:, None] * cyclic_mask[None, :]
    cyclic_distance = jnp.minimum(jnp.abs(offsets), chain_lengths[:, None] - jnp.abs(offsets))
    if offset_mode in ('direction', 'neighbours'):
        cyclic_distance = jnp.where(cyclic_distance < jnp.abs(offsets), -cyclic_distance, cyclic_distance)
    if offset_mode == 'neighbours':
        cyclic_distance = jnp.where(jnp.abs(cyclic_distance) > 2, 32 * jnp.sign(cyclic_distance), cyclic_distance)
    return jnp.where(cyclic_pairs, cyclic_distance * jnp.sign(offsets), offsets).astype(jnp.int32)

def alphafold_input_features(sequence: Array, sequence_profile: Array, atoms: Array, atom_mask: Array, residue_index: Array, asym_id: Array, seq_mask: Array, flags: Array, dropout: Array, cyclic_offset_mode: str='direction', entity_id: Array | None=None, target_flexibility: float=0.0, large_complex_initialization: bool=False) -> dict[str, Array]:
    length = sequence.shape[0]
    aatype = sequence.argmax(-1).astype(jnp.int32)
    mask = seq_mask[:, None]
    entity_id = asym_id if entity_id is None else entity_id
    msa_feat = jnp.zeros((1, length, 49)).at[:, :, 0:20].set(sequence[None]).at[:, :, 25:45].set(sequence_profile[None])
    return {'aatype': aatype, 'residue_index': residue_index, 'offset': cyclic_sequence_offsets(residue_index, asym_id, flags, seq_mask, cyclic_offset_mode), 'asym_id': asym_id, 'entity_id': entity_id, 'sym_id': asym_id, 'seq_mask': seq_mask, 'msa_mask': jnp.ones((1, length)) * seq_mask[None], 'target_feat': sequence, 'msa_feat': msa_feat, 'extra_msa': jnp.zeros((1, length), dtype=jnp.int32), 'extra_msa_mask': jnp.zeros((1, length), dtype=jnp.float32), 'extra_has_deletion': jnp.zeros((1, length), dtype=jnp.float32), 'extra_deletion_value': jnp.zeros((1, length)), 'all_atom_positions': atoms.astype(jnp.float32), 'all_atom_mask': atom_mask.astype(jnp.float32), 'atom14_atom_exists': jnp.where(mask, jnp.asarray(residue_constants.restype_atom14_mask)[aatype], 0), 'atom37_atom_exists': jnp.where(mask, jnp.asarray(residue_constants.restype_atom37_mask)[aatype], 0), 'residx_atom14_to_atom37': jnp.where(mask, jnp.asarray(residue_constants.restype_atom14_to_atom37)[aatype], 0), 'residx_atom37_to_atom14': jnp.where(mask, jnp.asarray(residue_constants.restype_atom37_to_atom14)[aatype], 0), 'use_dropout': dropout, 'prev': {'prev_msa_first_row': jnp.zeros((length, 256)), 'prev_pair': jnp.zeros((length, length, 128)), 'prev_pos': jnp.zeros((length, 37, 3))}, **({'initial_atom_pos': atoms.astype(jnp.float32)} if large_complex_initialization else {}), **target_template_features(aatype, atoms, atom_mask, flags, residue_index, target_flexibility)}

def recycled_alphafold_outputs(alphafold_runner: af_model.RunModel, model_parameters: Array, key: Array, model_inputs: dict, num_recycle: int, recycle_runner: af_model.RunModel | None=None, scan_recycles: bool=False) -> dict:
    recycle_keys = jax.random.split(key, num_recycle + 1)
    previous_state = model_inputs['prev']
    intermediate_runner = alphafold_runner if recycle_runner is None else recycle_runner
    gc = intermediate_runner.config.model.global_config
    if scan_recycles and num_recycle >= 2 and not bool(getattr(gc, 'use_dgram', False)):
        use_bf16_out = bool(getattr(gc, 'bfloat16', False)) and bool(getattr(gc, 'bfloat16_output', False))
        rep_dtype = jnp.bfloat16 if use_bf16_out else jnp.float32
        # Stop gradients on inputs and parameters before entering scan so jax.value_and_grad never
        # traces dead forward-mode tangents through 48 Evoformer blocks on intermediate recycles.
        scan_inputs = jax.tree_util.tree_map(jax.lax.stop_gradient, model_inputs)
        scan_parameters = jax.tree_util.tree_map(jax.lax.stop_gradient, model_parameters)
        init_prev = {
            k: (v.astype(rep_dtype) if k in ('prev_msa_first_row', 'prev_pair') else v)
            for k, v in scan_inputs['prev'].items()
        }
        has_init_pos = 'initial_atom_pos' in scan_inputs
        if has_init_pos:
            init_carry = (init_prev, scan_inputs['initial_atom_pos'])

            def _scan_step(carry, recycle_key):
                prev_state, init_pos = carry
                next_prev = jax.lax.stop_gradient(
                    intermediate_runner.apply(
                        scan_parameters,
                        recycle_key,
                        {**scan_inputs, 'prev': prev_state, 'initial_atom_pos': init_pos},
                    )['prev']
                )
                next_prev = jax.tree_util.tree_map(lambda n, o: n.astype(o.dtype), next_prev, prev_state)
                next_pos = next_prev['prev_pos'].astype(init_pos.dtype)
                return (next_prev, next_pos), None

            (previous_state, final_init_pos), _ = jax.lax.scan(_scan_step, init_carry, recycle_keys[:-1])
            model_inputs = {**model_inputs, 'initial_atom_pos': final_init_pos}
        else:
            def _scan_step(prev_state, recycle_key):
                next_prev = jax.lax.stop_gradient(
                    intermediate_runner.apply(
                        scan_parameters,
                        recycle_key,
                        {**scan_inputs, 'prev': prev_state},
                    )['prev']
                )
                next_prev = jax.tree_util.tree_map(lambda n, o: n.astype(o.dtype), next_prev, prev_state)
                return next_prev, None

            previous_state, _ = jax.lax.scan(_scan_step, init_prev, recycle_keys[:-1])
        return alphafold_runner.apply(model_parameters, recycle_keys[-1], {**model_inputs, 'prev': previous_state})
    if len(recycle_keys) > 1:
        # Stop gradients on inputs and parameters before intermediate recycles so jax.value_and_grad
        # never traces dead forward-mode tangents through 48 Evoformer blocks on recycle 0..K-1.
        stopped_inputs = jax.tree_util.tree_map(jax.lax.stop_gradient, model_inputs)
        stopped_parameters = jax.tree_util.tree_map(jax.lax.stop_gradient, model_parameters)
        previous_state = stopped_inputs['prev']
        has_init_pos = 'initial_atom_pos' in stopped_inputs
        for recycle_key in recycle_keys[:-1]:
            previous_state = jax.lax.stop_gradient(
                intermediate_runner.apply(
                    stopped_parameters,
                    recycle_key,
                    {**stopped_inputs, 'prev': previous_state},
                )['prev']
            )
            if has_init_pos:
                stopped_inputs = {**stopped_inputs, 'initial_atom_pos': previous_state['prev_pos']}
        if has_init_pos:
            model_inputs = {**model_inputs, 'initial_atom_pos': previous_state['prev_pos']}
    return alphafold_runner.apply(model_parameters, recycle_keys[-1], {**model_inputs, 'prev': previous_state})

def alphafold_prediction_metrics(alphafold_outputs: dict, seq_mask: Array, interface_asym_id: Array) -> dict[str, Array]:
    metrics: dict[str, Array] = {}
    if 'predicted_lddt' in alphafold_outputs:
        confidence_logits = alphafold_outputs['predicted_lddt']['logits']
        bin_width = 1.0 / confidence_logits.shape[-1]
        bin_centers = jnp.arange(0.5 * bin_width, 1.0, bin_width)
        metrics['plddt'] = (jax.nn.softmax(confidence_logits, axis=-1) * bin_centers[None, :]).sum(-1)
    if 'predicted_aligned_error' in alphafold_outputs:
        pae_head = alphafold_outputs['predicted_aligned_error']
        probabilities = jax.nn.softmax(pae_head['logits'], axis=-1)
        pae_bin_edges = pae_head['breaks']
        pae_bin_width = pae_bin_edges[1] - pae_bin_edges[0]
        bin_centers = jnp.append(pae_bin_edges + pae_bin_width / 2, pae_bin_edges[-1] + 1.5 * pae_bin_width)
        pae = (probabilities * bin_centers).sum(-1)
        metrics['pae'] = (pae + pae.T) / 2
        metrics['ptm'] = confidence.predicted_tm_score(pae_head['logits'], pae_head['breaks'], residue_weights=seq_mask, use_jnp=True)
        metrics['iptm'], metrics['iptm_per_residue'] = confidence.predicted_tm_score(pae_head['logits'], pae_head['breaks'], residue_weights=seq_mask, asym_id=interface_asym_id, use_jnp=True, return_per_alignment=True)
    if 'experimentally_resolved' in alphafold_outputs:
        metrics['experimentally_resolved_ca'] = jax.nn.sigmoid(alphafold_outputs['experimentally_resolved']['logits'][:, ATOM_INDEX['CA']])
    if 'distogram' in alphafold_outputs:
        metrics['distogram'] = alphafold_outputs['distogram']['logits']
    return metrics

def trim_prediction_padding(value: Array, residue_count: int) -> Array:
    if value.ndim == 0:
        return value
    if value.ndim == 1:
        return value[:residue_count]
    return value[:residue_count, :residue_count]

def reference_state_confidence(prediction: StructurePrediction, chain_names: dict[str, str], shared_chains: dict[str, Protein], state_chain_names: tuple[str, ...]) -> Array:
    confidence_values = jnp.asarray(prediction.metrics['plddt'], dtype=jnp.float32)
    per_chain = {chain_names.get(name, name): confidence_values[chain_slice] for name, chain_slice in chain_residue_slices(prediction.protein_complex).items()}
    return jnp.concatenate([jnp.pad(per_chain[name], (0, len(shared_chains[name]) - len(per_chain[name]))) for name in state_chain_names])

def protein_state_shapes(protein_states: ProteinStates) -> tuple[tuple[str, tuple[str, ...], tuple[int, ...]], ...]:
    complex_shapes = []
    for state_name in sorted(protein_states):
        chain_names = tuple(sorted(protein_states[state_name]))
        chain_lengths = tuple(len(protein_states[state_name][chain_name]) for chain_name in chain_names)
        complex_shapes.append((state_name, chain_names, chain_lengths))
    return tuple(complex_shapes)

MONOMER_CHAIN_GAP = 49

def monomer_chain_break_indices(chain_lengths: tuple[int, ...], residue_index: Array, seq_mask: Array | None=None) -> Array:
    """Renumber a complex for the monomer models, holding the chains apart without closing the breaks inside them.

    merge_receptor_chains fuses a multi-chain target into one chain and keeps its receptor chains apart by a
    gap in the residue numbering; numbering the chain straight through would hand the models a peptide bond
    that is not there, and they fold the receptor chains into one another. With seq_mask, trailing padding
    is excluded when locating each break; masked model positions themselves are not a numbering contract."""
    steps = jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), jnp.diff(residue_index)])
    chain_starts = jnp.cumsum(jnp.asarray(chain_lengths[:-1], dtype=jnp.int32))
    steps = steps.at[chain_starts].set(MONOMER_CHAIN_GAP + 1)
    if seq_mask is not None:
        # Gradients can pad each chain; forward inference can instead pad only
        # the total. Anchor every break to the preceding last real residue so
        # padding cannot change the real interchain relative positions.
        start = 0
        for length in chain_lengths[:-1]:
            stop = start + length
            last_real = jnp.max(jnp.where(seq_mask[start:stop] > 0, jnp.arange(length), 0)) + start
            trailing_span = residue_index[stop - 1] - residue_index[last_real]
            steps = steps.at[stop].set(MONOMER_CHAIN_GAP + 1 - trailing_span)
            start = stop
    return jnp.cumsum(steps)

def alphafold_model_family(model_name: str) -> tuple:
    if 'multimer' in model_name:
        return ('multimer',)
    return 'monomer', tuple(sorted(af_config.CONFIG_DIFFS.get(model_name, {}).items()))

ATTENTION_FALLBACK_BACKEND = 'chunked'
GRADIENT_MEMORY_SHARE = 0.80
BYTES_PER_GIB = 1 << 30

class _LazyMetricsDict(MutableMapping):
    """Lazily trims 1D/2D padded metric arrays while serving 0D scalars without slicing."""

    def __init__(self, raw_metrics: dict[str, Array], chain_lengths: tuple[int, ...], true_lengths: tuple[int, ...]):
        self._raw = dict(raw_metrics)
        self._trimmed: dict[str, Array] = {}
        self._needs_trim = chain_lengths != true_lengths
        self._chain_lengths = chain_lengths
        self._true_lengths = true_lengths
        self._real_positions: Array | None = None

    def _positions(self) -> Array:
        if self._real_positions is None:
            self._real_positions = real_residue_positions(self._chain_lengths, self._true_lengths)
        return self._real_positions

    @staticmethod
    @jax.jit
    def _gather_1d(value: Array, positions: Array) -> Array:
        return value[positions]

    @staticmethod
    @jax.jit
    def _gather_2d(value: Array, positions: Array) -> Array:
        return value[positions[:, None], positions[None, :]]

    def _trim_value(self, value: Array) -> Array:
        ndim = getattr(value, 'ndim', 0)
        if not self._needs_trim or ndim == 0:
            return value
        positions = self._positions()
        if ndim == 1:
            return self._gather_1d(value, positions)
        return self._gather_2d(value, positions)

    def scalar_metrics(self) -> dict[str, Array]:
        result: dict[str, Array] = {}
        for key, value in self._raw.items():
            if key in self._trimmed:
                val = self._trimmed[key]
                if getattr(val, 'ndim', 0) == 0:
                    result[key] = val
            elif getattr(value, 'ndim', 0) == 0:
                result[key] = value
        return result

    def materialize(self) -> dict[str, Array]:
        return {key: self[key] for key in self._raw}

    def __getitem__(self, key: str):
        if key in self._trimmed:
            return self._trimmed[key]
        raw = self._raw[key]
        if not self._needs_trim or getattr(raw, 'ndim', 0) == 0:
            return raw
        trimmed = self._trim_value(raw)
        self._trimmed[key] = trimmed
        return trimmed

    def __setitem__(self, key: str, value) -> None:
        self._raw[key] = value
        self._trimmed[key] = value

    def __delitem__(self, key: str) -> None:
        del self._raw[key]
        self._trimmed.pop(key, None)

    def __iter__(self):
        return iter(self._raw)

    def __len__(self) -> int:
        return len(self._raw)

    def __contains__(self, key: object) -> bool:
        return key in self._raw

    def copy(self) -> dict[str, Array]:
        return self.materialize()

    def __reduce__(self):
        return (dict, (self.materialize(),))


class _LazyStructurePrediction(StructurePrediction):
    """Defers per-chain coordinate slicing & metric trimming until accessed or materialized."""

    def __init__(self, protein_complex: dict[str, Protein], metrics: dict[str, Array | float | int]):
        self._source_complex: dict[str, Protein] | None = None
        self._source_chains: tuple[str, ...] = tuple(sorted(protein_complex))
        self._canonical_chains: tuple[str, ...] = self._source_chains
        self._chain_lengths: tuple[int, ...] = ()
        self._true_lengths: tuple[int, ...] = ()
        self._positions: Array | None = None
        self._mask: Array | None = None
        self._protein_complex: dict[str, Protein] | None = dict(protein_complex)
        self._metrics: dict[str, Array | float | int] | _LazyMetricsDict = metrics

    @classmethod
    def from_padded(cls, source_complex: dict[str, Protein], source_chains: tuple[str, ...], canonical_chains: tuple[str, ...], chain_lengths: tuple[int, ...], true_lengths: tuple[int, ...], positions: Array, mask: Array, raw_metrics: dict[str, Array]) -> '_LazyStructurePrediction':
        obj = cls.__new__(cls)
        obj._source_complex = {name: source_complex[name].replace() for name in source_chains}
        obj._source_chains = source_chains
        obj._canonical_chains = canonical_chains
        obj._chain_lengths = chain_lengths
        obj._true_lengths = true_lengths
        obj._positions = positions
        obj._mask = mask
        obj._protein_complex = None
        obj._metrics = _LazyMetricsDict(raw_metrics, chain_lengths, true_lengths)
        return obj

    @property
    def protein_complex(self) -> dict[str, Protein]:
        if self._protein_complex is None:
            predicted_chain_arrays = split_residue_arrays_by_chain(self._canonical_chains, self._chain_lengths, atoms=self._positions, atom_mask=self._mask)
            self._protein_complex = {
                name: self._source_complex[name].replace(**{field: value[:true_length] for field, value in predicted_chain_arrays[canonical_chain].items()})
                for name, canonical_chain, true_length in zip(self._source_chains, self._canonical_chains, self._true_lengths)
            }
            self._source_complex = None
            self._positions = None
            self._mask = None
        return self._protein_complex

    @protein_complex.setter
    def protein_complex(self, value: dict[str, Protein]) -> None:
        self._protein_complex = value

    @property
    def metrics(self) -> dict[str, Array | float | int]:
        return self._metrics

    @metrics.setter
    def metrics(self, value: dict[str, Array | float | int]) -> None:
        self._metrics = value

    def scalar_metrics(self) -> dict[str, Array]:
        if isinstance(self._metrics, _LazyMetricsDict):
            return self._metrics.scalar_metrics()
        return {k: v for k, v in self._metrics.items() if getattr(v, 'ndim', 0) == 0}

    def materialize(self) -> StructurePrediction:
        metrics = self._metrics.materialize() if isinstance(self._metrics, _LazyMetricsDict) else dict(self._metrics)
        return StructurePrediction(protein_complex=self.protein_complex, metrics=metrics)

    def __reduce__(self):
        mat = self.materialize()
        return (StructurePrediction, (mat.protein_complex, mat.metrics))

    def __repr__(self) -> str:
        return f'_LazyStructurePrediction(chains={self._source_chains!r}, materialized={self._protein_complex is not None})'


def worker_memory_budget_bytes() -> float:
    if _apple.is_metal_backend():
        return float(_apple.memory_budget_bytes() or 0.0)
    self_held_bytes = 0.0
    try:
        stats = jax.devices()[0].memory_stats() or {}
        bytes_limit = stats.get('bytes_limit')
        if bytes_limit and int(bytes_limit) > 0:
            return float(bytes_limit)
        from bindcraft import _accel_cuda
        self_held_bytes = float(max(
            int(stats.get('bytes_in_use') or 0),
            int(stats.get('pool_bytes') or 0),
            _accel_cuda.cuda_default_mempool_reserved_bytes(),
        ))
    except Exception:
        pass
    from bindcraft.design_workers import design_gpu_memory_gb, visible_design_gpus
    explicit = (os.environ.get('XLA_PYTHON_CLIENT_MEM_FRACTION') or os.environ.get('XLA_CLIENT_MEM_FRACTION') or '').strip()
    fraction = 0.75
    if explicit:
        try:
            parsed = float(explicit)
            if 0.0 < parsed <= 1.0:
                fraction = parsed
        except ValueError:
            pass
    memory = design_gpu_memory_gb()
    visible = [memory[gpu] for gpu in visible_design_gpus() if gpu in memory]
    if not visible:
        return 0.0
    self_held_gb = self_held_bytes / BYTES_PER_GIB
    capped = min(
        min(
            min(total_gb, free_gb + (self_held_gb if idx == 0 else 0.0)),
            fraction * total_gb,
        ) if free_gb >= 0 else fraction * total_gb
        for idx, (free_gb, total_gb) in enumerate(visible)
    )
    if capped <= 0.0 and any(total_gb > 0 for _, total_gb in visible):
        # Distinguish a genuinely exhausted GPU (0 GiB free) from an unknown/unavailable budget (0.0).
        return 1.0
    return capped * BYTES_PER_GIB

def executable_claimed_bytes(executable) -> float | None:
    try:
        analysis = executable.memory_analysis()
    except (NotImplementedError, AttributeError, RuntimeError):
        return None
    if analysis is None:
        return None
    return float(analysis.temp_size_in_bytes + analysis.argument_size_in_bytes + analysis.output_size_in_bytes)

def resident_design_bytes() -> float:
    try:
        stats = jax.devices()[0].memory_stats()
        return float((stats or {}).get('bytes_in_use', 0))
    except Exception:
        return 0.0

def executable_fits(executable) -> bool:
    budget = worker_memory_budget_bytes()
    if not budget:
        return True
    claimed = executable_claimed_bytes(executable)
    if claimed is None:
        return True
    return claimed + resident_design_bytes() <= GRADIENT_MEMORY_SHARE * budget

def is_out_of_memory(failure: BaseException) -> bool:
    text = str(failure).lower()
    return 'resource_exhausted' in text or 'out of memory' in text or 'cuda_error_out_of_memory' in text

_CUDA_GRAPH_ERROR_MARKERS = (
    'failed to launch cuda graph',
    'failed to instantiate cuda graph',
    'failed to update cuda graph',
    'cuda graph launch',
    'cugraphlaunch',
    'cudagraphlaunch',
    'cugraphinstantiate',
    'cugraphexecupdate',
    'failed to execute command buffer',
    'failed to record command buffer',
)

def is_cuda_graph_launch_error(failure: BaseException) -> bool:
    if is_out_of_memory(failure):
        return False
    text = str(failure).lower()
    return any(marker in text for marker in _CUDA_GRAPH_ERROR_MARKERS)

def _format_cuda_graph_launch_diagnostic(failure: BaseException) -> str:
    return (
        f'CUDA graph / XLA command-buffer launch failed ({failure}). '
        'This indicates a CUDA graph capture/launch fault rather than out-of-memory. '
        'Workarounds: disable XLA command buffers with XLA_FLAGS="--xla_gpu_enable_command_buffer=" '
        'or test XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async.'
    )

def _narrower_subbatches(ladder: tuple, current_subbatch: int | None | str) -> tuple:
    if current_subbatch is None:
        return tuple(step for step in ladder if step is not None)
    if isinstance(current_subbatch, int):
        return tuple(step for step in ladder if isinstance(step, int) and step < current_subbatch)
    return ()

SUBBATCH_RESIDUE_THRESHOLD = 384
LARGE_COMPLEX_SUBBATCH_SIZE = 256
SUBBATCH_LADDER = (None, 256, 128, 64, 32)

from bindcraft._accel_metal import (
    METAL_GRAD_UNCHUNKED_TIERS_FBC6_GIB,
    METAL_GRAD_UNCHUNKED_TIERS_GIB,
    METAL_VAL_UNCHUNKED_TIERS_FBC6_GIB,
    METAL_VAL_UNCHUNKED_TIERS_GIB,
)

def metal_unchunked_max_len(fast_kernels: bool=True, *, is_inference: bool=False, ceiling_gib: float | None=None) -> int:
    """Return unchunked residue ceiling on Metal (delegates to ``_accel_metal`` single source of truth)."""
    from bindcraft import _accel_metal
    return _accel_metal.metal_unchunked_max_len(
        fast_kernels=fast_kernels,
        is_inference=is_inference,
        ceiling_gib=ceiling_gib,
    )

def _maybe_clear_metal_cache() -> None:
    if _apple.is_metal_backend():
        _apple.maybe_clear_metal_cache(force=True)

def _is_cacheable_static_arrays(arrays) -> bool:
    return all(isinstance(arr, jax.Array) and not isinstance(arr, jax.core.Tracer) for arr in arrays)

def _lru_cache_get(cache: OrderedDict, key):
    if key not in cache:
        return None
    cache.move_to_end(key)
    return cache[key]

def _lru_cache_set(cache: OrderedDict, key, value, max_size: int=_STATIC_PACK_CACHE_MAX_SIZE) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > max_size:
        cache.popitem(last=False)

def resolve_subbatch_size(residue_count: int, subbatch_size: int | None | str='auto', *, fast_kernels: bool=True, attention_backend: str | None=None, is_inference: bool=False) -> int | None:
    if subbatch_size != 'auto':
        return subbatch_size
    if residue_count <= SUBBATCH_RESIDUE_THRESHOLD:
        return None
    if _apple.is_metal_backend():
        if attention_backend == 'stock':
            return LARGE_COMPLEX_SUBBATCH_SIZE
        max_unchunked = metal_unchunked_max_len(fast_kernels=fast_kernels, is_inference=is_inference)
        return LARGE_COMPLEX_SUBBATCH_SIZE if residue_count > max_unchunked else None
    if fast_kernels and attention_backend not in (ATTENTION_FALLBACK_BACKEND, 'stock'):
        from bindcraft import _accel_cuda
        if _accel_cuda.is_cuda_backend() and _accel_cuda.cueq_tri_attn_available():
            max_unchunked = _accel_cuda.recommended_cuda_unchunked_max_len(is_inference=is_inference)
            return LARGE_COMPLEX_SUBBATCH_SIZE if residue_count > max_unchunked else None
    return LARGE_COMPLEX_SUBBATCH_SIZE

def _array_signature(value) -> tuple:
    sharding = getattr(value, 'sharding', None)
    return (
        getattr(value, 'shape', None),
        str(getattr(value, 'dtype', type(value))),
        bool(getattr(getattr(value, 'aval', value), 'weak_type', False)),
        str(sharding) if sharding is not None else None,
    )


def _args_signature(param_sig: object, args_tail: tuple) -> tuple:
    leaves, treedef = jax.tree_util.tree_flatten(args_tail)
    return (param_sig, treedef, tuple(_array_signature(leaf) for leaf in leaves))


@dataclass
class _CompiledPredictionEntry:
    executable: Callable
    subbatch: int | None
    fenced: bool = False


class AlphaFoldDesignModel(DifferentiableProteinPredictor):
    def __init__(self, presets: str | tuple[str, ...]='model_1_ptm', data_dir: str | None=None, key: Array | None=None, max_cache_size: int=8, models: tuple[str, ...] | None=None, num_recycle: int=1, cyclic_offset_mode: str='direction', subbatch_size: int | None | str='auto', length_bucket_size: int=DEFAULT_LENGTH_BUCKET, attention_backend: str='auto', use_cueq: bool=False, use_remat: bool=True, dropout: bool=True, multi_chain_binders: tuple[tuple[str, ...], ...]=(), target_pad_length: int=0, target_flexibility: float=0.0, large_complex_initialization: bool=False, amino_acid_bias: dict[str, float] | None=None, fast_kernels: bool | None=None, is_validation: bool=False, variable_length: bool | None=None):
        from bindcraft.settings import resolve_fast_kernels
        self.fast_kernels = resolve_fast_kernels({'fast_kernels': True if fast_kernels is None else bool(fast_kernels)})
        self.is_validation = bool(is_validation)
        self.variable_length = bool(target_pad_length) if variable_length is None else (bool(variable_length) or bool(target_pad_length))
        if _apple.is_metal_backend():
            from bindcraft import _accel_metal
            _accel_metal.enable_metal_threefry(self.fast_kernels)
        else:
            from bindcraft import _accel_cuda
            if _accel_cuda.is_cuda_backend():
                if self.fast_kernels:
                    _accel_cuda._preload_nvidia_pip_libs()
                _accel_cuda.configure_cuda_async_mempool_release_threshold()
        self.cyclic_offset_mode = cyclic_offset_mode
        self.target_pad_length = target_pad_length
        self.multi_chain_binders = multi_chain_binders
        self.presets = (presets,) if isinstance(presets, str) else tuple(presets)
        self.models = self.presets if models is None else tuple(models)
        self._cpu_key_device = None
        if self.fast_kernels:
            if _apple.is_metal_backend():
                try:
                    if len(jax.devices('metal')) == 1:
                        cpu_devices = jax.devices('cpu')
                        if cpu_devices:
                            self._cpu_key_device = cpu_devices[0]
                except Exception:
                    self._cpu_key_device = None
            else:
                from bindcraft import _accel_cuda
                if _accel_cuda.is_cuda_backend():
                    try:
                        if len(jax.devices()) == 1:
                            self._cpu_key_device = jax.devices('cpu')[0]
                    except Exception:
                        self._cpu_key_device = None
        self.key = jax.random.PRNGKey(0) if key is None else key
        self.dropout = dropout
        #for the desperation autotuner only
        self.num_recycle = num_recycle
        self.target_flexibility = target_flexibility
        self.large_complex_initialization = large_complex_initialization
        #one row of log-odds read off the settings, not an array carried beside every chain
        self.amino_acid_bias = None if not amino_acid_bias else jnp.asarray([amino_acid_bias.get(amino_acid, 0.0) for amino_acid in AMINO_ACIDS], dtype=jnp.float32)
        self.subbatch_size = subbatch_size
        self.length_bucket_size = length_bucket_size
        self.requested_attention_backend = attention_backend
        self.attention_backend = accel.supported_attention_backend(attention_backend)
        self.use_cueq = use_cueq
        self.use_remat = use_remat
        self.model_families: dict[str, tuple] = {}
        self.model_family_models: dict[tuple, str] = {}
        self.alphafold_runners: dict[tuple, af_model.RunModel] = {}
        self.model_parameters: dict[str, object] = {}
        self._param_tree_sigs: dict[str, tuple] = {}
        self._state_lock = threading.Lock()
        self._shape_compile_locks: dict[object, threading.Lock] = {}
        self._post_first_gradient_hook: Callable[[], None] | None = None
        self._compile_key = jax.random.PRNGKey(0)
        self._tls = threading.local()
        for model_name in self.presets:
            model_family = alphafold_model_family(model_name)
            self.model_families[model_name] = model_family
            self.model_family_models.setdefault(model_family, model_name)
            self._alphafold_runner(model_family, resolve_subbatch_size(4, self.subbatch_size, fast_kernels=self.fast_kernels, attention_backend=self.attention_backend))
        loaded_parameters = load_alphafold_model_parameters(
            self.presets,
            data_dir,
            fuse=True,
            loader=af_data.get_model_haiku_params,
        )
        for model_name in self.presets:
            model_parameters = loaded_parameters[model_name]
            self.model_parameters[model_name] = model_parameters
            p_leaves, p_treedef = jax.tree_util.tree_flatten(model_parameters)
            self._param_tree_sigs[model_name] = (p_treedef, tuple((getattr(leaf, 'shape', None), str(getattr(leaf, 'dtype', type(leaf)))) for leaf in p_leaves))
        self.prediction_compile_cache = CompiledModelCache(max_cache_size)
        self.gradient_compile_cache = CompiledModelCache(max_cache_size)
        self.prediction_executables = CompiledModelCache(max_cache_size)
        self._compiled_grad_exec_keys = CompiledModelCache(max_cache_size * 4)
        self._grad_static_pack_cache: OrderedDict = OrderedDict()
        self._pred_static_pack_cache: OrderedDict = OrderedDict()
        self.shape_attention_backend: dict = {}
        self.shape_subbatch_size: dict = {}
        self.prediction_shape_subbatch: dict = {}
        self.executed_lengths: set = set()
        self.last_attention_backend = self.attention_backend
        self.last_subbatch_size: int | None | str = self.subbatch_size

    def _static_no_dropout(self, dropout: bool | None=None, *, is_validation: bool | None=None) -> bool:
        validation_mode = self.is_validation if is_validation is None else bool(is_validation)
        effective_dropout = getattr(self, 'dropout', True) if dropout is None else bool(dropout)
        return bool(self.fast_kernels and validation_mode and not bool(effective_dropout))

    def _prediction_base_shape_key(
        self,
        model: str,
        padded_residue_count: int,
        *,
        num_recycle: int,
        target_flexibility: float,
        large_complex_initialization: bool,
        static_no_dropout: bool,
    ) -> tuple:
        return (self.model_families[model], padded_residue_count, self.multi_chain_binders, num_recycle, target_flexibility, large_complex_initialization, self.fast_kernels, self.is_validation, bool(static_no_dropout))

    def _prediction_shape_key(
        self,
        model: str,
        padded_residue_count: int,
        *,
        num_recycle: int,
        target_flexibility: float,
        large_complex_initialization: bool,
        static_no_dropout: bool,
        subbatch_size: int | None | str = 'auto',
    ) -> tuple:
        if subbatch_size == 'auto':
            base_key = self._prediction_base_shape_key(model, padded_residue_count, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization, static_no_dropout=static_no_dropout)
            learned = getattr(self, 'prediction_shape_subbatch', {})
            if base_key in learned:
                subbatch = learned[base_key]
            else:
                subbatch = resolve_subbatch_size(padded_residue_count, self.subbatch_size, fast_kernels=self.fast_kernels, attention_backend=self.attention_backend, is_inference=True)
        else:
            subbatch = subbatch_size
        return (self.model_families[model], padded_residue_count, subbatch, self.multi_chain_binders, num_recycle, target_flexibility, large_complex_initialization, self.fast_kernels, self.is_validation, bool(static_no_dropout))

    def has_in_memory_prediction_shape(
        self,
        model: str,
        padded_residue_count: int,
        *,
        num_recycle: int | None=None,
        target_flexibility: float | None=None,
        large_complex_initialization: bool | None=None,
        dropout: bool | None=None,
    ) -> bool:
        with self._state_lock:
            nr = self.num_recycle if num_recycle is None else num_recycle
            tf = self.target_flexibility if target_flexibility is None else target_flexibility
            lci = self.large_complex_initialization if large_complex_initialization is None else large_complex_initialization
            static_no_dropout = self._static_no_dropout(dropout)
            base_key = self._prediction_base_shape_key(
                model, padded_residue_count,
                num_recycle=nr, target_flexibility=tf,
                large_complex_initialization=lci, static_no_dropout=static_no_dropout,
            )
            execs = getattr(self, 'prediction_executables', None)
            if execs is None or not hasattr(execs, 'compiled_functions'):
                return False
            return any(
                k[0] == base_key and (self.subbatch_size == 'auto' or getattr(entry, 'subbatch', self.subbatch_size) == self.subbatch_size)
                for k, entry in execs.compiled_functions.items()
            )

    def _shape_lock(self, shape_key: object) -> threading.Lock:
        with self._state_lock:
            lock = self._shape_compile_locks.get(shape_key)
            if lock is None:
                lock = threading.Lock()
                self._shape_compile_locks[shape_key] = lock
            return lock

    def set_post_first_gradient_hook(self, callback: Callable[[], None] | None) -> None:
        with self._state_lock:
            self._post_first_gradient_hook = callback

    def _fire_post_first_gradient_hook(self) -> None:
        with self._state_lock:
            callback = self._post_first_gradient_hook
            self._post_first_gradient_hook = None
        if callback is not None:
            try:
                callback()
            except Exception as exc:
                print(f'post-first-gradient hook failed ({exc})', flush=True)

    def subbatch_ladder(self, residue_total: int | None=None, attention_backend: str | None=None) -> tuple:
        if self.subbatch_size != 'auto':
            return (self.subbatch_size,)
        if residue_total is not None:
            initial = resolve_subbatch_size(residue_total, 'auto', fast_kernels=self.fast_kernels, attention_backend=attention_backend or self.attention_backend)
            if initial is not None:
                return tuple(step for step in SUBBATCH_LADDER if step is not None and step <= initial) or (initial,)
        return SUBBATCH_LADDER

    def _alphafold_runner(self, model_family: tuple, subbatch_size: int | None, attention_backend: str | None=None, *, intermediate_recycle: bool=False, is_validation: bool | None=None, empty_extra_msa: bool | None=None, static_no_dropout: bool | None=None) -> af_model.RunModel:
        attention_backend = attention_backend or self.attention_backend
        validation_mode = self.is_validation if is_validation is None else bool(is_validation)
        # AlphaFoldDesignModel always feeds alphafold_input_features(), whose extra_msa_mask is all-zero.
        skip_empty_extra = self.fast_kernels if empty_extra_msa is None else bool(empty_extra_msa)
        if static_no_dropout is None:
            use_static_no_dropout = self._static_no_dropout(is_validation=validation_mode)
        else:
            use_static_no_dropout = bool(static_no_dropout and self.fast_kernels and validation_mode)
        effective_remat = False if intermediate_recycle else self.use_remat
        runner_key = model_family, subbatch_size, attention_backend, self.use_cueq, effective_remat, self.fast_kernels, validation_mode, intermediate_recycle, skip_empty_extra, use_static_no_dropout
        with self._state_lock:
            alphafold_runner = self.alphafold_runners.get(runner_key)
        if alphafold_runner is None:
            model_name = self.model_family_models[model_family]
            use_multimer = 'multimer' in model_name
            model_config = copy.deepcopy(af_config.model_config(model_name))
            model_config.model.global_config.use_dgram = False
            model_config.model.global_config.use_remat = effective_remat
            model_config.model.global_config.bfloat16 = True
            model_config.model.global_config.subbatch_size = subbatch_size
            model_config.model.global_config.attention_backend = attention_backend
            model_config.model.global_config.use_cueq = self.use_cueq
            model_config.model.global_config.fast_kernels = self.fast_kernels
            model_config.model.global_config.validation_mode = validation_mode
            model_config.model.global_config.empty_extra_msa = skip_empty_extra
            model_config.model.global_config.deterministic = use_static_no_dropout
            model_config.model.num_recycle = 0
            if self.fast_kernels:
                heads = model_config.model.heads
                if 'masked_msa' in heads:
                    heads.masked_msa.weight = 0.0
                if intermediate_recycle:
                    for head_name in ('distogram', 'predicted_lddt', 'predicted_aligned_error', 'experimentally_resolved'):
                        if head_name in heads:
                            heads[head_name].weight = 0.0
                elif validation_mode:
                    for head_name in ('distogram', 'experimentally_resolved'):
                        if head_name in heads:
                            heads[head_name].weight = 0.0
            alphafold_runner = af_model.RunModel(model_config, params=None, use_multimer=use_multimer)
            with self._state_lock:
                self.alphafold_runners.setdefault(runner_key, alphafold_runner)
                alphafold_runner = self.alphafold_runners[runner_key]
        return alphafold_runner

    @staticmethod
    def _is_legacy_uint32_key(value) -> bool:
        return isinstance(value, jax.Array) and getattr(value, 'dtype', None) == jnp.uint32

    @property
    def key(self):
        return self._key

    @key.setter
    def key(self, value) -> None:
        cpu_dev = getattr(self, '_cpu_key_device', None)
        if cpu_dev is not None and value is not None and self._is_legacy_uint32_key(value):
            self._key = jax.device_put(value, cpu_dev)
        else:
            self._key = value

    def _device_call_key(self, compile_only: bool) -> Array:
        key = self._key
        if compile_only:
            is_typed = key is not None and not self._is_legacy_uint32_key(key)
            if is_typed:
                try:
                    base = jax.random.key(0, impl=jax.random.key_impl(key))
                except Exception:
                    base = jax.random.key(0)
            else:
                base = self._compile_key
            if key is not None and (is_typed or getattr(self, '_cpu_key_device', None) is None) and getattr(key, '_committed', False):
                try:
                    sharding = getattr(key, 'sharding', None)
                    return jax.device_put(base, sharding if sharding is not None else next(iter(key.devices())))
                except Exception:
                    pass
            return base
        if getattr(self, '_cpu_key_device', None) is not None and key is not None and self._is_legacy_uint32_key(key):
            return jnp.asarray(np.asarray(key))
        return key

    def _sample_design_model(self) -> str:
        self._key, model_random_key = jax.random.split(self._key)
        return self.models[int(jax.random.randint(model_random_key, (), 0, len(self.models)))]

    def _resolve_model_name(self, model: str | None, *, compile_only: bool=False) -> str:
        if model is None:
            if compile_only:
                return self.models[0]
            lock = getattr(self, '_state_lock', None)
            if lock is not None:
                with lock:
                    return self._sample_design_model()
            return self._sample_design_model()
        if model not in self.model_families:
            raise KeyError(f'model {model!r} not in the AlphaFold model pool {self.presets}')
        return model

    def _compiled_complex_prediction(self, model: str, padded_length: int, *, num_recycle: int | None=None, target_flexibility: float | None=None, large_complex_initialization: bool | None=None, static_no_dropout: bool | None=None, subbatch_size: int | None | str='auto') -> Callable:
        model_family = self.model_families[model]
        num_recycle = self.num_recycle if num_recycle is None else num_recycle
        target_flexibility = self.target_flexibility if target_flexibility is None else target_flexibility
        large_complex_initialization = self.large_complex_initialization if large_complex_initialization is None else large_complex_initialization
        use_static_no_dropout = self._static_no_dropout() if static_no_dropout is None else bool(static_no_dropout and self.fast_kernels and self.is_validation)
        if subbatch_size == 'auto':
            effective_subbatch = resolve_subbatch_size(padded_length, self.subbatch_size, fast_kernels=self.fast_kernels, attention_backend=self.attention_backend, is_inference=True)
        else:
            effective_subbatch = subbatch_size
        cache_key = self._prediction_shape_key(model, padded_length, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization, static_no_dropout=use_static_no_dropout, subbatch_size=effective_subbatch)
        with self._state_lock:
            compiled_prediction = self.prediction_compile_cache.get(cache_key)
        if compiled_prediction is None:
            alphafold_runner = self._alphafold_runner(model_family, effective_subbatch, static_no_dropout=use_static_no_dropout)
            recycle_runner = self._alphafold_runner(model_family, effective_subbatch, intermediate_recycle=True, static_no_dropout=use_static_no_dropout) if (self.fast_kernels and num_recycle > 0) else None
            # Scoped to CUDA validation (measured 34-40% cold compile speedup; Metal kept on unrolled path until validated).
            scan_recycles = bool(self.fast_kernels and self.is_validation and num_recycle >= 2 and not _apple.is_metal_backend())
            in_jit_align = bool(self.fast_kernels)
            cyclic_offset_mode = self.cyclic_offset_mode
            amino_acid_bias = self.amino_acid_bias
            def predict_complex_arrays(model_parameters: Array, key: Array, sequence: Array, atoms: Array, atom_mask: Array, residue_index: Array, asym_id: Array, entity_id: Array, interface_asym_id: Array, seq_mask: Array, flags: Array, dropout: Array, softmax_weight: Array, one_hot_weight: Array, temperature: Array, logit_scale: Array):
                sequence_features, sequence_profile = prepare_design_sequence_features(sequence, flags, softmax_weight, one_hot_weight, temperature, logit_scale, amino_acid_bias)
                model_inputs = alphafold_input_features(sequence_features, sequence_profile, atoms, atom_mask, residue_index, asym_id, seq_mask, flags, dropout, cyclic_offset_mode, entity_id, target_flexibility, large_complex_initialization)
                alphafold_outputs = recycled_alphafold_outputs(alphafold_runner, model_parameters, key, model_inputs, num_recycle, recycle_runner=recycle_runner, scan_recycles=scan_recycles)
                predicted_atom_positions = alphafold_outputs['structure_module']['final_atom_positions'].astype(jnp.float16)
                predicted_atom_mask = alphafold_outputs['structure_module']['final_atom_mask'].astype(bool)
                if in_jit_align:
                    predicted_atom_positions = align_prediction_to_target_template(predicted_atom_positions, predicted_atom_mask, atoms, atom_mask, flags)
                return predicted_atom_positions, predicted_atom_mask, alphafold_prediction_metrics(alphafold_outputs, seq_mask, interface_asym_id)
            compiled_prediction = jax.jit(predict_complex_arrays)
            with self._state_lock:
                existing = self.prediction_compile_cache.get(cache_key)
                if existing is not None:
                    compiled_prediction = existing
                else:
                    self.prediction_compile_cache.set(cache_key, compiled_prediction)
        return compiled_prediction

    @staticmethod
    def predicted_length_for_chains(
        binder_chain_lengths: tuple[int, ...],
        target_length: int = 0,
        *,
        bucket_size: int = DEFAULT_LENGTH_BUCKET,
        target_pad_length: int = 0,
        binder_chain_designed: tuple[bool, ...] | None = None,
    ) -> int:
        """Exact padded residue count compiled by _predict_complex for given raw chain lengths."""
        bucket = max(1, int(bucket_size))
        if not target_pad_length:
            return padded_prediction_length(sum(int(cl) for cl in binder_chain_lengths) + int(target_length), bucket)
        designed_flags = (
            tuple(bool(flag) for flag in binder_chain_designed)
            if binder_chain_designed is not None and len(binder_chain_designed) == len(binder_chain_lengths)
            else (True,) * len(binder_chain_lengths)
        )
        designed_lens = [int(cl) for cl, is_des in zip(binder_chain_lengths, designed_flags) if is_des]
        held_lens = [int(cl) for cl, is_des in zip(binder_chain_lengths, designed_flags) if not is_des]
        non_designed_total = sum(max(cl, int(target_pad_length)) for cl in held_lens)
        if target_length:
            non_designed_total += max(int(target_length), int(target_pad_length))
        if bucket > 1 and len(designed_lens) == 1:
            return padded_prediction_length(designed_lens[0] + non_designed_total, bucket)
        designed_total = sum(
            padded_prediction_length(cl, bucket) if bucket > 1 else cl
            for cl in designed_lens
        )
        return padded_prediction_length(designed_total + non_designed_total, bucket)

    def _effective_length_bucket_size(self, real_len: int | None=None) -> int:
        if _apple.is_metal_backend() and (
            os.environ.get('TC2_METAL_LENGTH_BUCKET_SIZE', '').strip()
            or METAL_FIXED_LENGTH_BUCKET != METAL_DEFAULT_LENGTH_BUCKET
        ):
            varlen = getattr(self, 'variable_length', None)
            if varlen is None:
                varlen = bool(self.target_pad_length)
            return metal_length_bucket_size(real_len, variable_length=bool(varlen), base_bucket_size=self.length_bucket_size)
        return self.length_bucket_size

    def _pack_prediction_inputs(self, protein_complex: dict[str, Protein], model: str, bucket_size: int):
        chain_names = tuple(sorted(protein_complex))
        true_lengths = tuple(len(protein_complex[name]) for name in chain_names)
        raw_static_arrays = tuple(
            arr
            for name in chain_names
            for arr in (protein_complex[name].atoms, protein_complex[name].atom_mask, protein_complex[name].flags, protein_complex[name].residue_index)
        )
        cacheable = _is_cacheable_static_arrays(raw_static_arrays)
        model_family_kind = self.model_families[model][0]
        pack_key = (model_family_kind, bucket_size, self.target_pad_length, self.multi_chain_binders, chain_names, true_lengths, tuple(id(a) for a in raw_static_arrays)) if cacheable else None
        lock = getattr(self, '_state_lock', None)
        cache = self.__dict__.setdefault('_pred_static_pack_cache', OrderedDict()) if lock is None else None
        entry = None
        if cacheable:
            if lock is not None:
                with lock:
                    cache = self.__dict__.setdefault('_pred_static_pack_cache', OrderedDict())
                    entry = _lru_cache_get(cache, pack_key)
            else:
                entry = _lru_cache_get(cache, pack_key)
        if entry is not None:
            chain_lengths, residue_count, padded_residue_count, padding_length, atoms, atom_mask, flags, residue_index, asym_id, entity_id, interface_asym_id, seq_mask, seq_cache, _strong_refs = entry
            padded_seqs = []
            for name, chain_length in zip(chain_names, chain_lengths):
                raw_seq = protein_complex[name].sequence
                cached_seq = seq_cache.get(name) if lock is None else None
                if lock is not None:
                    with lock:
                        cached_seq = seq_cache.get(name)
                if cached_seq is not None and raw_seq is cached_seq[0]:
                    padded_seqs.append(cached_seq[1])
                else:
                    pad_amt = chain_length - int(raw_seq.shape[0])
                    padded_seq = jnp.pad(raw_seq, [[0, pad_amt], [0, 0]]) if pad_amt > 0 else raw_seq
                    if isinstance(raw_seq, jax.Array) and not isinstance(raw_seq, jax.core.Tracer):
                        if lock is not None:
                            with lock:
                                seq_cache[name] = (raw_seq, padded_seq)
                        else:
                            seq_cache[name] = (raw_seq, padded_seq)
                    padded_seqs.append(padded_seq)
            sequence = padded_seqs[0] if len(padded_seqs) == 1 else jnp.concatenate(padded_seqs, axis=0)
            if padding_length:
                sequence = jnp.pad(sequence, [[0, padding_length], [0, 0]])
            return chain_names, true_lengths, chain_lengths, residue_count, padded_residue_count, sequence, atoms, atom_mask, flags, residue_index, asym_id, entity_id, interface_asym_id, seq_mask
        padded_complex = padded_prediction_complex(protein_complex, bucket_size, self.target_pad_length) if self.target_pad_length else protein_complex
        chain_lengths = tuple(len(padded_complex[name]) for name in chain_names)
        residue_count = sum(chain_lengths)
        padded_residue_count = padded_prediction_length(residue_count, bucket_size)
        padding_length = padded_residue_count - residue_count
        chain_arrays = concatenate_chain_arrays(chain_names, padded_complex, 'sequence', 'atoms', 'atom_mask', 'flags', 'residue_index')
        sequence, atoms, atom_mask, flags, residue_index = chain_arrays['sequence'], chain_arrays['atoms'], chain_arrays['atom_mask'], chain_arrays['flags'], chain_arrays['residue_index']
        asym_id = residue_chain_ids(chain_lengths)
        entity_id = residue_entity_ids(chain_names, chain_lengths, self.multi_chain_binders)
        interface_asym_id = interface_asym_ids(chain_names, chain_lengths)
        seq_mask = real_residue_weights(flags)
        if model_family_kind == 'monomer' and len(chain_names) > 1:
            residue_index = monomer_chain_break_indices(chain_lengths, residue_index, seq_mask)
        if padding_length:
            sequence = jnp.pad(sequence, [[0, padding_length], [0, 0]])
            atoms = jnp.pad(atoms, [[0, padding_length], [0, 0], [0, 0]])
            atom_mask = jnp.pad(atom_mask, [[0, padding_length], [0, 0]])
            flags = jnp.pad(flags, [0, padding_length])
            residue_index = jnp.pad(residue_index, [0, padding_length])
            asym_id = jnp.pad(asym_id, [0, padding_length], constant_values=len(chain_names))
            entity_id = jnp.pad(entity_id, [0, padding_length], constant_values=len(chain_names))
            interface_asym_id = jnp.pad(interface_asym_id, [0, padding_length], constant_values=len(chain_names))
            seq_mask = jnp.pad(seq_mask, [0, padding_length])
        if cacheable:
            seq_cache = {
                name: (protein_complex[name].sequence, padded_complex[name].sequence)
                for name in chain_names
                if isinstance(protein_complex[name].sequence, jax.Array) and not isinstance(protein_complex[name].sequence, jax.core.Tracer)
            }
            new_entry = (chain_lengths, residue_count, padded_residue_count, padding_length, atoms, atom_mask, flags, residue_index, asym_id, entity_id, interface_asym_id, seq_mask, seq_cache, raw_static_arrays)
            if lock is not None:
                with lock:
                    cache = self.__dict__.setdefault('_pred_static_pack_cache', OrderedDict())
                    _lru_cache_set(cache, pack_key, new_entry)
            else:
                _lru_cache_set(cache, pack_key, new_entry)
        return chain_names, true_lengths, chain_lengths, residue_count, padded_residue_count, sequence, atoms, atom_mask, flags, residue_index, asym_id, entity_id, interface_asym_id, seq_mask

    def _pack_gradient_inputs(self, protein_states: ProteinStates, bucket_size: int):
        state_names = canonical_state_names(protein_states)
        chain_names = canonical_chain_names(protein_states, state_names)
        renamed_states = renamed_protein_states(protein_states, state_names, chain_names)
        raw_shape_parts = []
        raw_static_arrays = []
        raw_shared_sequences: dict[str, Array] = {}
        for s_name in sorted(renamed_states):
            comp = renamed_states[s_name]
            c_names = tuple(sorted(comp))
            raw_shape_parts.append((s_name, c_names, tuple(len(comp[c]) for c in c_names)))
            for c in c_names:
                p = comp[c]
                raw_static_arrays.extend((p.atoms, p.atom_mask, p.flags, p.residue_index))
        for comp in renamed_states.values():
            for c, p in comp.items():
                raw_shared_sequences.setdefault(c, p.sequence)
        raw_static_tuple = tuple(raw_static_arrays)
        cacheable = _is_cacheable_static_arrays(raw_static_tuple)
        pack_key = (bucket_size, self.target_pad_length, tuple(raw_shape_parts), tuple(id(a) for a in raw_static_tuple)) if cacheable else None
        lock = getattr(self, '_state_lock', None)
        cache = self.__dict__.setdefault('_grad_static_pack_cache', OrderedDict()) if lock is None else None
        entry = None
        if cacheable:
            if lock is not None:
                with lock:
                    cache = self.__dict__.setdefault('_grad_static_pack_cache', OrderedDict())
                    entry = _lru_cache_get(cache, pack_key)
            else:
                entry = _lru_cache_get(cache, pack_key)
        if entry is not None:
            complex_shapes, shared_chain_names, shared_chain_lengths, padded_static_chains, state_templates, seq_cache, _strong_refs = entry
            sequences: dict[str, Array] = {}
            for name in shared_chain_names:
                raw_seq = raw_shared_sequences[name]
                if lock is not None:
                    with lock:
                        cached_seq = seq_cache.get(name)
                else:
                    cached_seq = seq_cache.get(name)
                if cached_seq is not None and raw_seq is cached_seq[0]:
                    sequences[name] = cached_seq[1]
                else:
                    pad_amt = shared_chain_lengths[name] - int(raw_seq.shape[0])
                    padded_seq = jnp.pad(raw_seq, ((0, pad_amt), (0, 0))) if pad_amt > 0 else raw_seq
                    if isinstance(raw_seq, jax.Array) and not isinstance(raw_seq, jax.core.Tracer):
                        if lock is not None:
                            with lock:
                                seq_cache[name] = (raw_seq, padded_seq)
                        else:
                            seq_cache[name] = (raw_seq, padded_seq)
                    sequences[name] = padded_seq
            shared_chains = {name: Protein(sequence=sequences[name], **padded_static_chains[name]) for name in shared_chain_names}
            return state_names, chain_names, complex_shapes, shared_chain_names, shared_chains, sequences, state_templates
        padded_states = pad_design_chains(renamed_states, bucket_size, self.target_pad_length)
        complex_shapes = protein_state_shapes(padded_states)
        shared_chain_names, shared_chains = collect_shared_chains(padded_states)
        sequences = {name: shared_chains[name].sequence for name in shared_chain_names}
        state_templates = {state_name: concatenate_chain_arrays(state_chain_names, padded_states[state_name], 'atoms', 'atom_mask', 'flags', 'residue_index') for state_name, state_chain_names, _ in complex_shapes}
        if cacheable:
            shared_chain_lengths = {name: len(shared_chains[name]) for name in shared_chain_names}
            padded_static_chains = {
                name: {
                    'atoms': shared_chains[name].atoms,
                    'atom_mask': shared_chains[name].atom_mask,
                    'flags': shared_chains[name].flags,
                    'residue_index': shared_chains[name].residue_index,
                }
                for name in shared_chain_names
            }
            seq_cache = {
                name: (raw_shared_sequences[name], sequences[name])
                for name in shared_chain_names
                if isinstance(raw_shared_sequences[name], jax.Array) and not isinstance(raw_shared_sequences[name], jax.core.Tracer)
            }
            new_entry = (complex_shapes, shared_chain_names, shared_chain_lengths, padded_static_chains, state_templates, seq_cache, raw_static_tuple)
            if lock is not None:
                with lock:
                    cache = self.__dict__.setdefault('_grad_static_pack_cache', OrderedDict())
                    _lru_cache_set(cache, pack_key, new_entry)
            else:
                _lru_cache_set(cache, pack_key, new_entry)
        return state_names, chain_names, complex_shapes, shared_chain_names, shared_chains, sequences, state_templates

    @staticmethod
    def _grad_loss_signature(losses: dict[str, DesignLoss]) -> tuple:
        return tuple((name, losses[name].function, losses[name].required_states) for name in sorted(losses))

    def _grad_state_subbatch_sizes(self, complex_shapes: tuple, attention_backend: str, subbatch_size: int | None | str) -> tuple:
        return tuple(
            (state_name, resolve_subbatch_size(sum(chain_lengths), subbatch_size, fast_kernels=self.fast_kernels, attention_backend=attention_backend))
            for state_name, _, chain_lengths in complex_shapes
        )

    def _grad_compile_cache_key(self, model_family: tuple, complex_shapes: tuple, reference_shapes: tuple, losses: dict[str, DesignLoss], attention_backend: str, subbatch_size: int | None | str, *, num_recycle: int, target_flexibility: float, large_complex_initialization: bool) -> tuple:
        loss_signature = self._grad_loss_signature(losses)
        state_subbatch_sizes = self._grad_state_subbatch_sizes(complex_shapes, attention_backend, subbatch_size)
        return (model_family, complex_shapes, reference_shapes, loss_signature, state_subbatch_sizes, self.multi_chain_binders, num_recycle, target_flexibility, large_complex_initialization, attention_backend, self.fast_kernels)

    def _grad_exec_marker_key(self, grad_compile_key: tuple, model: str, gradient_arguments: tuple) -> tuple:
        return (grad_compile_key, _args_signature(self._param_tree_sigs.get(model), gradient_arguments[1:]))

    def prediction_padded_length(self, protein_complex: dict[str, Protein]) -> int:
        bucket_size = self._effective_length_bucket_size(sum(len(p) for p in protein_complex.values()))
        padded_complex = padded_prediction_complex(protein_complex, bucket_size, self.target_pad_length) if self.target_pad_length else protein_complex
        return padded_prediction_length(sum(len(p) for p in padded_complex.values()), bucket_size)

    def prediction_state_lengths(self, protein_states: ProteinStates) -> tuple[int, ...]:
        return tuple(self.prediction_padded_length(protein_states[name]) for name in sorted(protein_states))

    def predict(self, protein_states: ProteinStates, model: str | None=None, softmax_weight: float=1.0, one_hot_weight: float=1.0, temperature: float=0.01, logit_scale: float=2.0, compile_only: bool=False, compile_blocking: bool=True, dropout: bool | None=None) -> StructurePredictions:
        model = self._resolve_model_name(model, compile_only=compile_only)
        results: StructurePredictions = {}
        all_ready = True
        for name, protein_complex in protein_states.items():
            results[name] = self._predict_complex(protein_complex, model, softmax_weight, one_hot_weight, temperature, logit_scale, compile_only, compile_blocking, dropout=dropout)
            all_ready = all_ready and bool(getattr(self._tls, 'predict_compile_ready', True))
        self._tls.predict_compile_ready = all_ready
        return results

    def _predict_complex(self, protein_complex: dict[str, Protein], model: str, softmax_weight: float, one_hot_weight: float, temperature: float, logit_scale: float, compile_only: bool=False, compile_blocking: bool=True, dropout: bool | None=None) -> StructurePrediction:
        with accel.fast_kernels_context(self.fast_kernels):
            return self._predict_complex_in_context(protein_complex, model, softmax_weight, one_hot_weight, temperature, logit_scale, compile_only=compile_only, compile_blocking=compile_blocking, dropout=dropout)

    def _predict_complex_in_context(self, protein_complex: dict[str, Protein], model: str, softmax_weight: float, one_hot_weight: float, temperature: float, logit_scale: float, compile_only: bool=False, compile_blocking: bool=True, dropout: bool | None=None) -> StructurePrediction:
        with self._state_lock:
            num_recycle = self.num_recycle
            target_flexibility = self.target_flexibility
            large_complex_initialization = self.large_complex_initialization
            effective_dropout = self.dropout if dropout is None else bool(dropout)
            static_no_dropout = self._static_no_dropout(effective_dropout)
            call_key = self._device_call_key(compile_only)
        bucket_size = self._effective_length_bucket_size(sum(len(p) for p in protein_complex.values()))
        chain_names, true_lengths, chain_lengths, residue_count, padded_residue_count, sequence, atoms, atom_mask, flags, residue_index, asym_id, entity_id, interface_asym_id, seq_mask = self._pack_prediction_inputs(protein_complex, model, bucket_size)
        prediction_arguments = (self.model_parameters[model], call_key, sequence, atoms, atom_mask, residue_index, asym_id, entity_id, interface_asym_id, seq_mask, flags, jnp.asarray(effective_dropout), jnp.asarray(softmax_weight), jnp.asarray(one_hot_weight), jnp.asarray(temperature), jnp.asarray(logit_scale))
        pred_base_key = self._prediction_base_shape_key(model, padded_residue_count, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization, static_no_dropout=static_no_dropout)
        arg_sig = _args_signature(self._param_tree_sigs.get(model), prediction_arguments[1:])
        exec_key = (pred_base_key, arg_sig)

        def _cached_entry_locked() -> _CompiledPredictionEntry | None:
            entry = self.prediction_executables.get(exec_key)
            if entry is not None and self.subbatch_size != 'auto' and entry.subbatch != self.subbatch_size:
                return None
            return entry

        def _run_entry(entry: _CompiledPredictionEntry) -> tuple[Array, Array, dict]:
            out = entry.executable(*prediction_arguments)
            if not entry.fenced:
                jax.block_until_ready(out)
                with self._state_lock:
                    if self.prediction_executables.compiled_functions.get(exec_key) is entry:
                        entry.fenced = True
            return out

        def _check_oom(exc: Exception) -> None:
            if is_cuda_graph_launch_error(exc):
                raise RuntimeError(_format_cuda_graph_launch_diagnostic(exc)) from exc
            if not is_out_of_memory(exc):
                raise exc

        positions = mask = metrics = None
        failed_entry: _CompiledPredictionEntry | None = None
        last_oom: Exception | None = None

        # Lock-free steady-state cache hit path (zero nvidia-smi, zero compile lock).
        with self._state_lock:
            cached_entry = _cached_entry_locked()
        if cached_entry is not None:
            self._tls.predict_compile_ready = True
            if compile_only:
                return StructurePrediction(protein_complex=protein_complex, metrics={})
            try:
                positions, mask, metrics = _run_entry(cached_entry)
                self.last_subbatch_size = cached_entry.subbatch
            except Exception as predict_failure:
                _check_oom(predict_failure)
                failed_entry = cached_entry
                last_oom = predict_failure

        # Cold compile or OOM step-down serialized per base shape across all candidate subbatch widths.
        if positions is None:
            shape_lock = self._shape_lock(('predict', pred_base_key))
            if compile_only and not compile_blocking:
                if not shape_lock.acquire(blocking=False):
                    self._tls.predict_compile_ready = False
                    return StructurePrediction(protein_complex=protein_complex, metrics={})
            else:
                shape_lock.acquire()
            try:
                while positions is None:
                    with self._state_lock:
                        prediction_shape_subbatch = self.__dict__.setdefault('prediction_shape_subbatch', {})
                        current_entry = _cached_entry_locked()
                        learned_subbatch = prediction_shape_subbatch.get(pred_base_key, 'auto')
                    # Another thread may have installed a healthy replacement while we waited for shape_lock.
                    if current_entry is not None and current_entry is not failed_entry:
                        self._tls.predict_compile_ready = True
                        if compile_only:
                            return StructurePrediction(protein_complex=protein_complex, metrics={})
                        try:
                            positions, mask, metrics = _run_entry(current_entry)
                            self.last_subbatch_size = current_entry.subbatch
                            last_oom = None
                            break
                        except Exception as predict_failure:
                            _check_oom(predict_failure)
                            failed_entry = current_entry
                            last_oom = predict_failure
                            continue

                    def _subbatch_rank(sb: int | None) -> float:
                        return float('inf') if sb is None else float(sb)

                    # Evict the failed entry (if still resident) and build the candidate subbatch ladder.
                    if failed_entry is not None:
                        with self._state_lock:
                            if self.prediction_executables.compiled_functions.get(exec_key) is failed_entry:
                                self.prediction_executables.compiled_functions.pop(exec_key, None)
                        if self.subbatch_size == 'auto':
                            narrower = _narrower_subbatches(SUBBATCH_LADDER, failed_entry.subbatch)
                            if learned_subbatch != 'auto':
                                narrower = tuple(sb for sb in narrower if _subbatch_rank(sb) <= _subbatch_rank(learned_subbatch))
                            candidate_subbatches = narrower
                        else:
                            candidate_subbatches = ()
                        if not candidate_subbatches:
                            assert last_oom is not None
                            raise last_oom
                        _maybe_clear_metal_cache()
                        print(
                            f'{padded_residue_count} padded residues ran out of memory predicting at subbatch size '
                            f'{failed_entry.subbatch}; retrying with narrower subbatch size {candidate_subbatches[0]}',
                            flush=True,
                        )
                    elif self.subbatch_size != 'auto':
                        candidate_subbatches = (self.subbatch_size,)
                    elif learned_subbatch != 'auto':
                        candidate_subbatches = (learned_subbatch,) + _narrower_subbatches(SUBBATCH_LADDER, learned_subbatch)
                    else:
                        default_subbatch = resolve_subbatch_size(padded_residue_count, self.subbatch_size, fast_kernels=self.fast_kernels, attention_backend=self.attention_backend, is_inference=True)
                        candidate_subbatches = (default_subbatch,) + _narrower_subbatches(SUBBATCH_LADDER, default_subbatch)

                    def _record_monotonic_downgrade_locked(sb: int | None) -> None:
                        existing_sb = prediction_shape_subbatch.get(pred_base_key, 'auto')
                        if existing_sb == 'auto' or _subbatch_rank(sb) < _subbatch_rank(existing_sb):
                            prediction_shape_subbatch[pred_base_key] = sb

                    for idx, candidate_subbatch in enumerate(candidate_subbatches):
                        compiled_prediction = self._compiled_complex_prediction(model, padded_residue_count, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization, static_no_dropout=static_no_dropout, subbatch_size=candidate_subbatch)
                        prediction_shape = self._prediction_shape_key(model, padded_residue_count, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization, static_no_dropout=static_no_dropout, subbatch_size=candidate_subbatch)
                        try:
                            compiled_exec = None
                            with one_worker_compiles(prediction_shape, compile_blocking) as compiling:
                                if not compiling:
                                    if compile_only:
                                        self._tls.predict_compile_ready = False
                                        return StructurePrediction(protein_complex=protein_complex, metrics={})
                                else:
                                    compiled_exec = compiled_prediction.lower(*prediction_arguments).compile()
                            if compiled_exec is None and not compile_only:
                                # Nonblocking real inference when another process holds the cross-process compile lock:
                                # execute directly rather than returning an empty input placeholder.
                                positions, mask, metrics = compiled_prediction(*prediction_arguments)
                                jax.block_until_ready((positions, mask, metrics))
                                downgraded = self.subbatch_size == 'auto' and (failed_entry is not None or idx > 0)
                                if downgraded:
                                    with self._state_lock:
                                        _record_monotonic_downgrade_locked(candidate_subbatch)
                                self._tls.predict_compile_ready = False
                                self.last_subbatch_size = candidate_subbatch
                                last_oom = None
                                break
                            new_entry = _CompiledPredictionEntry(
                                executable=compiled_exec if callable(compiled_exec) else compiled_prediction,
                                subbatch=candidate_subbatch,
                                fenced=False,
                            )
                            downgraded = self.subbatch_size == 'auto' and (failed_entry is not None or idx > 0)
                            if compile_only:
                                with self._state_lock:
                                    self.prediction_executables.set(exec_key, new_entry)
                                    if downgraded:
                                        _record_monotonic_downgrade_locked(candidate_subbatch)
                                self._tls.predict_compile_ready = True
                                return StructurePrediction(protein_complex=protein_complex, metrics={})
                            positions, mask, metrics = new_entry.executable(*prediction_arguments)
                            jax.block_until_ready((positions, mask, metrics))
                            new_entry.fenced = True
                            with self._state_lock:
                                self.prediction_executables.set(exec_key, new_entry)
                                if downgraded:
                                    _record_monotonic_downgrade_locked(candidate_subbatch)
                            self._tls.predict_compile_ready = True
                            self.last_subbatch_size = candidate_subbatch
                            last_oom = None
                            break
                        except Exception as predict_failure:
                            _check_oom(predict_failure)
                            positions = mask = metrics = None
                            last_oom = predict_failure
                            if idx + 1 < len(candidate_subbatches):
                                _maybe_clear_metal_cache()
                                print(
                                    f'{padded_residue_count} padded residues ran out of memory predicting at subbatch size '
                                    f'{candidate_subbatch}; retrying with narrower subbatch size {candidate_subbatches[idx + 1]}',
                                    flush=True,
                                )
                                continue
                            raise
                    if last_oom is not None:
                        raise last_oom
            finally:
                shape_lock.release()
        positions, mask = positions[:residue_count], mask[:residue_count]
        metrics = {name: trim_prediction_padding(value, residue_count) for name, value in metrics.items()}
        if not self.fast_kernels:
            positions = align_prediction_to_target_template(positions, mask, atoms[:residue_count], atom_mask[:residue_count], flags[:residue_count])
        predicted_chain_arrays = split_residue_arrays_by_chain(chain_names, chain_lengths, atoms=positions, atom_mask=mask)
        predicted_complex = {name: protein_complex[name].replace(**{field: value[:true_length] for field, value in predicted_chain_arrays[name].items()}) for name, true_length in zip(chain_names, true_lengths)}
        if chain_lengths != true_lengths:
            metrics = trim_padded_metrics(metrics, real_residue_positions(chain_lengths, true_lengths))
        return StructurePrediction(protein_complex=predicted_complex, metrics=metrics)

    def _allow_cuda_chunked_fallback(self, max_query_length: int) -> bool:
        if _apple.is_metal_backend():
            return True
        from bindcraft import _accel_cuda
        if not _accel_cuda.is_cuda_backend() or max_query_length <= 256:
            return True
        if getattr(self, 'requested_attention_backend', None) == ATTENTION_FALLBACK_BACKEND:
            return True
        return os.environ.get('BC2_ALLOW_CUDA_CHUNKED_ATTENTION', '').strip().lower() in ('1', 'true', 'yes', 'on')

    def _fall_back_to_chunked(self, model: str, complex_shapes: tuple, reference_shapes: tuple, losses: dict[str, DesignLoss], gradient_arguments: tuple, shape_signature: tuple, residue_total: int, subbatch_size: int | None | str, reason: str, max_state_residues: int | None=None, *, num_recycle: int | None=None, target_flexibility: float | None=None, large_complex_initialization: bool | None=None) -> Callable:
        query_length = residue_total if max_state_residues is None else max_state_residues
        if not self._allow_cuda_chunked_fallback(query_length):
            raise RuntimeError(
                f'{self.attention_backend} attention {reason} at {residue_total} padded residues '
                f'(max state length {query_length}), and automatic CUDA BF16 query-chunking (chunk_size=256) '
                f'is disabled above 256 residues to prevent silent gradient divergence on CUDA 13. '
                f'Reduce complex size / workers_per_gpu, or opt in explicitly with '
                f'--set attention_backend=chunked or BC2_ALLOW_CUDA_CHUNKED_ATTENTION=1.'
            )
        print(f'{self.attention_backend} attention {reason} at {residue_total} padded residues; using the {ATTENTION_FALLBACK_BACKEND} route for this shape instead', flush=True)
        compiled_gradient = self._compiled_sequence_gradients(model, complex_shapes, reference_shapes, losses, ATTENTION_FALLBACK_BACKEND, subbatch_size, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization)
        compiled_gradient.lower(*gradient_arguments).compile()
        return compiled_gradient

    def _widest_shard_that_fits(self, model: str, complex_shapes: tuple, reference_shapes: tuple, losses: dict[str, DesignLoss], gradient_arguments: tuple, shape_signature: tuple, attention_backend: str, residue_total: int, max_state_residues: int | None=None, *, num_recycle: int | None=None, target_flexibility: float | None=None, large_complex_initialization: bool | None=None) -> tuple[Callable, str, int | None | str]:
        query_length = residue_total if max_state_residues is None else max_state_residues
        ladder = self.subbatch_ladder(residue_total, attention_backend)
        best_compiled: tuple[Callable, int | None | str, float | None] | None = None
        last_compile_oom: Exception | None = None
        for subbatch_size in ladder:
            compiled_gradient = self._compiled_sequence_gradients(model, complex_shapes, reference_shapes, losses, attention_backend, subbatch_size, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization)
            try:
                executable = compiled_gradient.lower(*gradient_arguments).compile()
            except Exception as compile_failure:
                if is_cuda_graph_launch_error(compile_failure):
                    raise RuntimeError(_format_cuda_graph_launch_diagnostic(compile_failure)) from compile_failure
                if not is_out_of_memory(compile_failure):
                    raise
                last_compile_oom = compile_failure
                _maybe_clear_metal_cache()
                print(f'{residue_total} padded residues ran out of memory compiling at subbatch size {subbatch_size}; trying a narrower shard', flush=True)
                continue
            claimed = executable_claimed_bytes(executable)
            if best_compiled is None or (claimed is not None and (best_compiled[2] is None or claimed < best_compiled[2])):
                best_compiled = (compiled_gradient, subbatch_size, claimed)
            if executable_fits(executable):
                return compiled_gradient, attention_backend, subbatch_size
            print(f'{residue_total} padded residues need more than this worker may allocate at subbatch size {subbatch_size}; trying a narrower shard', flush=True)
        if attention_backend == ATTENTION_FALLBACK_BACKEND:
            if best_compiled is not None:
                return best_compiled[0], attention_backend, best_compiled[1]
            assert last_compile_oom is not None
            raise last_compile_oom
        if not self._allow_cuda_chunked_fallback(query_length):
            if best_compiled is not None:
                return best_compiled[0], attention_backend, best_compiled[1]
            raise RuntimeError(
                f'{attention_backend} attention ran out of memory compiling at every subbatch size for {residue_total} '
                f'padded residues (max state length {query_length}), and automatic CUDA BF16 query-chunking is disabled '
                f'above 256 residues. Set BC2_ALLOW_CUDA_CHUNKED_ATTENTION=1 to opt in explicitly.'
            ) from last_compile_oom
        print(f'{self.attention_backend} attention needs more than this worker may allocate at every subbatch size at {residue_total} padded residues; using the {ATTENTION_FALLBACK_BACKEND} route for this shape instead', flush=True)
        return self._widest_shard_that_fits(model, complex_shapes, reference_shapes, losses, gradient_arguments, shape_signature, ATTENTION_FALLBACK_BACKEND, residue_total, query_length, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization)


    def _compiled_sequence_gradients(self, model: str, complex_shapes: tuple[tuple[str, tuple[str, ...], tuple[int, ...]], ...], reference_shapes: tuple[tuple[str, tuple[str, ...], tuple[int, ...]], ...], losses: dict[str, DesignLoss], attention_backend: str | None=None, subbatch_size: int | None | str='auto', *, num_recycle: int | None=None, target_flexibility: float | None=None, large_complex_initialization: bool | None=None) -> Callable:
        model_family = self.model_families[model]
        num_recycle = self.num_recycle if num_recycle is None else num_recycle
        target_flexibility = self.target_flexibility if target_flexibility is None else target_flexibility
        large_complex_initialization = self.large_complex_initialization if large_complex_initialization is None else large_complex_initialization
        attention_backend = attention_backend or self.attention_backend
        state_subbatch_sizes = self._grad_state_subbatch_sizes(complex_shapes, attention_backend, subbatch_size)
        cache_key = self._grad_compile_cache_key(model_family, complex_shapes, reference_shapes, losses, attention_backend, subbatch_size, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization)
        with self._state_lock:
            compiled_gradient = self.gradient_compile_cache.get(cache_key)
        if compiled_gradient is None:
            state_alphafold_runners = {state_name: self._alphafold_runner(model_family, sb, attention_backend, is_validation=False) for state_name, sb in state_subbatch_sizes}
            state_recycle_runners = {state_name: self._alphafold_runner(model_family, sb, attention_backend, intermediate_recycle=True, is_validation=False) for state_name, sb in state_subbatch_sizes} if (self.fast_kernels and num_recycle > 0) else {}
            multi_chain_binders = self.multi_chain_binders
            amino_acid_bias = self.amino_acid_bias
            cyclic_offset_mode = self.cyclic_offset_mode
            fast_kernels = self.fast_kernels
            def predict_complex_arrays(alphafold_runner: 'af_model.RunModel', recycle_runner: 'af_model.RunModel | None', model_parameters: Array, key: Array, chain_names: tuple[str, ...], chain_lengths: tuple[int, ...], sequence: Array, atoms: Array, atom_mask: Array, flags: Array, residue_index: Array, dropout: Array, softmax_weight: Array, one_hot_weight: Array, temperature: Array, logit_scale: Array):
                asym_id = residue_chain_ids(chain_lengths)
                entity_id = residue_entity_ids(chain_names, chain_lengths, multi_chain_binders)
                seq_mask = real_residue_weights(flags)
                sequence_features, sequence_profile = prepare_design_sequence_features(sequence, flags, softmax_weight, one_hot_weight, temperature, logit_scale, amino_acid_bias)
                model_residue_index = monomer_chain_break_indices(chain_lengths, residue_index, seq_mask) if model_family[0] == 'monomer' and len(chain_names) > 1 else residue_index
                model_inputs = alphafold_input_features(sequence_features, sequence_profile, atoms, atom_mask, model_residue_index, asym_id, seq_mask, flags, dropout, cyclic_offset_mode, entity_id, target_flexibility, large_complex_initialization)
                alphafold_outputs = recycled_alphafold_outputs(alphafold_runner, model_parameters, key, model_inputs, num_recycle, recycle_runner=recycle_runner, scan_recycles=False)
                predicted_atom_positions = alphafold_outputs['structure_module']['final_atom_positions'].astype(jnp.float16)
                predicted_atom_mask = alphafold_outputs['structure_module']['final_atom_mask'].astype(bool)
                metrics = alphafold_prediction_metrics(alphafold_outputs, seq_mask, interface_asym_ids(chain_names, chain_lengths))
                predicted_atom_positions = align_prediction_to_target_template(predicted_atom_positions, predicted_atom_mask, atoms, atom_mask, flags)
                input_chain_arrays = split_residue_arrays_by_chain(chain_names, chain_lengths, sequence=sequence, atoms=atoms, atom_mask=atom_mask, flags=flags, residue_index=residue_index)
                predicted_chain_arrays = split_residue_arrays_by_chain(chain_names, chain_lengths, atoms=predicted_atom_positions, atom_mask=predicted_atom_mask)
                input_complex = {name: Protein(**input_chain_arrays[name]) for name in chain_names}
                protein_complex = {name: input_complex[name].replace(**predicted_chain_arrays[name]) for name in chain_names}
                return input_complex, protein_complex, predicted_atom_positions, predicted_atom_mask, metrics
            def sequence_design_loss(model_parameters: Array, key: Array, sequences: dict[str, Array], state_templates: dict[str, dict[str, Array]], reference_templates: dict[str, dict[str, Array]], weights: dict[str, Array], frozen_interfaces: dict[str, dict[str, Array]], dropout: Array, softmax_weight: Array, one_hot_weight: Array, temperature: Array, logit_scale: Array):
                protein_states: ProteinStates = {}
                predictions: StructurePredictions = {}
                prediction_arrays: dict[str, tuple[Array, Array, dict]] = {}
                for state_name, state_chain_names, chain_lengths in complex_shapes:
                    template = state_templates[state_name]
                    original_complex, predicted_complex, predicted_atom_positions, predicted_atom_mask, metrics = predict_complex_arrays(state_alphafold_runners[state_name], state_recycle_runners.get(state_name), model_parameters, key, state_chain_names, chain_lengths, jnp.concatenate([sequences[chain_name] for chain_name in state_chain_names], axis=0), template['atoms'], template['atom_mask'], template['flags'], template['residue_index'], dropout, softmax_weight, one_hot_weight, temperature, logit_scale)
                    protein_states[state_name] = original_complex
                    predictions[state_name] = StructurePrediction(protein_complex=predicted_complex, metrics=dict(metrics))
                    prediction_arrays[state_name] = predicted_atom_positions, predicted_atom_mask, metrics
                loss_predictions = dict(predictions)
                for state_name, state_chain_names, chain_lengths in reference_shapes:
                    template = reference_templates[state_name]
                    chain_arrays = split_residue_arrays_by_chain(state_chain_names, chain_lengths, sequence=jnp.concatenate([sequences[name] for name in state_chain_names], axis=0), atoms=template['atoms'], atom_mask=template['atom_mask'], flags=template['flags'], residue_index=template['residue_index'])
                    loss_predictions[state_name] = StructurePrediction(protein_complex={name: Protein(**chain_arrays[name]) for name in state_chain_names}, metrics={'plddt': template['plddt']})
                weighted_losses = {name: weights[name] * entry.function(protein_states, loss_predictions, **frozen_interfaces.get(name, {})) for name, entry in losses.items()}
                total_loss = sum(weighted_losses.values()) if weighted_losses else jnp.asarray(0.0)
                for name, entry in losses.items():
                    for state_name in (entry.required_states or prediction_arrays.keys()) & prediction_arrays.keys():
                        metrics = prediction_arrays[state_name][2]
                        if name in metrics:
                            raise ValueError(f'loss {name!r} would overwrite an existing metric on {state_name!r}')
                        metrics[name] = weighted_losses[name]
                if fast_kernels:
                    for state_name in prediction_arrays:
                        prediction_arrays[state_name][2].pop('distogram', None)
                return total_loss, prediction_arrays
            compiled_gradient = jax.jit(jax.value_and_grad(sequence_design_loss, argnums=2, has_aux=True))
            with self._state_lock:
                existing = self.gradient_compile_cache.get(cache_key)
                if existing is not None:
                    compiled_gradient = existing
                else:
                    self.gradient_compile_cache.set(cache_key, compiled_gradient)
        return compiled_gradient

    def sequence_gradients(self, protein_states: ProteinStates, losses: dict[str, DesignLoss], model: str | None=None, softmax_weight: float=1.0, one_hot_weight: float=0.0, temperature: float=1.0, logit_scale: float=2.0, reference_predictions: StructurePredictions | None=None, compile_only: bool=False, compile_blocking: bool=True) -> tuple[StructurePredictions, dict[str, Array], Array]:
        with accel.fast_kernels_context(self.fast_kernels):
            return self._sequence_gradients_in_context(protein_states, losses, model=model, softmax_weight=softmax_weight, one_hot_weight=one_hot_weight, temperature=temperature, logit_scale=logit_scale, reference_predictions=reference_predictions, compile_only=compile_only, compile_blocking=compile_blocking)

    def _sequence_gradients_in_context(self, protein_states: ProteinStates, losses: dict[str, DesignLoss], model: str | None=None, softmax_weight: float=1.0, one_hot_weight: float=0.0, temperature: float=1.0, logit_scale: float=2.0, reference_predictions: StructurePredictions | None=None, compile_only: bool=False, compile_blocking: bool=True) -> tuple[StructurePredictions, dict[str, Array], Array]:
        model = self._resolve_model_name(model, compile_only=compile_only)
        with self._state_lock:
            num_recycle = self.num_recycle
            target_flexibility = self.target_flexibility
            large_complex_initialization = self.large_complex_initialization
            dropout = self.dropout
            call_key = self._device_call_key(compile_only)
        _, original_shared_chains = collect_shared_chains(protein_states)
        max_raw_state_len = max((sum(len(p) for p in comp.values()) for comp in protein_states.values()), default=0)
        bucket_size = self._effective_length_bucket_size(max_raw_state_len)
        state_names, chain_names, complex_shapes, shared_chain_names, shared_chains, sequences, state_templates = self._pack_gradient_inputs(protein_states, bucket_size)
        metric_source_names = {renamed_loss_name(name, state_names): name for name in losses}
        losses = renamed_state_losses(losses, state_names)
        state_source_names = {canonical: name for name, canonical in state_names.items()}
        chain_source_names = {canonical: name for name, canonical in chain_names.items()}
        if reference_predictions:
            reference_states = {state_names.get(state, state): {chain_names.get(name, name): protein.padded_to(len(shared_chains[chain_names.get(name, name)])) for name, protein in prediction.protein_complex.items() if chain_names.get(name, name) in shared_chains} for state, prediction in reference_predictions.items()}
            reference_states = {state: protein_complex for state, protein_complex in reference_states.items() if protein_complex}
            reference_shapes = protein_state_shapes(reference_states)
            reference_confidence = {state_names.get(state, state): prediction for state, prediction in reference_predictions.items()}
            reference_templates = {state_name: {**concatenate_chain_arrays(state_chain_names, reference_states[state_name], 'atoms', 'atom_mask', 'flags', 'residue_index'), 'plddt': reference_state_confidence(reference_confidence[state_name], chain_names, shared_chains, state_chain_names)} for state_name, state_chain_names, _ in reference_shapes}
        else:
            reference_shapes = ()
            reference_templates = {}
        weights = {name: jnp.asarray(entry.weight, dtype=jnp.float32) for name, entry in losses.items()}
        frozen_interfaces = frozen_interface_arguments(losses, shared_chains)
        shape_signature = (self.model_families[model], complex_shapes, reference_shapes, self.multi_chain_binders, num_recycle, target_flexibility, large_complex_initialization, self.fast_kernels)
        residue_total = sum(sum(chain_lengths) for _, _, chain_lengths in complex_shapes)
        max_state_residues = max((sum(chain_lengths) for _, _, chain_lengths in complex_shapes), default=0)
        with self._state_lock:
            cached_backend = self.shape_attention_backend.get(shape_signature)
            cached_subbatch = self.shape_subbatch_size.get(shape_signature)
        attention_backend = cached_backend if cached_backend is not None else self.attention_backend
        subbatch_size = cached_subbatch if cached_backend is not None else self.subbatch_ladder(residue_total, attention_backend)[0]
        model_family = self.model_families[model]
        grad_compile_key = self._grad_compile_cache_key(model_family, complex_shapes, reference_shapes, losses, attention_backend, subbatch_size, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization)
        with self._state_lock:
            has_grad_compile_entry = self.gradient_compile_cache.get(grad_compile_key) is not None
        compiled_sequence_gradients = self._compiled_sequence_gradients(model, complex_shapes, reference_shapes, losses, attention_backend, subbatch_size, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization)
        gradient_arguments = (self.model_parameters[model], call_key, sequences, state_templates, reference_templates, weights, frozen_interfaces, jnp.asarray(dropout), jnp.asarray(softmax_weight), jnp.asarray(one_hot_weight), jnp.asarray(temperature), jnp.asarray(logit_scale))
        grad_exec_key = self._grad_exec_marker_key(grad_compile_key, model, gradient_arguments)
        with self._state_lock:
            grad_already_compiled = cached_backend is not None and has_grad_compile_entry and self._compiled_grad_exec_keys.get(grad_exec_key) is not None
        compile_ready = grad_already_compiled
        if not grad_already_compiled:
            with self._shape_lock(('grad', shape_signature)):
                with self._state_lock:
                    cached_backend = self.shape_attention_backend.get(shape_signature)
                    cached_subbatch = self.shape_subbatch_size.get(shape_signature)
                    if cached_backend is not None:
                        grad_compile_key = self._grad_compile_cache_key(model_family, complex_shapes, reference_shapes, losses, cached_backend, cached_subbatch, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization)
                        grad_exec_key = self._grad_exec_marker_key(grad_compile_key, model, gradient_arguments)
                        grad_already_compiled = self.gradient_compile_cache.get(grad_compile_key) is not None and self._compiled_grad_exec_keys.get(grad_exec_key) is not None
                    else:
                        grad_already_compiled = False
                if grad_already_compiled:
                    attention_backend = cached_backend
                    subbatch_size = cached_subbatch
                    compiled_sequence_gradients = self._compiled_sequence_gradients(model, complex_shapes, reference_shapes, losses, attention_backend, subbatch_size, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization)
                    compile_ready = True
                elif cached_backend is not None:
                    attention_backend = cached_backend
                    subbatch_size = cached_subbatch
                    compiled_sequence_gradients = self._compiled_sequence_gradients(model, complex_shapes, reference_shapes, losses, attention_backend, subbatch_size, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization)
                    if compile_only:
                        with one_worker_compiles((shape_signature, tuple(sorted(losses))), compile_blocking) as compiling:
                            if compiling:
                                compiled_sequence_gradients.lower(*gradient_arguments).compile()
                                with self._state_lock:
                                    self._compiled_grad_exec_keys.set(grad_exec_key, True)
                                compile_ready = True
                else:
                    with one_worker_compiles((shape_signature, tuple(sorted(losses))), compile_blocking) as compiling:
                        if compiling:
                            compiled_sequence_gradients, attention_backend, subbatch_size = self._widest_shard_that_fits(model, complex_shapes, reference_shapes, losses, gradient_arguments, shape_signature, attention_backend, residue_total, max_state_residues, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization)
                            grad_compile_key = self._grad_compile_cache_key(model_family, complex_shapes, reference_shapes, losses, attention_backend, subbatch_size, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization)
                            grad_exec_key = self._grad_exec_marker_key(grad_compile_key, model, gradient_arguments)
                            with self._state_lock:
                                self.shape_attention_backend[shape_signature] = attention_backend
                                self.shape_subbatch_size[shape_signature] = subbatch_size
                                self._compiled_grad_exec_keys.set(grad_exec_key, True)
                            compile_ready = True
        self._tls.grad_compile_ready = compile_ready
        if compile_only:
            return {}, {}, jnp.asarray(0.0)
        self.last_attention_backend = attention_backend
        self.last_subbatch_size = subbatch_size
        exec_fence_key = (shape_signature, residue_total)
        try:
            (design_loss, prediction_arrays), shared_chain_gradients = compiled_sequence_gradients(*gradient_arguments)
            with self._state_lock:
                self._compiled_grad_exec_keys.set(grad_exec_key, True)
            if exec_fence_key not in self.executed_lengths:
                jax.block_until_ready(((design_loss, prediction_arrays), shared_chain_gradients))
                self.executed_lengths.add(exec_fence_key)
            self._fire_post_first_gradient_hook()
        except Exception as gradient_failure:
            if is_cuda_graph_launch_error(gradient_failure):
                raise RuntimeError(_format_cuda_graph_launch_diagnostic(gradient_failure)) from gradient_failure
            if not is_out_of_memory(gradient_failure):
                raise
            last_oom: Exception = gradient_failure
            recovered = False
            narrower_subbatches = _narrower_subbatches(
                self.subbatch_ladder(residue_total, attention_backend),
                subbatch_size,
            )
            for candidate_subbatch in narrower_subbatches:
                _maybe_clear_metal_cache()
                print(
                    f'{residue_total} padded residues ran out of memory executing at subbatch size '
                    f'{subbatch_size}; retrying with narrower subbatch size {candidate_subbatch}',
                    flush=True,
                )
                try:
                    candidate_compiled = self._compiled_sequence_gradients(
                        model, complex_shapes, reference_shapes, losses,
                        attention_backend, candidate_subbatch,
                        num_recycle=num_recycle, target_flexibility=target_flexibility,
                        large_complex_initialization=large_complex_initialization,
                    )
                    (design_loss, prediction_arrays), shared_chain_gradients = candidate_compiled(*gradient_arguments)
                    jax.block_until_ready(((design_loss, prediction_arrays), shared_chain_gradients))
                except Exception as retry_failure:
                    if is_cuda_graph_launch_error(retry_failure):
                        raise RuntimeError(_format_cuda_graph_launch_diagnostic(retry_failure)) from retry_failure
                    if not is_out_of_memory(retry_failure):
                        raise
                    last_oom = retry_failure
                    subbatch_size = candidate_subbatch
                    continue
                compiled_sequence_gradients = candidate_compiled
                subbatch_size = candidate_subbatch
                grad_compile_key = self._grad_compile_cache_key(model_family, complex_shapes, reference_shapes, losses, attention_backend, subbatch_size, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization)
                grad_exec_key = self._grad_exec_marker_key(grad_compile_key, model, gradient_arguments)
                with self._state_lock:
                    self.shape_attention_backend[shape_signature] = attention_backend
                    self.shape_subbatch_size[shape_signature] = subbatch_size
                    self._compiled_grad_exec_keys.set(grad_exec_key, True)
                self.last_attention_backend = attention_backend
                self.last_subbatch_size = subbatch_size
                self.executed_lengths.add(exec_fence_key)
                self._fire_post_first_gradient_hook()
                recovered = True
                break
            if not recovered:
                if attention_backend == ATTENTION_FALLBACK_BACKEND:
                    raise last_oom
                _maybe_clear_metal_cache()
                chunked_subbatch = resolve_subbatch_size(residue_total, self.subbatch_size, fast_kernels=self.fast_kernels, attention_backend=ATTENTION_FALLBACK_BACKEND)
                compiled_sequence_gradients = self._fall_back_to_chunked(model, complex_shapes, reference_shapes, losses, gradient_arguments, shape_signature, residue_total, chunked_subbatch, 'ran out of memory despite fitting the check', max_state_residues, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization)
                try:
                    (design_loss, prediction_arrays), shared_chain_gradients = compiled_sequence_gradients(*gradient_arguments)
                    jax.block_until_ready(((design_loss, prediction_arrays), shared_chain_gradients))
                except Exception as fallback_failure:
                    if is_cuda_graph_launch_error(fallback_failure):
                        raise RuntimeError(_format_cuda_graph_launch_diagnostic(fallback_failure)) from fallback_failure
                    raise
                grad_compile_key = self._grad_compile_cache_key(model_family, complex_shapes, reference_shapes, losses, ATTENTION_FALLBACK_BACKEND, chunked_subbatch, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization)
                grad_exec_key = self._grad_exec_marker_key(grad_compile_key, model, gradient_arguments)
                with self._state_lock:
                    self.shape_attention_backend[shape_signature] = ATTENTION_FALLBACK_BACKEND
                    self.shape_subbatch_size[shape_signature] = chunked_subbatch
                    self._compiled_grad_exec_keys.set(grad_exec_key, True)
                self.last_attention_backend = ATTENTION_FALLBACK_BACKEND
                self.last_subbatch_size = chunked_subbatch
                self.executed_lengths.add(exec_fence_key)
                self._fire_post_first_gradient_hook()
        predictions: StructurePredictions = {}
        for canonical_state, canonical_chains, chain_lengths in complex_shapes:
            state_name = state_source_names[canonical_state]
            source_chains = tuple(chain_source_names[name] for name in canonical_chains)
            positions, mask, metrics = prediction_arrays[canonical_state]
            true_lengths = tuple(len(protein_states[state_name][name]) for name in source_chains)
            renamed_metrics = {metric_source_names.get(name, name): value for name, value in metrics.items()}
            if self.fast_kernels:
                predictions[state_name] = _LazyStructurePrediction.from_padded(protein_states[state_name], source_chains, canonical_chains, chain_lengths, true_lengths, positions, mask, renamed_metrics)
            else:
                predicted_chain_arrays = split_residue_arrays_by_chain(canonical_chains, chain_lengths, atoms=positions, atom_mask=mask)
                predicted_complex = {name: protein_states[state_name][name].replace(**{field: value[:true_length] for field, value in predicted_chain_arrays[canonical_chain].items()}) for name, canonical_chain, true_length in zip(source_chains, canonical_chains, true_lengths)}
                predictions[state_name] = StructurePrediction(protein_complex=predicted_complex, metrics=trim_padded_metrics(renamed_metrics, real_residue_positions(chain_lengths, true_lengths)) if chain_lengths != true_lengths else renamed_metrics)
        sequence_gradients = {chain_source_names[name]: shared_chain_gradients[name][:len(original_shared_chains[chain_source_names[name]])] for name in shared_chain_names}
        return predictions, sequence_gradients, design_loss
MULTIMER_POOL: tuple[str, ...] = tuple(f'model_{i}_multimer_v3' for i in range(1, 6))
MONOMER_POOL: tuple[str, ...] = ('model_1_ptm', 'model_2_ptm')
