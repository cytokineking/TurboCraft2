# Portions Copyright (c) 2026 Martin Pacesa, University of Zurich, and the BindCraft2 contributors (see LICENSES/BindCraft2-SAL.txt).
# Modifications and additions Copyright (c) 2026 Ariax Bio, LLC (see LICENSE).
# SPDX-License-Identifier: LicenseRef-BindCraft2-SAL AND LicenseRef-AriaxBio-SAL-1.0
import contextvars
import copy
import functools
import math
import platform
import re
import tempfile
import threading
import time
import warnings
import hashlib
import json
import os
from collections import OrderedDict
from collections.abc import Mapping, MutableMapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Callable
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from bindcraft import _apple, model_weights
from bindcraft.af.alphafold.common import confidence, residue_constants
from bindcraft.af.alphafold.model import config as af_config, data as af_data, model as af_model, modules as af_modules, prng as af_prng, utils as af_utils
from bindcraft.af import accel
from bindcraft.model_weights import load_alphafold_model_parameters
from bindcraft.prediction import DifferentiableProteinPredictor, CompiledModelCache, residue_chain_ids, concatenate_chain_arrays, collect_shared_chains, split_residue_arrays_by_chain, update_shared_sequences
from bindcraft.loss import DesignLoss, chain_residue_slices, frozen_interface_arguments, renamed_loss_name, renamed_state_losses
from bindcraft.sequence_optimization import sequence_features_from_logits
from bindcraft.protein import AMINO_ACIDS, ATOM_INDEX, ATOM_NAMES, BINDER_ALONE, BINDER_CHAIN_PREFIX, StructurePrediction, StructurePredictions, Protein, ResidueFlags, ProteinStates, has_residue_flag, is_binder_chain, is_target_chain, kabsch, real_residue_weights, target_chain_name

COMPILE_LOCK_HEARTBEAT_SECONDS = 30.0
COMPILE_LOCK_STALE_SECONDS = 120.0
COMPILE_LOCK_PATIENCE_SECONDS = 600.0
_TC2_TRUE_VALUES = frozenset({'1', 'true', 't', 'yes', 'y', 'on'})


def _bc2_log_compiles_enabled() -> bool:
    return os.environ.get('BC2_LOG_COMPILES', '').strip().lower() in _TC2_TRUE_VALUES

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


_FALSE_ENV_VALUES = ('0', 'false', 'f', 'no', 'n', 'off')
_COMPILE_LOCK_POLL_SECONDS = 0.25
_COMPILE_LOCK_TLS = threading.local()

def _deterministic_loss_value_key(value, _seen: set[int] | None=None):
    if value is None or isinstance(value, (bool, int, str, bytes)):
        return (type(value).__name__, value)
    if isinstance(value, float):
        if math.isnan(value):
            return ('float', 'nan')
        if math.isinf(value):
            return ('float', '+inf' if value > 0 else '-inf')
        return ('float', value.hex())
    if isinstance(value, np.generic):
        if isinstance(value, np.floating):
            fval = float(value)
            if math.isnan(fval):
                return ('np_scalar', str(value.dtype), 'nan')
            if math.isinf(fval):
                return ('np_scalar', str(value.dtype), '+inf' if fval > 0 else '-inf')
            return ('np_scalar', str(value.dtype), fval.hex())
        return ('np_scalar', str(value.dtype), value.item())
    if isinstance(value, np.ndarray):
        return ('ndarray', str(value.dtype), tuple(value.shape), hashlib.sha256(value.tobytes()).hexdigest())
    if isinstance(value, jax.Array):
        return ('jax_array', str(value.dtype), tuple(value.shape))
    if _seen is None:
        _seen = set()
    obj_id = id(value)
    if obj_id in _seen:
        return ('cycle', type(value).__module__, type(value).__qualname__)
    _seen.add(obj_id)
    try:
        if isinstance(value, (tuple, list)):
            return (type(value).__name__, tuple(_deterministic_loss_value_key(item, _seen) for item in value))
        if isinstance(value, (set, frozenset)):
            items = [_deterministic_loss_value_key(item, _seen) for item in value]
            return (type(value).__name__, tuple(sorted(items, key=repr)))
        if isinstance(value, dict):
            items = [(_deterministic_loss_value_key(k, _seen), _deterministic_loss_value_key(v, _seen)) for k, v in value.items()]
            return ('dict', tuple(sorted(items, key=repr)))
        if callable(value):
            return _deterministic_callable_key(value, _seen)
        return ('object', type(value).__module__, type(value).__qualname__)
    finally:
        _seen.discard(obj_id)


def _deterministic_callable_key(fn, _seen: set[int] | None=None):
    if _seen is None:
        _seen = set()
    if isinstance(fn, functools.partial):
        return (
            'partial',
            _deterministic_callable_key(fn.func, _seen),
            _deterministic_loss_value_key(fn.args, _seen),
            _deterministic_loss_value_key(fn.keywords, _seen),
        )
    bound_self = getattr(fn, '__self__', None)
    bound_func = getattr(fn, '__func__', None)
    if bound_self is not None and bound_func is not None:
        return (
            'method',
            type(bound_self).__module__,
            type(bound_self).__qualname__,
            _deterministic_callable_key(bound_func, _seen),
        )
    qualname = getattr(fn, '__qualname__', None)
    if qualname is None:
        return ('callable_obj', type(fn).__module__, type(fn).__qualname__)
    module = getattr(fn, '__module__', None)
    code = getattr(fn, '__code__', None)
    code_key = None
    if code is not None:
        code_key = (code.co_code, tuple(_deterministic_loss_value_key(c, _seen) for c in code.co_consts))
    closure = getattr(fn, '__closure__', None)
    closure_key = None
    if closure:
        cells = []
        for cell in closure:
            try:
                cells.append(_deterministic_loss_value_key(cell.cell_contents, _seen))
            except ValueError:
                cells.append(('empty_cell',))
        closure_key = tuple(cells)
    return ('callable', module, qualname, code_key, closure_key)


def _compile_lock_path(cache_directory: str, compile_shape: tuple) -> str:
    shape_digest = hashlib.sha256(repr(compile_shape).encode()).hexdigest()[:16]
    if '://' in cache_directory:
        uri_hash = hashlib.sha256(cache_directory.encode()).hexdigest()[:12]
        lock_dir = os.path.join(tempfile.gettempdir(), 'bindcraft_compile_locks')
        os.makedirs(lock_dir, exist_ok=True)
        return os.path.join(lock_dir, f'{uri_hash}_{shape_digest}.lock')
    os.makedirs(cache_directory, exist_ok=True)
    return os.path.join(cache_directory, f'compile_{shape_digest}.lock')


def _compile_ready_path(cache_directory: str, compile_shape: tuple) -> str:
    lock_path = _compile_lock_path(cache_directory, compile_shape)
    return lock_path[:-5] + '.ready' if lock_path.endswith('.lock') else lock_path + '.ready'


def _mark_compile_ready(ready_path: str) -> None:
    tmp_path = f'{ready_path}.{os.getpid()}.{threading.get_ident()}.tmp'
    try:
        with open(tmp_path, 'w', encoding='utf-8') as fh:
            fh.write(f'{platform.node()} {os.getpid()} {time.time():.3f}\n')
        os.replace(tmp_path, ready_path)
    except OSError:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


@contextmanager
def one_worker_compiles(compile_shape: tuple, blocking: bool=True):
    if _apple.is_metal_backend():
        yield True
        return
    cache_directory = os.environ.get('JAX_COMPILATION_CACHE_DIR')
    if not cache_directory:
        yield True
        return
    log_compiles = _bc2_log_compiles_enabled()
    use_ready_marker = os.environ.get('BC2_COMPILE_LOCK_SKIP_READY', '1').strip().lower() not in _FALSE_ENV_VALUES
    lock_path = _compile_lock_path(cache_directory, compile_shape)
    ready_path = _compile_ready_path(cache_directory, compile_shape)
    if use_ready_marker and os.path.isfile(ready_path):
        if log_compiles:
            print(f'[tc2-compile] compile_lock_skip_ready lock={os.path.basename(lock_path)}', flush=True)
        yield True
        return
    waiting_since = time.time()
    while True:
        try:
            lock_handle = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if use_ready_marker and os.path.isfile(ready_path):
                if log_compiles:
                    print(f'[tc2-compile] compile_lock_skip_ready lock={os.path.basename(lock_path)} wait_s={time.time() - waiting_since:.3f}', flush=True)
                yield True
                return
            if not blocking:
                if log_compiles:
                    print(f'[tc2-compile] compile_lock_busy lock={os.path.basename(lock_path)}', flush=True)
                yield False
                return
            if time.time() - waiting_since > COMPILE_LOCK_PATIENCE_SECONDS:
                print(f'compiling without the lock, {lock_path} has been held for {COMPILE_LOCK_PATIENCE_SECONDS:.0f}s', flush=True)
                yield True
                return
            time.sleep(_COMPILE_LOCK_POLL_SECONDS)
            try:
                if compile_lock_owner_is_gone(lock_path) or time.time() - os.path.getmtime(lock_path) > COMPILE_LOCK_STALE_SECONDS:
                    os.replace(lock_path, f'{lock_path}.stale')
                    os.unlink(f'{lock_path}.stale')
            except OSError:
                pass
    wait_s = time.time() - waiting_since
    if log_compiles and wait_s >= 0.05:
        print(f'[tc2-compile] compile_lock_acquired lock={os.path.basename(lock_path)} wait_s={wait_s:.3f}', flush=True)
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
    succeeded = False
    try:
        _COMPILE_LOCK_TLS.ready_shape_override = None
        yield True
        succeeded = True
    finally:
        override_shape = getattr(_COMPILE_LOCK_TLS, 'ready_shape_override', None)
        _COMPILE_LOCK_TLS.ready_shape_override = None
        if succeeded and use_ready_marker:
            target_ready_path = _compile_ready_path(cache_directory, override_shape) if override_shape is not None else ready_path
            _mark_compile_ready(target_ready_path)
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
VALID_CUDA_AF2_LENGTH_BUCKETS: tuple[int, ...] = (0, 8, 16, 32)
AF2_LENGTH_BUCKET_ENV = 'BC2_CUDA_AF2_LENGTH_BUCKET'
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

def _static_pack_cache_enabled() -> bool:
    return os.environ.get('BC2_STATIC_PACK_CACHE', '1').strip().lower() not in _FALSE_ENV_VALUES

def _is_concrete_array(arr) -> bool:
    return isinstance(arr, jax.Array) and not isinstance(arr, jax.core.Tracer)

def _is_cacheable_static_arrays(arrays) -> bool:
    return all(_is_concrete_array(arr) for arr in arrays)

def _all_concrete_leaves(tree) -> bool:
    return all(_is_concrete_array(leaf) for leaf in jax.tree_util.tree_leaves(tree))

def _contains_tracer(tree) -> bool:
    return any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree_util.tree_leaves(tree))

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

class _GradientCompileCache(CompiledModelCache):
    """CompiledModelCache tracking monotonic generations and reporting evictions/replacements."""

    def __init__(self, max_size: int, on_evict: Callable[[object], None] | None=None):
        super().__init__(max_size)
        self._on_evict = on_evict
        self._next_generation = 0
        self._generations: dict[object, int] = {}

    def get_with_generation(self, key) -> tuple[object | None, int | None]:
        value = self.get(key)
        if value is None:
            return None, None
        return value, self._generations.get(key)

    def matches(self, key, value, generation: int | None) -> bool:
        if generation is None:
            return False
        return self.compiled_functions.get(key) is value and self._generations.get(key) == generation

    def set(self, key, value) -> None:
        replaced_key = key in self.compiled_functions and self.compiled_functions.get(key) is not value
        evicted_keys: list[object] = []
        if key not in self.compiled_functions and len(self.compiled_functions) >= self.max_size > 0:
            evict_count = len(self.compiled_functions) + 1 - self.max_size
            for idx, existing_key in enumerate(self.compiled_functions):
                if idx >= evict_count:
                    break
                evicted_keys.append(existing_key)
        if key not in self.compiled_functions or replaced_key:
            self._next_generation += 1
            self._generations[key] = self._next_generation
        elif key not in self._generations:
            self._next_generation += 1
            self._generations[key] = self._next_generation
        super().set(key, value)
        for evicted_key in evicted_keys:
            if evicted_key not in self.compiled_functions:
                self._generations.pop(evicted_key, None)
        if self._on_evict is not None:
            if replaced_key:
                self._on_evict(key)
            for evicted_key in evicted_keys:
                if evicted_key not in self.compiled_functions:
                    self._on_evict(evicted_key)

def cuda_af2_length_bucket_override() -> int | None:
    """Return opt-in AF2-only bucket override from BC2_CUDA_AF2_LENGTH_BUCKET ({8, 16, 32}), or None."""
    raw = os.environ.get(AF2_LENGTH_BUCKET_ENV, '').strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        warnings.warn(
            f'Invalid {AF2_LENGTH_BUCKET_ENV}={raw!r}; expected one of {VALID_CUDA_AF2_LENGTH_BUCKETS}. '
            'Falling back to 0 (inherit length_bucket_size).',
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    if value == 0:
        return None
    if value not in (8, 16, 32):
        warnings.warn(
            f'Invalid {AF2_LENGTH_BUCKET_ENV}={value}; expected one of {VALID_CUDA_AF2_LENGTH_BUCKETS}. '
            'Falling back to 0 (inherit length_bucket_size).',
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    return value

def campaign_length_bucket(settings: dict) -> int:
    explicit = settings.get('length_bucket_size')
    if explicit:
        return int(explicit)
    if _apple.is_metal_backend():
        return metal_length_bucket_size(variable_length=_settings_variable_length(settings))
    return DEFAULT_LENGTH_BUCKET

def _cuda_variable_length(settings: dict) -> bool:
    if _settings_variable_length(settings):
        return True
    edits = str(settings.get('mutate_positions') or '')
    if '(' in edits and (',' in edits or '-' in edits):
        import re as _re
        if _re.search(r'\([^)]*[,-][^)]*\)', edits):
            return True
    return False

def af2_length_bucket(settings: dict) -> int:
    """AF2-only complex padding bucket; decoupled from MPNN and multi-domain split boundaries."""
    override = cuda_af2_length_bucket_override()
    if override is not None:
        return override
    if not settings.get('length_bucket_size') and not os.environ.get(AF2_LENGTH_BUCKET_ENV, '').strip():
        from bindcraft import _accel_cuda
        cc = _accel_cuda.cuda_compute_capability()
        if cc == (9, 0):
            return 32 if _cuda_variable_length(settings) else 8
        if cc[0] == 12:
            return 16
    return campaign_length_bucket(settings)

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

def canonical_chain_names(protein_states: ProteinStates, state_names: dict[str, str], target_chain: str | None=None) -> dict[str, str]:
    chain_names: dict[str, str] = {}
    for state_name, protein_complex in protein_states.items():
        suffix = f'_{state_name}'
        expected_target = target_chain_name(target_chain, state_name) if target_chain is not None else None
        for chain_name in protein_complex:
            if expected_target is not None and chain_name == expected_target:
                canonical = target_chain_name(target_chain, state_names[state_name])
            elif is_binder_chain(chain_name):
                canonical = chain_name
            elif expected_target is not None:
                canonical = chain_name
            elif chain_name.endswith(suffix) and len(chain_name) > len(suffix):
                canonical = f'{chain_name[:-len(suffix)]}_{state_names[state_name]}'
            else:
                canonical = chain_name
            existing = chain_names.get(chain_name)
            if existing is not None and existing != canonical:
                raise ValueError(
                    f'non-invertible chain canonicalization for {chain_name!r}: {existing!r} vs {canonical!r}'
                )
            chain_names[chain_name] = canonical
    inverse: dict[str, str] = {}
    for original, canonical in chain_names.items():
        other = inverse.get(canonical)
        if other is not None and other != original:
            raise ValueError(
                f'non-invertible chain canonicalization collision: {other!r} and {original!r} both map to {canonical!r}'
            )
        inverse[canonical] = original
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

def alphafold_input_features(sequence: Array, sequence_profile: Array, atoms: Array, atom_mask: Array, residue_index: Array, asym_id: Array, seq_mask: Array, flags: Array, dropout: Array, cyclic_offset_mode: str='direction', entity_id: Array | None=None, target_flexibility: float=0.0, large_complex_initialization: bool=False, tri_attn_kv_perm: Array | None=None) -> dict[str, Array]:
    length = sequence.shape[0]
    aatype = sequence.argmax(-1).astype(jnp.int32)
    mask = seq_mask[:, None]
    entity_id = asym_id if entity_id is None else entity_id
    msa_feat = jnp.zeros((1, length, 49)).at[:, :, 0:20].set(sequence[None]).at[:, :, 25:45].set(sequence_profile[None])
    return {'aatype': aatype, 'residue_index': residue_index, 'offset': cyclic_sequence_offsets(residue_index, asym_id, flags, seq_mask, cyclic_offset_mode), 'asym_id': asym_id, 'entity_id': entity_id, 'sym_id': asym_id, 'seq_mask': seq_mask, 'msa_mask': jnp.ones((1, length)) * seq_mask[None], 'target_feat': sequence, 'msa_feat': msa_feat, 'extra_msa': jnp.zeros((1, length), dtype=jnp.int32), 'extra_msa_mask': jnp.zeros((1, length), dtype=jnp.float32), 'extra_has_deletion': jnp.zeros((1, length), dtype=jnp.float32), 'extra_deletion_value': jnp.zeros((1, length)), 'all_atom_positions': atoms.astype(jnp.float32), 'all_atom_mask': atom_mask.astype(jnp.float32), 'atom14_atom_exists': jnp.where(mask, jnp.asarray(residue_constants.restype_atom14_mask)[aatype], 0), 'atom37_atom_exists': jnp.where(mask, jnp.asarray(residue_constants.restype_atom37_mask)[aatype], 0), 'residx_atom14_to_atom37': jnp.where(mask, jnp.asarray(residue_constants.restype_atom14_to_atom37)[aatype], 0), 'residx_atom37_to_atom14': jnp.where(mask, jnp.asarray(residue_constants.restype_atom37_to_atom14)[aatype], 0), 'use_dropout': dropout, 'prev': {'prev_msa_first_row': jnp.zeros((length, 256)), 'prev_pair': jnp.zeros((length, length, 128)), 'prev_pos': jnp.zeros((length, 37, 3))}, **({'initial_atom_pos': atoms.astype(jnp.float32)} if large_complex_initialization else {}), **({'tri_attn_kv_perm': tri_attn_kv_perm} if tri_attn_kv_perm is not None else {}), **target_template_features(aatype, atoms, atom_mask, flags, residue_index, target_flexibility)}

def recycled_alphafold_outputs(alphafold_runner: af_model.RunModel, model_parameters: Array, key: Array, model_inputs: dict, num_recycle: int, recycle_runner: af_model.RunModel | None=None, scan_recycles: bool=False) -> dict:
    recycle_keys = jax.random.split(key, num_recycle + 1)
    previous_state = model_inputs['prev']
    intermediate_runner = alphafold_runner if recycle_runner is None else recycle_runner
    gc = intermediate_runner.config.model.global_config
    use_bf16_out = bool(getattr(gc, 'bfloat16', False)) and bool(getattr(gc, 'bfloat16_output', False))
    use_bf16_pair_out = bool(getattr(gc, 'bfloat16', False)) and (
        bool(getattr(gc, 'bfloat16_output', False)) or af_utils.bf16_pair_output_enabled(gc)
    )
    rep_dtype = jnp.bfloat16 if use_bf16_out else jnp.float32
    pair_dtype = jnp.bfloat16 if use_bf16_pair_out else jnp.float32
    if scan_recycles and num_recycle >= 2 and not bool(getattr(gc, 'use_dgram', False)):
        # Stop gradients on inputs and parameters before entering scan so jax.value_and_grad never
        # traces dead forward-mode tangents through 48 Evoformer blocks on intermediate recycles.
        scan_inputs = jax.tree_util.tree_map(jax.lax.stop_gradient, model_inputs)
        scan_parameters = jax.tree_util.tree_map(jax.lax.stop_gradient, model_parameters)
        init_prev = {
            k: (
                v.astype(pair_dtype) if k == 'prev_pair'
                else v.astype(rep_dtype) if k == 'prev_msa_first_row'
                else v
            )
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
    if use_bf16_pair_out and 'prev_pair' in previous_state and previous_state['prev_pair'].dtype != pair_dtype:
        previous_state = {**previous_state, 'prev_pair': previous_state['prev_pair'].astype(pair_dtype)}
    if len(recycle_keys) > 1:
        # Stop gradients on inputs and parameters before intermediate recycles so jax.value_and_grad
        # never traces dead forward-mode tangents through 48 Evoformer blocks on recycle 0..K-1.
        stopped_inputs = jax.tree_util.tree_map(jax.lax.stop_gradient, model_inputs)
        stopped_parameters = jax.tree_util.tree_map(jax.lax.stop_gradient, model_parameters)
        previous_state = stopped_inputs['prev']
        if use_bf16_pair_out and 'prev_pair' in previous_state and previous_state['prev_pair'].dtype != pair_dtype:
            previous_state = {**previous_state, 'prev_pair': previous_state['prev_pair'].astype(pair_dtype)}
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

def _tpu_remat_policy(fast_kernels: bool = True) -> str:
    default = 'auto' if fast_kernels else 'block'
    return os.environ.get('BC2_TPU_REMAT_POLICY', default).strip().lower() or default


def _allow_over_budget_enabled() -> bool:
    return os.environ.get('BC2_TPU_ALLOW_OVER_BUDGET', '0').strip().lower() in _TC2_TRUE_VALUES


def _fence_every_step_enabled() -> bool:
    return os.environ.get('BC2_TPU_FENCE_EVERY_STEP', '0').strip().lower() in _TC2_TRUE_VALUES


def _freeze_record_value(value):
    if isinstance(value, MappingProxyType):
        return value
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze_record_value(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_record_value(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze_record_value(item) for item in value)
    return copy.deepcopy(value)


def _thaw_record_value(value):
    if isinstance(value, Mapping):
        return {k: _thaw_record_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_thaw_record_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_thaw_record_value(item) for item in value)
    return value


def _compute_exec_fingerprint(
    role: str,
    model: str,
    executed_attention_backend: str,
    executed_subbatch_size: int | None,
    tri_attn_override: str | None,
    tpu_kernel_policy: tuple,
    memory_report: Mapping | None,
    hlo_report: Mapping | None,
) -> str:
    payload = {
        'role': role,
        'model': model,
        'executed_attention_backend': executed_attention_backend,
        'executed_subbatch_size': executed_subbatch_size,
        'tri_attn_override': tri_attn_override,
        'tpu_kernel_policy': _thaw_record_value(tpu_kernel_policy),
        'memory_report': _thaw_record_value(memory_report) if memory_report is not None else None,
        'hlo_report': _thaw_record_value(hlo_report) if hlo_report is not None else None,
    }
    encoded = json.dumps(payload, sort_keys=True, default=str, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()[:16]


def _subbatch_flat_threshold() -> float:
    raw = os.environ.get('BC2_SUBBATCH_FLAT_THRESHOLD', '').strip()
    if not raw:
        return 0.02
    try:
        val = float(raw)
        return max(0.0, min(1.0, val))
    except ValueError:
        return 0.02


def _snapshot_tpu_kernel_config() -> tuple:
    return (
        os.environ.get('BC2_TPU_TRI_ATTN_IMPL', 'auto').strip().lower() or 'auto',
        os.environ.get('BC2_TPU_TRI_ATTN_SMALL_THRESHOLD', '').strip(),
        os.environ.get('BC2_TPU_TRI_ATTN_BLOCK_SIZE', '').strip(),
        os.environ.get('BC2_TPU_TRI_ATTN_BCHUNK_BLOCK_B', '').strip(),
        os.environ.get('BC2_TPU_LN_IMPL', 'pallas').strip().lower() or 'pallas',
        os.environ.get('BC2_TPU_LN_FAST_VARIANCE', 'centered').strip().lower() or 'centered',
        os.environ.get('BC2_FAST_KERNELS', '').strip().lower(),
        _tpu_remat_policy(),
    )


def _resolve_tpu_runtime_policy(
    fast_kernels: bool = True,
    attention_backend: str = 'auto',
    *,
    role: str = 'grad',
) -> tuple[object | None, tuple]:
    """Consume Contract C->B (`_accel_tpu.resolve_tpu_runtime_policy`) when available."""
    try:
        from bindcraft import _accel_tpu
        resolver = getattr(_accel_tpu, 'resolve_tpu_runtime_policy', None)
        if callable(resolver):
            policy = resolver(fast_kernels=fast_kernels, attention_backend=attention_backend, role=role)
            key_tuple = tuple(policy) if isinstance(policy, tuple) else (policy,)
            return policy, key_tuple + (_tpu_remat_policy(fast_kernels),)
    except Exception:
        pass
    return None, _snapshot_tpu_kernel_config()


def _tpu_runtime_policy_context(policy: object | None):
    """Enter Contract C->B (`_accel_tpu.tpu_runtime_policy_context`) during tracing when present."""
    if policy is None:
        return nullcontext()
    try:
        from bindcraft import _accel_tpu
        ctx_fn = getattr(_accel_tpu, 'tpu_runtime_policy_context', None)
        if callable(ctx_fn):
            return ctx_fn(policy)
    except Exception:
        pass
    return nullcontext()


@dataclass(frozen=True)
class ExecutedGraphRecord:
    role: str  # "grad" | "val" | "predict"
    model: str
    requested_attention_backend: str
    executed_attention_backend: str
    executed_subbatch_size: int | None
    tri_attn_override: str | None
    tpu_kernel_policy: tuple
    admission_status: str  # "admitted" | "rejected_over_budget" | "unknown"
    admission_metric: str  # "peak_memory_in_bytes" | "claimed_bytes" | "none"
    admission_estimate_bytes: int | None
    admission_budget_bytes: int | None
    memory_report: Mapping | None
    hlo_report: Mapping | None
    fallback_history: tuple[Mapping, ...]
    compile_wall_s: float | None
    executable_fingerprint: str = ''

    def __post_init__(self) -> None:
        frozen_mem = _freeze_record_value(self.memory_report) if self.memory_report is not None else None
        frozen_hlo = _freeze_record_value(self.hlo_report) if self.hlo_report is not None else None
        frozen_fb = _freeze_record_value(self.fallback_history or ())
        frozen_policy = _freeze_record_value(self.tpu_kernel_policy or ())
        object.__setattr__(self, 'memory_report', frozen_mem)
        object.__setattr__(self, 'hlo_report', frozen_hlo)
        object.__setattr__(self, 'fallback_history', frozen_fb)
        object.__setattr__(self, 'tpu_kernel_policy', frozen_policy)
        if not self.executable_fingerprint:
            fp = _compute_exec_fingerprint(
                self.role, self.model, self.executed_attention_backend,
                self.executed_subbatch_size, self.tri_attn_override,
                frozen_policy, frozen_mem, frozen_hlo,
            )
            object.__setattr__(self, 'executable_fingerprint', fp)

    def to_dict(self) -> dict:
        return {
            'role': self.role,
            'model': self.model,
            'requested_attention_backend': self.requested_attention_backend,
            'executed_attention_backend': self.executed_attention_backend,
            'executed_subbatch_size': self.executed_subbatch_size,
            'tri_attn_override': self.tri_attn_override,
            'tpu_kernel_policy': _thaw_record_value(self.tpu_kernel_policy),
            'admission_status': self.admission_status,
            'admission_metric': self.admission_metric,
            'admission_estimate_bytes': self.admission_estimate_bytes,
            'admission_budget_bytes': self.admission_budget_bytes,
            'memory_report': _thaw_record_value(self.memory_report) if self.memory_report is not None else None,
            'hlo_report': _thaw_record_value(self.hlo_report) if self.hlo_report is not None else None,
            'fallback_history': _thaw_record_value(self.fallback_history),
            'compile_wall_s': self.compile_wall_s,
            'executable_fingerprint': self.executable_fingerprint,
        }


@dataclass(frozen=True)
class AdmissionDecision:
    status: str  # "admitted" | "rejected_over_budget" | "unknown"
    metric: str  # "peak_memory_in_bytes" | "claimed_bytes" | "none"
    estimate_bytes: int | None
    budget_bytes: int | None
    threshold_bytes: int | None
    reported_peak_bytes: int | None
    claimed_bytes: int | None
    io_floor_bytes: int | None
    peak_plausible: bool | None
    overlap_bytes: int
    extra_resident_bytes: int
    headroom_bytes: int | None
    reason: str


def _inspect_executable_hlo(executable) -> dict:
    report = {
        'hlo_available': False,
        'has_tc2_tri_attn_call': None,
        'tc2_tri_attn_count': 0,
        'tpu_custom_call_count': 0,
        'other_mosaic_count': 0,
        'has_mosaic_custom_call': None,
        'has_bchunk': None,
        'has_query_chunk': None,
        'has_tri_query_chunk': None,
        'has_non_tri_query_chunk': None,
        'has_chunked_scan': None,
        'mosaic_call_names': [],
        'query_chunk_scopes': [],
    }
    try:
        text = executable.as_text()
    except Exception:
        return report
    if not isinstance(text, str) or not text:
        return report
    low = text.lower()
    tc2_matches = re.findall(r'tc2_tpu_tri_[a-z0-9_]+', low)
    has_tc2_tri = bool(tc2_matches)
    lines = low.splitlines()
    tpu_cc_lines = [
        ln for ln in lines
        if 'custom_call_target="tpu_custom_call"' in ln
        or ('custom-call' in ln and 'tpu_custom_call' in ln)
    ]
    if tpu_cc_lines:
        tpu_custom_call_count = len(tpu_cc_lines)
        tc2_tri_attn_count = sum(1 for ln in tpu_cc_lines if 'tc2_tpu_tri_' in ln)
        if has_tc2_tri and tc2_tri_attn_count == 0:
            tc2_tri_attn_count = sum(1 for ln in lines if 'tc2_tpu_tri_' in ln)
    else:
        tpu_custom_call_count = low.count('tpu_custom_call')
        tc2_tri_attn_count = len(tc2_matches)
    other_mosaic_count = max(0, tpu_custom_call_count - tc2_tri_attn_count)
    has_mosaic = bool(tpu_custom_call_count > 0 or 'mosaic' in low)
    has_bchunk = ('bchunk' in low)

    # Parse XLA HLO string/location/stack-frame tables so non-triangle _attend_chunked
    # (e.g. MSA/extra-MSA/global attention) is never conflated with triangle-attention fallback.
    tri_scope_markers = ('triangle_attention', 'triangleattention', 'triangle_multiplication', 'trianglemultiplication', 'tri_attn', 'tri_mul')
    non_tri_scope_markers = ('msa_row_attention', 'msarowattention', 'msa_column_attention', 'msacolumnattention', 'msa_stack', 'extra_msa', 'template_pair', 'outer_product_mean', 'template_pointwise', 'globalattention', 'global_attention')
    fn_names: dict[int, str] = {}
    file_locs: dict[int, int] = {}
    stack_frames: dict[int, tuple[int, int]] = {}
    sf_decl_re = re.compile(r'^\s*(\d+)\s+"([^"]*)"\s*$')
    fl_re = re.compile(r'^\s*(\d+)\s+\{[^}]*function_name_id=(\d+)\b[^}]*\}\s*$')
    sf_re = re.compile(r'^\s*(\d+)\s+\{[^}]*file_location_id=(\d+)\b(?:\s+parent_frame_id=(\d+)\b)?[^}]*\}\s*$')
    chunk_call_lines: list[str] = []
    for ln in lines:
        m_fn = sf_decl_re.match(ln)
        if m_fn:
            fn_names[int(m_fn.group(1))] = m_fn.group(2)
            continue
        m_fl = fl_re.match(ln)
        if m_fl:
            file_locs[int(m_fl.group(1))] = int(m_fl.group(2))
            continue
        m_sf = sf_re.match(ln)
        if m_sf:
            stack_frames[int(m_sf.group(1))] = (int(m_sf.group(2)), int(m_sf.group(3) or 0))
            continue
        if 'attend_chunk' in ln or 'query_chunk' in ln:
            chunk_call_lines.append(ln.strip())

    has_tri_query_chunk = False
    has_non_tri_query_chunk = False
    query_chunk_scopes: set[str] = set()

    active_chunk_re = re.compile(r'(?:^|[^a-z0-9_])attend_chunk(?![a-z0-9_])|query_chunk')
    chunk_fn_ids = {fid for fid, name in fn_names.items() if active_chunk_re.search(name)}
    if chunk_fn_ids and stack_frames:
        chunk_fl_ids = {flid for flid, fnid in file_locs.items() if fnid in chunk_fn_ids}
        for sfid, (flid, parent_id) in stack_frames.items():
            if flid not in chunk_fl_ids:
                continue
            cur = parent_id
            seen: set[int] = {sfid}
            ancestors: list[str] = []
            while cur and cur not in seen and cur in stack_frames:
                seen.add(cur)
                p_flid, next_parent = stack_frames[cur]
                p_name = fn_names.get(file_locs.get(p_flid, -1), '')
                if p_name:
                    ancestors.append(p_name)
                cur = next_parent
            joined = ' > '.join(ancestors)
            if any(tok in joined for tok in tri_scope_markers):
                has_tri_query_chunk = True
                top_scope = next((nm for nm in ancestors if any(tok in nm for tok in tri_scope_markers)), joined[:120])
                query_chunk_scopes.add(top_scope)
            elif any(tok in joined for tok in non_tri_scope_markers):
                has_non_tri_query_chunk = True
                top_scope = next((nm for nm in ancestors if any(tok in nm for tok in non_tri_scope_markers)), joined[:120])
                query_chunk_scopes.add(top_scope)
            elif ancestors:
                # Non-empty ancestor chain with neither marker: record scope conservatively.
                first_meaningful = next((nm for nm in ancestors if nm not in ('attend', '_attend_chunked', '_attend_stock', 'dot_product_attention')), ancestors[0])
                query_chunk_scopes.add(first_meaningful[:120])
                has_non_tri_query_chunk = True
    elif chunk_fn_ids and not chunk_call_lines:
        # String table lists _attend_chunked without stack-frame parent chain (non-attributable metadata).
        has_non_tri_query_chunk = True
        query_chunk_scopes.add('unattributed_stack_frame_table')

    for ln in chunk_call_lines:
        is_tri = any(tok in ln for tok in tri_scope_markers)
        is_non_tri = any(tok in ln for tok in non_tri_scope_markers)
        if is_tri:
            has_tri_query_chunk = True
        elif is_non_tri:
            has_non_tri_query_chunk = True
        else:
            # Unscoped synthetic or direct chunked call (e.g. `to_apply=attend_chunk`).
            has_tri_query_chunk = True
        if len(query_chunk_scopes) < 16:
            query_chunk_scopes.add(ln[:160])

    has_query_chunk = bool(has_tri_query_chunk)
    has_chunked = bool(
        has_bchunk
        or has_tri_query_chunk
        or ('dot_product_attention' in low and 'while(' in low)
        or ('custom_call_target="xla_tpu' in low and 'while(' in low)
    )
    call_names = sorted(set(tc2_matches))[:32] if has_tc2_tri else []
    report['hlo_available'] = True
    report['has_tc2_tri_attn_call'] = bool(has_tc2_tri)
    report['tc2_tri_attn_count'] = int(tc2_tri_attn_count)
    report['tpu_custom_call_count'] = int(tpu_custom_call_count)
    report['other_mosaic_count'] = int(other_mosaic_count)
    report['has_mosaic_custom_call'] = bool(has_mosaic)
    report['has_bchunk'] = bool(has_bchunk)
    report['has_query_chunk'] = bool(has_query_chunk)
    report['has_tri_query_chunk'] = bool(has_tri_query_chunk)
    report['has_non_tri_query_chunk'] = bool(has_non_tri_query_chunk)
    report['has_chunked_scan'] = bool(has_chunked)
    report['mosaic_call_names'] = call_names
    report['query_chunk_scopes'] = sorted(query_chunk_scopes)[:16]
    return report


def executable_memory_report(executable) -> dict | None:
    try:
        analysis = executable.memory_analysis()
    except (NotImplementedError, AttributeError, RuntimeError):
        return None
    if analysis is None:
        return None
    temp_b = int(getattr(analysis, 'temp_size_in_bytes', 0) or 0)
    arg_b = int(getattr(analysis, 'argument_size_in_bytes', 0) or 0)
    out_b = int(getattr(analysis, 'output_size_in_bytes', 0) or 0)
    alias_b = int(getattr(analysis, 'alias_size_in_bytes', 0) or 0)
    report: dict[str, int] = {
        'temp_size_in_bytes': temp_b,
        'argument_size_in_bytes': arg_b,
        'output_size_in_bytes': out_b,
        'alias_size_in_bytes': alias_b,
    }
    for attr in dir(analysis):
        if attr.startswith('_') or attr in report:
            continue
        if attr.endswith('_in_bytes') or attr.endswith('_bytes') or attr.startswith(('host_', 'peak_')):
            try:
                val = getattr(analysis, attr)
                if isinstance(val, (int, np.integer)):
                    report[attr] = int(val)
            except Exception:
                pass
    report['claimed_bytes'] = max(0, temp_b + arg_b + out_b - alias_b)
    if not any(int(v) > 0 for v in report.values()):
        return None
    return report


def _resident_design_bytes_raw() -> float | None:
    try:
        stats = jax.devices()[0].memory_stats()
    except Exception:
        return None
    if not isinstance(stats, Mapping) or 'bytes_in_use' not in stats or stats['bytes_in_use'] is None:
        return None
    try:
        return max(0.0, float(stats['bytes_in_use']))
    except (TypeError, ValueError):
        return None


def resident_design_bytes() -> float:
    val = _resident_design_bytes_raw()
    return 0.0 if val is None else val


_DEFAULT_RESIDENT_DESIGN_BYTES = resident_design_bytes


def _resident_design_bytes_optional() -> float | None:
    if resident_design_bytes is not _DEFAULT_RESIDENT_DESIGN_BYTES:
        try:
            val = resident_design_bytes()
        except Exception:
            return None
        if val is None:
            return None
        return max(0.0, float(val))
    return _resident_design_bytes_raw()


_RESIDENT_ARG_BYTES_CTX: contextvars.ContextVar[float] = contextvars.ContextVar(
    'tc2_resident_arg_bytes', default=0.0
)


@contextmanager
def _resident_arg_bytes_context(nbytes: float):
    token = _RESIDENT_ARG_BYTES_CTX.set(max(0.0, float(nbytes)))
    try:
        yield
    finally:
        _RESIDENT_ARG_BYTES_CTX.reset(token)


def _default_backend_is_tpu_fail_closed() -> bool:
    """Return True if running on TPU, failing closed (True) if backend query raises."""
    try:
        return jax.default_backend().lower() == 'tpu'
    except Exception:
        return True


def _cached_admission_allowed(
    record: ExecutedGraphRecord | None,
    admission: AdmissionDecision | None,
    admitted_with_override: bool,
    *,
    on_tpu: bool,
) -> bool:
    """Re-validate a cached compiled executable against current override and resident-memory state."""
    if not on_tpu or _allow_over_budget_enabled():
        return True
    if admitted_with_override:
        return False
    if record is not None and record.admission_status != 'admitted':
        return False
    if admission is None:
        return True
    if admission.status != 'admitted' or admission.estimate_bytes is None:
        return False
    budget = float(worker_memory_budget_bytes())
    if not budget or budget <= 0.0:
        return False
    live_resident = _resident_design_bytes_optional()
    if live_resident is None:
        return False
    extra_resident = max(0.0, live_resident - float(admission.overlap_bytes))
    return (float(admission.estimate_bytes) + extra_resident) <= GRADIENT_MEMORY_SHARE * budget


def evaluate_executable_admission(
    executable,
    *,
    resident_arg_bytes: float | None = None,
    on_tpu: bool | None = None,
    budget_bytes: float | None = None,
    memory_report: dict | None = None,
    resident_bytes: float | None = None,
) -> AdmissionDecision:
    """Evaluate executable admission with TPU peak plausibility floor and explicit status."""
    budget = float(worker_memory_budget_bytes() if budget_bytes is None else budget_bytes)
    report = executable_memory_report(executable) if memory_report is None else memory_report
    budget_int = int(budget) if budget and budget > 0.0 else None
    threshold_bytes = int(GRADIENT_MEMORY_SHARE * budget) if budget_int is not None else None

    def _decision(
        status: str,
        reason: str,
        *,
        metric: str = 'none',
        estimate_bytes: int | None = None,
        reported_peak_bytes: int | None = None,
        claimed_bytes: int | None = None,
        io_floor_bytes: int | None = None,
        peak_plausible: bool | None = None,
        overlap_bytes: int = 0,
        extra_resident_bytes: int = 0,
        headroom_bytes: int | None = None,
    ) -> AdmissionDecision:
        return AdmissionDecision(
            status=status,
            metric=metric,
            estimate_bytes=estimate_bytes,
            budget_bytes=budget_int,
            threshold_bytes=threshold_bytes,
            reported_peak_bytes=reported_peak_bytes,
            claimed_bytes=claimed_bytes,
            io_floor_bytes=io_floor_bytes,
            peak_plausible=peak_plausible,
            overlap_bytes=overlap_bytes,
            extra_resident_bytes=extra_resident_bytes,
            headroom_bytes=headroom_bytes,
            reason=reason,
        )

    if budget_int is None:
        return _decision(
            'unknown',
            'budget_unavailable',
            reported_peak_bytes=(
                int(report['peak_memory_in_bytes'])
                if isinstance(report, dict) and report.get('peak_memory_in_bytes') is not None
                else None
            ),
            claimed_bytes=(
                int(report['claimed_bytes'])
                if isinstance(report, dict) and report.get('claimed_bytes') is not None
                else None
            ),
        )
    if report is None:
        return _decision('unknown', 'memory_analysis_unavailable')
    arg_b = max(0, int(report.get('argument_size_in_bytes', 0) or 0))
    out_b = max(0, int(report.get('output_size_in_bytes', 0) or 0))
    temp_b = max(0, int(report.get('temp_size_in_bytes', 0) or 0))
    claimed_int = max(0, int(report.get('claimed_bytes', 0) or 0))
    io_floor = max(arg_b, out_b)
    raw_peak = report.get('peak_memory_in_bytes')
    reported_peak = int(raw_peak) if raw_peak is not None and int(raw_peak) > 0 else None
    if claimed_int <= 0 and reported_peak is None and io_floor <= 0 and temp_b <= 0:
        return _decision('unknown', 'memory_analysis_empty')
    if on_tpu is None:
        on_tpu = _default_backend_is_tpu_fail_closed()
    peak_plausible: bool | None = None
    if on_tpu:
        if reported_peak is None and claimed_int <= 0 and io_floor > 0:
            return _decision(
                'unknown', 'claimed_zero_with_nonzero_io',
                claimed_bytes=claimed_int, io_floor_bytes=io_floor, peak_plausible=False,
            )
        if reported_peak is not None and io_floor <= 0 and temp_b <= 0:
            return _decision(
                'unknown', 'memory_analysis_incomplete',
                reported_peak_bytes=reported_peak, claimed_bytes=claimed_int,
                io_floor_bytes=io_floor, peak_plausible=False,
            )
        if reported_peak is None:
            peak_plausible, metric, estimate_int, reason = False, 'claimed_bytes', claimed_int, 'peak_unavailable'
        elif reported_peak < io_floor:
            # Guard against implausibly tiny compiler peak estimates (e.g. 1 byte vs multi-KiB args/out).
            peak_plausible, metric, estimate_int, reason = False, 'claimed_bytes', claimed_int, 'peak_implausible_below_io_floor'
        else:
            peak_plausible, metric, estimate_int, reason = True, 'peak_memory_in_bytes', reported_peak, 'tpu_peak_validated'
    else:
        metric, estimate_int, reason = 'claimed_bytes', claimed_int, 'claimed_bytes'
    arg_resident = _RESIDENT_ARG_BYTES_CTX.get() if resident_arg_bytes is None else float(resident_arg_bytes)
    overlap = int(min(max(0.0, arg_resident), float(arg_b)))
    live_resident_opt = _resident_design_bytes_optional() if resident_bytes is None else max(0.0, float(resident_bytes))
    if live_resident_opt is None:
        if on_tpu:
            return _decision(
                'unknown', 'resident_memory_unavailable',
                metric=metric, estimate_bytes=estimate_int,
                reported_peak_bytes=reported_peak, claimed_bytes=claimed_int,
                io_floor_bytes=io_floor, peak_plausible=peak_plausible, overlap_bytes=overlap,
            )
        live_resident = 0.0
    else:
        live_resident = live_resident_opt
    extra_resident = int(max(0.0, live_resident - float(overlap)))
    total_est = estimate_int + extra_resident
    status = 'admitted' if float(total_est) <= GRADIENT_MEMORY_SHARE * budget else 'rejected_over_budget'
    return _decision(
        status, reason,
        metric=metric, estimate_bytes=estimate_int,
        reported_peak_bytes=reported_peak, claimed_bytes=claimed_int,
        io_floor_bytes=io_floor, peak_plausible=peak_plausible,
        overlap_bytes=overlap, extra_resident_bytes=extra_resident,
        headroom_bytes=threshold_bytes - total_est,
    )


def _format_admission_memory_error(role: str, residue_total: int, backend: str, subbatch_size: int | None, decision: AdmissionDecision) -> str:
    est_g = f'{decision.estimate_bytes / BYTES_PER_GIB:.2f} GiB' if decision.estimate_bytes is not None else 'unknown'
    bud_g = f'{decision.budget_bytes / BYTES_PER_GIB:.2f} GiB' if decision.budget_bytes is not None else 'unknown'
    thr_g = f'{decision.threshold_bytes / BYTES_PER_GIB:.2f} GiB' if decision.threshold_bytes is not None else 'unknown'
    extra_g = f'{decision.extra_resident_bytes / BYTES_PER_GIB:.2f} GiB'
    return (
        f'Memory admission rejected ({role}, N={residue_total}, backend={backend}, subbatch={subbatch_size}): '
        f'status={decision.status}, metric={decision.metric}, estimate={est_g} (+{extra_g} extra resident) '
        f'vs threshold={thr_g} (budget={bud_g}, reason={decision.reason}). '
        f'Set BC2_TPU_ALLOW_OVER_BUDGET=1 to override for forced probes.'
    )


def executable_fits(executable, *, resident_arg_bytes: float | None = None) -> bool:
    decision = evaluate_executable_admission(executable, resident_arg_bytes=resident_arg_bytes)
    if decision.status == 'admitted':
        return True
    if decision.status == 'unknown':
        on_tpu = _default_backend_is_tpu_fail_closed()
        if on_tpu and not _allow_over_budget_enabled():
            return False
        return True
    return False


_DEFAULT_EXECUTABLE_FITS = executable_fits


def _fits_monkeypatched() -> bool:
    return executable_fits is not _DEFAULT_EXECUTABLE_FITS


def _admit_executable(
    executable,
    *,
    param_bytes: float,
    mem_report: dict | None,
    on_tpu: bool,
    fits_patched: bool | None = None,
) -> tuple[AdmissionDecision, bool]:
    admission = evaluate_executable_admission(
        executable,
        resident_arg_bytes=param_bytes,
        memory_report=mem_report,
    )
    patched = _fits_monkeypatched() if fits_patched is None else fits_patched
    if patched:
        with _resident_arg_bytes_context(param_bytes):
            fits = bool(executable_fits(executable))
        if not fits and admission.status == 'admitted':
            admission = replace(admission, status='rejected_over_budget', reason='policy_override_rejected')
    else:
        fits = admission.status == 'admitted' or (admission.status == 'unknown' and not on_tpu)
    return admission, fits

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
    if fast_kernels and attention_backend not in (ATTENTION_FALLBACK_BACKEND, 'stock', 'xla'):
        from bindcraft import _accel_tpu
        if _accel_tpu.is_tpu_backend() and attention_backend == 'pallas':
            if _accel_tpu.tpu_tri_attn_available(require_all=False):
                max_unchunked = _accel_tpu.recommended_tpu_unchunked_max_len(is_inference=is_inference, flash_attn=True)
                return LARGE_COMPLEX_SUBBATCH_SIZE if residue_count > max_unchunked else None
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


@functools.partial(jax.tree_util.register_dataclass,
                   data_fields=('masks', 'state'), meta_fields=('update', 'chains'))
@dataclass(frozen=True)
class _FusedUpdate:
    """Specialize the JIT on the update and chain mapping. Pass masks and moments as arrays."""
    masks: dict[str, Array]
    state: object
    update: Callable
    chains: tuple[tuple[str, str], ...]

    def apply(self, sequences, gradients, softmax_weight, temperature):
        logits, stacked = {}, {}
        for name, canonical in self.chains:
            n = self.masks[name].shape[0]
            logits[name] = sequences[canonical][:n].astype(jnp.float32)
            stacked[name] = gradients[canonical][:n][None]
        return self.update(logits, stacked, self.masks, self.state, softmax_weight, temperature)


@dataclass
class _CompiledGradEntry:
    executable: Callable
    record: ExecutedGraphRecord
    fenced: bool = False
    admission: AdmissionDecision | None = None
    admitted_with_override: bool = False
    token: tuple[Callable, int] | None = None


@dataclass
class _CompiledPredictionEntry:
    executable: Callable
    subbatch: int | None
    fenced: bool = False
    record: ExecutedGraphRecord | None = None
    admission: AdmissionDecision | None = None
    admitted_with_override: bool = False

    @property
    def memory_report(self) -> Mapping | None:
        return self.record.memory_report if self.record is not None else None

    @property
    def hlo_report(self) -> Mapping | None:
        return self.record.hlo_report if self.record is not None else None

    @property
    def actual_attention_backend(self) -> str | None:
        return self.record.executed_attention_backend if self.record is not None else None


class AlphaFoldDesignModel(DifferentiableProteinPredictor):
    def __init__(self, presets: str | tuple[str, ...]='model_1_ptm', data_dir: str | None=None, key: Array | None=None, max_cache_size: int=8, models: tuple[str, ...] | None=None, num_recycle: int=1, cyclic_offset_mode: str='direction', subbatch_size: int | None | str='auto', length_bucket_size: int | None=None, attention_backend: str='auto', use_cueq: bool=False, use_remat: bool=True, dropout: bool=True, multi_chain_binders: tuple[tuple[str, ...], ...]=(), target_pad_length: int=0, target_flexibility: float=0.0, large_complex_initialization: bool=False, amino_acid_bias: dict[str, float] | None=None, fast_kernels: bool | None=None, is_validation: bool=False, variable_length: bool | None=None, target_chain: str | None=None):
        from bindcraft.settings import resolve_fast_kernels
        self.fast_kernels = resolve_fast_kernels({'fast_kernels': True if fast_kernels is None else bool(fast_kernels)})
        self.is_validation = bool(is_validation)
        self.variable_length = bool(target_pad_length) if variable_length is None else (bool(variable_length) or bool(target_pad_length))
        self.target_chain = target_chain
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
                from bindcraft import _accel_cuda, _accel_tpu
                if _accel_cuda.is_cuda_backend() or _accel_tpu.is_tpu_backend():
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
        self.length_bucket_size = af2_length_bucket({}) if length_bucket_size is None else length_bucket_size
        self.requested_attention_backend = attention_backend
        self.tpu_remat_policy = _tpu_remat_policy(self.fast_kernels)
        self.tpu_runtime_policy, self.tpu_kernel_config = _resolve_tpu_runtime_policy(
            fast_kernels=self.fast_kernels,
            attention_backend=attention_backend,
            role=('val' if self.is_validation else 'grad'),
        )
        self.attention_backend = accel.supported_attention_backend(attention_backend)
        self.use_cueq = use_cueq
        self.use_remat = use_remat
        self.model_families: dict[str, tuple] = {}
        self.model_family_models: dict[tuple, str] = {}
        self.alphafold_runners: dict[tuple, af_model.RunModel] = {}
        self.model_parameters: dict[str, object] = {}
        self._param_tree_sigs: dict[str, tuple] = {}
        self._param_tree_bytes: dict[str, float] = {}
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
        use_bf16_residency = af_utils.bf16_weight_residency_enabled()
        parallel_loader = getattr(model_weights, 'load_alphafold_model_parameters', None)
        loaded_parameters: dict[str, object] = {}
        if data_dir and parallel_loader is not None:
            loaded_parameters = parallel_loader(
                self.presets,
                data_dir=data_dir,
                fuse=True,
                bf16_residency=use_bf16_residency,
                loader=af_data.get_model_haiku_params,
            )
        else:
            for model_name in self.presets:
                loaded_parameters[model_name] = af_data.get_model_haiku_params(model_name=model_name, data_dir=data_dir, fuse=True, bf16_residency=use_bf16_residency) if data_dir else None
        for model_name in self.presets:
            model_parameters = loaded_parameters.get(model_name)
            if model_parameters is None:
                raise ValueError(f'no AlphaFold parameters for {model_name!r} in data_dir {data_dir!r}; run "bindcraft fetch-weights" to download them')
            self.model_parameters[model_name] = model_parameters
            p_leaves, p_treedef = jax.tree_util.tree_flatten(model_parameters)
            self._param_tree_sigs[model_name] = (p_treedef, tuple((getattr(leaf, 'shape', None), str(getattr(leaf, 'dtype', type(leaf)))) for leaf in p_leaves))
            self._param_tree_bytes[model_name] = float(sum(int(getattr(leaf, 'nbytes', 0) or 0) for leaf in p_leaves))
        self.prediction_compile_cache = CompiledModelCache(max_cache_size)
        self.gradient_compile_cache = _GradientCompileCache(max_cache_size, on_evict=self._invalidate_grad_compile_key)
        self.prediction_executables = CompiledModelCache(max_cache_size)
        self._compiled_grad_exec_keys = CompiledModelCache(max_cache_size * 4)
        self._grad_static_pack_cache: OrderedDict = OrderedDict()
        self._pred_static_pack_cache: OrderedDict = OrderedDict()
        self._prefix_mask_cache: OrderedDict = OrderedDict()
        self.shape_attention_backend: dict = {}
        self.shape_subbatch_size: dict = {}
        self._shape_tri_attn_override: dict = {}
        self._shape_fallback_history: dict = {}
        self.prediction_shape_subbatch: dict = {}
        self.executed_lengths: set = set()
        self._grad_fence_tokens: dict[tuple, tuple[Callable, int]] = {}
        self.last_attention_backend = self.attention_backend
        self.last_subbatch_size: int | None | str = self.subbatch_size
        self.last_compiled_grad_record: ExecutedGraphRecord | None = None
        self.last_executed_grad_record: ExecutedGraphRecord | None = None
        self.last_compiled_val_record: ExecutedGraphRecord | None = None
        self.last_executed_val_record: ExecutedGraphRecord | None = None
        self._last_active_record: ExecutedGraphRecord | None = None

    @property
    def last_grad_record(self) -> ExecutedGraphRecord | None:
        return getattr(self, 'last_executed_grad_record', None)

    @last_grad_record.setter
    def last_grad_record(self, value: ExecutedGraphRecord | None) -> None:
        self.last_executed_grad_record = value

    @property
    def last_val_record(self) -> ExecutedGraphRecord | None:
        return getattr(self, 'last_executed_val_record', None)

    @last_val_record.setter
    def last_val_record(self, value: ExecutedGraphRecord | None) -> None:
        self.last_executed_val_record = value

    def _install_compiled_grad_record(self, record: ExecutedGraphRecord) -> None:
        self.last_compiled_grad_record = record

    def _install_compiled_val_record(self, record: ExecutedGraphRecord) -> None:
        self.last_compiled_val_record = record

    def _install_grad_record(self, record: ExecutedGraphRecord) -> None:
        self.last_compiled_grad_record = record
        self.last_executed_grad_record = record
        self._last_active_record = record
        self.last_attention_backend = record.executed_attention_backend
        self.last_subbatch_size = record.executed_subbatch_size

    def _install_val_record(self, record: ExecutedGraphRecord) -> None:
        self.last_compiled_val_record = record
        self.last_executed_val_record = record
        self._last_active_record = record
        self.last_subbatch_size = record.executed_subbatch_size

    def _static_no_dropout(self, dropout: bool | None=None, *, is_validation: bool | None=None) -> bool:
        validation_mode = self.is_validation if is_validation is None else bool(is_validation)
        effective_dropout = getattr(self, 'dropout', True) if dropout is None else bool(dropout)
        return bool(self.fast_kernels and validation_mode and not bool(effective_dropout))

    @staticmethod
    def _cuda_kernel_env_identity() -> tuple:
        """Trace-time CUDA options shared by runner, prediction and gradient caches."""
        keys = (
            'BC2_CUDA_PALLAS_TRIMUL_PROLOGUE',
            'BC2_CUDA_TRIATTN_LAYOUT',
            'BC2_CUDA_FUSED_TRANSITION',
            'BC2_CUDA_FUSED_TRANSITION_MIN_N',
            'BC2_CUDA_PT_BLOCK_M',
            'BC2_CUDA_PT_BLOCK_H',
            'BC2_CUDA_PT_NUM_WARPS',
            'BC2_CUDA_PT_NUM_STAGES',
            'BC2_CUDA_LN_IMPL',
            'BC2_CUDA_LN_BLOCK_M',
            'BC2_CUDA_LN_NUM_WARPS',
            'BC2_CUDA_LN_NUM_STAGES',
            'BC2_CUDA_LN_BWD_IMPL',
            'BC2_CUDA_LN_OPT_REMAT',
            'BC2_CUDA_LN_JAX_BWD_MAX_M',
            'BC2_CUDA_SM90_CUDNN_TRI_ATTN',
            'BC2_CUDA_FOLDJET_TRIMUL',
            'BC2_CUDA_FOLDJET_TRIATTN',
            'BC2_CUDA_FOLDJET_TRIATTN_PAD',
            'BC2_CUDA_FOLDJET_FUSED_DROPOUT',
            'BC2_CUDA_FOLDJET_TRIATTN_SPLIT',
            'BC2_CUDA_FOLDJET_TRIMUL_DXN_MODE',
            'BC2_CUDA_FOLDJET_TRIMUL_PAD',
            'BC2_CUDA_FOLDJET_TRIMUL_MIN_L',
            'BC2_CUDA_FOLDJET_CMDBUF',
            'BC2_CUDA_ASYNC_STEP',
            'BC2_CUDA_FOLDJET_TRIATTN_FUSE_F1',
            'BC2_CUDA_FOLDJET_TRIATTN_FUSE_F3',
            'BC2_CUDA_FOLDJET_TRIATTN_F1_MT1',
            'BC2_CUDA_FOLDJET_TRIATTN_F3_NW4',
            'BC2_CUDA_FOLDJET_TRIATTN_DB_ATOMIC',
            'BC2_CUDA_FOLDJET_TRIATTN_FUSE_B3',
            'BC2_CUDA_FOLDJET_TRIATTN_FUSE_B1',
            'BC2_CUDA_FOLDJET_TRIATTN_NO_DY_COPY',
            'BC2_CUDA_FOLDJET_TRIATTN_BM',
            'BC2_CUDA_FOLDJET_TRIATTN_SCRATCH_POOL',
            'BC2_CUDA_FOLDJET_CUBLASLT',
            'BC2_CUDA_REMAT_MODE',
            'BC2_CUDA_REMAT_POLICY',
            'BC2_CUDA_REMAT_TAIL_BLOCKS',
            'BC2_CUDA_REMAT_PREVENT_CSE',
            'BC2_CUDA_REMAT_VRAM_SAFE',
            'BC2_CUDA_SINGLE_SEQ_OPT',
            'BC2_CUDA_MSACOL2_OPT',
            'BC2_CUDA_MSAROW_FUSED_BIAS',
            'BC2_CUDA_OPM_FAST',
            'BC2_CUDA_REC0_BB_ONLY',
            'BC2_CUDA_FAST_IPA',
            'BC2_CUDA_FAST_IPA_IJH_MODE',
        )
        return tuple(os.environ.get(key, '').strip().lower() or None for key in keys)

    def _cached_sm90_tri_attn_layout(self, arr: Array, *, is_flags: bool) -> tuple[str, Array | None]:
        """Resolve per-state SM90 cuDNN triangle-attention layout mode & cached int32 kv_perm.

        Returns ``(mode, kv_perm)`` where ``mode`` is:
          - ``'off'``: SM90 disabled / non-Hopper in auto / tracer / non-factorizable mask
            (ZERO host sync when SM90 is off or on non-Hopper GPUs in ``'auto'`` mode).
          - ``'prefix'``: contiguous right-padded prefix (zero-gather fast path, ``kv_perm=None``).
          - ``'kv_perm'``: interior padding gap factorizable from 1D mask
            (``kv_perm`` is a cached ``int32[S]`` bijection).
        """
        from bindcraft import _accel_cuda
        sm90_mode = _accel_cuda.sm90_cudnn_tri_attn_mode()
        if sm90_mode == '0' or (sm90_mode == 'auto' and _accel_cuda.cuda_compute_capability() != (9, 0)):
            return 'off', None
        if not _is_concrete_array(arr):
            return 'off', None
        cache_key = ('kv_layout', bool(is_flags), id(arr))
        lock = getattr(self, '_state_lock', None)
        if lock is not None:
            with lock:
                cache = self.__dict__.setdefault('_prefix_mask_cache', OrderedDict())
                cached = _lru_cache_get(cache, cache_key)
        else:
            cache = self.__dict__.setdefault('_prefix_mask_cache', OrderedDict())
            cached = _lru_cache_get(cache, cache_key)
        if cached is not None:
            return cached[0], cached[1]
        host_arr = np.asarray(arr)
        if is_flags:
            valid = (host_arr & int(ResidueFlags.PADDING)) == 0
            is_prefix, needs_perm, perm_np = _accel_cuda.analyze_prefix_or_kv_perm(valid)
        else:
            is_prefix, needs_perm, perm_np = _accel_cuda.analyze_prefix_or_kv_perm(host_arr)
        if is_prefix:
            mode, kv_perm = 'prefix', None
        elif needs_perm and perm_np is not None:
            mode = 'kv_perm'
            kv_perm = jnp.asarray(perm_np, dtype=jnp.int32)
        else:
            mode, kv_perm = 'off', None
        entry = (mode, kv_perm, arr)
        if lock is not None:
            with lock:
                cache = self.__dict__.setdefault('_prefix_mask_cache', OrderedDict())
                _lru_cache_set(cache, cache_key, entry, max_size=16)
        else:
            cache = self.__dict__.setdefault('_prefix_mask_cache', OrderedDict())
            _lru_cache_set(cache, cache_key, entry, max_size=16)
        return mode, kv_perm

    def _cached_contiguous_prefix_mask(self, arrays: tuple[Array, ...], *, is_flags: bool) -> bool:
        """Compute & cache host-side contiguous prefix mask status once per static pack."""
        from bindcraft import _accel_cuda
        sm90_mode = _accel_cuda.sm90_cudnn_tri_attn_mode()
        if sm90_mode == '0' or (sm90_mode == 'auto' and _accel_cuda.cuda_compute_capability() != (9, 0)):
            return False
        if not arrays or not _is_cacheable_static_arrays(arrays):
            return False
        cache_key = (bool(is_flags), tuple(id(a) for a in arrays))
        lock = getattr(self, '_state_lock', None)
        if lock is not None:
            with lock:
                cache = self.__dict__.setdefault('_prefix_mask_cache', OrderedDict())
                cached = _lru_cache_get(cache, cache_key)
        else:
            cache = self.__dict__.setdefault('_prefix_mask_cache', OrderedDict())
            cached = _lru_cache_get(cache, cache_key)
        if cached is not None:
            return bool(cached[0])
        is_prefix = True
        for arr in arrays:
            host_arr = np.asarray(arr)
            if is_flags:
                valid = (host_arr & int(ResidueFlags.PADDING)) == 0
                ok = _accel_cuda.is_contiguous_prefix_mask(valid)
            else:
                ok = _accel_cuda.is_contiguous_prefix_mask(host_arr)
            if not ok:
                is_prefix = False
                break
        if lock is not None:
            with lock:
                cache = self.__dict__.setdefault('_prefix_mask_cache', OrderedDict())
                _lru_cache_set(cache, cache_key, (is_prefix, arrays))
        else:
            cache = self.__dict__.setdefault('_prefix_mask_cache', OrderedDict())
            _lru_cache_set(cache, cache_key, (is_prefix, arrays))
        return is_prefix

    def _prediction_base_shape_key(
        self,
        model: str,
        padded_residue_count: int,
        *,
        num_recycle: int,
        target_flexibility: float,
        large_complex_initialization: bool,
        static_no_dropout: bool,
        contiguous_prefix_mask: bool = False,
        tri_attn_kv_perm_enabled: bool = False,
    ) -> tuple:
        return (self.model_families[model], padded_residue_count, self.multi_chain_binders, num_recycle, target_flexibility, large_complex_initialization, self.fast_kernels, self.is_validation, bool(static_no_dropout), getattr(self, 'tpu_kernel_config', ()), self._cuda_kernel_env_identity(), af_utils.bf16_pair_output_env_enabled(), bool(contiguous_prefix_mask), bool(tri_attn_kv_perm_enabled))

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
        attention_backend: str | None = None,
        tri_attn_override: str | None = None,
        contiguous_prefix_mask: bool = False,
        tri_attn_kv_perm_enabled: bool = False,
    ) -> tuple:
        if subbatch_size == 'auto':
            base_key = self._prediction_base_shape_key(model, padded_residue_count, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization, static_no_dropout=static_no_dropout, contiguous_prefix_mask=contiguous_prefix_mask, tri_attn_kv_perm_enabled=tri_attn_kv_perm_enabled)
            learned = getattr(self, 'prediction_shape_subbatch', {})
            if base_key in learned:
                subbatch = learned[base_key]
            else:
                subbatch = resolve_subbatch_size(padded_residue_count, self.subbatch_size, fast_kernels=self.fast_kernels, attention_backend=attention_backend or self.attention_backend, is_inference=True)
        else:
            subbatch = subbatch_size
        eff_backend = attention_backend or self.attention_backend
        return (self.model_families[model], padded_residue_count, subbatch, self.multi_chain_binders, num_recycle, target_flexibility, large_complex_initialization, self.fast_kernels, self.is_validation, bool(static_no_dropout), getattr(self, 'tpu_kernel_config', ()), eff_backend, tri_attn_override, self._cuda_kernel_env_identity(), af_utils.bf16_pair_output_env_enabled(), bool(contiguous_prefix_mask), bool(tri_attn_kv_perm_enabled))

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

    def has_matching_prediction_exec(
        self,
        model_name: str,
        padded_len: int,
        cfg=None,
        *,
        atoms_dtype,
        sequence_dtype,
    ) -> bool:
        """Check whether an in-memory compiled prediction executable matches shape AND dtypes."""
        execs = getattr(self, 'prediction_executables', None)
        compiled_map = getattr(execs, 'compiled_functions', None) if execs is not None else None
        if not isinstance(compiled_map, dict):
            return False
        want_seq = str(jnp.dtype(sequence_dtype))
        want_atoms = str(jnp.dtype(atoms_dtype))

        def _probe() -> bool:
            nr = cfg[0] if cfg is not None else self.num_recycle
            tf = cfg[1] if cfg is not None else self.target_flexibility
            lci = cfg[2] if cfg is not None else self.large_complex_initialization
            static_no_dropout = self._static_no_dropout(None)
            base_key = self._prediction_base_shape_key(
                model_name, padded_len,
                num_recycle=nr, target_flexibility=tf,
                large_complex_initialization=lci, static_no_dropout=static_no_dropout,
            )
            subbatch_cfg = self.subbatch_size
            for exec_key, entry in compiled_map.items():
                if exec_key[0] != base_key:
                    continue
                if subbatch_cfg != 'auto' and getattr(entry, 'subbatch', subbatch_cfg) != subbatch_cfg:
                    continue
                # _args_signature layout: (param_sig, treedef, leaves_sigs)
                # prediction_arguments[1:] = (call_key, sequence, atoms, ...)
                arg_sig = exec_key[1] if len(exec_key) > 1 else None
                if not (isinstance(arg_sig, tuple) and len(arg_sig) >= 3 and isinstance(arg_sig[2], tuple) and len(arg_sig[2]) >= 3):
                    continue
                seq_sig, atoms_sig = arg_sig[2][1], arg_sig[2][2]
                if len(seq_sig) >= 2 and len(atoms_sig) >= 2 and seq_sig[1] == want_seq and atoms_sig[1] == want_atoms:
                    return True
            return False

        lock = getattr(self, '_state_lock', None)
        if lock is not None:
            with lock:
                return _probe()
        return _probe()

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

    def _alphafold_runner(self, model_family: tuple, subbatch_size: int | None, attention_backend: str | None=None, *, intermediate_recycle: bool=False, is_validation: bool | None=None, empty_extra_msa: bool | None=None, static_no_dropout: bool | None=None, contiguous_prefix_mask: bool=False, tri_attn_kv_perm_enabled: bool=False, force_full_remat: bool=False) -> af_model.RunModel:
        attention_backend = attention_backend or self.attention_backend
        validation_mode = self.is_validation if is_validation is None else bool(is_validation)
        # AlphaFoldDesignModel always feeds alphafold_input_features(), whose extra_msa_mask is all-zero.
        skip_empty_extra = self.fast_kernels if empty_extra_msa is None else bool(empty_extra_msa)
        if static_no_dropout is None:
            use_static_no_dropout = self._static_no_dropout(is_validation=validation_mode)
        else:
            use_static_no_dropout = bool(static_no_dropout and self.fast_kernels and validation_mode)
        effective_remat = False if intermediate_recycle else self.use_remat
        tpu_remat_policy = getattr(self, 'tpu_remat_policy', _tpu_remat_policy(self.fast_kernels))
        requested_attention_backend = getattr(self, 'requested_attention_backend', attention_backend)
        from bindcraft.af.alphafold.model import remat_policy as _remat_policy
        _raw_cuda_remat, _ = _remat_policy.read_remat_mode_env()
        cuda_remat_mode = (
            _remat_policy.canonicalize_remat_mode(_raw_cuda_remat, default=_remat_policy.default_remat_mode())
            if (effective_remat and not validation_mode and not force_full_remat)
            else 'full'
        )
        cuda_remat_tail_blocks = (
            _remat_policy.parse_tail_blocks_env()
            if (effective_remat and not validation_mode)
            else None
        )
        cuda_remat_prevent_cse = (
            _remat_policy.resolve_prevent_cse()
            if (effective_remat and not validation_mode)
            else True
        )
        cuda_remat_vram_safe = (
            _remat_policy.resolve_vram_safe()
            if (effective_remat and not validation_mode)
            else True
        )
        remat_identity = (
            self._grad_remat_identity()
            if (effective_remat and not validation_mode)
            else None
        )
        bf16_pair_output = af_utils.bf16_pair_output_env_enabled()
        runner_key = (
            model_family,
            subbatch_size,
            attention_backend,
            requested_attention_backend,
            self.use_cueq,
            effective_remat,
            tpu_remat_policy,
            self.fast_kernels,
            validation_mode,
            intermediate_recycle,
            skip_empty_extra,
            use_static_no_dropout,
            getattr(self, 'tpu_kernel_config', ()),
            self._cuda_kernel_env_identity(),
            remat_identity,
            cuda_remat_mode,
            bf16_pair_output,
            bool(contiguous_prefix_mask),
            bool(tri_attn_kv_perm_enabled),
        )
        with self._state_lock:
            alphafold_runner = self.alphafold_runners.get(runner_key)
        if alphafold_runner is None:
            model_name = self.model_family_models[model_family]
            use_multimer = 'multimer' in model_name
            model_config = copy.deepcopy(af_config.model_config(model_name))
            model_config.model.global_config.use_dgram = False
            model_config.model.global_config.use_remat = effective_remat
            model_config.model.global_config.tpu_remat_policy = tpu_remat_policy
            model_config.model.global_config.cuda_remat_mode = cuda_remat_mode
            model_config.model.global_config.cuda_remat_tail_blocks = cuda_remat_tail_blocks
            model_config.model.global_config.cuda_remat_prevent_cse = cuda_remat_prevent_cse
            model_config.model.global_config.cuda_remat_vram_safe = cuda_remat_vram_safe
            model_config.model.global_config.bfloat16 = True
            model_config.model.global_config.bf16_pair_output = bf16_pair_output
            model_config.model.global_config.subbatch_size = subbatch_size
            model_config.model.global_config.attention_backend = attention_backend
            model_config.model.global_config.requested_attention_backend = requested_attention_backend
            model_config.model.global_config.use_cueq = self.use_cueq
            model_config.model.global_config.fast_kernels = self.fast_kernels
            model_config.model.global_config.validation_mode = validation_mode
            model_config.model.global_config.intermediate_recycle = bool(intermediate_recycle)
            model_config.model.global_config.empty_extra_msa = skip_empty_extra
            model_config.model.global_config.deterministic = use_static_no_dropout
            model_config.model.global_config.contiguous_prefix_mask = bool(contiguous_prefix_mask)
            model_config.model.global_config.tri_attn_kv_perm_enabled = bool(tri_attn_kv_perm_enabled)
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
        if len(self.models) == 1:
            return self.models[0]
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

    def _compiled_complex_prediction(self, model: str, padded_length: int, *, num_recycle: int | None=None, target_flexibility: float | None=None, large_complex_initialization: bool | None=None, static_no_dropout: bool | None=None, subbatch_size: int | None | str='auto', attention_backend: str | None=None, tri_attn_override: str | None=None, contiguous_prefix_mask: bool=False, tri_attn_kv_perm_enabled: bool=False) -> Callable:
        model_family = self.model_families[model]
        num_recycle = self.num_recycle if num_recycle is None else num_recycle
        target_flexibility = self.target_flexibility if target_flexibility is None else target_flexibility
        large_complex_initialization = self.large_complex_initialization if large_complex_initialization is None else large_complex_initialization
        use_static_no_dropout = self._static_no_dropout() if static_no_dropout is None else bool(static_no_dropout and self.fast_kernels and self.is_validation)
        eff_backend = attention_backend or self.attention_backend
        if subbatch_size == 'auto':
            effective_subbatch = resolve_subbatch_size(padded_length, self.subbatch_size, fast_kernels=self.fast_kernels, attention_backend=eff_backend, is_inference=True)
        else:
            effective_subbatch = subbatch_size
        cache_key = self._prediction_shape_key(model, padded_length, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization, static_no_dropout=use_static_no_dropout, subbatch_size=effective_subbatch, attention_backend=eff_backend, tri_attn_override=tri_attn_override, contiguous_prefix_mask=contiguous_prefix_mask, tri_attn_kv_perm_enabled=tri_attn_kv_perm_enabled)
        with self._state_lock:
            compiled_prediction = self.prediction_compile_cache.get(cache_key)
        if compiled_prediction is None:
            alphafold_runner = self._alphafold_runner(model_family, effective_subbatch, eff_backend, static_no_dropout=use_static_no_dropout, contiguous_prefix_mask=contiguous_prefix_mask, tri_attn_kv_perm_enabled=tri_attn_kv_perm_enabled)
            recycle_runner = self._alphafold_runner(model_family, effective_subbatch, eff_backend, intermediate_recycle=True, static_no_dropout=use_static_no_dropout, contiguous_prefix_mask=contiguous_prefix_mask, tri_attn_kv_perm_enabled=tri_attn_kv_perm_enabled) if (self.fast_kernels and num_recycle > 0) else None
            # Scoped to CUDA validation (measured 34-40% cold compile speedup; Metal kept on unrolled path until validated).
            scan_recycles = bool(self.fast_kernels and self.is_validation and num_recycle >= 2 and not _apple.is_metal_backend())
            in_jit_align = bool(self.fast_kernels)
            cyclic_offset_mode = self.cyclic_offset_mode
            amino_acid_bias = self.amino_acid_bias
            tpu_policy = getattr(self, 'tpu_runtime_policy', None)
            from bindcraft import _accel_tpu
            atom_pos_dtype = jnp.float32 if _accel_tpu.is_tpu_backend() else jnp.float16
            def _eval_predict_complex_arrays(model_parameters: Array, key: Array, sequence: Array, atoms: Array, atom_mask: Array, residue_index: Array, asym_id: Array, entity_id: Array, interface_asym_id: Array, seq_mask: Array, flags: Array, dropout: Array, softmax_weight: Array, one_hot_weight: Array, temperature: Array, logit_scale: Array, tri_attn_kv_perm: Array | None=None):
                with _tpu_runtime_policy_context(tpu_policy):
                    sequence_features, sequence_profile = prepare_design_sequence_features(sequence, flags, softmax_weight, one_hot_weight, temperature, logit_scale, amino_acid_bias)
                    model_inputs = alphafold_input_features(sequence_features, sequence_profile, atoms, atom_mask, residue_index, asym_id, seq_mask, flags, dropout, cyclic_offset_mode, entity_id, target_flexibility, large_complex_initialization, tri_attn_kv_perm=tri_attn_kv_perm)
                    if tri_attn_override is not None:
                        from bindcraft import _pallas_tpu
                        with _pallas_tpu.tri_attn_mode_override_context(tri_attn_override):
                            alphafold_outputs = recycled_alphafold_outputs(alphafold_runner, model_parameters, key, model_inputs, num_recycle, recycle_runner=recycle_runner, scan_recycles=scan_recycles)
                    else:
                        alphafold_outputs = recycled_alphafold_outputs(alphafold_runner, model_parameters, key, model_inputs, num_recycle, recycle_runner=recycle_runner, scan_recycles=scan_recycles)
                    predicted_atom_positions = alphafold_outputs['structure_module']['final_atom_positions'].astype(atom_pos_dtype)
                    predicted_atom_mask = alphafold_outputs['structure_module']['final_atom_mask'].astype(bool)
                    if in_jit_align:
                        predicted_atom_positions = align_prediction_to_target_template(predicted_atom_positions, predicted_atom_mask, atoms, atom_mask, flags)
                    return predicted_atom_positions, predicted_atom_mask, alphafold_prediction_metrics(alphafold_outputs, seq_mask, interface_asym_id)
            if tri_attn_kv_perm_enabled:
                def predict_complex_arrays(model_parameters: Array, key: Array, sequence: Array, atoms: Array, atom_mask: Array, residue_index: Array, asym_id: Array, entity_id: Array, interface_asym_id: Array, seq_mask: Array, flags: Array, dropout: Array, softmax_weight: Array, one_hot_weight: Array, temperature: Array, logit_scale: Array, tri_attn_kv_perm: Array):
                    return _eval_predict_complex_arrays(model_parameters, key, sequence, atoms, atom_mask, residue_index, asym_id, entity_id, interface_asym_id, seq_mask, flags, dropout, softmax_weight, one_hot_weight, temperature, logit_scale, tri_attn_kv_perm=tri_attn_kv_perm)
            else:
                def predict_complex_arrays(model_parameters: Array, key: Array, sequence: Array, atoms: Array, atom_mask: Array, residue_index: Array, asym_id: Array, entity_id: Array, interface_asym_id: Array, seq_mask: Array, flags: Array, dropout: Array, softmax_weight: Array, one_hot_weight: Array, temperature: Array, logit_scale: Array):
                    return _eval_predict_complex_arrays(model_parameters, key, sequence, atoms, atom_mask, residue_index, asym_id, entity_id, interface_asym_id, seq_mask, flags, dropout, softmax_weight, one_hot_weight, temperature, logit_scale)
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

    def _static_pack_get(self, attr_name: str, pack_key):
        lock = getattr(self, '_state_lock', None)
        with lock if lock is not None else nullcontext():
            cache = self.__dict__.setdefault(attr_name, OrderedDict())
            return _lru_cache_get(cache, pack_key)

    def _static_pack_set(self, attr_name: str, pack_key, entry) -> None:
        lock = getattr(self, '_state_lock', None)
        with lock if lock is not None else nullcontext():
            cache = self.__dict__.setdefault(attr_name, OrderedDict())
            _lru_cache_set(cache, pack_key, entry)

    def _pad_cached_seq(self, seq_cache: dict, name: str, raw_seq, target_len: int):
        lock = getattr(self, '_state_lock', None)
        ctx = lock if lock is not None else nullcontext()
        with ctx:
            cached_seq = seq_cache.get(name)
        if cached_seq is not None and raw_seq is cached_seq[0]:
            return cached_seq[1]
        pad_amt = target_len - int(raw_seq.shape[0])
        padded_seq = jnp.pad(raw_seq, ((0, pad_amt), (0, 0))) if pad_amt > 0 else raw_seq
        if _is_concrete_array(raw_seq) and _is_concrete_array(padded_seq):
            with ctx:
                seq_cache[name] = (raw_seq, padded_seq)
        return padded_seq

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
        cacheable = _static_pack_cache_enabled() and _is_cacheable_static_arrays(raw_static_arrays)
        model_family_kind = self.model_families[model][0]
        pack_key = (model_family_kind, bucket_size, self.target_pad_length, self.multi_chain_binders, chain_names, true_lengths, tuple(id(a) for a in raw_static_arrays)) if cacheable else None
        entry = self._static_pack_get('_pred_static_pack_cache', pack_key) if cacheable else None
        if entry is not None:
            chain_lengths, residue_count, padded_residue_count, padding_length, atoms, atom_mask, flags, residue_index, asym_id, entity_id, interface_asym_id, seq_mask, seq_cache, _strong_refs = entry
            padded_seqs = [
                self._pad_cached_seq(seq_cache, name, protein_complex[name].sequence, chain_length)
                for name, chain_length in zip(chain_names, chain_lengths)
            ]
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
            packed_arrays = (atoms, atom_mask, flags, residue_index, asym_id, entity_id, interface_asym_id, seq_mask)
            if _all_concrete_leaves(packed_arrays):
                seq_cache = {
                    name: (protein_complex[name].sequence, padded_complex[name].sequence)
                    for name in chain_names
                    if _is_concrete_array(protein_complex[name].sequence) and _is_concrete_array(padded_complex[name].sequence)
                }
                if not _contains_tracer(seq_cache):
                    new_entry = (chain_lengths, residue_count, padded_residue_count, padding_length, atoms, atom_mask, flags, residue_index, asym_id, entity_id, interface_asym_id, seq_mask, seq_cache, raw_static_arrays)
                    self._static_pack_set('_pred_static_pack_cache', pack_key, new_entry)
        return chain_names, true_lengths, chain_lengths, residue_count, padded_residue_count, sequence, atoms, atom_mask, flags, residue_index, asym_id, entity_id, interface_asym_id, seq_mask

    def _pack_gradient_inputs(self, protein_states: ProteinStates, bucket_size: int):
        state_names = canonical_state_names(protein_states)
        chain_names = canonical_chain_names(protein_states, state_names, getattr(self, 'target_chain', None))
        renamed_states = renamed_protein_states(protein_states, state_names, chain_names)
        raw_shape_parts = []
        raw_static_arrays = []
        raw_shared_sequences: dict[str, Array] = {}
        for s_name in renamed_states:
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
        cacheable = _static_pack_cache_enabled() and _is_cacheable_static_arrays(raw_static_tuple)
        pack_key = (bucket_size, self.target_pad_length, tuple(raw_shape_parts), tuple(id(a) for a in raw_static_tuple)) if cacheable else None
        entry = self._static_pack_get('_grad_static_pack_cache', pack_key) if cacheable else None
        if entry is not None:
            complex_shapes, shared_chain_names, shared_chain_lengths, padded_static_chains, state_templates, seq_cache, _strong_refs = entry
            sequences = {
                name: self._pad_cached_seq(seq_cache, name, raw_shared_sequences[name], shared_chain_lengths[name])
                for name in shared_chain_names
            }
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
            if _all_concrete_leaves(padded_static_chains) and _all_concrete_leaves(state_templates):
                seq_cache = {
                    name: (raw_shared_sequences[name], sequences[name])
                    for name in shared_chain_names
                    if _is_concrete_array(raw_shared_sequences[name]) and _is_concrete_array(sequences[name])
                }
                if not _contains_tracer(seq_cache):
                    new_entry = (complex_shapes, shared_chain_names, shared_chain_lengths, padded_static_chains, state_templates, seq_cache, raw_static_tuple)
                    self._static_pack_set('_grad_static_pack_cache', pack_key, new_entry)
        return state_names, chain_names, complex_shapes, shared_chain_names, shared_chains, sequences, state_templates

    @staticmethod
    def _grad_loss_signature(losses: dict[str, DesignLoss]) -> tuple:
        return tuple((name, losses[name].function, losses[name].required_states) for name in sorted(losses))

    @staticmethod
    def _grad_loss_lock_signature(losses: dict[str, DesignLoss]) -> tuple:
        return tuple(
            (name, _deterministic_callable_key(losses[name].function), tuple(sorted(losses[name].required_states)))
            for name in sorted(losses)
        )

    def _grad_compile_lock_key(
        self,
        shape_signature: tuple,
        losses: dict[str, DesignLoss],
        attention_backend: str,
        subbatch_size: int | None | str,
        arg_sig: tuple,
    ) -> tuple:
        return ('grad', shape_signature, self._grad_loss_lock_signature(losses), attention_backend, subbatch_size, arg_sig)
    def _grad_state_subbatch_sizes(self, complex_shapes: tuple, attention_backend: str, subbatch_size: int | None | str) -> tuple:
        return tuple(
            (state_name, resolve_subbatch_size(sum(chain_lengths), subbatch_size, fast_kernels=self.fast_kernels, attention_backend=attention_backend))
            for state_name, _, chain_lengths in complex_shapes
        )

    def _grad_remat_identity(self) -> tuple:
        from bindcraft.af.alphafold.model import remat_policy as _remat_policy
        raw_mode, _ = _remat_policy.read_remat_mode_env()
        canon_mode = _remat_policy.canonicalize_remat_mode(raw_mode, default=_remat_policy.default_remat_mode())
        tail_override = _remat_policy.parse_tail_blocks_env()
        prevent_cse = _remat_policy.resolve_prevent_cse()
        vram_safe = _remat_policy.resolve_vram_safe()
        return (
            bool(getattr(self, 'use_remat', True)),
            getattr(self, 'remat_policy', None),
            canon_mode,
            tail_override,
            prevent_cse,
            vram_safe,
            self._cuda_kernel_env_identity(),
        )

    def _retry_foldjet_full_remat(self, model, complex_shapes) -> bool:
        """Remember one full-remat retry per shape and requested policy, without changing process env."""
        from bindcraft import _accel_cuda
        if not (
            _accel_cuda.is_cuda_backend()
            or _accel_cuda.foldjet_trimul_enabled()
            or _accel_cuda.foldjet_triattn_enabled()
        ):
            return False
        identity = self._grad_remat_identity()
        if not identity[0] or identity[2] == 'full' or not self.fast_kernels:
            return False
        key = (self.model_families[model], complex_shapes, identity)
        with self._state_lock:
            # Cache lookups can already hold _state_lock. Publish an immutable snapshot.
            previous = getattr(self, '_full_remat_retries', frozenset())
            if key in previous:
                return False
            self._full_remat_retries = previous | {key}
        return True

    def _grad_remat_config(self, model_family, complex_shapes):
        identity = self._grad_remat_identity()
        key = (model_family, complex_shapes, identity)
        return identity, key in getattr(self, '_full_remat_retries', ())

    def _grad_compile_cache_key(
        self,
        model_family: tuple,
        complex_shapes: tuple,
        reference_shapes: tuple,
        losses: dict[str, DesignLoss],
        attention_backend: str,
        subbatch_size: int | None | str,
        *,
        num_recycle: int,
        target_flexibility: float,
        large_complex_initialization: bool,
        static_no_dropout: bool | None=None,
        contiguous_prefix_mask: bool=False,
        state_sm90_modes: tuple[tuple[str, str], ...]=(),
        tri_attn_override: str | None=None,
        remat_config: tuple | None=None,
    ) -> tuple:
        loss_signature = self._grad_loss_signature(losses)
        state_subbatch_sizes = self._grad_state_subbatch_sizes(complex_shapes, attention_backend, subbatch_size)
        use_static_no_dropout = (
            self._static_no_dropout(is_validation=False)
            if static_no_dropout is None
            else bool(static_no_dropout)
        )
        return (
            model_family,
            complex_shapes,
            reference_shapes,
            loss_signature,
            state_subbatch_sizes,
            self.multi_chain_binders,
            num_recycle,
            target_flexibility,
            large_complex_initialization,
            attention_backend,
            bool(self.fast_kernels),
            bool(getattr(self, 'use_cueq', False)),
            remat_config or self._grad_remat_config(model_family, complex_shapes),
            use_static_no_dropout,
            af_utils.bf16_pair_output_env_enabled(),
            bool(contiguous_prefix_mask),
            tuple(state_sm90_modes),
            getattr(self, 'tpu_kernel_config', ()),
            tri_attn_override,
        )

    def _grad_exec_marker_key(self, grad_compile_key: tuple, model: str, gradient_arguments: tuple) -> tuple:
        return (grad_compile_key, _args_signature(self._param_tree_sigs.get(model), gradient_arguments[1:]))

    @staticmethod
    def _tokens_match(recorded: object, expected: tuple[Callable, int] | None) -> bool:
        return (
            isinstance(recorded, tuple)
            and len(recorded) == 2
            and expected is not None
            and recorded[0] is expected[0]
            and recorded[1] == expected[1]
        )

    @staticmethod
    def _grad_entry_token(entry: object) -> tuple[Callable, int] | None:
        if isinstance(entry, _CompiledGradEntry):
            return entry.token
        if isinstance(entry, tuple) and len(entry) == 2:
            return entry
        return None

    def _grad_cache_get_with_gen(self, key: tuple) -> tuple[Callable | None, int | None]:
        cache = self.gradient_compile_cache
        if hasattr(cache, 'get_with_generation'):
            return cache.get_with_generation(key)
        return cache.get(key), None

    def _grad_cache_tracks_generations(self) -> bool:
        cache = self.gradient_compile_cache
        return hasattr(cache, 'get_with_generation') and hasattr(cache, 'matches')

    def _grad_token_valid_locked(self, grad_compile_key: tuple, token: tuple[Callable, int] | None) -> bool:
        if token is None:
            return not self._grad_cache_tracks_generations()
        return self._grad_cache_matches(grad_compile_key, token[0], token[1])

    def _grad_cache_matches(self, key: tuple, value: Callable, generation: int | None) -> bool:
        cache = self.gradient_compile_cache
        if hasattr(cache, 'matches'):
            return bool(cache.matches(key, value, generation))
        return cache.get(key) is value

    def _resolve_grad_compile_token_locked(self, grad_compile_key: tuple, compiled_fn: Callable) -> tuple[Callable, int] | None:
        cached, gen = self._grad_cache_get_with_gen(grad_compile_key)
        if cached is compiled_fn and gen is not None:
            return (cached, gen)
        tls_entry = getattr(self._tls, 'last_grad_compile_entry', None)
        if (
            tls_entry is not None
            and tls_entry[0] == grad_compile_key
            and tls_entry[2] is not None
            and self._grad_cache_matches(grad_compile_key, tls_entry[1], tls_entry[2])
        ):
            return (tls_entry[1], tls_entry[2])
        return None

    def _invalidate_grad_exec_token_locked(self, grad_exec_key: tuple, exec_fence_key: tuple, grad_token: tuple[Callable, int] | None) -> None:
        if grad_token is None:
            return
        exec_keys = self.__dict__.get('_compiled_grad_exec_keys')
        exec_map = getattr(exec_keys, 'compiled_functions', None)
        if exec_map is not None and self._tokens_match(self._grad_entry_token(exec_map.get(grad_exec_key)), grad_token):
            exec_map.pop(grad_exec_key, None)
        fence_tokens = self.__dict__.get('_grad_fence_tokens')
        if fence_tokens is not None and self._tokens_match(fence_tokens.get(exec_fence_key), grad_token):
            fence_tokens.pop(exec_fence_key, None)
            executed = self.__dict__.get('executed_lengths')
            if executed is not None:
                executed.discard(exec_fence_key)

    def _invalidate_grad_compile_key(self, evicted_compile_key: object) -> None:
        # Callers hold self._state_lock (via _compiled_sequence_gradients).
        exec_keys = self.__dict__.get('_compiled_grad_exec_keys')
        exec_map = getattr(exec_keys, 'compiled_functions', None)
        if exec_map is not None:
            stale_exec = [k for k in exec_map if isinstance(k, tuple) and k and k[0] == evicted_compile_key]
            for k in stale_exec:
                exec_map.pop(k, None)
        fence_tokens = self.__dict__.get('_grad_fence_tokens')
        if fence_tokens is not None:
            stale_tokens = [k for k in fence_tokens if isinstance(k, tuple) and k and k[0] == evicted_compile_key]
            for k in stale_tokens:
                fence_tokens.pop(k, None)
        executed = self.__dict__.get('executed_lengths')
        if executed:
            stale_fences = [k for k in executed if isinstance(k, tuple) and k and k[0] == evicted_compile_key]
            for k in stale_fences:
                executed.discard(k)

    def prediction_padded_length(self, protein_complex: dict[str, Protein]) -> int:
        bucket_size = self._effective_length_bucket_size(sum(len(p) for p in protein_complex.values()))
        padded_complex = padded_prediction_complex(protein_complex, bucket_size, self.target_pad_length) if self.target_pad_length else protein_complex
        return padded_prediction_length(sum(len(p) for p in padded_complex.values()), bucket_size)

    def prediction_state_lengths(self, protein_states: ProteinStates) -> tuple[int, ...]:
        return tuple(self.prediction_padded_length(protein_states[name]) for name in sorted(protein_states))

    def predict(self, protein_states: ProteinStates, model: str | None=None, softmax_weight: float=1.0, one_hot_weight: float=1.0, temperature: float=0.01, logit_scale: float=2.0, compile_only: bool=False, compile_blocking: bool=True, dropout: bool | None=None, key: Array | None=None) -> StructurePredictions:
        model = self._resolve_model_name(model, compile_only=compile_only)
        results: StructurePredictions = {}
        all_ready = True
        for name, protein_complex in protein_states.items():
            results[name] = self._predict_complex(protein_complex, model, softmax_weight, one_hot_weight, temperature, logit_scale, compile_only, compile_blocking, dropout=dropout, key=key)
            all_ready = all_ready and bool(getattr(self._tls, 'predict_compile_ready', True))
        self._tls.predict_compile_ready = all_ready
        return results

    def _predict_complex(self, protein_complex: dict[str, Protein], model: str, softmax_weight: float, one_hot_weight: float, temperature: float, logit_scale: float, compile_only: bool=False, compile_blocking: bool=True, dropout: bool | None=None, key: Array | None=None) -> StructurePrediction:
        with accel.fast_kernels_context(self.fast_kernels):
            return self._predict_complex_in_context(protein_complex, model, softmax_weight, one_hot_weight, temperature, logit_scale, compile_only=compile_only, compile_blocking=compile_blocking, dropout=dropout, key=key)

    def _predict_complex_in_context(self, protein_complex: dict[str, Protein], model: str, softmax_weight: float, one_hot_weight: float, temperature: float, logit_scale: float, compile_only: bool=False, compile_blocking: bool=True, dropout: bool | None=None, key: Array | None=None) -> StructurePrediction:
        with self._state_lock:
            num_recycle = self.num_recycle
            target_flexibility = self.target_flexibility
            large_complex_initialization = self.large_complex_initialization
            effective_dropout = self.dropout if dropout is None else bool(dropout)
            static_no_dropout = self._static_no_dropout(effective_dropout)
            call_key = self._device_call_key(compile_only) if key is None else key
        bucket_size = self._effective_length_bucket_size(sum(len(p) for p in protein_complex.values()))
        chain_names, true_lengths, chain_lengths, residue_count, padded_residue_count, sequence, atoms, atom_mask, flags, residue_index, asym_id, entity_id, interface_asym_id, seq_mask = self._pack_prediction_inputs(protein_complex, model, bucket_size)
        sm90_state_mode, tri_attn_kv_perm = self._cached_sm90_tri_attn_layout(seq_mask, is_flags=False)
        contiguous_prefix_mask = sm90_state_mode == 'prefix'
        tri_attn_kv_perm_enabled = sm90_state_mode == 'kv_perm' and tri_attn_kv_perm is not None
        prediction_arguments = (self.model_parameters[model], call_key, sequence, atoms, atom_mask, residue_index, asym_id, entity_id, interface_asym_id, seq_mask, flags, jnp.asarray(effective_dropout), jnp.asarray(softmax_weight), jnp.asarray(one_hot_weight), jnp.asarray(temperature), jnp.asarray(logit_scale))
        if tri_attn_kv_perm_enabled:
            prediction_arguments = prediction_arguments + (tri_attn_kv_perm,)
        pred_base_key = self._prediction_base_shape_key(model, padded_residue_count, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization, static_no_dropout=static_no_dropout, contiguous_prefix_mask=contiguous_prefix_mask, tri_attn_kv_perm_enabled=tri_attn_kv_perm_enabled)
        arg_sig = _args_signature(self._param_tree_sigs.get(model), prediction_arguments[1:])
        exec_key = (pred_base_key, arg_sig)

        def _cached_entry_locked() -> _CompiledPredictionEntry | None:
            entry = self.prediction_executables.get(exec_key)
            if entry is not None and self.subbatch_size != 'auto' and entry.subbatch != self.subbatch_size:
                return None
            if entry is not None and not _cached_admission_allowed(
                entry.record,
                entry.admission,
                entry.admitted_with_override,
                on_tpu=_default_backend_is_tpu_fail_closed(),
            ):
                self.prediction_executables.compiled_functions.pop(exec_key, None)
                return None
            return entry

        def _run_entry(entry: _CompiledPredictionEntry) -> tuple[Array, Array, dict]:
            out = entry.executable(*prediction_arguments)
            if not entry.fenced or _fence_every_step_enabled():
                jax.block_until_ready(out)
                if not entry.fenced:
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
                if cached_entry.record is not None:
                    with self._state_lock:
                        self._install_val_record(cached_entry.record)
                else:
                    self.last_subbatch_size = cached_entry.subbatch
            except Exception as predict_failure:
                _check_oom(predict_failure)
                failed_entry = cached_entry
                last_oom = predict_failure

        # Cold compile or OOM/VMEM step-down serialized per base shape across all candidate subbatch widths.
        if positions is None:
            log_compiles = _bc2_log_compiles_enabled()
            shape_lock = self._shape_lock(('predict', pred_base_key))
            lock_wait_t0 = time.perf_counter()
            if compile_only and not compile_blocking:
                if not shape_lock.acquire(blocking=False):
                    if log_compiles:
                        print(f'[tc2-compile] pred_lock_busy model={model} len={padded_residue_count} is_val={self.is_validation}', flush=True)
                    self._tls.predict_compile_ready = False
                    return StructurePrediction(protein_complex=protein_complex, metrics={})
            else:
                shape_lock.acquire()
            lock_wait_s = time.perf_counter() - lock_wait_t0
            if log_compiles and lock_wait_s >= 0.05:
                print(f'[tc2-compile] pred_lock_wait model={model} len={padded_residue_count} is_val={self.is_validation} wait_s={lock_wait_s:.3f}', flush=True)
            try:
                val_history: list[dict] = []
                failed_vmem_modes: set[str] = set()
                native_vmem_exhausted = False
                tried_chunked_fallback = False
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
                            if current_entry.record is not None:
                                with self._state_lock:
                                    self._install_val_record(current_entry.record)
                            else:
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
                    eff_backend = self.attention_backend
                    prior_override: str | None = None
                    if failed_entry is not None:
                        if failed_entry.record is not None:
                            eff_backend = failed_entry.record.executed_attention_backend
                            prior_override = failed_entry.record.tri_attn_override
                            val_history.extend(failed_entry.record.fallback_history)
                        val_history.append({
                            'event': 'runtime_oom_predict',
                            'attention_backend': eff_backend,
                            'subbatch_size': failed_entry.subbatch,
                            'tri_attn_override': prior_override,
                            'error': str(last_oom)[:400] if last_oom is not None else '',
                        })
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
                            if eff_backend != ATTENTION_FALLBACK_BACKEND and not tried_chunked_fallback and self._allow_cuda_chunked_fallback(padded_residue_count):
                                tried_chunked_fallback = True
                                eff_backend = ATTENTION_FALLBACK_BACKEND
                                prior_override = None
                                candidate_subbatches = (resolve_subbatch_size(padded_residue_count, self.subbatch_size, fast_kernels=self.fast_kernels, attention_backend=ATTENTION_FALLBACK_BACKEND, is_inference=True),)
                                val_history.append({
                                    'event': 'predict_fallback_to_chunked',
                                    'from_backend': self.attention_backend,
                                    'to_backend': ATTENTION_FALLBACK_BACKEND,
                                    'residue_count': padded_residue_count,
                                })
                            else:
                                assert last_oom is not None
                                raise last_oom
                        _maybe_clear_metal_cache()
                        print(
                            f'{padded_residue_count} padded residues ran out of memory predicting at subbatch size '
                            f'{failed_entry.subbatch}; retrying with {eff_backend} subbatch size {candidate_subbatches[0]}',
                            flush=True,
                        )
                    elif self.subbatch_size != 'auto':
                        candidate_subbatches = (self.subbatch_size,)
                    elif learned_subbatch != 'auto':
                        candidate_subbatches = (learned_subbatch,) + _narrower_subbatches(SUBBATCH_LADDER, learned_subbatch)
                    else:
                        default_subbatch = resolve_subbatch_size(padded_residue_count, self.subbatch_size, fast_kernels=self.fast_kernels, attention_backend=eff_backend, is_inference=True)
                        candidate_subbatches = (default_subbatch,) + _narrower_subbatches(SUBBATCH_LADDER, default_subbatch)

                    def _record_monotonic_downgrade_locked(sb: int | None) -> None:
                        existing_sb = prediction_shape_subbatch.get(pred_base_key, 'auto')
                        if existing_sb == 'auto' or _subbatch_rank(sb) < _subbatch_rank(existing_sb):
                            prediction_shape_subbatch[pred_base_key] = sb

                    from bindcraft import _pallas_tpu
                    param_bytes = float(getattr(self, '_param_tree_bytes', {}).get(model, 0.0))
                    role_name = 'val' if self.is_validation else 'predict'
                    policy_key = getattr(self, 'tpu_kernel_config', ())
                    fits_patched = _fits_monkeypatched()
                    allow_over_budget = _allow_over_budget_enabled()
                    flat_threshold = _subbatch_flat_threshold()
                    prev_val_est_bytes: int | None = None
                    val_on_tpu = _default_backend_is_tpu_fail_closed()

                    def _compile_and_admit_val(target_backend: str, target_sb: int | None, target_override: str | None, *, track_events: bool):
                        pred_fn = self._compiled_complex_prediction(
                            model, padded_residue_count,
                            num_recycle=num_recycle, target_flexibility=target_flexibility,
                            large_complex_initialization=large_complex_initialization,
                            static_no_dropout=static_no_dropout,
                            subbatch_size=target_sb, attention_backend=target_backend,
                            tri_attn_override=target_override,
                            contiguous_prefix_mask=contiguous_prefix_mask,
                            tri_attn_kv_perm_enabled=tri_attn_kv_perm_enabled,
                        )
                        pred_shape = self._prediction_shape_key(
                            model, padded_residue_count,
                            num_recycle=num_recycle, target_flexibility=target_flexibility,
                            large_complex_initialization=large_complex_initialization,
                            static_no_dropout=static_no_dropout,
                            subbatch_size=target_sb, attention_backend=target_backend,
                            tri_attn_override=target_override,
                            contiguous_prefix_mask=contiguous_prefix_mask,
                            tri_attn_kv_perm_enabled=tri_attn_kv_perm_enabled,
                        )
                        prediction_lock_key = ('predict', pred_shape, target_backend, arg_sig)
                        events: list[dict] = []
                        compiled_exec = None
                        compile_wall_s: float | None = None

                        def _do_compile():
                            nonlocal compiled_exec, compile_wall_s, events
                            c_t0 = time.perf_counter()
                            if track_events:
                                with _pallas_tpu.capture_tri_attn_events() as events:
                                    with _pallas_tpu.tri_attn_mode_override_context(target_override):
                                        compiled_exec = pred_fn.lower(*prediction_arguments).compile()
                            else:
                                compiled_exec = pred_fn.lower(*prediction_arguments).compile()
                            compile_wall_s = time.perf_counter() - c_t0

                        with one_worker_compiles(prediction_lock_key, compile_blocking) as compiling:
                            if not compiling:
                                if compile_only:
                                    if track_events and log_compiles:
                                        print(f'[tc2-compile] pred_compile_lock_busy model={model} len={padded_residue_count} is_val={self.is_validation} sb={target_sb}', flush=True)
                                    self._tls.predict_compile_ready = False
                                    return ('busy', None, events)
                            else:
                                if track_events and log_compiles:
                                    print(f'[tc2-compile] pred_compile_start model={model} len={padded_residue_count} is_val={self.is_validation} backend={target_backend} sb={target_sb} override={target_override}', flush=True)
                                _do_compile()
                                if track_events and log_compiles:
                                    print(f'[tc2-compile] pred_compile_done model={model} len={padded_residue_count} is_val={self.is_validation} backend={target_backend} sb={target_sb} override={target_override} elapsed={compile_wall_s:.3f}s', flush=True)
                        if compiled_exec is None and not compile_only:
                            if val_on_tpu and not allow_over_budget:
                                # TPU admission is fail-closed even when cross-process compile lock is busy.
                                _do_compile()
                            else:
                                direct_out = pred_fn(*prediction_arguments)
                                jax.block_until_ready(direct_out)
                                self._tls.predict_compile_ready = False
                                self.last_subbatch_size = target_sb
                                return ('direct', direct_out, events)
                        mem_report = executable_memory_report(compiled_exec) if compiled_exec is not None else None
                        hlo_report = _inspect_executable_hlo(compiled_exec) if compiled_exec is not None else None
                        adm, fits = _admit_executable(
                            compiled_exec, param_bytes=param_bytes, mem_report=mem_report,
                            on_tpu=val_on_tpu, fits_patched=fits_patched,
                        )
                        return ('compiled', (pred_fn, compiled_exec, mem_report, hlo_report, adm, fits, compile_wall_s), events)

                    def _install_val_entry(target_backend: str, target_sb: int | None, target_override: str | None, payload: tuple, events: list[dict], *, downgraded: bool, rich_event: bool):
                        pred_fn, compiled_exec, mem_report, hlo_report, adm, fits, compile_wall_s = payload
                        sel_event: dict = {
                            'event': 'selected',
                            'attention_backend': target_backend,
                            'subbatch_size': target_sb,
                            'tri_attn_override': target_override,
                            'admission_status': adm.status,
                            'admission_metric': adm.metric,
                            'admission_estimate_bytes': adm.estimate_bytes,
                            'admission_budget_bytes': adm.budget_bytes,
                            'compile_wall_s': compile_wall_s,
                        }
                        if rich_event:
                            sel_event.update({
                                'dispatch_modes': sorted({ev['mode'] for ev in events if 'mode' in ev}),
                                'claimed_bytes': mem_report['claimed_bytes'] if mem_report else None,
                                'temp_size_in_bytes': mem_report['temp_size_in_bytes'] if mem_report else None,
                                'alias_size_in_bytes': mem_report['alias_size_in_bytes'] if mem_report else None,
                                'has_tc2_tri_attn_call': hlo_report.get('has_tc2_tri_attn_call') if hlo_report else None,
                                'has_mosaic_custom_call': hlo_report.get('has_mosaic_custom_call') if hlo_report else None,
                                'has_chunked_scan': hlo_report.get('has_chunked_scan') if hlo_report else None,
                            })
                        val_history.append(sel_event)
                        val_record = ExecutedGraphRecord(
                            role=role_name,
                            model=model,
                            requested_attention_backend=getattr(self, 'requested_attention_backend', target_backend),
                            executed_attention_backend=target_backend,
                            executed_subbatch_size=target_sb,
                            tri_attn_override=target_override,
                            tpu_kernel_policy=policy_key,
                            admission_status=adm.status,
                            admission_metric=adm.metric,
                            admission_estimate_bytes=adm.estimate_bytes,
                            admission_budget_bytes=adm.budget_bytes,
                            memory_report=mem_report,
                            hlo_report=hlo_report,
                            fallback_history=tuple(val_history),
                            compile_wall_s=compile_wall_s,
                        )
                        new_entry = _CompiledPredictionEntry(
                            executable=compiled_exec if callable(compiled_exec) else pred_fn,
                            subbatch=target_sb,
                            fenced=False,
                            record=val_record,
                            admission=adm,
                            admitted_with_override=(not fits and allow_over_budget),
                        )
                        if compile_only:
                            with self._state_lock:
                                self.prediction_executables.set(exec_key, new_entry)
                                if downgraded:
                                    _record_monotonic_downgrade_locked(target_sb)
                                self._install_compiled_val_record(val_record)
                            self._tls.predict_compile_ready = True
                            return None
                        out = new_entry.executable(*prediction_arguments)
                        jax.block_until_ready(out)
                        new_entry.fenced = True
                        with self._state_lock:
                            self.prediction_executables.set(exec_key, new_entry)
                            if downgraded:
                                _record_monotonic_downgrade_locked(target_sb)
                            self._install_val_record(val_record)
                        self._tls.predict_compile_ready = True
                        return out

                    for idx, candidate_subbatch in enumerate(candidate_subbatches):
                        rejected_continue = False
                        tri_override: str | None = prior_override
                        tried_tri_overrides: set[str | None] = set()
                        if eff_backend == 'pallas' and native_vmem_exhausted:
                            break
                        if eff_backend == 'pallas' and tri_override in failed_vmem_modes:
                            next_avail = [
                                m for m in ('all_h_1pass', 'per_head_1pass', 'tiled_3pass', 'bchunk')
                                if m not in failed_vmem_modes
                            ]
                            if not next_avail:
                                native_vmem_exhausted = True
                                break
                            tri_override = next_avail[0]
                        while True:
                            tried_tri_overrides.add(tri_override)
                            dispatch_events: list[dict] = []
                            try:
                                status, payload, dispatch_events = _compile_and_admit_val(
                                    eff_backend, candidate_subbatch, tri_override, track_events=True,
                                )
                                if status == 'busy':
                                    return StructurePrediction(protein_complex=protein_complex, metrics={})
                                downgraded = self.subbatch_size == 'auto' and (failed_entry is not None or idx > 0)
                                if status == 'direct':
                                    positions, mask, metrics = payload
                                    if downgraded:
                                        with self._state_lock:
                                            _record_monotonic_downgrade_locked(candidate_subbatch)
                                    last_oom = None
                                    break
                                _pred_fn, _c_exec, _mem, _hlo, admission, val_fits, compile_wall_s = payload
                                if not val_fits and not allow_over_budget:
                                    val_est = admission.estimate_bytes
                                    val_history.append({
                                        'event': 'rejected_memory_budget',
                                        'attention_backend': eff_backend,
                                        'subbatch_size': candidate_subbatch,
                                        'tri_attn_override': tri_override,
                                        'admission_status': admission.status,
                                        'admission_metric': admission.metric,
                                        'admission_estimate_bytes': val_est,
                                        'admission_budget_bytes': admission.budget_bytes,
                                        'admission_reason': admission.reason,
                                        'compile_wall_s': compile_wall_s,
                                    })
                                    is_flat = (
                                        (val_on_tpu or fits_patched)
                                        and prev_val_est_bytes is not None and prev_val_est_bytes > 0
                                        and val_est is not None and flat_threshold > 0.0
                                        and ((prev_val_est_bytes - val_est) / float(prev_val_est_bytes)) <= flat_threshold
                                    )
                                    if val_est is not None:
                                        prev_val_est_bytes = int(val_est)
                                    if idx + 1 < len(candidate_subbatches) and not is_flat:
                                        rejected_continue = True
                                        break
                                    if eff_backend != ATTENTION_FALLBACK_BACKEND and not tried_chunked_fallback and self._allow_cuda_chunked_fallback(padded_residue_count):
                                        native_vmem_exhausted = True
                                        last_oom = MemoryError(_format_admission_memory_error(role_name, padded_residue_count, eff_backend, candidate_subbatch, admission))
                                        break
                                    if val_on_tpu or fits_patched:
                                        raise MemoryError(_format_admission_memory_error(role_name, padded_residue_count, eff_backend, candidate_subbatch, admission))
                                out = _install_val_entry(
                                    eff_backend, candidate_subbatch, tri_override, payload, dispatch_events,
                                    downgraded=downgraded, rich_event=True,
                                )
                                if out is None:
                                    return StructurePrediction(protein_complex=protein_complex, metrics={})
                                positions, mask, metrics = out
                                last_oom = None
                                break
                            except Exception as predict_failure:
                                if is_cuda_graph_launch_error(predict_failure):
                                    raise RuntimeError(_format_cuda_graph_launch_diagnostic(predict_failure)) from predict_failure
                                if eff_backend == 'pallas' and _pallas_tpu.is_vmem_compile_error(predict_failure):
                                    last_oom = predict_failure
                                    last_mode = next(
                                        (ev['mode'] for ev in reversed(dispatch_events) if 'mode' in ev),
                                        tri_override or 'all_h_1pass',
                                    )
                                    failed_vmem_modes.add(last_mode)
                                    if tri_override is not None:
                                        failed_vmem_modes.add(tri_override)
                                    next_modes = [
                                        m for m in _pallas_tpu.tri_attn_fallback_ladder(last_mode)
                                        if m not in tried_tri_overrides and m not in failed_vmem_modes
                                    ]
                                    val_history.append({
                                        'event': 'vmem_compile_error',
                                        'attention_backend': eff_backend,
                                        'subbatch_size': candidate_subbatch,
                                        'tri_attn_mode': last_mode,
                                        'tri_attn_override': tri_override,
                                        'error': str(predict_failure)[:400],
                                        'next_tri_attn_mode': next_modes[0] if next_modes else None,
                                    })
                                    if next_modes:
                                        tri_override = next_modes[0]
                                        print(
                                            f'{padded_residue_count} padded residues hit VMEM limit predicting in {last_mode}; '
                                            f'retrying with {tri_override} (same subbatch {candidate_subbatch})',
                                            flush=True,
                                        )
                                        continue
                                    native_vmem_exhausted = True
                                    break
                                if not is_out_of_memory(predict_failure):
                                    raise
                                positions = mask = metrics = None
                                last_oom = predict_failure
                                val_history.append({
                                    'event': 'hbm_compile_oom',
                                    'attention_backend': eff_backend,
                                    'subbatch_size': candidate_subbatch,
                                    'tri_attn_override': tri_override,
                                    'error': str(predict_failure)[:400],
                                })
                                if idx + 1 < len(candidate_subbatches):
                                    _maybe_clear_metal_cache()
                                    print(
                                        f'{padded_residue_count} padded residues ran out of memory predicting at subbatch size '
                                        f'{candidate_subbatch}; retrying with narrower subbatch size {candidate_subbatches[idx + 1]}',
                                        flush=True,
                                    )
                                    break
                                if eff_backend != ATTENTION_FALLBACK_BACKEND and not tried_chunked_fallback and self._allow_cuda_chunked_fallback(padded_residue_count):
                                    break
                                raise
                        if positions is not None or (last_oom is None and not compile_only and not rejected_continue):
                            break
                        if native_vmem_exhausted:
                            break
                    if positions is None and eff_backend != ATTENTION_FALLBACK_BACKEND and not tried_chunked_fallback and (native_vmem_exhausted or last_oom is not None) and self._allow_cuda_chunked_fallback(padded_residue_count):
                        tried_chunked_fallback = True
                        chunked_sb = resolve_subbatch_size(padded_residue_count, self.subbatch_size, fast_kernels=self.fast_kernels, attention_backend=ATTENTION_FALLBACK_BACKEND, is_inference=True)
                        val_history.append({
                            'event': 'predict_fallback_to_chunked',
                            'from_backend': eff_backend,
                            'to_backend': ATTENTION_FALLBACK_BACKEND,
                            'subbatch_size': chunked_sb,
                            'reason': 'vmem_exhausted' if native_vmem_exhausted else 'hbm_oom',
                        })
                        print(f'{eff_backend} prediction exhausted recovery at {padded_residue_count} padded residues; falling back to {ATTENTION_FALLBACK_BACKEND}', flush=True)
                        _maybe_clear_metal_cache()
                        status, payload, fb_events = _compile_and_admit_val(
                            ATTENTION_FALLBACK_BACKEND, chunked_sb, None, track_events=False,
                        )
                        if status == 'busy':
                            return StructurePrediction(protein_complex=protein_complex, metrics={})
                        if status == 'direct':
                            positions, mask, metrics = payload
                            last_oom = None
                            break
                        _pred_fn, _c_exec, _mem, _hlo, admission, val_fits, _wall = payload
                        if not val_fits and not allow_over_budget and (val_on_tpu or fits_patched):
                            raise MemoryError(_format_admission_memory_error(role_name, padded_residue_count, ATTENTION_FALLBACK_BACKEND, chunked_sb, admission))
                        out = _install_val_entry(
                            ATTENTION_FALLBACK_BACKEND, chunked_sb, None, payload, fb_events,
                            downgraded=False, rich_event=False,
                        )
                        if out is None:
                            return StructurePrediction(protein_complex=protein_complex, metrics={})
                        positions, mask, metrics = out
                        last_oom = None
                        break
                    if last_oom is not None:
                        raise last_oom
                    if positions is None:
                        break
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

    def _fall_back_to_chunked(self, model: str, complex_shapes: tuple, reference_shapes: tuple, losses: dict[str, DesignLoss], gradient_arguments: tuple, shape_signature: tuple, residue_total: int, subbatch_size: int | None | str, reason: str, max_state_residues: int | None=None, *, num_recycle: int | None=None, target_flexibility: float | None=None, large_complex_initialization: bool | None=None, contiguous_prefix_mask: bool=False, state_sm90_modes: tuple[tuple[str, str], ...]=()) -> Callable:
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
        compiled_gradient = self._compiled_sequence_gradients(model, complex_shapes, reference_shapes, losses, ATTENTION_FALLBACK_BACKEND, subbatch_size, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization, contiguous_prefix_mask=contiguous_prefix_mask, state_sm90_modes=state_sm90_modes)
        t0 = time.perf_counter()
        executable = compiled_gradient.lower(*gradient_arguments).compile()
        self._tls._last_chunked_fallback = (compiled_gradient, executable, time.perf_counter() - t0)
        return compiled_gradient

    def _compile_chunked_fallback(self, model: str, complex_shapes: tuple, reference_shapes: tuple, losses: dict[str, DesignLoss], gradient_arguments: tuple, shape_signature: tuple, residue_total: int, subbatch_size: int | None | str, reason: str, max_state_residues: int | None=None, *, num_recycle: int | None=None, target_flexibility: float | None=None, large_complex_initialization: bool | None=None, contiguous_prefix_mask: bool=False, state_sm90_modes: tuple[tuple[str, str], ...]=()) -> tuple[Callable, object, float]:
        self._tls._last_chunked_fallback = None
        compiled_gradient = self._fall_back_to_chunked(
            model, complex_shapes, reference_shapes, losses, gradient_arguments,
            shape_signature, residue_total, subbatch_size, reason, max_state_residues,
            num_recycle=num_recycle, target_flexibility=target_flexibility,
            large_complex_initialization=large_complex_initialization,
            contiguous_prefix_mask=contiguous_prefix_mask, state_sm90_modes=state_sm90_modes,
        )
        cached_fb = getattr(self._tls, '_last_chunked_fallback', None)
        self._tls._last_chunked_fallback = None
        if cached_fb is not None and cached_fb[0] is compiled_gradient:
            return cached_fb
        t0 = time.perf_counter()
        executable = compiled_gradient.lower(*gradient_arguments).compile()
        return compiled_gradient, executable, time.perf_counter() - t0

    def _fit_widest_shard(self, model: str, complex_shapes: tuple, reference_shapes: tuple, losses: dict[str, DesignLoss], gradient_arguments: tuple, shape_signature: tuple, attention_backend: str, residue_total: int, max_state_residues: int | None=None, *, num_recycle: int | None=None, target_flexibility: float | None=None, large_complex_initialization: bool | None=None, contiguous_prefix_mask: bool=False, state_sm90_modes: tuple[tuple[str, str], ...]=(), _fallback_history: list[dict] | None=None, _prior_backend_best_bytes: int | None=None) -> tuple[Callable, ExecutedGraphRecord]:
        from bindcraft import _pallas_tpu

        log_compiles = _bc2_log_compiles_enabled()
        query_length = residue_total if max_state_residues is None else max_state_residues
        ladder = self.subbatch_ladder(residue_total, attention_backend)
        # best_compiled tuple: (compiled_fn, sb, rank_bytes, mem_report, hlo_report, tri_override, admission, compile_wall_s, dispatch_modes)
        best_compiled: tuple | None = None
        last_compile_oom: Exception | None = None
        history: list[dict] = [] if _fallback_history is None else list(_fallback_history)
        param_bytes = float(getattr(self, '_param_tree_bytes', {}).get(model, 0.0))
        policy_key = getattr(self, 'tpu_kernel_config', ())
        req_backend = getattr(self, 'requested_attention_backend', attention_backend)
        flat_threshold = _subbatch_flat_threshold()
        allow_over_budget = _allow_over_budget_enabled()
        failed_vmem_modes: set[str] = set()
        native_vmem_exhausted = False
        prev_estimate_bytes: int | None = None
        fits_patched = _fits_monkeypatched()
        grad_on_tpu = _default_backend_is_tpu_fail_closed()

        def _append_candidate_event(event: str, sb, ovr, adm: AdmissionDecision, mem, hlo, wall_s, dispatch_modes, *, extra: dict | None = None) -> None:
            entry = {
                'event': event,
                'attention_backend': attention_backend,
                'subbatch_size': sb,
                'tri_attn_override': ovr,
                'dispatch_modes': dispatch_modes,
                'admission_status': adm.status,
                'admission_metric': adm.metric,
                'admission_estimate_bytes': adm.estimate_bytes,
                'admission_budget_bytes': adm.budget_bytes,
                'admission_reason': adm.reason,
                'claimed_bytes': mem['claimed_bytes'] if mem else None,
                'temp_size_in_bytes': mem['temp_size_in_bytes'] if mem else None,
                'alias_size_in_bytes': mem['alias_size_in_bytes'] if mem else None,
                'compile_wall_s': wall_s,
                'has_tc2_tri_attn_call': hlo.get('has_tc2_tri_attn_call'),
                'has_mosaic_custom_call': hlo.get('has_mosaic_custom_call'),
                'has_bchunk': hlo.get('has_bchunk'),
                'has_query_chunk': hlo.get('has_query_chunk'),
                'has_chunked_scan': hlo.get('has_chunked_scan'),
            }
            if extra:
                entry.update(extra)
            history.append(entry)

        def _make_record(sb, ovr, adm: AdmissionDecision, status: str, mem, hlo, wall_s) -> ExecutedGraphRecord:
            record = ExecutedGraphRecord(
                role='grad',
                model=model,
                requested_attention_backend=req_backend,
                executed_attention_backend=attention_backend,
                executed_subbatch_size=sb,
                tri_attn_override=ovr,
                tpu_kernel_policy=policy_key,
                admission_status=status,
                admission_metric=adm.metric,
                admission_estimate_bytes=adm.estimate_bytes,
                admission_budget_bytes=adm.budget_bytes,
                memory_report=mem,
                hlo_report=hlo,
                fallback_history=tuple(history),
                compile_wall_s=wall_s,
            )
            if hasattr(self, '_tls'):
                self._tls.last_fit_admission = adm
            return record

        for sb_idx, subbatch_size in enumerate(ladder):
            if attention_backend == 'pallas' and native_vmem_exhausted:
                break
            tri_override: str | None = None
            if attention_backend == 'pallas' and failed_vmem_modes:
                avail_modes = [
                    m for m in ('all_h_1pass', 'per_head_1pass', 'tiled_3pass', 'bchunk')
                    if m not in failed_vmem_modes
                ]
                if not avail_modes:
                    native_vmem_exhausted = True
                    break
                tri_override = avail_modes[0]
            tried_tri_overrides: set[str | None] = set()
            while True:
                tried_tri_overrides.add(tri_override)
                compiled_gradient = self._compiled_sequence_gradients(
                    model, complex_shapes, reference_shapes, losses,
                    attention_backend, subbatch_size,
                    num_recycle=num_recycle, target_flexibility=target_flexibility,
                    large_complex_initialization=large_complex_initialization,
                    tri_attn_override=tri_override,
                    contiguous_prefix_mask=contiguous_prefix_mask,
                    state_sm90_modes=state_sm90_modes,
                )
                compile_t0 = time.perf_counter()
                if log_compiles:
                    print(f'[tc2-compile] grad_compile_start model={model} len={residue_total} backend={attention_backend} sb={subbatch_size} override={tri_override}', flush=True)
                try:
                    with _pallas_tpu.capture_tri_attn_events() as dispatch_events:
                        with _pallas_tpu.tri_attn_mode_override_context(tri_override):
                            executable = compiled_gradient.lower(*gradient_arguments).compile()
                except Exception as compile_failure:
                    compile_wall_s = time.perf_counter() - compile_t0
                    if is_cuda_graph_launch_error(compile_failure):
                        raise RuntimeError(_format_cuda_graph_launch_diagnostic(compile_failure)) from compile_failure
                    if attention_backend == 'pallas' and _pallas_tpu.is_vmem_compile_error(compile_failure):
                        last_compile_oom = compile_failure
                        last_mode = next(
                            (ev['mode'] for ev in reversed(dispatch_events) if 'mode' in ev),
                            tri_override or 'all_h_1pass',
                        )
                        failed_vmem_modes.add(last_mode)
                        if tri_override is not None:
                            failed_vmem_modes.add(tri_override)
                        next_modes = [
                            m for m in _pallas_tpu.tri_attn_fallback_ladder(last_mode)
                            if m not in tried_tri_overrides and m not in failed_vmem_modes
                        ]
                        history.append({
                            'event': 'vmem_compile_error',
                            'attention_backend': attention_backend,
                            'subbatch_size': subbatch_size,
                            'tri_attn_mode': last_mode,
                            'tri_attn_override': tri_override,
                            'compile_wall_s': compile_wall_s,
                            'error': str(compile_failure)[:400],
                            'next_tri_attn_mode': next_modes[0] if next_modes else None,
                        })
                        if log_compiles:
                            print(f'[tc2-compile] grad_compile_vmem model={model} len={residue_total} mode={last_mode} next={next_modes[0] if next_modes else None} elapsed={compile_wall_s:.3f}s', flush=True)
                        if next_modes:
                            tri_override = next_modes[0]
                            print(
                                f'{residue_total} padded residues hit VMEM limit in {last_mode}; '
                                f'retrying with {tri_override} (same subbatch {subbatch_size})',
                                flush=True,
                            )
                            continue
                        # Exhausted native Pallas VMEM ladder for this S; never retry failed modes on narrower B.
                        native_vmem_exhausted = True
                        break
                    if not is_out_of_memory(compile_failure):
                        raise
                    last_compile_oom = compile_failure
                    _maybe_clear_metal_cache()
                    history.append({
                        'event': 'hbm_compile_oom',
                        'attention_backend': attention_backend,
                        'subbatch_size': subbatch_size,
                        'tri_attn_override': tri_override,
                        'compile_wall_s': compile_wall_s,
                        'error': str(compile_failure)[:400],
                    })
                    if log_compiles:
                        print(f'[tc2-compile] grad_compile_oom model={model} len={residue_total} backend={attention_backend} sb={subbatch_size} elapsed={compile_wall_s:.3f}s', flush=True)
                    if self._retry_foldjet_full_remat(model, complex_shapes):
                        history.append({'event': 'compile_oom_full_remat', 'subbatch_size': subbatch_size})
                        best_compiled = None
                        continue
                    print(f'{residue_total} padded residues ran out of memory compiling at subbatch size {subbatch_size}; trying a narrower shard', flush=True)
                    break

                compile_wall_s = time.perf_counter() - compile_t0
                mem_report = executable_memory_report(executable)
                hlo_report = _inspect_executable_hlo(executable)
                dispatch_modes = sorted({ev['mode'] for ev in dispatch_events if 'mode' in ev})
                admission, fits = _admit_executable(
                    executable, param_bytes=param_bytes, mem_report=mem_report,
                    on_tpu=grad_on_tpu, fits_patched=fits_patched,
                )
                # Rank candidates using the SAME metric used for admission (not claimed_bytes when TPU uses peak).
                rank_bytes = admission.estimate_bytes if admission.estimate_bytes is not None else (
                    mem_report['claimed_bytes'] if mem_report is not None else None
                )
                if best_compiled is None or (rank_bytes is not None and (best_compiled[2] is None or rank_bytes < best_compiled[2])):
                    best_compiled = (
                        compiled_gradient, subbatch_size, rank_bytes, mem_report,
                        hlo_report, tri_override, admission, compile_wall_s, dispatch_modes,
                    )
                if log_compiles:
                    est_g = f'{admission.estimate_bytes / BYTES_PER_GIB:.3f}' if admission.estimate_bytes is not None else 'none'
                    bud_g = f'{admission.budget_bytes / BYTES_PER_GIB:.3f}' if admission.budget_bytes is not None else 'none'
                    print(f'[tc2-compile] grad_compile_done model={model} len={residue_total} backend={attention_backend} sb={subbatch_size} override={tri_override} status={admission.status} metric={admission.metric} est_gib={est_g} budget_gib={bud_g} elapsed={compile_wall_s:.3f}s', flush=True)
                if fits:
                    _append_candidate_event('selected', subbatch_size, tri_override, admission, mem_report, hlo_report, compile_wall_s, dispatch_modes)
                    return compiled_gradient, _make_record(subbatch_size, tri_override, admission, admission.status, mem_report, hlo_report, compile_wall_s)
                _append_candidate_event(
                    'rejected_memory_budget', subbatch_size, tri_override, admission, mem_report, hlo_report, compile_wall_s, dispatch_modes,
                    extra={'budget_bytes': admission.budget_bytes},
                )
                if self._retry_foldjet_full_remat(model, complex_shapes):
                    history.append({'event': 'memory_budget_full_remat', 'subbatch_size': subbatch_size})
                    best_compiled = None
                    continue
                # Short-circuit remaining subbatch rungs when narrowing (or switching to chunked fallback)
                # fails to materially reduce the admission estimate.
                remaining = ladder[sb_idx + 1:]
                compare_prev = prev_estimate_bytes if prev_estimate_bytes is not None else _prior_backend_best_bytes
                compare_event = (
                    'subbatch_short_circuit_flat_estimate'
                    if prev_estimate_bytes is not None
                    else 'subbatch_short_circuit_cross_backend_flat'
                )
                if remaining and compare_prev is not None and compare_prev > 0 and rank_bytes is not None and flat_threshold > 0.0:
                    reduction_frac = (compare_prev - rank_bytes) / float(compare_prev)
                    if reduction_frac <= flat_threshold:
                        history.append({
                            'event': compare_event,
                            'attention_backend': attention_backend,
                            'subbatch_size': subbatch_size,
                            'metric': admission.metric,
                            'prev_estimate_bytes': int(compare_prev),
                            'estimate_bytes': int(rank_bytes),
                            'reduction_frac': float(reduction_frac),
                            'flat_threshold': float(flat_threshold),
                            'skipped_subbatches': list(remaining),
                        })
                        print(
                            f'{residue_total} padded residues: narrowing subbatch to {subbatch_size} reduced '
                            f'{admission.metric} by {reduction_frac * 100:.1f}% (<= {flat_threshold * 100:.1f}%); '
                            f'short-circuiting remaining subbatches {list(remaining)}',
                            flush=True,
                        )
                        native_vmem_exhausted = True  # stop outer loop cleanly
                        break
                if rank_bytes is not None:
                    prev_estimate_bytes = int(rank_bytes)
                print(f'{residue_total} padded residues need more than this worker may allocate at subbatch size {subbatch_size}; trying a narrower shard', flush=True)
                break
            if native_vmem_exhausted and any(
                ev.get('event') in ('subbatch_short_circuit_flat_estimate', 'subbatch_short_circuit_cross_backend_flat')
                for ev in history
            ):
                break

        def _over_budget_record(best_tuple: tuple, event_name: str) -> tuple[Callable, ExecutedGraphRecord]:
            b_fn, b_sb, b_rank, b_mem, b_hlo, b_ovr, b_adm, b_wall, b_modes = best_tuple
            # Never report a rejected candidate as admitted.
            over_status = 'rejected_over_budget' if b_adm.status != 'unknown' else 'unknown'
            _append_candidate_event(
                event_name, b_sb, b_ovr, b_adm, b_mem, b_hlo, b_wall, b_modes,
                extra={'admission_status': over_status, 'rank_bytes': b_rank},
            )
            return b_fn, _make_record(b_sb, b_ovr, b_adm, over_status, b_mem, b_hlo, b_wall)
        if attention_backend == ATTENTION_FALLBACK_BACKEND:
            if best_compiled is not None:
                if not grad_on_tpu or allow_over_budget:
                    return _over_budget_record(best_compiled, 'selected_best_fallback_over_budget')
                raise MemoryError(_format_admission_memory_error('grad', residue_total, attention_backend, best_compiled[1], best_compiled[6]))
            assert last_compile_oom is not None
            raise last_compile_oom
        if not self._allow_cuda_chunked_fallback(query_length):
            if best_compiled is not None:
                if not grad_on_tpu or allow_over_budget:
                    return _over_budget_record(best_compiled, 'selected_best_over_budget_no_chunked_fallback')
                raise MemoryError(_format_admission_memory_error('grad', residue_total, attention_backend, best_compiled[1], best_compiled[6]))
            raise RuntimeError(
                f'{attention_backend} attention ran out of memory compiling at every subbatch size for {residue_total} '
                f'padded residues (max state length {query_length}), and automatic CUDA BF16 query-chunking is disabled '
                f'above 256 residues. Set BC2_ALLOW_CUDA_CHUNKED_ATTENTION=1 to opt in explicitly.'
            ) from last_compile_oom
        prior_best = best_compiled[2] if best_compiled is not None else _prior_backend_best_bytes
        history.append({
            'event': 'fallback_to_chunked',
            'from_backend': attention_backend,
            'to_backend': ATTENTION_FALLBACK_BACKEND,
            'residue_total': residue_total,
        })
        print(f'{self.attention_backend} attention needs more than this worker may allocate at every subbatch size at {residue_total} padded residues; using the {ATTENTION_FALLBACK_BACKEND} route for this shape instead', flush=True)
        return self._fit_widest_shard(
            model, complex_shapes, reference_shapes, losses, gradient_arguments,
            shape_signature, ATTENTION_FALLBACK_BACKEND, residue_total, query_length,
            num_recycle=num_recycle, target_flexibility=target_flexibility,
            large_complex_initialization=large_complex_initialization,
            contiguous_prefix_mask=contiguous_prefix_mask,
            state_sm90_modes=state_sm90_modes,
            _fallback_history=history,
            _prior_backend_best_bytes=prior_best,
        )

    def _widest_shard_that_fits(self, *args, **kwargs):
        fn, rec = self._fit_widest_shard(*args, **kwargs)
        return fn, rec.executed_attention_backend, rec.executed_subbatch_size

    def _compiled_sequence_gradients(self, model: str, complex_shapes: tuple[tuple[str, tuple[str, ...], tuple[int, ...]], ...], reference_shapes: tuple[tuple[str, tuple[str, ...], tuple[int, ...]], ...], losses: dict[str, DesignLoss], attention_backend: str | None=None, subbatch_size: int | None | str='auto', *, num_recycle: int | None=None, target_flexibility: float | None=None, large_complex_initialization: bool | None=None, tri_attn_override: str | None=None, contiguous_prefix_mask: bool=False, state_sm90_modes: tuple[tuple[str, str], ...]=()) -> Callable:
        model_family = self.model_families[model]
        num_recycle = self.num_recycle if num_recycle is None else num_recycle
        target_flexibility = self.target_flexibility if target_flexibility is None else target_flexibility
        large_complex_initialization = self.large_complex_initialization if large_complex_initialization is None else large_complex_initialization
        attention_backend = attention_backend or self.attention_backend
        state_subbatch_sizes = self._grad_state_subbatch_sizes(complex_shapes, attention_backend, subbatch_size)
        normalized_sm90_modes = tuple(state_sm90_modes)
        remat_config = self._grad_remat_config(model_family, complex_shapes)
        cache_key = self._grad_compile_cache_key(model_family, complex_shapes, reference_shapes, losses, attention_backend, subbatch_size, remat_config=remat_config, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization, contiguous_prefix_mask=contiguous_prefix_mask, state_sm90_modes=normalized_sm90_modes, tri_attn_override=tri_attn_override)
        with self._state_lock:
            compiled_gradient, grad_gen = self._grad_cache_get_with_gen(cache_key)
        if compiled_gradient is None:
            # Read the decision from the same snapshot used to key this compilation.
            _, force_full_remat = remat_config
            state_mode_map = dict(normalized_sm90_modes)
            has_kv_perm_state = any(mode == 'kv_perm' for _, mode in normalized_sm90_modes)
            default_mode = 'prefix' if contiguous_prefix_mask else 'off'
            state_alphafold_runners = {
                state_name: self._alphafold_runner(
                    model_family,
                    sb,
                    attention_backend,
                    is_validation=False,
                    force_full_remat=force_full_remat,
                    contiguous_prefix_mask=(state_mode_map.get(state_name, default_mode) == 'prefix'),
                    tri_attn_kv_perm_enabled=(state_mode_map.get(state_name, default_mode) == 'kv_perm'),
                )
                for state_name, sb in state_subbatch_sizes
            }
            state_recycle_runners = (
                {
                    state_name: self._alphafold_runner(
                        model_family,
                        sb,
                        attention_backend,
                        intermediate_recycle=True,
                        is_validation=False,
                        contiguous_prefix_mask=(state_mode_map.get(state_name, default_mode) == 'prefix'),
                        tri_attn_kv_perm_enabled=(state_mode_map.get(state_name, default_mode) == 'kv_perm'),
                    )
                    for state_name, sb in state_subbatch_sizes
                }
                if (self.fast_kernels and num_recycle > 0)
                else {}
            )
            multi_chain_binders = self.multi_chain_binders
            amino_acid_bias = self.amino_acid_bias
            cyclic_offset_mode = self.cyclic_offset_mode
            fast_kernels = self.fast_kernels
            tpu_policy = getattr(self, 'tpu_runtime_policy', None)
            from bindcraft import _accel_tpu
            atom_pos_dtype = jnp.float32 if _accel_tpu.is_tpu_backend() else jnp.float16
            def predict_complex_arrays(alphafold_runner: 'af_model.RunModel', recycle_runner: 'af_model.RunModel | None', model_parameters: Array, key: Array, chain_names: tuple[str, ...], chain_lengths: tuple[int, ...], sequence: Array, atoms: Array, atom_mask: Array, flags: Array, residue_index: Array, dropout: Array, softmax_weight: Array, one_hot_weight: Array, temperature: Array, logit_scale: Array, tri_attn_kv_perm: Array | None=None):
                asym_id = residue_chain_ids(chain_lengths)
                entity_id = residue_entity_ids(chain_names, chain_lengths, multi_chain_binders)
                seq_mask = real_residue_weights(flags)
                sequence_features, sequence_profile = prepare_design_sequence_features(sequence, flags, softmax_weight, one_hot_weight, temperature, logit_scale, amino_acid_bias)
                model_residue_index = monomer_chain_break_indices(chain_lengths, residue_index, seq_mask) if model_family[0] == 'monomer' and len(chain_names) > 1 else residue_index
                model_inputs = alphafold_input_features(sequence_features, sequence_profile, atoms, atom_mask, model_residue_index, asym_id, seq_mask, flags, dropout, cyclic_offset_mode, entity_id, target_flexibility, large_complex_initialization, tri_attn_kv_perm=tri_attn_kv_perm)
                if tri_attn_override is not None:
                    from bindcraft import _pallas_tpu
                    with _pallas_tpu.tri_attn_mode_override_context(tri_attn_override):
                        alphafold_outputs = recycled_alphafold_outputs(alphafold_runner, model_parameters, key, model_inputs, num_recycle, recycle_runner=recycle_runner, scan_recycles=False)
                else:
                    alphafold_outputs = recycled_alphafold_outputs(alphafold_runner, model_parameters, key, model_inputs, num_recycle, recycle_runner=recycle_runner, scan_recycles=False)
                predicted_atom_positions = alphafold_outputs['structure_module']['final_atom_positions'].astype(atom_pos_dtype)
                predicted_atom_mask = alphafold_outputs['structure_module']['final_atom_mask'].astype(bool)
                metrics = alphafold_prediction_metrics(alphafold_outputs, seq_mask, interface_asym_ids(chain_names, chain_lengths))
                predicted_atom_positions = align_prediction_to_target_template(predicted_atom_positions, predicted_atom_mask, atoms, atom_mask, flags)
                input_chain_arrays = split_residue_arrays_by_chain(chain_names, chain_lengths, sequence=sequence, atoms=atoms, atom_mask=atom_mask, flags=flags, residue_index=residue_index)
                predicted_chain_arrays = split_residue_arrays_by_chain(chain_names, chain_lengths, atoms=predicted_atom_positions, atom_mask=predicted_atom_mask)
                input_complex = {name: Protein(**input_chain_arrays[name]) for name in chain_names}
                protein_complex = {name: input_complex[name].replace(**predicted_chain_arrays[name]) for name in chain_names}
                return input_complex, protein_complex, predicted_atom_positions, predicted_atom_mask, metrics
            def _eval_sequence_design_loss(model_parameters: Array, key: Array, sequences: dict[str, Array], state_templates: dict[str, dict[str, Array]], reference_templates: dict[str, dict[str, Array]], weights: dict[str, Array], frozen_interfaces: dict[str, dict[str, Array]], dropout: Array, softmax_weight: Array, one_hot_weight: Array, temperature: Array, logit_scale: Array, state_kv_perms: dict[str, Array]):
                with _tpu_runtime_policy_context(tpu_policy):
                    protein_states: ProteinStates = {}
                    predictions: StructurePredictions = {}
                    prediction_arrays: dict[str, tuple[Array, Array, dict]] = {}
                    for state_name, state_chain_names, chain_lengths in complex_shapes:
                        template = state_templates[state_name]
                        original_complex, predicted_complex, predicted_atom_positions, predicted_atom_mask, metrics = predict_complex_arrays(state_alphafold_runners[state_name], state_recycle_runners.get(state_name), model_parameters, key, state_chain_names, chain_lengths, jnp.concatenate([sequences[chain_name] for chain_name in state_chain_names], axis=0), template['atoms'], template['atom_mask'], template['flags'], template['residue_index'], dropout, softmax_weight, one_hot_weight, temperature, logit_scale, tri_attn_kv_perm=state_kv_perms.get(state_name))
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
            if has_kv_perm_state:
                def sequence_design_loss(model_parameters: Array, key: Array, sequences: dict[str, Array], state_templates: dict[str, dict[str, Array]], reference_templates: dict[str, dict[str, Array]], weights: dict[str, Array], frozen_interfaces: dict[str, dict[str, Array]], dropout: Array, softmax_weight: Array, one_hot_weight: Array, temperature: Array, logit_scale: Array, state_kv_perms: dict[str, Array]):
                    return _eval_sequence_design_loss(model_parameters, key, sequences, state_templates, reference_templates, weights, frozen_interfaces, dropout, softmax_weight, one_hot_weight, temperature, logit_scale, state_kv_perms)
            else:
                def sequence_design_loss(model_parameters: Array, key: Array, sequences: dict[str, Array], state_templates: dict[str, dict[str, Array]], reference_templates: dict[str, dict[str, Array]], weights: dict[str, Array], frozen_interfaces: dict[str, dict[str, Array]], dropout: Array, softmax_weight: Array, one_hot_weight: Array, temperature: Array, logit_scale: Array):
                    return _eval_sequence_design_loss(model_parameters, key, sequences, state_templates, reference_templates, weights, frozen_interfaces, dropout, softmax_weight, one_hot_weight, temperature, logit_scale, {})
            value_and_grad = jax.value_and_grad(sequence_design_loss, argnums=2, has_aux=True)

            @jax.jit
            def compiled_gradient(params, key, sequences, templates, references, weights, interfaces,
                                  dropout, softmax_weight, one_hot_weight, temperature, logit_scale, *extra):
                # The optimizer is part of the lowered executable and its argument
                # signature, so admission and first-run fences cover the entire step.
                step = extra[-1] if extra and isinstance(extra[-1], _FusedUpdate) else None
                result, grads = value_and_grad(
                    params, key, sequences, templates, references, weights, interfaces,
                    dropout, softmax_weight, one_hot_weight, temperature, logit_scale,
                    *(extra[:-1] if step is not None else extra),
                )
                if step is not None:
                    return result, step.apply(sequences, grads, softmax_weight, temperature)
                return result, grads

            with self._state_lock:
                existing, existing_gen = self._grad_cache_get_with_gen(cache_key)
                if existing is not None:
                    compiled_gradient, grad_gen = existing, existing_gen
                else:
                    self.gradient_compile_cache.set(cache_key, compiled_gradient)
                    grad_gen = getattr(self.gradient_compile_cache, '_generations', {}).get(cache_key)
        self._tls.last_grad_compile_entry = (cache_key, compiled_gradient, grad_gen)
        return compiled_gradient

    def prepare_gradient_step_session(self, protein_states: ProteinStates, optimizer):
        """Fuse one gradient and optimizer update with the normal AF2 dispatch."""
        from bindcraft.sequence_optimization import GradientSequenceOptimizer, finite_grad_guard_enabled

        if (not self.fast_kernels or len(self.models) != 1
                or not isinstance(optimizer, GradientSequenceOptimizer)
                or type(optimizer).update_sequence is not GradientSequenceOptimizer.update_sequence):
            return None
        names, shared = collect_shared_chains(protein_states)
        masks = {name: has_residue_flag(shared[name].flags, ResidueFlags.DESIGN) for name in names}
        designed = tuple(name for name in names if bool(masks[name].any()))
        if not designed or any(c not in designed for group in optimizer.multi_chain_binders for c in group):
            return None
        guard = finite_grad_guard_enabled()
        update = optimizer._get_compiled_update_fn(
            designed, tuple(len(shared[c]) for c in designed),
            tuple(shared[c].sequence.dtype for c in designed), optimizer.multi_chain_binders,
            _guard_enabled=guard,
        )
        canonical = canonical_chain_names(protein_states, canonical_state_names(protein_states), getattr(self, 'target_chain', None))
        step = _FusedUpdate({c: masks[c] for c in designed}, None, update,
                            tuple((c, canonical[c]) for c in designed))

        def run(states, losses, **kwargs):
            _, current = collect_shared_chains(states)
            opt_state = optimizer.optimizer_state
            if opt_state is None:
                opt_state = optimizer.gradient_transform.init(
                    {c: current[c].sequence.astype(jnp.float32) for c in designed}
                )
            with accel.fast_kernels_context(self.fast_kernels):
                preds, result, loss = self._sequence_gradients_in_context(
                    states, losses, fused_update=replace(step, state=opt_state), **kwargs
                )
            sequences, new_state = result[:2]
            changed = {c: current[c].replace(sequence=sequences[c]) for c in designed}
            return preds, update_shared_sequences(states, changed), loss, new_state, result[2] if guard else None

        return run

    def sequence_gradients(self, protein_states: ProteinStates, losses: dict[str, DesignLoss], model: str | None=None, softmax_weight: float=1.0, one_hot_weight: float=0.0, temperature: float=1.0, logit_scale: float=2.0, reference_predictions: StructurePredictions | None=None, compile_only: bool=False, compile_blocking: bool=True) -> tuple[StructurePredictions, dict[str, Array], Array]:
        with accel.fast_kernels_context(self.fast_kernels):
            return self._sequence_gradients_in_context(protein_states, losses, model=model, softmax_weight=softmax_weight, one_hot_weight=one_hot_weight, temperature=temperature, logit_scale=logit_scale, reference_predictions=reference_predictions, compile_only=compile_only, compile_blocking=compile_blocking)

    def _sequence_gradients_in_context(self, protein_states: ProteinStates, losses: dict[str, DesignLoss], model: str | None=None, softmax_weight: float=1.0, one_hot_weight: float=0.0, temperature: float=1.0, logit_scale: float=2.0, reference_predictions: StructurePredictions | None=None, compile_only: bool=False, compile_blocking: bool=True, fused_update: _FusedUpdate | None=None) -> tuple[StructurePredictions, dict[str, Array] | tuple, Array]:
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
        model_family = self.model_families[model]
        remat_identity = self._grad_remat_identity()
        use_cueq = bool(getattr(self, 'use_cueq', False))
        static_no_dropout = self._static_no_dropout(is_validation=False)
        bf16_pair_output = af_utils.bf16_pair_output_env_enabled()
        state_sm90_list: list[tuple[str, str]] = []
        state_kv_perms: dict[str, Array] = {}
        for state_name, _, _ in complex_shapes:
            sm90_mode, kv_perm = self._cached_sm90_tri_attn_layout(state_templates[state_name]['flags'], is_flags=True)
            state_sm90_list.append((state_name, sm90_mode))
            if sm90_mode == 'kv_perm' and kv_perm is not None:
                state_kv_perms[state_name] = kv_perm
        state_sm90_modes = (
            tuple(state_sm90_list)
            if any(mode != 'off' for _, mode in state_sm90_list)
            else ()
        )
        contiguous_prefix_mask = bool(state_sm90_modes) and all(mode == 'prefix' for _, mode in state_sm90_modes)
        has_kv_perm_state = bool(state_kv_perms)
        shape_signature = (model_family, complex_shapes, reference_shapes, self.multi_chain_binders, num_recycle, target_flexibility, large_complex_initialization, bool(self.fast_kernels), getattr(self, 'tpu_kernel_config', ()), use_cueq, remat_identity, static_no_dropout, bf16_pair_output, bool(contiguous_prefix_mask), state_sm90_modes)
        residue_total = sum(sum(chain_lengths) for _, _, chain_lengths in complex_shapes)
        max_state_residues = max((sum(chain_lengths) for _, _, chain_lengths in complex_shapes), default=0)
        with self._state_lock:
            cached_backend = self.shape_attention_backend.get(shape_signature)
            cached_subbatch = self.shape_subbatch_size.get(shape_signature)
            cached_tri_override = getattr(self, '_shape_tri_attn_override', {}).get(shape_signature)
        attention_backend = cached_backend if cached_backend is not None else self.attention_backend
        subbatch_size = cached_subbatch if cached_backend is not None else self.subbatch_ladder(residue_total, attention_backend)[0]
        tri_override: str | None = cached_tri_override if cached_backend is not None else None
        gradient_arguments = (self.model_parameters[model], call_key, sequences, state_templates, reference_templates, weights, frozen_interfaces, jnp.asarray(dropout), jnp.asarray(softmax_weight), jnp.asarray(one_hot_weight), jnp.asarray(temperature), jnp.asarray(logit_scale))
        if has_kv_perm_state:
            gradient_arguments = gradient_arguments + (state_kv_perms,)
        if fused_update is not None:
            gradient_arguments += (fused_update,)
        loss_sig = self._grad_loss_signature(losses)
        grad_arg_sig = _args_signature(self._param_tree_sigs.get(model), gradient_arguments[1:])
        grad_compile_key = self._grad_compile_cache_key(model_family, complex_shapes, reference_shapes, losses, attention_backend, subbatch_size, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization, static_no_dropout=static_no_dropout, contiguous_prefix_mask=contiguous_prefix_mask, state_sm90_modes=state_sm90_modes, tri_attn_override=tri_override)
        grad_exec_key = (grad_compile_key, loss_sig, grad_arg_sig)
        exec_fence_key = (grad_compile_key, grad_arg_sig)
        compile_lock_key = self._grad_compile_lock_key(shape_signature, losses, attention_backend, subbatch_size, grad_arg_sig)
        grad_record: ExecutedGraphRecord | None = None
        cached_grad_entry: _CompiledGradEntry | None = None
        compiled_sequence_gradients: Callable | None = None
        grad_token: tuple[Callable, int] | None = None
        self._tls.last_grad_compile_entry = None

        def _store_grad_shape_state_locked(be: str, sb: int | None, ovr: str | None, history: list[dict] | tuple) -> None:
            self.shape_attention_backend[shape_signature] = be
            self.shape_subbatch_size[shape_signature] = sb
            if hasattr(self, '_shape_tri_attn_override'):
                self._shape_tri_attn_override[shape_signature] = ovr
            if hasattr(self, '_shape_fallback_history'):
                self._shape_fallback_history[shape_signature] = [_thaw_record_value(ev) for ev in history]

        def _lookup_cached_grad_locked() -> bool:
            nonlocal cached_grad_entry, grad_record, attention_backend, subbatch_size, tri_override, compiled_sequence_gradients, grad_compile_key, grad_exec_key, exec_fence_key, compile_lock_key, grad_token
            cur_backend = self.shape_attention_backend.get(shape_signature)
            if cur_backend is None:
                return False
            cur_subbatch = self.shape_subbatch_size.get(shape_signature)
            cur_override = getattr(self, '_shape_tri_attn_override', {}).get(shape_signature)
            cur_compile_key = self._grad_compile_cache_key(
                model_family, complex_shapes, reference_shapes, losses,
                cur_backend, cur_subbatch,
                num_recycle=num_recycle, target_flexibility=target_flexibility,
                large_complex_initialization=large_complex_initialization,
                static_no_dropout=static_no_dropout,
                contiguous_prefix_mask=contiguous_prefix_mask,
                state_sm90_modes=state_sm90_modes,
                tri_attn_override=cur_override,
            )
            cur_exec_key = (cur_compile_key, loss_sig, grad_arg_sig)
            raw_exec_entry = self._compiled_grad_exec_keys.get(cur_exec_key)
            if not isinstance(raw_exec_entry, _CompiledGradEntry):
                return False
            if not _cached_admission_allowed(
                raw_exec_entry.record,
                raw_exec_entry.admission,
                raw_exec_entry.admitted_with_override,
                on_tpu=_default_backend_is_tpu_fail_closed(),
            ):
                exec_map = getattr(self._compiled_grad_exec_keys, 'compiled_functions', None)
                if exec_map is not None:
                    exec_map.pop(cur_exec_key, None)
                return False
            if not self._grad_token_valid_locked(cur_compile_key, raw_exec_entry.token):
                exec_map = getattr(self._compiled_grad_exec_keys, 'compiled_functions', None)
                if exec_map is not None:
                    exec_map.pop(cur_exec_key, None)
                return False
            cached_grad_entry = raw_exec_entry
            grad_record = raw_exec_entry.record
            attention_backend = grad_record.executed_attention_backend
            subbatch_size = grad_record.executed_subbatch_size
            tri_override = grad_record.tri_attn_override
            compiled_sequence_gradients = raw_exec_entry.executable
            grad_compile_key = cur_compile_key
            grad_exec_key = cur_exec_key
            exec_fence_key = (cur_compile_key, grad_arg_sig)
            compile_lock_key = self._grad_compile_lock_key(shape_signature, losses, attention_backend, subbatch_size, grad_arg_sig)
            grad_token = raw_exec_entry.token
            return True

        def _fit_and_cache_grad(*, store_exec_on_compile_only: bool, allow_override_flag: bool) -> None:
            nonlocal compiled_sequence_gradients, grad_record, attention_backend, subbatch_size, tri_override, cached_grad_entry, grad_compile_key, grad_exec_key, exec_fence_key, grad_token
            if hasattr(self, '_tls'):
                self._tls.last_fit_admission = None
                self._tls.last_grad_compile_entry = None
            if getattr(self._widest_shard_that_fits, '__func__', self._widest_shard_that_fits) is not _BASE_WIDEST_SHARD_THAT_FITS:
                compiled_sequence_gradients, resolved_backend, resolved_sb = self._widest_shard_that_fits(
                    model, complex_shapes, reference_shapes, losses, gradient_arguments,
                    shape_signature, self.attention_backend, residue_total, max_state_residues,
                    num_recycle=num_recycle, target_flexibility=target_flexibility,
                    large_complex_initialization=large_complex_initialization,
                    contiguous_prefix_mask=contiguous_prefix_mask,
                    state_sm90_modes=state_sm90_modes,
                )
                grad_record = ExecutedGraphRecord(
                    role='grad',
                    model=model,
                    requested_attention_backend=getattr(self, 'requested_attention_backend', self.attention_backend),
                    executed_attention_backend=resolved_backend,
                    executed_subbatch_size=resolved_sb,
                    tri_attn_override=None,
                    tpu_kernel_policy=getattr(self, 'tpu_kernel_config', ()),
                    admission_status='unknown',
                    admission_metric='unknown',
                    admission_estimate_bytes=None,
                    admission_budget_bytes=None,
                    memory_report={},
                    hlo_report={},
                    fallback_history=(),
                    compile_wall_s=0.0,
                )
            else:
                compiled_sequence_gradients, grad_record = self._fit_widest_shard(
                    model, complex_shapes, reference_shapes, losses, gradient_arguments,
                    shape_signature, self.attention_backend, residue_total, max_state_residues,
                    num_recycle=num_recycle, target_flexibility=target_flexibility,
                    large_complex_initialization=large_complex_initialization,
                    contiguous_prefix_mask=contiguous_prefix_mask,
                    state_sm90_modes=state_sm90_modes,
                )
            fit_adm = getattr(getattr(self, '_tls', None), 'last_fit_admission', None)
            fit_over_budget = bool(
                allow_override_flag
                and grad_record.admission_status != 'admitted'
                and _default_backend_is_tpu_fail_closed()
                and _allow_over_budget_enabled()
            )
            attention_backend = grad_record.executed_attention_backend
            subbatch_size = grad_record.executed_subbatch_size
            tri_override = grad_record.tri_attn_override
            grad_compile_key = self._grad_compile_cache_key(
                model_family, complex_shapes, reference_shapes, losses,
                attention_backend, subbatch_size,
                num_recycle=num_recycle, target_flexibility=target_flexibility,
                large_complex_initialization=large_complex_initialization,
                static_no_dropout=static_no_dropout,
                contiguous_prefix_mask=contiguous_prefix_mask,
                state_sm90_modes=state_sm90_modes,
                tri_attn_override=tri_override,
            )
            grad_exec_key = (grad_compile_key, loss_sig, grad_arg_sig)
            exec_fence_key = (grad_compile_key, grad_arg_sig)
            _COMPILE_LOCK_TLS.ready_shape_override = self._grad_compile_lock_key(shape_signature, losses, attention_backend, subbatch_size, grad_arg_sig)
            with self._state_lock:
                grad_token = self._resolve_grad_compile_token_locked(grad_compile_key, compiled_sequence_gradients)
                token_valid = self._grad_token_valid_locked(grad_compile_key, grad_token)
                cached_grad_entry = _CompiledGradEntry(
                    executable=compiled_sequence_gradients,
                    record=grad_record,
                    fenced=False,
                    admission=fit_adm,
                    admitted_with_override=fit_over_budget,
                    token=grad_token,
                )
                if token_valid:
                    _store_grad_shape_state_locked(attention_backend, subbatch_size, tri_override, grad_record.fallback_history)
                    if store_exec_on_compile_only and compile_only:
                        self._compiled_grad_exec_keys.set(grad_exec_key, cached_grad_entry)

        with self._state_lock:
            grad_already_compiled = _lookup_cached_grad_locked()
        compile_ready = grad_already_compiled
        if not grad_already_compiled:
            with self._shape_lock(('grad', shape_signature)):
                with self._state_lock:
                    grad_already_compiled = _lookup_cached_grad_locked()
                if grad_already_compiled:
                    compile_ready = True
                else:
                    # ALWAYS fit new grad_exec_keys through _fit_widest_shard so a new argument
                    # signature never reuses a stale memory decision from a different executable.
                    with one_worker_compiles(compile_lock_key, compile_blocking) as compiling:
                        if compiling:
                            _fit_and_cache_grad(store_exec_on_compile_only=True, allow_override_flag=True)
                            compile_ready = True
                        elif not compile_only and _default_backend_is_tpu_fail_closed() and not _allow_over_budget_enabled():
                            # TPU admission is fail-closed even when cross-process compile lock is busy.
                            _fit_and_cache_grad(store_exec_on_compile_only=False, allow_override_flag=False)
                            compile_ready = True
                        else:
                            self._tls.last_grad_compile_entry = None
                            compiled_sequence_gradients = self._compiled_sequence_gradients(
                                model, complex_shapes, reference_shapes, losses,
                                cached_backend if cached_backend is not None else self.attention_backend,
                                cached_subbatch if cached_backend is not None else subbatch_size,
                                num_recycle=num_recycle, target_flexibility=target_flexibility,
                                large_complex_initialization=large_complex_initialization,
                                tri_attn_override=cached_tri_override,
                                contiguous_prefix_mask=contiguous_prefix_mask,
                                state_sm90_modes=state_sm90_modes,
                            )
                            with self._state_lock:
                                grad_token = self._resolve_grad_compile_token_locked(grad_compile_key, compiled_sequence_gradients)
        self._tls.grad_compile_ready = compile_ready
        if grad_record is not None:
            with self._state_lock:
                self._install_compiled_grad_record(grad_record)
        if compile_only:
            return {}, {}, jnp.asarray(0.0)
        if compiled_sequence_gradients is None:
            self._tls.last_grad_compile_entry = None
            compiled_sequence_gradients = self._compiled_sequence_gradients(model, complex_shapes, reference_shapes, losses, attention_backend, subbatch_size, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization, tri_attn_override=tri_override, contiguous_prefix_mask=contiguous_prefix_mask, state_sm90_modes=state_sm90_modes)
            with self._state_lock:
                grad_token = self._resolve_grad_compile_token_locked(grad_compile_key, compiled_sequence_gradients)
        if grad_record is None:
            self.last_attention_backend = attention_backend
            self.last_subbatch_size = subbatch_size
        with self._state_lock:
            fence_tokens = self.__dict__.setdefault('_grad_fence_tokens', {})
            needs_fence = (
                cached_grad_entry is None
                or not cached_grad_entry.fenced
                or _fence_every_step_enabled()
                or exec_fence_key not in self.executed_lengths
                or (self._grad_cache_tracks_generations() and grad_token is None)
                or (grad_token is not None and not self._tokens_match(fence_tokens.get(exec_fence_key), grad_token))
            )
        did_fence = False
        try:
            assert compiled_sequence_gradients is not None
            (design_loss, prediction_arrays), shared_chain_gradients = compiled_sequence_gradients(*gradient_arguments)
            if needs_fence:
                jax.block_until_ready(((design_loss, prediction_arrays), shared_chain_gradients))
                did_fence = True
            with self._state_lock:
                token_valid = self._grad_token_valid_locked(grad_compile_key, grad_token)
                if did_fence and token_valid:
                    self.executed_lengths.add(exec_fence_key)
                    if grad_token is not None:
                        self.__dict__.setdefault('_grad_fence_tokens', {})[exec_fence_key] = grad_token
                    if cached_grad_entry is not None:
                        cached_grad_entry.fenced = True
                if grad_record is not None:
                    self._install_grad_record(grad_record)
                    if token_valid:
                        if cached_grad_entry is None:
                            self._compiled_grad_exec_keys.set(
                                grad_exec_key,
                                _CompiledGradEntry(executable=compiled_sequence_gradients, record=grad_record, fenced=did_fence, token=grad_token),
                            )
                        elif self._compiled_grad_exec_keys.get(grad_exec_key) is not cached_grad_entry:
                            self._compiled_grad_exec_keys.set(grad_exec_key, cached_grad_entry)
            self._fire_post_first_gradient_hook()
        except Exception as gradient_failure:
            if is_cuda_graph_launch_error(gradient_failure):
                with self._state_lock:
                    exec_map = getattr(self._compiled_grad_exec_keys, 'compiled_functions', None)
                    if exec_map is not None:
                        exec_map.pop(grad_exec_key, None)
                raise RuntimeError(_format_cuda_graph_launch_diagnostic(gradient_failure)) from gradient_failure
            if not is_out_of_memory(gradient_failure):
                with self._state_lock:
                    exec_map = getattr(self._compiled_grad_exec_keys, 'compiled_functions', None)
                    if exec_map is not None:
                        exec_map.pop(grad_exec_key, None)
                raise
            with self._state_lock:
                self._invalidate_grad_exec_token_locked(grad_exec_key, exec_fence_key, grad_token)
            last_oom: Exception = gradient_failure
            recovered = False
            history_so_far: list[dict] = list(grad_record.fallback_history) if grad_record is not None else []
            param_bytes = float(getattr(self, '_param_tree_bytes', {}).get(model, 0.0))
            policy_key = getattr(self, 'tpu_kernel_config', ())
            req_backend = getattr(self, 'requested_attention_backend', attention_backend)
            allow_over_budget = _allow_over_budget_enabled()
            fits_patched = _fits_monkeypatched()
            grad_on_tpu = _default_backend_is_tpu_fail_closed()

            def _admit_and_install_recovery(target_backend: str, target_sb: int | None, target_ovr: str | None, cand_fn: Callable, cand_exec, compile_s: float, event_dict: dict, target_compile_key: tuple, target_exec_key: tuple, target_fence_key: tuple, target_token: tuple[Callable, int] | None) -> tuple[bool, tuple | None]:
                cand_mem = executable_memory_report(cand_exec)
                cand_hlo = _inspect_executable_hlo(cand_exec)
                cand_adm, cand_fits = _admit_executable(
                    cand_exec, param_bytes=param_bytes, mem_report=cand_mem,
                    on_tpu=grad_on_tpu, fits_patched=fits_patched,
                )
                if not cand_fits and not allow_over_budget and (grad_on_tpu or fits_patched):
                    return False, (cand_adm,)
                out = cand_fn(*gradient_arguments)
                jax.block_until_ready(out)
                event_dict['admission_status'] = cand_adm.status
                history_so_far.append(event_dict)
                new_rec = ExecutedGraphRecord(
                    role='grad',
                    model=model,
                    requested_attention_backend=req_backend,
                    executed_attention_backend=target_backend,
                    executed_subbatch_size=target_sb,
                    tri_attn_override=target_ovr,
                    tpu_kernel_policy=policy_key,
                    admission_status=cand_adm.status,
                    admission_metric=cand_adm.metric,
                    admission_estimate_bytes=cand_adm.estimate_bytes,
                    admission_budget_bytes=cand_adm.budget_bytes,
                    memory_report=cand_mem,
                    hlo_report=cand_hlo,
                    fallback_history=tuple(history_so_far),
                    compile_wall_s=compile_s,
                )
                with self._state_lock:
                    token_valid = self._grad_token_valid_locked(target_compile_key, target_token)
                    if token_valid:
                        _store_grad_shape_state_locked(target_backend, target_sb, target_ovr, history_so_far)
                        self._compiled_grad_exec_keys.set(
                            target_exec_key,
                            _CompiledGradEntry(
                                executable=cand_fn,
                                record=new_rec,
                                fenced=True,
                                admission=cand_adm,
                                admitted_with_override=(not cand_fits and allow_over_budget),
                                token=target_token,
                            ),
                        )
                        if target_token is not None:
                            self.__dict__.setdefault('_grad_fence_tokens', {})[target_fence_key] = target_token
                        self.executed_lengths.add(target_fence_key)
                    self._install_grad_record(new_rec)
                self._fire_post_first_gradient_hook()
                return True, out

            narrower_subbatches = _narrower_subbatches(
                self.subbatch_ladder(residue_total, attention_backend),
                subbatch_size,
            )
            retry_full = self._retry_foldjet_full_remat(model, complex_shapes)
            candidates = ((subbatch_size,) if retry_full else ()) + tuple(narrower_subbatches)
            for index, candidate_subbatch in enumerate(candidates):
                same_width = retry_full and index == 0
                strategy = 'full remat at' if same_width else 'narrower'
                _maybe_clear_metal_cache()
                print(
                    f'{residue_total} padded residues ran out of memory executing at subbatch size '
                    f'{subbatch_size}; retrying with {strategy} subbatch size {candidate_subbatch}',
                    flush=True,
                )
                history_so_far.append({
                    'event': 'runtime_oom_full_remat' if same_width else 'runtime_oom_narrow_subbatch',
                    'attention_backend': attention_backend,
                    'from_subbatch_size': subbatch_size,
                    'to_subbatch_size': candidate_subbatch,
                    'tri_attn_override': tri_override,
                    'error': str(last_oom)[:400],
                })
                retry_compile_key = self._grad_compile_cache_key(model_family, complex_shapes, reference_shapes, losses, attention_backend, candidate_subbatch, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization, static_no_dropout=static_no_dropout, contiguous_prefix_mask=contiguous_prefix_mask, state_sm90_modes=state_sm90_modes, tri_attn_override=tri_override)
                retry_exec_key = (retry_compile_key, loss_sig, grad_arg_sig)
                retry_fence_key = (retry_compile_key, grad_arg_sig)
                retry_token: tuple[Callable, int] | None = None
                try:
                    # Preserve tri_attn_override across narrower runtime retries!
                    self._tls.last_grad_compile_entry = None
                    candidate_compiled = self._compiled_sequence_gradients(
                        model, complex_shapes, reference_shapes, losses,
                        attention_backend, candidate_subbatch,
                        num_recycle=num_recycle, target_flexibility=target_flexibility,
                        large_complex_initialization=large_complex_initialization,
                        tri_attn_override=tri_override,
                        contiguous_prefix_mask=contiguous_prefix_mask,
                        state_sm90_modes=state_sm90_modes,
                    )
                    with self._state_lock:
                        retry_token = self._resolve_grad_compile_token_locked(retry_compile_key, candidate_compiled)
                    c_t0 = time.perf_counter()
                    if hasattr(candidate_compiled, 'lower') or grad_on_tpu or fits_patched:
                        candidate_exec = candidate_compiled.lower(*gradient_arguments).compile()
                        candidate_compile_s = time.perf_counter() - c_t0
                    else:
                        candidate_exec = None
                        candidate_compile_s = 0.0
                    ok, payload = _admit_and_install_recovery(
                        attention_backend, candidate_subbatch, tri_override,
                        candidate_compiled, candidate_exec, candidate_compile_s,
                        {
                            'event': 'runtime_oom_recovered',
                            'attention_backend': attention_backend,
                            'subbatch_size': candidate_subbatch,
                            'tri_attn_override': tri_override,
                            'compile_wall_s': candidate_compile_s,
                        },
                        retry_compile_key, retry_exec_key, retry_fence_key, retry_token,
                    )
                    if not ok:
                        cand_adm = payload[0]
                        history_so_far.append({
                            'event': 'runtime_oom_retry_rejected_memory_budget',
                            'attention_backend': attention_backend,
                            'subbatch_size': candidate_subbatch,
                            'tri_attn_override': tri_override,
                            'admission_status': cand_adm.status,
                            'admission_metric': cand_adm.metric,
                            'admission_estimate_bytes': cand_adm.estimate_bytes,
                            'admission_budget_bytes': cand_adm.budget_bytes,
                            'admission_reason': cand_adm.reason,
                            'compile_wall_s': candidate_compile_s,
                        })
                        subbatch_size = candidate_subbatch
                        continue
                    (design_loss, prediction_arrays), shared_chain_gradients = payload
                except Exception as retry_failure:
                    if is_cuda_graph_launch_error(retry_failure):
                        raise RuntimeError(_format_cuda_graph_launch_diagnostic(retry_failure)) from retry_failure
                    if not is_out_of_memory(retry_failure):
                        raise
                    with self._state_lock:
                        self._invalidate_grad_exec_token_locked(retry_exec_key, retry_fence_key, retry_token)
                    last_oom = retry_failure
                    subbatch_size = candidate_subbatch
                    continue
                compiled_sequence_gradients = candidate_compiled
                subbatch_size = candidate_subbatch
                grad_compile_key = retry_compile_key
                grad_exec_key = retry_exec_key
                exec_fence_key = retry_fence_key
                grad_token = retry_token
                recovered = True
                break
            if not recovered:
                if attention_backend == ATTENTION_FALLBACK_BACKEND:
                    raise last_oom
                _maybe_clear_metal_cache()
                chunked_subbatch = resolve_subbatch_size(residue_total, self.subbatch_size, fast_kernels=self.fast_kernels, attention_backend=ATTENTION_FALLBACK_BACKEND)
                fallback_compile_key = self._grad_compile_cache_key(model_family, complex_shapes, reference_shapes, losses, ATTENTION_FALLBACK_BACKEND, chunked_subbatch, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization, static_no_dropout=static_no_dropout, contiguous_prefix_mask=contiguous_prefix_mask, state_sm90_modes=state_sm90_modes, tri_attn_override=None)
                fallback_exec_key = (fallback_compile_key, loss_sig, grad_arg_sig)
                fallback_fence_key = (fallback_compile_key, grad_arg_sig)
                self._tls.last_grad_compile_entry = None
                compiled_sequence_gradients, chunked_exec, chunked_compile_s = self._compile_chunked_fallback(
                    model, complex_shapes, reference_shapes, losses, gradient_arguments,
                    shape_signature, residue_total, chunked_subbatch,
                    'ran out of memory despite fitting the check', max_state_residues,
                    num_recycle=num_recycle, target_flexibility=target_flexibility,
                    large_complex_initialization=large_complex_initialization,
                    contiguous_prefix_mask=contiguous_prefix_mask,
                    state_sm90_modes=state_sm90_modes,
                )
                with self._state_lock:
                    fallback_token = self._resolve_grad_compile_token_locked(fallback_compile_key, compiled_sequence_gradients)
                try:
                    ok, payload = _admit_and_install_recovery(
                        ATTENTION_FALLBACK_BACKEND, chunked_subbatch, None,
                        compiled_sequence_gradients, chunked_exec, chunked_compile_s,
                        {
                            'event': 'runtime_oom_fallback_to_chunked',
                            'from_backend': attention_backend,
                            'to_backend': ATTENTION_FALLBACK_BACKEND,
                            'subbatch_size': chunked_subbatch,
                            'tri_attn_override': None,
                            'compile_wall_s': chunked_compile_s,
                            'error': str(last_oom)[:400],
                        },
                        fallback_compile_key, fallback_exec_key, fallback_fence_key, fallback_token,
                    )
                except Exception as fallback_failure:
                    with self._state_lock:
                        self._invalidate_grad_exec_token_locked(fallback_exec_key, fallback_fence_key, fallback_token)
                    if is_cuda_graph_launch_error(fallback_failure):
                        raise RuntimeError(_format_cuda_graph_launch_diagnostic(fallback_failure)) from fallback_failure
                    raise
                if not ok:
                    raise MemoryError(_format_admission_memory_error('grad', residue_total, ATTENTION_FALLBACK_BACKEND, chunked_subbatch, payload[0]))
                (design_loss, prediction_arrays), shared_chain_gradients = payload
                grad_compile_key = fallback_compile_key
                grad_exec_key = fallback_exec_key
                exec_fence_key = fallback_fence_key
                grad_token = fallback_token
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
        if fused_update is not None:
            return predictions, shared_chain_gradients, design_loss
        sequence_gradients = {
            chain_source_names[name]: (
                shared_chain_gradients[name][:len(original_shared_chains[chain_source_names[name]])]
                if name in shared_chain_gradients
                else jnp.zeros_like(original_shared_chains[chain_source_names[name]].sequence)
            )
            for name in shared_chain_names
        }
        return predictions, sequence_gradients, design_loss
_BASE_WIDEST_SHARD_THAT_FITS = AlphaFoldDesignModel._widest_shard_that_fits
MULTIMER_POOL: tuple[str, ...] = tuple(f'model_{i}_multimer_v3' for i in range(1, 6))
MONOMER_POOL: tuple[str, ...] = ('model_1_ptm', 'model_2_ptm')
