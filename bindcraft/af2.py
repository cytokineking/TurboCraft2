# Portions Copyright (c) 2026 Martin Pacesa, University of Zurich, and the BindCraft2 contributors (see LICENSES/BindCraft2-SAL.txt).
# Modifications and additions Copyright (c) 2026 Ariax Bio, LLC (see LICENSE).
# SPDX-License-Identifier: LicenseRef-BindCraft2-SAL AND LicenseRef-AriaxBio-SAL-1.2
from bindcraft._engine import kernel_env
from bindcraft._engine import cuda as cuda_engine
from bindcraft import _gpu_memory
from bindcraft.af import cuda_fallback
from bindcraft._engine import metal as metal_engine
import contextvars
import copy
import functools
import gc
import math
import platform
import re
import tempfile
import threading
import time
import traceback
import warnings
import weakref
import hashlib
import json
import os
from collections import OrderedDict
from collections.abc import Mapping, MutableMapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Callable, NamedTuple
import logging
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from bindcraft import model_weights
from bindcraft import _engine
from bindcraft._engine import tpu
from bindcraft.af.alphafold.common import confidence, residue_constants
from bindcraft.af.alphafold.model import config as af_config, data as af_data, model as af_model, modules as af_modules, modules_multimer as af_modules_multimer, prng as af_prng, utils as af_utils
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


def _detach_exception_traceback(exc: BaseException) -> BaseException:
    """Clear frame locals and detach traceback chain so dropped GPU slabs can be GC'd before OOM retry."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        tb = cur.__traceback__
        if tb is not None:
            try:
                traceback.clear_frames(tb)
            except Exception:
                pass
        nxt = cur.__cause__ or cur.__context__
        cur.__traceback__ = None
        cur.__cause__ = None
        cur.__context__ = None
        cur = nxt
    return exc


def _jax_compile_context_key() -> tuple:
    """Snapshot active JAX compilation flags affecting lowered HLO and numerics."""
    cfg = getattr(jax, 'config', None)
    if cfg is None:
        return (None, None, None, None)
    return (
        bool(getattr(cfg, 'jax_enable_x64', False)),
        getattr(cfg, 'jax_default_matmul_precision', None),
        getattr(cfg, 'jax_default_prng_impl', None),
        bool(getattr(cfg, 'jax_threefry_partitionable', False)),
    )


_DICT_MISSING = object()
_WARNED_USE_CUEQ_NATIVE_BYPASS = False
_PREPARED_CALL_MAX_ENTRIES = 8
_ON_DEVICE_KEY_PLATFORMS = ('gpu', 'cuda', 'metal')
_PREPARED_CALL_ENV_EXTRA_KEYS: tuple[str, ...] = (
    'TC2_PREPARED_CALL',
    'TC2_KEY_ON_DEVICE',
    'TC2_METAL_FUSED_SESSION',
    'TC2_METAL_OPM_FAST',
    'TC2_STATIC_EMBED_CACHE',
    'TC2_METAL_MONOMER_TEMPLATE_HOIST',
    'BC2_FAST_KERNELS',
    'BC2_CUDA_AF2_LENGTH_BUCKET',
    'BC2_TPU_FENCE_EVERY_STEP',
    'BC2_CUDA_REMAT_MODE',
    'BC2_CUDA_REMAT_TAIL_BLOCKS',
    'BC2_CUDA_REMAT_PREVENT_CSE',
    'BC2_CUDA_REMAT_VRAM_SAFE',
    'BC2_CUDA_ALL_MASKS_THREEFRY',
    'BC2_CUDA_THREEFRY_KEY_TABLE',
    'BC2_CUDA_NATIVE_TRUNK',
    'BC2_CUDA_NATIVE_AUX',
    'BC2_CUDA_NATIVE_SM',
    'BC2_CUDA_FOLDJET_CMDBUF',
    'BC2_CUDA_BF16_PAIR_OUTPUT',
    'TC2_METAL_LENGTH_BUCKET_SIZE',
    'BC2_STATIC_PACK_CACHE',
    'NVCC',
    'PATH',
    'CUDA_HOME',
    'CUDA_PATH',
)


def _prepared_call_enabled() -> bool:
    raw = os.environ.get('TC2_PREPARED_CALL', '').strip().lower()
    return raw not in _FALSE_ENV_VALUES if raw else True


def _key_on_device_enabled() -> bool:
    raw = os.environ.get('TC2_KEY_ON_DEVICE', '').strip().lower()
    return raw not in _FALSE_ENV_VALUES if raw else True


_JIT_SPLIT_FIRST_KEY_CACHE: dict[int, Callable] = {}


def _jit_split_first_key(key: Array) -> Array:
    """Split a GPU/Metal uint32[2] legacy key asynchronously on-device and return split[0]."""
    dev_id = id(getattr(key, 'device', None))
    fn = _JIT_SPLIT_FIRST_KEY_CACHE.get(dev_id)
    if fn is None:
        fn = jax.jit(lambda k: jax.random.split(k)[0])
        if len(_JIT_SPLIT_FIRST_KEY_CACHE) < 16:
            _JIT_SPLIT_FIRST_KEY_CACHE[dev_id] = fn
    return fn(key)


class _PreparedModelStateSig(NamedTuple):
    model_family: object
    num_recycle: object
    target_flexibility: object
    large_complex_initialization: object
    target_pad_length: object
    length_bucket_size: object
    auto_length_bucket: bool
    variable_length: object
    multi_chain_binders: object
    cyclic_offset_mode: object
    fast_kernels: bool
    is_validation: bool
    use_cueq: bool
    use_remat: bool
    remat_policy: object
    attention_backend: object
    subbatch_size: object
    tpu_kernel_config: object
    target_chain: object
    full_remat_retries: frozenset
    accel_fast_kernels: bool
    default_backend: str
    jax_default_device: object
    jax_enable_x64: bool
    jax_threefry_partitionable: bool
    jax_default_matmul_precision: object
    jax_enable_checks: bool
    jax_disable_jit: bool
    amino_acid_bias_id: int
    jax_compile_context: tuple = ()


@dataclass
class _PreparedNativeCall:
    """Reusable warm dispatch bundle for AlphaFoldDesignModel._sequence_gradients_in_context."""
    model: str
    raw_env: tuple
    model_state_sig: tuple
    params_snapshot: object
    param_tree_sig: object
    param_gen: int
    param_dchecks: object
    shape_signature: tuple
    cached_backend: object
    cached_subbatch: object
    cached_tri_override: object
    grad_compile_key: tuple
    grad_exec_key: tuple
    exec_fence_key: tuple
    grad_token: tuple | None
    cached_grad_entry: object
    grad_record: object
    executable: Callable
    method_refs: tuple
    helper_refs: tuple
    state_specs: tuple
    loss_specs: tuple
    weights_dict: dict
    state_templates: dict
    reference_templates: dict
    frozen_interfaces: dict
    optional_tail_args: tuple
    seq_specs: tuple
    seq_pad_caches: dict
    key_sig: tuple
    static_embed_l2_checks: tuple
    static_embed_runner_checks: tuple
    loss_partial_checks: tuple
    output_specs: tuple
    grad_output_specs: tuple
    scalar_cache: tuple
    strong_refs: tuple
    fused_key: tuple | None = None
    fused_update_fn: Callable | None = None
    fused_chains: tuple | None = None
    fused_mask_keys: tuple | None = None
    fused_mask_sigs: tuple | None = None
    fused_state_treedef: object = None
    fused_state_leaf_sigs: tuple | None = None
    orig_shared_exec: Callable | None = None


def _prepared_array_sig_static(value) -> tuple:
    return (
        type(value),
        getattr(value, 'shape', None),
        getattr(value, 'dtype', None),
        bool(getattr(getattr(value, 'aval', value), 'weak_type', False)),
        getattr(value, 'sharding', None),
    )


def _prepared_tree_sig(tree) -> tuple:
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    return (treedef, tuple(_prepared_array_sig_static(leaf) for leaf in leaves))


class _MetalPreparedModelStateSig(NamedTuple):
    model_family: object
    num_recycle: object
    target_flexibility: object
    large_complex_initialization: object
    target_pad_length: object
    length_bucket_size: object
    auto_length_bucket: bool
    variable_length: object
    multi_chain_binders: object
    cyclic_offset_mode: object
    fast_kernels: bool
    is_validation: bool
    use_cueq: bool
    use_remat: bool
    remat_policy: object
    attention_backend: object
    subbatch_size: object
    tpu_kernel_config: object
    target_chain: object
    full_remat_retries: frozenset
    accel_fast_kernels: bool
    default_backend: str
    jax_default_device: object
    jax_enable_x64: bool
    amino_acid_bias_id: int


@dataclass
class _MetalPreparedNativeCall:
    """Reusable warm dispatch bundle for AlphaFoldDesignModel._sequence_gradients_in_context."""
    prep_key: tuple
    model: str
    is_fused: bool
    dropout_val: object
    raw_env: tuple
    model_state_sig: tuple
    params_snapshot: object
    param_tree_sig: object
    param_gen: int
    param_dchecks: object
    shape_signature: tuple
    cached_backend: object
    cached_subbatch: object
    cached_tri_override: object
    grad_compile_key: tuple
    grad_exec_key: tuple
    exec_fence_key: tuple
    grad_token: tuple | None
    cached_grad_entry: object
    grad_record: object
    executable: Callable
    method_refs: tuple
    helper_refs: tuple
    state_specs: tuple
    loss_specs: tuple
    weights_dict: dict
    state_templates: dict
    reference_templates: dict
    frozen_interfaces: dict
    optional_tail_args: tuple
    seq_specs: tuple
    dyn_seq_canon_names: tuple
    pure_seq_canon_names: tuple
    seq_pad_caches: dict
    key_sig: tuple
    dyn_scalar_sigs: tuple
    fused_update_fn: Callable | None
    fused_chains: tuple
    fused_mask_refs: tuple
    opt_state_sig: tuple | None
    static_embed_l2_checks: tuple
    static_embed_runner_checks: tuple
    loss_partial_checks: tuple
    output_specs: tuple
    grad_output_specs: tuple
    scalar_cache: tuple
    strong_refs: tuple


def _is_immutable_loss_arg(value, _seen: set[int] | None = None) -> bool:
    if value is None or type(value) in (bool, int, float, str, bytes):
        return True
    if type(value) is tuple:
        if _seen is None:
            _seen = set()
        oid = id(value)
        if oid in _seen:
            return True
        _seen.add(oid)
        try:
            return all(_is_immutable_loss_arg(item, _seen) for item in value)
        finally:
            _seen.discard(oid)
    if type(value) is frozenset:
        return all(_is_immutable_loss_arg(item, _seen) for item in value)
    return False


def _snapshot_and_clone_loss_partials(fn):
    """Single-pass snapshot + fresh unshared clone of nested functools.partial chains."""
    nodes = []
    checks = []
    orig_kw_ids: set[int] = set()
    cur = fn
    seen: set[int] = set()
    while isinstance(cur, functools.partial):
        oid = id(cur)
        if oid in seen:
            return None
        seen.add(oid)
        func = cur.func
        args = cur.args
        kw = cur.keywords
        if not _is_immutable_loss_arg(args):
            return None
        if kw is not None:
            if type(kw) is not dict:
                return None
            orig_kw_ids.add(id(kw))
            kw_copy = dict(kw)
            items = []
            for k, v in kw_copy.items():
                if type(k) is not str or not _is_immutable_loss_arg(v):
                    return None
                items.append((k, type(v), v))
            checks.append((cur, func, args, kw, len(kw_copy), tuple(items)))
            nodes.append((args, kw_copy))
        else:
            checks.append((cur, func, args, None, 0, ()))
            nodes.append((args, None))
        cur = func
    cloned = cur
    for args, kw_copy in reversed(nodes):
        cloned = functools.partial(cloned, *args, **({} if kw_copy is None else kw_copy))
    return tuple(checks), cloned, orig_kw_ids


def _rename_frozen_partial_uncached(frozen_fn, state_names: dict[str, str]):
    from bindcraft.loss import STATE_LOSS_PARAMETERS, _renamed_states
    if not isinstance(frozen_fn, functools.partial):
        return frozen_fn
    inner = _rename_frozen_partial_uncached(frozen_fn.func, state_names)
    kw = frozen_fn.keywords
    new_kw = (
        {k: (_renamed_states(v, state_names) if k in STATE_LOSS_PARAMETERS else v) for k, v in kw.items()}
        if kw is not None
        else {}
    )
    return functools.partial(inner, *frozen_fn.args, **new_kw)


def _private_renamed_partial(cache: OrderedDict, frozen_fn, state_names: dict[str, str]):
    from bindcraft.loss import STATE_LOSS_PARAMETERS, _renamed_states
    if not isinstance(frozen_fn, functools.partial):
        return frozen_fn
    def _key(fn):
        if not isinstance(fn, functools.partial):
            return fn
        kw = fn.keywords
        items = (
            tuple(sorted(
                (k, _deterministic_loss_value_key(_renamed_states(v, state_names) if k in STATE_LOSS_PARAMETERS else v))
                for k, v in kw.items()
            ))
            if kw is not None
            else ()
        )
        return ('partial', _key(fn.func), _deterministic_loss_value_key(fn.args), items)
    ck = _key(frozen_fn)
    hit = _lru_cache_get(cache, ck)
    if hit is not None:
        return hit
    built = _rename_frozen_partial_uncached(frozen_fn, state_names)
    _lru_cache_set(cache, ck, built, max_size=64)
    return built




def _loss_partial_checks_match(checks) -> bool:
    if not checks:
        return True
    missing = _DICT_MISSING
    for p_obj, exp_func, exp_args, kw, n_items, items in checks:
        if p_obj.func is not exp_func or p_obj.args is not exp_args or p_obj.keywords is not kw:
            return False
        if kw is None:
            continue
        if len(kw) != n_items:
            return False
        for k, vt, ev in items:
            cur = kw.get(k, missing)
            if type(cur) is not vt:
                return False
            if cur is ev:
                continue
            if vt in (bool, int, float, str, bytes):
                if cur == ev or (vt is float and math.isnan(cur) and math.isnan(ev)):
                    continue
            return False
    return True


def _clone_loss_partials(fn):
    if isinstance(fn, functools.partial):
        return functools.partial(
            _clone_loss_partials(fn.func),
            *fn.args,
            **({} if fn.keywords is None else dict(fn.keywords)),
        )
    return fn


def _snapshot_dict_checks(root):
    obj_checks = []
    wr_checks = []
    len_checks = []
    stack = [root]
    seen = set()
    wref = weakref.ref
    while stack:
        node = stack.pop()
        if type(node) is not dict:
            return None
        nid = id(node)
        if nid in seen:
            return None
        seen.add(nid)
        len_checks.append((node, len(node)))
        for k, v in node.items():
            if type(v) is dict:
                obj_checks.append((node, k, v))
                stack.append(v)
            elif isinstance(v, (np.ndarray, jax.Array)):
                try:
                    wr_checks.append((node, k, wref(v)))
                except TypeError:
                    obj_checks.append((node, k, v))
            else:
                return None
    return (tuple(len_checks), tuple(obj_checks), tuple(wr_checks))


def _dict_checks_match(d_checks) -> bool:
    if d_checks is None:
        return False
    len_checks, obj_checks, wr_checks = d_checks
    for d, n in len_checks:
        if len(d) != n:
            return False
    missing = _DICT_MISSING
    for d, k, exp in obj_checks:
        if d.get(k, missing) is not exp:
            return False
    for d, k, exp_wr in wr_checks:
        cur = d.get(k, missing)
        if cur is missing:
            return False
        ev = exp_wr()
        if ev is None or cur is not ev:
            return False
    return True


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
    if metal_engine.is_metal_backend():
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
VALID_CUDA_AF2_LENGTH_BUCKETS: tuple[int, ...] = (0, 1, 8, 16, 32)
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
    raw = kernel_env('TC2_METAL_LENGTH_BUCKET_SIZE', '').strip().lower()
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

TPU_PREPARED_DISPATCH_ENV = 'BC2_TPU_PREPARED_DISPATCH'
TPU_STATIC_EMBED_CACHE_ENV = 'BC2_TPU_STATIC_EMBED_CACHE'
STATIC_EMBED_CACHE_ENV = 'TC2_STATIC_EMBED_CACHE'
_STATIC_EMBED_CACHE_MAX_ENTRIES = 16
_STATIC_EMBED_CACHE_MAX_BYTES = 1536 * 1024 * 1024
_STATIC_EMBED_CACHE_MAX_ENTRIES_TPU = 8
_STATIC_EMBED_CACHE_MAX_BYTES_TPU = 512 * 1024 * 1024
_STATIC_EMBED_CACHE_MAX_ENTRIES_SMALL = 4
_STATIC_EMBED_CACHE_MAX_BYTES_SMALL = 256 * 1024 * 1024
_STATIC_EMBED_JIT_CACHE_MAX_SIZE = 8
_PREPARED_GRAD_DISPATCH_MAX_ENTRIES = 8


def _prepared_dispatch_enabled() -> bool:
    """Return True when prepared host dispatch (still via ordinary jax.jit) is enabled (default ON)."""
    return os.environ.get(TPU_PREPARED_DISPATCH_ENV, '1').strip().lower() not in _FALSE_ENV_VALUES


def static_embed_cache_enabled() -> bool:
    """Return True when pure-JAX static embedding caching is enabled.

    Defaults to opt-in ``"0"`` on TPU (live v6e-1 pdl1_fixed ablation measured
    +1.40 s/traj HBM traffic overhead; enable via ``BC2_TPU_STATIC_EMBED_CACHE=1``),
    while keeping non-TPU/CUDA default ON.
    """
    if _default_backend_is_tpu_fail_closed():
        raw_tpu = _engine.kernel_env(TPU_STATIC_EMBED_CACHE_ENV, '').strip().lower()
        return raw_tpu in _TC2_TRUE_VALUES
    raw_tpu = _engine.kernel_env(TPU_STATIC_EMBED_CACHE_ENV, '').strip().lower()
    if raw_tpu and jax.default_backend() == 'cpu' and not metal_engine.is_metal_backend():
        return raw_tpu not in _FALSE_ENV_VALUES
    return kernel_env(STATIC_EMBED_CACHE_ENV, '1').strip().lower() not in _FALSE_ENV_VALUES


def _static_embed_cache_limits() -> tuple[int, int]:
    """Return (max_entries, max_bytes) bounded for v5e 16 GiB HBM safety."""
    if _default_backend_is_tpu_fail_closed():
        try:
            hbm_gib = float(tpu.effective_tpu_hbm_gib())
        except Exception:
            hbm_gib = 16.0
        if hbm_gib <= 20.0:
            return _STATIC_EMBED_CACHE_MAX_ENTRIES_SMALL, _STATIC_EMBED_CACHE_MAX_BYTES_SMALL
        return _STATIC_EMBED_CACHE_MAX_ENTRIES_TPU, _STATIC_EMBED_CACHE_MAX_BYTES_TPU
    return _STATIC_EMBED_CACHE_MAX_ENTRIES, _STATIC_EMBED_CACHE_MAX_BYTES


def _hash_array_bytes(hasher, tag: str, arr) -> None:
    if not isinstance(arr, (np.ndarray, np.generic)) and not _is_concrete_array(arr):
        raise TypeError(f'cannot hash tracer or non-fully-addressable array for {tag!r}: {type(arr).__name__}')
    np_arr = np.ascontiguousarray(np.asarray(arr))
    hasher.update(f'{tag}:{np_arr.dtype.str}:{np_arr.shape}|'.encode('utf-8'))
    hasher.update(np_arr.tobytes())


def _static_embed_bundle_bytes(bundle: Mapping[str, Array]) -> int:
    return sum(int(getattr(arr, 'nbytes', 0) or 0) for arr in bundle.values())


def _estimate_static_embed_bytes(
    evo_cfg,
    gc,
    *,
    padded_len: int,
    num_tmpl: int,
    include_opm_inv_norm: bool,
) -> int:
    """Estimate static embedding output bytes from shapes & dtypes before allocation."""
    elem_bytes = 2 if bool(gc.bfloat16) else 4
    est = 0
    if int(evo_cfg.max_relative_idx):
        est += padded_len * padded_len * int(evo_cfg.pair_channel) * elem_bytes
    if bool(evo_cfg.template.enabled):
        est += num_tmpl * padded_len * padded_len * int(evo_cfg.template.num_channels) * elem_bytes
        est += num_tmpl * padded_len * int(evo_cfg.msa_channel) * elem_bytes
        est += num_tmpl * padded_len * elem_bytes
    if include_opm_inv_norm:
        est += padded_len * padded_len * elem_bytes
    return est


def _snapshot_static_embed_params(
    params: Mapping,
    param_prefix: str = 'alphafold/alphafold_iteration/evoformer',
) -> tuple[dict[str, dict], tuple[tuple[str, str, object], ...], frozenset[str], tuple[object, ...]]:
    """Snapshot the 11 static embedding scope leaf mappings once from ``params``."""
    if not isinstance(params, Mapping):
        return {}, (), frozenset(), ()
    prefix = f'{param_prefix}/' if param_prefix else ''
    static_params: dict[str, dict] = {}
    refs: list[tuple[str, str, object]] = []
    absent: list[str] = []
    for suffix in af_modules_multimer.STATIC_EMBED_PARAM_SUFFIXES:
        full_key = f'{prefix}{suffix}'
        sub = params.get(full_key)
        if isinstance(sub, Mapping):
            raw_copy = dict(sub)
            snap_sub = {pname: raw_copy[pname] for pname in sorted(raw_copy)}
            static_params[f'evoformer/{suffix}'] = snap_sub
            for pname, leaf in snap_sub.items():
                refs.append((full_key, pname, leaf))
        else:
            absent.append(full_key)
    param_refs = tuple(refs)
    param_leaves = tuple(leaf for _, _, leaf in param_refs)
    return static_params, param_refs, frozenset(absent), param_leaves


def _static_embed_params_match(
    params_root: object,
    param_refs: tuple[tuple[str, str, object], ...],
    absent_scopes: frozenset[str],
) -> bool:
    """Walk the current ``params_root`` tree to confirm no leaf/scope replacement, deletion, or addition."""
    if not isinstance(params_root, Mapping):
        return False
    for absent_scope in absent_scopes:
        if absent_scope in params_root:
            return False
    for scope, pname, ref_leaf in param_refs:
        sub = params_root.get(scope)
        if not isinstance(sub, Mapping) or sub.get(pname) is not ref_leaf:
            return False
    return True


def _tpu_opm_mosaic_eligible(evo_cfg, gc) -> bool:
    """Return True when the TPU Mosaic OPM epilogue can consume ``static_opm_inv_norm``."""
    if not bool(gc.bfloat16):
        return False
    policy = tpu.mosaic_policy(gc)
    if policy is None or not policy.opm_mosaic:
        return False
    return int(evo_cfg.evoformer.outer_product_mean.num_outer_channel) == 32 and int(evo_cfg.pair_channel) == 128


def _estimate_monomer_static_embed_bytes(
    evo_cfg,
    gc,
    *,
    padded_len: int,
    num_tmpl: int,
) -> int:
    """Estimate AF2-Monomer static embedding output bytes before allocation."""
    elem_bytes = 2 if bool(gc.bfloat16) else 4
    est = 0
    if int(evo_cfg.max_relative_feature):
        est += padded_len * padded_len * int(evo_cfg.pair_channel) * elem_bytes
    if bool(evo_cfg.template.enabled):
        est += padded_len * padded_len * int(evo_cfg.pair_channel) * elem_bytes
        if bool(evo_cfg.template.embed_torsion_angles):
            est += num_tmpl * padded_len * int(evo_cfg.msa_channel) * elem_bytes
            est += num_tmpl * padded_len * elem_bytes
    return est


def _snapshot_monomer_static_embed_params(
    params: Mapping,
    param_prefix: str = 'alphafold/alphafold_iteration/evoformer',
) -> tuple[dict[str, dict], tuple[tuple[str, str, object], ...], frozenset[str], tuple[object, ...]]:
    """Snapshot AF2-Monomer static embedding scope leaf mappings once from ``params``."""
    if not isinstance(params, Mapping):
        return {}, (), frozenset(), ()
    prefix = f'{param_prefix}/' if param_prefix else ''
    exact_keys = tuple(f'{prefix}{s}' for s in af_modules.MONOMER_STATIC_EMBED_EXACT_SUFFIXES)
    if af_modules.static_monomer_relpos_enabled():
        exact_keys += (f'{prefix}pair_activiations',)
    scope_prefixes = tuple(f'{prefix}{p}' for p in af_modules.MONOMER_STATIC_EMBED_PREFIXES)
    matched_keys = sorted(
        k for k in params
        if k in exact_keys or any(k == p or k.startswith(f'{p}/') for p in scope_prefixes)
    )
    matched_set = set(matched_keys)
    static_params: dict[str, dict] = {}
    refs: list[tuple[str, str, object]] = []
    absent: list[str] = [k for k in exact_keys if k not in matched_set]
    for p in scope_prefixes:
        if not any(k == p or k.startswith(f'{p}/') for k in matched_keys):
            absent.append(p)
    for full_key in matched_keys:
        sub = params.get(full_key)
        if isinstance(sub, Mapping):
            rel = full_key[len(prefix):] if prefix else full_key
            raw_copy = dict(sub)
            snap_sub = {pname: raw_copy[pname] for pname in sorted(raw_copy)}
            static_params[f'evoformer/{rel}'] = snap_sub
            for pname, leaf in snap_sub.items():
                refs.append((full_key, pname, leaf))
        else:
            absent.append(full_key)
    param_refs = tuple(refs)
    param_leaves = tuple(leaf for _, _, leaf in param_refs)
    return static_params, param_refs, frozenset(absent), param_leaves


_METAL_TEMPLATE_ENV_KEYS: tuple[str, ...] = (
    'TC2_METAL_MONOMER_TEMPLATE_HOIST',
    'TC2_METAL_FLASH',
    'BC2_METAL_FLASH_ATTN',
    'TC2_METAL_QKVG',
    'BC2_METAL_FLASH_QKVG',
    'TC2_METAL_FLASH_D16',
    'TC2_METAL_SIMDGROUP_FLASH',
    'TC2_METAL_PG4',
    'BC2_METAL_TRI_MUL_PG4',
    'BC2_METAL_TRI_MUL',
    'TC2_METAL_TRIMUL_V2',
    'TC2_METAL_TRIMUL_FUSED_LN',
    'TC2_METAL_TRIMUL_OUT_POST',
    'TC2_METAL_TRIATTN_OUT_POST',
    'TC2_METAL_LN',
    'BC2_METAL_HAIKU_LN',
    'TC2_METAL_PAIR_TRANS_NAX',
    'TC2_METAL_EVO_POST_OP',
    'TC2_METAL_DROP_RES_LN',
    'TC2_METAL_PT_ADDRES',
    'BC2_FAST_KERNELS',
)


def _monomer_static_embed_live_flags(
    evo_cfg,
    gc,
    *,
    target_flexibility: float,
    cyclic_offset_mode: str,
    padded_len: int,
    chain_lengths: tuple[int, ...],
    dev_tag: str,
    cuda_env_id: tuple,
) -> tuple[bool, tuple]:
    tmpl = evo_cfg.template
    tmpl_enabled = bool(tmpl.enabled)
    static_flags = (
        'monomer',
        cuda_env_id,
        bool(gc.bfloat16),
        bool(gc.bfloat16_output),
        bool(gc.zero_init),
        gc.get('subbatch_size', None),
        bool(gc.get('fast_kernels', True)),
        bool(accel.fast_kernels_enabled()),
        str(gc.get('attention_backend', '')),
        bool(gc.get('use_cueq', False)),
        int(evo_cfg.max_relative_feature),
        int(evo_cfg.pair_channel),
        int(evo_cfg.msa_channel),
        tmpl_enabled,
        tmpl.subbatch_size if tmpl_enabled else None,
        bool(tmpl.embed_torsion_angles) if tmpl_enabled else False,
        bool(tmpl.backprop_dgram) if tmpl_enabled else False,
        float(tmpl.backprop_dgram_temp).hex() if tmpl_enabled else '',
        tuple(sorted(tmpl.dgram_features.items())) if tmpl_enabled else (),
        bool(tmpl.use_template_unit_vector) if tmpl_enabled else False,
        bool(tmpl.attention.gating) if tmpl_enabled else False,
        int(tmpl.template_pair_stack.num_block) if tmpl_enabled else 0,
        float(target_flexibility).hex(),
        str(cyclic_offset_mode),
        int(padded_len),
        tuple(chain_lengths),
        dev_tag,
        _jax_compile_context_key(),
    )
    return False, static_flags


def _static_embed_live_flags(
    evo_cfg,
    gc,
    *,
    target_flexibility: float,
    cyclic_offset_mode: str,
    padded_len: int,
    chain_lengths: tuple[int, ...],
    dev_tag: str,
) -> tuple[bool, bool, tuple]:
    fast_active = bool(gc.get('fast_kernels', True)) and accel.fast_kernels_enabled()
    cuda_opm_fast = fast_active and bool(accel.opm_fast_enabled())
    tpu_opm_mosaic = fast_active and (not cuda_opm_fast) and _tpu_opm_mosaic_eligible(evo_cfg, gc)
    include_opm_inv_norm = cuda_opm_fast or tpu_opm_mosaic
    static_flags = (
        bool(gc.bfloat16),
        bool(gc.bfloat16_output),
        bool(af_utils.bf16_pair_output_env_enabled()),
        bool(cuda_opm_fast),
        bool(tpu_opm_mosaic),
        int(evo_cfg.max_relative_idx),
        int(evo_cfg.max_relative_chain),
        bool(evo_cfg.use_chain_relative),
        bool(evo_cfg.template.enabled),
        int(evo_cfg.pair_channel),
        int(evo_cfg.msa_channel),
        int(evo_cfg.template.num_channels),
        tuple(sorted(evo_cfg.template.dgram_features.items())) if evo_cfg.template.enabled else (),
        float(target_flexibility).hex(),
        str(cyclic_offset_mode),
        int(padded_len),
        tuple(chain_lengths),
        dev_tag,
        _jax_compile_context_key(),
    )
    return include_opm_inv_norm, cuda_opm_fast, static_flags


def _scalar_cache_key_val(value):
    if isinstance(value, float):
        if math.isnan(value):
            return ('nan',)
        if math.isinf(value):
            return ('+inf' if value > 0 else '-inf',)
        return ('float', value.hex())
    return value


def _snapshot_loss_partial_checks(fn) -> tuple[bool, tuple]:
    """Verify loss callables (including nested functools.partial) remain immutable."""
    checks: list[tuple] = []
    cur = fn
    seen: set[int] = set()
    while isinstance(cur, functools.partial):
        if id(cur) in seen:
            return False, ()
        seen.add(id(cur))
        if not _is_immutable_loss_arg(cur.args):
            return False, ()
        kw_items = tuple(sorted(cur.keywords.items()))
        if not all(_is_immutable_loss_arg(v) for _, v in kw_items):
            return False, ()
        checks.append((cur, cur.func, cur.args, kw_items))
        cur = cur.func
    return True, tuple(checks)


def _tpu_loss_partial_checks_match(checks: tuple) -> bool:
    for partial_obj, exp_func, exp_args, exp_kw_items in checks:
        if partial_obj.func is not exp_func:
            return False
        if partial_obj.args != exp_args:
            return False
        if tuple(sorted(partial_obj.keywords.items())) != exp_kw_items:
            return False
    return True


def _static_pack_cache_enabled() -> bool:
    return os.environ.get('BC2_STATIC_PACK_CACHE', '1').strip().lower() not in _FALSE_ENV_VALUES

def _is_concrete_array(arr) -> bool:
    return (
        isinstance(arr, jax.Array)
        and not isinstance(arr, jax.core.Tracer)
        and bool(getattr(arr, 'is_fully_addressable', True))
    )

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
    """Return opt-in AF2-only bucket override from BC2_CUDA_AF2_LENGTH_BUCKET ({1, 8, 16, 32}), or None."""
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
    if value not in (1, 8, 16, 32):
        warnings.warn(
            f'Invalid {AF2_LENGTH_BUCKET_ENV}={value}; expected one of {VALID_CUDA_AF2_LENGTH_BUCKETS}. '
            'Falling back to 0 (inherit length_bucket_size).',
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    return value

def blackwell_effective_length_bucket(real_len: int | None, base_bucket: int = 16) -> int:
    """Return 1 on Blackwell for RowSpan64-aligned lengths <= 208, else base_bucket."""
    if real_len is not None and 0 < real_len <= 208 and ((real_len & 15) == 0 or (real_len & 127) <= 80):
        return 1
    return base_bucket

def hopper_effective_length_bucket(real_len: int | None, base_bucket: int = 8) -> int:
    """Return 1 on Hopper (sm_90) for short complexes (0 < L <= 256), else base_bucket."""
    if real_len is not None and 0 < int(real_len) <= 256:
        if cuda_engine.cuda_compute_capability() == (9, 0):
            return 1
    return base_bucket

def campaign_length_bucket(settings: dict) -> int:
    explicit = settings.get('length_bucket_size')
    if explicit:
        return int(explicit)
    if metal_engine.is_metal_backend():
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
        cc = cuda_engine.cuda_compute_capability()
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

def alphafold_input_features(sequence: Array, sequence_profile: Array, atoms: Array, atom_mask: Array, residue_index: Array, asym_id: Array, seq_mask: Array, flags: Array, dropout: Array, cyclic_offset_mode: str='direction', entity_id: Array | None=None, target_flexibility: float=0.0, large_complex_initialization: bool=False, tri_attn_kv_perm: Array | None=None, static_embeds: dict[str, Array] | None=None) -> dict[str, Array]:
    length = sequence.shape[0]
    aatype = sequence.argmax(-1).astype(jnp.int32)
    mask = seq_mask[:, None]
    entity_id = asym_id if entity_id is None else entity_id
    msa_feat = jnp.zeros((1, length, 49)).at[:, :, 0:20].set(sequence[None]).at[:, :, 25:45].set(sequence_profile[None])
    return {'aatype': aatype, 'residue_index': residue_index, 'offset': cyclic_sequence_offsets(residue_index, asym_id, flags, seq_mask, cyclic_offset_mode), 'asym_id': asym_id, 'entity_id': entity_id, 'sym_id': asym_id, 'seq_mask': seq_mask, 'msa_mask': jnp.ones((1, length)) * seq_mask[None], 'target_feat': sequence, 'msa_feat': msa_feat, 'extra_msa': jnp.zeros((1, length), dtype=jnp.int32), 'extra_msa_mask': jnp.zeros((1, length), dtype=jnp.float32), 'extra_has_deletion': jnp.zeros((1, length), dtype=jnp.float32), 'extra_deletion_value': jnp.zeros((1, length)), 'all_atom_positions': atoms.astype(jnp.float32), 'all_atom_mask': atom_mask.astype(jnp.float32), 'atom14_atom_exists': jnp.where(mask, jnp.asarray(residue_constants.restype_atom14_mask)[aatype], 0), 'atom37_atom_exists': jnp.where(mask, jnp.asarray(residue_constants.restype_atom37_mask)[aatype], 0), 'residx_atom14_to_atom37': jnp.where(mask, jnp.asarray(residue_constants.restype_atom14_to_atom37)[aatype], 0), 'residx_atom37_to_atom14': jnp.where(mask, jnp.asarray(residue_constants.restype_atom37_to_atom14)[aatype], 0), 'use_dropout': dropout, 'prev': {'prev_msa_first_row': jnp.zeros((length, 256)), 'prev_pair': jnp.zeros((length, length, 128)), 'prev_pos': jnp.zeros((length, 37, 3))}, **({'initial_atom_pos': atoms.astype(jnp.float32)} if large_complex_initialization else {}), **({'tri_attn_kv_perm': tri_attn_kv_perm} if tri_attn_kv_perm is not None else {}), **({'_tc2_static_embeds': static_embeds} if static_embeds is not None else {}), **target_template_features(aatype, atoms, atom_mask, flags, residue_index, target_flexibility)}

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
    if metal_engine.is_metal_backend():
        return float(metal_engine.memory_budget_bytes() or 0.0)
    self_held_bytes = 0.0
    try:
        stats = jax.devices()[0].memory_stats() or {}
        bytes_limit = stats.get('bytes_limit')
        if bytes_limit and int(bytes_limit) > 0:
            return float(bytes_limit)
        self_held_bytes = float(max(
            int(stats.get('bytes_in_use') or 0),
            int(stats.get('pool_bytes') or 0),
            _gpu_memory.cuda_default_mempool_reserved_bytes(),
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
    return _engine.kernel_env('BC2_TPU_REMAT_POLICY', default).strip().lower() or default


_TPU_REMAT_LADDER: tuple[str, ...] = (
    'none',
    'layer_stride2',
    'save_pallas',
    'save_pallas_stride2',
    'block',
)

_TPU_REMAT_STANDALONE_LADDER: tuple[str, ...] = (
    'none',
    'save_pallas',
    'block',
)

_TPU_KERNEL_ENV_KEYS: tuple[str, ...] = (
    'BC2_FAST_KERNELS',
    'BC2_TPU_TRI_ATTN_IMPL',
    'BC2_TPU_TRI_ATTN_CORE_V2',
    'BC2_TPU_TRIATTN_CORE',
    'BC2_TPU_TRI_ATTN_SMALL_THRESHOLD',
    'BC2_TPU_TRI_ATTN_BLOCK_SIZE',
    'BC2_TPU_TRI_ATTN_BCHUNK_BLOCK_B',
    'BC2_TPU_TRI_ATTN_LHS_ORIENT',
    'BC2_TPU_TRI_ATTN_BWD_B_F32_CACHE',
    'BC2_TPU_TRI_ATTN_BLOCK_B',
    'BC2_TPU_TRI_ATTN_FWD_BLOCK_B',
    'BC2_TPU_TRI_ATTN_BWD_BLOCK_B',
    'BC2_TPU_V5P_PER_HEAD_MIN_SEQ',
    'BC2_TPU_V5P_PREV_LN_BARRIER',
    'BC2_TPU_LN_IMPL',
    'BC2_TPU_LN_FAST_VARIANCE',
    'BC2_TPU_LN_TILE_MODE',
    'BC2_TPU_LN_ALLOW_C64',
    'BC2_TPU_REMAT_POLICY',
    'BC2_TPU_REMAT_W3_TIERS',
    'BC2_TPU_TRIMUL_RESIDENT_N192',
    'BC2_TPU_TRIMUL_RESIDENT_SAVE_MODE',
    'BC2_TPU_TRIATTN_FUSED_V2',
    'BC2_TPU_TRIATTN_FUSED_V2_MIN_N',
    'BC2_TPU_TRIATTN_FUSED_V2_C64',
    'BC2_TPU_TRIMUL_MOSAIC_C64',
    'BC2_TPU_LN_PROJ_BIAS_PASSTHROUGH',
    'BC2_TPU_TRIATTN_RESIDENT_N192',
    'BC2_TPU_TRIATTN_RESIDENT_SAVE_P',
    'BC2_TPU_MSA_ROW_BIAS_PALLAS',
    'BC2_TPU_LN_PROJ_BIAS',
    'BC2_TPU_VAL_TEMPLATE_OPT',
    'BC2_TPU_VAL_COMPLEX_VMAP_B',
    'BC2_TPU_TRI_ATTN_FWD_B_CACHE',
    'BC2_TPU_REMAT_PREVENT_CSE',
    'BC2_TPU_REMAT_AUX_STACKS',
    'BC2_TPU_V6E_SAVE_PALLAS_MAX_LEN',
    'BC2_TPU_TRIMUL_MOSAIC',
    'BC2_TPU_TRIMUL_MOSAIC_VARIANT',
    'BC2_TPU_PAIR_TRANSITION_MOSAIC',
    'BC2_TPU_OPM_MOSAIC',
    'BC2_TPU_PAIR_BOUNDARY_MOSAIC',
    'BC2_TPU_FAST_IPA',
    'BC2_TPU_V5E_SAVE_PALLAS_MAX_LEN',
    'BC2_TPU_V5E_SAVE_PALLAS_STRIDE2_MAX_LEN',
    'BC2_TPU_MSACOL2_OPT',
    'BC2_TPU_REC0_BB_ONLY',
    'BC2_TPU_BF16_WEIGHTS',
    'BC2_BF16_WEIGHT_RESIDENCY',
    'BC2_TPU_FUSED_QKVG',
    'BC2_TPU_TRIMUL_MODE',
    'BC2_TPU_TRIMUL_CHANNEL_FIRST',
    'BC2_TPU_FLAT_PAIR_TRANS',
    'BC2_TPU_STOP_GRAD_PARAMS',
    'BC2_TPU_DESIGN_TEMPLATE_HOIST',
    'BC2_TPU_STATIC_EMBED_CACHE',
    'BC2_TPU_DISK_QUAL_CACHE',
    'BC2_TPU_QUAL_CACHE_DIR',
)




def _active_design_policy(default=None):
    """Capture the runner's policy before JIT traces outside the runner's context."""
    active = tpu.active_tpu_runtime_policy()
    return active if getattr(active, 'design_batch_size', 1) > 1 else default


def _tpu_kernel_env_identity() -> tuple:
    """Live snapshot of trace- and cache-relevant TPU kernel, remat, and dispatch env flags."""
    values = []
    for key in _TPU_KERNEL_ENV_KEYS:
        value = _engine.kernel_env(key, '').strip()
        if key != 'BC2_TPU_QUAL_CACHE_DIR':
            value = value.lower()
        values.append(value or None)
    batched = _active_design_policy()
    if batched is not None:
        values.append(('tpu_design_batch', batched.design_batch_size, batched.tpu_trimul_resident_save_mode, batched.role))
    return tuple(values)


def _tpu_remat_fallback_ladder(
    initial_policy: str | None = None,
    *,
    global_config=None,
    seq_len: int | None = None,
    stack_kind: str = 'evoformer',
    w3_tiers_enabled: bool | None = None,
    effective_hbm_gib: float | None = None,
) -> tuple[str, ...]:
    """Degrade through the engine's calibrated tiers when available."""
    if tpu.backend is not None:
        return tuple(tpu.tpu_remat_fallback_ladder(
            initial_policy, global_config=global_config, seq_len=seq_len, stack_kind=stack_kind,
            w3_tiers_enabled=w3_tiers_enabled, effective_hbm_gib=effective_hbm_gib,
        ))
    pol = (
        str(initial_policy).strip().lower()
        if initial_policy is not None
        else _tpu_remat_policy()
    ) or 'block'
    if pol == 'auto':
        try:
            pol = af_modules._resolve_tpu_remat_policy(global_config, seq_len=seq_len)
        except Exception:
            pol = 'block'
    if pol in _TPU_REMAT_STANDALONE_LADDER:
        return _TPU_REMAT_STANDALONE_LADDER[_TPU_REMAT_STANDALONE_LADDER.index(pol):]
    if pol in _TPU_REMAT_LADDER:
        idx = _TPU_REMAT_LADDER.index(pol)
        tail = tuple(t for t in _TPU_REMAT_LADDER[idx + 1:] if t in _TPU_REMAT_STANDALONE_LADDER)
        return tail or ('block',)
    return ('block',)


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
    *,
    tpu_remat_policy: str | None = None,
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
    if tpu_remat_policy is not None:
        payload['tpu_remat_policy'] = tpu_remat_policy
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
    return _tpu_kernel_env_identity() + (_tpu_remat_policy(),)


def _resolve_tpu_runtime_policy(fast_kernels=True, attention_backend='auto', *, role='grad'):
    if tpu.backend is None:
        return None, _snapshot_tpu_kernel_config()
    policy = tpu.backend.resolve_policy(
        fast_kernels=fast_kernels, attention_backend=attention_backend, role=role)
    return policy, policy.compiler_key_tuple() + (_tpu_remat_policy(fast_kernels),) + _tpu_kernel_env_identity()


def _tpu_runtime_policy_context(policy):
    return tpu.tpu_runtime_policy_context(policy) if policy is not None else nullcontext()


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
    tpu_remat_policy: str | None = None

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
                tpu_remat_policy=self.tpu_remat_policy,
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
            'tpu_remat_policy': self.tpu_remat_policy,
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
    if not on_tpu:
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
    )


def executable_fits(executable, *, resident_arg_bytes: float | None = None) -> bool:
    decision = evaluate_executable_admission(executable, resident_arg_bytes=resident_arg_bytes)
    if decision.status == 'admitted':
        return True
    if decision.status == 'unknown':
        on_tpu = _default_backend_is_tpu_fail_closed()
        if on_tpu:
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

def metal_unchunked_max_len(fast_kernels: bool=True, *, is_inference: bool=False, ceiling_gib: float | None=None) -> int:
    """Return the engine ceiling, conservatively chunking when unavailable."""
    if metal_engine.backend is None:
        return SUBBATCH_RESIDUE_THRESHOLD
    return metal_engine.kernels.metal_unchunked_max_len(
        fast_kernels=fast_kernels,
        is_inference=is_inference,
        ceiling_gib=ceiling_gib,
    )

def _maybe_clear_metal_cache() -> None:
    if metal_engine.is_metal_backend():
        metal_engine.maybe_clear_metal_cache(force=True)

def resolve_subbatch_size(residue_count: int, subbatch_size: int | None | str='auto', *, fast_kernels: bool=True, attention_backend: str | None=None, is_inference: bool=False) -> int | None:
    if subbatch_size != 'auto':
        return subbatch_size
    if residue_count <= SUBBATCH_RESIDUE_THRESHOLD:
        return None
    if metal_engine.is_metal_backend():
        if attention_backend == 'stock':
            return LARGE_COMPLEX_SUBBATCH_SIZE
        max_unchunked = metal_unchunked_max_len(fast_kernels=fast_kernels, is_inference=is_inference)
        return LARGE_COMPLEX_SUBBATCH_SIZE if residue_count > max_unchunked else None
    if fast_kernels and attention_backend not in (ATTENTION_FALLBACK_BACKEND, 'stock', 'xla'):
        if tpu.is_tpu_backend() and attention_backend == 'pallas':
            if tpu.tpu_tri_attn_available(require_all=False):
                max_unchunked = tpu.recommended_tpu_unchunked_max_len(is_inference=is_inference, flash_attn=True)
                return LARGE_COMPLEX_SUBBATCH_SIZE if residue_count > max_unchunked else None
        if cuda_engine.is_cuda_backend() and cuda_fallback.cueq_tri_attn_available():
            max_unchunked = cuda_fallback.recommended_cuda_unchunked_max_len(is_inference=is_inference)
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


def _prepared_fused_key(fused_update: _FusedUpdate | None):
    """Return static cache key & dynamic leaf signatures for _FusedUpdate, or None if uncacheable."""
    try:
        if (
            fused_update is None
            or type(fused_update) is not _FusedUpdate
            or type(fused_update.masks) is not dict
            or type(fused_update.chains) is not tuple
            or not callable(fused_update.update)
        ):
            return None
        for item in fused_update.chains:
            if type(item) is not tuple or len(item) != 2 or type(item[0]) is not str or type(item[1]) is not str:
                return None
        mask_keys = tuple(fused_update.masks.keys())
        mask_sigs = []
        for k in mask_keys:
            if type(k) is not str:
                return None
            v = fused_update.masks[k]
            if not _is_concrete_array(v):
                return None
            mask_sigs.append(AlphaFoldDesignModel._prepared_array_sig(v))
        state_leaves, state_treedef = jax.tree_util.tree_flatten(fused_update.state)
        state_leaf_sigs = []
        for leaf in state_leaves:
            if _is_concrete_array(leaf):
                state_leaf_sigs.append(('arr', AlphaFoldDesignModel._prepared_array_sig(leaf)))
            elif leaf is None or type(leaf) in (bool, int, str, bytes):
                state_leaf_sigs.append(('scalar', type(leaf), leaf))
            elif type(leaf) is float:
                if math.isnan(leaf):
                    state_leaf_sigs.append(('scalar', float, 'nan'))
                else:
                    state_leaf_sigs.append(('scalar', float, leaf, math.copysign(1.0, leaf)))
            else:
                return None
        mask_sigs_t = tuple(mask_sigs)
        state_leaf_sigs_t = tuple(state_leaf_sigs)
        fused_key = (
            id(fused_update.update),
            fused_update.chains,
            mask_keys,
            mask_sigs_t,
            state_treedef,
            state_leaf_sigs_t,
        )
        hash(fused_key)
        return fused_key, state_treedef, state_leaf_sigs_t, mask_keys, mask_sigs_t
    except Exception:
        return None


@dataclass
class _PreparedGradDispatch:
    """Cached host-side dispatch metadata for repeated gradient steps over ordinary jax.jit.

    Never bypasses jax.jit via AOT Compiled executables and never closes over static array
    operands; state_static_embeds and hoisted_design_templates are always passed dynamically.
    """
    model: str
    model_family: tuple
    executable: Callable
    grad_entry: '_CompiledGradEntry'
    grad_record: ExecutedGraphRecord
    grad_compile_key: tuple
    grad_exec_key: tuple
    exec_fence_key: tuple
    grad_token: tuple[Callable, int] | None
    jax_compile_context: tuple
    env_snapshot: tuple
    attr_snapshot: tuple
    method_refs: tuple
    tpu_policy: object
    param_root: object
    param_tree_sig: object
    param_tree_bytes: float
    static_embed_param_refs: tuple[tuple[str, str, object], ...]
    static_embed_absent_scopes: frozenset[str]
    static_embed_flags: tuple | None
    static_embed_dev_tag: str
    pure_tmpl_chain_seqs: tuple[tuple[str, str, object], ...]
    raw_state_keys: tuple[str, ...]
    raw_chain_keys_by_state: tuple[tuple[str, ...], ...]
    raw_chain_lengths_by_state: tuple[tuple[int, ...], ...]
    raw_static_arrays: tuple[object, ...]
    raw_shared_chain_sources: tuple[tuple[str, str, str], ...]
    raw_seq_sigs: tuple[tuple, ...]
    complex_shapes: tuple
    shared_chain_names: tuple[str, ...]
    state_source_names: dict[str, str]
    chain_source_names: dict[str, str]
    metric_source_names: dict[str, str]
    true_lengths_by_state: dict[str, tuple[int, ...]]
    real_positions_by_state: dict[str, Array]
    state_templates: dict[str, dict[str, Array]]
    state_kv_perms: dict[str, Array]
    state_static_embed_l2_keys: dict[str, bytes]
    hoisted_design_templates: dict[str, dict] | None
    frozen_interfaces: dict[str, dict[str, Array]]
    loss_keys: tuple[str, ...]
    loss_renamed_keys: tuple[str, ...]
    loss_entries_sig: tuple[tuple[object, object, object], ...]
    loss_partial_checks: tuple
    loss_weights_raw: tuple[tuple[type, object], ...]
    weights: dict[str, Array]
    weights_sigs: tuple[tuple, ...]
    scalar_sigs: tuple[tuple, ...]
    call_key_sig: tuple
    max_raw_state_len: int
    effective_bucket_size: int
    has_kv_perm_state: bool
    has_static_embeds: bool
    design_hoist_active: bool
    has_fused_update: bool
    fused_update_fn: Callable | None
    fused_chains: tuple[tuple[str, str], ...] | None
    fused_masks: dict[str, Array] | None
    opt_state_treedef: object
    opt_state_sigs: tuple[tuple, ...] | None
    strong_refs: tuple[object, ...]


@dataclass
class _CompiledGradEntry:
    executable: Callable
    record: ExecutedGraphRecord
    fenced: bool = False
    admission: AdmissionDecision | None = None
    admitted_with_override: bool = False
    token: tuple[Callable, int] | None = None
    compiled_exec: Callable | None = None
    jax_compile_context: tuple | None = None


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
    def __init__(self, presets: str | tuple[str, ...]='model_1_ptm', data_dir: str | None=None, key: Array | None=None, max_cache_size: int=8, models: tuple[str, ...] | None=None, num_recycle: int=1, cyclic_offset_mode: str='direction', subbatch_size: int | None | str='auto', length_bucket_size: int | None=None, attention_backend: str='auto', use_cueq: bool=False, use_remat: bool | None=None, dropout: bool=True, multi_chain_binders: tuple[tuple[str, ...], ...]=(), target_pad_length: int=0, target_flexibility: float=0.0, large_complex_initialization: bool=False, amino_acid_bias: dict[str, float] | None=None, fast_kernels: bool | None=None, is_validation: bool=False, variable_length: bool | None=None, target_chain: str | None=None, bfloat16: bool=True):
        from bindcraft.settings import resolve_fast_kernels
        self.fast_kernels = resolve_fast_kernels({'fast_kernels': True if fast_kernels is None else bool(fast_kernels)})
        if self.fast_kernels:
            _engine.warn_missing_ariax_formers_once(jax.default_backend())
        self.bfloat16 = bool(bfloat16)
        self.is_validation = bool(is_validation)
        self.variable_length = bool(target_pad_length) if variable_length is None else (bool(variable_length) or bool(target_pad_length))
        self.target_chain = target_chain
        if metal_engine.metal_native_available():
            metal_engine.kernels.enable_metal_threefry(self.fast_kernels)
        else:
            if cuda_engine.is_cuda_backend():
                if self.fast_kernels:
                    cuda_engine.preload_libraries()
                _gpu_memory.configure_cuda_async_mempool_release_threshold()
        self.cyclic_offset_mode = cyclic_offset_mode
        self.target_pad_length = target_pad_length
        self.multi_chain_binders = multi_chain_binders
        self.presets = (presets,) if isinstance(presets, str) else tuple(presets)
        self.models = self.presets if models is None else tuple(models)
        self._cpu_key_device = None
        if self.fast_kernels:
            if metal_engine.is_metal_backend():
                try:
                    if len(jax.devices('metal')) == 1:
                        cpu_devices = jax.devices('cpu')
                        if cpu_devices:
                            self._cpu_key_device = cpu_devices[0]
                except Exception:
                    self._cpu_key_device = None
            else:
                if cuda_engine.is_cuda_backend() or tpu.is_tpu_backend():
                    try:
                        if len(jax.devices()) == 1:
                            self._cpu_key_device = jax.devices('cpu')[0]
                    except Exception:
                        self._cpu_key_device = None
        self._key_cpu_cache = None
        self._key_dev_cache = None
        self._prepared_native_calls: OrderedDict = OrderedDict()
        self.key = jax.random.PRNGKey(0) if key is None else key
        self.dropout = dropout
        #for the desperation autotuner only
        self.num_recycle = num_recycle
        self.target_flexibility = target_flexibility
        self.large_complex_initialization = large_complex_initialization
        #one row of log-odds read off the settings, not an array carried beside every chain
        self.amino_acid_bias = None if not amino_acid_bias else jnp.asarray([amino_acid_bias.get(amino_acid, 0.0) for amino_acid in AMINO_ACIDS], dtype=jnp.float32)
        self.subbatch_size = subbatch_size
        self._auto_length_bucket = (length_bucket_size is None)
        self.length_bucket_size = af2_length_bucket({}) if length_bucket_size is None else length_bucket_size
        self.requested_attention_backend = attention_backend
        self.tpu_remat_policy = _tpu_remat_policy(self.fast_kernels)
        if _default_backend_is_tpu_fail_closed() and tpu.backend is not None:
            self.tpu_runtime_policy, self.tpu_kernel_config = _resolve_tpu_runtime_policy(
                self.fast_kernels, attention_backend, role='val' if is_validation else 'grad')
        else:
            self.tpu_runtime_policy = None
            self.tpu_kernel_config = ()
        with accel.fast_kernels_context(self.fast_kernels):
            self.attention_backend = accel.supported_attention_backend(attention_backend)
        self.use_cueq = use_cueq and self.fast_kernels
        global _WARNED_USE_CUEQ_NATIVE_BYPASS
        if self.use_cueq and not _WARNED_USE_CUEQ_NATIVE_BYPASS and (
            cuda_engine.native_trunk_enabled() or metal_engine.metal_native_available()
        ):
            _WARNED_USE_CUEQ_NATIVE_BYPASS = True
            logging.getLogger(__name__).warning(
                'use_cueq=true bypasses the AriaxFormers native trunk on CUDA/Metal; '
                'set use_cueq=false for maximum native trunk performance.'
            )
        self._remat_forced = use_remat is True
        self.use_remat = True if use_remat is None else use_remat
        self.model_families: dict[str, tuple] = {}
        self.model_family_models: dict[tuple, str] = {}
        self.alphafold_runners: dict[tuple, af_model.RunModel] = {}
        self.model_parameters: dict[str, object] = {}
        self._param_tree_sigs: dict[str, tuple] = {}
        self._param_tree_bytes: dict[str, float] = {}
        self._state_lock = threading.RLock()
        self._shape_compile_locks: dict[object, threading.Lock] = {}
        self._post_first_gradient_hook: Callable[[], None] | None = None
        self._compile_key = jax.random.PRNGKey(0)
        self._tls = threading.local()
        if tpu.is_tpu_backend():
            tpu.configure_tpu_persistent_cache()
        if self.fast_kernels:
            cuda_engine.prepare_dispatch()
        for model_name in self.presets:
            model_family = alphafold_model_family(model_name)
            self.model_families[model_name] = model_family
            self.model_family_models.setdefault(model_family, model_name)
            self._alphafold_runner(model_family, resolve_subbatch_size(4, self.subbatch_size, fast_kernels=self.fast_kernels, attention_backend=self.attention_backend))
        use_bf16_residency = af_utils.bf16_weight_residency_enabled() and bool(self.bfloat16)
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
        self._static_embed_cache: OrderedDict = OrderedDict()
        self._static_embed_cache_bytes: int = 0
        self._static_embed_l1_cache: OrderedDict = OrderedDict()
        self._static_embed_l0_cache: OrderedDict = OrderedDict()
        self._static_embed_jit_cache: OrderedDict = OrderedDict()
        self._static_flags_layout_cache: OrderedDict = OrderedDict()
        self._prepared_grad_dispatches: OrderedDict = OrderedDict()
        self._prepared_dispatch_stats: dict[str, int] = {'hits': 0, 'misses': 0, 'invalidations': 0}
        self.shape_attention_backend: dict = {}
        self.shape_subbatch_size: dict = {}
        self._shape_tri_attn_override: dict = {}
        self._shape_tpu_remat_override: dict = {}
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

    _CUDA_KERNEL_ENV_KEYS: tuple[str, ...] = (
        'TC2_METAL_OPM_FAST',
        'TC2_STATIC_EMBED_CACHE',
        *_METAL_TEMPLATE_ENV_KEYS,
        'TC2_METAL_TRUNK_T0',
        'TC2_METAL_TRUNK_GRAD',
        'TC2_METAL_TRUNK_TIER',
        'BC2_CUDA_SM90_CUDNN_TRI_ATTN',
        'BC2_CUDA_FOLDJET_CMDBUF',
        'BC2_CUDA_ASYNC_STEP',
        'BC2_CUDA_REMAT_MODE',
        'BC2_CUDA_REMAT_TAIL_BLOCKS',
        'BC2_CUDA_REMAT_PREVENT_CSE',
        'BC2_CUDA_REMAT_VRAM_SAFE',
        'BC2_CUDA_MSACOL2_OPT',
        'BC2_CUDA_OPM_FAST',
        'BC2_CUDA_REC0_BB_ONLY',
        'BC2_CUDA_FAST_IPA',
        'BC2_CUDA_FAST_IPA_IJH_MODE',
        'BC2_CUDA_ALL_MASKS_THREEFRY',
        'BC2_CUDA_THREEFRY_KEY_TABLE',
        'TC2_TRUNK_SM90_S1_BYPASS_V3',
        'TC2_TRUNK_SM8X_TA_OLSE',
        'TC2_TRUNK_TA_KV_ONLY_320',
        'TC2_TRUNK_BW_TA_LEGACY',
        'TC2_CUDA_MONOMER_NATIVE_TRUNK',
        'TC2_CUDA_MONOMER_NATIVE_TRUNK_MIN_L',
        'BC2_CUDA_NATIVE_TRUNK',
        'BC2_CUDA_NATIVE_TRUNK_TAPE_TIER',
        'BC2_CUDA_NATIVE_AUX',
        'BC2_CUDA_NATIVE_EXTRA_TAPE_TIER',
        'BC2_CUDA_NATIVE_SM',
        'BC2_CUDA_NATIVE_SM_TF32',
        'BC2_CUDA_GPU_THREEFRY',
        'BC2_CUDA_FP8',
        'TC2_TRUNK_FP8_TM',
        'TC2_TRUNK_FP8_TM_BWD',
        'AFM_FP8_BWD_UNSAFE',
        'TC2_TRUNK_FP8_BWD_UNSAFE',
        'TC2_TRUNK_FP8_TAPE',
        'TC2_TRUNK_FP8_TA_F2',
        'TC2_TRUNK_FP8_SM90_PT',
        'TC2_FP8_F16_ACC',
        'TC2_TRUNK_AUX_LOW_PRIO',
        'TC2_TRUNK_SM120_TA_TAPE_MODE',
        'TC2_TRUNK_SM120_TA_INLINE_BT',
    )

    _CUDA_EXACT_ENV_KEYS = frozenset((
        'BC2_CUDA_NATIVE_SM_TF32',
        'BC2_CUDA_THREEFRY_KEY_TABLE',
        'TC2_TRUNK_SM90_S1_BYPASS_V3',
        'TC2_TRUNK_SM8X_TA_OLSE',
        'TC2_TRUNK_TA_KV_ONLY_320',
        'TC2_TRUNK_BW_TA_LEGACY',
        'BC2_CUDA_FP8',
        'TC2_TRUNK_FP8_TM',
        'TC2_TRUNK_FP8_TM_BWD',
        'AFM_FP8_BWD_UNSAFE',
        'TC2_TRUNK_FP8_BWD_UNSAFE',
        'TC2_TRUNK_FP8_TAPE',
        'TC2_TRUNK_FP8_TA_F2',
        'TC2_TRUNK_FP8_SM90_PT',
        'TC2_FP8_F16_ACC',
        'TC2_TRUNK_AUX_LOW_PRIO',
        'TC2_TRUNK_SM120_TA_TAPE_MODE',
        'TC2_TRUNK_SM120_TA_INLINE_BT',
    ))

    _CUDA_KERNEL_ENV_CACHE: tuple[tuple, tuple] | None = None
    _PREPARED_ENV_KEYS: tuple[str, ...] = tuple(dict.fromkeys(_CUDA_KERNEL_ENV_KEYS + _PREPARED_CALL_ENV_EXTRA_KEYS))

    @classmethod
    def _cuda_kernel_env_identity(cls) -> tuple:
        """Trace-time CUDA options shared by runner, prediction and gradient caches."""
        env_get = _engine.kernel_env
        keys = cls._CUDA_KERNEL_ENV_KEYS
        raw = tuple(map(env_get, keys)) + cuda_engine.native_trunk_env_signature()
        cached = cls._CUDA_KERNEL_ENV_CACHE
        if cached is not None and cached[0] == raw:
            return cached[1]
        exact = cls._CUDA_EXACT_ENV_KEYS
        n_local = len(keys)
        result = tuple(
            val if key in exact else ((val or '').strip().lower() or None)
            for key, val in zip(keys, raw[:n_local])
        ) + raw[n_local:]
        cls._CUDA_KERNEL_ENV_CACHE = (raw, result)
        return result

    @staticmethod
    def _native_trunk_model_config(owner, model: str):
        """Resolve the AlphaFold model ConfigDict for eligibility & aux slab metadata."""
        if hasattr(owner, 'model_configs') and model in owner.model_configs:
            return owner.model_configs[model].model
        family = owner.model_families.get(model) if hasattr(owner, 'model_families') else None
        if family is not None and hasattr(owner, 'alphafold_runners'):
            lock = getattr(owner, '_state_lock', None)
            if lock is not None:
                with lock:
                    runners = list(owner.alphafold_runners.items())
            else:
                runners = list(owner.alphafold_runners.items())
            for rkey, runner in runners:
                if rkey and rkey[0] == family and getattr(runner, 'config', None) is not None:
                    return runner.config.model
        try:
            return af_config.model_config(model).model
        except Exception:
            return None

    def _native_trunk_model_eligible(
        self,
        model: str,
        *,
        require_bwd: bool = True,
        complex_shapes: tuple[tuple[str, tuple[str, ...], tuple[int, ...]], ...] = (),
    ) -> tuple[bool, int, str]:
        """Single shared eligibility predicate for compiled signature & invocation prepacking."""
        if not getattr(self, 'fast_kernels', True) or not cuda_engine.native_trunk_enabled():
            return False, 48, 'disabled'
        cfg = AlphaFoldDesignModel._native_trunk_model_config(self, model)
        num_blocks = int(cfg.embeddings_and_evoformer.evoformer_num_block) if cfg is not None else 48
        l_dim = max((sum(cl) for _, _, cl in complex_shapes), default=None) if complex_shapes else None
        _m_fams = getattr(self, 'model_families', None) or {}
        family = _m_fams[model][0] if model in _m_fams else 'multimer'
        if family == 'monomer':
            if cfg is None:
                return False, num_blocks, 'missing_model_config'
            gc = cfg.global_config
            gc_fk = gc.get('fast_kernels', True)
            eff_gc = {
                'bfloat16': bool(gc.get('bfloat16', False)),
                'use_cueq': bool(getattr(self, 'use_cueq', False) or gc.get('use_cueq', False)),
                'fast_kernels': bool(getattr(self, 'fast_kernels', True) and (True if gc_fk is None else gc_fk)),
                'multimer_mode': bool(gc.get('multimer_mode', False)),
            }
            ee_cfg = cfg.embeddings_and_evoformer
            ok, reason = cuda_engine.api.monomer_native_trunk_eligible(
                evoformer_config=ee_cfg.evoformer,
                global_config=eff_gc,
                model_family='monomer',
                num_blocks=num_blocks,
                l_dim=l_dim,
                pair_l_dim=l_dim,
                pair_c_z=getattr(ee_cfg, 'pair_channel', None),
                c_m=getattr(ee_cfg, 'msa_channel', None),
                require_bwd=require_bwd,
            )
            return ok, num_blocks, reason
        if cfg is not None:
            ok, reason = cuda_engine.api.native_trunk_eligible(
                evoformer_config=cfg.embeddings_and_evoformer.evoformer,
                global_config=cfg.global_config,
                model_family=family,
                num_blocks=num_blocks,
                l_dim=l_dim,
                require_bwd=require_bwd,
            )
            return ok, num_blocks, reason
        if family != 'multimer':
            return False, num_blocks, f'model_family={family}'
        if l_dim is not None and (l_dim <= 0 or l_dim > 2048):
            return False, num_blocks, f'l_dim={l_dim}'
        return False, num_blocks, 'missing_model_config'

    def _cached_device_scalar(self, value, dtype=None):
        """Cache concrete Python scalar literals on the active JAX device to avoid per-step H2D/convert launches."""
        if type(value) not in (bool, int, float):
            return jnp.asarray(value) if dtype is None else jnp.asarray(value, dtype=dtype)
        try:
            x64 = bool(getattr(jax.config, 'jax_enable_x64', False))
            default_dev = getattr(jax.config, 'jax_default_device', None)
            backend = jax.default_backend()
            cache_key = (type(value), _scalar_cache_key_val(value), dtype, x64, backend, default_dev)
            lock = getattr(self, '_state_lock', None)
            with lock if lock is not None else nullcontext():
                cache = self.__dict__.setdefault('_scalar_arg_cache', OrderedDict())
                hit = cache.get(cache_key)
                if hit is not None:
                    cache.move_to_end(cache_key)
                    return hit
            arr = jnp.asarray(value) if dtype is None else jnp.asarray(value, dtype=dtype)
            if _is_concrete_array(arr):
                with lock if lock is not None else nullcontext():
                    cache = self.__dict__.setdefault('_scalar_arg_cache', OrderedDict())
                    _lru_cache_set(cache, cache_key, arr, max_size=128)
            return arr
        except Exception:
            return jnp.asarray(value) if dtype is None else jnp.asarray(value, dtype=dtype)

    def _get_native_trunk_slab(
        self,
        model: str,
        *,
        require_bwd: bool = True,
        complex_shapes: tuple[tuple[str, tuple[str, ...], tuple[int, ...]], ...] = (),
        params_override=None,
        _cuda_env_id: tuple | None = None,
    ):
        ok, num_blocks, _reason = self._native_trunk_model_eligible(
            model, require_bwd=require_bwd, complex_shapes=complex_shapes
        )
        if not ok:
            return None
        cfg = AlphaFoldDesignModel._native_trunk_model_config(self, model)
        tmpl_enabled = bool(cfg.embeddings_and_evoformer.template.enabled) if cfg is not None else False
        tmpl_nb = int(cfg.embeddings_and_evoformer.template.template_pair_stack.num_block) if tmpl_enabled else 0
        extra_nb = int(cfg.embeddings_and_evoformer.extra_msa_stack_num_block) if cfg is not None else 4
        cmdbuf = cuda_engine.cmdbuf_enabled()
        aux_cfg = (tmpl_enabled, tmpl_nb, extra_nb, cmdbuf)

        def _fast_key_for(p, tree_sig, p_gen):
            return (
                model, dev_ord, id(p), tree_sig, p_gen,
                env_sig, int(num_blocks), bool(want_aux), bool(want_sm), aux_cfg,
            )

        params_early = self.model_parameters[model] if params_override is None else params_override
        cuda_env_id = self._cuda_kernel_env_identity() if _cuda_env_id is None else _cuda_env_id
        env_sig = (cuda_engine.native_trunk_env_signature(), cuda_env_id)
        dev_ord = cuda_engine.device_id()
        want_aux = bool(cuda_engine.native_aux_enabled())
        want_sm = bool(cuda_engine.native_sm_enabled())
        param_sig_early = self._param_tree_sigs.get(model)
        param_gen_early = getattr(self, '_param_gen', 0)
        fast_key = _fast_key_for(params_early, param_sig_early, param_gen_early)
        with self._state_lock:
            fast_cache = getattr(self, '_native_trunk_slabs_fast', None)
            if fast_cache is not None:
                f_entry = fast_cache.get(model)
                if f_entry is not None:
                    f_key, f_params, f_dchecks, f_bundle = f_entry
                    if f_key == fast_key and f_params is params_early and _dict_checks_match(f_dchecks):
                        return f_bundle
                    if params_override is None:
                        fast_cache.pop(model, None)

        def _make_sig(p):
            p_flat, p_treedef = jax.tree_util.tree_flatten(p)
            p_leaves = tuple(id(leaf) for leaf in p_flat)
            p_tree_sig = self._param_tree_sigs.get(model)
            p_gen = getattr(self, '_param_gen', 0)
            return (
                model, dev_ord, p_treedef, p_leaves, p_tree_sig,
                p_gen, env_sig,
                int(num_blocks), bool(want_aux), bool(want_sm), tmpl_enabled, tmpl_nb, extra_nb, cmdbuf,
            )

        def _leaf_refs(p):
            refs = []
            for leaf in jax.tree_util.tree_leaves(p):
                try:
                    refs.append(weakref.ref(leaf))
                except TypeError:
                    refs.append(None)
            return tuple(refs)

        for _attempt in range(2):
            params = self.model_parameters[model] if params_override is None else params_override
            sig = _make_sig(params)
            cap_tree_sig, cap_gen = sig[4], sig[5]
            cap_dchecks = _snapshot_dict_checks(params)
            cap_leaf_refs = _leaf_refs(params)
            with self._state_lock:
                cache = getattr(self, '_native_trunk_slabs', None)
                if cache is None:
                    cache = {}
                    self._native_trunk_slabs = cache
                entry = cache.get(model)
                if entry is not None:
                    e_sig, e_bundle, e_refs = entry
                    refs_live = all((r is not None and r() is not None) for r in e_refs) if e_refs else True
                    if e_sig == sig and refs_live:
                        cur_params = self.model_parameters.get(model)
                        if cur_params is not None and _make_sig(cur_params) == sig:
                            live_dchecks = cap_dchecks if cur_params is params else _snapshot_dict_checks(cur_params)
                            if live_dchecks is not None:
                                fc = self.__dict__.setdefault('_native_trunk_slabs_fast', {})
                                fc[model] = (_fast_key_for(cur_params, cap_tree_sig, cap_gen), cur_params, live_dchecks, e_bundle)
                        return e_bundle
                    # Explicitly evict retired bundle so old slab/weights aren't retained.
                    cache.pop(model, None)
                    fc = getattr(self, '_native_trunk_slabs_fast', None)
                    if fc is not None:
                        fc.pop(model, None)
            state_lengths = tuple(sum(lengths) for _, _, lengths in complex_shapes)
            families = getattr(self, 'model_families', None) or {}
            if families.get(model, ('multimer',))[0] == 'monomer':
                bundle = cuda_engine.pack_monomer(
                    params, state_lengths=state_lengths, blocks=num_blocks,
                    extra_blocks=extra_nb if want_aux else 0, cmdbuf=cmdbuf,
                )
                if bundle['evo'] is None:
                    return None
            else:
                bundle = cuda_engine.pack_multimer(
                    params, state_lengths=state_lengths,
                    blocks=num_blocks, template_blocks=tmpl_nb if want_aux else 0,
                    extra_blocks=extra_nb if want_aux else 0, sm=want_sm, cmdbuf=cmdbuf,
                )
            with self._state_lock:
                cur_params = self.model_parameters.get(model)
                params_leaves_intact = (
                    tuple(id(leaf) for leaf in jax.tree_util.tree_leaves(params)) == sig[3]
                    and all(r() is not None for r in cap_leaf_refs if r is not None)
                    and (cap_dchecks is None or _dict_checks_match(cap_dchecks))
                )
                snap_matches_live = (
                    cur_params is not None
                    and params_leaves_intact
                    and _make_sig(cur_params) == sig
                )
                if params_override is not None:
                    if not params_leaves_intact:
                        # Override snapshot was mutated concurrently (e.g. nested leaf replacement); fail closed.
                        cache.pop(model, None)
                        fc = getattr(self, '_native_trunk_slabs_fast', None)
                        if fc is not None:
                            fc.pop(model, None)
                        return None
                    # Only publish override bundle if it still matches the live model snapshot.
                    if snap_matches_live:
                        cache[model] = (sig, bundle, cap_leaf_refs)
                        live_dchecks = cap_dchecks if cur_params is params else _snapshot_dict_checks(cur_params)
                        if live_dchecks is not None:
                            fc = self.__dict__.setdefault('_native_trunk_slabs_fast', {})
                            fc[model] = (_fast_key_for(cur_params, cap_tree_sig, cap_gen), cur_params, live_dchecks, bundle)
                    return bundle
                if snap_matches_live:
                    cache[model] = (sig, bundle, cap_leaf_refs)
                    if cap_dchecks is not None:
                        fc = self.__dict__.setdefault('_native_trunk_slabs_fast', {})
                        fc[model] = (_fast_key_for(params, cap_tree_sig, cap_gen), params, cap_dchecks, bundle)
                    return bundle
                # Parameter snapshot changed concurrently; evict and retry against the fresh snapshot.
                cache.pop(model, None)
                fc = getattr(self, '_native_trunk_slabs_fast', None)
                if fc is not None:
                    fc.pop(model, None)
        return None

    def invalidate_native_trunk_slab_cache(self, model: str | None = None) -> None:
        """Drop cached packed CUDA native trunk weight slabs and any pinned prepared-call/TLS refs."""
        lock = getattr(self, '_state_lock', None)
        with lock if lock is not None else nullcontext():
            for cache_attr in ('_native_trunk_slabs', '_native_trunk_slabs_fast'):
                cache = self.__dict__.get(cache_attr)
                if cache:
                    if model is None:
                        cache.clear()
                    else:
                        cache.pop(model, None)
            prep_cache = self.__dict__.get('_prepared_native_calls')
            if prep_cache:
                for pk in [
                    pk for pk in list(prep_cache)
                    if model is None
                    or pk == model
                    or (isinstance(pk, tuple) and pk and pk[0] == model)
                ]:
                    self._drop_prepared_call_locked(pk, prep_cache.get(pk))
        tls = self.__dict__.get('_tls')
        if tls is not None and hasattr(tls, 'last_grad_fast_lookup'):
            tls.last_grad_fast_lookup = None

    def _cached_sm90_tri_attn_layout(self, arr: Array, *, is_flags: bool) -> tuple[str, Array | None]:
        """Resolve per-state SM90 cuDNN triangle-attention layout mode & cached int32 kv_perm.

        Returns ``(mode, kv_perm)`` where ``mode`` is:
          - ``'off'``: SM90 disabled / non-Hopper in auto / tracer / non-factorizable mask
            (ZERO host sync when SM90 is off or on non-Hopper GPUs in ``'auto'`` mode).
          - ``'prefix'``: contiguous right-padded prefix (zero-gather fast path, ``kv_perm=None``).
          - ``'kv_perm'``: interior padding gap factorizable from 1D mask
            (``kv_perm`` is a cached ``int32[S]`` bijection).
        """
        sm90_mode = cuda_fallback.sm90_cudnn_tri_attn_mode()
        if sm90_mode == '0' or (sm90_mode == 'auto' and cuda_engine.cuda_compute_capability() != (9, 0)):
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
            is_prefix, needs_perm, perm_np = cuda_fallback.analyze_prefix_or_kv_perm(valid)
        else:
            is_prefix, needs_perm, perm_np = cuda_fallback.analyze_prefix_or_kv_perm(host_arr)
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
        sm90_mode = cuda_fallback.sm90_cudnn_tri_attn_mode()
        if sm90_mode == '0' or (sm90_mode == 'auto' and cuda_engine.cuda_compute_capability() != (9, 0)):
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
                ok = cuda_fallback.is_contiguous_prefix_mask(valid)
            else:
                ok = cuda_fallback.is_contiguous_prefix_mask(host_arr)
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

    def _use_metal_dispatch(self) -> bool:
        return metal_engine.is_metal_backend()

    def _use_tpu_dispatch(self) -> bool:
        """TPU calls use ordinary JIT and a distinct dynamic operand layout."""
        return tpu.is_tpu_backend()

    def _effective_tpu_remat_policy(self, tpu_remat_override: str | None = None) -> str:
        if tpu_remat_override is not None:
            return str(tpu_remat_override).strip().lower() or 'block'
        base = getattr(self, 'tpu_remat_policy', None)
        if base is None:
            return _tpu_remat_policy(self.fast_kernels)
        return str(base).strip().lower() or 'block'

    def _tpu_retry_ladder(self, initial_policy: str, seq_len: int) -> tuple[str, ...]:
        """Use the same tier switch and length caps as the traced Evoformer."""
        policy = _active_design_policy(getattr(self, 'tpu_runtime_policy', None))
        with _tpu_runtime_policy_context(policy):
            # A runtime OOM reports the concrete tier installed at compile time.
            # Resume the calibrated auto ladder there, including after a retry.
            if initial_policy != 'auto' and getattr(self, 'tpu_remat_policy', None) == 'auto':
                ladder = _tpu_remat_fallback_ladder('auto', seq_len=seq_len)
                if initial_policy in ladder:
                    return ladder[ladder.index(initial_policy):]
            return _tpu_remat_fallback_ladder(
                initial_policy,
                global_config={'use_remat': True, 'fast_kernels': self.fast_kernels,
                               'validation_mode': False, 'tpu_remat_policy': initial_policy},
                seq_len=seq_len,
                w3_tiers_enabled=getattr(policy, 'tpu_remat_w3_tiers', None),
            )

    def _norm_dyn_scalar(self, value):
        # Preserve weak_type=True on Python int/float scalars to match jnp.asarray(value)
        # (strong float32 on temperature/logit_scale promotes BF16 sequence logits).
        if type(value) in (bool, int, float):
            return self._cached_device_scalar(value)
        return value

    def _metal_trunk_slabs_active(
        self,
        model_family: tuple,
        *,
        is_validation: bool | None = None,
        num_recycle: int | None = None,
        batched: bool = False,
    ) -> bool:
        if not self.fast_kernels or bool(getattr(self, 'use_cueq', False)):
            return False
        if not metal_engine.metal_native_available():
            return False
        caps = metal_engine.kernels.metal_plugin_capabilities()
        has_t0 = metal_engine.trunk.trunk_t0_enabled(caps)
        has_grad = metal_engine.trunk.trunk_grad_enabled(caps)
        has_ext = metal_engine.trunk.native_trunk_grad_available(caps)
        if batched and not has_ext:
            # Legacy caps=0x4000 supports T=1 only (no sequential vmap fallback).
            return False
        if model_family[0] == 'monomer' and not has_ext:
            # Legacy caps=0x4000 supports opm_first=True (multimer) only.
            return False
        val_mode = self.is_validation if is_validation is None else bool(is_validation)
        n_rec = self.num_recycle if num_recycle is None else int(num_recycle)
        if val_mode:
            return has_t0
        if has_grad:
            return True
        return bool(has_t0 and n_rec > 0)

    def invalidate_trunk_slab_cache(self, model: str | None = None) -> None:
        """Drop cached packed Metal Evoformer weight slabs and any pinned prepared-call/TLS refs."""
        lock = getattr(self, '_state_lock', None)
        with lock if lock is not None else nullcontext():
            cache = self.__dict__.get('_metal_trunk_slab_cache')
            if cache:
                if model is None:
                    cache.clear()
                else:
                    cache.pop(model, None)
            for prep_attr in ('_prepared_native_calls', '_prepared_grad_calls'):
                prep_cache = self.__dict__.get(prep_attr)
                if not prep_cache:
                    continue
                for pk in [
                    pk for pk, pv in list(prep_cache.items())
                    if (model is None or getattr(pv, 'model', None) == model)
                    and (
                        ('trunk_slabs',) in (getattr(pv, 'shape_signature', ()) or ())
                        or any(
                            isinstance(x, Mapping) and ('metal_trunk_bf16' in x or 'metal_extra_bf16' in x)
                            for x in (getattr(pv, 'optional_tail_args', ()) or ())
                        )
                    )
                ]:
                    if prep_attr == '_prepared_native_calls' and hasattr(self, '_drop_prepared_call_locked'):
                        self._drop_prepared_call_locked(pk, prep_cache.get(pk))
                    else:
                        prep_cache.pop(pk, None)
        tls = self.__dict__.get('_tls')
        if tls is not None and hasattr(tls, 'last_grad_fast_lookup'):
            tls.last_grad_fast_lookup = None

    def _get_or_compute_trunk_slabs(
        self,
        model: str,
        *,
        is_validation: bool | None = None,
        num_recycle: int | None = None,
        batched: bool = False,
    ) -> dict[str, Array] | None:
        """Pack & cache 48-block (+ 4-block ExtraMSA on 0x8000) Metal trunk slabs outside JIT."""
        if not self._metal_trunk_slabs_active(
            self.model_families[model],
            is_validation=is_validation,
            num_recycle=num_recycle,
            batched=batched,
        ):
            return None
        params = self.model_parameters.get(model)
        if not isinstance(params, Mapping):
            return None
        caps = metal_engine.kernels.metal_plugin_capabilities()
        has_ext = metal_engine.trunk.native_trunk_grad_available(caps)
        param_gen = int(getattr(self, '_param_gen', 0))
        evo_leaves = metal_engine.trunk.collect_evoformer_param_leaves(params)
        if not evo_leaves or not all(_is_concrete_array(leaf) for leaf in evo_leaves):
            return None
        leaf_ids = tuple(id(leaf) for leaf in evo_leaves)
        first_leaf = evo_leaves[0]
        device_tag = str(getattr(first_leaf, 'sharding', None) or getattr(first_leaf, 'device', None) or jax.default_backend())
        abi_version = (
            metal_engine.trunk.native_trunk_t0_available(caps),
            has_ext,
        )
        cache_key = (id(params), param_gen, model, device_tag, abi_version, leaf_ids)
        lock = getattr(self, '_state_lock', None)
        with lock if lock is not None else nullcontext():
            cache = self.__dict__.setdefault('_metal_trunk_slab_cache', {})
            hit = cache.get(model)
            if hit is not None and hit[0] == cache_key:
                return hit[1]
        slabs = metal_engine.prepare_weights(
            params,
            model_config=af_config.model_config(model).model,
        )
        if slabs is None or slabs[0] is None:
            return None
        evo, extra = slabs
        bundle = dict(metal_trunk_bf16=evo[0], metal_trunk_f32=evo[1])
        if has_ext and extra is not None:
            bundle.update(metal_extra_bf16=extra[0], metal_extra_f32=extra[1])
        with lock if lock is not None else nullcontext():
            cache = self.__dict__.setdefault('_metal_trunk_slab_cache', {})
            cache[model] = (cache_key, bundle, evo_leaves)
        return bundle

    def _static_embed_cache_active(self, model_family: tuple, *, dropout: bool | None = None, is_grad: bool = False) -> bool:
        if not self.fast_kernels or not static_embed_cache_enabled():
            return False
        if model_family[0] == 'multimer':
            return True
        if model_family[0] == 'monomer':
            if is_grad:
                return False
            return bool(
                af_modules.static_monomer_relpos_enabled()
                and self._static_no_dropout(dropout=dropout, is_validation=self.is_validation)
            )
        return False

    def _static_embed_flags_layout(self, flags: Array, chain_names: tuple[str, ...], chain_lengths: tuple[int, ...]) -> tuple[bool, tuple[str, ...], bool] | None:
        if not _is_concrete_array(flags):
            return None
        cache_key = (id(flags), chain_names, chain_lengths)
        lock = getattr(self, '_state_lock', None)
        with lock if lock is not None else nullcontext():
            cache = self.__dict__.setdefault('_static_flags_layout_cache', OrderedDict())
            cached = _lru_cache_get(cache, cache_key)
        if cached is not None:
            return cached[0]
        flags_np = np.asarray(flags)
        tmpl_mask = (flags_np & int(ResidueFlags.TEMPLATE)) != 0
        design_mask = (flags_np & int(ResidueFlags.DESIGN)) != 0
        has_conflict = bool(np.any(tmpl_mask & design_mask))
        pure_tmpl_chains: list[str] = []
        has_mixed_chain = False
        offset = 0
        for name, length in zip(chain_names, chain_lengths):
            c_tmpl = bool(np.any(tmpl_mask[offset:offset + length]))
            c_design = bool(np.any(design_mask[offset:offset + length]))
            if c_tmpl:
                if c_design:
                    has_mixed_chain = True
                else:
                    pure_tmpl_chains.append(name)
            offset += length
        info = (has_conflict, tuple(pure_tmpl_chains), has_mixed_chain)
        with lock if lock is not None else nullcontext():
            cache = self.__dict__.setdefault('_static_flags_layout_cache', OrderedDict())
            _lru_cache_set(cache, cache_key, (info, flags), max_size=16)
        return info

    def _static_embed_context(
        self,
        model: str,
        *,
        target_flexibility: float,
        cyclic_offset_mode: str,
        padded_len: int,
        chain_lengths: tuple[int, ...],
        params_override=None,
    ):
        params = self.model_parameters[model] if params_override is None else params_override
        model_family = self.model_families[model]
        is_monomer = model_family[0] == 'monomer'
        if is_monomer:
            static_params, param_refs, absent_scopes, param_leaves = _snapshot_monomer_static_embed_params(params)
        else:
            static_params, param_refs, absent_scopes, param_leaves = _snapshot_static_embed_params(params)
        if not static_params or not param_leaves or not _all_concrete_leaves(static_params):
            return None
        dev_tag = str(getattr(param_leaves[0], 'sharding', None) or '')
        eff_subbatch = (
            resolve_subbatch_size(
                padded_len,
                self.subbatch_size,
                fast_kernels=self.fast_kernels,
                attention_backend=self.attention_backend,
                is_inference=True,
            )
            if is_monomer
            else resolve_subbatch_size(
                4,
                self.subbatch_size,
                fast_kernels=self.fast_kernels,
                attention_backend=self.attention_backend,
            )
        )
        runner = self._alphafold_runner(model_family, eff_subbatch)
        evo_cfg = runner.config.model.embeddings_and_evoformer
        gc = runner.config.model.global_config
        if is_monomer:
            cuda_opm_fast = False
            include_opm_inv_norm, static_flags = _monomer_static_embed_live_flags(
                evo_cfg,
                gc,
                target_flexibility=target_flexibility,
                cyclic_offset_mode=cyclic_offset_mode,
                padded_len=padded_len,
                chain_lengths=chain_lengths,
                dev_tag=dev_tag,
                cuda_env_id=self._cuda_kernel_env_identity(),
            )
        else:
            tpu_policy = _active_design_policy(getattr(self, 'tpu_runtime_policy', None))
            with _tpu_runtime_policy_context(tpu_policy):
                include_opm_inv_norm, cuda_opm_fast, static_flags = _static_embed_live_flags(
                    evo_cfg,
                    gc,
                    target_flexibility=target_flexibility,
                    cyclic_offset_mode=cyclic_offset_mode,
                    padded_len=padded_len,
                    chain_lengths=chain_lengths,
                    dev_tag=dev_tag,
                )
        return static_params, param_leaves, param_refs, absent_scopes, evo_cfg, gc, include_opm_inv_norm, cuda_opm_fast, static_flags, dev_tag

    def _get_or_compute_static_embeds(
        self,
        model: str,
        *,
        chain_names: tuple[str, ...],
        chain_lengths: tuple[int, ...],
        sequence: Array,
        atoms: Array,
        atom_mask: Array,
        flags: Array,
        residue_index: Array,
        asym_id: Array,
        entity_id: Array,
        seq_mask: Array,
        target_flexibility: float,
        cyclic_offset_mode: str,
        raw_chain_seqs: Mapping[str, Array],
        layout_tag: str,
        _ctx=None,
        params_override=None,
    ) -> dict[str, Array] | None:
        model_family = self.model_families[model]
        is_monomer = model_family[0] == 'monomer'
        if is_monomer and str(layout_tag).startswith('grad'):
            return None
        if not self._static_embed_cache_active(model_family):
            return None
        if not _is_cacheable_static_arrays((atoms, atom_mask, flags, residue_index, asym_id, entity_id, seq_mask)):
            return None
        layout_info = self._static_embed_flags_layout(flags, chain_names, chain_lengths)
        if layout_info is None or layout_info[0]:
            return None
        _, pure_tmpl_chains, has_mixed_chain = layout_info
        ctx = _ctx if _ctx is not None else self._static_embed_context(
            model,
            target_flexibility=target_flexibility,
            cyclic_offset_mode=cyclic_offset_mode,
            padded_len=int(sequence.shape[0]),
            chain_lengths=chain_lengths,
            params_override=params_override,
        )
        if ctx is None:
            return None
        static_params, param_leaves, _param_refs, absent_scopes, evo_cfg, gc, include_opm_inv_norm, cuda_opm_fast, static_flags, _dev_tag = ctx
        max_entries, max_bytes = _static_embed_cache_limits()
        if is_monomer and bool(evo_cfg.template.enabled):
            if (
                bool(evo_cfg.template.attention.gating)
                or bool(evo_cfg.template.use_template_unit_vector)
                or bool(gc.get('tri_attn_kv_perm_enabled', False))
            ):
                return None
        l1_seq_arrays = tuple(raw_chain_seqs[c] for c in pure_tmpl_chains)
        l1_eligible = not has_mixed_chain and _is_cacheable_static_arrays(l1_seq_arrays)
        l1_static_arrays = (atoms, atom_mask, flags, residue_index, asym_id, entity_id, seq_mask)
        l1_key = None
        lock = getattr(self, '_state_lock', None)
        if l1_eligible:
            l1_key = (
                layout_tag,
                model,
                tuple(id(a) for a in param_leaves),
                tuple(sorted(absent_scopes)),
                tuple(id(a) for a in l1_static_arrays),
                tuple(id(a) for a in l1_seq_arrays),
                static_flags,
            )
            with lock if lock is not None else nullcontext():
                l1_cache = self.__dict__.setdefault('_static_embed_l1_cache', OrderedDict())
                hit = _lru_cache_get(l1_cache, l1_key)
                if hit is not None:
                    hit_l2_key, _strong_refs = hit
                    l2_cache = self.__dict__.setdefault('_static_embed_cache', OrderedDict())
                    l2_hit = _lru_cache_get(l2_cache, hit_l2_key)
                    if l2_hit is not None:
                        return l2_hit[0]
                    l1_cache.pop(l1_key, None)
        if not _is_concrete_array(sequence):
            return None
        padded_len = int(sequence.shape[0])
        init_est_bytes = (
            _estimate_monomer_static_embed_bytes(evo_cfg, gc, padded_len=padded_len, num_tmpl=1)
            if is_monomer
            else _estimate_static_embed_bytes(
                evo_cfg, gc, padded_len=padded_len, num_tmpl=1, include_opm_inv_norm=include_opm_inv_norm
            )
        )
        if init_est_bytes > max_bytes:
            return None
        aatype = sequence.argmax(-1).astype(jnp.int32)
        sym_id = asym_id
        offset = cyclic_sequence_offsets(residue_index, asym_id, flags, seq_mask, cyclic_offset_mode)
        tmpl_feats = target_template_features(
            aatype,
            atoms.astype(jnp.float32),
            atom_mask,
            flags,
            residue_index,
            target_flexibility,
        )
        msa_mask = jnp.ones((1, padded_len), dtype=jnp.float32) * seq_mask[None]
        if not _all_concrete_leaves((offset, tmpl_feats, msa_mask)):
            return None
        has_tmpl_dgram = 'template_dgram' in tmpl_feats
        num_tmpl = int(tmpl_feats['template_aatype'].shape[0])
        if is_monomer and bool(evo_cfg.template.enabled) and num_tmpl != 1:
            return None
        eff_include_opm = include_opm_inv_norm if cuda_opm_fast else (
            include_opm_inv_norm and 1 <= (1 + (num_tmpl if bool(evo_cfg.template.enabled) else 0)) <= 4
        )
        est_bytes = (
            _estimate_monomer_static_embed_bytes(evo_cfg, gc, padded_len=padded_len, num_tmpl=num_tmpl)
            if is_monomer
            else _estimate_static_embed_bytes(
                evo_cfg, gc, padded_len=padded_len, num_tmpl=num_tmpl, include_opm_inv_norm=eff_include_opm
            )
        )
        if est_bytes > max_bytes:
            return None
        h = hashlib.sha256()
        h.update(repr((static_flags, num_tmpl, has_tmpl_dgram, eff_include_opm)).encode('utf-8'))
        for scope in sorted(static_params):
            for pname in sorted(static_params[scope]):
                _hash_array_bytes(h, f'p:{scope}/{pname}', static_params[scope][pname])
        _hash_array_bytes(h, 'tpos', tmpl_feats['template_all_atom_positions'])
        _hash_array_bytes(h, 'tmask', tmpl_feats['template_all_atom_mask'])
        _hash_array_bytes(h, 'flags', flags)
        _hash_array_bytes(h, 'taatype', tmpl_feats['template_aatype'])
        _hash_array_bytes(h, 'seq_mask', seq_mask)
        _hash_array_bytes(h, 'msa_mask', msa_mask)
        _hash_array_bytes(h, 'interchain', tmpl_feats['mask_template_interchain'])
        _hash_array_bytes(h, 'res_idx', residue_index)
        _hash_array_bytes(h, 'asym_id', asym_id)
        _hash_array_bytes(h, 'entity_id', entity_id)
        _hash_array_bytes(h, 'sym_id', sym_id)
        _hash_array_bytes(h, 'offset', offset)
        if is_monomer:
            _hash_array_bytes(h, 'tpb', tmpl_feats['template_pseudo_beta'])
            _hash_array_bytes(h, 'tpbm', tmpl_feats['template_pseudo_beta_mask'])
            _hash_array_bytes(h, 'tmask1', tmpl_feats['template_mask'])
        if has_tmpl_dgram:
            _hash_array_bytes(h, 'tdgram', tmpl_feats['template_dgram'])
        l2_key = h.digest()
        with lock if lock is not None else nullcontext():
            l2_cache = self.__dict__.setdefault('_static_embed_cache', OrderedDict())
            l2_hit = _lru_cache_get(l2_cache, l2_key)
            if l2_hit is not None:
                bundle, _nbytes = l2_hit
                if l1_key is not None:
                    l1_cache = self.__dict__.setdefault('_static_embed_l1_cache', OrderedDict())
                    strong_refs = param_leaves + l1_static_arrays + l1_seq_arrays
                    _lru_cache_set(l1_cache, l1_key, (l2_key, strong_refs), max_size=max_entries * 2)
                return bundle
        if is_monomer:
            tmpl_enabled = bool(evo_cfg.template.enabled)
            jit_sig = (
                'monomer',
                int(evo_cfg.max_relative_feature),
                int(evo_cfg.pair_channel),
                int(evo_cfg.msa_channel),
                tmpl_enabled,
                evo_cfg.template.subbatch_size if tmpl_enabled else None,
                bool(evo_cfg.template.embed_torsion_angles) if tmpl_enabled else False,
                bool(evo_cfg.template.backprop_dgram) if tmpl_enabled else False,
                float(evo_cfg.template.backprop_dgram_temp).hex() if tmpl_enabled else '',
                tuple(sorted(evo_cfg.template.dgram_features.items())) if tmpl_enabled else (),
                bool(evo_cfg.template.use_template_unit_vector) if tmpl_enabled else False,
                bool(evo_cfg.template.attention.gating) if tmpl_enabled else False,
                int(evo_cfg.template.template_pair_stack.num_block) if tmpl_enabled else 0,
                bool(gc.bfloat16),
                bool(gc.zero_init),
                gc.get('subbatch_size', None),
                bool(gc.get('fast_kernels', True)),
                bool(accel.fast_kernels_enabled()),
                str(gc.get('attention_backend', '')),
                bool(gc.get('use_cueq', False)),
                self._cuda_kernel_env_identity(),
                has_tmpl_dgram,
                num_tmpl,
            )
        else:
            jit_sig = (
                int(evo_cfg.max_relative_idx),
                int(evo_cfg.max_relative_chain),
                bool(evo_cfg.use_chain_relative),
                int(evo_cfg.pair_channel),
                int(evo_cfg.msa_channel),
                int(evo_cfg.template.num_channels),
                bool(evo_cfg.template.enabled),
                tuple(sorted(evo_cfg.template.dgram_features.items())) if evo_cfg.template.enabled else (),
                bool(gc.bfloat16),
                bool(eff_include_opm),
                has_tmpl_dgram,
            )
        jit_sig += (_jax_compile_context_key(),)
        with lock if lock is not None else nullcontext():
            jit_cache = self.__dict__.setdefault('_static_embed_jit_cache', OrderedDict())
            precompute_fn = _lru_cache_get(jit_cache, jit_sig)
        if precompute_fn is None:
            if is_monomer:
                precompute_fn = af_modules.build_monomer_static_embed_precomputer(
                    copy.deepcopy(evo_cfg),
                    copy.deepcopy(gc),
                )
            else:
                precompute_fn = af_modules_multimer.build_static_embed_precomputer(
                    copy.deepcopy(evo_cfg),
                    copy.deepcopy(gc),
                    include_opm_inv_norm=eff_include_opm,
                )
            with lock if lock is not None else nullcontext():
                jit_cache = self.__dict__.setdefault('_static_embed_jit_cache', OrderedDict())
                _lru_cache_set(jit_cache, jit_sig, precompute_fn, max_size=_STATIC_EMBED_JIT_CACHE_MAX_SIZE)
        static_batch = {
            'residue_index': residue_index,
            'offset': offset,
            'asym_id': asym_id,
            'entity_id': entity_id,
            'sym_id': sym_id,
            'msa_mask': msa_mask,
            'template_aatype': tmpl_feats['template_aatype'],
            'template_all_atom_positions': tmpl_feats['template_all_atom_positions'],
            'template_all_atom_mask': tmpl_feats['template_all_atom_mask'],
            'mask_template_interchain': tmpl_feats['mask_template_interchain'],
        }
        if is_monomer:
            static_batch['seq_mask'] = seq_mask
            static_batch['template_pseudo_beta'] = tmpl_feats['template_pseudo_beta']
            static_batch['template_pseudo_beta_mask'] = tmpl_feats['template_pseudo_beta_mask']
            static_batch['template_mask'] = tmpl_feats['template_mask']
        if has_tmpl_dgram:
            static_batch['template_dgram'] = tmpl_feats['template_dgram']
        bundle = precompute_fn(static_params, static_batch)
        if not _all_concrete_leaves(bundle):
            return None
        nbytes = _static_embed_bundle_bytes(bundle)
        if nbytes > max_bytes:
            return None
        with lock if lock is not None else nullcontext():
            l2_cache = self.__dict__.setdefault('_static_embed_cache', OrderedDict())
            l1_cache = self.__dict__.setdefault('_static_embed_l1_cache', OrderedDict())
            l0_cache = self.__dict__.setdefault('_static_embed_l0_cache', OrderedDict())
            existing = _lru_cache_get(l2_cache, l2_key)
            if existing is not None:
                winning_bundle, _ = existing
                if l1_key is not None:
                    strong_refs = param_leaves + l1_static_arrays + l1_seq_arrays
                    _lru_cache_set(l1_cache, l1_key, (l2_key, strong_refs), max_size=max_entries * 2)
                return winning_bundle
            l2_cache[l2_key] = (bundle, nbytes)
            l2_cache.move_to_end(l2_key)
            total_bytes = sum(int(v[1]) for v in l2_cache.values())
            evicted_l2: set[bytes] = set()
            while l2_cache and (len(l2_cache) > max_entries or total_bytes > max_bytes):
                if len(l2_cache) == 1:
                    break
                ev_k, (_, ev_b) = l2_cache.popitem(last=False)
                total_bytes -= int(ev_b)
                evicted_l2.add(ev_k)
            self._static_embed_cache_bytes = sum(int(v[1]) for v in l2_cache.values())
            if evicted_l2:
                for k in [k for k, v in l1_cache.items() if v[0] in evicted_l2]:
                    l1_cache.pop(k, None)
                for k in [k for k, v in l0_cache.items() if v[0] in evicted_l2]:
                    l0_cache.pop(k, None)
                prep_cache = self.__dict__.get('_prepared_native_calls')
                if prep_cache:
                    for pm in [
                        pm for pm, pv in prep_cache.items()
                        if any(l2k in evicted_l2 for l2k, _ in pv.static_embed_l2_checks)
                    ]:
                        self._drop_prepared_call_locked(pm)
            if l1_key is not None:
                strong_refs = param_leaves + l1_static_arrays + l1_seq_arrays
                _lru_cache_set(l1_cache, l1_key, (l2_key, strong_refs), max_size=max_entries * 2)
        return bundle

    def _get_or_compute_state_static_embeds(
        self,
        model: str,
        state_chain_names: tuple[str, ...],
        chain_lengths: tuple[int, ...],
        sequences: Mapping[str, Array],
        atoms: Array,
        atom_mask: Array,
        flags: Array,
        residue_index: Array,
        *,
        target_flexibility: float,
        _cuda_env_id: tuple | None=None,
        _remat_id: tuple | None=None,
        return_l2_key: bool = False,
    ) -> dict[str, Array] | tuple[dict[str, Array], bytes | None] | None:
        if self.model_families[model][0] == 'monomer' or not self._static_embed_cache_active(self.model_families[model]):
            return None
        params = self.model_parameters[model]
        padded_len = sum(chain_lengths)
        runner_fn = self._alphafold_runner
        tpu_policy = _active_design_policy(getattr(self, 'tpu_runtime_policy', None))
        max_entries, _max_bytes = _static_embed_cache_limits()
        l0_key = (
            'grad_state',
            model,
            id(atoms),
            id(atom_mask),
            id(flags),
            id(residue_index),
            state_chain_names,
            chain_lengths,
            self.multi_chain_binders,
            float(target_flexibility).hex(),
            self.cyclic_offset_mode,
            id(getattr(runner_fn, '__func__', runner_fn)),
            self.attention_backend,
            self.subbatch_size,
            bool(self.use_cueq),
            bool(self.fast_kernels),
            bool(self.is_validation),
            tpu_policy,
        )
        lock = getattr(self, '_state_lock', None)
        with lock if lock is not None else nullcontext():
            l0_cache = self.__dict__.setdefault('_static_embed_l0_cache', OrderedDict())
            l0_hit = _lru_cache_get(l0_cache, l0_key)
        if l0_hit is not None:
            hit_l2_key, param_refs, absent_scopes, seq_checks, expected_flags, dev_tag, _strong_refs = l0_hit
            l0_valid = (
                _static_embed_params_match(params, param_refs, absent_scopes)
                and all(sequences.get(c) is v for c, v in seq_checks)
            )
            if l0_valid:
                live_sb = resolve_subbatch_size(4, self.subbatch_size, fast_kernels=self.fast_kernels, attention_backend=self.attention_backend)
                if getattr(runner_fn, '__func__', runner_fn) is AlphaFoldDesignModel._alphafold_runner and _cuda_env_id is not None:
                    live_runner = runner_fn(
                        self.model_families[model], live_sb,
                        _cuda_env_id=_cuda_env_id, _remat_id=_remat_id,
                    )
                else:
                    live_runner = runner_fn(self.model_families[model], live_sb)
                with _tpu_runtime_policy_context(tpu_policy):
                    _, _, live_flags = _static_embed_live_flags(
                        live_runner.config.model.embeddings_and_evoformer,
                        live_runner.config.model.global_config,
                        target_flexibility=target_flexibility,
                        cyclic_offset_mode=self.cyclic_offset_mode,
                        padded_len=padded_len,
                        chain_lengths=chain_lengths,
                        dev_tag=dev_tag,
                    )
                l0_valid = (live_flags == expected_flags)
            if l0_valid:
                with lock if lock is not None else nullcontext():
                    l2_cache = self.__dict__.setdefault('_static_embed_cache', OrderedDict())
                    l2_hit = _lru_cache_get(l2_cache, hit_l2_key)
                    if l2_hit is not None:
                        return (l2_hit[0], hit_l2_key) if return_l2_key else l2_hit[0]
                    l0_cache.pop(l0_key, None)
            else:
                with lock if lock is not None else nullcontext():
                    l0_cache.pop(l0_key, None)
        layout_info = self._static_embed_flags_layout(flags, state_chain_names, chain_lengths)
        if layout_info is None or layout_info[0]:
            return None
        _, pure_tmpl_chains, has_mixed_chain = layout_info
        raw_chain_seqs = {c: sequences[c] for c in state_chain_names}
        ctx = self._static_embed_context(
            model,
            target_flexibility=target_flexibility,
            cyclic_offset_mode=self.cyclic_offset_mode,
            padded_len=padded_len,
            chain_lengths=chain_lengths,
        )
        if ctx is None:
            return None
        _static_params, param_leaves, param_refs, absent_scopes, _evo_cfg, _gc, _inc_opm, _cuda_opm, static_flags, dev_tag = ctx
        l1_seq_arrays = tuple(raw_chain_seqs[c] for c in pure_tmpl_chains)
        fast_l1_key = None
        if not has_mixed_chain and _is_cacheable_static_arrays(l1_seq_arrays) and _is_cacheable_static_arrays((atoms, atom_mask, flags, residue_index)):
            fast_l1_key = (
                'grad_state',
                model,
                state_chain_names,
                self.multi_chain_binders,
                tuple(id(a) for a in param_leaves),
                tuple(sorted(absent_scopes)),
                tuple(id(a) for a in (atoms, atom_mask, flags, residue_index)),
                tuple(id(a) for a in l1_seq_arrays),
                static_flags,
            )
            with lock if lock is not None else nullcontext():
                l1_cache = self.__dict__.setdefault('_static_embed_l1_cache', OrderedDict())
                hit = _lru_cache_get(l1_cache, fast_l1_key)
                if hit is not None:
                    hit_l2_key, _strong_refs = hit
                    l2_cache = self.__dict__.setdefault('_static_embed_cache', OrderedDict())
                    l2_hit = _lru_cache_get(l2_cache, hit_l2_key)
                    if l2_hit is not None:
                        l0_cache = self.__dict__.setdefault('_static_embed_l0_cache', OrderedDict())
                        seq_checks = tuple((c, raw_chain_seqs[c]) for c in pure_tmpl_chains)
                        _lru_cache_set(
                            l0_cache,
                            l0_key,
                            (hit_l2_key, param_refs, absent_scopes, seq_checks, static_flags, dev_tag, _strong_refs),
                            max_size=max_entries * 2,
                        )
                        return (l2_hit[0], hit_l2_key) if return_l2_key else l2_hit[0]
                    l1_cache.pop(fast_l1_key, None)
        seq_arr = jnp.concatenate([sequences[c] for c in state_chain_names], axis=0)
        asym_id = residue_chain_ids(chain_lengths)
        entity_id = residue_entity_ids(state_chain_names, chain_lengths, self.multi_chain_binders)
        seq_mask = real_residue_weights(flags)
        bundle = self._get_or_compute_static_embeds(
            model,
            chain_names=state_chain_names,
            chain_lengths=chain_lengths,
            sequence=seq_arr,
            atoms=atoms,
            atom_mask=atom_mask,
            flags=flags,
            residue_index=residue_index,
            asym_id=asym_id,
            entity_id=entity_id,
            seq_mask=seq_mask,
            target_flexibility=target_flexibility,
            cyclic_offset_mode=self.cyclic_offset_mode,
            raw_chain_seqs=raw_chain_seqs,
            layout_tag='grad_full',
            _ctx=ctx,
        )
        bound_l2_key = None
        if bundle is not None:
            with lock if lock is not None else nullcontext():
                l2_cache = self.__dict__.setdefault('_static_embed_cache', OrderedDict())
                bound_l2_key = next((k for k, v in reversed(l2_cache.items()) if v[0] is bundle), None)
                if bound_l2_key is not None and fast_l1_key is not None:
                    l1_cache = self.__dict__.setdefault('_static_embed_l1_cache', OrderedDict())
                    l0_cache = self.__dict__.setdefault('_static_embed_l0_cache', OrderedDict())
                    strong_refs = param_leaves + (atoms, atom_mask, flags, residue_index) + l1_seq_arrays
                    seq_checks = tuple((c, raw_chain_seqs[c]) for c in pure_tmpl_chains)
                    _lru_cache_set(l1_cache, fast_l1_key, (bound_l2_key, strong_refs), max_size=max_entries * 2)
                    _lru_cache_set(
                        l0_cache,
                        l0_key,
                        (bound_l2_key, param_refs, absent_scopes, seq_checks, static_flags, dev_tag, strong_refs),
                        max_size=max_entries * 2,
                    )
        if bundle is None:
            return None
        return (bundle, bound_l2_key) if return_l2_key else bundle

    def _tpu_prepared_env_snapshot(self) -> tuple:
        return (
            _tpu_kernel_env_identity(),
            self._cuda_kernel_env_identity(),
            self._grad_remat_identity(),
            _jax_compile_context_key(),
            bool(af_utils.bf16_pair_output_env_enabled()),
            bool(_fence_every_step_enabled()),
            bool(static_embed_cache_enabled()),
            bool(_prepared_dispatch_enabled()),
            os.environ.get('BC2_TPU_STOP_GRAD_PARAMS', '').strip().lower() or None,
            os.environ.get('BC2_TPU_DESIGN_TEMPLATE_HOIST', '').strip().lower() or None,
            os.environ.get('BC2_STATIC_PACK_CACHE', '').strip().lower() or None,
            os.environ.get('BC2_TPU_LN_PROJ_BIAS_PASSTHROUGH', '').strip().lower() or None,
            kernel_env('TC2_METAL_LENGTH_BUCKET_SIZE', '').strip().lower() or None,
            bool(metal_engine.is_metal_backend()),
        )

    def _prepared_attr_snapshot(self, model: str) -> tuple:
        return (
            self.model_families.get(model),
            bool(self.fast_kernels),
            bool(getattr(self, 'bfloat16', True)),
            bool(getattr(self, 'use_cueq', False)),
            bool(getattr(self, 'use_remat', True)),
            getattr(self, 'remat_policy', None),
            getattr(self, 'tpu_remat_policy', None),
            getattr(self, 'tpu_runtime_policy', None),
            _active_design_policy(getattr(self, 'tpu_runtime_policy', None)),
            getattr(self, 'tpu_kernel_config', ()),
            self.attention_backend,
            getattr(self, 'requested_attention_backend', self.attention_backend),
            self.subbatch_size,
            self.length_bucket_size,
            self.target_pad_length,
            getattr(self, 'target_chain', None),
            self.multi_chain_binders,
            self.cyclic_offset_mode,
            self.num_recycle,
            self.target_flexibility,
            self.large_complex_initialization,
            bool(self.dropout),
            bool(self.is_validation),
            getattr(self, 'variable_length', None),
            id(self.amino_acid_bias),
            bool(getattr(self, '_remat_forced', False)),
        )

    def _tpu_prepared_method_refs(self) -> tuple:
        return (
            getattr(self._alphafold_runner, '__func__', self._alphafold_runner),
            getattr(self._widest_shard_that_fits, '__func__', self._widest_shard_that_fits),
            getattr(self._compiled_sequence_gradients, '__func__', self._compiled_sequence_gradients),
            getattr(self._pack_gradient_inputs, '__func__', self._pack_gradient_inputs),
            getattr(self._grad_compile_cache_key, '__func__', self._grad_compile_cache_key),
            getattr(self._grad_remat_identity, '__func__', self._grad_remat_identity),
            getattr(self._effective_length_bucket_size, '__func__', self._effective_length_bucket_size),
            getattr(self._cached_sm90_tri_attn_layout, '__func__', self._cached_sm90_tri_attn_layout),
        )

    def _drop_prepared_grad_dispatch_locked(self, prep_key: tuple, expected: _PreparedGradDispatch | None = None) -> None:
        cache = self.__dict__.setdefault('_prepared_grad_dispatches', OrderedDict())
        cur = cache.get(prep_key)
        if cur is not None and (expected is None or cur is expected):
            cache.pop(prep_key, None)
            stats = self.__dict__.setdefault('_prepared_dispatch_stats', {'hits': 0, 'misses': 0, 'invalidations': 0})
            stats['invalidations'] = stats.get('invalidations', 0) + 1

    def _bump_prepared_stat(self, field: str) -> None:
        lock = getattr(self, '_state_lock', None)
        with lock if lock is not None else nullcontext():
            stats = self.__dict__.setdefault('_prepared_dispatch_stats', {'hits': 0, 'misses': 0, 'invalidations': 0})
            stats[field] = stats.get(field, 0) + 1

    def _record_prepared_grad_dispatch(
        self,
        *,
        model: str,
        model_family: tuple,
        call_key: Array,
        max_raw_state_len: int,
        effective_bucket_size: int,
        protein_states: ProteinStates,
        losses_raw: dict[str, DesignLoss],
        state_names: dict[str, str],
        chain_names: dict[str, str],
        metric_source_names: dict[str, str],
        state_source_names: dict[str, str],
        chain_source_names: dict[str, str],
        complex_shapes: tuple,
        shared_chain_names: tuple[str, ...],
        state_templates: dict[str, dict[str, Array]],
        state_kv_perms: dict[str, Array],
        state_static_embed_l2_keys: dict[str, bytes],
        hoisted_design_templates: dict[str, dict] | None,
        frozen_interfaces: dict[str, dict[str, Array]],
        weights: dict[str, Array],
        norm_scalars: tuple,
        static_embed_ctx,
        pure_tmpl_chain_seqs: tuple[tuple[str, str, object], ...],
        grad_compile_key: tuple,
        grad_exec_key: tuple,
        exec_fence_key: tuple,
        grad_token: tuple[Callable, int] | None,
        grad_entry: '_CompiledGradEntry',
        grad_record: ExecutedGraphRecord,
        executable: Callable,
        jax_compile_ctx: tuple,
        fused_update: _FusedUpdate | None,
        has_kv_perm_state: bool,
        has_static_embeds: bool,
        design_hoist_active: bool,
    ) -> None:
        if not _prepared_dispatch_enabled() or design_hoist_active:
            # Bypass prepared dispatch when template hoist is active so hoisted
            # monomer/template caches are always revalidated cleanly.
            return
        stages = getattr(jax, 'stages', None)
        compiled_cls = getattr(stages, 'Compiled', None) if stages is not None else None
        if compiled_cls is not None and isinstance(executable, compiled_cls):
            return
        if grad_entry is None or not grad_entry.fenced:
            return
        if isinstance(call_key, jax.core.Tracer):
            return
        if has_static_embeds and (
            static_embed_ctx is None
            or len(state_static_embed_l2_keys) != len(complex_shapes)
            or any(k is None for k in state_static_embed_l2_keys.values())
        ):
            return
        raw_state_keys = tuple(protein_states.keys())
        raw_chain_keys_by_state: list[tuple[str, ...]] = []
        raw_chain_lengths_by_state: list[tuple[int, ...]] = []
        raw_static_arrays: list[object] = []
        raw_shared_chain_sources: list[tuple[str, str, str]] = []
        raw_seq_arrays: list[object] = []
        seen_canon: set[str] = set()
        for s_name in raw_state_keys:
            comp = protein_states[s_name]
            c_keys = tuple(comp.keys())
            raw_chain_keys_by_state.append(c_keys)
            raw_chain_lengths_by_state.append(tuple(len(comp[c]) for c in c_keys))
            for c in c_keys:
                p = comp[c]
                raw_static_arrays.extend((p.atoms, p.atom_mask, p.flags, p.residue_index))
                canon_c = chain_names[c]
                if canon_c not in seen_canon:
                    seen_canon.add(canon_c)
                    raw_shared_chain_sources.append((canon_c, s_name, c))
                    raw_seq_arrays.append(p.sequence)
        if not _is_cacheable_static_arrays(raw_static_arrays):
            return
        if any(not _is_concrete_array(seq) for seq in raw_seq_arrays):
            return
        loss_keys = tuple(losses_raw.keys())
        loss_renamed_keys = tuple(renamed_loss_name(k, state_names) for k in loss_keys)
        loss_entries_sig = tuple((losses_raw[k].function, losses_raw[k].required_states, losses_raw[k].interface_mask) for k in loss_keys)
        loss_partial_checks = []
        for k in loss_keys:
            ok, checks = _snapshot_loss_partial_checks(losses_raw[k].function)
            if not ok:
                return
            loss_partial_checks.extend(checks)
        loss_weights_raw = tuple((type(losses_raw[k].weight), _scalar_cache_key_val(losses_raw[k].weight)) for k in loss_keys)
        weights_sigs = tuple(_array_signature(weights[rk]) for rk in loss_renamed_keys)
        raw_seq_sigs = tuple(_array_signature(seq) for seq in raw_seq_arrays)
        scalar_sigs = tuple(_array_signature(s) for s in norm_scalars)
        true_lengths_by_state: dict[str, tuple[int, ...]] = {}
        real_positions_by_state: dict[str, Array] = {}
        for canonical_state, canonical_chains, chain_lengths in complex_shapes:
            s_orig = state_source_names[canonical_state]
            src_chains = tuple(chain_source_names[name] for name in canonical_chains)
            true_lens = tuple(len(protein_states[s_orig][name]) for name in src_chains)
            true_lengths_by_state[canonical_state] = true_lens
            if chain_lengths != true_lens:
                real_positions_by_state[canonical_state] = real_residue_positions(chain_lengths, true_lens)
        if fused_update is not None:
            opt_leaves, opt_treedef = jax.tree_util.tree_flatten(fused_update.state)
            if any(isinstance(leaf, jax.core.Tracer) for leaf in opt_leaves):
                return
            opt_state_sigs = tuple(_array_signature(leaf) for leaf in opt_leaves)
            fused_fn = fused_update.update
            fused_chains = fused_update.chains
            fused_masks = dict(fused_update.masks)
            fused_mask_refs = tuple(fused_masks.values())
        else:
            opt_treedef = None
            opt_state_sigs = None
            fused_fn = None
            fused_chains = None
            fused_masks = None
            fused_mask_refs = ()
        if static_embed_ctx is not None:
            _sp, param_leaves, param_refs, absent_scopes, _evo_cfg, _gc, _inc_opm, _cuda_opm, static_flags, dev_tag = static_embed_ctx
        else:
            param_leaves = ()
            param_refs = ()
            absent_scopes = frozenset()
            static_flags = None
            dev_tag = ''
        interface_refs = tuple(losses_raw[k].interface_mask for k in loss_keys if losses_raw[k].interface_mask is not None)
        tmpl_seq_refs = tuple(seq for _, _, seq in pure_tmpl_chain_seqs)
        strong_refs = tuple(raw_static_arrays) + param_leaves + tmpl_seq_refs + interface_refs + fused_mask_refs + ((self.amino_acid_bias,) if self.amino_acid_bias is not None else ())
        prep_key = (model, fused_update is not None)
        prep = _PreparedGradDispatch(
            model=model,
            model_family=model_family,
            executable=executable,
            grad_entry=grad_entry,
            grad_record=grad_record,
            grad_compile_key=grad_compile_key,
            grad_exec_key=grad_exec_key,
            exec_fence_key=exec_fence_key,
            grad_token=grad_token,
            jax_compile_context=jax_compile_ctx,
            env_snapshot=self._tpu_prepared_env_snapshot(),
            attr_snapshot=self._prepared_attr_snapshot(model),
            method_refs=self._tpu_prepared_method_refs(),
            tpu_policy=_active_design_policy(getattr(self, 'tpu_runtime_policy', None)),
            param_root=self.model_parameters[model],
            param_tree_sig=self._param_tree_sigs.get(model),
            param_tree_bytes=float(getattr(self, '_param_tree_bytes', {}).get(model, 0.0)),
            static_embed_param_refs=param_refs,
            static_embed_absent_scopes=absent_scopes,
            static_embed_flags=static_flags,
            static_embed_dev_tag=dev_tag,
            pure_tmpl_chain_seqs=pure_tmpl_chain_seqs,
            raw_state_keys=raw_state_keys,
            raw_chain_keys_by_state=tuple(raw_chain_keys_by_state),
            raw_chain_lengths_by_state=tuple(raw_chain_lengths_by_state),
            raw_static_arrays=tuple(raw_static_arrays),
            raw_shared_chain_sources=tuple(raw_shared_chain_sources),
            raw_seq_sigs=raw_seq_sigs,
            complex_shapes=complex_shapes,
            shared_chain_names=shared_chain_names,
            state_source_names=state_source_names,
            chain_source_names=chain_source_names,
            metric_source_names=metric_source_names,
            true_lengths_by_state=true_lengths_by_state,
            real_positions_by_state=real_positions_by_state,
            state_templates=state_templates,
            state_kv_perms=state_kv_perms,
            state_static_embed_l2_keys=dict(state_static_embed_l2_keys),
            hoisted_design_templates=None,
            frozen_interfaces=frozen_interfaces,
            loss_keys=loss_keys,
            loss_renamed_keys=loss_renamed_keys,
            loss_entries_sig=loss_entries_sig,
            loss_partial_checks=tuple(loss_partial_checks),
            loss_weights_raw=loss_weights_raw,
            weights=weights,
            weights_sigs=weights_sigs,
            scalar_sigs=scalar_sigs,
            call_key_sig=_array_signature(call_key),
            max_raw_state_len=int(max_raw_state_len),
            effective_bucket_size=int(effective_bucket_size),
            has_kv_perm_state=has_kv_perm_state,
            has_static_embeds=has_static_embeds,
            design_hoist_active=False,
            has_fused_update=(fused_update is not None),
            fused_update_fn=fused_fn,
            fused_chains=fused_chains,
            fused_masks=fused_masks,
            opt_state_treedef=opt_treedef,
            opt_state_sigs=opt_state_sigs,
            strong_refs=strong_refs,
        )
        lock = getattr(self, '_state_lock', None)
        with lock if lock is not None else nullcontext():
            cache = self.__dict__.setdefault('_prepared_grad_dispatches', OrderedDict())
            _lru_cache_set(cache, prep_key, prep, max_size=_PREPARED_GRAD_DISPATCH_MAX_ENTRIES)

    def _try_run_prepared_grad_dispatch(
        self,
        *,
        model: str,
        call_key: Array,
        protein_states: ProteinStates,
        losses: dict[str, DesignLoss],
        reference_predictions: StructurePredictions | None,
        dropout,
        softmax_weight,
        one_hot_weight,
        temperature,
        logit_scale,
        fused_update: _FusedUpdate | None,
    ):
        """Attempt prepared host dispatch over ordinary jax.jit. Returns result tuple or None on miss."""
        if reference_predictions is not None or not _prepared_dispatch_enabled():
            return None
        prep_key = (model, fused_update is not None)
        lock = getattr(self, '_state_lock', None)
        with lock if lock is not None else nullcontext():
            cache = self.__dict__.setdefault('_prepared_grad_dispatches', OrderedDict())
            prep = _lru_cache_get(cache, prep_key)
        if prep is None or prep.design_hoist_active:
            return None
        if isinstance(call_key, jax.core.Tracer) or _array_signature(call_key) != prep.call_key_sig:
            return None
        env_now = self._tpu_prepared_env_snapshot()
        attr_now = self._prepared_attr_snapshot(model)
        method_now = self._tpu_prepared_method_refs()
        if (
            env_now != prep.env_snapshot
            or attr_now != prep.attr_snapshot
            or method_now != prep.method_refs
            or self._effective_length_bucket_size(prep.max_raw_state_len) != prep.effective_bucket_size
        ):
            with lock if lock is not None else nullcontext():
                self._drop_prepared_grad_dispatch_locked(prep_key, prep)
            return None
        params_root = self.model_parameters.get(model)
        if (
            params_root is not prep.param_root
            or self._param_tree_sigs.get(model) != prep.param_tree_sig
            or float(getattr(self, '_param_tree_bytes', {}).get(model, 0.0)) != prep.param_tree_bytes
        ):
            with lock if lock is not None else nullcontext():
                self._drop_prepared_grad_dispatch_locked(prep_key, prep)
            return None
        if prep.static_embed_param_refs and not _static_embed_params_match(
            params_root, prep.static_embed_param_refs, prep.static_embed_absent_scopes
        ):
            with lock if lock is not None else nullcontext():
                self._drop_prepared_grad_dispatch_locked(prep_key, prep)
            return None
        if tuple(protein_states.keys()) != prep.raw_state_keys:
            return None
        static_idx = 0
        for s_name, exp_c_keys, exp_c_lens in zip(prep.raw_state_keys, prep.raw_chain_keys_by_state, prep.raw_chain_lengths_by_state):
            comp = protein_states[s_name]
            if tuple(comp.keys()) != exp_c_keys:
                return None
            for c_name, exp_len in zip(exp_c_keys, exp_c_lens):
                p = comp[c_name]
                if len(p) != exp_len:
                    return None
                if (
                    p.atoms is not prep.raw_static_arrays[static_idx]
                    or p.atom_mask is not prep.raw_static_arrays[static_idx + 1]
                    or p.flags is not prep.raw_static_arrays[static_idx + 2]
                    or p.residue_index is not prep.raw_static_arrays[static_idx + 3]
                ):
                    return None
                static_idx += 4
        if tuple(losses.keys()) != prep.loss_keys:
            return None
        for k, (exp_fn, exp_req, exp_mask) in zip(prep.loss_keys, prep.loss_entries_sig):
            entry = losses[k]
            if entry.function is not exp_fn or entry.required_states != exp_req or entry.interface_mask is not exp_mask:
                return None
        if not _tpu_loss_partial_checks_match(prep.loss_partial_checks):
            with lock if lock is not None else nullcontext():
                self._drop_prepared_grad_dispatch_locked(prep_key, prep)
            return None
        if prep.pure_tmpl_chain_seqs:
            for s_name, c_name, exp_seq in prep.pure_tmpl_chain_seqs:
                if protein_states[s_name][c_name].sequence is not exp_seq:
                    return None
        raw_seqs = []
        for (canon_c, s_name, c_name), exp_sig in zip(prep.raw_shared_chain_sources, prep.raw_seq_sigs):
            seq = protein_states[s_name][c_name].sequence
            if isinstance(seq, jax.core.Tracer) or _array_signature(seq) != exp_sig:
                return None
            raw_seqs.append((canon_c, seq))
        norm_scalars = (
            self._norm_dyn_scalar(dropout),
            self._norm_dyn_scalar(softmax_weight),
            self._norm_dyn_scalar(one_hot_weight),
            self._norm_dyn_scalar(temperature),
            self._norm_dyn_scalar(logit_scale),
        )
        for s_val, exp_sig in zip(norm_scalars, prep.scalar_sigs):
            if isinstance(s_val, jax.core.Tracer) or _array_signature(s_val) != exp_sig:
                return None
        if fused_update is not None:
            if fused_update.update is not prep.fused_update_fn or fused_update.chains != prep.fused_chains:
                return None
            if set(fused_update.masks.keys()) != set(prep.fused_masks.keys()):
                return None
            for m_k, exp_m in prep.fused_masks.items():
                if fused_update.masks[m_k] is not exp_m:
                    return None
            opt_leaves, opt_treedef = jax.tree_util.tree_flatten(fused_update.state)
            if opt_treedef != prep.opt_state_treedef or len(opt_leaves) != len(prep.opt_state_sigs):
                return None
            for leaf, exp_sig in zip(opt_leaves, prep.opt_state_sigs):
                if isinstance(leaf, jax.core.Tracer) or _array_signature(leaf) != exp_sig:
                    return None
        with lock if lock is not None else nullcontext():
            cur_entry = self._compiled_grad_exec_keys.get(prep.grad_exec_key)
            fence_tokens = self.__dict__.setdefault('_grad_fence_tokens', {})
            valid = (
                cur_entry is prep.grad_entry
                and prep.grad_entry.fenced
                and prep.exec_fence_key in self.executed_lengths
                and (not self._grad_cache_tracks_generations() or prep.grad_token is not None)
                and (prep.grad_token is None or self._tokens_match(fence_tokens.get(prep.exec_fence_key), prep.grad_token))
                and self._grad_token_valid_locked(prep.grad_compile_key, prep.grad_token)
                and _cached_admission_allowed(
                    prep.grad_entry.record,
                    prep.grad_entry.admission,
                    prep.grad_entry.admitted_with_override,
                    on_tpu=_default_backend_is_tpu_fail_closed(),
                )
            )
            if not valid:
                self._drop_prepared_grad_dispatch_locked(prep_key, prep)
                return None
        cur_weights_raw = tuple((type(losses[k].weight), _scalar_cache_key_val(losses[k].weight)) for k in prep.loss_keys)
        if cur_weights_raw == prep.loss_weights_raw:
            weights = prep.weights
        else:
            weights = {}
            for k, rk, exp_sig in zip(prep.loss_keys, prep.loss_renamed_keys, prep.weights_sigs):
                w_raw = losses[k].weight
                w_arr = self._cached_device_scalar(w_raw, dtype=jnp.float32) if type(w_raw) in (bool, int, float) else jnp.asarray(w_raw, dtype=jnp.float32)
                if _array_signature(w_arr) != exp_sig:
                    return None
                weights[rk] = w_arr
        shared_chain_lengths = {}
        for _, canonical_chains, chain_lengths in prep.complex_shapes:
            for c_name, c_len in zip(canonical_chains, chain_lengths):
                shared_chain_lengths[c_name] = c_len
        sequences: dict[str, Array] = {}
        for canon_c, seq in raw_seqs:
            target_len = shared_chain_lengths[canon_c]
            pad_amt = target_len - int(seq.shape[0])
            sequences[canon_c] = jnp.pad(seq, ((0, pad_amt), (0, 0))) if pad_amt > 0 else seq
        state_static_embeds: dict[str, dict[str, Array]] | None = None
        if prep.has_static_embeds:
            resolved_static: dict[str, dict[str, Array]] = {}
            with lock if lock is not None else nullcontext():
                l2_cache = self.__dict__.setdefault('_static_embed_cache', OrderedDict())
                for s_name, l2_key in prep.state_static_embed_l2_keys.items():
                    l2_hit = _lru_cache_get(l2_cache, l2_key)
                    if l2_hit is None:
                        self._drop_prepared_grad_dispatch_locked(prep_key, prep)
                        return None
                    resolved_static[s_name] = l2_hit[0]
            state_static_embeds = resolved_static
        # Ordinary jax.jit dispatch (never AOT Compiled executable) with dynamic static_embeds operand.
        gradient_arguments = (
            params_root,
            call_key,
            sequences,
            prep.state_templates,
            {},
            weights,
            prep.frozen_interfaces,
            *norm_scalars,
        )
        if prep.has_kv_perm_state:
            gradient_arguments = gradient_arguments + (prep.state_kv_perms,)
        if prep.has_static_embeds:
            gradient_arguments = gradient_arguments + (state_static_embeds,)
        if fused_update is not None:
            gradient_arguments = gradient_arguments + (fused_update,)
        try:
            (design_loss, prediction_arrays), shared_chain_gradients = prep.executable(*gradient_arguments)
            if _fence_every_step_enabled():
                jax.block_until_ready(((design_loss, prediction_arrays), shared_chain_gradients))
        except Exception as exc:
            with lock if lock is not None else nullcontext():
                self._drop_prepared_grad_dispatch_locked(prep_key, prep)
                exec_map = getattr(self._compiled_grad_exec_keys, 'compiled_functions', None)
                if exec_map is not None:
                    exec_map.pop(prep.grad_exec_key, None)
            if is_out_of_memory(exc):
                with lock if lock is not None else nullcontext():
                    self._invalidate_grad_exec_token_locked(prep.grad_exec_key, prep.exec_fence_key, prep.grad_token)
                return None
            raise
        with lock if lock is not None else nullcontext():
            self._install_grad_record(prep.grad_record)
            stats = self.__dict__.setdefault('_prepared_dispatch_stats', {'hits': 0, 'misses': 0, 'invalidations': 0})
            stats['hits'] = stats.get('hits', 0) + 1
        predictions: StructurePredictions = {}
        for canonical_state, canonical_chains, chain_lengths in prep.complex_shapes:
            state_name = prep.state_source_names[canonical_state]
            source_chains = tuple(prep.chain_source_names[name] for name in canonical_chains)
            positions, mask, metrics = prediction_arrays[canonical_state]
            true_lengths = prep.true_lengths_by_state[canonical_state]
            renamed_metrics = {prep.metric_source_names.get(name, name): value for name, value in metrics.items()}
            if self.fast_kernels:
                predictions[state_name] = _LazyStructurePrediction.from_padded(protein_states[state_name], source_chains, canonical_chains, chain_lengths, true_lengths, positions, mask, renamed_metrics)
            else:
                predicted_chain_arrays = split_residue_arrays_by_chain(canonical_chains, chain_lengths, atoms=positions, atom_mask=mask)
                predicted_complex = {name: protein_states[state_name][name].replace(**{field: value[:true_length] for field, value in predicted_chain_arrays[canonical_chain].items()}) for name, canonical_chain, true_length in zip(source_chains, canonical_chains, true_lengths)}
                predictions[state_name] = StructurePrediction(protein_complex=predicted_complex, metrics=trim_padded_metrics(renamed_metrics, prep.real_positions_by_state[canonical_state]) if chain_lengths != true_lengths else renamed_metrics)
        if fused_update is not None:
            return predictions, shared_chain_gradients, design_loss
        orig_shared = {c_name: protein_states[s_name][c_name] for _, s_name, c_name in prep.raw_shared_chain_sources}
        seq_grads = {
            prep.chain_source_names[name]: (
                shared_chain_gradients[name][:len(orig_shared[prep.chain_source_names[name]])]
                if name in shared_chain_gradients
                else jnp.zeros_like(orig_shared[prep.chain_source_names[name]].sequence)
            )
            for name in prep.shared_chain_names
        }
        return predictions, seq_grads, design_loss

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
        has_static_embeds: bool | None = None,
        has_native_trunk: bool | None = None,
        has_trunk_slabs: bool = False,
    ) -> tuple:
        use_static_embeds = (
            self._static_embed_cache_active(self.model_families[model])
            if has_static_embeds is None
            else bool(has_static_embeds)
        )
        use_native_trunk = (
            bool(
                self.fast_kernels
                and not has_trunk_slabs
                and self._native_trunk_model_eligible(
                    model,
                    require_bwd=False,
                    complex_shapes=(('', (), (padded_residue_count,)),) if padded_residue_count else (),
                )[0]
            )
            if has_native_trunk is None
            else bool(has_native_trunk)
        )
        key = (self.model_families[model], padded_residue_count, self.multi_chain_binders, num_recycle, target_flexibility, large_complex_initialization, self.fast_kernels, self.is_validation, bool(static_no_dropout), getattr(self, 'tpu_kernel_config', ()), _tpu_kernel_env_identity(), bool(getattr(self, 'bfloat16', True)), self._cuda_kernel_env_identity(), af_utils.bf16_pair_output_env_enabled(), bool(contiguous_prefix_mask), bool(tri_attn_kv_perm_enabled), use_static_embeds, use_native_trunk, _jax_compile_context_key())
        return key + (('trunk_slabs',),) if has_trunk_slabs else key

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
        has_static_embeds: bool | None = None,
        has_native_trunk: bool | None = None,
        has_trunk_slabs: bool = False,
    ) -> tuple:
        use_static_embeds = (
            self._static_embed_cache_active(self.model_families[model])
            if has_static_embeds is None
            else bool(has_static_embeds)
        )
        use_native_trunk = (
            bool(
                self.fast_kernels
                and not has_trunk_slabs
                and self._native_trunk_model_eligible(
                    model,
                    require_bwd=False,
                    complex_shapes=(('', (), (padded_residue_count,)),) if padded_residue_count else (),
                )[0]
            )
            if has_native_trunk is None
            else bool(has_native_trunk)
        )
        if subbatch_size == 'auto':
            base_key = self._prediction_base_shape_key(model, padded_residue_count, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization, static_no_dropout=static_no_dropout, contiguous_prefix_mask=contiguous_prefix_mask, tri_attn_kv_perm_enabled=tri_attn_kv_perm_enabled, has_static_embeds=use_static_embeds, has_native_trunk=use_native_trunk, has_trunk_slabs=has_trunk_slabs)
            learned = getattr(self, 'prediction_shape_subbatch', {})
            if base_key in learned:
                subbatch = learned[base_key]
            else:
                subbatch = resolve_subbatch_size(padded_residue_count, self.subbatch_size, fast_kernels=self.fast_kernels, attention_backend=attention_backend or self.attention_backend, is_inference=True)
        else:
            subbatch = subbatch_size
        eff_backend = attention_backend or self.attention_backend
        key = (self.model_families[model], padded_residue_count, subbatch, self.multi_chain_binders, num_recycle, target_flexibility, large_complex_initialization, self.fast_kernels, self.is_validation, bool(static_no_dropout), getattr(self, 'tpu_kernel_config', ()), _tpu_kernel_env_identity(), bool(getattr(self, 'bfloat16', True)), eff_backend, tri_attn_override, self._cuda_kernel_env_identity(), af_utils.bf16_pair_output_env_enabled(), bool(contiguous_prefix_mask), bool(tri_attn_kv_perm_enabled), use_static_embeds, use_native_trunk, _jax_compile_context_key())
        return key + (('trunk_slabs',),) if has_trunk_slabs else key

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
        has_native_trunk = bool(
            self.fast_kernels
            and not self._use_metal_dispatch()
            and self._native_trunk_model_eligible(
                model,
                require_bwd=False,
                complex_shapes=(('', (), (padded_residue_count,)),) if padded_residue_count else (),
            )[0]
        )
        with self._state_lock:
            nr = self.num_recycle if num_recycle is None else num_recycle
            tf = self.target_flexibility if target_flexibility is None else target_flexibility
            lci = self.large_complex_initialization if large_complex_initialization is None else large_complex_initialization
            static_no_dropout = self._static_no_dropout(dropout)
            base_key = self._prediction_base_shape_key(
                model, padded_residue_count,
                num_recycle=nr, target_flexibility=tf,
                large_complex_initialization=lci, static_no_dropout=static_no_dropout,
                has_trunk_slabs=self._use_metal_dispatch() and self._metal_trunk_slabs_active(
                    self.model_families[model], is_validation=self.is_validation, num_recycle=nr,
                ),
                has_native_trunk=has_native_trunk,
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
        has_native_trunk = bool(
            self.fast_kernels
            and not self._use_metal_dispatch()
            and self._native_trunk_model_eligible(
                model_name,
                require_bwd=False,
                complex_shapes=(('', (), (padded_len,)),) if padded_len else (),
            )[0]
        )

        def _probe() -> bool:
            nr = cfg[0] if cfg is not None else self.num_recycle
            tf = cfg[1] if cfg is not None else self.target_flexibility
            lci = cfg[2] if cfg is not None else self.large_complex_initialization
            static_no_dropout = self._static_no_dropout(None)
            base_key = self._prediction_base_shape_key(
                model_name, padded_len,
                num_recycle=nr, target_flexibility=tf,
                large_complex_initialization=lci, static_no_dropout=static_no_dropout,
                has_trunk_slabs=self._use_metal_dispatch() and self._metal_trunk_slabs_active(
                    self.model_families[model_name], is_validation=self.is_validation, num_recycle=nr,
                ),
                has_native_trunk=has_native_trunk,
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
                from bindcraft import _tpu_val_template
                with _tpu_val_template.design_grad_template_hoist_context(False):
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

    def _alphafold_runner(self, model_family: tuple, subbatch_size: int | None, attention_backend: str | None=None, *, intermediate_recycle: bool=False, is_validation: bool | None=None, empty_extra_msa: bool | None=None, static_no_dropout: bool | None=None, contiguous_prefix_mask: bool=False, tri_attn_kv_perm_enabled: bool=False, force_full_remat: bool=False, tpu_remat_override: str | None=None, multi_state_budget_key: tuple=(), _cuda_env_id: tuple | None=None, _remat_id: tuple | None=None) -> af_model.RunModel:
        attention_backend = attention_backend or self.attention_backend
        validation_mode = self.is_validation if is_validation is None else bool(is_validation)
        # AlphaFoldDesignModel always feeds alphafold_input_features(), whose extra_msa_mask is all-zero.
        skip_empty_extra = self.fast_kernels if empty_extra_msa is None else bool(empty_extra_msa)
        if static_no_dropout is None:
            use_static_no_dropout = self._static_no_dropout(is_validation=validation_mode)
        else:
            use_static_no_dropout = bool(static_no_dropout and self.fast_kernels and validation_mode)
        effective_remat = False if intermediate_recycle else self.use_remat
        model_name = self.model_family_models[model_family]
        use_multimer = 'multimer' in model_name
        if (validation_mode and not use_multimer and not getattr(self, '_remat_forced', False)
                and _default_backend_is_tpu_fail_closed()):
            effective_remat = False
        tpu_remat_policy = self._effective_tpu_remat_policy(tpu_remat_override)
        use_bfloat16 = bool(getattr(self, 'bfloat16', True))
        tpu_env_identity = _tpu_kernel_env_identity()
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
        cuda_env_id = self._cuda_kernel_env_identity() if _cuda_env_id is None else _cuda_env_id
        remat_identity = (
            (self._grad_remat_identity(_cuda_env_id=cuda_env_id) if _remat_id is None else _remat_id)
            if (effective_remat and not validation_mode)
            else None
        )
        bf16_pair_output = af_utils.bf16_pair_output_env_enabled()
        monomer_tmpl_hoist = model_family[0] == 'monomer' and af_modules.static_monomer_relpos_enabled()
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
            cuda_env_id,
            tpu_env_identity,
            use_bfloat16,
            remat_identity,
            cuda_remat_mode,
            bf16_pair_output,
            bool(contiguous_prefix_mask),
            bool(tri_attn_kv_perm_enabled),
            monomer_tmpl_hoist,
            tuple(multi_state_budget_key),
        )
        with self._state_lock:
            alphafold_runner = self.alphafold_runners.get(runner_key)
        if alphafold_runner is None:
            model_config = copy.deepcopy(af_config.model_config(model_name))
            model_config.model.global_config.use_dgram = False
            model_config.model.global_config.use_remat = effective_remat
            model_config.model.global_config.tpu_remat_policy = tpu_remat_policy
            model_config.model.global_config.tpu_remat_w3_tiers = getattr(
                getattr(self, 'tpu_runtime_policy', None), 'tpu_remat_w3_tiers', None)
            model_config.model.global_config.cuda_remat_mode = cuda_remat_mode
            model_config.model.global_config.cuda_remat_tail_blocks = cuda_remat_tail_blocks
            model_config.model.global_config.cuda_remat_prevent_cse = cuda_remat_prevent_cse
            model_config.model.global_config.cuda_remat_vram_safe = cuda_remat_vram_safe
            if monomer_tmpl_hoist and subbatch_size is None and 'template' in model_config.model.embeddings_and_evoformer:
                model_config.model.embeddings_and_evoformer.template.subbatch_size = None
            model_config.model.global_config.bfloat16 = use_bfloat16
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
        if hasattr(self, '_tls'):
            self._tls.last_alphafold_runner_key = runner_key
        return alphafold_runner

    @staticmethod
    def _is_legacy_uint32_key(value) -> bool:
        return isinstance(value, jax.Array) and getattr(value, 'dtype', None) == jnp.uint32

    def _target_key_device(self):
        default_dev = getattr(jax.config, 'jax_default_device', None)
        if default_dev is not None and str(getattr(default_dev, 'platform', '')).lower() in _ON_DEVICE_KEY_PLATFORMS:
            return default_dev
        try:
            devs = jax.devices()
            if devs and str(getattr(devs[0], 'platform', '')).lower() in _ON_DEVICE_KEY_PLATFORMS:
                return devs[0]
        except Exception:
            pass
        return None

    @property
    def key(self):
        lock = getattr(self, '_state_lock', None)
        cpu_dev = getattr(self, '_cpu_key_device', None)
        with lock if lock is not None else nullcontext():
            k = self._key
            cache = getattr(self, '_key_cpu_cache', None)
            if (
                cpu_dev is not None
                and k is not None
                and self._is_legacy_uint32_key(k)
                and not isinstance(k, jax.core.Tracer)
            ):
                cur_dev = getattr(k, 'device', None)
                if cur_dev is not None and cur_dev != cpu_dev:
                    if cache is not None and cache[0] is k:
                        return cache[1]
                    need_put = True
                else:
                    need_put = False
            else:
                need_put = False
        if not need_put:
            return k
        cpu_k = jax.device_put(k, cpu_dev)
        with lock if lock is not None else nullcontext():
            if self._key is k:
                if str(getattr(cur_dev, 'platform', '')).lower() in ('gpu', 'cuda') and getattr(k, 'shape', None) == (2,):
                    # Promote self._key to CPU so subsequent reads (e.g. trajectory rollback) never D2H,
                    # while keeping the original GPU array mirrored for zero-H2D dispatch.
                    self._key = cpu_k
                    self._key_cpu_cache = None
                    self._key_dev_cache = (cpu_k, k, cur_dev)
                else:
                    self._key_cpu_cache = (k, cpu_k)
        return cpu_k

    @key.setter
    def key(self, value) -> None:
        cpu_dev = getattr(self, '_cpu_key_device', None)
        if cpu_dev is not None and value is not None and self._is_legacy_uint32_key(value):
            if (
                _key_on_device_enabled()
                and not isinstance(value, jax.core.Tracer)
                and getattr(value, 'shape', None) == (2,)
            ):
                cur_dev = getattr(value, 'device', None)
                if cur_dev is not None and cur_dev != cpu_dev and str(getattr(cur_dev, 'platform', '')).lower() in _ON_DEVICE_KEY_PLATFORMS:
                    new_val = value
                else:
                    new_val = jax.device_put(value, cpu_dev)
            else:
                new_val = jax.device_put(value, cpu_dev)
        else:
            new_val = value
        lock = getattr(self, '_state_lock', None)
        with lock if lock is not None else nullcontext():
            self._key = new_val
            self._key_cpu_cache = None
            self._key_dev_cache = None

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
        cpu_dev = getattr(self, '_cpu_key_device', None)
        if cpu_dev is not None and key is not None and self._is_legacy_uint32_key(key):
            if not isinstance(key, jax.core.Tracer) and _key_on_device_enabled() and getattr(key, 'shape', None) == (2,):
                cur_dev = getattr(key, 'device', None)
                if cur_dev is not None and cur_dev != cpu_dev and str(getattr(cur_dev, 'platform', '')).lower() in _ON_DEVICE_KEY_PLATFORMS:
                    return key
                target_dev = self._target_key_device()
                if target_dev is not None:
                    dev_cache = getattr(self, '_key_dev_cache', None)
                    if dev_cache is not None and dev_cache[0] is key and dev_cache[2] == target_dev:
                        return dev_cache[1]
                    dev_k = jax.device_put(key, target_dev)
                    self._key_dev_cache = (key, dev_k, target_dev)
                    return dev_k
            return jnp.asarray(np.asarray(key))
        return key

    def _sample_design_model(self) -> str:
        key = self._key
        cpu_dev = getattr(self, '_cpu_key_device', None)
        if (
            len(self.models) == 1
            and cpu_dev is not None
            and _key_on_device_enabled()
            and key is not None
            and self._is_legacy_uint32_key(key)
            and not isinstance(key, jax.core.Tracer)
            and getattr(key, 'shape', None) == (2,)
            and not bool(getattr(jax.config, 'jax_enable_x64', False))
        ):
            cur_dev = getattr(key, 'device', None)
            if cur_dev == cpu_dev:
                dev_cache = getattr(self, '_key_dev_cache', None)
                new_cpu_key, _ = jax.random.split(key)
                if (
                    dev_cache is not None
                    and dev_cache[0] is key
                    and isinstance(dev_cache[1], jax.Array)
                    and getattr(dev_cache[1], 'device', None) == dev_cache[2]
                ):
                    new_dev_key = _jit_split_first_key(dev_cache[1])
                    self._key_dev_cache = (new_cpu_key, new_dev_key, dev_cache[2])
                else:
                    self._key_dev_cache = None
                self._key = new_cpu_key
                self._key_cpu_cache = None
                return self.models[0]
        self._key, model_random_key = jax.random.split(key)
        self._key_cpu_cache = None
        self._key_dev_cache = None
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

    def _compiled_complex_prediction(self, model: str, padded_length: int, *, num_recycle: int | None=None, target_flexibility: float | None=None, large_complex_initialization: bool | None=None, static_no_dropout: bool | None=None, subbatch_size: int | None | str='auto', attention_backend: str | None=None, tri_attn_override: str | None=None, contiguous_prefix_mask: bool=False, tri_attn_kv_perm_enabled: bool=False, has_static_embeds: bool=False, has_native_trunk: bool=False, has_trunk_slabs: bool=False) -> Callable:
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
        cache_key = self._prediction_shape_key(model, padded_length, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization, static_no_dropout=use_static_no_dropout, subbatch_size=effective_subbatch, attention_backend=eff_backend, tri_attn_override=tri_attn_override, contiguous_prefix_mask=contiguous_prefix_mask, tri_attn_kv_perm_enabled=tri_attn_kv_perm_enabled, has_static_embeds=has_static_embeds, has_native_trunk=has_native_trunk, has_trunk_slabs=has_trunk_slabs)
        with self._state_lock:
            compiled_prediction = self.prediction_compile_cache.get(cache_key)
        if compiled_prediction is None:
            alphafold_runner = self._alphafold_runner(model_family, effective_subbatch, eff_backend, static_no_dropout=use_static_no_dropout, contiguous_prefix_mask=contiguous_prefix_mask, tri_attn_kv_perm_enabled=tri_attn_kv_perm_enabled)
            recycle_runner = self._alphafold_runner(model_family, effective_subbatch, eff_backend, intermediate_recycle=True, static_no_dropout=use_static_no_dropout, contiguous_prefix_mask=contiguous_prefix_mask, tri_attn_kv_perm_enabled=tri_attn_kv_perm_enabled) if (self.fast_kernels and num_recycle > 0) else None
            # Scoped to CUDA validation (measured 34-40% cold compile speedup; Metal kept on unrolled path until validated).
            scan_recycles = bool(self.fast_kernels and self.is_validation and num_recycle >= 2 and not metal_engine.is_metal_backend())
            in_jit_align = bool(self.fast_kernels)
            cyclic_offset_mode = self.cyclic_offset_mode
            amino_acid_bias = self.amino_acid_bias
            tpu_policy = _active_design_policy(getattr(self, 'tpu_runtime_policy', None))
            # Predictions on a design runner are also forward-only. Keep its attention role.
            if isinstance(tpu_policy, tpu.TpuRuntimePolicy):
                tpu_policy = tpu_policy._replace(tpu_trimul_resident_save_mode='none')
            atom_pos_dtype = jnp.float32 if tpu.is_tpu_backend() else jnp.float16
            hoist_templates = (
                self.is_validation and self.fast_kernels and num_recycle > 0
                and tpu.is_tpu_backend() and 'multimer' not in model
                and getattr(tpu_policy, 'tpu_val_template_opt', True)
            )
            def _eval_predict_complex_arrays(model_parameters: Array, key: Array, sequence: Array, atoms: Array, atom_mask: Array, residue_index: Array, asym_id: Array, entity_id: Array, interface_asym_id: Array, seq_mask: Array, flags: Array, dropout: Array, softmax_weight: Array, one_hot_weight: Array, temperature: Array, logit_scale: Array, tri_attn_kv_perm: Array | None=None, static_embeds: dict[str, Array] | None=None, native_trunk_slab: object=None):
                with _tpu_runtime_policy_context(tpu_policy):
                    sequence_features, sequence_profile = prepare_design_sequence_features(sequence, flags, softmax_weight, one_hot_weight, temperature, logit_scale, amino_acid_bias)
                    model_inputs = alphafold_input_features(sequence_features, sequence_profile, atoms, atom_mask, residue_index, asym_id, seq_mask, flags, dropout, cyclic_offset_mode, entity_id, target_flexibility, large_complex_initialization, tri_attn_kv_perm=tri_attn_kv_perm)
                    if static_embeds is not None:
                        if tpu.is_tpu_backend():
                            model_inputs['_tc2_static_embeds'] = static_embeds
                        else:
                            model_inputs.update(static_embeds)
                    if has_trunk_slabs:
                        model_inputs.update(native_trunk_slab)
                    elif native_trunk_slab is not None:
                        # alphafold_input_features() always constructs extra_msa_mask as jnp.zeros((1, length)).
                        model_inputs['_tc2_extra_mask_proven_empty'] = cuda_engine.extra_mask_proof()
                        if isinstance(native_trunk_slab, dict):
                            if native_trunk_slab.get('evo') is not None:
                                model_inputs['_tc2_trunk_slab'] = native_trunk_slab['evo']
                            if native_trunk_slab.get('tmpl') is not None:
                                model_inputs['_tc2_tmpl_slab'] = native_trunk_slab['tmpl']
                            if native_trunk_slab.get('extra') is not None:
                                model_inputs['_tc2_extra_slab'] = native_trunk_slab['extra']
                            if native_trunk_slab.get('sm') is not None:
                                model_inputs['_tc2_sm_slab'] = native_trunk_slab['sm']
                        else:
                            model_inputs['_tc2_trunk_slab'] = native_trunk_slab
                    if hoist_templates:
                        from bindcraft import _tpu_val_template
                        model_inputs.update(_tpu_val_template.hoist_monomer_template_features(
                            alphafold_runner, model_parameters, model_inputs))
                    if tri_attn_override is not None:
                        with tpu.tri_attn_mode_override_context(tri_attn_override):
                            alphafold_outputs = recycled_alphafold_outputs(alphafold_runner, model_parameters, key, model_inputs, num_recycle, recycle_runner=recycle_runner, scan_recycles=scan_recycles)
                    else:
                        alphafold_outputs = recycled_alphafold_outputs(alphafold_runner, model_parameters, key, model_inputs, num_recycle, recycle_runner=recycle_runner, scan_recycles=scan_recycles)
                    predicted_atom_positions = alphafold_outputs['structure_module']['final_atom_positions'].astype(atom_pos_dtype)
                    predicted_atom_mask = alphafold_outputs['structure_module']['final_atom_mask'].astype(bool)
                    if in_jit_align:
                        predicted_atom_positions = align_prediction_to_target_template(predicted_atom_positions, predicted_atom_mask, atoms, atom_mask, flags)
                    return predicted_atom_positions, predicted_atom_mask, alphafold_prediction_metrics(alphafold_outputs, seq_mask, interface_asym_id)
            if has_native_trunk or has_trunk_slabs:
                def predict_complex_arrays(model_parameters: Array, key: Array, sequence: Array, atoms: Array, atom_mask: Array, residue_index: Array, asym_id: Array, entity_id: Array, interface_asym_id: Array, seq_mask: Array, flags: Array, dropout: Array, softmax_weight: Array, one_hot_weight: Array, temperature: Array, logit_scale: Array, *extra):
                    if len(extra) != sum((tri_attn_kv_perm_enabled, has_static_embeds, has_native_trunk or has_trunk_slabs)):
                        raise ValueError('Unexpected optional inputs for compiled complex prediction')
                    optional = iter(extra)
                    kv_perm = next(optional) if tri_attn_kv_perm_enabled else None
                    se = next(optional) if has_static_embeds else None
                    nt_slab = next(optional)
                    return _eval_predict_complex_arrays(model_parameters, key, sequence, atoms, atom_mask, residue_index, asym_id, entity_id, interface_asym_id, seq_mask, flags, dropout, softmax_weight, one_hot_weight, temperature, logit_scale, tri_attn_kv_perm=kv_perm, static_embeds=se, native_trunk_slab=nt_slab)
            elif tri_attn_kv_perm_enabled and has_static_embeds:
                def predict_complex_arrays(model_parameters: Array, key: Array, sequence: Array, atoms: Array, atom_mask: Array, residue_index: Array, asym_id: Array, entity_id: Array, interface_asym_id: Array, seq_mask: Array, flags: Array, dropout: Array, softmax_weight: Array, one_hot_weight: Array, temperature: Array, logit_scale: Array, tri_attn_kv_perm: Array, static_embeds: dict[str, Array]):
                    return _eval_predict_complex_arrays(model_parameters, key, sequence, atoms, atom_mask, residue_index, asym_id, entity_id, interface_asym_id, seq_mask, flags, dropout, softmax_weight, one_hot_weight, temperature, logit_scale, tri_attn_kv_perm=tri_attn_kv_perm, static_embeds=static_embeds)
            elif tri_attn_kv_perm_enabled:
                def predict_complex_arrays(model_parameters: Array, key: Array, sequence: Array, atoms: Array, atom_mask: Array, residue_index: Array, asym_id: Array, entity_id: Array, interface_asym_id: Array, seq_mask: Array, flags: Array, dropout: Array, softmax_weight: Array, one_hot_weight: Array, temperature: Array, logit_scale: Array, tri_attn_kv_perm: Array):
                    return _eval_predict_complex_arrays(model_parameters, key, sequence, atoms, atom_mask, residue_index, asym_id, entity_id, interface_asym_id, seq_mask, flags, dropout, softmax_weight, one_hot_weight, temperature, logit_scale, tri_attn_kv_perm=tri_attn_kv_perm)
            elif has_static_embeds:
                def predict_complex_arrays(model_parameters: Array, key: Array, sequence: Array, atoms: Array, atom_mask: Array, residue_index: Array, asym_id: Array, entity_id: Array, interface_asym_id: Array, seq_mask: Array, flags: Array, dropout: Array, softmax_weight: Array, one_hot_weight: Array, temperature: Array, logit_scale: Array, static_embeds: dict[str, Array]):
                    return _eval_predict_complex_arrays(model_parameters, key, sequence, atoms, atom_mask, residue_index, asym_id, entity_id, interface_asym_id, seq_mask, flags, dropout, softmax_weight, one_hot_weight, temperature, logit_scale, static_embeds=static_embeds)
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
        if cached_seq is not None and raw_seq is cached_seq[0] and _is_concrete_array(raw_seq):
            return cached_seq[1]
        pad_amt = target_len - int(raw_seq.shape[0])
        padded_seq = jnp.pad(raw_seq, ((0, pad_amt), (0, 0))) if pad_amt > 0 else raw_seq
        if _is_concrete_array(raw_seq) and _is_concrete_array(padded_seq):
            with ctx:
                seq_cache[name] = (raw_seq, padded_seq)
        return padded_seq

    def _effective_length_bucket_size(self, real_len: int | None=None) -> int:
        if metal_engine.is_metal_backend() and (
            kernel_env('TC2_METAL_LENGTH_BUCKET_SIZE', '').strip()
            or METAL_FIXED_LENGTH_BUCKET != METAL_DEFAULT_LENGTH_BUCKET
        ):
            varlen = getattr(self, 'variable_length', None)
            if varlen is None:
                varlen = bool(self.target_pad_length)
            return metal_length_bucket_size(real_len, variable_length=bool(varlen), base_bucket_size=self.length_bucket_size)
        if getattr(self, '_auto_length_bucket', False):
            base_bucket = af2_length_bucket({})
            if not os.environ.get(AF2_LENGTH_BUCKET_ENV, '').strip():
                if cuda_engine.cuda_compute_capability() == (9, 0):
                    return hopper_effective_length_bucket(real_len, base_bucket=base_bucket)
            return base_bucket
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

    def _grad_remat_identity(self, *, _cuda_env_id: tuple | None=None) -> tuple:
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
            self._cuda_kernel_env_identity() if _cuda_env_id is None else _cuda_env_id,
        )

    def _retry_cuda_full_remat(self, model, complex_shapes) -> bool:
        """Remember one full-remat retry per shape and requested policy, without changing process env."""
        if not cuda_engine.is_cuda_backend():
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
        tpu_remat_override: str | None=None,
        design_template_hoist: bool=False,
        has_static_embeds: bool=False,
        has_trunk_slabs: bool=False,
        use_native_trunk: bool | None=None,
    ) -> tuple:
        loss_signature = self._grad_loss_signature(losses)
        state_subbatch_sizes = self._grad_state_subbatch_sizes(complex_shapes, attention_backend, subbatch_size)
        use_static_no_dropout = (
            self._static_no_dropout(is_validation=False)
            if static_no_dropout is None
            else bool(static_no_dropout)
        )
        effective_tpu_remat = self._effective_tpu_remat_policy(tpu_remat_override)
        key = (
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
            bool(accel.fast_kernels_enabled()),
            bool(getattr(self, 'use_cueq', False)),
            remat_config or self._grad_remat_config(model_family, complex_shapes),
            use_static_no_dropout,
            af_utils.bf16_pair_output_env_enabled(),
            bool(contiguous_prefix_mask),
            tuple(state_sm90_modes),
            getattr(self, 'tpu_kernel_config', ()),
            tri_attn_override,
            bool(has_static_embeds),
            None if use_native_trunk is None else bool(use_native_trunk),
            bool(getattr(jax.config, 'jax_threefry_partitionable', False)),
            _jax_compile_context_key(),
            bool(getattr(jax.config, 'jax_enable_checks', False)),
            bool(getattr(jax.config, 'jax_disable_jit', False)),
            effective_tpu_remat,
            _tpu_kernel_env_identity(),
            bool(getattr(self, 'bfloat16', True)),
        )
        if design_template_hoist:
            key = key + (('design_template_hoist', True),)
        return key + (('trunk_slabs',),) if has_trunk_slabs else key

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
        prep_cache = self.__dict__.get('_prepared_native_calls')
        if prep_cache:
            stale_prep = [pm for pm, pv in prep_cache.items() if pv.grad_compile_key == evicted_compile_key]
            for pm in stale_prep:
                self._drop_prepared_call_locked(pm)
        prepared = self.__dict__.get('_prepared_grad_dispatches')
        if prepared:
            stale_prep = [k for k, v in prepared.items() if getattr(v, 'grad_compile_key', None) == evicted_compile_key]
            for k in stale_prep:
                prepared.pop(k, None)

    def _clear_grad_compile_caches_for_ext_tape_release(self) -> None:
        """Invalidate cached design gradient executables after releasing external CUDA tape slots."""
        with self._state_lock:
            gc_cache = self.__dict__.get('gradient_compile_cache')
            if gc_cache is not None:
                keys = list(gc_cache.compiled_functions.keys())
                gc_cache.compiled_functions.clear()
                if hasattr(gc_cache, '_generations'):
                    gc_cache._generations.clear()
                for key in keys:
                    self._invalidate_grad_compile_key(key)
            exec_keys = self.__dict__.get('_compiled_grad_exec_keys')
            if exec_keys is not None and hasattr(exec_keys, 'compiled_functions'):
                exec_keys.compiled_functions.clear()
            for attr in (
                '_grad_fence_tokens',
                '_prepared_grad_dispatches',
                'shape_attention_backend',
                'shape_subbatch_size',
                '_shape_tri_attn_override',
                '_shape_tpu_remat_override',
            ):
                mapping = self.__dict__.get(attr)
                if isinstance(mapping, dict):
                    mapping.clear()
            executed = self.__dict__.get('executed_lengths')
            if isinstance(executed, set):
                executed.clear()
            prep_cache = self.__dict__.get('_prepared_native_calls')
            if prep_cache:
                for pm in list(prep_cache.keys()):
                    self._drop_prepared_call_locked(pm)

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
            # Shallow pytree copy isolates nested dict containers (zero array copy) so concurrent
            # nested-leaf mutation between slab lookup and execution cannot desync params vs slab.
            params_snapshot = jax.tree_util.tree_map(lambda x: x, self.model_parameters[model])
            param_tree_sig = self._param_tree_sigs.get(model)
        if (not compile_only and not self.is_validation and not effective_dropout
                and self.fast_kernels and _default_backend_is_tpu_fail_closed()):
            from bindcraft import _tpu_val_template
            if _tpu_val_template.tpu_design_template_hoist_enabled():
                try:
                    hoisted_pred = _tpu_val_template.try_predict_complex_with_hoisted_template(
                        self, protein_complex, model, softmax_weight, one_hot_weight,
                        temperature, logit_scale, dropout=False, key=call_key,
                    )
                except Exception as exc:
                    if not (isinstance(exc, MemoryError) or is_out_of_memory(exc)):
                        raise
                    hoisted_pred = None
                if hoisted_pred is not None:
                    self._tls.predict_compile_ready = True
                    return hoisted_pred
        bucket_size = self._effective_length_bucket_size(sum(len(p) for p in protein_complex.values()))
        chain_names, true_lengths, chain_lengths, residue_count, padded_residue_count, sequence, atoms, atom_mask, flags, residue_index, asym_id, entity_id, interface_asym_id, seq_mask = self._pack_prediction_inputs(protein_complex, model, bucket_size)
        sm90_state_mode, tri_attn_kv_perm = self._cached_sm90_tri_attn_layout(seq_mask, is_flags=False)
        contiguous_prefix_mask = sm90_state_mode == 'prefix'
        tri_attn_kv_perm_enabled = sm90_state_mode == 'kv_perm' and tri_attn_kv_perm is not None
        static_embeds = self._get_or_compute_static_embeds(
            model,
            chain_names=chain_names,
            chain_lengths=chain_lengths,
            sequence=sequence,
            atoms=atoms,
            atom_mask=atom_mask,
            flags=flags,
            residue_index=residue_index,
            asym_id=asym_id,
            entity_id=entity_id,
            seq_mask=seq_mask,
            target_flexibility=target_flexibility,
            cyclic_offset_mode=self.cyclic_offset_mode,
            raw_chain_seqs={name: protein_complex[name].sequence for name in chain_names},
            layout_tag='pred',
            params_override=params_snapshot,
        ) if self._static_embed_cache_active(self.model_families[model], dropout=effective_dropout) else None
        has_static_embeds = static_embeds is not None
        cuda_env_id = self._cuda_kernel_env_identity()
        metal = self._use_metal_dispatch()
        native_trunk_slab = None
        if self.fast_kernels:
            _slab_oom = False
            try:
                if metal:
                    native_trunk_slab = self._get_or_compute_trunk_slabs(
                        model, is_validation=self.is_validation, num_recycle=num_recycle, batched=False,
                    )
                else:
                    native_trunk_slab = self._get_native_trunk_slab(
                        model,
                        require_bwd=False,
                        complex_shapes=(('', chain_names, chain_lengths),),
                        params_override=params_snapshot,
                        _cuda_env_id=cuda_env_id,
                    )
            except Exception as slab_exc:
                if is_cuda_graph_launch_error(slab_exc):
                    raise RuntimeError(_format_cuda_graph_launch_diagnostic(slab_exc)) from slab_exc
                if not is_out_of_memory(slab_exc):
                    raise
                _detach_exception_traceback(slab_exc)
                (self.invalidate_trunk_slab_cache if metal else self.invalidate_native_trunk_slab_cache)(model)
                _maybe_clear_metal_cache()
                native_trunk_slab = None
                _slab_oom = True
            if _slab_oom:
                gc.collect()
        base_prediction_arguments = (params_snapshot, call_key, sequence, atoms, atom_mask, residue_index, asym_id, entity_id, interface_asym_id, seq_mask, flags, jnp.asarray(effective_dropout), jnp.asarray(softmax_weight), jnp.asarray(one_hot_weight), jnp.asarray(temperature), jnp.asarray(logit_scale))
        if tri_attn_kv_perm_enabled:
            base_prediction_arguments = base_prediction_arguments + (tri_attn_kv_perm,)
        if has_static_embeds:
            base_prediction_arguments = base_prediction_arguments + (static_embeds,)

        def _build_pred_call_state(slab_val):
            has_nt = slab_val is not None
            args = base_prediction_arguments + ((slab_val,) if has_nt else ())
            base_key = self._prediction_base_shape_key(
                model, padded_residue_count,
                num_recycle=num_recycle, target_flexibility=target_flexibility,
                large_complex_initialization=large_complex_initialization,
                static_no_dropout=static_no_dropout,
                contiguous_prefix_mask=contiguous_prefix_mask,
                tri_attn_kv_perm_enabled=tri_attn_kv_perm_enabled,
                has_static_embeds=has_static_embeds,
                has_native_trunk=has_nt and not metal,
                has_trunk_slabs=has_nt and metal,
            )
            a_sig = _args_signature(param_tree_sig, args[1:])
            return has_nt, args, base_key, a_sig, (base_key, a_sig)

        has_native_trunk, prediction_arguments, pred_base_key, arg_sig, exec_key = _build_pred_call_state(native_trunk_slab)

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
                last_oom = _detach_exception_traceback(predict_failure)
            cached_entry = None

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
                need_oom_gc = False

                def _drop_native_trunk_for_oom() -> bool:
                    nonlocal native_trunk_slab, has_native_trunk, prediction_arguments, pred_base_key, arg_sig, exec_key, need_oom_gc
                    if not has_native_trunk:
                        return False
                    native_trunk_slab = None
                    (self.invalidate_trunk_slab_cache if metal else self.invalidate_native_trunk_slab_cache)(model)
                    has_native_trunk, prediction_arguments, pred_base_key, arg_sig, exec_key = _build_pred_call_state(None)
                    val_history.append({
                        'event': 'predict_drop_native_trunk_oom',
                        'model': model,
                        'residue_count': padded_residue_count,
                    })
                    need_oom_gc = True
                    gc.collect()
                    return True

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
                            current_entry = None
                            last_oom = _detach_exception_traceback(predict_failure)
                            continue

                    def _subbatch_rank(sb: int | None) -> float:
                        return float('inf') if sb is None else float(sb)

                    # Evict the failed entry (if still resident) and build the candidate subbatch ladder.
                    eff_backend = self.attention_backend
                    prior_override: str | None = None
                    had_failed_entry = failed_entry is not None
                    if failed_entry is not None:
                        if failed_entry.record is not None:
                            eff_backend = failed_entry.record.executed_attention_backend
                            prior_override = failed_entry.record.tri_attn_override
                            val_history.extend(failed_entry.record.fallback_history)
                        failed_subbatch = failed_entry.subbatch
                        val_history.append({
                            'event': 'runtime_oom_predict',
                            'attention_backend': eff_backend,
                            'subbatch_size': failed_subbatch,
                            'tri_attn_override': prior_override,
                            'error': str(last_oom)[:400] if last_oom is not None else '',
                        })
                        with self._state_lock:
                            if self.prediction_executables.compiled_functions.get(exec_key) is failed_entry:
                                self.prediction_executables.compiled_functions.pop(exec_key, None)
                        failed_entry = None
                        dropped_nt = _drop_native_trunk_for_oom()
                        if self.subbatch_size == 'auto':
                            narrower = _narrower_subbatches(SUBBATCH_LADDER, failed_subbatch)
                            if learned_subbatch != 'auto':
                                narrower = tuple(sb for sb in narrower if _subbatch_rank(sb) <= _subbatch_rank(learned_subbatch))
                            candidate_subbatches = narrower
                            if not candidate_subbatches and dropped_nt:
                                candidate_subbatches = (failed_subbatch,)
                        else:
                            candidate_subbatches = (failed_subbatch,) if dropped_nt else ()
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
                            f'{failed_subbatch}; retrying with {eff_backend} subbatch size {candidate_subbatches[0]}',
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

                    param_bytes = float(getattr(self, '_param_tree_bytes', {}).get(model, 0.0))
                    role_name = 'val' if self.is_validation else 'predict'
                    policy_key = getattr(self, 'tpu_kernel_config', ())
                    fits_patched = _fits_monkeypatched()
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
                            has_static_embeds=has_static_embeds,
                            has_native_trunk=has_native_trunk and not metal,
                            has_trunk_slabs=has_native_trunk and metal,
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
                            has_static_embeds=has_static_embeds,
                            has_native_trunk=has_native_trunk and not metal,
                            has_trunk_slabs=has_native_trunk and metal,
                        )
                        prediction_lock_key = ('predict', pred_shape, target_backend, arg_sig)
                        events: list[dict] = []
                        compiled_exec = None
                        compile_wall_s: float | None = None

                        def _do_compile():
                            nonlocal compiled_exec, compile_wall_s, events
                            c_t0 = time.perf_counter()
                            if track_events:
                                with tpu.capture_tri_attn_events() as events:
                                    with tpu.tri_attn_mode_override_context(target_override):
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
                            if val_on_tpu:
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
                            admitted_with_override=False,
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
                            if need_oom_gc:
                                need_oom_gc = False
                                gc.collect()
                            tried_tri_overrides.add(tri_override)
                            dispatch_events: list[dict] = []
                            payload = None
                            try:
                                status, payload, dispatch_events = _compile_and_admit_val(
                                    eff_backend, candidate_subbatch, tri_override, track_events=True,
                                )
                                if status == 'busy':
                                    return StructurePrediction(protein_complex=protein_complex, metrics={})
                                downgraded = self.subbatch_size == 'auto' and (had_failed_entry or idx > 0)
                                if status == 'direct':
                                    positions, mask, metrics = payload
                                    if downgraded:
                                        with self._state_lock:
                                            _record_monotonic_downgrade_locked(candidate_subbatch)
                                    last_oom = None
                                    break
                                _pred_fn, _c_exec, _mem, _hlo, admission, val_fits, compile_wall_s = payload
                                if not val_fits:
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
                                if eff_backend == 'pallas' and tpu.is_vmem_compile_error(predict_failure):
                                    last_oom = predict_failure
                                    last_mode = next(
                                        (ev['mode'] for ev in reversed(dispatch_events) if 'mode' in ev),
                                        tri_override or 'all_h_1pass',
                                    )
                                    failed_vmem_modes.add(last_mode)
                                    if tri_override is not None:
                                        failed_vmem_modes.add(tri_override)
                                    next_modes = [
                                        m for m in tpu.tri_attn_fallback_ladder(last_mode)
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
                                payload = None
                                last_oom = _detach_exception_traceback(predict_failure)
                                val_history.append({
                                    'event': 'hbm_compile_oom',
                                    'attention_backend': eff_backend,
                                    'subbatch_size': candidate_subbatch,
                                    'tri_attn_override': tri_override,
                                    'error': str(last_oom)[:400],
                                })
                                dropped_nt = _drop_native_trunk_for_oom()
                                need_oom_gc = True
                                if idx + 1 < len(candidate_subbatches):
                                    _maybe_clear_metal_cache()
                                    print(
                                        f'{padded_residue_count} padded residues ran out of memory predicting at subbatch size '
                                        f'{candidate_subbatch}; retrying with narrower subbatch size {candidate_subbatches[idx + 1]}',
                                        flush=True,
                                    )
                                    break
                                if dropped_nt:
                                    _maybe_clear_metal_cache()
                                    print(
                                        f'{padded_residue_count} padded residues ran out of memory predicting with native trunk at subbatch size '
                                        f'{candidate_subbatch}; retrying without native trunk',
                                        flush=True,
                                    )
                                    continue
                                if eff_backend != ATTENTION_FALLBACK_BACKEND and not tried_chunked_fallback and self._allow_cuda_chunked_fallback(padded_residue_count):
                                    break
                                raise
                        if positions is not None or (last_oom is None and not compile_only and not rejected_continue):
                            break
                        if native_vmem_exhausted:
                            break
                    if positions is None and eff_backend != ATTENTION_FALLBACK_BACKEND and not tried_chunked_fallback and (native_vmem_exhausted or last_oom is not None) and self._allow_cuda_chunked_fallback(padded_residue_count):
                        tried_chunked_fallback = True
                        _drop_native_trunk_for_oom()
                        if need_oom_gc:
                            need_oom_gc = False
                            gc.collect()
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
                        if not val_fits and (val_on_tpu or fits_patched):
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
        if metal_engine.is_metal_backend():
            return True
        if not cuda_engine.is_cuda_backend() or max_query_length <= 256:
            return True
        if getattr(self, 'requested_attention_backend', None) == ATTENTION_FALLBACK_BACKEND:
            return True
        return os.environ.get('BC2_ALLOW_CUDA_CHUNKED_ATTENTION', '').strip().lower() in ('1', 'true', 'yes', 'on')

    def _fall_back_to_chunked(self, model: str, complex_shapes: tuple, reference_shapes: tuple, losses: dict[str, DesignLoss], gradient_arguments: tuple, shape_signature: tuple, residue_total: int, subbatch_size: int | None | str, reason: str, max_state_residues: int | None=None, *, num_recycle: int | None=None, target_flexibility: float | None=None, large_complex_initialization: bool | None=None, contiguous_prefix_mask: bool=False, state_sm90_modes: tuple[tuple[str, str], ...]=(), tpu_remat_override: str | None=None, design_template_hoist: bool=False, has_static_embeds: bool=False, has_trunk_slabs: bool=False) -> Callable:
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
        extra_kw = {**({'design_template_hoist': True} if design_template_hoist else {}), **({'has_static_embeds': True} if has_static_embeds else {})}
        if has_trunk_slabs:
            extra_kw.update(has_trunk_slabs=has_trunk_slabs)
        compiled_gradient = self._compiled_sequence_gradients(model, complex_shapes, reference_shapes, losses, ATTENTION_FALLBACK_BACKEND, subbatch_size, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization, contiguous_prefix_mask=contiguous_prefix_mask, state_sm90_modes=state_sm90_modes, tpu_remat_override=tpu_remat_override, **extra_kw)
        t0 = time.perf_counter()
        executable = compiled_gradient.lower(*gradient_arguments).compile()
        self._tls._last_chunked_fallback = (compiled_gradient, executable, time.perf_counter() - t0)
        return compiled_gradient

    def _compile_chunked_fallback(self, model: str, complex_shapes: tuple, reference_shapes: tuple, losses: dict[str, DesignLoss], gradient_arguments: tuple, shape_signature: tuple, residue_total: int, subbatch_size: int | None | str, reason: str, max_state_residues: int | None=None, *, num_recycle: int | None=None, target_flexibility: float | None=None, large_complex_initialization: bool | None=None, contiguous_prefix_mask: bool=False, state_sm90_modes: tuple[tuple[str, str], ...]=(), tpu_remat_override: str | None=None, design_template_hoist: bool=False, has_static_embeds: bool=False, has_trunk_slabs: bool=False) -> tuple[Callable, object, float]:
        self._tls._last_chunked_fallback = None
        extra_kw = {**({'design_template_hoist': True} if design_template_hoist else {}), **({'has_static_embeds': True} if has_static_embeds else {})}
        if has_trunk_slabs:
            extra_kw.update(has_trunk_slabs=has_trunk_slabs)
        compiled_gradient = self._fall_back_to_chunked(
            model, complex_shapes, reference_shapes, losses, gradient_arguments,
            shape_signature, residue_total, subbatch_size, reason, max_state_residues,
            num_recycle=num_recycle, target_flexibility=target_flexibility,
            large_complex_initialization=large_complex_initialization,
            contiguous_prefix_mask=contiguous_prefix_mask, state_sm90_modes=state_sm90_modes,
            tpu_remat_override=tpu_remat_override,
            **extra_kw,
        )
        cached_fb = getattr(self._tls, '_last_chunked_fallback', None)
        self._tls._last_chunked_fallback = None
        if cached_fb is not None and cached_fb[0] is compiled_gradient:
            return cached_fb
        t0 = time.perf_counter()
        executable = compiled_gradient.lower(*gradient_arguments).compile()
        return compiled_gradient, executable, time.perf_counter() - t0

    def _fit_widest_shard(self, model: str, complex_shapes: tuple, reference_shapes: tuple, losses: dict[str, DesignLoss], gradient_arguments: tuple, shape_signature: tuple, attention_backend: str, residue_total: int, max_state_residues: int | None=None, *, num_recycle: int | None=None, target_flexibility: float | None=None, large_complex_initialization: bool | None=None, contiguous_prefix_mask: bool=False, state_sm90_modes: tuple[tuple[str, str], ...]=(), _fallback_history: list[dict] | None=None, _prior_backend_best_bytes: int | None=None, _initial_remat_override: str | None=None, design_template_hoist: bool=False, has_static_embeds: bool=False, has_trunk_slabs: bool=False, allow_ext_tape_release: bool=True) -> tuple[Callable, ExecutedGraphRecord]:

        log_compiles = _bc2_log_compiles_enabled()
        query_length = residue_total if max_state_residues is None else max_state_residues
        ladder = self.subbatch_ladder(residue_total, attention_backend)
        # best_compiled tuple: (compiled_fn, sb, rank_bytes, mem_report, hlo_report, tri_override, admission, compile_wall_s, dispatch_modes, remat_override, remat_policy, compiled_exec)
        best_compiled: tuple | None = None
        last_compile_oom: Exception | None = None
        history: list[dict] = [] if _fallback_history is None else list(_fallback_history)
        param_bytes = float(getattr(self, '_param_tree_bytes', {}).get(model, 0.0))
        policy_key = getattr(self, 'tpu_kernel_config', ())
        req_backend = getattr(self, 'requested_attention_backend', attention_backend)
        flat_threshold = _subbatch_flat_threshold()
        failed_vmem_modes: set[str] = set()
        native_vmem_exhausted = False
        prev_estimate_bytes: int | None = None
        fits_patched = _fits_monkeypatched()
        native_cuda_trunk = (
            cuda_engine.is_cuda_backend()
            and not has_trunk_slabs
            and not fits_patched
            and self._native_trunk_model_eligible(
                model, require_bwd=True, complex_shapes=complex_shapes
            )[0]
        )
        if native_cuda_trunk and ladder:
            ladder = (ladder[0],)
        grad_on_tpu = _default_backend_is_tpu_fail_closed()
        use_remat = bool(getattr(self, 'use_remat', True))
        init_remat_policy = self._effective_tpu_remat_policy(_initial_remat_override)
        remat_override: str | None = _initial_remat_override
        tried_remat_policies: set[str] = set()
        tried_explicit_block: bool = (remat_override == 'block')
        remat_ladder: tuple[str, ...] = ()
        if grad_on_tpu and use_remat:
            remat_ladder = self._tpu_retry_ladder(init_remat_policy, query_length)
        reclaimed_cuda_idle_vram = False
        reclaimed_cuda_ext_tape = False

        def _current_remat_policy() -> str:
            if remat_override is not None:
                return remat_override
            if init_remat_policy == 'auto' and remat_ladder:
                return remat_ladder[0]
            return init_remat_policy

        def _next_tpu_remat_tier() -> str | None:
            if not (grad_on_tpu and use_remat):
                return None
            for tier in remat_ladder:
                if tier not in tried_remat_policies:
                    return tier
            if remat_override is None and len(complex_shapes) > 1 and not tried_explicit_block:
                return 'block'
            return None

        def _append_candidate_event(event: str, sb, ovr, remat_pol, remat_ovr, adm: AdmissionDecision, mem, hlo, wall_s, dispatch_modes, *, extra: dict | None = None) -> None:
            entry = {
                'event': event,
                'attention_backend': attention_backend,
                'subbatch_size': sb,
                'tri_attn_override': ovr,
                'tpu_remat_policy': remat_pol,
                'tpu_remat_override': remat_ovr,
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

        def _make_record(sb, ovr, remat_pol, remat_ovr, adm: AdmissionDecision, status: str, mem, hlo, wall_s, compiled_exec=None) -> ExecutedGraphRecord:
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
                tpu_remat_policy=remat_pol,
            )
            if hasattr(self, '_tls'):
                self._tls.last_fit_admission = adm
                self._tls.last_fit_compiled_exec = compiled_exec
                self._tls.last_fit_remat_override = remat_ovr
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
                cur_remat_policy = _current_remat_policy()
                tried_remat_policies.add(cur_remat_policy)
                if remat_override == 'block':
                    tried_explicit_block = True
                extra_kw = {**({'design_template_hoist': True} if design_template_hoist else {}), **({'has_static_embeds': True} if has_static_embeds else {})}
                if has_trunk_slabs:
                    extra_kw.update(has_trunk_slabs=has_trunk_slabs)
                compiled_gradient = self._compiled_sequence_gradients(
                    model, complex_shapes, reference_shapes, losses,
                    attention_backend, subbatch_size,
                    num_recycle=num_recycle, target_flexibility=target_flexibility,
                    large_complex_initialization=large_complex_initialization,
                    tri_attn_override=tri_override,
                    contiguous_prefix_mask=contiguous_prefix_mask,
                    state_sm90_modes=state_sm90_modes,
                    tpu_remat_override=remat_override,
                    **extra_kw,
                )
                compile_t0 = time.perf_counter()
                if log_compiles:
                    print(f'[tc2-compile] grad_compile_start model={model} len={residue_total} backend={attention_backend} sb={subbatch_size} override={tri_override} remat={cur_remat_policy}', flush=True)
                try:
                    with tpu.capture_tri_attn_events() as dispatch_events:
                        with tpu.tri_attn_mode_override_context(tri_override):
                            executable = compiled_gradient.lower(*gradient_arguments).compile()
                except Exception as compile_failure:
                    compile_wall_s = time.perf_counter() - compile_t0
                    if is_cuda_graph_launch_error(compile_failure):
                        raise RuntimeError(_format_cuda_graph_launch_diagnostic(compile_failure)) from compile_failure
                    if attention_backend == 'pallas' and tpu.is_vmem_compile_error(compile_failure):
                        last_compile_oom = compile_failure
                        last_mode = next(
                            (ev['mode'] for ev in reversed(dispatch_events) if 'mode' in ev),
                            tri_override or 'all_h_1pass',
                        )
                        failed_vmem_modes.add(last_mode)
                        if tri_override is not None:
                            failed_vmem_modes.add(tri_override)
                        next_modes = [
                            m for m in tpu.tri_attn_fallback_ladder(last_mode)
                            if m not in tried_tri_overrides and m not in failed_vmem_modes
                        ]
                        history.append({
                            'event': 'vmem_compile_error',
                            'attention_backend': attention_backend,
                            'subbatch_size': subbatch_size,
                            'tri_attn_mode': last_mode,
                            'tri_attn_override': tri_override,
                            'tpu_remat_policy': cur_remat_policy,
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
                        'tpu_remat_policy': cur_remat_policy,
                        'tpu_remat_override': remat_override,
                        'compile_wall_s': compile_wall_s,
                        'error': str(compile_failure)[:400],
                    })
                    if log_compiles:
                        print(f'[tc2-compile] grad_compile_oom model={model} len={residue_total} backend={attention_backend} sb={subbatch_size} remat={cur_remat_policy} elapsed={compile_wall_s:.3f}s', flush=True)
                    if cuda_engine.is_cuda_backend() and not reclaimed_cuda_idle_vram:
                        reclaimed_cuda_idle_vram = True
                        closed_cfaf2 = 0
                        if allow_ext_tape_release:
                            try:
                                from bindcraft import _cfaf2_validator
                                closed_cfaf2 = int(_cfaf2_validator.shutdown_all_servers() or 0)
                            except Exception:
                                closed_cfaf2 = 0
                        pool_before = _gpu_memory.cuda_default_mempool_reserved_bytes()
                        _gpu_memory.trim_cuda_async_mempool(0)
                        pool_after = _gpu_memory.cuda_default_mempool_reserved_bytes()
                        gc.collect()
                        pool_freed = max(0, pool_before - pool_after)
                        if closed_cfaf2 > 0 or pool_freed >= (64 << 20):
                            history.append({
                                'event': 'compile_oom_cuda_idle_reclaim',
                                'subbatch_size': subbatch_size,
                                'closed_cfaf2_servers': closed_cfaf2,
                                'trimmed_mempool_bytes': pool_freed,
                            })
                            best_compiled = None
                            continue
                    if cuda_engine.is_cuda_backend() and allow_ext_tape_release and not reclaimed_cuda_ext_tape:
                        reclaimed_cuda_ext_tape = True
                        ext_mapped = cuda_engine.external_tape_mapped_bytes()
                        if ext_mapped > 0 and cuda_engine.release_external_tape_pool():
                            self._clear_grad_compile_caches_for_ext_tape_release()
                            try:
                                jax.clear_caches()
                            except Exception:
                                pass
                            _gpu_memory.trim_cuda_async_mempool(0)
                            gc.collect()
                            history.append({
                                'event': 'compile_oom_cuda_ext_tape_reclaim',
                                'subbatch_size': subbatch_size,
                                'released_ext_tape_bytes': ext_mapped,
                            })
                            best_compiled = None
                            prev_estimate_bytes = None
                            continue
                    if self._retry_cuda_full_remat(model, complex_shapes):
                        history.append({'event': 'compile_oom_full_remat', 'subbatch_size': subbatch_size})
                        best_compiled = None
                        continue
                    next_remat = _next_tpu_remat_tier()
                    if next_remat is not None:
                        history.append({
                            'event': 'compile_oom_tpu_remat_fallback',
                            'subbatch_size': subbatch_size,
                            'from_tpu_remat_policy': cur_remat_policy,
                            'to_tpu_remat_policy': next_remat,
                        })
                        print(
                            f'{residue_total} padded residues ran out of memory compiling with remat={cur_remat_policy}; '
                            f'retrying with remat={next_remat} (same subbatch {subbatch_size})',
                            flush=True,
                        )
                        remat_override = next_remat
                        continue
                    print(f'{residue_total} padded residues ran out of memory compiling at subbatch size {subbatch_size}; trying a narrower shard', flush=True)
                    break

                compile_wall_s = time.perf_counter() - compile_t0
                mem_report = executable_memory_report(executable)
                hlo_report = _inspect_executable_hlo(executable)
                dispatch_modes = sorted({ev['mode'] for ev in dispatch_events if 'mode' in ev})
                reusable_exec = None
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
                        remat_override, cur_remat_policy, reusable_exec,
                    )
                if log_compiles:
                    est_g = f'{admission.estimate_bytes / BYTES_PER_GIB:.3f}' if admission.estimate_bytes is not None else 'none'
                    bud_g = f'{admission.budget_bytes / BYTES_PER_GIB:.3f}' if admission.budget_bytes is not None else 'none'
                    print(f'[tc2-compile] grad_compile_done model={model} len={residue_total} backend={attention_backend} sb={subbatch_size} override={tri_override} remat={cur_remat_policy} status={admission.status} metric={admission.metric} est_gib={est_g} budget_gib={bud_g} elapsed={compile_wall_s:.3f}s', flush=True)
                if fits:
                    _append_candidate_event('selected', subbatch_size, tri_override, cur_remat_policy, remat_override, admission, mem_report, hlo_report, compile_wall_s, dispatch_modes)
                    return compiled_gradient, _make_record(subbatch_size, tri_override, cur_remat_policy, remat_override, admission, admission.status, mem_report, hlo_report, compile_wall_s, compiled_exec=reusable_exec)
                _append_candidate_event(
                    'rejected_memory_budget', subbatch_size, tri_override, cur_remat_policy, remat_override, admission, mem_report, hlo_report, compile_wall_s, dispatch_modes,
                    extra={'budget_bytes': admission.budget_bytes},
                )
                if native_cuda_trunk and not reclaimed_cuda_idle_vram:
                    reclaimed_cuda_idle_vram = True
                    closed_cfaf2 = 0
                    if allow_ext_tape_release:
                        try:
                            from bindcraft import _cfaf2_validator
                            closed_cfaf2 = int(_cfaf2_validator.shutdown_all_servers() or 0)
                        except Exception:
                            closed_cfaf2 = 0
                    pool_before = _gpu_memory.cuda_default_mempool_reserved_bytes()
                    _gpu_memory.trim_cuda_async_mempool(0)
                    pool_after = _gpu_memory.cuda_default_mempool_reserved_bytes()
                    gc.collect()
                    pool_freed = max(0, pool_before - pool_after)
                    history.append({
                        'event': 'memory_budget_cuda_idle_reclaim',
                        'subbatch_size': subbatch_size,
                        'closed_cfaf2_servers': closed_cfaf2,
                        'trimmed_mempool_bytes': pool_freed,
                    })
                    admission, fits = _admit_executable(
                        executable, param_bytes=param_bytes, mem_report=mem_report,
                        on_tpu=grad_on_tpu, fits_patched=fits_patched,
                    )
                    rank_bytes = admission.estimate_bytes if admission.estimate_bytes is not None else (
                        mem_report['claimed_bytes'] if mem_report is not None else None
                    )
                    if best_compiled is None or best_compiled[0] is compiled_gradient or (
                        rank_bytes is not None and (best_compiled[2] is None or rank_bytes < best_compiled[2])
                    ):
                        best_compiled = (
                            compiled_gradient, subbatch_size, rank_bytes, mem_report,
                            hlo_report, tri_override, admission, compile_wall_s, dispatch_modes,
                            remat_override, cur_remat_policy, reusable_exec,
                        )
                    if fits:
                        _append_candidate_event('selected_after_idle_reclaim', subbatch_size, tri_override, cur_remat_policy, remat_override, admission, mem_report, hlo_report, compile_wall_s, dispatch_modes)
                        return compiled_gradient, _make_record(subbatch_size, tri_override, cur_remat_policy, remat_override, admission, admission.status, mem_report, hlo_report, compile_wall_s, compiled_exec=reusable_exec)
                if self._retry_cuda_full_remat(model, complex_shapes):
                    history.append({'event': 'memory_budget_full_remat', 'subbatch_size': subbatch_size})
                    best_compiled = None
                    continue
                next_remat = _next_tpu_remat_tier()
                if next_remat is not None:
                    history.append({
                        'event': 'memory_budget_tpu_remat_fallback',
                        'subbatch_size': subbatch_size,
                        'from_tpu_remat_policy': cur_remat_policy,
                        'to_tpu_remat_policy': next_remat,
                    })
                    print(
                        f'{residue_total} padded residues exceeded memory budget with remat={cur_remat_policy}; '
                        f'retrying with remat={next_remat} (same subbatch {subbatch_size})',
                        flush=True,
                    )
                    remat_override = next_remat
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
            b_fn, b_sb, b_rank, b_mem, b_hlo, b_ovr, b_adm, b_wall, b_modes, b_remat_ovr, b_remat_pol, b_exec = best_tuple
            # Never report a rejected candidate as admitted.
            over_status = 'rejected_over_budget' if b_adm.status != 'unknown' else 'unknown'
            _append_candidate_event(
                event_name, b_sb, b_ovr, b_remat_pol, b_remat_ovr, b_adm, b_mem, b_hlo, b_wall, b_modes,
                extra={'admission_status': over_status, 'rank_bytes': b_rank},
            )
            return b_fn, _make_record(b_sb, b_ovr, b_remat_pol, b_remat_ovr, b_adm, over_status, b_mem, b_hlo, b_wall, compiled_exec=b_exec)
        if attention_backend == ATTENTION_FALLBACK_BACKEND:
            if best_compiled is not None:
                if not grad_on_tpu:
                    return _over_budget_record(best_compiled, 'selected_best_fallback_over_budget')
                raise MemoryError(_format_admission_memory_error('grad', residue_total, attention_backend, best_compiled[1], best_compiled[6]))
            assert last_compile_oom is not None
            raise last_compile_oom
        if native_cuda_trunk:
            if best_compiled is not None:
                if not grad_on_tpu:
                    return _over_budget_record(best_compiled, 'selected_best_over_budget_native_trunk')
                raise MemoryError(_format_admission_memory_error('grad', residue_total, attention_backend, best_compiled[1], best_compiled[6]))
            assert last_compile_oom is not None
            raise last_compile_oom
        if not self._allow_cuda_chunked_fallback(query_length):
            if best_compiled is not None:
                if not grad_on_tpu:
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
        extra_kw = {**({'design_template_hoist': True} if design_template_hoist else {}), **({'has_static_embeds': True} if has_static_embeds else {})}
        if has_trunk_slabs:
            extra_kw.update(has_trunk_slabs=has_trunk_slabs)
        return self._fit_widest_shard(
            model, complex_shapes, reference_shapes, losses, gradient_arguments,
            shape_signature, ATTENTION_FALLBACK_BACKEND, residue_total, query_length,
            num_recycle=num_recycle, target_flexibility=target_flexibility,
            large_complex_initialization=large_complex_initialization,
            contiguous_prefix_mask=contiguous_prefix_mask,
            state_sm90_modes=state_sm90_modes,
            _fallback_history=history,
            _prior_backend_best_bytes=prior_best,
            _initial_remat_override=remat_override,
            allow_ext_tape_release=allow_ext_tape_release,
            **extra_kw,
        )

    def _widest_shard_that_fits(self, *args, **kwargs):
        fn, rec = self._fit_widest_shard(*args, **kwargs)
        return fn, rec.executed_attention_backend, rec.executed_subbatch_size

    def _compiled_sequence_gradients(self, model: str, complex_shapes: tuple[tuple[str, tuple[str, ...], tuple[int, ...]], ...], reference_shapes: tuple[tuple[str, tuple[str, ...], tuple[int, ...]], ...], losses: dict[str, DesignLoss], attention_backend: str | None=None, subbatch_size: int | None | str='auto', *, num_recycle: int | None=None, target_flexibility: float | None=None, large_complex_initialization: bool | None=None, tri_attn_override: str | None=None, contiguous_prefix_mask: bool=False, state_sm90_modes: tuple[tuple[str, str], ...]=(), tpu_remat_override: str | None=None, design_template_hoist: bool=False, has_static_embeds: bool=False, has_trunk_slabs: bool=False) -> Callable:
        if has_trunk_slabs or self._use_metal_dispatch():
            return self._compiled_sequence_gradients_metal(
                model, complex_shapes, reference_shapes, losses, attention_backend, subbatch_size,
                num_recycle=num_recycle, target_flexibility=target_flexibility,
                large_complex_initialization=large_complex_initialization,
                tri_attn_override=tri_attn_override, contiguous_prefix_mask=contiguous_prefix_mask,
                state_sm90_modes=state_sm90_modes, has_static_embeds=has_static_embeds,
                has_trunk_slabs=has_trunk_slabs,
            )
        if self._use_tpu_dispatch():
            return self._compiled_sequence_gradients_tpu(
                model, complex_shapes, reference_shapes, losses, attention_backend, subbatch_size,
                num_recycle=num_recycle, target_flexibility=target_flexibility,
                large_complex_initialization=large_complex_initialization,
                tri_attn_override=tri_attn_override, contiguous_prefix_mask=contiguous_prefix_mask,
                state_sm90_modes=state_sm90_modes, tpu_remat_override=tpu_remat_override,
                design_template_hoist=design_template_hoist, has_static_embeds=has_static_embeds,
            )
        model_family = self.model_families[model]
        num_recycle = self.num_recycle if num_recycle is None else num_recycle
        target_flexibility = self.target_flexibility if target_flexibility is None else target_flexibility
        large_complex_initialization = self.large_complex_initialization if large_complex_initialization is None else large_complex_initialization
        attention_backend = attention_backend or self.attention_backend
        state_subbatch_sizes = self._grad_state_subbatch_sizes(complex_shapes, attention_backend, subbatch_size)
        normalized_sm90_modes = tuple(state_sm90_modes)
        remat_config = self._grad_remat_config(model_family, complex_shapes)
        use_native_trunk_arg = self._native_trunk_model_eligible(
            model, require_bwd=True, complex_shapes=complex_shapes
        )[0]
        cache_key = self._grad_compile_cache_key(model_family, complex_shapes, reference_shapes, losses, attention_backend, subbatch_size, remat_config=remat_config, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization, contiguous_prefix_mask=contiguous_prefix_mask, state_sm90_modes=normalized_sm90_modes, tri_attn_override=tri_attn_override, has_static_embeds=has_static_embeds, use_native_trunk=use_native_trunk_arg)
        with self._state_lock:
            compiled_gradient, grad_gen = self._grad_cache_get_with_gen(cache_key)
        if compiled_gradient is None:
            # Read the decision from the same snapshot used to key this compilation.
            _, force_full_remat = remat_config
            state_mode_map = dict(normalized_sm90_modes)
            has_kv_perm_state = any(mode == 'kv_perm' for _, mode in normalized_sm90_modes)
            default_mode = 'prefix' if contiguous_prefix_mask else 'off'
            state_lengths = tuple(sum(cl) for _, _, cl in complex_shapes)
            ms_budget_key = (
                (len(state_lengths), tuple(sorted(state_lengths)))
                if (use_native_trunk_arg and len(state_lengths) > 1)
                else ()
            )
            state_alphafold_runners = {
                state_name: self._alphafold_runner(
                    model_family,
                    sb,
                    attention_backend,
                    is_validation=False,
                    force_full_remat=force_full_remat,
                    contiguous_prefix_mask=(state_mode_map.get(state_name, default_mode) == 'prefix'),
                    tri_attn_kv_perm_enabled=(state_mode_map.get(state_name, default_mode) == 'kv_perm'),
                    multi_state_budget_key=ms_budget_key,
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
                        multi_state_budget_key=ms_budget_key,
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
            atom_pos_dtype = jnp.float32 if tpu.is_tpu_backend() else jnp.float16
            def predict_complex_arrays(alphafold_runner: 'af_model.RunModel', recycle_runner: 'af_model.RunModel | None', model_parameters: Array, key: Array, chain_names: tuple[str, ...], chain_lengths: tuple[int, ...], sequence: Array, atoms: Array, atom_mask: Array, flags: Array, residue_index: Array, dropout: Array, softmax_weight: Array, one_hot_weight: Array, temperature: Array, logit_scale: Array, tri_attn_kv_perm: Array | None=None, static_embeds: dict[str, Array] | None=None, native_trunk_slab: object=None):
                asym_id = residue_chain_ids(chain_lengths)
                entity_id = residue_entity_ids(chain_names, chain_lengths, multi_chain_binders)
                seq_mask = real_residue_weights(flags)
                sequence_features, sequence_profile = prepare_design_sequence_features(sequence, flags, softmax_weight, one_hot_weight, temperature, logit_scale, amino_acid_bias)
                model_residue_index = monomer_chain_break_indices(chain_lengths, residue_index, seq_mask) if model_family[0] == 'monomer' and len(chain_names) > 1 else residue_index
                model_inputs = alphafold_input_features(sequence_features, sequence_profile, atoms, atom_mask, model_residue_index, asym_id, seq_mask, flags, dropout, cyclic_offset_mode, entity_id, target_flexibility, large_complex_initialization, tri_attn_kv_perm=tri_attn_kv_perm)
                # alphafold_input_features() always constructs extra_msa_mask as jnp.zeros((1, length)).
                model_inputs['_tc2_extra_mask_proven_empty'] = cuda_engine.extra_mask_proof()
                if static_embeds is not None:
                    model_inputs = {**model_inputs, **static_embeds}
                if native_trunk_slab is not None:
                    if isinstance(native_trunk_slab, dict):
                        if native_trunk_slab.get('evo') is not None:
                            model_inputs['_tc2_trunk_slab'] = native_trunk_slab['evo']
                        if native_trunk_slab.get('tmpl') is not None:
                            model_inputs['_tc2_tmpl_slab'] = native_trunk_slab['tmpl']
                        if native_trunk_slab.get('extra') is not None:
                            model_inputs['_tc2_extra_slab'] = native_trunk_slab['extra']
                        if native_trunk_slab.get('sm') is not None:
                            model_inputs['_tc2_sm_slab'] = native_trunk_slab['sm']
                    else:
                        model_inputs['_tc2_trunk_slab'] = native_trunk_slab
                if tri_attn_override is not None:
                    with tpu.tri_attn_mode_override_context(tri_attn_override):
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
            def sequence_design_loss(model_parameters: Array, key: Array, sequences: dict[str, Array], state_templates: dict[str, dict[str, Array]], reference_templates: dict[str, dict[str, Array]], weights: dict[str, Array], frozen_interfaces: dict[str, dict[str, Array]], dropout: Array, softmax_weight: Array, one_hot_weight: Array, temperature: Array, logit_scale: Array, state_kv_perms: dict[str, Array], state_static_embeds: dict[str, dict[str, Array]], native_trunk_slab: object=None):
                with _tpu_runtime_policy_context(tpu_policy), cuda_engine.multi_state_context(tuple(sum(cl) for _, _, cl in complex_shapes)):
                    protein_states: ProteinStates = {}
                    predictions: StructurePredictions = {}
                    prediction_arrays: dict[str, tuple[Array, Array, dict]] = {}
                    for state_name, state_chain_names, chain_lengths in complex_shapes:
                        template = state_templates[state_name]
                        original_complex, predicted_complex, predicted_atom_positions, predicted_atom_mask, metrics = predict_complex_arrays(state_alphafold_runners[state_name], state_recycle_runners.get(state_name), model_parameters, key, state_chain_names, chain_lengths, jnp.concatenate([sequences[chain_name] for chain_name in state_chain_names], axis=0), template['atoms'], template['atom_mask'], template['flags'], template['residue_index'], dropout, softmax_weight, one_hot_weight, temperature, logit_scale, tri_attn_kv_perm=state_kv_perms.get(state_name), static_embeds=state_static_embeds.get(state_name), native_trunk_slab=native_trunk_slab)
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
            value_and_grad = jax.value_and_grad(sequence_design_loss, argnums=2, has_aux=True)

            @jax.jit
            def compiled_gradient(params, key, sequences, templates, references, weights, interfaces,
                                  dropout, softmax_weight, one_hot_weight, temperature, logit_scale, *extra):
                # The optimizer is part of the lowered executable and its argument
                # signature, so admission and first-run fences cover the entire step.
                step = extra[-1] if extra and isinstance(extra[-1], _FusedUpdate) else None
                # Match the optional argument order in sequence_gradients for all combinations.
                inputs = extra[:-1] if step is not None else extra
                if len(inputs) != sum((has_kv_perm_state, has_static_embeds, use_native_trunk_arg)):
                    raise ValueError('Unexpected optional inputs for compiled sequence gradients')
                optional = iter(inputs)
                result, grads = value_and_grad(
                    params, key, sequences, templates, references, weights, interfaces,
                    dropout, softmax_weight, one_hot_weight, temperature, logit_scale,
                    next(optional) if has_kv_perm_state else {},
                    next(optional) if has_static_embeds else {},
                    next(optional) if use_native_trunk_arg else None,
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

    def _compiled_sequence_gradients_metal(self, model: str, complex_shapes: tuple[tuple[str, tuple[str, ...], tuple[int, ...]], ...], reference_shapes: tuple[tuple[str, tuple[str, ...], tuple[int, ...]], ...], losses: dict[str, DesignLoss], attention_backend: str | None=None, subbatch_size: int | None | str='auto', *, num_recycle: int | None=None, target_flexibility: float | None=None, large_complex_initialization: bool | None=None, tri_attn_override: str | None=None, contiguous_prefix_mask: bool=False, state_sm90_modes: tuple[tuple[str, str], ...]=(), has_static_embeds: bool=False, has_trunk_slabs: bool=False) -> Callable:
        model_family = self.model_families[model]
        num_recycle = self.num_recycle if num_recycle is None else num_recycle
        target_flexibility = self.target_flexibility if target_flexibility is None else target_flexibility
        large_complex_initialization = self.large_complex_initialization if large_complex_initialization is None else large_complex_initialization
        attention_backend = attention_backend or self.attention_backend
        state_subbatch_sizes = self._grad_state_subbatch_sizes(complex_shapes, attention_backend, subbatch_size)
        normalized_sm90_modes = tuple(state_sm90_modes)
        remat_config = self._grad_remat_config(model_family, complex_shapes)
        cache_key = self._grad_compile_cache_key(model_family, complex_shapes, reference_shapes, losses, attention_backend, subbatch_size, remat_config=remat_config, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization, contiguous_prefix_mask=contiguous_prefix_mask, state_sm90_modes=normalized_sm90_modes, tri_attn_override=tri_attn_override, has_static_embeds=has_static_embeds, has_trunk_slabs=has_trunk_slabs)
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
            atom_pos_dtype = jnp.float32 if tpu.is_tpu_backend() else jnp.float16
            def predict_complex_arrays(alphafold_runner: 'af_model.RunModel', recycle_runner: 'af_model.RunModel | None', model_parameters: Array, key: Array, chain_names: tuple[str, ...], chain_lengths: tuple[int, ...], sequence: Array, atoms: Array, atom_mask: Array, flags: Array, residue_index: Array, dropout: Array, softmax_weight: Array, one_hot_weight: Array, temperature: Array, logit_scale: Array, tri_attn_kv_perm: Array | None=None, static_embeds: dict[str, Array] | None=None, trunk_slabs: dict[str, Array] | None=None):
                asym_id = residue_chain_ids(chain_lengths)
                entity_id = residue_entity_ids(chain_names, chain_lengths, multi_chain_binders)
                seq_mask = real_residue_weights(flags)
                sequence_features, sequence_profile = prepare_design_sequence_features(sequence, flags, softmax_weight, one_hot_weight, temperature, logit_scale, amino_acid_bias)
                model_residue_index = monomer_chain_break_indices(chain_lengths, residue_index, seq_mask) if model_family[0] == 'monomer' and len(chain_names) > 1 else residue_index
                model_inputs = alphafold_input_features(sequence_features, sequence_profile, atoms, atom_mask, model_residue_index, asym_id, seq_mask, flags, dropout, cyclic_offset_mode, entity_id, target_flexibility, large_complex_initialization, tri_attn_kv_perm=tri_attn_kv_perm)
                if static_embeds is not None:
                    model_inputs = {**model_inputs, **static_embeds}
                if trunk_slabs is not None:
                    model_inputs = {**model_inputs, **trunk_slabs}
                if tri_attn_override is not None:
                    with tpu.tri_attn_mode_override_context(tri_attn_override):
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
            def sequence_design_loss(model_parameters: Array, key: Array, sequences: dict[str, Array], state_templates: dict[str, dict[str, Array]], reference_templates: dict[str, dict[str, Array]], weights: dict[str, Array], frozen_interfaces: dict[str, dict[str, Array]], dropout: Array, softmax_weight: Array, one_hot_weight: Array, temperature: Array, logit_scale: Array, state_kv_perms: dict[str, Array], state_static_embeds: dict[str, dict[str, Array]], trunk_slabs: dict[str, Array] | None):
                with _tpu_runtime_policy_context(tpu_policy), cuda_engine.multi_state_context(tuple(sum(cl) for _, _, cl in complex_shapes)):
                    protein_states: ProteinStates = {}
                    predictions: StructurePredictions = {}
                    prediction_arrays: dict[str, tuple[Array, Array, dict]] = {}
                    for state_name, state_chain_names, chain_lengths in complex_shapes:
                        template = state_templates[state_name]
                        original_complex, predicted_complex, predicted_atom_positions, predicted_atom_mask, metrics = predict_complex_arrays(state_alphafold_runners[state_name], state_recycle_runners.get(state_name), model_parameters, key, state_chain_names, chain_lengths, jnp.concatenate([sequences[chain_name] for chain_name in state_chain_names], axis=0), template['atoms'], template['atom_mask'], template['flags'], template['residue_index'], dropout, softmax_weight, one_hot_weight, temperature, logit_scale, tri_attn_kv_perm=state_kv_perms.get(state_name), static_embeds=state_static_embeds.get(state_name), trunk_slabs=trunk_slabs)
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
            value_and_grad = jax.value_and_grad(sequence_design_loss, argnums=2, has_aux=True)

            @jax.jit
            def compiled_gradient(params, key, sequences, templates, references, weights, interfaces,
                                  dropout, softmax_weight, one_hot_weight, temperature, logit_scale, *extra):
                # The optimizer is part of the lowered executable and its argument
                # signature, so admission and first-run fences cover the entire step.
                step = extra[-1] if extra and isinstance(extra[-1], _FusedUpdate) else None
                inputs = extra[:-1] if step is not None else extra
                if len(inputs) != sum((has_kv_perm_state, has_static_embeds, has_trunk_slabs)):
                    raise ValueError('Unexpected optional inputs for compiled sequence gradients')
                optional = iter(inputs)
                result, grads = value_and_grad(
                    params, key, sequences, templates, references, weights, interfaces,
                    dropout, softmax_weight, one_hot_weight, temperature, logit_scale,
                    next(optional) if has_kv_perm_state else {},
                    next(optional) if has_static_embeds else {},
                    next(optional) if has_trunk_slabs else None,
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

    def _compiled_sequence_gradients_tpu(self, model: str, complex_shapes: tuple[tuple[str, tuple[str, ...], tuple[int, ...]], ...], reference_shapes: tuple[tuple[str, tuple[str, ...], tuple[int, ...]], ...], losses: dict[str, DesignLoss], attention_backend: str | None=None, subbatch_size: int | None | str='auto', *, num_recycle: int | None=None, target_flexibility: float | None=None, large_complex_initialization: bool | None=None, tri_attn_override: str | None=None, contiguous_prefix_mask: bool=False, state_sm90_modes: tuple[tuple[str, str], ...]=(), tpu_remat_override: str | None=None, design_template_hoist: bool=False, has_static_embeds: bool=False) -> Callable:
        model_family = self.model_families[model]
        num_recycle = self.num_recycle if num_recycle is None else num_recycle
        target_flexibility = self.target_flexibility if target_flexibility is None else target_flexibility
        large_complex_initialization = self.large_complex_initialization if large_complex_initialization is None else large_complex_initialization
        attention_backend = attention_backend or self.attention_backend
        state_subbatch_sizes = self._grad_state_subbatch_sizes(complex_shapes, attention_backend, subbatch_size)
        normalized_sm90_modes = tuple(state_sm90_modes)
        remat_config = self._grad_remat_config(model_family, complex_shapes)
        extra_kw = {**({'design_template_hoist': True} if design_template_hoist else {}), **({'has_static_embeds': True} if has_static_embeds else {})}
        cache_key = self._grad_compile_cache_key(model_family, complex_shapes, reference_shapes, losses, attention_backend, subbatch_size, remat_config=remat_config, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization, contiguous_prefix_mask=contiguous_prefix_mask, state_sm90_modes=normalized_sm90_modes, tri_attn_override=tri_attn_override, tpu_remat_override=tpu_remat_override, **extra_kw)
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
                    tpu_remat_override=tpu_remat_override,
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
            tpu_policy = _active_design_policy(getattr(self, 'tpu_runtime_policy', None))
            stop_grad_params = tpu.is_tpu_backend() and tpu.stop_grad_params_enabled()
            design_hoist = bool(design_template_hoist) and tpu.is_tpu_backend()
            atom_pos_dtype = jnp.float32 if tpu.is_tpu_backend() else jnp.float16
            def predict_complex_arrays(alphafold_runner: 'af_model.RunModel', recycle_runner: 'af_model.RunModel | None', model_parameters: Array, key: Array, chain_names: tuple[str, ...], chain_lengths: tuple[int, ...], sequence: Array, atoms: Array, atom_mask: Array, flags: Array, residue_index: Array, dropout: Array, softmax_weight: Array, one_hot_weight: Array, temperature: Array, logit_scale: Array, tri_attn_kv_perm: Array | None=None, hoisted_state_templates: dict | None=None, static_embeds: dict[str, Array] | None=None):
                asym_id = residue_chain_ids(chain_lengths)
                entity_id = residue_entity_ids(chain_names, chain_lengths, multi_chain_binders)
                seq_mask = real_residue_weights(flags)
                sequence_features, sequence_profile = prepare_design_sequence_features(sequence, flags, softmax_weight, one_hot_weight, temperature, logit_scale, amino_acid_bias)
                model_residue_index = monomer_chain_break_indices(chain_lengths, residue_index, seq_mask) if model_family[0] == 'monomer' and len(chain_names) > 1 else residue_index
                model_inputs = alphafold_input_features(sequence_features, sequence_profile, atoms, atom_mask, model_residue_index, asym_id, seq_mask, flags, False if hoisted_state_templates is not None else dropout, cyclic_offset_mode, entity_id, target_flexibility, large_complex_initialization, tri_attn_kv_perm=tri_attn_kv_perm, static_embeds=static_embeds)
                if hoisted_state_templates is not None:
                    # Static Python False guarantees should_skip_dropout() == True (0 RNG keys consumed).
                    model_inputs['use_dropout'] = False
                    model_inputs['hoisted_template_pair'] = jax.lax.stop_gradient(hoisted_state_templates['hoisted_template_pair'])
                    if 'hoisted_template_torsion' in hoisted_state_templates:
                        model_inputs['hoisted_template_torsion'] = jax.tree.map(jax.lax.stop_gradient, hoisted_state_templates['hoisted_template_torsion'])
                if tri_attn_override is not None:
                    with tpu.tri_attn_mode_override_context(tri_attn_override):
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
            def _eval_sequence_design_loss(model_parameters: Array, key: Array, sequences: dict[str, Array], state_templates: dict[str, dict[str, Array]], reference_templates: dict[str, dict[str, Array]], weights: dict[str, Array], frozen_interfaces: dict[str, dict[str, Array]], dropout: Array, softmax_weight: Array, one_hot_weight: Array, temperature: Array, logit_scale: Array, state_kv_perms: dict[str, Array], hoisted_templates: dict[str, dict] | None=None, state_static_embeds: dict[str, dict[str, Array]] | None=None):
                with _tpu_runtime_policy_context(tpu_policy), cuda_engine.multi_state_context(tuple(sum(cl) for _, _, cl in complex_shapes)):
                    if stop_grad_params:
                        # Prevent dead parameter VJP tracing across Pallas custom_vjp layers on TPU.
                        model_parameters = jax.tree.map(jax.lax.stop_gradient, model_parameters)
                    protein_states: ProteinStates = {}
                    predictions: StructurePredictions = {}
                    prediction_arrays: dict[str, tuple[Array, Array, dict]] = {}
                    for state_name, state_chain_names, chain_lengths in complex_shapes:
                        template = state_templates[state_name]
                        hoisted_state = hoisted_templates.get(state_name) if (design_hoist and hoisted_templates) else None
                        static_state = state_static_embeds.get(state_name) if (has_static_embeds and state_static_embeds) else None
                        original_complex, predicted_complex, predicted_atom_positions, predicted_atom_mask, metrics = predict_complex_arrays(state_alphafold_runners[state_name], state_recycle_runners.get(state_name), model_parameters, key, state_chain_names, chain_lengths, jnp.concatenate([sequences[chain_name] for chain_name in state_chain_names], axis=0), template['atoms'], template['atom_mask'], template['flags'], template['residue_index'], dropout, softmax_weight, one_hot_weight, temperature, logit_scale, tri_attn_kv_perm=state_kv_perms.get(state_name), hoisted_state_templates=hoisted_state, static_embeds=static_state)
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
            if has_kv_perm_state or design_hoist or has_static_embeds:
                def sequence_design_loss(model_parameters: Array, key: Array, sequences: dict[str, Array], state_templates: dict[str, dict[str, Array]], reference_templates: dict[str, dict[str, Array]], weights: dict[str, Array], frozen_interfaces: dict[str, dict[str, Array]], dropout: Array, softmax_weight: Array, one_hot_weight: Array, temperature: Array, logit_scale: Array, *extra_args):
                    idx = 0
                    kv_perms = {}
                    if has_kv_perm_state:
                        kv_perms = extra_args[idx]
                        idx += 1
                    hoisted = None
                    if design_hoist:
                        hoisted = extra_args[idx]
                        idx += 1
                    static_embs = None
                    if has_static_embeds:
                        static_embs = extra_args[idx]
                        idx += 1
                    return _eval_sequence_design_loss(model_parameters, key, sequences, state_templates, reference_templates, weights, frozen_interfaces, dropout, softmax_weight, one_hot_weight, temperature, logit_scale, kv_perms, hoisted, static_embs)
            else:
                def sequence_design_loss(model_parameters: Array, key: Array, sequences: dict[str, Array], state_templates: dict[str, dict[str, Array]], reference_templates: dict[str, dict[str, Array]], weights: dict[str, Array], frozen_interfaces: dict[str, dict[str, Array]], dropout: Array, softmax_weight: Array, one_hot_weight: Array, temperature: Array, logit_scale: Array):
                    return _eval_sequence_design_loss(model_parameters, key, sequences, state_templates, reference_templates, weights, frozen_interfaces, dropout, softmax_weight, one_hot_weight, temperature, logit_scale, {}, None, None)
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

        raw_cuda_multi_fused = kernel_env('BC2_CUDA_MULTI_MODEL_FUSED', '').strip().lower()
        cuda_multi_model_fused = (
            cuda_engine.is_cuda_backend()
            and (raw_cuda_multi_fused in _TC2_TRUE_VALUES if raw_cuda_multi_fused else True)
        )
        raw_metal_fused = kernel_env('TC2_METAL_FUSED_SESSION', '').strip().lower()
        metal_multi_model_fused = (
            metal_engine.is_metal_backend()
            and (
                raw_metal_fused in ('1', 'true', 't', 'yes', 'y', 'on')
                if raw_metal_fused
                else True
            )
        )
        if (not self.fast_kernels or (len(self.models) != 1 and not (cuda_multi_model_fused or metal_multi_model_fused))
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

    @staticmethod
    def _prepared_array_sig(value) -> tuple:
        return (
            type(value),
            getattr(value, 'shape', None),
            getattr(value, 'dtype', None),
            bool(getattr(getattr(value, 'aval', value), 'weak_type', False)),
            getattr(value, 'sharding', None),
        )

    def _prepared_env_snapshot(self) -> tuple:
        env_get = _engine.kernel_env
        keys = self._PREPARED_ENV_KEYS
        return (cuda_engine.native_trunk_env_signature(), tuple(map(env_get, keys)))

    def _cuda_prepared_method_refs(self) -> tuple:
        return (
            self._alphafold_runner,
            self._widest_shard_that_fits,
            self._get_native_trunk_slab,
            self._native_trunk_model_eligible,
            self._static_embed_cache_active,
            self._get_or_compute_state_static_embeds,
            self._cached_sm90_tri_attn_layout,
            self._cuda_kernel_env_identity,
            self._grad_remat_identity,
            self._static_no_dropout,
            self._device_call_key,
            self._pack_gradient_inputs,
            self._cached_device_scalar,
            self._effective_length_bucket_size,
            cuda_engine.native_trunk_enabled,
            cuda_engine.native_aux_enabled,
            cuda_engine.native_sm_enabled,
            cuda_engine.prepare_dispatch,
        )

    @staticmethod
    def _prepared_helper_refs() -> tuple:
        return (
            executable_fits,
            resident_design_bytes,
            af_utils.bf16_pair_output_env_enabled,
            _static_pack_cache_enabled,
            _fence_every_step_enabled,
            _default_backend_is_tpu_fail_closed,
            recycled_alphafold_outputs,
            alphafold_prediction_metrics,
            collect_shared_chains,
            canonical_state_names,
            canonical_chain_names,
            renamed_state_losses,
            frozen_interface_arguments,
            pad_design_chains,
        )

    def _prepared_model_state_sig(self, model: str) -> _PreparedModelStateSig:
        return _PreparedModelStateSig(
            model_family=self.model_families.get(model),
            num_recycle=self.num_recycle,
            target_flexibility=self.target_flexibility,
            large_complex_initialization=self.large_complex_initialization,
            target_pad_length=self.target_pad_length,
            length_bucket_size=self.length_bucket_size,
            auto_length_bucket=getattr(self, '_auto_length_bucket', False),
            variable_length=getattr(self, 'variable_length', None),
            multi_chain_binders=self.multi_chain_binders,
            cyclic_offset_mode=self.cyclic_offset_mode,
            fast_kernels=bool(self.fast_kernels),
            is_validation=bool(self.is_validation),
            use_cueq=bool(getattr(self, 'use_cueq', False)),
            use_remat=bool(getattr(self, 'use_remat', True)),
            remat_policy=getattr(self, 'remat_policy', None),
            attention_backend=getattr(self, 'attention_backend', None),
            subbatch_size=getattr(self, 'subbatch_size', None),
            tpu_kernel_config=getattr(self, 'tpu_kernel_config', ()),
            target_chain=getattr(self, 'target_chain', None),
            full_remat_retries=frozenset(getattr(self, '_full_remat_retries', ())),
            accel_fast_kernels=bool(accel.fast_kernels_enabled()),
            default_backend=jax.default_backend(),
            jax_default_device=getattr(jax.config, 'jax_default_device', None),
            jax_enable_x64=bool(getattr(jax.config, 'jax_enable_x64', False)),
            jax_threefry_partitionable=bool(getattr(jax.config, 'jax_threefry_partitionable', False)),
            jax_default_matmul_precision=getattr(jax.config, 'jax_default_matmul_precision', None),
            jax_enable_checks=bool(getattr(jax.config, 'jax_enable_checks', False)),
            jax_disable_jit=bool(getattr(jax.config, 'jax_disable_jit', False)),
            amino_acid_bias_id=id(self.amino_acid_bias),
            jax_compile_context=_jax_compile_context_key(),
        )

    def _purge_stale_grad_helpers_locked(self, live_helpers: tuple) -> None:
        prep_cache = self.__dict__.get('_prepared_native_calls')
        keep_keys = {
            pv.grad_compile_key for pv in prep_cache.values()
            if pv.helper_refs == live_helpers
        } if prep_cache else set()
        gc_cache = self.__dict__.get('gradient_compile_cache')
        if gc_cache is not None:
            gc_map = gc_cache.compiled_functions
            gc_gens = getattr(gc_cache, '_generations', None)
            stale_keys = [k for k in list(gc_map) if k not in keep_keys]
            for k in stale_keys:
                gc_map.pop(k, None)
                if gc_gens is not None:
                    gc_gens.pop(k, None)
                self._invalidate_grad_compile_key(k)
            if gc_gens is not None:
                orphan_gens = [k for k in list(gc_gens) if k not in gc_map]
                for k in orphan_gens:
                    gc_gens.pop(k, None)
                    self._invalidate_grad_compile_key(k)
        for pack_attr in ('_grad_static_pack_cache', '_pred_static_pack_cache', '_private_renamed_partials'):
            pack_cache = self.__dict__.get(pack_attr)
            if pack_cache is not None:
                pack_cache.clear()
        if prep_cache:
            stale_prep = [pm for pm, pv in prep_cache.items() if pv.helper_refs != live_helpers]
            for pm in stale_prep:
                self._drop_prepared_call_locked(pm)
        self._last_grad_helper_refs = live_helpers

    def _drop_prepared_call_locked(self, prep_key: tuple, expected: _PreparedNativeCall | _MetalPreparedNativeCall | None = None) -> None:
        prep_cache = self.__dict__.get('_prepared_native_calls')
        if not prep_cache:
            return
        cur = prep_cache.get(prep_key)
        if cur is not None and (expected is None or cur is expected):
            prep_cache.pop(prep_key, None)

    def _capture_static_embed_runner_checks(
        self,
        model: str,
        complex_shapes: tuple,
        target_flexibility: float,
        cuda_env_id: tuple,
        remat_identity: tuple,
    ) -> tuple | None:
        runner_fn = self._alphafold_runner
        live_sb = resolve_subbatch_size(4, self.subbatch_size, fast_kernels=self.fast_kernels, attention_backend=self.attention_backend)
        if getattr(runner_fn, '__func__', runner_fn) is not _BASE_ALPHAFOLD_RUNNER:
            return None
        live_runner = runner_fn(
            self.model_families[model], live_sb,
            _cuda_env_id=cuda_env_id, _remat_id=remat_identity,
        )
        r_key = getattr(getattr(self, '_tls', None), 'last_alphafold_runner_key', None)
        if r_key is None:
            return None
        if live_runner is None or not hasattr(live_runner, 'config'):
            return None
        evo_cfg = live_runner.config.model.embeddings_and_evoformer
        gc = live_runner.config.model.global_config
        checks = []
        for _, _, chain_lengths in complex_shapes:
            p_len = sum(chain_lengths)
            _, _, live_flags = _static_embed_live_flags(
                evo_cfg, gc,
                target_flexibility=target_flexibility,
                cyclic_offset_mode=self.cyclic_offset_mode,
                padded_len=p_len,
                chain_lengths=chain_lengths,
                dev_tag='',
            )
            checks.append((r_key, live_runner, p_len, chain_lengths, live_flags))
        return tuple(checks)

    def _try_run_prepared_native_call(
        self,
        model: str,
        protein_states: ProteinStates,
        losses: dict[str, DesignLoss],
        softmax_weight: float,
        one_hot_weight: float,
        temperature: float,
        logit_scale: float,
        compile_only: bool,
        fused_update: _FusedUpdate | None = None,
        _fused_info: tuple | None = None,
    ) -> tuple[bool, tuple | None, tuple | None]:
        prep_cache = self.__dict__.get('_prepared_native_calls')
        if not prep_cache:
            return False, None, None
        if fused_update is not None:
            fused_info = _fused_info if _fused_info is not None else _prepared_fused_key(fused_update)
            if fused_info is None:
                return False, None, None
            prep_key = (model, fused_info[0])
        else:
            fused_info = None
            prep_key = model
        with self._state_lock:
            prep = prep_cache.get(prep_key)
        if prep is None:
            return False, None, None
        if fused_update is not None and (
            prep.fused_update_fn is not fused_update.update
            or prep.fused_chains != fused_update.chains
            or prep.fused_mask_keys != fused_info[3]
            or prep.fused_mask_sigs != fused_info[4]
            or prep.fused_state_treedef != fused_info[1]
            or prep.fused_state_leaf_sigs != fused_info[2]
        ):
            with self._state_lock:
                self._drop_prepared_call_locked(prep_key, prep)
            return False, None, None
        env_mismatch = self._prepared_env_snapshot() != prep.raw_env
        method_mismatch = self._cuda_prepared_method_refs() != prep.method_refs
        helper_mismatch = self._prepared_helper_refs() != prep.helper_refs
        state_mismatch = self._prepared_model_state_sig(model) != prep.model_state_sig
        if env_mismatch or method_mismatch or helper_mismatch or state_mismatch:
            with self._state_lock:
                is_current = prep_cache.get(prep_key) is prep
                if is_current:
                    prep_cache.pop(prep_key, None)
                    if helper_mismatch:
                        live_helpers = self._prepared_helper_refs()
                        if live_helpers != prep.helper_refs:
                            self._purge_stale_grad_helpers_locked(live_helpers)
            return False, None, None
        if prep.static_embed_runner_checks:
            tf_val = prep.model_state_sig.target_flexibility
            cyc_val = prep.model_state_sig.cyclic_offset_mode
            try:
                for _, r_obj, p_len, c_lens, exp_flags in prep.static_embed_runner_checks:
                    _, _, live_flags = _static_embed_live_flags(
                        r_obj.config.model.embeddings_and_evoformer,
                        r_obj.config.model.global_config,
                        target_flexibility=tf_val,
                        cyclic_offset_mode=cyc_val,
                        padded_len=p_len,
                        chain_lengths=c_lens,
                        dev_tag='',
                    )
                    if live_flags != exp_flags:
                        with self._state_lock:
                            self._drop_prepared_call_locked(prep_key, prep)
                        return False, None, None
            except Exception:
                with self._state_lock:
                    self._drop_prepared_call_locked(prep_key, prep)
                return False, None, None
        # Validate protein_states topology and static array identities.
        if type(protein_states) is not dict or len(protein_states) != len(prep.state_specs):
            return False, None, None
        raw_shared_seqs: dict[str, Array] = {}
        orig_shared_chains: dict[str, Protein] = {}
        for s_name, chain_specs in prep.state_specs:
            comp = protein_states.get(s_name)
            if type(comp) is not dict or len(comp) != len(chain_specs):
                return False, None, None
            for c_name, atoms_ref, amask_ref, flags_ref, residx_ref, is_pure_tmpl, seq_ref, seq_sig in chain_specs:
                p = comp.get(c_name)
                if p is None:
                    return False, None, None
                if (
                    p.atoms is not atoms_ref
                    or p.atom_mask is not amask_ref
                    or p.flags is not flags_ref
                    or p.residue_index is not residx_ref
                ):
                    return False, None, None
                seq = p.sequence
                if is_pure_tmpl and seq is not seq_ref:
                    return False, None, None
                if self._prepared_array_sig(seq) != seq_sig:
                    return False, None, None
                if c_name not in raw_shared_seqs:
                    raw_shared_seqs[c_name] = seq
                    orig_shared_chains[c_name] = p
                elif seq is not raw_shared_seqs[c_name]:
                    return False, None, None
        # Validate losses topology, callable identities, partial keywords, interface masks, required states, and weights.
        if type(losses) is not dict or len(losses) != len(prep.loss_specs):
            return False, None, None
        if not _loss_partial_checks_match(prep.loss_partial_checks):
            with self._state_lock:
                self._drop_prepared_call_locked(prep_key, prep)
            return False, None, None
        weights_dict = prep.weights_dict
        for l_name, l_fn, l_req, l_wtype, l_wval, l_canon in prep.loss_specs:
            entry = losses.get(l_name)
            if (
                entry is None
                or entry.function is not l_fn
                or entry.required_states != l_req
                or entry.interface_mask is not None
            ):
                return False, None, None
            ew = entry.weight
            if type(ew) is not l_wtype or l_wtype not in (bool, int, float):
                return False, None, None
            if ew != l_wval:
                return False, None, None
        # Validate params snapshot + in-place dict mutations + cache tokens + key under a single lock acquire.
        with self._state_lock:
            if self.model_parameters.get(model) is not prep.params_snapshot:
                self._drop_prepared_call_locked(prep_key, prep)
                return False, None, None
            if self._param_tree_sigs.get(model) != prep.param_tree_sig or getattr(self, '_param_gen', 0) != prep.param_gen:
                self._drop_prepared_call_locked(prep_key, prep)
                return False, None, None
            if not _dict_checks_match(prep.param_dchecks):
                self._drop_prepared_call_locked(prep_key, prep)
                return False, None, None
            if (
                self.shape_attention_backend.get(prep.shape_signature) != prep.cached_backend
                or self.shape_subbatch_size.get(prep.shape_signature) != prep.cached_subbatch
                or getattr(self, '_shape_tri_attn_override', {}).get(prep.shape_signature) != prep.cached_tri_override
            ):
                self._drop_prepared_call_locked(prep_key, prep)
                return False, None, None
            raw_exec_entry = self._compiled_grad_exec_keys.get(prep.grad_exec_key)
            if (
                raw_exec_entry is not prep.cached_grad_entry
                or not raw_exec_entry.fenced
                or (prep.orig_shared_exec is not None and raw_exec_entry.executable is not prep.orig_shared_exec)
            ):
                self._drop_prepared_call_locked(prep_key, prep)
                return False, None, None
            if not self._grad_token_valid_locked(prep.grad_compile_key, prep.grad_token):
                self._drop_prepared_call_locked(prep_key, prep)
                return False, None, None
            if prep.exec_fence_key not in self.executed_lengths:
                self._drop_prepared_call_locked(prep_key, prep)
                return False, None, None
            if prep.static_embed_l2_checks:
                l2_cache = self.__dict__.get('_static_embed_cache')
                if not l2_cache:
                    self._drop_prepared_call_locked(prep_key, prep)
                    return False, None, None
                for l2_key, l2_bundle in prep.static_embed_l2_checks:
                    hit = l2_cache.get(l2_key)
                    if hit is None or hit[0] is not l2_bundle:
                        self._drop_prepared_call_locked(prep_key, prep)
                        return False, None, None
            if prep.static_embed_runner_checks:
                for r_key, r_obj, _, _, _ in prep.static_embed_runner_checks:
                    if r_key is not None and self.alphafold_runners.get(r_key) is not r_obj:
                        self._drop_prepared_call_locked(prep_key, prep)
                        return False, None, None
            dropout_val = self.dropout
            call_key = self._device_call_key(compile_only)
        if self._prepared_array_sig(call_key) != prep.key_sig:
            return False, None, None
        # Validate the 5 scalar args positionally (Python literals or dynamic 0D concrete JAX arrays).
        scalar_vals = (dropout_val, softmax_weight, one_hot_weight, temperature, logit_scale)
        scalar_devs = []
        dyn_scalar_indices = []
        for idx, (sv, slot) in enumerate(zip(scalar_vals, prep.scalar_cache)):
            if slot[0] == 'py':
                _, exp_t, exp_v, exp_d = slot
                if type(sv) is exp_t and (sv == exp_v or (exp_t is float and math.isnan(sv) and math.isnan(exp_v))):
                    scalar_devs.append(exp_d)
                else:
                    return False, None, None
            elif slot[0] == 'arr':
                _, exp_sig = slot
                if _is_concrete_array(sv) and getattr(sv, 'ndim', None) == 0 and self._prepared_array_sig(sv) == exp_sig:
                    scalar_devs.append(sv)
                    dyn_scalar_indices.append(idx)
                else:
                    return False, None, None
            else:
                return False, None, None
        dyn_scalar_indices_t = tuple(dyn_scalar_indices)
        # Build sequences dict (zero-copy when unpadded or unchanged).
        new_sequences: dict[str, Array] = {}
        seq_pad_caches = prep.seq_pad_caches
        for c_canon, c_src, padded_len, is_exact in prep.seq_specs:
            seq = raw_shared_seqs[c_src]
            if is_exact:
                new_sequences[c_canon] = seq
            else:
                new_sequences[c_canon] = self._pad_cached_seq(seq_pad_caches, c_canon, seq, padded_len)
        call_args = (
            prep.params_snapshot,
            call_key,
            new_sequences,
            prep.state_templates,
            prep.reference_templates,
            weights_dict,
            prep.frozen_interfaces,
            scalar_devs[0],
            scalar_devs[1],
            scalar_devs[2],
            scalar_devs[3],
            scalar_devs[4],
        ) + prep.optional_tail_args + ((fused_update,) if fused_update is not None else ())
        self._tls.grad_compile_ready = True
        self._tls.last_grad_compile_entry = (
            prep.grad_compile_key,
            prep.executable,
            prep.grad_token[1] if prep.grad_token is not None else None,
        )
        shared_exec = getattr(prep.cached_grad_entry, 'executable', None)
        try:
            (design_loss, prediction_arrays), shared_chain_gradients = prep.executable(*call_args)
        except Exception as exc:
            with self._state_lock:
                self._drop_prepared_call_locked(prep_key, prep)
            if prep.executable is shared_exec:
                return False, None, (prep.grad_exec_key, prep.executable, exc, call_key)
            return False, None, None
        with self._state_lock:
            self._install_grad_record(prep.grad_record)
            if prep_cache.get(prep_key) is prep:
                prep_cache.move_to_end(prep_key)
        has_hook = getattr(self, '_post_first_gradient_hook', None) is not None
        out_states = (
            {s_src: {k: copy.copy(p) for k, p in protein_states[s_src].items()} for s_src, *_ in prep.output_specs}
            if has_hook
            else protein_states
        )
        if has_hook:
            self._fire_post_first_gradient_hook()
        predictions: StructurePredictions = {}
        use_lazy = bool(prep.model_state_sig.fast_kernels)
        for s_src, s_canon, src_chains, canon_chains, chain_lengths, true_lengths, metric_rename_items, is_exact_len in prep.output_specs:
            positions, mask, metrics = prediction_arrays[s_canon]
            renamed_metrics = {metric_rename_items.get(name, name): value for name, value in metrics.items()}
            if use_lazy:
                predictions[s_src] = _LazyStructurePrediction.from_padded(
                    out_states[s_src], src_chains, canon_chains, chain_lengths, true_lengths, positions, mask, renamed_metrics
                )
            else:
                predicted_chain_arrays = split_residue_arrays_by_chain(canon_chains, chain_lengths, atoms=positions, atom_mask=mask)
                predicted_complex = {
                    name: out_states[s_src][name].replace(**{field: value[:true_length] for field, value in predicted_chain_arrays[canon_chain].items()})
                    for name, canon_chain, true_length in zip(src_chains, canon_chains, true_lengths)
                }
                predictions[s_src] = StructurePrediction(
                    protein_complex=predicted_complex,
                    metrics=trim_padded_metrics(renamed_metrics, real_residue_positions(chain_lengths, true_lengths)) if not is_exact_len else renamed_metrics,
                )
        if fused_update is not None:
            return True, (predictions, shared_chain_gradients, design_loss), None
        seq_grads: dict[str, Array] = {}
        for c_canon, c_src, true_len, is_exact in prep.grad_output_specs:
            if c_canon in shared_chain_gradients:
                g = shared_chain_gradients[c_canon]
                seq_grads[c_src] = g if (is_exact and getattr(g, 'shape', (None,))[0] == true_len) else g[:true_len]
            else:
                seq_grads[c_src] = jnp.zeros_like(orig_shared_chains[c_src].sequence)
        return True, (predictions, seq_grads, design_loss), None

    def _sequence_gradients_in_context(self, protein_states: ProteinStates, losses: dict[str, DesignLoss], model: str | None=None, softmax_weight: float=1.0, one_hot_weight: float=0.0, temperature: float=1.0, logit_scale: float=2.0, reference_predictions: StructurePredictions | None=None, compile_only: bool=False, compile_blocking: bool=True, fused_update: _FusedUpdate | None=None) -> tuple[StructurePredictions, dict[str, Array] | tuple, Array]:
        if self._use_metal_dispatch():
            return self._sequence_gradients_in_context_metal(
                protein_states, losses, model, softmax_weight, one_hot_weight, temperature, logit_scale,
                reference_predictions, compile_only, compile_blocking, fused_update,
            )
        if self._use_tpu_dispatch():
            return self._sequence_gradients_in_context_tpu(
                protein_states, losses, model, softmax_weight, one_hot_weight, temperature, logit_scale,
                reference_predictions, compile_only, compile_blocking, fused_update,
            )
        model = self._resolve_model_name(model, compile_only=compile_only)
        prep_exec_failure = None
        prep_enabled = _prepared_call_enabled()
        prep_eligible = (
            reference_predictions is None
            and not compile_only
            and prep_enabled
        )
        fused_info = _prepared_fused_key(fused_update) if (prep_eligible and fused_update is not None) else None
        fused_cacheable = (fused_update is None or fused_info is not None)
        if prep_eligible and fused_cacheable:
            hit, payload, prep_exec_failure = self._try_run_prepared_native_call(
                model, protein_states, losses,
                softmax_weight, one_hot_weight, temperature, logit_scale, compile_only,
                fused_update=fused_update, _fused_info=fused_info,
            )
            if hit:
                return payload
        want_prep_build = (
            prep_eligible
            and fused_cacheable
            and not _fence_every_step_enabled()
            and not _default_backend_is_tpu_fail_closed()
            and type(protein_states) is dict
            and type(losses) is dict
        )
        pre_raw_env = self._prepared_env_snapshot() if want_prep_build else None
        pre_method_refs = self._cuda_prepared_method_refs() if want_prep_build else None
        pre_helper_refs = self._prepared_helper_refs()
        pre_model_state_sig = None
        pre_params_snapshot = None
        pre_param_tree_sig = None
        pre_param_gen = None
        with self._state_lock:
            last_helpers = self.__dict__.get('_last_grad_helper_refs')
            if last_helpers is None:
                self._last_grad_helper_refs = pre_helper_refs
            elif last_helpers != pre_helper_refs:
                self._purge_stale_grad_helpers_locked(pre_helper_refs)
            num_recycle = self.num_recycle
            target_flexibility = self.target_flexibility
            large_complex_initialization = self.large_complex_initialization
            dropout = self.dropout
            call_key = prep_exec_failure[3] if prep_exec_failure is not None else self._device_call_key(compile_only)
            if want_prep_build:
                pre_model_state_sig = self._prepared_model_state_sig(model)
                pre_params_snapshot = self.model_parameters.get(model)
                pre_param_tree_sig = self._param_tree_sigs.get(model)
                pre_param_gen = getattr(self, '_param_gen', 0)
        ps_snap = protein_states
        losses_snap = losses
        losses_for_rename = losses
        pre_p_dchecks = None
        pre_loss_kw_checks = None
        orig_partial_kw_ids: set[int] = set()
        if want_prep_build:
            if not all(type(c) is dict for c in protein_states.values()):
                want_prep_build = False
            else:
                ps_snap = {s: {k: copy.copy(p) for k, p in c.items()} for s, c in protein_states.items()}
                losses_snap = dict(losses)
                pre_p_dchecks = _snapshot_dict_checks(pre_params_snapshot)
                _lkw: list | None = []
                _frozen_losses = {}
                for _lk, _le in losses_snap.items():
                    if _le.interface_mask is not None or type(_le.weight) not in (bool, int, float):
                        _lkw = None
                        break
                    _sc = _snapshot_and_clone_loss_partials(_le.function)
                    if _sc is None:
                        _lkw = None
                        break
                    _c, _cloned_fn, _kw_ids = _sc
                    _lkw.extend(_c)
                    orig_partial_kw_ids.update(_kw_ids)
                    _frozen_losses[_lk] = (
                        _le._replace(function=_cloned_fn)
                        if isinstance(_le.function, functools.partial)
                        else _le
                    )
                pre_loss_kw_checks = tuple(_lkw) if _lkw is not None else None
                if pre_p_dchecks is None or pre_loss_kw_checks is None:
                    want_prep_build = False
                else:
                    losses_for_rename = _frozen_losses
        _, original_shared_chains = collect_shared_chains(ps_snap)
        max_raw_state_len = max((sum(len(p) for p in comp.values()) for comp in ps_snap.values()), default=0)
        bucket_size = self._effective_length_bucket_size(max_raw_state_len)
        state_names, chain_names, complex_shapes, shared_chain_names, shared_chains, sequences, state_templates = self._pack_gradient_inputs(ps_snap, bucket_size)
        orig_losses = losses_snap
        metric_source_names = {renamed_loss_name(name, state_names): name for name in losses_snap}
        losses = renamed_state_losses(losses_for_rename, state_names)
        if want_prep_build and orig_partial_kw_ids:
            losses_clean = dict(losses)
            with self._state_lock:
                _prp_cache = self.__dict__.setdefault('_private_renamed_partials', OrderedDict())
                for _lc, _re in losses.items():
                    _ls = metric_source_names[_lc]
                    _fe = losses_for_rename[_ls]
                    if isinstance(_fe.function, functools.partial):
                        losses_clean[_lc] = _re._replace(
                            function=_private_renamed_partial(_prp_cache, _fe.function, state_names)
                        )
            losses = losses_clean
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
        weights = {name: self._cached_device_scalar(entry.weight, dtype=jnp.float32) for name, entry in losses.items()}
        frozen_interfaces = frozen_interface_arguments(losses, shared_chains)
        model_family = self.model_families[model]
        cuda_env_id = self._cuda_kernel_env_identity()
        remat_identity = self._grad_remat_identity(_cuda_env_id=cuda_env_id)
        remat_config = (remat_identity, (model_family, complex_shapes, remat_identity) in getattr(self, '_full_remat_retries', ()))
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
        state_static_embeds: dict[str, dict[str, Array]] = {}
        pre_se_runner_checks: tuple | None = ()
        if self._static_embed_cache_active(model_family):
            if want_prep_build:
                pre_se_runner_checks = self._capture_static_embed_runner_checks(
                    model, complex_shapes, target_flexibility, cuda_env_id, remat_identity
                )
            all_static_ok = True
            for state_name, state_chain_names, chain_lengths in complex_shapes:
                tmpl = state_templates[state_name]
                se = self._get_or_compute_state_static_embeds(
                    model,
                    state_chain_names,
                    chain_lengths,
                    sequences,
                    tmpl['atoms'],
                    tmpl['atom_mask'],
                    tmpl['flags'],
                    tmpl['residue_index'],
                    target_flexibility=target_flexibility,
                    _cuda_env_id=cuda_env_id,
                    _remat_id=remat_identity,
                )
                if se is None:
                    all_static_ok = False
                    break
                state_static_embeds[state_name] = se
            if not all_static_ok:
                state_static_embeds = {}
        has_static_embeds = bool(state_static_embeds)
        if not has_static_embeds:
            pre_se_runner_checks = ()
        elif want_prep_build:
            if pre_se_runner_checks is None:
                want_prep_build = False
            else:
                try:
                    tf_val = pre_model_state_sig.target_flexibility
                    cyc_val = pre_model_state_sig.cyclic_offset_mode
                    for _, r_obj, p_len, c_lens, exp_flags in pre_se_runner_checks:
                        _, _, live_flags = _static_embed_live_flags(
                            r_obj.config.model.embeddings_and_evoformer,
                            r_obj.config.model.global_config,
                            target_flexibility=tf_val,
                            cyclic_offset_mode=cyc_val,
                            padded_len=p_len,
                            chain_lengths=c_lens,
                            dev_tag='',
                        )
                        if live_flags != exp_flags:
                            want_prep_build = False
                            break
                except Exception:
                    want_prep_build = False
        pre_state_specs = None
        pre_loss_specs = None
        pre_seq_specs = None
        pre_grad_output_specs = None
        pre_output_specs = None
        pre_seq_pad_caches = None
        pre_se_l2_checks: list[tuple] = []
        pre_strong_refs_list: list[object] = []
        pre_scalar_slots = None
        shape_signature = (model_family, complex_shapes, reference_shapes, self.multi_chain_binders, num_recycle, target_flexibility, large_complex_initialization, bool(self.fast_kernels), getattr(self, 'tpu_kernel_config', ()), use_cueq, remat_identity, static_no_dropout, bf16_pair_output, bool(contiguous_prefix_mask), state_sm90_modes, has_static_embeds)
        residue_total = sum(sum(chain_lengths) for _, _, chain_lengths in complex_shapes)
        max_state_residues = max((sum(chain_lengths) for _, _, chain_lengths in complex_shapes), default=0)
        with self._state_lock:
            cached_backend = self.shape_attention_backend.get(shape_signature)
            cached_subbatch = self.shape_subbatch_size.get(shape_signature)
            cached_tri_override = getattr(self, '_shape_tri_attn_override', {}).get(shape_signature)
        attention_backend = cached_backend if cached_backend is not None else self.attention_backend
        subbatch_size = cached_subbatch if cached_backend is not None else self.subbatch_ladder(residue_total, attention_backend)[0]
        tri_override: str | None = cached_tri_override if cached_backend is not None else None
        params_snapshot = self.model_parameters[model]
        gradient_arguments = (
            params_snapshot,
            call_key,
            sequences,
            state_templates,
            reference_templates,
            weights,
            frozen_interfaces,
            self._cached_device_scalar(dropout),
            self._cached_device_scalar(softmax_weight),
            self._cached_device_scalar(one_hot_weight),
            self._cached_device_scalar(temperature),
            self._cached_device_scalar(logit_scale),
        )
        if has_kv_perm_state:
            gradient_arguments = gradient_arguments + (state_kv_perms,)
        if has_static_embeds:
            gradient_arguments = gradient_arguments + (state_static_embeds,)
        native_trunk_slab = self._get_native_trunk_slab(model, require_bwd=True, complex_shapes=complex_shapes, params_override=params_snapshot, _cuda_env_id=cuda_env_id)
        if native_trunk_slab is not None:
            gradient_arguments = gradient_arguments + (native_trunk_slab,)
        if fused_update is not None:
            gradient_arguments += (fused_update,)
        if want_prep_build and not reference_templates and not frozen_interfaces:
            try:
                _pure_tmpl_by_state: dict[str, set[str]] = {}
                _se_ok = True
                if has_static_embeds:
                    _l2_cache = self.__dict__.get('_static_embed_cache') or {}
                    for sn, s_chains, s_lens in complex_shapes:
                        tmpl = state_templates[sn]
                        li = self._static_embed_flags_layout(tmpl['flags'], s_chains, s_lens)
                        if li is None or li[0] or li[2]:
                            _se_ok = False
                            break
                        _pure_tmpl_by_state[sn] = set(li[1])
                        bundle = state_static_embeds[sn]
                        matched_l2 = None
                        for l2k, l2v in reversed(list(_l2_cache.items())):
                            if l2v[0] is bundle:
                                matched_l2 = (l2k, bundle)
                                break
                        if matched_l2 is None:
                            _se_ok = False
                            break
                        pre_se_l2_checks.append(matched_l2)
                if _se_ok:
                    _state_specs = []
                    _seen_shared_seq: dict[str, Array] = {}
                    pre_strong_refs_list = [
                        params_snapshot, state_templates, state_kv_perms, state_static_embeds, native_trunk_slab, self.amino_acid_bias
                    ]
                    for sn, s_chains, _ in complex_shapes:
                        s_src = state_source_names[sn]
                        pure_set = _pure_tmpl_by_state.get(sn, set())
                        c_specs = []
                        for c_canon in s_chains:
                            c_src = chain_source_names[c_canon]
                            p = ps_snap[s_src][c_src]
                            if not (
                                _is_concrete_array(p.atoms)
                                and _is_concrete_array(p.atom_mask)
                                and _is_concrete_array(p.flags)
                                and _is_concrete_array(p.residue_index)
                            ):
                                _se_ok = False
                                break
                            if c_src in _seen_shared_seq:
                                if p.sequence is not _seen_shared_seq[c_src]:
                                    _se_ok = False
                                    break
                            else:
                                _seen_shared_seq[c_src] = p.sequence
                            is_pure = c_canon in pure_set
                            seq_ref = p.sequence if is_pure else None
                            if is_pure:
                                if not _is_concrete_array(seq_ref):
                                    _se_ok = False
                                    break
                                pre_strong_refs_list.append(seq_ref)
                            pre_strong_refs_list.extend((p.atoms, p.atom_mask, p.flags, p.residue_index))
                            c_specs.append((
                                c_src, p.atoms, p.atom_mask, p.flags, p.residue_index,
                                is_pure, seq_ref, self._prepared_array_sig(p.sequence),
                            ))
                        if not _se_ok:
                            break
                        _state_specs.append((s_src, tuple(c_specs)))
                if _se_ok:
                    _loss_specs = []
                    for l_canon, _entry in losses.items():
                        l_src = metric_source_names[l_canon]
                        orig_entry = orig_losses[l_src]
                        ew = orig_entry.weight
                        if orig_entry.interface_mask is not None or type(ew) not in (bool, int, float):
                            _se_ok = False
                            break
                        _loss_specs.append((l_src, orig_entry.function, orig_entry.required_states, type(ew), ew, l_canon))
                if _se_ok:
                    _seq_specs = []
                    _grad_output_specs = []
                    _seq_pad_caches: dict = {}
                    for sn, s_chains, s_lens in complex_shapes:
                        s_src = state_source_names[sn]
                        for c_canon, padded_len in zip(s_chains, s_lens):
                            c_src = chain_source_names[c_canon]
                            true_len = len(original_shared_chains[c_src])
                            is_exact = (true_len == padded_len)
                            if not any(x[0] == c_canon for x in _seq_specs):
                                _seq_specs.append((c_canon, c_src, padded_len, is_exact))
                                if not is_exact:
                                    raw_s = original_shared_chains[c_src].sequence
                                    if _is_concrete_array(raw_s) and _is_concrete_array(sequences[c_canon]):
                                        _seq_pad_caches[c_canon] = (raw_s, sequences[c_canon])
                    for c_canon in shared_chain_names:
                        c_src = chain_source_names[c_canon]
                        true_len = len(original_shared_chains[c_src])
                        padded_len = len(sequences[c_canon])
                        _grad_output_specs.append((c_canon, c_src, true_len, true_len == padded_len))
                    _output_specs = []
                    for sn, s_chains, s_lens in complex_shapes:
                        s_src = state_source_names[sn]
                        src_chains = tuple(chain_source_names[c] for c in s_chains)
                        true_lengths = tuple(len(ps_snap[s_src][name]) for name in src_chains)
                        _output_specs.append((
                            s_src, sn, src_chains, s_chains, s_lens, true_lengths,
                            dict(metric_source_names), s_lens == true_lengths,
                        ))
                    _scalar_vals = (dropout, softmax_weight, one_hot_weight, temperature, logit_scale)
                    _scalar_slots = []
                    _scalars_ok = (len(_loss_specs) == len(losses))
                    if _scalars_ok:
                        for sv, sd in zip(_scalar_vals, gradient_arguments[7:12]):
                            if type(sv) in (bool, int, float):
                                _scalar_slots.append(('py', type(sv), sv, sd))
                            elif _is_concrete_array(sv) and getattr(sv, 'ndim', None) == 0:
                                _scalar_slots.append(('arr', self._prepared_array_sig(sd)))
                            else:
                                _scalars_ok = False
                                break
                    if _scalars_ok:
                        pre_state_specs = tuple(_state_specs)
                        pre_loss_specs = tuple(_loss_specs)
                        pre_seq_specs = tuple(_seq_specs)
                        pre_grad_output_specs = tuple(_grad_output_specs)
                        pre_output_specs = tuple(_output_specs)
                        pre_seq_pad_caches = _seq_pad_caches
                        pre_scalar_slots = tuple(_scalar_slots)
                    else:
                        want_prep_build = False
                else:
                    want_prep_build = False
            except Exception:
                want_prep_build = False
        loss_sig = self._grad_loss_signature(losses)
        param_tree_sig = self._param_tree_sigs.get(model)
        seq_sig = tuple((k, _array_signature(sequences[k])) for k in sequences)
        scalar_sig = tuple(_array_signature(a) for a in gradient_arguments[7:12])
        weights_sig = tuple((k, _array_signature(weights[k])) for k in sorted(weights))
        fast_arg_key = (
            shape_signature,
            loss_sig,
            param_tree_sig,
            _array_signature(call_key),
            seq_sig,
            tuple((sn, tuple((fn, id(arr)) for fn, arr in state_templates[sn].items())) for sn in state_templates),
            weights_sig,
            scalar_sig,
            tuple((k, id(v)) for k, v in state_kv_perms.items()) if has_kv_perm_state else (),
            tuple((sn, tuple((k, id(v)) for k, v in state_static_embeds[sn].items())) for sn in state_static_embeds) if has_static_embeds else (),
            id(native_trunk_slab) if native_trunk_slab is not None else 0,
            id(native_trunk_slab.get('evo')) if isinstance(native_trunk_slab, dict) else 0,
            cached_backend,
            cached_subbatch,
            cached_tri_override,
            getattr(self, 'attention_backend', None),
            getattr(self, 'subbatch_size', None),
            getattr(self, 'multi_chain_binders', ()),
            getattr(self, 'use_remat', True),
            remat_config,
            getattr(self, 'tpu_kernel_config', ()),
            bool(bf16_pair_output),
            bool(accel.fast_kernels_enabled()),
            bool(getattr(jax.config, 'jax_threefry_partitionable', False)),
            _jax_compile_context_key(),
            bool(getattr(jax.config, 'jax_enable_checks', False)),
            bool(getattr(jax.config, 'jax_disable_jit', False)),
        ) if (not reference_templates and fused_update is None and not frozen_interfaces) else None
        last_fast = getattr(self._tls, 'last_grad_fast_lookup', None) if fast_arg_key is not None else None
        if last_fast is not None and last_fast[0] == fast_arg_key:
            _, grad_arg_sig, grad_compile_key, grad_exec_key, exec_fence_key, compile_lock_key, _strong = last_fast
        else:
            grad_arg_sig = _args_signature(param_tree_sig, gradient_arguments[1:])
            grad_compile_key = self._grad_compile_cache_key(model_family, complex_shapes, reference_shapes, losses, attention_backend, subbatch_size, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization, static_no_dropout=static_no_dropout, contiguous_prefix_mask=contiguous_prefix_mask, state_sm90_modes=state_sm90_modes, tri_attn_override=tri_override, remat_config=remat_config, has_static_embeds=has_static_embeds, use_native_trunk=(native_trunk_slab is not None))
            grad_exec_key = (grad_compile_key, loss_sig, grad_arg_sig)
            exec_fence_key = (grad_compile_key, grad_arg_sig)
            compile_lock_key = self._grad_compile_lock_key(shape_signature, losses, attention_backend, subbatch_size, grad_arg_sig)
            if fast_arg_key is not None:
                self._tls.last_grad_fast_lookup = (
                    fast_arg_key, grad_arg_sig, grad_compile_key, grad_exec_key,
                    exec_fence_key, compile_lock_key,
                    (state_templates, state_kv_perms, state_static_embeds, native_trunk_slab),
                )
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
            if cur_backend == attention_backend and cur_subbatch == subbatch_size and cur_override == tri_override:
                cur_compile_key = grad_compile_key
                cur_exec_key = grad_exec_key
            else:
                cur_compile_key = self._grad_compile_cache_key(
                    model_family, complex_shapes, reference_shapes, losses,
                    cur_backend, cur_subbatch,
                    num_recycle=num_recycle, target_flexibility=target_flexibility,
                    large_complex_initialization=large_complex_initialization,
                    static_no_dropout=static_no_dropout,
                    contiguous_prefix_mask=contiguous_prefix_mask,
                    state_sm90_modes=state_sm90_modes,
                    tri_attn_override=cur_override,
                    remat_config=remat_config,
                    has_static_embeds=has_static_embeds,
                    use_native_trunk=(native_trunk_slab is not None),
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
            if cur_backend != attention_backend or cur_subbatch != subbatch_size:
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
                    has_static_embeds=has_static_embeds,
                    allow_ext_tape_release=not compile_only,
                )
            fit_adm = getattr(getattr(self, '_tls', None), 'last_fit_admission', None)
            fit_over_budget = False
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
                has_static_embeds=has_static_embeds,
                use_native_trunk=(native_trunk_slab is not None),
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
                        elif not compile_only and _default_backend_is_tpu_fail_closed():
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
                                has_static_embeds=has_static_embeds,
                            )
                            with self._state_lock:
                                grad_token = self._resolve_grad_compile_token_locked(grad_compile_key, compiled_sequence_gradients)
        self._tls.grad_compile_ready = compile_ready
        _cur_helpers_post_compile = self._prepared_helper_refs()
        if _cur_helpers_post_compile != pre_helper_refs:
            with self._state_lock:
                self._purge_stale_grad_helpers_locked(_cur_helpers_post_compile)
            want_prep_build = False
        if grad_record is not None:
            with self._state_lock:
                self._install_compiled_grad_record(grad_record)
        if compile_only:
            return {}, {}, jnp.asarray(0.0)
        if compiled_sequence_gradients is None:
            self._tls.last_grad_compile_entry = None
            compiled_sequence_gradients = self._compiled_sequence_gradients(model, complex_shapes, reference_shapes, losses, attention_backend, subbatch_size, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization, tri_attn_override=tri_override, contiguous_prefix_mask=contiguous_prefix_mask, state_sm90_modes=state_sm90_modes, has_static_embeds=has_static_embeds)
            with self._state_lock:
                grad_token = self._resolve_grad_compile_token_locked(grad_compile_key, compiled_sequence_gradients)
            _cur_helpers_post_compile = self._prepared_helper_refs()
            if _cur_helpers_post_compile != pre_helper_refs:
                with self._state_lock:
                    self._purge_stale_grad_helpers_locked(_cur_helpers_post_compile)
                want_prep_build = False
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
            if (
                prep_exec_failure is not None
                and grad_exec_key == prep_exec_failure[0]
                and compiled_sequence_gradients is prep_exec_failure[1]
            ):
                raise prep_exec_failure[2]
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
            fits_patched = _fits_monkeypatched()
            grad_on_tpu = _default_backend_is_tpu_fail_closed()

            def _admit_and_install_recovery(target_backend: str, target_sb: int | None, target_ovr: str | None, cand_fn: Callable, cand_exec, compile_s: float, event_dict: dict, target_compile_key: tuple, target_exec_key: tuple, target_fence_key: tuple, target_token: tuple[Callable, int] | None) -> tuple[bool, tuple | None]:
                nonlocal grad_record, cached_grad_entry
                cand_mem = executable_memory_report(cand_exec)
                cand_hlo = _inspect_executable_hlo(cand_exec)
                cand_adm, cand_fits = _admit_executable(
                    cand_exec, param_bytes=param_bytes, mem_report=cand_mem,
                    on_tpu=grad_on_tpu, fits_patched=fits_patched,
                )
                if not cand_fits and (grad_on_tpu or fits_patched):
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
                new_entry = _CompiledGradEntry(
                    executable=cand_fn,
                    record=new_rec,
                    fenced=True,
                    admission=cand_adm,
                    admitted_with_override=False,
                    token=target_token,
                )
                with self._state_lock:
                    token_valid = self._grad_token_valid_locked(target_compile_key, target_token)
                    if token_valid:
                        _store_grad_shape_state_locked(target_backend, target_sb, target_ovr, history_so_far)
                        self._compiled_grad_exec_keys.set(target_exec_key, new_entry)
                        if target_token is not None:
                            self.__dict__.setdefault('_grad_fence_tokens', {})[target_fence_key] = target_token
                        self.executed_lengths.add(target_fence_key)
                        cached_grad_entry = new_entry
                    else:
                        cached_grad_entry = None
                    grad_record = new_rec
                    self._install_grad_record(new_rec)
                self._fire_post_first_gradient_hook()
                return True, out

            narrower_subbatches = _narrower_subbatches(
                self.subbatch_ladder(residue_total, attention_backend),
                subbatch_size,
            )
            retry_full = self._retry_cuda_full_remat(model, complex_shapes)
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
                retry_compile_key = self._grad_compile_cache_key(model_family, complex_shapes, reference_shapes, losses, attention_backend, candidate_subbatch, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization, static_no_dropout=static_no_dropout, contiguous_prefix_mask=contiguous_prefix_mask, state_sm90_modes=state_sm90_modes, tri_attn_override=tri_override, has_static_embeds=has_static_embeds, use_native_trunk=(native_trunk_slab is not None))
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
                        has_static_embeds=has_static_embeds,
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
                fallback_compile_key = self._grad_compile_cache_key(model_family, complex_shapes, reference_shapes, losses, ATTENTION_FALLBACK_BACKEND, chunked_subbatch, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization, static_no_dropout=static_no_dropout, contiguous_prefix_mask=contiguous_prefix_mask, state_sm90_modes=state_sm90_modes, tri_attn_override=None, has_static_embeds=has_static_embeds, use_native_trunk=(native_trunk_slab is not None))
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
                    has_static_embeds=has_static_embeds,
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
        sequence_gradients = (
            {
                chain_source_names[name]: (
                    shared_chain_gradients[name][:len(original_shared_chains[chain_source_names[name]])]
                    if name in shared_chain_gradients
                    else jnp.zeros_like(original_shared_chains[chain_source_names[name]].sequence)
                )
                for name in shared_chain_names
            }
            if fused_update is None
            else None
        )
        if (
            want_prep_build
            and pre_state_specs is not None
            and pre_loss_specs is not None
            and pre_scalar_slots is not None
            and not reference_templates
            and fused_cacheable
            and not frozen_interfaces
            and not compile_only
            and grad_record is not None
            and cached_grad_entry is not None
            and (did_fence or cached_grad_entry.fenced)
            and not _fence_every_step_enabled()
            and not _default_backend_is_tpu_fail_closed()
            and _prepared_call_enabled()
            and type(protein_states) is dict
            and type(orig_losses) is dict
            and params_snapshot is pre_params_snapshot
            and pre_p_dchecks is not None
            and pre_loss_kw_checks is not None
            and _loss_partial_checks_match(pre_loss_kw_checks)
            and self._prepared_env_snapshot() == pre_raw_env
            and self._prepared_model_state_sig(model) == pre_model_state_sig
            and self._cuda_prepared_method_refs() == pre_method_refs
            and self._prepared_helper_refs() == pre_helper_refs
        ):
            try:
                se_ok = True
                if has_static_embeds and pre_se_runner_checks:
                    tf_val = pre_model_state_sig.target_flexibility
                    cyc_val = pre_model_state_sig.cyclic_offset_mode
                    for _, r_obj, p_len, c_lens, exp_flags in pre_se_runner_checks:
                        _, _, live_flags = _static_embed_live_flags(
                            r_obj.config.model.embeddings_and_evoformer,
                            r_obj.config.model.global_config,
                            target_flexibility=tf_val,
                            cyclic_offset_mode=cyc_val,
                            padded_len=p_len,
                            chain_lengths=c_lens,
                            dev_tag='',
                        )
                        if live_flags != exp_flags:
                            se_ok = False
                            break
                if se_ok:
                    with self._state_lock:
                        token_now = self._grad_token_valid_locked(grad_compile_key, grad_token)
                        cur_exec_entry = self._compiled_grad_exec_keys.get(grad_exec_key)
                        l2_now = self.__dict__.get('_static_embed_cache') or {}
                        l2_ok = all((l2_now.get(l2k) is not None and l2_now[l2k][0] is l2b) for l2k, l2b in pre_se_l2_checks)
                        rc_ok = all(
                            (r_key is None or self.alphafold_runners.get(r_key) is r_obj)
                            for r_key, r_obj, _, _, _ in pre_se_runner_checks
                        )
                        pub_backend = self.shape_attention_backend.get(shape_signature)
                        pub_subbatch = self.shape_subbatch_size.get(shape_signature)
                        pub_tri_override = getattr(self, '_shape_tri_attn_override', {}).get(shape_signature)
                        if (
                            token_now
                            and cur_exec_entry is not None
                            and cur_exec_entry.record is grad_record
                            and cur_exec_entry.executable is compiled_sequence_gradients
                            and cur_exec_entry.fenced
                            and exec_fence_key in self.executed_lengths
                            and self.model_parameters.get(model) is pre_params_snapshot
                            and self._param_tree_sigs.get(model) == pre_param_tree_sig
                            and getattr(self, '_param_gen', 0) == pre_param_gen
                            and _dict_checks_match(pre_p_dchecks)
                            and pub_backend == grad_record.executed_attention_backend
                            and pub_subbatch == grad_record.executed_subbatch_size
                            and pub_tri_override == grad_record.tri_attn_override
                            and l2_ok
                            and rc_ok
                        ):
                            prep_key = model if fused_update is None else (model, fused_info[0])
                            strong_refs_tuple = tuple(pre_strong_refs_list) + (
                                (fused_update.update,) if fused_update is not None else ()
                            )
                            static_tail_args = (
                                gradient_arguments[12:-1]
                                if fused_update is not None
                                else gradient_arguments[12:]
                            )
                            prep = _PreparedNativeCall(
                                model=model,
                                raw_env=pre_raw_env,
                                model_state_sig=pre_model_state_sig,
                                params_snapshot=pre_params_snapshot,
                                param_tree_sig=pre_param_tree_sig,
                                param_gen=pre_param_gen,
                                param_dchecks=pre_p_dchecks,
                                shape_signature=shape_signature,
                                cached_backend=pub_backend,
                                cached_subbatch=pub_subbatch,
                                cached_tri_override=pub_tri_override,
                                grad_compile_key=grad_compile_key,
                                grad_exec_key=grad_exec_key,
                                exec_fence_key=exec_fence_key,
                                grad_token=grad_token,
                                cached_grad_entry=cur_exec_entry,
                                grad_record=grad_record,
                                executable=compiled_sequence_gradients,
                                method_refs=pre_method_refs,
                                helper_refs=pre_helper_refs,
                                state_specs=pre_state_specs,
                                loss_specs=pre_loss_specs,
                                weights_dict=weights,
                                state_templates=state_templates,
                                reference_templates=reference_templates,
                                frozen_interfaces=frozen_interfaces,
                                optional_tail_args=static_tail_args,
                                seq_specs=pre_seq_specs,
                                seq_pad_caches=pre_seq_pad_caches,
                                key_sig=self._prepared_array_sig(call_key),
                                static_embed_l2_checks=tuple(pre_se_l2_checks),
                                static_embed_runner_checks=pre_se_runner_checks,
                                loss_partial_checks=pre_loss_kw_checks,
                                output_specs=pre_output_specs,
                                grad_output_specs=pre_grad_output_specs,
                                scalar_cache=pre_scalar_slots,
                                strong_refs=strong_refs_tuple,
                                fused_key=(fused_info[0] if fused_info is not None else None),
                                fused_update_fn=(fused_update.update if fused_update is not None else None),
                                fused_chains=(fused_update.chains if fused_update is not None else None),
                                fused_mask_keys=(fused_info[3] if fused_info is not None else None),
                                fused_mask_sigs=(fused_info[4] if fused_info is not None else None),
                                fused_state_treedef=(fused_info[1] if fused_info is not None else None),
                                fused_state_leaf_sigs=(fused_info[2] if fused_info is not None else None),
                                orig_shared_exec=cur_exec_entry.executable,
                            )
                            prep_cache = self.__dict__.setdefault('_prepared_native_calls', OrderedDict())
                            _lru_cache_set(prep_cache, prep_key, prep, max_size=_PREPARED_CALL_MAX_ENTRIES)
            except Exception:
                pass
        if fused_update is not None:
            return predictions, shared_chain_gradients, design_loss
        return predictions, sequence_gradients, design_loss

    def _sequence_gradients_in_context_tpu(self, protein_states: ProteinStates, losses: dict[str, DesignLoss], model: str | None=None, softmax_weight: float=1.0, one_hot_weight: float=0.0, temperature: float=1.0, logit_scale: float=2.0, reference_predictions: StructurePredictions | None=None, compile_only: bool=False, compile_blocking: bool=True, fused_update: _FusedUpdate | None=None) -> tuple[StructurePredictions, dict[str, Array] | tuple, Array]:
        model = self._resolve_model_name(model, compile_only=compile_only)
        with self._state_lock:
            num_recycle = self.num_recycle
            target_flexibility = self.target_flexibility
            large_complex_initialization = self.large_complex_initialization
            dropout = self.dropout
            call_key = self._device_call_key(compile_only)
        if not compile_only:
            prepared_result = self._try_run_prepared_grad_dispatch(
                model=model,
                call_key=call_key,
                protein_states=protein_states,
                losses=losses,
                reference_predictions=reference_predictions,
                dropout=dropout,
                softmax_weight=softmax_weight,
                one_hot_weight=one_hot_weight,
                temperature=temperature,
                logit_scale=logit_scale,
                fused_update=fused_update,
            )
            if prepared_result is not None:
                return prepared_result
            self._bump_prepared_stat('misses')
        losses_raw = losses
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
        state_static_embeds: dict[str, dict[str, Array]] = {}
        state_static_embed_l2_keys: dict[str, bytes] = {}
        static_embed_ctx = None
        pure_tmpl_chain_seqs: list[tuple[str, str, object]] = []
        static_embeds_has_mixed = False
        if self._static_embed_cache_active(model_family):
            all_static_ok = True
            seen_tmpl_seq: set[tuple[str, str]] = set()
            for state_name, state_chain_names, chain_lengths in complex_shapes:
                tmpl = state_templates[state_name]
                se_pair = self._get_or_compute_state_static_embeds(
                    model,
                    state_chain_names,
                    chain_lengths,
                    sequences,
                    tmpl['atoms'],
                    tmpl['atom_mask'],
                    tmpl['flags'],
                    tmpl['residue_index'],
                    target_flexibility=target_flexibility,
                    return_l2_key=True,
                )
                if se_pair is None:
                    all_static_ok = False
                    break
                se, se_l2_key = se_pair
                state_static_embeds[state_name] = se
                if se_l2_key is not None:
                    state_static_embed_l2_keys[state_name] = se_l2_key
                layout_info = self._static_embed_flags_layout(tmpl['flags'], state_chain_names, chain_lengths)
                if layout_info is None or layout_info[2]:
                    static_embeds_has_mixed = True
                else:
                    orig_state = state_source_names[state_name]
                    for c_canon in layout_info[1]:
                        c_orig = chain_source_names[c_canon]
                        pair_key = (orig_state, c_orig)
                        if pair_key not in seen_tmpl_seq:
                            seen_tmpl_seq.add(pair_key)
                            pure_tmpl_chain_seqs.append((orig_state, c_orig, protein_states[orig_state][c_orig].sequence))
            if not all_static_ok or not state_static_embeds:
                state_static_embeds = {}
                state_static_embed_l2_keys = {}
                pure_tmpl_chain_seqs = []
            elif complex_shapes:
                first_chain_lengths = complex_shapes[0][2]
                static_embed_ctx = self._static_embed_context(
                    model,
                    target_flexibility=target_flexibility,
                    cyclic_offset_mode=self.cyclic_offset_mode,
                    padded_len=sum(first_chain_lengths),
                    chain_lengths=first_chain_lengths,
                )
        has_static_embeds = bool(state_static_embeds)
        jax_compile_ctx = _jax_compile_context_key()
        shape_signature = (model_family, complex_shapes, reference_shapes, self.multi_chain_binders, num_recycle, target_flexibility, large_complex_initialization, bool(self.fast_kernels), getattr(self, 'tpu_kernel_config', ()), _tpu_kernel_env_identity(), jax_compile_ctx, bool(getattr(self, 'bfloat16', True)), use_cueq, remat_identity, static_no_dropout, bf16_pair_output, bool(contiguous_prefix_mask), state_sm90_modes)
        if has_static_embeds:
            shape_signature = shape_signature + (('static_embeds', True),)
        residue_total = sum(sum(chain_lengths) for _, _, chain_lengths in complex_shapes)
        max_state_residues = max((sum(chain_lengths) for _, _, chain_lengths in complex_shapes), default=0)
        hoisted_design_templates: dict | None = None
        if (not bool(dropout) and not compile_only
                and self.fast_kernels and 'multimer' not in model and self.amino_acid_bias is None
                and _default_backend_is_tpu_fail_closed()):
            with self._state_lock:
                has_warm_unhoisted = shape_signature in self.shape_attention_backend
            if not has_warm_unhoisted:
                from bindcraft import _tpu_val_template
                if _tpu_val_template.tpu_design_template_hoist_enabled():
                    hoisted_design_templates = _tpu_val_template.try_hoist_design_grad_templates(
                        self, model, model_family, complex_shapes, state_templates, sequences,
                        state_kv_perms,
                        num_recycle=num_recycle,
                        target_flexibility=target_flexibility,
                        large_complex_initialization=large_complex_initialization,
                        attention_backend=self.attention_backend,
                        subbatch_size=self.subbatch_ladder(residue_total, self.attention_backend)[0],
                        contiguous_prefix_mask=contiguous_prefix_mask,
                        state_sm90_modes=state_sm90_modes,
                        softmax_weight=softmax_weight,
                        one_hot_weight=one_hot_weight,
                        temperature=temperature,
                        logit_scale=logit_scale,
                    )
        design_hoist_active = hoisted_design_templates is not None
        hoist_kw = {
            **({'design_template_hoist': True} if design_hoist_active else {}),
            **({'has_static_embeds': True} if has_static_embeds else {}),
        }
        if design_hoist_active:
            shape_signature = shape_signature + (('design_template_hoist', True),)
        with self._state_lock:
            cached_backend = self.shape_attention_backend.get(shape_signature)
            cached_subbatch = self.shape_subbatch_size.get(shape_signature)
            cached_tri_override = getattr(self, '_shape_tri_attn_override', {}).get(shape_signature)
            cached_remat_override = getattr(self, '_shape_tpu_remat_override', {}).get(shape_signature)
        attention_backend = cached_backend if cached_backend is not None else self.attention_backend
        subbatch_size = cached_subbatch if cached_backend is not None else self.subbatch_ladder(residue_total, attention_backend)[0]
        tri_override: str | None = cached_tri_override if cached_backend is not None else None
        remat_override: str | None = cached_remat_override if cached_backend is not None else None
        norm_scalars = (
            self._norm_dyn_scalar(dropout),
            self._norm_dyn_scalar(softmax_weight),
            self._norm_dyn_scalar(one_hot_weight),
            self._norm_dyn_scalar(temperature),
            self._norm_dyn_scalar(logit_scale),
        )
        gradient_arguments = (self.model_parameters[model], call_key, sequences, state_templates, reference_templates, weights, frozen_interfaces, *norm_scalars)
        if has_kv_perm_state:
            gradient_arguments = gradient_arguments + (state_kv_perms,)
        if design_hoist_active:
            gradient_arguments = gradient_arguments + (hoisted_design_templates,)
        if has_static_embeds:
            gradient_arguments = gradient_arguments + (state_static_embeds,)
        if fused_update is not None:
            gradient_arguments += (fused_update,)
        loss_sig = self._grad_loss_signature(losses)
        grad_arg_sig = _args_signature(self._param_tree_sigs.get(model), gradient_arguments[1:])
        grad_compile_key = self._grad_compile_cache_key(model_family, complex_shapes, reference_shapes, losses, attention_backend, subbatch_size, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization, static_no_dropout=static_no_dropout, contiguous_prefix_mask=contiguous_prefix_mask, state_sm90_modes=state_sm90_modes, tri_attn_override=tri_override, tpu_remat_override=remat_override, **hoist_kw)
        grad_exec_key = (grad_compile_key, loss_sig, grad_arg_sig)
        exec_fence_key = (grad_compile_key, grad_arg_sig)
        compile_lock_key = self._grad_compile_lock_key(shape_signature, losses, attention_backend, subbatch_size, grad_arg_sig)
        grad_record: ExecutedGraphRecord | None = None
        cached_grad_entry: _CompiledGradEntry | None = None
        compiled_sequence_gradients: Callable | None = None
        grad_token: tuple[Callable, int] | None = None
        self._tls.last_grad_compile_entry = None

        def _store_grad_shape_state_locked(be: str, sb: int | None, ovr: str | None, history: list[dict] | tuple, remat_ovr: str | None = None) -> None:
            self.shape_attention_backend[shape_signature] = be
            self.shape_subbatch_size[shape_signature] = sb
            if hasattr(self, '_shape_tri_attn_override'):
                self._shape_tri_attn_override[shape_signature] = ovr
            remat_map = self.__dict__.setdefault('_shape_tpu_remat_override', {})
            remat_map[shape_signature] = remat_ovr
            if hasattr(self, '_shape_fallback_history'):
                self._shape_fallback_history[shape_signature] = [_thaw_record_value(ev) for ev in history]

        def _lookup_cached_grad_locked() -> bool:
            nonlocal cached_grad_entry, grad_record, attention_backend, subbatch_size, tri_override, remat_override, compiled_sequence_gradients, grad_compile_key, grad_exec_key, exec_fence_key, compile_lock_key, grad_token
            cur_backend = self.shape_attention_backend.get(shape_signature)
            if cur_backend is None:
                return False
            cur_subbatch = self.shape_subbatch_size.get(shape_signature)
            cur_override = getattr(self, '_shape_tri_attn_override', {}).get(shape_signature)
            cur_remat_override = getattr(self, '_shape_tpu_remat_override', {}).get(shape_signature)
            cur_compile_key = self._grad_compile_cache_key(
                model_family, complex_shapes, reference_shapes, losses,
                cur_backend, cur_subbatch,
                num_recycle=num_recycle, target_flexibility=target_flexibility,
                large_complex_initialization=large_complex_initialization,
                static_no_dropout=static_no_dropout,
                contiguous_prefix_mask=contiguous_prefix_mask,
                state_sm90_modes=state_sm90_modes,
                tri_attn_override=cur_override,
                tpu_remat_override=cur_remat_override,
                **hoist_kw,
            )
            cur_exec_key = (cur_compile_key, loss_sig, grad_arg_sig)
            raw_exec_entry = self._compiled_grad_exec_keys.get(cur_exec_key)
            if not isinstance(raw_exec_entry, _CompiledGradEntry):
                return False
            if raw_exec_entry.jax_compile_context is not None and raw_exec_entry.jax_compile_context != jax_compile_ctx:
                exec_map = getattr(self._compiled_grad_exec_keys, 'compiled_functions', None)
                if exec_map is not None:
                    exec_map.pop(cur_exec_key, None)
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
            remat_override = cur_remat_override
            compiled_sequence_gradients = raw_exec_entry.executable
            grad_compile_key = cur_compile_key
            grad_exec_key = cur_exec_key
            exec_fence_key = (cur_compile_key, grad_arg_sig)
            compile_lock_key = self._grad_compile_lock_key(shape_signature, losses, attention_backend, subbatch_size, grad_arg_sig)
            grad_token = raw_exec_entry.token
            return True

        def _fit_and_cache_grad(*, store_exec_on_compile_only: bool, allow_override_flag: bool) -> None:
            nonlocal compiled_sequence_gradients, grad_record, attention_backend, subbatch_size, tri_override, remat_override, cached_grad_entry, grad_compile_key, grad_exec_key, exec_fence_key, grad_token
            if hasattr(self, '_tls'):
                self._tls.last_fit_admission = None
                self._tls.last_fit_compiled_exec = None
                self._tls.last_fit_remat_override = None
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
                    tpu_remat_policy=self._effective_tpu_remat_policy(None),
                )
            else:
                compiled_sequence_gradients, grad_record = self._fit_widest_shard(
                    model, complex_shapes, reference_shapes, losses, gradient_arguments,
                    shape_signature, self.attention_backend, residue_total, max_state_residues,
                    num_recycle=num_recycle, target_flexibility=target_flexibility,
                    large_complex_initialization=large_complex_initialization,
                    contiguous_prefix_mask=contiguous_prefix_mask,
                    state_sm90_modes=state_sm90_modes,
                    _initial_remat_override=cached_remat_override,
                    allow_ext_tape_release=not compile_only,
                    **hoist_kw,
                )
            fit_adm = getattr(getattr(self, '_tls', None), 'last_fit_admission', None)
            fit_exec = getattr(getattr(self, '_tls', None), 'last_fit_compiled_exec', None)
            fit_remat_override = getattr(getattr(self, '_tls', None), 'last_fit_remat_override', None)
            fit_over_budget = False
            attention_backend = grad_record.executed_attention_backend
            subbatch_size = grad_record.executed_subbatch_size
            tri_override = grad_record.tri_attn_override
            remat_override = fit_remat_override
            grad_compile_key = self._grad_compile_cache_key(
                model_family, complex_shapes, reference_shapes, losses,
                attention_backend, subbatch_size,
                num_recycle=num_recycle, target_flexibility=target_flexibility,
                large_complex_initialization=large_complex_initialization,
                static_no_dropout=static_no_dropout,
                contiguous_prefix_mask=contiguous_prefix_mask,
                state_sm90_modes=state_sm90_modes,
                tri_attn_override=tri_override,
                tpu_remat_override=remat_override,
                **hoist_kw,
            )
            grad_exec_key = (grad_compile_key, loss_sig, grad_arg_sig)
            exec_fence_key = (grad_compile_key, grad_arg_sig)
            _COMPILE_LOCK_TLS.ready_shape_override = self._grad_compile_lock_key(shape_signature, losses, attention_backend, subbatch_size, grad_arg_sig)
            reusable_fit_exec = None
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
                    compiled_exec=reusable_fit_exec,
                    jax_compile_context=jax_compile_ctx,
                )
                if token_valid:
                    _store_grad_shape_state_locked(attention_backend, subbatch_size, tri_override, grad_record.fallback_history, remat_ovr=remat_override)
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
                        elif not compile_only and _default_backend_is_tpu_fail_closed():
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
                                tpu_remat_override=cached_remat_override,
                                **hoist_kw,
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
            compiled_sequence_gradients = self._compiled_sequence_gradients(model, complex_shapes, reference_shapes, losses, attention_backend, subbatch_size, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization, tri_attn_override=tri_override, contiguous_prefix_mask=contiguous_prefix_mask, state_sm90_modes=state_sm90_modes, tpu_remat_override=remat_override, **hoist_kw)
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
                            cached_grad_entry = _CompiledGradEntry(executable=compiled_sequence_gradients, record=grad_record, fenced=did_fence, token=grad_token)
                            self._compiled_grad_exec_keys.set(
                                grad_exec_key,
                                cached_grad_entry,
                            )
                        elif self._compiled_grad_exec_keys.get(grad_exec_key) is not cached_grad_entry:
                            self._compiled_grad_exec_keys.set(grad_exec_key, cached_grad_entry)
            if (
                not reference_predictions
                and not compile_only
                and grad_record is not None
                and cached_grad_entry is not None
                and cached_grad_entry.fenced
                and token_valid
                and (not has_static_embeds or not static_embeds_has_mixed)
            ):
                self._record_prepared_grad_dispatch(
                    model=model,
                    model_family=model_family,
                    call_key=call_key,
                    max_raw_state_len=max_raw_state_len,
                    effective_bucket_size=bucket_size,
                    protein_states=protein_states,
                    losses_raw=losses_raw,
                    state_names=state_names,
                    chain_names=chain_names,
                    metric_source_names=metric_source_names,
                    state_source_names=state_source_names,
                    chain_source_names=chain_source_names,
                    complex_shapes=complex_shapes,
                    shared_chain_names=shared_chain_names,
                    state_templates=state_templates,
                    state_kv_perms=state_kv_perms,
                    state_static_embed_l2_keys=state_static_embed_l2_keys,
                    hoisted_design_templates=hoisted_design_templates,
                    frozen_interfaces=frozen_interfaces,
                    weights=weights,
                    norm_scalars=norm_scalars,
                    static_embed_ctx=static_embed_ctx,
                    pure_tmpl_chain_seqs=tuple(pure_tmpl_chain_seqs),
                    grad_compile_key=grad_compile_key,
                    grad_exec_key=grad_exec_key,
                    exec_fence_key=exec_fence_key,
                    grad_token=grad_token,
                    grad_entry=cached_grad_entry,
                    grad_record=grad_record,
                    executable=compiled_sequence_gradients,
                    jax_compile_ctx=jax_compile_ctx,
                    fused_update=fused_update,
                    has_kv_perm_state=has_kv_perm_state,
                    has_static_embeds=has_static_embeds,
                    design_hoist_active=design_hoist_active,
                )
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
            fits_patched = _fits_monkeypatched()
            grad_on_tpu = _default_backend_is_tpu_fail_closed()

            def _admit_and_install_recovery(target_backend: str, target_sb: int | None, target_ovr: str | None, target_remat_ovr: str | None, cand_fn: Callable, cand_exec, compile_s: float, event_dict: dict, target_compile_key: tuple, target_exec_key: tuple, target_fence_key: tuple, target_token: tuple[Callable, int] | None) -> tuple[bool, tuple | None]:
                cand_mem = executable_memory_report(cand_exec)
                cand_hlo = _inspect_executable_hlo(cand_exec)
                cand_adm, cand_fits = _admit_executable(
                    cand_exec, param_bytes=param_bytes, mem_report=cand_mem,
                    on_tpu=grad_on_tpu, fits_patched=fits_patched,
                )
                if not cand_fits and (grad_on_tpu or fits_patched):
                    return False, (cand_adm,)
                reusable_cand_exec = None
                out = cand_fn(*gradient_arguments)
                jax.block_until_ready(out)
                event_dict['admission_status'] = cand_adm.status
                history_so_far.append(event_dict)
                eff_remat_pol = self._effective_tpu_remat_policy(target_remat_ovr)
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
                    tpu_remat_policy=eff_remat_pol,
                )
                with self._state_lock:
                    token_valid = self._grad_token_valid_locked(target_compile_key, target_token)
                    if token_valid:
                        _store_grad_shape_state_locked(target_backend, target_sb, target_ovr, history_so_far, remat_ovr=target_remat_ovr)
                        self._compiled_grad_exec_keys.set(
                            target_exec_key,
                            _CompiledGradEntry(
                                executable=cand_fn,
                                record=new_rec,
                                fenced=True,
                                admission=cand_adm,
                                admitted_with_override=False,
                                token=target_token,
                                compiled_exec=reusable_cand_exec,
                                jax_compile_context=jax_compile_ctx,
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
            retry_full = self._retry_cuda_full_remat(model, complex_shapes)
            tpu_remat_retries: tuple[str, ...] = ()
            if grad_on_tpu and bool(getattr(self, 'use_remat', True)):
                cur_remat_pol = (
                    grad_record.tpu_remat_policy
                    if (grad_record is not None and grad_record.tpu_remat_policy is not None)
                    else self._effective_tpu_remat_policy(remat_override)
                )
                full_ladder = self._tpu_retry_ladder(cur_remat_pol, max_state_residues)
                resolved_cur = full_ladder[0] if (cur_remat_pol == 'auto' and full_ladder) else cur_remat_pol
                tpu_remat_retries = tuple(t for t in full_ladder if t != resolved_cur)
                if remat_override is None and len(complex_shapes) > 1 and 'block' not in tpu_remat_retries:
                    tpu_remat_retries = tpu_remat_retries + ('block',)
            final_remat_ovr = tpu_remat_retries[-1] if tpu_remat_retries else remat_override
            candidates: list[tuple[int | None, str | None, str]] = []
            if retry_full:
                candidates.append((subbatch_size, remat_override, 'full_remat'))
            for next_remat_tier in tpu_remat_retries:
                candidates.append((subbatch_size, next_remat_tier, 'tpu_remat'))
            for narrow_sb in narrower_subbatches:
                candidates.append((narrow_sb, final_remat_ovr, 'narrow_subbatch'))
            for candidate_subbatch, candidate_remat_ovr, retry_kind in candidates:
                strategy = (
                    'full remat at'
                    if retry_kind == 'full_remat'
                    else f'tpu remat={candidate_remat_ovr} at'
                    if retry_kind == 'tpu_remat'
                    else 'narrower'
                )
                _maybe_clear_metal_cache()
                print(
                    f'{residue_total} padded residues ran out of memory executing at subbatch size '
                    f'{subbatch_size}; retrying with {strategy} subbatch size {candidate_subbatch}',
                    flush=True,
                )
                history_so_far.append({
                    'event': (
                        'runtime_oom_full_remat'
                        if retry_kind == 'full_remat'
                        else 'runtime_oom_tpu_remat_fallback'
                        if retry_kind == 'tpu_remat'
                        else 'runtime_oom_narrow_subbatch'
                    ),
                    'attention_backend': attention_backend,
                    'from_subbatch_size': subbatch_size,
                    'to_subbatch_size': candidate_subbatch,
                    'tri_attn_override': tri_override,
                    'tpu_remat_override': candidate_remat_ovr,
                    'error': str(last_oom)[:400],
                })
                retry_compile_key = self._grad_compile_cache_key(model_family, complex_shapes, reference_shapes, losses, attention_backend, candidate_subbatch, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization, static_no_dropout=static_no_dropout, contiguous_prefix_mask=contiguous_prefix_mask, state_sm90_modes=state_sm90_modes, tri_attn_override=tri_override, tpu_remat_override=candidate_remat_ovr, **hoist_kw)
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
                        tpu_remat_override=candidate_remat_ovr,
                        **hoist_kw,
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
                        attention_backend, candidate_subbatch, tri_override, candidate_remat_ovr,
                        candidate_compiled, candidate_exec, candidate_compile_s,
                        {
                            'event': 'runtime_oom_recovered',
                            'attention_backend': attention_backend,
                            'subbatch_size': candidate_subbatch,
                            'tri_attn_override': tri_override,
                            'tpu_remat_override': candidate_remat_ovr,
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
                            'tpu_remat_override': candidate_remat_ovr,
                            'admission_status': cand_adm.status,
                            'admission_metric': cand_adm.metric,
                            'admission_estimate_bytes': cand_adm.estimate_bytes,
                            'admission_budget_bytes': cand_adm.budget_bytes,
                            'admission_reason': cand_adm.reason,
                            'compile_wall_s': candidate_compile_s,
                        })
                        subbatch_size = candidate_subbatch
                        remat_override = candidate_remat_ovr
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
                    remat_override = candidate_remat_ovr
                    continue
                compiled_sequence_gradients = candidate_compiled
                subbatch_size = candidate_subbatch
                remat_override = candidate_remat_ovr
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
                fallback_compile_key = self._grad_compile_cache_key(model_family, complex_shapes, reference_shapes, losses, ATTENTION_FALLBACK_BACKEND, chunked_subbatch, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization, static_no_dropout=static_no_dropout, contiguous_prefix_mask=contiguous_prefix_mask, state_sm90_modes=state_sm90_modes, tri_attn_override=None, tpu_remat_override=remat_override, **hoist_kw)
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
                    tpu_remat_override=remat_override,
                    **hoist_kw,
                )
                with self._state_lock:
                    fallback_token = self._resolve_grad_compile_token_locked(fallback_compile_key, compiled_sequence_gradients)
                try:
                    ok, payload = _admit_and_install_recovery(
                        ATTENTION_FALLBACK_BACKEND, chunked_subbatch, None, remat_override,
                        compiled_sequence_gradients, chunked_exec, chunked_compile_s,
                        {
                            'event': 'runtime_oom_fallback_to_chunked',
                            'from_backend': attention_backend,
                            'to_backend': ATTENTION_FALLBACK_BACKEND,
                            'subbatch_size': chunked_subbatch,
                            'tri_attn_override': None,
                            'tpu_remat_override': remat_override,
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

    def _prepared_method_refs(self) -> tuple:
        base = (
            self._alphafold_runner,
            self._widest_shard_that_fits,
            self._static_embed_cache_active,
            self._get_or_compute_state_static_embeds,
            self._cached_sm90_tri_attn_layout,
            self._cuda_kernel_env_identity,
            self._grad_remat_identity,
            self._static_no_dropout,
            self._device_call_key,
            self._pack_gradient_inputs,
            self._cached_device_scalar,
            self._effective_length_bucket_size,
        )
        if cuda_engine.is_cuda_backend():
            return base + (
                cuda_engine.native_trunk_enabled,
                cuda_engine.native_aux_enabled,
                cuda_engine.native_sm_enabled,
                cuda_engine.prepare_dispatch,
            )
        return base

    @staticmethod
    def _prepared_array_sig_metal(value) -> tuple:
        return _prepared_array_sig_static(value)

    def _prepared_model_state_sig_metal(self, model: str) -> _MetalPreparedModelStateSig:
        return _MetalPreparedModelStateSig(
            model_family=self.model_families.get(model),
            num_recycle=self.num_recycle,
            target_flexibility=self.target_flexibility,
            large_complex_initialization=self.large_complex_initialization,
            target_pad_length=self.target_pad_length,
            length_bucket_size=self.length_bucket_size,
            auto_length_bucket=getattr(self, '_auto_length_bucket', False),
            variable_length=getattr(self, 'variable_length', None),
            multi_chain_binders=self.multi_chain_binders,
            cyclic_offset_mode=self.cyclic_offset_mode,
            fast_kernels=bool(self.fast_kernels),
            is_validation=bool(self.is_validation),
            use_cueq=bool(getattr(self, 'use_cueq', False)),
            use_remat=bool(getattr(self, 'use_remat', True)),
            remat_policy=getattr(self, 'remat_policy', None),
            attention_backend=getattr(self, 'attention_backend', None),
            subbatch_size=getattr(self, 'subbatch_size', None),
            tpu_kernel_config=getattr(self, 'tpu_kernel_config', ()),
            target_chain=getattr(self, 'target_chain', None),
            full_remat_retries=frozenset(getattr(self, '_full_remat_retries', ())),
            accel_fast_kernels=bool(accel.fast_kernels_enabled()),
            default_backend=jax.default_backend(),
            jax_default_device=getattr(jax.config, 'jax_default_device', None),
            jax_enable_x64=bool(getattr(jax.config, 'jax_enable_x64', False)),
            amino_acid_bias_id=id(self.amino_acid_bias),
        )

    def _prepared_cache_set_locked(self, prep_cache: OrderedDict, prep_key: tuple, prep: _MetalPreparedNativeCall) -> None:
        prev = prep_cache.get(prep_key)
        prep_cache[prep_key] = prep
        prep_cache.move_to_end(prep_key)
        while len(prep_cache) > _PREPARED_CALL_MAX_ENTRIES:
            prep_cache.popitem(last=False)

    @staticmethod
    def _prepared_fused_cache_key(fused_update: _FusedUpdate | None):
        if fused_update is None:
            return None
        return (
            id(fused_update.update),
            fused_update.chains,
            tuple((c, id(fused_update.masks[c])) for c, _ in fused_update.chains),
        )

    def _capture_static_embed_runner_checks_metal(
        self,
        model: str,
        complex_shapes: tuple,
        target_flexibility: float,
        cuda_env_id: tuple,
        remat_identity: tuple,
    ) -> tuple | None:
        runner_fn = self._alphafold_runner
        live_sb = resolve_subbatch_size(4, self.subbatch_size, fast_kernels=self.fast_kernels, attention_backend=self.attention_backend)
        if getattr(runner_fn, '__func__', runner_fn) is not _BASE_ALPHAFOLD_RUNNER:
            return None
        live_runner = runner_fn(
            self.model_families[model], live_sb,
            _cuda_env_id=cuda_env_id, _remat_id=remat_identity,
        )
        r_key = getattr(getattr(self, '_tls', None), 'last_alphafold_runner_key', None)
        if r_key is None or live_runner is None or not hasattr(live_runner, 'config'):
            return None
        evo_cfg = live_runner.config.model.embeddings_and_evoformer
        gc = live_runner.config.model.global_config
        checks = []
        for _, _, chain_lengths in complex_shapes:
            p_len = sum(chain_lengths)
            _, _, live_flags = _static_embed_live_flags(
                evo_cfg, gc,
                target_flexibility=target_flexibility,
                cyclic_offset_mode=self.cyclic_offset_mode,
                padded_len=p_len,
                chain_lengths=chain_lengths,
                dev_tag='',
            )
            checks.append((r_key, live_runner, p_len, chain_lengths, live_flags))
        return tuple(checks)

    def _try_run_prepared_native_call_metal(
        self,
        prep_key: tuple,
        model: str,
        protein_states: ProteinStates,
        losses: dict[str, DesignLoss],
        softmax_weight,
        one_hot_weight,
        temperature,
        logit_scale,
        compile_only: bool,
        fused_update: _FusedUpdate | None,
    ) -> tuple[bool, tuple | None, tuple | None]:
        prep_cache = self.__dict__.get('_prepared_native_calls')
        if not prep_cache:
            return False, None, None
        with self._state_lock:
            prep = prep_cache.get(prep_key)
        if prep is None:
            return False, None, None
        env_mismatch = self._prepared_env_snapshot() != prep.raw_env
        method_mismatch = self._prepared_method_refs() != prep.method_refs
        helper_mismatch = self._prepared_helper_refs() != prep.helper_refs
        state_mismatch = self._prepared_model_state_sig_metal(model) != prep.model_state_sig
        if env_mismatch or method_mismatch or helper_mismatch or state_mismatch:
            with self._state_lock:
                if prep_cache.get(prep_key) is prep:
                    self._drop_prepared_call_locked(prep_key, prep)
                    if helper_mismatch:
                        live_helpers = self._prepared_helper_refs()
                        if live_helpers != prep.helper_refs:
                            self._purge_stale_grad_helpers_locked(live_helpers)
            return False, None, None
        if prep.is_fused != (fused_update is not None):
            return False, None, None
        if fused_update is not None:
            if fused_update.update is not prep.fused_update_fn or fused_update.chains != prep.fused_chains:
                with self._state_lock:
                    self._drop_prepared_call_locked(prep_key, prep)
                return False, None, None
            if len(fused_update.masks) != len(prep.fused_mask_refs):
                return False, None, None
            for c_name, mask_ref in prep.fused_mask_refs:
                if fused_update.masks.get(c_name) is not mask_ref:
                    return False, None, None
            if _prepared_tree_sig(fused_update.state) != prep.opt_state_sig:
                return False, None, None
        if prep.static_embed_runner_checks:
            tf_val = prep.model_state_sig.target_flexibility
            cyc_val = prep.model_state_sig.cyclic_offset_mode
            try:
                for _, r_obj, p_len, c_lens, exp_flags in prep.static_embed_runner_checks:
                    _, _, live_flags = _static_embed_live_flags(
                        r_obj.config.model.embeddings_and_evoformer,
                        r_obj.config.model.global_config,
                        target_flexibility=tf_val,
                        cyclic_offset_mode=cyc_val,
                        padded_len=p_len,
                        chain_lengths=c_lens,
                        dev_tag='',
                    )
                    if live_flags != exp_flags:
                        with self._state_lock:
                            self._drop_prepared_call_locked(prep_key, prep)
                        return False, None, None
            except Exception:
                with self._state_lock:
                    self._drop_prepared_call_locked(prep_key, prep)
                return False, None, None
        if type(protein_states) is not dict or len(protein_states) != len(prep.state_specs):
            return False, None, None
        raw_shared_seqs: dict[str, Array] = {}
        orig_shared_chains: dict[str, Protein] = {}
        for s_name, chain_specs in prep.state_specs:
            comp = protein_states.get(s_name)
            if type(comp) is not dict or len(comp) != len(chain_specs):
                return False, None, None
            for c_name, atoms_ref, amask_ref, flags_ref, residx_ref, is_pure_tmpl, seq_ref, seq_sig in chain_specs:
                p = comp.get(c_name)
                if p is None:
                    return False, None, None
                if (
                    p.atoms is not atoms_ref
                    or p.atom_mask is not amask_ref
                    or p.flags is not flags_ref
                    or p.residue_index is not residx_ref
                ):
                    return False, None, None
                seq = p.sequence
                if is_pure_tmpl and seq is not seq_ref:
                    return False, None, None
                if self._prepared_array_sig_metal(seq) != seq_sig:
                    return False, None, None
                if c_name not in raw_shared_seqs:
                    raw_shared_seqs[c_name] = seq
                    orig_shared_chains[c_name] = p
                elif seq is not raw_shared_seqs[c_name]:
                    return False, None, None
        if type(losses) is not dict or len(losses) != len(prep.loss_specs):
            return False, None, None
        if not _loss_partial_checks_match(prep.loss_partial_checks):
            with self._state_lock:
                self._drop_prepared_call_locked(prep_key, prep)
            return False, None, None
        for l_name, l_fn, l_req, l_wtype, l_wval, _l_canon in prep.loss_specs:
            entry = losses.get(l_name)
            if (
                entry is None
                or entry.function is not l_fn
                or entry.required_states != l_req
                or entry.interface_mask is not None
            ):
                return False, None, None
            ew = entry.weight
            if type(ew) is not l_wtype or l_wtype not in (bool, int, float) or ew != l_wval:
                return False, None, None
        with self._state_lock:
            if self.model_parameters.get(model) is not prep.params_snapshot:
                self._drop_prepared_call_locked(prep_key, prep)
                return False, None, None
            if self._param_tree_sigs.get(model) != prep.param_tree_sig or getattr(self, '_param_gen', 0) != prep.param_gen:
                self._drop_prepared_call_locked(prep_key, prep)
                return False, None, None
            if not _dict_checks_match(prep.param_dchecks):
                self._drop_prepared_call_locked(prep_key, prep)
                return False, None, None
            if (
                self.shape_attention_backend.get(prep.shape_signature) != prep.cached_backend
                or self.shape_subbatch_size.get(prep.shape_signature) != prep.cached_subbatch
                or getattr(self, '_shape_tri_attn_override', {}).get(prep.shape_signature) != prep.cached_tri_override
            ):
                self._drop_prepared_call_locked(prep_key, prep)
                return False, None, None
            raw_exec_entry = self._compiled_grad_exec_keys.get(prep.grad_exec_key)
            if raw_exec_entry is not prep.cached_grad_entry or not raw_exec_entry.fenced:
                self._drop_prepared_call_locked(prep_key, prep)
                return False, None, None
            if not self._grad_token_valid_locked(prep.grad_compile_key, prep.grad_token):
                self._drop_prepared_call_locked(prep_key, prep)
                return False, None, None
            if prep.exec_fence_key not in self.executed_lengths:
                self._drop_prepared_call_locked(prep_key, prep)
                return False, None, None
            if prep.static_embed_l2_checks:
                l2_cache = self.__dict__.get('_static_embed_cache')
                if not l2_cache:
                    self._drop_prepared_call_locked(prep_key, prep)
                    return False, None, None
                for l2_key, l2_bundle in prep.static_embed_l2_checks:
                    hit = l2_cache.get(l2_key)
                    if hit is None or hit[0] is not l2_bundle:
                        self._drop_prepared_call_locked(prep_key, prep)
                        return False, None, None
            if prep.static_embed_runner_checks:
                for r_key, r_obj, _, _, _ in prep.static_embed_runner_checks:
                    if r_key is not None and self.alphafold_runners.get(r_key) is not r_obj:
                        self._drop_prepared_call_locked(prep_key, prep)
                        return False, None, None
            if bool(self.dropout) != bool(prep.dropout_val):
                return False, None, None
            call_key = self._device_call_key(compile_only)
        if self._prepared_array_sig_metal(call_key) != prep.key_sig:
            return False, None, None
        dyn_scalars = (
            self._norm_dyn_scalar(softmax_weight),
            self._norm_dyn_scalar(one_hot_weight),
            self._norm_dyn_scalar(temperature),
            self._norm_dyn_scalar(logit_scale),
        )
        if any(self._prepared_array_sig_metal(sd) != exp_sig for sd, exp_sig in zip(dyn_scalars, prep.dyn_scalar_sigs)):
            return False, None, None
        new_sequences: dict[str, Array] = {}
        seq_pad_caches = prep.seq_pad_caches
        for c_canon, c_src, padded_len, is_exact in prep.seq_specs:
            seq = raw_shared_seqs[c_src]
            if is_exact:
                new_sequences[c_canon] = seq
            else:
                new_sequences[c_canon] = self._pad_cached_seq(seq_pad_caches, c_canon, seq, padded_len)
        self._tls.grad_compile_ready = True
        self._tls.last_grad_compile_entry = (
            prep.grad_compile_key,
            prep.executable,
            prep.grad_token[1] if prep.grad_token is not None else None,
        )
        try:
            scalar_devs = [dyn_scalars[0], dyn_scalars[1], dyn_scalars[2], dyn_scalars[3]]
            dropout_dev = prep.scalar_cache[0][2]
            if not all(type(sv) is exp_t and sv == exp_v for sv, (exp_t, exp_v, _exp_d) in zip((prep.dropout_val,), prep.scalar_cache[:1])):
                dropout_dev = self._cached_device_scalar(prep.dropout_val)
            tail = prep.optional_tail_args + ((fused_update,) if prep.is_fused else ())
            call_args = (
                prep.params_snapshot,
                call_key,
                new_sequences,
                prep.state_templates,
                prep.reference_templates,
                prep.weights_dict,
                prep.frozen_interfaces,
                dropout_dev,
                *scalar_devs,
            ) + tail
            (design_loss, prediction_arrays), shared_chain_gradients = prep.executable(*call_args)
        except Exception as exc:
            with self._state_lock:
                self._drop_prepared_call_locked(prep_key, prep)
            shared_exec = getattr(prep.cached_grad_entry, 'executable', None)
            if prep.executable is shared_exec:
                return False, None, (prep.grad_exec_key, prep.executable, exc, call_key)
            return False, None, None
        with self._state_lock:
            self._install_grad_record(prep.grad_record)
            if prep_cache.get(prep_key) is prep:
                prep_cache.move_to_end(prep_key)
        has_hook = getattr(self, '_post_first_gradient_hook', None) is not None
        out_states = (
            {s_src: {k: copy.copy(p) for k, p in protein_states[s_src].items()} for s_src, *_ in prep.output_specs}
            if has_hook
            else protein_states
        )
        if has_hook:
            self._fire_post_first_gradient_hook()
        predictions: StructurePredictions = {}
        use_lazy = bool(prep.model_state_sig.fast_kernels)
        for s_src, s_canon, src_chains, canon_chains, chain_lengths, true_lengths, metric_rename_items, is_exact_len in prep.output_specs:
            positions, mask, metrics = prediction_arrays[s_canon]
            renamed_metrics = {metric_rename_items.get(name, name): value for name, value in metrics.items()}
            if use_lazy:
                predictions[s_src] = _LazyStructurePrediction.from_padded(
                    out_states[s_src], src_chains, canon_chains, chain_lengths, true_lengths, positions, mask, renamed_metrics
                )
            else:
                predicted_chain_arrays = split_residue_arrays_by_chain(canon_chains, chain_lengths, atoms=positions, atom_mask=mask)
                predicted_complex = {
                    name: out_states[s_src][name].replace(**{field: value[:true_length] for field, value in predicted_chain_arrays[canon_chain].items()})
                    for name, canon_chain, true_length in zip(src_chains, canon_chains, true_lengths)
                }
                predictions[s_src] = StructurePrediction(
                    protein_complex=predicted_complex,
                    metrics=trim_padded_metrics(renamed_metrics, real_residue_positions(chain_lengths, true_lengths)) if not is_exact_len else renamed_metrics,
                )
        if prep.is_fused:
            return True, (predictions, shared_chain_gradients, design_loss), None
        seq_grads: dict[str, Array] = {}
        for c_canon, c_src, true_len, is_exact in prep.grad_output_specs:
            if c_canon in shared_chain_gradients:
                g = shared_chain_gradients[c_canon]
                seq_grads[c_src] = g if (is_exact and getattr(g, 'shape', (None,))[0] == true_len) else g[:true_len]
            else:
                seq_grads[c_src] = jnp.zeros_like(orig_shared_chains[c_src].sequence)
        return True, (predictions, seq_grads, design_loss), None

    def _sequence_gradients_in_context_metal(self, protein_states: ProteinStates, losses: dict[str, DesignLoss], model: str | None=None, softmax_weight: float=1.0, one_hot_weight: float=0.0, temperature: float=1.0, logit_scale: float=2.0, reference_predictions: StructurePredictions | None=None, compile_only: bool=False, compile_blocking: bool=True, fused_update: _FusedUpdate | None=None) -> tuple[StructurePredictions, dict[str, Array] | tuple, Array]:
        model = self._resolve_model_name(model, compile_only=compile_only)
        prep_exec_failure = None
        with self._state_lock:
            cur_dropout_val = bool(self.dropout)
        prep_key = (model, self._prepared_fused_cache_key(fused_update), cur_dropout_val)
        if (
            reference_predictions is None
            and not compile_only
            and _prepared_call_enabled()
        ):
            hit, payload, prep_exec_failure = self._try_run_prepared_native_call_metal(
                prep_key, model, protein_states, losses,
                softmax_weight, one_hot_weight, temperature, logit_scale, compile_only, fused_update,
            )
            if hit:
                return payload
        want_prep_build = (
            reference_predictions is None
            and not compile_only
            and prep_exec_failure is None
            and _prepared_call_enabled()
            and not _fence_every_step_enabled()
            and not _default_backend_is_tpu_fail_closed()
            and type(protein_states) is dict
            and type(losses) is dict
        )
        pre_raw_env = self._prepared_env_snapshot() if want_prep_build else None
        pre_method_refs = self._prepared_method_refs() if want_prep_build else None
        pre_helper_refs = self._prepared_helper_refs()
        pre_model_state_sig = None
        pre_params_snapshot = None
        pre_param_tree_sig = None
        pre_param_gen = None
        with self._state_lock:
            last_helpers = self.__dict__.get('_last_grad_helper_refs')
            if last_helpers is None:
                self._last_grad_helper_refs = pre_helper_refs
            elif last_helpers != pre_helper_refs:
                self._purge_stale_grad_helpers_locked(pre_helper_refs)
            num_recycle = self.num_recycle
            target_flexibility = self.target_flexibility
            large_complex_initialization = self.large_complex_initialization
            dropout = self.dropout
            call_key = prep_exec_failure[3] if prep_exec_failure is not None else self._device_call_key(compile_only)
            if want_prep_build:
                pre_model_state_sig = self._prepared_model_state_sig_metal(model)
                pre_params_snapshot = self.model_parameters.get(model)
                pre_param_tree_sig = self._param_tree_sigs.get(model)
                pre_param_gen = getattr(self, '_param_gen', 0)
        ps_snap = protein_states
        losses_snap = losses
        losses_for_rename = losses
        pre_p_dchecks = None
        pre_loss_kw_checks = None
        orig_partial_kw_ids: set[int] = set()
        if want_prep_build:
            if not all(type(c) is dict for c in protein_states.values()):
                want_prep_build = False
            else:
                ps_snap = {s: {k: copy.copy(p) for k, p in c.items()} for s, c in protein_states.items()}
                losses_snap = dict(losses)
                pre_p_dchecks = _snapshot_dict_checks(pre_params_snapshot)
                _lkw: list | None = []
                _frozen_losses = {}
                for _lk, _le in losses_snap.items():
                    if _le.interface_mask is not None or type(_le.weight) not in (bool, int, float):
                        _lkw = None
                        break
                    _sc = _snapshot_and_clone_loss_partials(_le.function)
                    if _sc is None:
                        _lkw = None
                        break
                    _c, _cloned_fn, _kw_ids = _sc
                    _lkw.extend(_c)
                    orig_partial_kw_ids.update(_kw_ids)
                    _frozen_losses[_lk] = (
                        _le._replace(function=_cloned_fn)
                        if isinstance(_le.function, functools.partial)
                        else _le
                    )
                pre_loss_kw_checks = tuple(_lkw) if _lkw is not None else None
                if pre_p_dchecks is None or pre_loss_kw_checks is None:
                    want_prep_build = False
                else:
                    losses_for_rename = _frozen_losses
        _, original_shared_chains = collect_shared_chains(ps_snap)
        max_raw_state_len = max((sum(len(p) for p in comp.values()) for comp in ps_snap.values()), default=0)
        bucket_size = self._effective_length_bucket_size(max_raw_state_len)
        state_names, chain_names, complex_shapes, shared_chain_names, shared_chains, sequences, state_templates = self._pack_gradient_inputs(ps_snap, bucket_size)
        orig_losses = losses_snap
        metric_source_names = {renamed_loss_name(name, state_names): name for name in losses_snap}
        losses = renamed_state_losses(losses_for_rename, state_names)
        if want_prep_build and orig_partial_kw_ids:
            losses_clean = dict(losses)
            with self._state_lock:
                _prp_cache = self.__dict__.setdefault('_private_renamed_partials', OrderedDict())
                for _lc, _re in losses.items():
                    _ls = metric_source_names[_lc]
                    _fe = losses_for_rename[_ls]
                    if isinstance(_fe.function, functools.partial):
                        losses_clean[_lc] = _re._replace(
                            function=_private_renamed_partial(_prp_cache, _fe.function, state_names)
                        )
            losses = losses_clean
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
        weights = {name: self._cached_device_scalar(entry.weight, dtype=jnp.float32) for name, entry in losses.items()}
        frozen_interfaces = frozen_interface_arguments(losses, shared_chains)
        model_family = self.model_families[model]
        cuda_env_id = self._cuda_kernel_env_identity()
        remat_identity = self._grad_remat_identity(_cuda_env_id=cuda_env_id)
        remat_config = (remat_identity, (model_family, complex_shapes, remat_identity) in getattr(self, '_full_remat_retries', ()))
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
        state_static_embeds: dict[str, dict[str, Array]] = {}
        pre_se_runner_checks: tuple | None = ()
        if model_family[0] != 'monomer' and self._static_embed_cache_active(model_family):
            if want_prep_build:
                pre_se_runner_checks = self._capture_static_embed_runner_checks_metal(
                    model, complex_shapes, target_flexibility, cuda_env_id, remat_identity
                )
            all_static_ok = True
            for state_name, state_chain_names, chain_lengths in complex_shapes:
                tmpl = state_templates[state_name]
                se = self._get_or_compute_state_static_embeds(
                    model,
                    state_chain_names,
                    chain_lengths,
                    sequences,
                    tmpl['atoms'],
                    tmpl['atom_mask'],
                    tmpl['flags'],
                    tmpl['residue_index'],
                    target_flexibility=target_flexibility,
                    _cuda_env_id=cuda_env_id,
                    _remat_id=remat_identity,
                )
                if se is None:
                    all_static_ok = False
                    break
                state_static_embeds[state_name] = se
            if not all_static_ok:
                state_static_embeds = {}
        has_static_embeds = bool(state_static_embeds)
        trunk_slabs = self._get_or_compute_trunk_slabs(model, is_validation=False, num_recycle=num_recycle, batched=False)
        has_trunk_slabs = trunk_slabs is not None
        if not has_static_embeds:
            pre_se_runner_checks = ()
        elif want_prep_build:
            if pre_se_runner_checks is None:
                want_prep_build = False
            else:
                try:
                    tf_val = pre_model_state_sig.target_flexibility
                    cyc_val = pre_model_state_sig.cyclic_offset_mode
                    for _, r_obj, p_len, c_lens, exp_flags in pre_se_runner_checks:
                        _, _, live_flags = _static_embed_live_flags(
                            r_obj.config.model.embeddings_and_evoformer,
                            r_obj.config.model.global_config,
                            target_flexibility=tf_val,
                            cyclic_offset_mode=cyc_val,
                            padded_len=p_len,
                            chain_lengths=c_lens,
                            dev_tag='',
                        )
                        if live_flags != exp_flags:
                            want_prep_build = False
                            break
                except Exception:
                    want_prep_build = False
        pre_state_specs = None
        pre_loss_specs = None
        pre_seq_specs = None
        pre_grad_output_specs = None
        pre_output_specs = None
        pre_seq_pad_caches = None
        pre_se_l2_checks: list[tuple] = []
        pre_strong_refs_list: list[object] = []
        pre_scalar_slots = None
        pre_dyn_seq_canon: tuple = ()
        pre_pure_seq_canon: tuple = ()
        pre_fused_mask_refs: tuple = ()
        pre_opt_state_sig: tuple | None = None
        shape_signature = (model_family, complex_shapes, reference_shapes, self.multi_chain_binders, num_recycle, target_flexibility, large_complex_initialization, bool(self.fast_kernels), getattr(self, 'tpu_kernel_config', ()), use_cueq, remat_identity, static_no_dropout, bf16_pair_output, bool(contiguous_prefix_mask), state_sm90_modes, has_static_embeds)
        if has_trunk_slabs:
            shape_signature = shape_signature + (('trunk_slabs',),)
        residue_total = sum(sum(chain_lengths) for _, _, chain_lengths in complex_shapes)
        max_state_residues = max((sum(chain_lengths) for _, _, chain_lengths in complex_shapes), default=0)
        with self._state_lock:
            cached_backend = self.shape_attention_backend.get(shape_signature)
            cached_subbatch = self.shape_subbatch_size.get(shape_signature)
            cached_tri_override = getattr(self, '_shape_tri_attn_override', {}).get(shape_signature)
        attention_backend = cached_backend if cached_backend is not None else self.attention_backend
        subbatch_size = cached_subbatch if cached_backend is not None else self.subbatch_ladder(residue_total, attention_backend)[0]
        tri_override: str | None = cached_tri_override if cached_backend is not None else None
        params_snapshot = self.model_parameters[model]
        dropout_dev = self._cached_device_scalar(dropout)
        sw_dev = self._norm_dyn_scalar(softmax_weight)
        oh_dev = self._norm_dyn_scalar(one_hot_weight)
        temp_dev = self._norm_dyn_scalar(temperature)
        ls_dev = self._norm_dyn_scalar(logit_scale)
        gradient_arguments = (params_snapshot, call_key, sequences, state_templates, reference_templates, weights, frozen_interfaces, dropout_dev, sw_dev, oh_dev, temp_dev, ls_dev)
        if has_kv_perm_state:
            gradient_arguments = gradient_arguments + (state_kv_perms,)
        if has_static_embeds:
            gradient_arguments = gradient_arguments + (state_static_embeds,)
        if has_trunk_slabs:
            gradient_arguments = gradient_arguments + (trunk_slabs,)
        opt_tail_static = gradient_arguments[12:]
        if fused_update is not None:
            gradient_arguments += (fused_update,)
        if want_prep_build and not reference_templates and not frozen_interfaces:
            try:
                _pure_tmpl_by_state: dict[str, set[str]] = {}
                _se_ok = True
                for sn, s_chains, s_lens in complex_shapes:
                    tmpl = state_templates[sn]
                    li = self._static_embed_flags_layout(tmpl['flags'], s_chains, s_lens)
                    if li is None or li[0] or li[2]:
                        _se_ok = False
                        break
                    _pure_tmpl_by_state[sn] = set(li[1])
                    if has_static_embeds:
                        _l2_cache = self.__dict__.get('_static_embed_cache') or {}
                        bundle = state_static_embeds[sn]
                        matched_l2 = next(
                            ((l2k, bundle) for l2k, l2v in reversed(list(_l2_cache.items())) if l2v[0] is bundle),
                            None,
                        )
                        if matched_l2 is None:
                            _se_ok = False
                            break
                        pre_se_l2_checks.append(matched_l2)
                if _se_ok:
                    _state_specs = []
                    _seen_shared_seq: dict[str, Array] = {}
                    pre_strong_refs_list = [params_snapshot, state_templates, state_kv_perms, state_static_embeds, self.amino_acid_bias]
                    _pure_everywhere = set(shared_chain_names)
                    for sn, s_chains, _ in complex_shapes:
                        s_src = state_source_names[sn]
                        pure_set = _pure_tmpl_by_state.get(sn, set())
                        _pure_everywhere &= pure_set
                        c_specs = []
                        for c_canon in s_chains:
                            c_src = chain_source_names[c_canon]
                            p = ps_snap[s_src][c_src]
                            if not (
                                _is_concrete_array(p.atoms)
                                and _is_concrete_array(p.atom_mask)
                                and _is_concrete_array(p.flags)
                                and _is_concrete_array(p.residue_index)
                            ):
                                _se_ok = False
                                break
                            if c_src in _seen_shared_seq:
                                if p.sequence is not _seen_shared_seq[c_src]:
                                    _se_ok = False
                                    break
                            else:
                                _seen_shared_seq[c_src] = p.sequence
                            is_pure = c_canon in pure_set
                            seq_ref = p.sequence if is_pure else None
                            if is_pure:
                                if not _is_concrete_array(seq_ref):
                                    _se_ok = False
                                    break
                                pre_strong_refs_list.append(seq_ref)
                            pre_strong_refs_list.extend((p.atoms, p.atom_mask, p.flags, p.residue_index))
                            c_specs.append((
                                c_src, p.atoms, p.atom_mask, p.flags, p.residue_index,
                                is_pure, seq_ref, self._prepared_array_sig_metal(p.sequence),
                            ))
                        if not _se_ok:
                            break
                        _state_specs.append((s_src, tuple(c_specs)))
                    if _se_ok and fused_update is not None:
                        _fused_canon = {c_canon for _c_src, c_canon in fused_update.chains}
                        if _fused_canon & _pure_everywhere:
                            _se_ok = False
                        else:
                            pre_fused_mask_refs = tuple((c_src, fused_update.masks[c_src]) for c_src, _ in fused_update.chains)
                            pre_strong_refs_list.extend(m for _, m in pre_fused_mask_refs)
                            pre_opt_state_sig = _prepared_tree_sig(fused_update.state)
                if _se_ok:
                    _loss_specs = []
                    for l_canon, _entry in losses.items():
                        l_src = metric_source_names[l_canon]
                        orig_entry = orig_losses[l_src]
                        ew = orig_entry.weight
                        if orig_entry.interface_mask is not None or type(ew) not in (bool, int, float):
                            _se_ok = False
                            break
                        _loss_specs.append((l_src, orig_entry.function, orig_entry.required_states, type(ew), ew, l_canon))
                if _se_ok:
                    _seq_specs = []
                    _grad_output_specs = []
                    _seq_pad_caches: dict = {}
                    for sn, s_chains, s_lens in complex_shapes:
                        for c_canon, padded_len in zip(s_chains, s_lens):
                            c_src = chain_source_names[c_canon]
                            true_len = len(original_shared_chains[c_src])
                            is_exact = (true_len == padded_len)
                            if not any(x[0] == c_canon for x in _seq_specs):
                                _seq_specs.append((c_canon, c_src, padded_len, is_exact))
                                if not is_exact:
                                    raw_s = original_shared_chains[c_src].sequence
                                    if _is_concrete_array(raw_s) and _is_concrete_array(sequences[c_canon]):
                                        _seq_pad_caches[c_canon] = (raw_s, sequences[c_canon])
                    for c_canon in shared_chain_names:
                        c_src = chain_source_names[c_canon]
                        true_len = len(original_shared_chains[c_src])
                        padded_len = len(sequences[c_canon])
                        _grad_output_specs.append((c_canon, c_src, true_len, true_len == padded_len))
                    _output_specs = []
                    for sn, s_chains, s_lens in complex_shapes:
                        s_src = state_source_names[sn]
                        src_chains = tuple(chain_source_names[c] for c in s_chains)
                        true_lengths = tuple(len(ps_snap[s_src][name]) for name in src_chains)
                        _output_specs.append((
                            s_src, sn, src_chains, s_chains, s_lens, true_lengths,
                            dict(metric_source_names), s_lens == true_lengths,
                        ))
                    _scalar_vals = (dropout, softmax_weight, one_hot_weight, temperature, logit_scale)
                    if all(type(sv) in (bool, int, float) or _is_concrete_array(sv) for sv in _scalar_vals) and len(_loss_specs) == len(losses):
                        pre_state_specs = tuple(_state_specs)
                        pre_loss_specs = tuple(_loss_specs)
                        pre_seq_specs = tuple(_seq_specs)
                        pre_grad_output_specs = tuple(_grad_output_specs)
                        pre_output_specs = tuple(_output_specs)
                        pre_seq_pad_caches = _seq_pad_caches
                        pre_scalar_slots = tuple((type(sv), sv, sd) for sv, sd in zip(_scalar_vals, gradient_arguments[7:12]))
                        pre_pure_seq_canon = tuple(c for c in shared_chain_names if c in _pure_everywhere)
                        pre_dyn_seq_canon = tuple(c for c in shared_chain_names if c not in _pure_everywhere)
                    else:
                        want_prep_build = False
                else:
                    want_prep_build = False
            except Exception:
                want_prep_build = False
        loss_sig = self._grad_loss_signature(losses)
        param_tree_sig = self._param_tree_sigs.get(model)
        seq_sig = tuple((k, _array_signature(sequences[k])) for k in sequences)
        scalar_sig = tuple(_array_signature(a) for a in gradient_arguments[7:12])
        weights_sig = tuple((k, _array_signature(weights[k])) for k in sorted(weights))
        fast_arg_key = (
            shape_signature,
            loss_sig,
            param_tree_sig,
            _array_signature(call_key),
            seq_sig,
            tuple((sn, tuple((fn, id(arr)) for fn, arr in state_templates[sn].items())) for sn in state_templates),
            weights_sig,
            scalar_sig,
            tuple((k, id(v)) for k, v in state_kv_perms.items()) if has_kv_perm_state else (),
            tuple((sn, tuple((k, id(v)) for k, v in state_static_embeds[sn].items())) for sn in state_static_embeds) if has_static_embeds else (),
            tuple((k, id(v)) for k, v in trunk_slabs.items()) if has_trunk_slabs else (),
            cached_backend,
            cached_subbatch,
            cached_tri_override,
            getattr(self, 'attention_backend', None),
            getattr(self, 'subbatch_size', None),
            getattr(self, 'multi_chain_binders', ()),
            getattr(self, 'use_remat', True),
            remat_config,
            getattr(self, 'tpu_kernel_config', ()),
            bool(bf16_pair_output),
            bool(accel.fast_kernels_enabled()),
        ) if (not reference_templates and fused_update is None and not frozen_interfaces) else None
        last_fast = getattr(self._tls, 'last_grad_fast_lookup', None) if fast_arg_key is not None else None
        if last_fast is not None and last_fast[0] == fast_arg_key:
            _, grad_arg_sig, grad_compile_key, grad_exec_key, exec_fence_key, compile_lock_key, _strong = last_fast
        else:
            grad_arg_sig = _args_signature(param_tree_sig, gradient_arguments[1:])
            grad_compile_key = self._grad_compile_cache_key(model_family, complex_shapes, reference_shapes, losses, attention_backend, subbatch_size, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization, static_no_dropout=static_no_dropout, contiguous_prefix_mask=contiguous_prefix_mask, state_sm90_modes=state_sm90_modes, tri_attn_override=tri_override, remat_config=remat_config, has_static_embeds=has_static_embeds, has_trunk_slabs=has_trunk_slabs)
            grad_exec_key = (grad_compile_key, loss_sig, grad_arg_sig)
            exec_fence_key = (grad_compile_key, grad_arg_sig)
            compile_lock_key = self._grad_compile_lock_key(shape_signature, losses, attention_backend, subbatch_size, grad_arg_sig)
            if fast_arg_key is not None:
                self._tls.last_grad_fast_lookup = (
                    fast_arg_key, grad_arg_sig, grad_compile_key, grad_exec_key,
                    exec_fence_key, compile_lock_key,
                    (state_templates, state_kv_perms, state_static_embeds, trunk_slabs),
                )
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
            if cur_backend == attention_backend and cur_subbatch == subbatch_size and cur_override == tri_override:
                cur_compile_key = grad_compile_key
                cur_exec_key = grad_exec_key
            else:
                cur_compile_key = self._grad_compile_cache_key(
                    model_family, complex_shapes, reference_shapes, losses,
                    cur_backend, cur_subbatch,
                    num_recycle=num_recycle, target_flexibility=target_flexibility,
                    large_complex_initialization=large_complex_initialization,
                    static_no_dropout=static_no_dropout,
                    contiguous_prefix_mask=contiguous_prefix_mask,
                    state_sm90_modes=state_sm90_modes,
                    tri_attn_override=cur_override,
                    remat_config=remat_config,
                    has_static_embeds=has_static_embeds,
                    has_trunk_slabs=has_trunk_slabs,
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
                    has_static_embeds=has_static_embeds,
                    has_trunk_slabs=has_trunk_slabs,
                    allow_ext_tape_release=not compile_only,
                )
            fit_adm = getattr(getattr(self, '_tls', None), 'last_fit_admission', None)
            fit_over_budget = False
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
                has_static_embeds=has_static_embeds,
                has_trunk_slabs=has_trunk_slabs,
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
                        elif not compile_only and _default_backend_is_tpu_fail_closed():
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
                                has_static_embeds=has_static_embeds,
                            )
                            with self._state_lock:
                                grad_token = self._resolve_grad_compile_token_locked(grad_compile_key, compiled_sequence_gradients)
        self._tls.grad_compile_ready = compile_ready
        _cur_helpers_post_compile = self._prepared_helper_refs()
        if _cur_helpers_post_compile != pre_helper_refs:
            with self._state_lock:
                self._purge_stale_grad_helpers_locked(_cur_helpers_post_compile)
            want_prep_build = False
        if grad_record is not None:
            with self._state_lock:
                self._install_compiled_grad_record(grad_record)
        if compile_only:
            return {}, {}, jnp.asarray(0.0)
        if compiled_sequence_gradients is None:
            self._tls.last_grad_compile_entry = None
            compiled_sequence_gradients = self._compiled_sequence_gradients(model, complex_shapes, reference_shapes, losses, attention_backend, subbatch_size, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization, tri_attn_override=tri_override, contiguous_prefix_mask=contiguous_prefix_mask, state_sm90_modes=state_sm90_modes, has_static_embeds=has_static_embeds)
            with self._state_lock:
                grad_token = self._resolve_grad_compile_token_locked(grad_compile_key, compiled_sequence_gradients)
            _cur_helpers_post_compile = self._prepared_helper_refs()
            if _cur_helpers_post_compile != pre_helper_refs:
                with self._state_lock:
                    self._purge_stale_grad_helpers_locked(_cur_helpers_post_compile)
                want_prep_build = False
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
            if (
                prep_exec_failure is not None
                and grad_exec_key == prep_exec_failure[0]
                and compiled_sequence_gradients is prep_exec_failure[1]
            ):
                raise prep_exec_failure[2]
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
            fits_patched = _fits_monkeypatched()
            grad_on_tpu = _default_backend_is_tpu_fail_closed()

            def _admit_and_install_recovery(target_backend: str, target_sb: int | None, target_ovr: str | None, cand_fn: Callable, cand_exec, compile_s: float, event_dict: dict, target_compile_key: tuple, target_exec_key: tuple, target_fence_key: tuple, target_token: tuple[Callable, int] | None) -> tuple[bool, tuple | None]:
                cand_mem = executable_memory_report(cand_exec)
                cand_hlo = _inspect_executable_hlo(cand_exec)
                cand_adm, cand_fits = _admit_executable(
                    cand_exec, param_bytes=param_bytes, mem_report=cand_mem,
                    on_tpu=grad_on_tpu, fits_patched=fits_patched,
                )
                if not cand_fits and (grad_on_tpu or fits_patched):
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
                                admitted_with_override=False,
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
            retry_full = self._retry_cuda_full_remat(model, complex_shapes)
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
                retry_compile_key = self._grad_compile_cache_key(model_family, complex_shapes, reference_shapes, losses, attention_backend, candidate_subbatch, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization, static_no_dropout=static_no_dropout, contiguous_prefix_mask=contiguous_prefix_mask, state_sm90_modes=state_sm90_modes, tri_attn_override=tri_override, has_static_embeds=has_static_embeds, has_trunk_slabs=has_trunk_slabs)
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
                        has_static_embeds=has_static_embeds,
                        has_trunk_slabs=has_trunk_slabs,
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
                fallback_compile_key = self._grad_compile_cache_key(model_family, complex_shapes, reference_shapes, losses, ATTENTION_FALLBACK_BACKEND, chunked_subbatch, num_recycle=num_recycle, target_flexibility=target_flexibility, large_complex_initialization=large_complex_initialization, static_no_dropout=static_no_dropout, contiguous_prefix_mask=contiguous_prefix_mask, state_sm90_modes=state_sm90_modes, tri_attn_override=None, has_static_embeds=has_static_embeds, has_trunk_slabs=has_trunk_slabs)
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
                    has_static_embeds=has_static_embeds,
                    has_trunk_slabs=has_trunk_slabs,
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
        if (
            want_prep_build
            and pre_state_specs is not None
            and pre_loss_specs is not None
            and pre_scalar_slots is not None
            and not reference_templates
            and not frozen_interfaces
            and not compile_only
            and grad_record is not None
            and cached_grad_entry is not None
            and (did_fence or cached_grad_entry.fenced)
            and not _fence_every_step_enabled()
            and not _default_backend_is_tpu_fail_closed()
            and _prepared_call_enabled()
            and type(protein_states) is dict
            and type(orig_losses) is dict
            and params_snapshot is pre_params_snapshot
            and pre_p_dchecks is not None
            and pre_loss_kw_checks is not None
            and _loss_partial_checks_match(pre_loss_kw_checks)
            and self._prepared_env_snapshot() == pre_raw_env
            and self._prepared_model_state_sig_metal(model) == pre_model_state_sig
            and self._prepared_method_refs() == pre_method_refs
            and self._prepared_helper_refs() == pre_helper_refs
        ):
            try:
                se_ok = True
                if has_static_embeds and pre_se_runner_checks:
                    tf_val = pre_model_state_sig.target_flexibility
                    cyc_val = pre_model_state_sig.cyclic_offset_mode
                    for _, r_obj, p_len, c_lens, exp_flags in pre_se_runner_checks:
                        _, _, live_flags = _static_embed_live_flags(
                            r_obj.config.model.embeddings_and_evoformer,
                            r_obj.config.model.global_config,
                            target_flexibility=tf_val,
                            cyclic_offset_mode=cyc_val,
                            padded_len=p_len,
                            chain_lengths=c_lens,
                            dev_tag='',
                        )
                        if live_flags != exp_flags:
                            se_ok = False
                            break
                if se_ok:
                    with self._state_lock:
                        token_now = self._grad_token_valid_locked(grad_compile_key, grad_token)
                        cur_exec_entry = self._compiled_grad_exec_keys.get(grad_exec_key)
                        l2_now = self.__dict__.get('_static_embed_cache') or {}
                        l2_ok = all((l2_now.get(l2k) is not None and l2_now[l2k][0] is l2b) for l2k, l2b in pre_se_l2_checks)
                        rc_ok = all(
                            (r_key is None or self.alphafold_runners.get(r_key) is r_obj)
                            for r_key, r_obj, _, _, _ in pre_se_runner_checks
                        )
                        pub_backend = self.shape_attention_backend.get(shape_signature)
                        pub_subbatch = self.shape_subbatch_size.get(shape_signature)
                        pub_tri_override = getattr(self, '_shape_tri_attn_override', {}).get(shape_signature)
                        if (
                            token_now
                            and cur_exec_entry is not None
                            and cur_exec_entry.record is grad_record
                            and cur_exec_entry.executable is compiled_sequence_gradients
                            and cur_exec_entry.fenced
                            and exec_fence_key in self.executed_lengths
                            and self.model_parameters.get(model) is pre_params_snapshot
                            and self._param_tree_sigs.get(model) == pre_param_tree_sig
                            and getattr(self, '_param_gen', 0) == pre_param_gen
                            and _dict_checks_match(pre_p_dchecks)
                            and pub_backend == grad_record.executed_attention_backend
                            and pub_subbatch == grad_record.executed_subbatch_size
                            and pub_tri_override == grad_record.tri_attn_override
                            and l2_ok
                            and rc_ok
                        ):
                            prep = _MetalPreparedNativeCall(
                                prep_key=prep_key,
                                model=model,
                                is_fused=(fused_update is not None),
                                dropout_val=bool(dropout),
                                raw_env=pre_raw_env,
                                model_state_sig=pre_model_state_sig,
                                params_snapshot=pre_params_snapshot,
                                param_tree_sig=pre_param_tree_sig,
                                param_gen=pre_param_gen,
                                param_dchecks=pre_p_dchecks,
                                shape_signature=shape_signature,
                                cached_backend=pub_backend,
                                cached_subbatch=pub_subbatch,
                                cached_tri_override=pub_tri_override,
                                grad_compile_key=grad_compile_key,
                                grad_exec_key=grad_exec_key,
                                exec_fence_key=exec_fence_key,
                                grad_token=grad_token,
                                cached_grad_entry=cur_exec_entry,
                                grad_record=grad_record,
                                executable=compiled_sequence_gradients,
                                method_refs=pre_method_refs,
                                helper_refs=pre_helper_refs,
                                state_specs=pre_state_specs,
                                loss_specs=pre_loss_specs,
                                weights_dict=weights,
                                state_templates=state_templates,
                                reference_templates=reference_templates,
                                frozen_interfaces=frozen_interfaces,
                                optional_tail_args=opt_tail_static,
                                seq_specs=pre_seq_specs,
                                dyn_seq_canon_names=pre_dyn_seq_canon,
                                pure_seq_canon_names=pre_pure_seq_canon,
                                seq_pad_caches=pre_seq_pad_caches,
                                key_sig=self._prepared_array_sig_metal(call_key),
                                dyn_scalar_sigs=tuple(self._prepared_array_sig_metal(sd) for sd in (sw_dev, oh_dev, temp_dev, ls_dev)),
                                fused_update_fn=(fused_update.update if fused_update is not None else None),
                                fused_chains=(fused_update.chains if fused_update is not None else ()),
                                fused_mask_refs=pre_fused_mask_refs,
                                opt_state_sig=pre_opt_state_sig,
                                static_embed_l2_checks=tuple(pre_se_l2_checks),
                                static_embed_runner_checks=pre_se_runner_checks,
                                loss_partial_checks=pre_loss_kw_checks,
                                output_specs=pre_output_specs,
                                grad_output_specs=pre_grad_output_specs,
                                scalar_cache=pre_scalar_slots,
                                strong_refs=tuple(pre_strong_refs_list),
                            )
                            prep_cache = self.__dict__.setdefault('_prepared_native_calls', OrderedDict())
                            self._prepared_cache_set_locked(prep_cache, prep_key, prep)
            except Exception:
                pass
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


_BASE_COMPILED_SEQUENCE_GRADIENTS = AlphaFoldDesignModel._compiled_sequence_gradients
_BASE_WIDEST_SHARD_THAT_FITS = AlphaFoldDesignModel._widest_shard_that_fits
_BASE_ALPHAFOLD_RUNNER = AlphaFoldDesignModel._alphafold_runner
MULTIMER_POOL: tuple[str, ...] = tuple(f'model_{i}_multimer_v3' for i in range(1, 6))
MONOMER_POOL: tuple[str, ...] = ('model_1_ptm', 'model_2_ptm')
