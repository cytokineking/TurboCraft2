# Portions Copyright (c) 2026 Martin Pacesa, University of Zurich, and the BindCraft2 contributors (see LICENSES/BindCraft2-SAL.txt).
# Modifications and additions Copyright (c) 2026 Ariax Bio, LLC (see LICENSE).
# SPDX-License-Identifier: LicenseRef-BindCraft2-SAL AND LicenseRef-AriaxBio-SAL-1.0
import hashlib
import importlib.metadata
import math
import os
import sys
from collections.abc import Mapping
import numpy as np
from bindcraft.protein import ATOM_INDEX, Protein
from bindcraft.settings import DESIGN_STAGE_NAMES

EXCLUDED_SETTING_NAMES = (
    'binder_name', 'campaign_name', 'project_folder', 'binder_chain', 'target_chain', 'hash_design_names',
    'binder_scaffold',
    'parameter_sweep',
    'save_', 'sparse_output', 'archive_trajectories', 'relax_',
    'filters', 'multitarget_cumulative_filter', 'multitarget_filter_models',
    'mpnn_', 'induced_fit_mpnn_', 'multitarget_tied_redesign', 'redesign_interface', 'sequence_candidates',
    'kept_sequences', 'enough_passing_sequences', 'number_of_final_designs', 'trajectory_only', 'validation_',
    '*autotune',
    'attention_backend', 'fast_kernels', 'subbatch_size', 'use_cueq', 'gpu_ids', 'auto_multi_gpu', 'design_workers',
    'workers_per_gpu', 'max_workers_per_gpu', 'worker_launch_stagger', 'max_trajectories', 'resume',
    'early_exit',
    'mol1', 'mol1_')
EXCLUDED_TARGET_SETTING_NAMES = ('target_path',)

def is_excluded_setting(name: str, excluded: tuple[str, ...]=EXCLUDED_SETTING_NAMES) -> bool:
    if name.startswith(('min_', 'max_')) and name.rsplit('_', 1)[-1] in DESIGN_STAGE_NAMES:
        return True
    return any(pattern[1:] in name if pattern.startswith('*') else name.startswith(pattern) if pattern.endswith('_') else name == pattern for pattern in excluded)

def hashed_target_requests(targets: list) -> list:
    return [{name: value for name, value in target.items() if name not in EXCLUDED_TARGET_SETTING_NAMES} if isinstance(target, dict) else target for target in targets]

def design_setting_values(settings: dict, excluded: tuple[str, ...]=EXCLUDED_SETTING_NAMES) -> dict:
    return {name: hashed_target_requests(value) if name == 'targets' and isinstance(value, list) else value for name, value in settings.items() if not is_excluded_setting(name, excluded)}

def canonical_text(value) -> str:
    if isinstance(value, bool):
        return 'b:1' if value else 'b:0'
    if isinstance(value, int):
        return f'i:{value}'
    if isinstance(value, float):
        return 'f:' + format(value, '.8g')
    if value is None:
        return 'n:'
    if isinstance(value, str):
        return f's:{value}'
    if isinstance(value, (list, tuple)):
        return '[' + ','.join(canonical_text(item) for item in value) + ']'
    if isinstance(value, dict):
        return '{' + ','.join(f'{name}={canonical_text(value[name])}' for name in sorted(value)) + '}'
    raise TypeError(f'a setting of type {type(value).__name__} cannot be hashed; write it as a number, string, list or dict')

def hash_values(values: dict, length: int=16) -> str:
    return hashlib.sha256(canonical_text(values).encode()).hexdigest()[:length]

def target_conformation_fingerprint(target: Protein, precision: int=1, length: int=16) -> str:
    resolved_alpha_carbons = np.asarray(target.atom_mask)[:, ATOM_INDEX['CA']]
    coordinates = np.asarray(target.atoms, dtype=np.float32)[:, ATOM_INDEX['CA']][resolved_alpha_carbons]
    if len(coordinates) < 2:
        return hashlib.sha256(np.asarray(target.sequence, dtype=np.float32).argmax(-1).astype(np.int16).tobytes()).hexdigest()[:length]
    distances = np.linalg.norm(coordinates[:, None] - coordinates[None, :], axis=-1)
    return hashlib.sha256(np.sort(np.round(distances[np.triu_indices(len(coordinates), k=1)], precision)).astype(np.float32).tobytes()).hexdigest()[:length]

RUNTIME_BC2_ENV_ALLOWLIST = frozenset({
    'BC2_FAST_KERNELS',
    'BC2_ALLOW_CUDA_CHUNKED_ATTENTION',
    'BC2_CUDA_MAX_UNCHUNKED_LEN',
    'BC2_TPU_FLASH_ATTN',
    'BC2_TPU_TRI_ATTN_IMPL',
    'BC2_TPU_TRI_ATTN_SMALL_THRESHOLD',
    'BC2_TPU_TRI_ATTN_BLOCK_SIZE',
    'BC2_TPU_TRI_ATTN_BCHUNK_BLOCK_B',
    'BC2_TPU_ROLE_POLICY',
    'BC2_TPU_REMAT_POLICY',
    'BC2_TPU_LN_IMPL',
    'BC2_TPU_LN_FAST_VARIANCE',
    'BC2_TPU_MAX_UNCHUNKED_LEN',
    'BC2_TPU_V5P_PREV_LN_BARRIER',
    'BC2_SUBBATCH_FLAT_THRESHOLD',
})


def _installed_pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return None


def _active_device_kind_if_loaded(expected_backend: str | None = None) -> str | None:
    if 'jax' not in sys.modules:
        return None
    try:
        jax_mod = sys.modules['jax']
        active = str(jax_mod.default_backend() or '').strip().lower()
        if expected_backend and expected_backend not in ('unknown', '') and active != expected_backend:
            return None
        devs = jax_mod.devices()
        if not devs:
            return None
        kind = getattr(devs[0], 'device_kind', None)
        return str(kind).strip() if kind else None
    except Exception:
        return None


def design_hash(settings: dict, drawn: dict | None=None, targets: dict[str, Protein] | None=None, length: int=16) -> tuple[str, dict]:
    basis = {**design_setting_values(settings), **(drawn or {}), **{f'conformation.{name}': target_conformation_fingerprint(target) for name, target in (targets or {}).items()}}
    return hash_values(basis, length=length), basis

def design_name(label: str, binder_length: int, identity: str, hashed: bool=True, trajectory_number: int=0) -> str:
    return f'{label}_l{int(binder_length)}_{identity if hashed else trajectory_number}'


OUTPUT_HASH_METRICS = (
    'i_pTM', 'pLDDT', 'pTM', 'i_pAE', 'i_pDAE',
    'Unbound_Binder_pLDDT', 'Interface_Residues', 'Binder_RMSD', 'Backbone_Clashes',
)


def runtime_fingerprint(
    settings: dict,
    *,
    backend: str | None = None,
    device_kind: str | None = None,
    jax_version: str | None = None,
    libtpu_version: str | None = None,
    env: Mapping[str, str] | None = None,
    extra: dict | None = None,
    length: int = 16,
) -> tuple[str, dict]:
    """Fingerprint numerical/runtime execution settings separately from input ``design_hash``.

    Preserves ``design_hash`` for paired A/B comparisons while preventing runs with
    different backends, accelerator kinds, JAX/libtpu versions, ``fast_kernels``,
    ``attention_backend``, ``use_remat``, or allowlisted ``BC2_*``/XLA flags from
    being mistaken for identical numerical configurations.
    """
    norm_backend = str(backend or 'unknown').strip().lower()
    mapping = os.environ if env is None else env
    bc2_env = {
        k: str(mapping[k])
        for k in sorted(RUNTIME_BC2_ENV_ALLOWLIST)
        if k in mapping and str(mapping[k]).strip() != ''
    }
    xla_env = {k: str(mapping.get(k, '') or '').strip() for k in ('LIBTPU_INIT_ARGS', 'XLA_FLAGS')}
    eff_device_kind = (
        str(device_kind).strip() if device_kind is not None and str(device_kind).strip()
        else (_active_device_kind_if_loaded(norm_backend) if env is None else None)
    )
    eff_jax_ver = jax_version if jax_version is not None else (_installed_pkg_version('jax') if env is None else None)
    eff_libtpu_ver = libtpu_version if libtpu_version is not None else (_installed_pkg_version('libtpu') if env is None else None)
    basis: dict = {
        'backend': norm_backend,
        'device_kind': eff_device_kind,
        'jax_version': eff_jax_ver,
        'libtpu_version': eff_libtpu_ver,
        'fast_kernels': bool(settings.get('fast_kernels', True)),
        'attention_backend': str(settings.get('attention_backend', 'auto') or 'auto').strip().lower(),
        'use_remat': bool(settings.get('use_remat', True)),
        'use_cueq': bool(settings.get('use_cueq', False)),
        'subbatch_size': settings.get('subbatch_size', 'auto'),
        'length_bucket_size': settings.get('length_bucket_size'),
        'early_exit': str(settings.get('early_exit', 'safe') or 'safe').strip().lower(),
        'env_bc2': bc2_env,
        'env_xla': xla_env,
    }
    if extra:
        basis.update(extra)
    return hash_values(basis, length=length), basis


def output_hash(
    sequence: str | None,
    metrics: Mapping | None = None,
    *,
    terminated: str = '',
    length: int = 16,
) -> str:
    """Hash realized ``Binder_Sequence`` and key scalar metrics to track output parity."""
    seq = str(sequence or '').strip()
    key_metrics: dict[str, str] = {}
    for metric_name in OUTPUT_HASH_METRICS:
        if not metrics or metric_name not in metrics:
            continue
        raw = metrics[metric_name]
        try:
            val = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(val):
            key_metrics[metric_name] = format(val, '.6g')
    if not seq and not key_metrics:
        return ''
    basis = {
        'sequence': seq,
        'terminated': str(terminated or ''),
        'metrics': key_metrics,
    }
    return hash_values(basis, length=length)
