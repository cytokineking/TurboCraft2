# Portions Copyright (c) 2026 Martin Pacesa, University of Zurich, and the BindCraft2 contributors (see LICENSES/BindCraft2-SAL.txt).
# Modifications and additions Copyright (c) 2026 Ariax Bio, LLC (see LICENSE).
# SPDX-License-Identifier: LicenseRef-BindCraft2-SAL AND LicenseRef-AriaxBio-SAL-1.1
import contextlib
import contextvars
import functools
import inspect
import biotite.structure as struc
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from scipy.spatial import cKDTree
from typing import Callable, NamedTuple, TYPE_CHECKING
from bindcraft.epitope_targeting import EPITOPE_CUTOFF, epitope_residues
from bindcraft.developability import mhc_panels
from bindcraft.loss import _masked_mean, align_binder_coordinates, aligned_binder_tm_score, bind_state_metric, binder_binding_mask, binder_copy_chains, binder_framework_mask, bound_and_unbound_binder_coordinates, chain_atom_coordinates, confident_binder_comparison, chain_pair_pae_loss, chain_residue_slices, complex_residue_weights, core_aligned_interface_rmsd, induced_fit_interface_masks, mhc_epitope_score, pairwise_atom_distances, pooled_protease_site_score, resolve_binder_role, resolve_prediction_state, resolve_target_chain, soft_maximum, terminus_target_direction_cosine
from bindcraft.protein import AMINO_ACIDS, ATOM_INDEX, BINDER_ALONE, Protein, ProteinStates, ResidueFlags, StructurePredictions, build_atom_array, cached_structure_chains, has_residue_flag, output_chain_letters, parse_scaffold_edits, real_residue_count, real_residue_mask, real_residue_weights, redesignable_residue_mask, structure_chain_names

if TYPE_CHECKING:
    from bindcraft.settings import BinderDesignSettings

SASA_PROBE_POINTS = 100
SURFACE_RELATIVE_SASA = 0.2
HYDROPHOBIC_AMINO_ACIDS = frozenset('ACVILMPFWY')
MAX_RESIDUE_SASA = {'A': 121.0, 'R': 265.0, 'N': 187.0, 'D': 187.0, 'C': 148.0, 'Q': 214.0, 'E': 214.0, 'G': 97.0, 'H': 216.0, 'I': 195.0, 'L': 191.0, 'K': 230.0, 'M': 203.0, 'F': 228.0, 'P': 154.0, 'S': 143.0, 'T': 163.0, 'W': 264.0, 'Y': 255.0, 'V': 165.0}

ANY_COMPLEX_STATE = '*'

class DesignFilter(NamedTuple):
    function: Callable[[ProteinStates, StructurePredictions], float | None]
    threshold: float | None
    higher: bool
    required_states: frozenset[str]
    mandatory: bool = True
    state_dependencies: frozenset[str] | None = None
REGISTERED_FILTER_METRICS: dict[str, Callable] = {}

def _state_names_from_value(value) -> set[str]:
    if isinstance(value, str):
        return {value} if value else set()
    if isinstance(value, (tuple, list, set, frozenset)):
        names: set[str] = set()
        for item in value:
            names.update(_state_names_from_value(item))
        return names
    return set()

def _filter_state_dependencies(function: Callable, bound_params: dict, required_states: frozenset[str]) -> frozenset[str] | None:
    """Resolve explicit state dependencies once at filter-binding time."""
    deps: set[str] = set(required_states)
    has_spec = bool(required_states)
    try:
        parameters = inspect.signature(function).parameters
    except (TypeError, ValueError):
        parameters = {}
    if 'prediction_state' in bound_params:
        pred_state = bound_params['prediction_state']
    elif 'prediction_state' in parameters:
        pred_state = parameters['prediction_state'].default
    else:
        pred_state = inspect.Parameter.empty
    if pred_state is not inspect.Parameter.empty and pred_state is not None:
        has_spec = True
        if pred_state == 'complex' and not required_states:
            deps.add(ANY_COMPLEX_STATE)
        else:
            deps.update(_state_names_from_value(pred_state))
    for state_param in ('reference_state', 'binder_shapes'):
        if state_param in bound_params:
            deps.update(_state_names_from_value(bound_params[state_param]))
            has_spec = True
        elif state_param in parameters:
            default_val = parameters[state_param].default
            if default_val is not inspect.Parameter.empty and default_val:
                deps.update(_state_names_from_value(default_val))
                has_spec = True
    return frozenset(deps) if has_spec else None

def filter_metric(name: str):
    def register(function: Callable) -> Callable:
        REGISTERED_FILTER_METRICS[name] = function
        return function
    return register

def build_filters(settings: dict, binder_chain: str='binder') -> dict[str, DesignFilter]:
    design_filters = {}
    for name, function in REGISTERED_FILTER_METRICS.items():
        entry = settings.get(name)
        if not entry or entry.get('threshold') is None:
            continue
        params = resolve_binder_role(function, entry.get('params', {}), binder_chain)
        bound_metric, required_states = bind_state_metric(function, {**entry, 'params': params})
        bound_params = {**params, **({'prediction_state': entry['prediction_state']} if 'prediction_state' in entry else {})}
        state_deps = _filter_state_dependencies(function, bound_params, required_states)
        design_filters[name] = DesignFilter(function=bound_metric, threshold=float(entry['threshold']), higher=entry.get('higher', True), required_states=required_states, mandatory=entry.get('mandatory', True) is not False, state_dependencies=state_deps)
    return design_filters

def reads_unbound_binder(name: str, design_filter: DesignFilter) -> bool:
    metric_fn = REGISTERED_FILTER_METRICS.get(name)
    reference_state = inspect.signature(metric_fn).parameters.get('reference_state') if metric_fn is not None else None
    deps = getattr(design_filter, 'state_dependencies', None) or ()
    return BINDER_ALONE in design_filter.required_states or BINDER_ALONE in deps or (reference_state is not None and reference_state.default == BINDER_ALONE)

def validates_unbound_binder(design_filters: dict[str, DesignFilter]) -> bool:
    return any(reads_unbound_binder(name, design_filter) for name, design_filter in design_filters.items())

_FILTER_PASS_CACHE: contextvars.ContextVar[dict | None] = contextvars.ContextVar('tc2_filter_pass_cache', default=None)

@contextlib.contextmanager
def _filter_pass_cache():
    from bindcraft.af import accel
    if not accel.fast_kernels_enabled():
        yield None
        return
    existing = _FILTER_PASS_CACHE.get()
    if existing is not None:
        yield existing
        return
    cache: dict = {}
    token = _FILTER_PASS_CACHE.set(cache)
    try:
        yield cache
    finally:
        _FILTER_PASS_CACHE.reset(token)

def _complex_cache_identity(protein_complex: dict[str, Protein]) -> tuple[tuple[str, int], ...]:
    return tuple((name, id(protein_complex[name])) for name in sorted(protein_complex))

def _freeze_cached_value(value):
    if isinstance(value, np.ndarray):
        value.setflags(write=False)
    return value

def _cache_store(cache: dict, cache_key, protein_complex: dict[str, Protein], value) -> None:
    # Retain strong references to keyed Protein objects so Python cannot recycle id()s during the pass.
    cache[cache_key] = (_freeze_cached_value(value), tuple(protein_complex.values()))

def evaluate_design_filters(filters: dict[str, DesignFilter], protein_states: ProteinStates, predictions: StructurePredictions) -> tuple[bool | list[str], dict[str, float]]:
    metrics: dict[str, float] = {}
    failed_filters = []
    with _filter_pass_cache():
        for name, design_filter in filters.items():
            value = design_filter.function(protein_states, predictions) if design_filter.required_states <= set(protein_states) & set(predictions) else None
            if value is None:
                if design_filter.mandatory:
                    failed_filters.append(f'{name} (not measured)')
                continue
            metrics[name] = float(value)
            if design_filter.threshold is None:
                continue
            passed = metrics[name] >= design_filter.threshold if design_filter.higher else metrics[name] <= design_filter.threshold
            if not passed:
                failed_filters.append(name)
    return True if not failed_filters else failed_filters, metrics

def passes_design_filters(filters: dict[str, DesignFilter], protein_states: ProteinStates, predictions: StructurePredictions) -> bool | list[str]:
    return evaluate_design_filters(filters, protein_states, predictions)[0]

@filter_metric('Unbound_Binder_pLDDT')
def plddt_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='binder_alone', chain: str | None=None) -> float | None:
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    confidence = predictions[prediction_state].metrics['plddt']
    if chain is None:
        return float(jnp.mean(confidence))
    protein_complex = protein_states[prediction_state]
    chain = resolve_target_chain(protein_complex, chain, prediction_state)
    if chain not in protein_complex:
        return None
    return float(_masked_mean(confidence[chain_residue_slices(protein_complex)[chain]], real_residue_mask(protein_complex[chain].flags)))

filter_metric('Target_pLDDT')(functools.partial(plddt_metric, prediction_state='complex', chain='target'))

@filter_metric('pTM')
def ptm_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex') -> float:
    return float(predictions[resolve_prediction_state(predictions, prediction_state)].metrics['ptm'])

@filter_metric('i_pTM')
@filter_metric('i_pTM_detarget')
def iptm_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex') -> float:
    return float(predictions[resolve_prediction_state(predictions, prediction_state)].metrics['iptm'])

def _cached_host_array(cache: dict | None, key, owner, arr):
    if cache is not None and key in cache:
        return cache[key][0]
    out = np.asarray(arr)
    if cache is not None:
        cache[key] = (_freeze_cached_value(out), owner)
    return out


def _cached_atom_array_nobonds(protein_complex: dict[str, Protein]):
    cache = _FILTER_PASS_CACHE.get()
    cache_key = ('atom_array_nobonds', _complex_cache_identity(protein_complex)) if cache is not None else None
    if cache is not None and cache_key in cache:
        return cache[cache_key][0]
    atom_array = build_atom_array(protein_complex, include_bonds=False)
    if cache is not None:
        _cache_store(cache, cache_key, protein_complex, atom_array)
    return atom_array


def _numpy_kabsch_align(coordinates: np.ndarray, reference_coordinates: np.ndarray, weights: np.ndarray) -> np.ndarray:
    coords = np.asarray(coordinates, dtype=np.float64)
    ref = np.asarray(reference_coordinates, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    w_sum = float(w.sum())
    denom = w_sum + 1e-08
    center = (coords * w[:, None]).sum(axis=0) / denom
    ref_center = (ref * w[:, None]).sum(axis=0) / denom
    if w_sum > 0.0:
        cov = ((coords - center) * w[:, None]).T @ (ref - ref_center)
    else:
        cov = np.eye(3, dtype=np.float64)
    u, _s, vt = np.linalg.svd(cov)
    det = np.sign(np.linalg.det(vt.T @ u.T))
    rot = (vt.T * np.array([1.0, 1.0, det], dtype=np.float64)) @ u.T
    return (coords - center) @ rot.T + ref_center


@filter_metric('i_pAE')
@filter_metric('i_pAE_detarget')
def ipae_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder', target: str='target') -> float:
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    protein_complex = protein_states[prediction_state]
    resolved_target = resolve_target_chain(predictions[prediction_state].protein_complex, target, prediction_state)
    pae = predictions[prediction_state].metrics['pae']
    if _use_fast_kdtree(pae):
        cache = _FILTER_PASS_CACHE.get()
        pae_np = _cached_host_array(cache, ('pae_np', id(pae)), pae, pae)
        chain_slices = chain_residue_slices(protein_complex)
        b_slice = chain_slices[binder]
        t_slice = chain_slices[resolved_target]
        sub_pae = np.asarray(pae_np[b_slice, t_slice], dtype=np.float32) / np.float32(31.0)
        b_w = np.asarray(real_residue_weights(protein_complex[binder].flags), dtype=np.float32)
        t_w = np.asarray(real_residue_weights(protein_complex[resolved_target].flags), dtype=np.float32)
        w = b_w[:, None] * t_w[None, :]
        return float(np.sum(np.where(w > 0.0, sub_pae * w, 0.0)) / (np.sum(w) + np.float32(1e-08)))
    return float(chain_pair_pae_loss(protein_states, predictions, prediction_state, (binder,), (resolved_target,)))

_KDTREE_BOUNDARY_CHUNK = 64


@jax.jit
def _jax_pair_within_cutoff(a: Array, b: Array, cutoff: Array, eps: Array) -> Array:
    return jnp.diag(pairwise_atom_distances(a, b, eps=eps)) <= cutoff


def _kdtree_exact_pairs(coords_a: np.ndarray, coords_b: np.ndarray, cutoff: float, eps: float=0.0001) -> tuple[np.ndarray, np.ndarray]:
    """Return exact (row, col) pairs matching dense JAX pairwise_atom_distances(...) <= cutoff."""
    if len(coords_a) == 0 or len(coords_b) == 0 or cutoff < 0.0:
        empty = np.empty((0,), dtype=np.intp)
        return empty, empty
    # sqrt(d^2 + eps) <= cutoff implies d <= cutoff when eps >= 0; pad search radius multiplicatively & additively for float32/64 rounding.
    search_radius = float(cutoff) * (1.0 + 1e-5) + 1e-3
    pairs = cKDTree(coords_a).sparse_distance_matrix(cKDTree(coords_b), max_distance=search_radius, output_type='ndarray')
    if len(pairs) == 0:
        empty = np.empty((0,), dtype=np.intp)
        return empty, empty
    rows = np.asarray(pairs['i'], dtype=np.intp)
    cols = np.asarray(pairs['j'], dtype=np.intp)
    a_f32 = coords_a[rows].astype(np.float32, copy=False)
    b_f32 = coords_b[cols].astype(np.float32, copy=False)
    diff = a_f32 - b_f32
    dist = np.sqrt(np.sum(diff * diff, axis=-1) + np.float32(eps))
    cutoff_f32 = np.float32(cutoff)
    hits = dist <= cutoff_f32
    # Evaluate threshold-adjacent pairs with the exact active-backend JAX FP32 predicate
    # (fixed padded chunk avoids dynamic-shape recompilation while guaranteeing identical FMA/rounding).
    band = np.float32(max(1e-3, float(cutoff) * 1e-4))
    boundary = np.flatnonzero(np.abs(dist - cutoff_f32) < band)
    if len(boundary):
        c_arr = jnp.asarray(cutoff, dtype=jnp.float32)
        e_arr = jnp.asarray(eps, dtype=jnp.float32)
        for start in range(0, len(boundary), _KDTREE_BOUNDARY_CHUNK):
            sl = boundary[start:start + _KDTREE_BOUNDARY_CHUNK]
            n = len(sl)
            a_buf = np.zeros((_KDTREE_BOUNDARY_CHUNK, 3), dtype=np.float32)
            b_buf = np.zeros((_KDTREE_BOUNDARY_CHUNK, 3), dtype=np.float32)
            a_buf[:n] = a_f32[sl]
            b_buf[:n] = b_f32[sl]
            res = np.asarray(_jax_pair_within_cutoff(jnp.asarray(a_buf), jnp.asarray(b_buf), c_arr, e_arr), dtype=bool)
            hits[sl] = res[:n]
    return rows[hits], cols[hits]


def _is_strong_fp64_scalar(value) -> bool:
    if not bool(getattr(jax.config, 'jax_enable_x64', False)):
        return False
    return getattr(value, 'dtype', None) == np.float64 and not getattr(value, 'weak_type', False)


def _in_jax_trace() -> bool:
    try:
        from jax._src import core as _jax_core
        return not _jax_core.trace_ctx.is_top_level()
    except Exception:
        return False

def _use_fast_kdtree(*values) -> bool:
    from bindcraft.af import accel
    if not accel.fast_kernels_enabled():
        return False
    if _in_jax_trace():
        return False
    return not any(isinstance(v, jax.core.Tracer) for v in values)


def binder_target_contact_masks(binder: Protein, target: Protein, cutoff: float=4.0) -> tuple[jnp.ndarray, jnp.ndarray]:
    if not _use_fast_kdtree(binder.atoms, binder.atom_mask, target.atoms, target.atom_mask, cutoff) or _is_strong_fp64_scalar(cutoff) or not np.isfinite(float(cutoff)):
        binder_atom_positions, binder_atom_mask = binder.atoms.reshape(-1, 3), binder.atom_mask.reshape(-1)
        target_atom_positions, target_atom_mask = target.atoms.reshape(-1, 3), target.atom_mask.reshape(-1)
        contact = (pairwise_atom_distances(binder_atom_positions, target_atom_positions) <= cutoff) & binder_atom_mask[:, None] & target_atom_mask[None, :]
        return contact.any(-1).reshape(len(binder), -1).any(-1), contact.any(0).reshape(len(target), -1).any(-1)
    b_atoms = np.asarray(binder.atoms, dtype=np.float32)
    b_mask = np.asarray(binder.atom_mask, dtype=bool)
    t_atoms = np.asarray(target.atoms, dtype=np.float32)
    t_mask = np.asarray(target.atom_mask, dtype=bool)
    n_b, b_per_res = b_atoms.shape[0], b_atoms.shape[1]
    n_t, t_per_res = t_atoms.shape[0], t_atoms.shape[1]
    b_flat = b_atoms.reshape(-1, 3)
    t_flat = t_atoms.reshape(-1, 3)
    b_valid = b_mask.reshape(-1) & np.all(np.isfinite(b_flat), axis=-1)
    t_valid = t_mask.reshape(-1) & np.all(np.isfinite(t_flat), axis=-1)
    b_contact = np.zeros(n_b, dtype=bool)
    t_contact = np.zeros(n_t, dtype=bool)
    if b_valid.any() and t_valid.any():
        b_res = np.repeat(np.arange(n_b, dtype=np.intp), b_per_res)[b_valid]
        t_res = np.repeat(np.arange(n_t, dtype=np.intp), t_per_res)[t_valid]
        rows, cols = _kdtree_exact_pairs(b_flat[b_valid], t_flat[t_valid], float(cutoff))
        if len(rows):
            b_contact[b_res[rows]] = True
            t_contact[t_res[cols]] = True
    return jnp.asarray(b_contact), jnp.asarray(t_contact)

def binder_assembly_contact_masks(protein_complex: dict[str, Protein], binder: str, target: str, cutoff: float=4.0) -> tuple[jnp.ndarray, jnp.ndarray]:
    cache = _FILTER_PASS_CACHE.get()
    if cache is not None and not isinstance(cutoff, jax.core.Tracer):
        cutoff_key = (str(getattr(cutoff, 'dtype', None)), _is_strong_fp64_scalar(cutoff), float(cutoff))
        cache_key = ('contacts', _complex_cache_identity(protein_complex), binder, target, cutoff_key)
        if cache_key in cache:
            return cache[cache_key][0]
    else:
        cache_key = None
    contact_masks = [binder_target_contact_masks(protein_complex[name], protein_complex[target], cutoff) for name in binder_copy_chains(protein_complex, binder)]
    result = (jnp.concatenate([binder_mask for binder_mask, _ in contact_masks]), jnp.stack([target_mask for _, target_mask in contact_masks]).any(0))
    if cache is not None and cache_key is not None:
        _cache_store(cache, cache_key, protein_complex, result)
    return result

@filter_metric('Interface_Residues')
@filter_metric('Interface_Residues_detarget')
def interface_residues_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder', target: str='target', cutoff: float=4.0) -> float:
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    protein_complex = predictions[prediction_state].protein_complex
    return float(binder_assembly_contact_masks(protein_complex, binder, resolve_target_chain(protein_complex, target, prediction_state), cutoff)[0].sum())

def tm_score_distance_scale(partner_count: jnp.ndarray) -> jnp.ndarray:
    return jnp.maximum(1.24 * (jnp.maximum(partner_count, 19.0) - 15.0) ** (1 / 3) - 1.8, 1.0)

@jax.jit
def anchored_interface_tm_scores(pae: jnp.ndarray, contact: jnp.ndarray) -> jnp.ndarray:
    partner_counts = contact.sum(-1).astype(jnp.float32)
    tm_scores = 1.0 / (1.0 + (pae / tm_score_distance_scale(partner_counts)[:, None]) ** 2)
    return jnp.where(contact, tm_scores, 0.0).sum(-1) / jnp.maximum(partner_counts, 1.0)

@jax.jit
def _interface_contact_matrix(binder_atoms: jnp.ndarray, binder_atom_mask: jnp.ndarray, target_atoms: jnp.ndarray, target_atom_mask: jnp.ndarray, cutoff: float) -> jnp.ndarray:
    ca = ATOM_INDEX['CA']
    binder_coords, binder_resolved = binder_atoms[:, ca].astype(jnp.float32), binder_atom_mask[:, ca].astype(jnp.float32)
    target_coords, target_resolved = target_atoms[:, ca].astype(jnp.float32), target_atom_mask[:, ca].astype(jnp.float32)
    return (pairwise_atom_distances(binder_coords, target_coords) <= cutoff) & (binder_resolved[:, None] * target_resolved[None, :] > 0)

@jax.jit
def _interface_pdae_summary(binder_atoms: jnp.ndarray, binder_atom_mask: jnp.ndarray, target_atoms: jnp.ndarray, target_atom_mask: jnp.ndarray, interface_pae: jnp.ndarray, cutoff: float) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    contact = _interface_contact_matrix(binder_atoms, binder_atom_mask, target_atoms, target_atom_mask, cutoff)
    binder_scores = anchored_interface_tm_scores(interface_pae, contact)
    target_scores = anchored_interface_tm_scores(interface_pae.T, contact.T)
    binder_track = jnp.where(contact.any(-1), binder_scores, jnp.nan)
    target_track = jnp.where(contact.any(0), target_scores, jnp.nan)
    max_score = jnp.maximum(binder_scores.max(), target_scores.max())
    summary = jnp.stack([contact.any().astype(max_score.dtype), max_score])
    return summary, binder_track, target_track

def _use_numpy_interface_pdae(*values) -> bool:
    if _in_jax_trace():
        return False
    if any(isinstance(v, jax.core.Tracer) for v in values):
        return False
    return True

def _device_get_many(*values) -> tuple:
    device_leaves: list = []
    device_pos: dict[int, int] = {}
    for value in values:
        if not isinstance(value, (np.ndarray, np.generic, int, float, bool)):
            obj_id = id(value)
            if obj_id not in device_pos:
                device_pos[obj_id] = len(device_leaves)
                device_leaves.append(value)
    host_leaves = jax.device_get(device_leaves) if device_leaves else []
    return tuple(host_leaves[device_pos[id(value)]] if id(value) in device_pos else value for value in values)

def _interface_contact_matrix_numpy_host(b_atoms_h, b_mask_h, t_atoms_h, t_mask_h, cutoff_f32: np.float32, eps: float = 0.0001) -> np.ndarray:
    ca = ATOM_INDEX['CA']
    b_coords = np.asarray(b_atoms_h, dtype=np.float32)[:, ca]
    b_resolved = np.asarray(b_mask_h, dtype=np.float32)[:, ca]
    t_coords = np.asarray(t_atoms_h, dtype=np.float32)[:, ca]
    t_resolved = np.asarray(t_mask_h, dtype=np.float32)[:, ca]
    dx = b_coords[:, 0:1] - t_coords[None, :, 0]
    dy = b_coords[:, 1:2] - t_coords[None, :, 1]
    dz = b_coords[:, 2:3] - t_coords[None, :, 2]
    # Exact left-to-right float32 sum order matching pairwise_atom_distances without 3D (B, T, 3) allocation.
    dist = np.sqrt((dx * dx + dy * dy) + dz * dz + np.float32(eps))
    return (dist <= cutoff_f32) & ((b_resolved[:, None] * t_resolved[None, :]) > np.float32(0.0))

def _interface_contact_matrix_numpy(binder_atoms, binder_atom_mask, target_atoms, target_atom_mask, cutoff: float, eps: float = 0.0001) -> np.ndarray:
    b_atoms_h, b_mask_h, t_atoms_h, t_mask_h, cutoff_h = _device_get_many(
        binder_atoms, binder_atom_mask, target_atoms, target_atom_mask, cutoff
    )
    return _interface_contact_matrix_numpy_host(b_atoms_h, b_mask_h, t_atoms_h, t_mask_h, np.float32(cutoff_h), eps)

def _anchored_interface_tm_scores_numpy(pae: np.ndarray, contact: np.ndarray) -> np.ndarray:
    partner_counts = contact.sum(axis=-1).astype(np.float32)
    scale = np.maximum(
        np.float32(1.24) * np.power(
            np.maximum(partner_counts, np.float32(19.0)) - np.float32(15.0),
            np.float32(1.0 / 3.0),
        ) - np.float32(1.8),
        np.float32(1.0),
    ).astype(np.float32)
    pae_f32 = np.asarray(pae, dtype=np.float32)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        tm_scores = np.float32(1.0) / (np.float32(1.0) + np.square(pae_f32 / scale[:, None]))
    weighted = np.where(contact, tm_scores, np.float32(0.0)).sum(axis=-1, dtype=np.float32)
    return (weighted / np.maximum(partner_counts, np.float32(1.0))).astype(np.float32)

def _interface_pdae_summary_numpy_host(b_atoms_h, b_mask_h, t_atoms_h, t_mask_h, pae_np: np.ndarray, cutoff_f32: np.float32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    contact = _interface_contact_matrix_numpy_host(b_atoms_h, b_mask_h, t_atoms_h, t_mask_h, cutoff_f32)
    binder_scores = _anchored_interface_tm_scores_numpy(pae_np, contact)
    target_scores = _anchored_interface_tm_scores_numpy(pae_np.T, contact.T)
    nan_f32 = np.float32(np.nan)
    binder_track = np.where(contact.any(axis=-1), binder_scores, nan_f32)
    target_track = np.where(contact.any(axis=0), target_scores, nan_f32)
    max_score = np.maximum(binder_scores.max(), target_scores.max()).astype(np.float32)
    summary = np.stack([np.asarray(contact.any(), dtype=np.float32), max_score])
    return summary, binder_track, target_track

def _interface_pdae_summary_numpy(binder_atoms, binder_atom_mask, target_atoms, target_atom_mask, interface_pae, cutoff: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    b_atoms_h, b_mask_h, t_atoms_h, t_mask_h, pae_h, cutoff_h = _device_get_many(
        binder_atoms, binder_atom_mask, target_atoms, target_atom_mask, interface_pae, cutoff
    )
    return _interface_pdae_summary_numpy_host(b_atoms_h, b_mask_h, t_atoms_h, t_mask_h, np.asarray(pae_h, dtype=np.float32), np.float32(cutoff_h))

@functools.partial(jax.jit, static_argnums=(6, 7, 8, 9))
def _interface_pdae_summary_sliced(binder_atoms: jnp.ndarray, binder_atom_mask: jnp.ndarray, target_atoms: jnp.ndarray, target_atom_mask: jnp.ndarray, full_pae: jnp.ndarray, cutoff: float, b_start: int, b_stop: int, t_start: int, t_stop: int) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    return _interface_pdae_summary(binder_atoms, binder_atom_mask, target_atoms, target_atom_mask, full_pae[b_start:b_stop, t_start:t_stop], cutoff)

def _compute_interface_pdae(predictions: StructurePredictions, prediction_state: str, binder: str, target: str, cutoff: float) -> tuple[tuple[str, ...], str, jnp.ndarray | np.ndarray, jnp.ndarray | np.ndarray, jnp.ndarray | np.ndarray] | None:
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    metrics = predictions[prediction_state].metrics
    if 'pae' not in metrics:
        return None
    protein_complex = predictions[prediction_state].protein_complex
    target = resolve_target_chain(protein_complex, target, prediction_state)
    binder_chains = tuple(binder_copy_chains(protein_complex, binder))
    target_protein = protein_complex[target]
    if not binder_chains or len(target_protein) == 0 or sum(len(protein_complex[name]) for name in binder_chains) == 0:
        return None
    chain_slices = chain_residue_slices(protein_complex)
    full_pae = metrics['pae']
    raw_inputs = [target_protein.atoms, target_protein.atom_mask, full_pae, cutoff]
    for name in binder_chains:
        raw_inputs.append(protein_complex[name].atoms)
        raw_inputs.append(protein_complex[name].atom_mask)
    if _use_numpy_interface_pdae(*raw_inputs) and not _is_strong_fp64_scalar(cutoff):
        host_vals = _device_get_many(*raw_inputs)
        t_atoms_h, t_mask_h, full_pae_h, cutoff_h = host_vals[:4]
        cutoff_val = float(np.asarray(cutoff_h))
        if np.isfinite(cutoff_val):
            b_hosts = host_vals[4:]
            full_pae_np = np.asarray(full_pae_h, dtype=np.float32)
            cutoff_f32 = np.float32(cutoff_val)
            if len(binder_chains) == 1:
                b_slice, t_slice = chain_slices[binder_chains[0]], chain_slices[target]
                summary, binder_track, target_track = _interface_pdae_summary_numpy_host(
                    b_hosts[0], b_hosts[1], t_atoms_h, t_mask_h,
                    full_pae_np[b_slice.start:b_slice.stop, t_slice.start:t_slice.stop], cutoff_f32,
                )
            else:
                binder_atoms = np.concatenate([np.asarray(b_hosts[2 * i]) for i in range(len(binder_chains))], axis=0)
                binder_atom_mask = np.concatenate([np.asarray(b_hosts[2 * i + 1]) for i in range(len(binder_chains))], axis=0)
                interface_pae = np.concatenate([full_pae_np[chain_slices[name], chain_slices[target]] for name in binder_chains], axis=0)
                summary, binder_track, target_track = _interface_pdae_summary_numpy_host(
                    binder_atoms, binder_atom_mask, t_atoms_h, t_mask_h,
                    interface_pae, cutoff_f32,
                )
            return binder_chains, target, summary, binder_track, target_track
    if len(binder_chains) == 1:
        binder_protein = protein_complex[binder_chains[0]]
        b_slice, t_slice = chain_slices[binder_chains[0]], chain_slices[target]
        summary, binder_track, target_track = _interface_pdae_summary_sliced(
            binder_protein.atoms, binder_protein.atom_mask,
            target_protein.atoms, target_protein.atom_mask,
            full_pae, cutoff, b_slice.start, b_slice.stop, t_slice.start, t_slice.stop,
        )
    else:
        binder_atoms = jnp.concatenate([protein_complex[name].atoms for name in binder_chains], axis=0)
        binder_atom_mask = jnp.concatenate([protein_complex[name].atom_mask for name in binder_chains], axis=0)
        interface_pae = jnp.concatenate([full_pae[chain_slices[name], chain_slices[target]] for name in binder_chains], axis=0)
        summary, binder_track, target_track = _interface_pdae_summary(
            binder_atoms, binder_atom_mask,
            target_protein.atoms, target_protein.atom_mask,
            interface_pae, cutoff,
        )
    return binder_chains, target, summary, binder_track, target_track

def interface_pae_directions(predictions: StructurePredictions, prediction_state: str, binder: str, target: str, cutoff: float) -> tuple[tuple[jnp.ndarray | np.ndarray, jnp.ndarray | np.ndarray], ...] | None:
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    if 'pae' not in predictions[prediction_state].metrics:
        return None
    protein_complex = predictions[prediction_state].protein_complex
    target = resolve_target_chain(protein_complex, target, prediction_state)
    binder_chains = binder_copy_chains(protein_complex, binder)
    target_protein = protein_complex[target]
    full_pae = predictions[prediction_state].metrics['pae']
    raw_inputs = [target_protein.atoms, target_protein.atom_mask, full_pae, cutoff]
    for name in binder_chains:
        raw_inputs.append(protein_complex[name].atoms)
        raw_inputs.append(protein_complex[name].atom_mask)
    if _use_numpy_interface_pdae(*raw_inputs) and not _is_strong_fp64_scalar(cutoff):
        host_vals = _device_get_many(*raw_inputs)
        t_atoms_h, t_mask_h, full_pae_h, cutoff_h = host_vals[:4]
        if np.isfinite(float(np.asarray(cutoff_h))):
            b_hosts = host_vals[4:]
            if len(binder_chains) == 1:
                binder_atoms, binder_atom_mask = b_hosts[0], b_hosts[1]
            else:
                binder_atoms = np.concatenate([np.asarray(b_hosts[2 * i]) for i in range(len(binder_chains))], axis=0)
                binder_atom_mask = np.concatenate([np.asarray(b_hosts[2 * i + 1]) for i in range(len(binder_chains))], axis=0)
            contact = _interface_contact_matrix_numpy(binder_atoms, binder_atom_mask, t_atoms_h, t_mask_h, cutoff_h)
            if not bool(contact.any()):
                return None
            chain_slices = chain_residue_slices(protein_complex)
            full_pae_np = np.asarray(full_pae_h)
            interface_pae = full_pae_np[chain_slices[binder_chains[0]], chain_slices[target]] if len(binder_chains) == 1 else np.concatenate([full_pae_np[chain_slices[name], chain_slices[target]] for name in binder_chains], axis=0)
            return ((interface_pae, contact), (interface_pae.T, contact.T))
    if len(binder_chains) == 1:
        binder_protein = protein_complex[binder_chains[0]]
        binder_atoms, binder_atom_mask = binder_protein.atoms, binder_protein.atom_mask
    else:
        binder_atoms = jnp.concatenate([protein_complex[name].atoms for name in binder_chains], axis=0)
        binder_atom_mask = jnp.concatenate([protein_complex[name].atom_mask for name in binder_chains], axis=0)
    contact = _interface_contact_matrix(binder_atoms, binder_atom_mask, target_protein.atoms, target_protein.atom_mask, cutoff)
    if not bool(contact.any()):
        return None
    chain_slices = chain_residue_slices(protein_complex)
    interface_pae = full_pae[chain_slices[binder_chains[0]], chain_slices[target]] if len(binder_chains) == 1 else jnp.concatenate([full_pae[chain_slices[name], chain_slices[target]] for name in binder_chains], axis=0)
    return ((interface_pae, contact), (interface_pae.T, contact.T))

def residue_confidence_tracks(predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder', target: str='target', cutoff: float=8.0) -> dict[str, np.ndarray]:
    state = resolve_prediction_state(predictions, prediction_state)
    metrics = predictions[state].metrics
    tracks = {}
    if 'plddt' in metrics:
        tracks['pLDDT'] = np.asarray(metrics['plddt'], dtype=np.float32) * 100.0
    if 'pae' in metrics:
        tracks['PAE_mean'] = np.asarray(metrics['pae'], dtype=np.float32).mean(-1)
    protein_complex = predictions[state].protein_complex
    computed = _compute_interface_pdae(predictions, prediction_state, binder, target, cutoff) if binder in protein_complex and len(protein_complex) > 1 else None
    if computed is not None:
        binder_chains, target_chain, summary, binder_track, target_track = computed
        if float(np.asarray(summary)[0]) > 0.0:
            chain_slices = chain_residue_slices(protein_complex)
            interface = np.full(sum(len(protein) for protein in protein_complex.values()), np.nan, dtype=np.float32)
            for chains, scored in zip((binder_chains, (target_chain,)), (np.asarray(binder_track, dtype=np.float32), np.asarray(target_track, dtype=np.float32))):
                written = 0
                for chain in chains:
                    interface[chain_slices[chain]] = scored[written:written + len(protein_complex[chain])]
                    written += len(protein_complex[chain])
            tracks['i_pDAE'] = interface
    return tracks

@filter_metric('i_pDAE')
def interface_pdae_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder', target: str='target', cutoff: float=8.0) -> float | None:
    computed = _compute_interface_pdae(predictions, prediction_state, binder, target, cutoff)
    if computed is None:
        return None
    has_contact, max_score = np.asarray(computed[2]).tolist()
    return float(max_score) if has_contact > 0.0 else None

INTERFACE_PDAE_METRICS = {'i_pDAE': interface_pdae_metric}

AF2_CONFIDENCE_METRICS = frozenset({'pLDDT', 'pTM', 'i_pTM', 'Unbound_Binder_pLDDT', 'Target_pLDDT'})

def confidence_stage_filters(stage_filters: dict[str, DesignFilter]) -> dict[str, DesignFilter]:
    return {name: design_filter for name, design_filter in stage_filters.items() if name.partition('.')[0] in AF2_CONFIDENCE_METRICS}

def chain_atom_clash_count(predictions: StructurePredictions, prediction_state: str, cutoff: float, atom_indices: jnp.ndarray) -> float:
    protein_complex = predictions[prediction_state].protein_complex
    chain_names = tuple(sorted(protein_complex))
    if len(chain_names) < 2:
        return 0.0
    tracer_inputs = [cutoff, atom_indices]
    for name in chain_names:
        tracer_inputs.append(protein_complex[name].atoms)
        tracer_inputs.append(protein_complex[name].atom_mask)
    if not _use_fast_kdtree(*tracer_inputs) or _is_strong_fp64_scalar(cutoff) or not np.isfinite(float(cutoff)):
        atom_coordinates = jnp.concatenate([protein_complex[name].atoms[:, atom_indices].reshape(-1, 3) for name in chain_names])
        resolved_atom_mask = jnp.concatenate([protein_complex[name].atom_mask[:, atom_indices].reshape(-1) for name in chain_names]).astype(bool)
        chain_indices = jnp.concatenate([jnp.full((len(protein_complex[name]) * len(atom_indices),), chain_index, dtype=jnp.int32) for chain_index, name in enumerate(chain_names)])
        atom_distances = pairwise_atom_distances(atom_coordinates, atom_coordinates)
        different_chains = chain_indices[:, None] != chain_indices[None, :]
        resolved_atom_pairs = resolved_atom_mask[:, None] & resolved_atom_mask[None, :]
        unique_atom_pairs = jnp.triu(jnp.ones(atom_distances.shape, dtype=bool), k=1)
        return float(((atom_distances <= cutoff) & resolved_atom_pairs & different_chains & unique_atom_pairs).sum())
    idx = np.asarray(atom_indices, dtype=np.intp)
    chain_coords: list[np.ndarray] = []
    for name in chain_names:
        coords = np.asarray(protein_complex[name].atoms, dtype=np.float32)[:, idx].reshape(-1, 3)
        mask = np.asarray(protein_complex[name].atom_mask, dtype=bool)[:, idx].reshape(-1)
        valid = mask & np.all(np.isfinite(coords), axis=-1)
        chain_coords.append(coords[valid])
    clashes = 0
    for i in range(len(chain_coords)):
        if len(chain_coords[i]) == 0:
            continue
        for j in range(i + 1, len(chain_coords)):
            if len(chain_coords[j]) == 0:
                continue
            rows, _ = _kdtree_exact_pairs(chain_coords[i], chain_coords[j], float(cutoff))
            clashes += len(rows)
    return float(clashes)

@filter_metric('Backbone_Clashes')
def backbone_clashes_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', cutoff: float=2.5) -> float:
    return chain_atom_clash_count(predictions, resolve_prediction_state(predictions, prediction_state), cutoff, jnp.array([ATOM_INDEX['CA']]))

@filter_metric('All_Atom_Clashes')
def all_atom_clashes_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', cutoff: float=2.5) -> float:
    return chain_atom_clash_count(predictions, resolve_prediction_state(predictions, prediction_state), cutoff, jnp.arange(len(ATOM_INDEX)))

@filter_metric('Off_Paratope_Contact_Fraction')
def off_paratope_contact_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder', target: str='target', cutoff: float=4.0) -> float:
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    protein_complex = predictions[prediction_state].protein_complex
    target = resolve_target_chain(protein_complex, target, prediction_state)
    interface_residue_mask, _ = binder_assembly_contact_masks(protein_complex, binder, target, cutoff)
    contact_residue_count = float(interface_residue_mask.sum())
    if contact_residue_count == 0:
        return 0.0
    allowed_contact_residues = jnp.concatenate([has_residue_flag(protein_states[prediction_state][name].flags, ResidueFlags.CONTACT) for name in binder_copy_chains(protein_states[prediction_state], binder)])
    return float((interface_residue_mask & ~allowed_contact_residues).sum()) / contact_residue_count

@filter_metric('Hotspot_Contact_Fraction')
def hotspot_contact_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder', target: str='target', cutoff: float=4.0) -> float | None:
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    target = resolve_target_chain(predictions[prediction_state].protein_complex, target, prediction_state)
    hotspot_residues = has_residue_flag(protein_states[prediction_state][target].flags, ResidueFlags.HOTSPOT)
    if not bool(hotspot_residues.any()):
        return None
    _, contacted_target_residues = binder_assembly_contact_masks(predictions[prediction_state].protein_complex, binder, target, cutoff)
    return float((contacted_target_residues & hotspot_residues).sum()) / float(hotspot_residues.sum())

@filter_metric('Coldspot_Contact_Fraction')
def coldspot_contact_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder', target: str='target', cutoff: float=4.0) -> float | None:
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    target = resolve_target_chain(predictions[prediction_state].protein_complex, target, prediction_state)
    coldspot_residues = has_residue_flag(protein_states[prediction_state][target].flags, ResidueFlags.COLDSPOT)
    if not bool(coldspot_residues.any()):
        return None
    _, contacted_target_residues = binder_assembly_contact_masks(predictions[prediction_state].protein_complex, binder, target, cutoff)
    return float((contacted_target_residues & coldspot_residues).sum()) / float(coldspot_residues.sum())

def binder_one_letter_sequence(protein: Protein) -> np.ndarray:
    return np.array([AMINO_ACIDS[index] for index in np.asarray(protein.sequence.argmax(-1))])

def residue_solvent_accessible_area(protein_complex: dict[str, Protein], chains: tuple[str, ...] | None=None) -> np.ndarray | None:
    cache = _FILTER_PASS_CACHE.get()
    cache_key = ('sasa', _complex_cache_identity(protein_complex), tuple(chains) if chains is not None else None) if cache is not None else None
    if cache is not None and cache_key in cache:
        return cache[cache_key][0]
    atom_array = _cached_atom_array_nobonds(protein_complex)
    if atom_array is None:
        if cache is not None:
            _cache_store(cache, cache_key, protein_complex, None)
        return None
    try:
        per_atom_area = struc.sasa(atom_array, probe_radius=1.4, point_number=SASA_PROBE_POINTS)
    except KeyError:
        # ProtOr radii are keyed by (residue, atom) and raise on any pair the table does not carry, so
        # a single atom a residue should not have -- a redesigned serine holding a CG, say -- takes the
        # whole design worker down mid-campaign. Element radii cover every atom, and differ from ProtOr
        # by around a percent on well-formed residues, so the metric degrades slightly here rather than
        # the campaign ending on one malformed side chain.
        per_atom_area = struc.sasa(atom_array, probe_radius=1.4, point_number=SASA_PROBE_POINTS,
                                   vdw_radii='Single')
    per_residue_area = struc.apply_residue_wise(atom_array, np.nan_to_num(per_atom_area), np.sum)
    if chains is None:
        result = per_residue_area
    else:
        chain_letters = output_chain_letters(protein_complex)
        residue_chains = atom_array.chain_id[struc.get_residue_starts(atom_array)]
        result = per_residue_area[np.isin(residue_chains, [chain_letters[chain] for chain in chains])]
    if cache is not None:
        _cache_store(cache, cache_key, protein_complex, result)
    return result

@filter_metric('Interface_BuriedArea')
def interface_buried_area_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder') -> float | None:
    protein_complex = predictions[resolve_prediction_state(predictions, prediction_state)].protein_complex
    assembly = binder_copy_chains(protein_complex, binder)
    unbound_area = residue_solvent_accessible_area({chain: protein_complex[chain] for chain in assembly})
    bound_area = residue_solvent_accessible_area(protein_complex, assembly)
    if unbound_area is None or bound_area is None:
        return None
    return max(0.0, float(unbound_area.sum() - bound_area.sum()))

@filter_metric('Interface_BuriedArea_Fraction')
def interface_buried_area_fraction_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder') -> float | None:
    protein_complex = predictions[resolve_prediction_state(predictions, prediction_state)].protein_complex
    assembly = binder_copy_chains(protein_complex, binder)
    unbound_area = residue_solvent_accessible_area({chain: protein_complex[chain] for chain in assembly})
    bound_area = residue_solvent_accessible_area(protein_complex, assembly)
    if unbound_area is None or bound_area is None:
        return None
    unbound_total = float(unbound_area.sum())
    if unbound_total <= 0.0:
        return None
    return max(0.0, (unbound_total - float(bound_area.sum())) / unbound_total)

@filter_metric('Surface_Hydrophobicity')
def surface_hydrophobicity_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder') -> float | None:
    protein_complex = predictions[resolve_prediction_state(predictions, prediction_state)].protein_complex
    assembly = binder_copy_chains(protein_complex, binder)
    unbound_area = residue_solvent_accessible_area({chain: protein_complex[chain] for chain in assembly})
    if unbound_area is None:
        return None
    sequence = np.concatenate([binder_one_letter_sequence(protein_complex[chain]) for chain in assembly])
    maximum_area = np.array([MAX_RESIDUE_SASA[amino_acid] for amino_acid in sequence])
    surface_residues = unbound_area / maximum_area >= SURFACE_RELATIVE_SASA
    if not surface_residues.any():
        return 0.0
    hydrophobic_residues = np.array([amino_acid in HYDROPHOBIC_AMINO_ACIDS for amino_acid in sequence])
    return float((surface_residues & hydrophobic_residues).sum()) / float(surface_residues.sum())

@filter_metric('Interface_Hydrophobicity')
def interface_hydrophobicity_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder', target: str='target', cutoff: float=4.0) -> float | None:
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    protein_complex = predictions[prediction_state].protein_complex
    target = resolve_target_chain(protein_complex, target, prediction_state)
    interface_residues = np.asarray(binder_assembly_contact_masks(protein_complex, binder, target, cutoff)[0])
    if not interface_residues.any():
        return None
    sequence = np.concatenate([binder_one_letter_sequence(protein_complex[name]) for name in binder_copy_chains(protein_complex, binder)])
    hydrophobic_residues = np.array([amino_acid in HYDROPHOBIC_AMINO_ACIDS for amino_acid in sequence])
    return float((interface_residues & hydrophobic_residues).sum()) / float(interface_residues.sum())

def secondary_structure_symbols(annotation: np.ndarray) -> np.ndarray:
    """biotite v1 & v2 compatible secondary structures annotations"""
    return annotation if annotation.dtype.kind == 'U' else struc.PSeaElement.to_symbols(annotation)

def binder_secondary_structure(protein_complex: dict[str, Protein], binder: str) -> np.ndarray | None:
    cache = _FILTER_PASS_CACHE.get()
    cache_key = ('sse', _complex_cache_identity(protein_complex), binder) if cache is not None else None
    if cache is not None and cache_key in cache:
        return cache[cache_key][0]
    atom_arrays = (_cached_atom_array_nobonds({chain: protein_complex[chain]}) for chain in binder_copy_chains(protein_complex, binder))
    annotations = [secondary_structure_symbols(struc.annotate_sse(atom_array)) for atom_array in atom_arrays if atom_array is not None]
    result = np.concatenate(annotations) if annotations else None
    if cache is not None:
        _cache_store(cache, cache_key, protein_complex, result)
    return result

def secondary_structure_fraction(protein_states: ProteinStates, predictions: StructurePredictions, secondary_structure_code: str, prediction_state: str, binder: str) -> float | None:
    secondary_structure = binder_secondary_structure(predictions[resolve_prediction_state(predictions, prediction_state)].protein_complex, binder)
    if secondary_structure is None or len(secondary_structure) == 0:
        return None
    matching_residues = secondary_structure == secondary_structure_code if secondary_structure_code != 'c' else ~np.isin(secondary_structure, ('a', 'b'))
    return float(matching_residues.sum()) / float(len(secondary_structure))

@filter_metric('Binder_Helix_Fraction')
def binder_helix_fraction_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder') -> float | None:
    return secondary_structure_fraction(protein_states, predictions, 'a', prediction_state, binder)

@filter_metric('Binder_BetaSheet_Fraction')
def binder_beta_sheet_fraction_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder') -> float | None:
    return secondary_structure_fraction(protein_states, predictions, 'b', prediction_state, binder)

@filter_metric('Binder_Loop_Fraction')
def binder_loop_fraction_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder') -> float | None:
    return secondary_structure_fraction(protein_states, predictions, 'c', prediction_state, binder)

@filter_metric('SS_pLDDT')
def structured_residue_plddt_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder') -> float | None:
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    protein_complex = predictions[prediction_state].protein_complex
    secondary_structure = binder_secondary_structure(protein_complex, binder)
    if secondary_structure is None:
        return None
    chain_slices = chain_residue_slices(protein_complex)
    plddt = np.asarray(predictions[prediction_state].metrics['plddt'])
    binder_plddt = np.concatenate([plddt[chain_slices[chain]] for chain in binder_copy_chains(protein_complex, binder)])
    structured_residues = np.isin(secondary_structure, ('a', 'b'))
    if not structured_residues.any():
        return 0.0
    return float(binder_plddt[structured_residues].mean())

def interface_secondary_structure_fraction(protein_states: ProteinStates, predictions: StructurePredictions, secondary_structure_code: str, prediction_state: str='complex', binder: str='binder', target: str='target', cutoff: float=4.0) -> float | None:
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    protein_complex = predictions[prediction_state].protein_complex
    target = resolve_target_chain(protein_complex, target, prediction_state)
    interface_residues = np.asarray(binder_assembly_contact_masks(protein_complex, binder, target, cutoff)[0])
    secondary_structure = binder_secondary_structure(protein_complex, binder)
    if secondary_structure is None or len(secondary_structure) != len(interface_residues) or not interface_residues.any():
        return None
    matching_residues = secondary_structure == secondary_structure_code if secondary_structure_code != 'c' else ~np.isin(secondary_structure, ('a', 'b'))
    return float((interface_residues & matching_residues).sum()) / float(interface_residues.sum())
filter_metric('Interface_Helix_Fraction')(functools.partial(interface_secondary_structure_fraction, secondary_structure_code='a'))
filter_metric('Interface_BetaSheet_Fraction')(functools.partial(interface_secondary_structure_fraction, secondary_structure_code='b'))
filter_metric('Interface_Loop_Fraction')(functools.partial(interface_secondary_structure_fraction, secondary_structure_code='c'))

def weighted_binder_rmsd(coordinates: Array, reference_coordinates: Array, valid_mask: Array) -> float | None:
    if _use_fast_kdtree(coordinates, reference_coordinates, valid_mask):
        w = np.asarray(valid_mask, dtype=np.float64)
        w_sum = float(w.sum())
        if w_sum < 3.0:
            return None
        ref = np.asarray(reference_coordinates, dtype=np.float64)
        aligned = _numpy_kabsch_align(np.asarray(coordinates, dtype=np.float64), ref, w)
        sq_dev = np.square(aligned - ref).sum(axis=-1)
        return float(np.sqrt((sq_dev * w).sum() / w_sum))
    if float(valid_mask.sum()) < 3:
        return None
    aligned_coordinates = align_binder_coordinates(coordinates, reference_coordinates, valid_mask)
    squared_deviation = jnp.square(aligned_coordinates - reference_coordinates).sum(-1)
    return float(jnp.sqrt((squared_deviation * valid_mask).sum() / valid_mask.sum()))

@filter_metric('Binder_RMSD')
def binder_rmsd_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', reference_state: str=BINDER_ALONE, binder: str='binder') -> float | None:
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    if prediction_state not in predictions or reference_state not in predictions:
        return None
    return weighted_binder_rmsd(*bound_and_unbound_binder_coordinates(predictions, prediction_state, reference_state, binder))

@filter_metric('Induced_Fit_RMSD')
def induced_fit_rmsd_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', reference_state: str=BINDER_ALONE, binder: str='binder', confidence_floor: float=0.7) -> float | None:
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    if prediction_state not in predictions or reference_state not in predictions:
        return None
    return weighted_binder_rmsd(*confident_binder_comparison(predictions, prediction_state, reference_state, binder, confidence_floor))

@filter_metric('Target_RMSD')
def target_rmsd_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', target: str='target') -> float | None:
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    target = resolve_target_chain(protein_states[prediction_state], target, prediction_state)
    if target not in protein_states[prediction_state] or target not in predictions[prediction_state].protein_complex:
        return None
    reference_coordinates, reference_mask = chain_atom_coordinates(protein_states[prediction_state][target])
    coordinates, coordinate_mask = chain_atom_coordinates(predictions[prediction_state].protein_complex[target])
    valid_mask = reference_mask * coordinate_mask
    return weighted_binder_rmsd(coordinates, reference_coordinates, valid_mask)

@filter_metric('Induced_Fit_Interface_RMSD')
def induced_fit_interface_rmsd_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', reference_state: str=BINDER_ALONE, binder: str='binder', target: str='target', cutoff: float=8.0, interface_residues: tuple[int, ...]=(), confidence_floor: float=0.7) -> float | None:
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    if prediction_state not in predictions or reference_state not in predictions:
        return None
    coordinates, reference_coordinates, valid_mask = confident_binder_comparison(predictions, prediction_state, reference_state, binder, confidence_floor)
    interface_mask, alignment_mask = induced_fit_interface_masks(protein_states, predictions, coordinates, valid_mask, prediction_state, target, cutoff, interface_residues)
    if float(interface_mask.sum()) < 3 or float(alignment_mask.sum()) < 3:
        return None
    return float(core_aligned_interface_rmsd(coordinates, reference_coordinates, interface_mask, alignment_mask))

@filter_metric('Induced_Fit_TM')
def induced_fit_tm_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', reference_state: str=BINDER_ALONE, binder: str='binder', confidence_floor: float=0.7) -> float | None:
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    if prediction_state not in predictions or reference_state not in predictions:
        return None
    coordinates, reference_coordinates, valid_mask = confident_binder_comparison(predictions, prediction_state, reference_state, binder, confidence_floor)
    if float(valid_mask.sum()) < 3:
        return None
    _, _, structural_mask = bound_and_unbound_binder_coordinates(predictions, prediction_state, reference_state, binder)
    return float(aligned_binder_tm_score(coordinates, reference_coordinates, valid_mask, structural_mask.sum()))

def epitope_contact_masks(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str, binder: str, target: str, cutoff: float, epitope_cutoff: float):
    target = resolve_target_chain(predictions[prediction_state].protein_complex, target, prediction_state)
    target_protein = protein_states[prediction_state][target]
    cache = _FILTER_PASS_CACHE.get()
    epitope_key = ('epitope', id(target_protein), float(epitope_cutoff)) if cache is not None else None
    if cache is not None and epitope_key in cache:
        epitope = cache[epitope_key][0]
        if epitope is None:
            return None
    else:
        hotspot_residues = np.asarray(has_residue_flag(target_protein.flags, ResidueFlags.HOTSPOT))
        if not hotspot_residues.any() or not np.asarray(target_protein.atom_mask)[hotspot_residues].any():
            if cache is not None:
                cache[epitope_key] = (None, target_protein)
            return None
        epitope = epitope_residues(np.asarray(target_protein.atoms, dtype=np.float64), np.asarray(target_protein.atom_mask, dtype=bool), hotspot_residues, epitope_cutoff)
        if cache is not None:
            cache[epitope_key] = (_freeze_cached_value(epitope), target_protein)
    return epitope, np.asarray(binder_assembly_contact_masks(predictions[prediction_state].protein_complex, binder, target, cutoff)[1])

@filter_metric('Off_Epitope_Contact_Fraction')
def off_epitope_contact_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder', target: str='target', cutoff: float=4.0, epitope_cutoff: float=EPITOPE_CUTOFF) -> float | None:
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    epitope_contacts = epitope_contact_masks(protein_states, predictions, prediction_state, binder, target, cutoff, epitope_cutoff)
    if epitope_contacts is None:
        return None
    epitope, contacted_target_residues = epitope_contacts
    if not contacted_target_residues.any():
        return 0.0
    return float((contacted_target_residues & ~epitope).sum()) / float(contacted_target_residues.sum())

@filter_metric('Epitope_Residues_Contacted')
def epitope_residues_contacted_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder', target: str='target', cutoff: float=4.0, epitope_cutoff: float=EPITOPE_CUTOFF) -> float | None:
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    epitope_contacts = epitope_contact_masks(protein_states, predictions, prediction_state, binder, target, cutoff, epitope_cutoff)
    if epitope_contacts is None:
        return None
    epitope, contacted_target_residues = epitope_contacts
    return float((contacted_target_residues & epitope).sum())

@filter_metric('Cyclic_Closure_Distance')
def cyclic_closure_distance_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder') -> float | None:
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    if not bool(has_residue_flag(protein_states[prediction_state][binder].flags, ResidueFlags.CYCLIC).any()):
        return None
    protein = predictions[prediction_state].protein_complex[binder]
    c_terminus = int(real_residue_count(protein_states[prediction_state][binder].flags)) - 1
    if not (bool(protein.atom_mask[0, ATOM_INDEX['N']]) and bool(protein.atom_mask[c_terminus, ATOM_INDEX['C']])):
        return None
    return float(jnp.linalg.norm(protein.atoms[0, ATOM_INDEX['N']].astype(jnp.float32) - protein.atoms[c_terminus, ATOM_INDEX['C']].astype(jnp.float32)))

def scaffold_framework_chains(protein_complex: dict[str, Protein], binder: str, scaffold: str, scaffold_chain: str) -> list[tuple[str, str]]:
    if not scaffold:
        return []
    scaffold_chains = [scaffold_chain] if scaffold_chain else structure_chain_names(scaffold)
    return [(binder, scaffold_chains[0])] if len(scaffold_chains) == 1 else list(zip(binder_copy_chains(protein_complex, binder), scaffold_chains))

def scaffold_framework_correspondence(protein_states: ProteinStates, prediction_state: str, binder: str, scaffold: str, scaffold_edits: str, scaffold_chain: str) -> tuple[np.ndarray, Protein, np.ndarray] | None:
    design_framework = np.asarray(has_residue_flag(protein_states[prediction_state][binder].flags, ResidueFlags.TEMPLATE))
    scaffold_protein = cached_structure_chains(scaffold, chains=scaffold_chain)[scaffold_chain]
    cache = _FILTER_PASS_CACHE.get()
    fw_key = ('scaffold_fw', id(scaffold_protein), scaffold_edits, scaffold_chain) if cache is not None else None
    if cache is not None and fw_key in cache:
        scaffold_framework = cache[fw_key][0]
    else:
        residue_numbers = np.asarray(scaffold_protein.residue_index)
        scaffold_framework = np.ones(len(scaffold_protein), dtype=bool)
        for start, end, _, _ in (scaffold_edit for scaffold_edit in parse_scaffold_edits(scaffold_edits, scaffold_chain, jax.random.PRNGKey(0)) if scaffold_edit[3] & ResidueFlags.DESIGN):
            scaffold_framework &= (residue_numbers < start) | (residue_numbers > end)
        if cache is not None:
            cache[fw_key] = (_freeze_cached_value(scaffold_framework), scaffold_protein)
    return (design_framework, scaffold_protein, scaffold_framework) if design_framework.sum() == scaffold_framework.sum() else None

@filter_metric('Scaffold_Sequence_Retained_Fraction')
def scaffold_sequence_retained_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder', scaffold: str='', scaffold_edits: str='', scaffold_chain: str='') -> float | None:
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    held_framework_residues = []
    for binder_chain, chain in scaffold_framework_chains(protein_states[prediction_state], binder, scaffold, scaffold_chain):
        correspondence = scaffold_framework_correspondence(protein_states, prediction_state, binder_chain, scaffold, scaffold_edits, chain)
        if correspondence is None:
            return None
        design_framework, scaffold_protein, scaffold_framework = correspondence
        held_framework_residues.append(binder_one_letter_sequence(protein_states[prediction_state][binder_chain])[design_framework] == binder_one_letter_sequence(scaffold_protein)[scaffold_framework])
    return float(np.concatenate(held_framework_residues).mean()) if held_framework_residues else None

@filter_metric('Scaffold_Framework_RMSD')
def scaffold_framework_rmsd_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder', scaffold: str='', scaffold_edits: str='', scaffold_chain: str='') -> float | None:
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    framework_deviations, framework_valid = [], []
    for binder_chain, chain in scaffold_framework_chains(protein_states[prediction_state], binder, scaffold, scaffold_chain):
        correspondence = scaffold_framework_correspondence(protein_states, prediction_state, binder_chain, scaffold, scaffold_edits, chain)
        if correspondence is None:
            return None
        design_framework, scaffold_protein, scaffold_framework = correspondence
        coordinates, coordinate_mask = chain_atom_coordinates(predictions[prediction_state].protein_complex[binder_chain])
        reference_coordinates, reference_mask = chain_atom_coordinates(scaffold_protein)
        coordinates, reference_coordinates = coordinates[design_framework], reference_coordinates[scaffold_framework]
        valid_mask = coordinate_mask[design_framework] * reference_mask[scaffold_framework]
        if _use_fast_kdtree(coordinates, reference_coordinates, valid_mask):
            ref_np = np.asarray(reference_coordinates, dtype=np.float64)
            w_np = np.asarray(valid_mask, dtype=np.float64)
            aligned_np = _numpy_kabsch_align(np.asarray(coordinates, dtype=np.float64), ref_np, w_np)
            framework_deviations.append(np.square(aligned_np - ref_np).sum(axis=-1))
            framework_valid.append(w_np)
        else:
            framework_deviations.append(jnp.square(align_binder_coordinates(coordinates, reference_coordinates, valid_mask) - reference_coordinates).sum(-1))
            framework_valid.append(valid_mask)
    if not framework_valid:
        return None
    if isinstance(framework_deviations[0], np.ndarray):
        squared_deviation, valid_mask = np.concatenate(framework_deviations), np.concatenate(framework_valid)
        w_sum = float(valid_mask.sum())
        if w_sum < 3.0:
            return None
        return float(np.sqrt((squared_deviation * valid_mask).sum() / w_sum))
    squared_deviation, valid_mask = jnp.concatenate(framework_deviations), jnp.concatenate(framework_valid)
    if float(valid_mask.sum()) < 3:
        return None
    return float(jnp.sqrt((squared_deviation * valid_mask).sum() / valid_mask.sum()))

@filter_metric('Framework_Packing_Fraction')
def framework_packing_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder', cutoff: float=4.5, sequence_separation: int=20) -> float | None:
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    protein_complex = protein_states[prediction_state]
    binder_slice = chain_residue_slices(protein_complex)[binder]
    residue_count = complex_residue_weights(protein_complex).shape[0]
    framework_residues = np.flatnonzero(np.asarray(binder_framework_mask(protein_complex, binder, residue_count))[binder_slice])
    paratope_residues = np.flatnonzero(np.asarray(binder_binding_mask(protein_complex, binder, residue_count))[binder_slice])
    if not (len(framework_residues) and len(paratope_residues)):
        return None
    protein = predictions[prediction_state].protein_complex[binder]
    atom_count = protein.atoms.shape[1]
    if _use_fast_kdtree(protein.atoms, protein.atom_mask, cutoff) and not _is_strong_fp64_scalar(cutoff) and np.isfinite(float(cutoff)):
        fw_atoms = np.asarray(protein.atoms, dtype=np.float32)[framework_residues].reshape(-1, 3)
        fw_mask = np.asarray(protein.atom_mask, dtype=bool)[framework_residues].reshape(-1)
        pa_atoms = np.asarray(protein.atoms, dtype=np.float32)[paratope_residues].reshape(-1, 3)
        pa_mask = np.asarray(protein.atom_mask, dtype=bool)[paratope_residues].reshape(-1)
        fw_valid = fw_mask & np.all(np.isfinite(fw_atoms), axis=-1)
        pa_valid = pa_mask & np.all(np.isfinite(pa_atoms), axis=-1)
        packed = np.zeros((len(framework_residues), len(paratope_residues)), dtype=bool)
        if fw_valid.any() and pa_valid.any():
            fw_res_idx = np.repeat(np.arange(len(framework_residues), dtype=np.intp), atom_count)[fw_valid]
            pa_res_idx = np.repeat(np.arange(len(paratope_residues), dtype=np.intp), atom_count)[pa_valid]
            rows, cols = _kdtree_exact_pairs(fw_atoms[fw_valid], pa_atoms[pa_valid], float(cutoff))
            if len(rows):
                packed[fw_res_idx[rows], pa_res_idx[cols]] = True
        return float((packed & (np.abs(framework_residues[:, None] - paratope_residues[None, :]) >= sequence_separation)).any(-1).mean())
    contact = (pairwise_atom_distances(protein.atoms[framework_residues].reshape(-1, 3), protein.atoms[paratope_residues].reshape(-1, 3)) <= cutoff) & protein.atom_mask[framework_residues].reshape(-1)[:, None] & protein.atom_mask[paratope_residues].reshape(-1)[None, :]
    packed = np.asarray(contact.reshape(len(framework_residues), atom_count, len(paratope_residues), atom_count).any((1, 3)))
    return float((packed & (np.abs(framework_residues[:, None] - paratope_residues[None, :]) >= sequence_separation)).any(-1).mean())

def contiguous_domain_split(contacts: np.ndarray, domain_count: int, minimum_domain_size: int) -> list[slice]:
    residues = len(contacts)
    domain_count = max(1, min(domain_count, residues // max(1, minimum_domain_size)))
    integral = np.pad(contacts.astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    best = {0: (0, ())}
    for domain in range(domain_count):
        remaining = (domain_count - domain - 1) * minimum_domain_size
        boundaries: dict[int, tuple[int, tuple[int, ...]]] = {}
        for start, (contact_count, cuts) in best.items():
            for end in range(start + minimum_domain_size, residues - remaining + 1):
                within = int(integral[end, end] - integral[start, end] - integral[end, start] + integral[start, start])
                if end not in boundaries or contact_count + within > boundaries[end][0]:
                    boundaries[end] = (contact_count + within, cuts + (end,))
        best = boundaries
    return [slice(start, end) for start, end in zip((0,) + best[residues][1][:-1], best[residues][1])]

def binder_domain_geometry(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str, binder: str, n_domains: int, min_domain_size: int, domain_contact_cutoff: float):
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    residues = int(real_residue_count(protein_states[prediction_state][binder].flags))
    coordinates, mask = chain_atom_coordinates(predictions[prediction_state].protein_complex[binder])
    coordinates, mask = np.asarray(coordinates[:residues], dtype=np.float64), np.asarray(mask[:residues]) > 0
    if residues < 2 * min_domain_size or int(mask.sum()) < 2 * min_domain_size:
        return None
    contacts = (np.linalg.norm(coordinates[:, None] - coordinates[None, :], axis=-1) < domain_contact_cutoff) & mask[:, None] & mask[None, :]
    np.fill_diagonal(contacts, False)
    return coordinates, mask, contacts, contiguous_domain_split(contacts, n_domains, min_domain_size)

@filter_metric('Interdomain_Contact_Fraction')
def interdomain_contact_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder', n_domains: int=2, min_domain_size: int=50, domain_contact_cutoff: float=8.0) -> float | None:
    geometry = binder_domain_geometry(protein_states, predictions, prediction_state, binder, n_domains, min_domain_size, domain_contact_cutoff)
    if geometry is None or len(geometry[3]) < 2:
        return None
    _, _, contacts, domains = geometry
    within = sum(int(contacts[domain, domain].sum()) for domain in domains)
    return float(contacts.sum() - within) / float(contacts.sum()) if contacts.sum() else 0.0

@filter_metric('Domain_Separation_Ratio')
def domain_separation_ratio_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder', n_domains: int=2, min_domain_size: int=50, domain_contact_cutoff: float=8.0) -> float | None:
    geometry = binder_domain_geometry(protein_states, predictions, prediction_state, binder, n_domains, min_domain_size, domain_contact_cutoff)
    if geometry is None or len(geometry[3]) < 2:
        return None
    coordinates, mask, _, domains = geometry
    centroids = [coordinates[domain][mask[domain]].mean(0) for domain in domains]
    radii = [float(np.sqrt(np.square(coordinates[domain][mask[domain]] - centroid).sum(-1).mean())) for domain, centroid in zip(domains, centroids)]
    return min(float(np.linalg.norm(centroids[index] - centroids[index + 1])) / (radii[index] + radii[index + 1] + 1e-08) for index in range(len(domains) - 1))

@filter_metric('Binder_Chain_Breaks')
def binder_chain_breaks_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder', maximum_bond: float=4.3) -> float | None:
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    breaks = None
    for chain in binder_copy_chains(protein_states[prediction_state], binder):
        residues = int(real_residue_count(protein_states[prediction_state][chain].flags))
        coordinates, mask = chain_atom_coordinates(predictions[prediction_state].protein_complex[chain])
        coordinates, mask = np.asarray(coordinates[:residues], dtype=np.float64), np.asarray(mask[:residues]) > 0
        bonded = mask[:-1] & mask[1:]
        if not bonded.any():
            continue
        bond_lengths = np.linalg.norm(coordinates[1:] - coordinates[:-1], axis=-1)
        breaks = (breaks or 0.0) + float((bonded & (bond_lengths > maximum_bond)).sum())
    return breaks

def protomer_identity_fraction(protein_complex: dict[str, Protein], binder: str) -> float | None:
    copies = binder_copy_chains(protein_complex, binder)
    protomers = [binder_one_letter_sequence(protein_complex[name]) for name in copies]
    if len(copies) < 2 or len({len(protomer) for protomer in protomers}) > 1:
        return None
    sequences = np.stack(protomers)
    return float((sequences == sequences[0]).all(0).mean())

@filter_metric('Oligomer_Symmetry_RMSD')
def oligomer_symmetry_rmsd_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder') -> float | None:
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    copies = binder_copy_chains(protein_states[prediction_state], binder)
    if len(copies) < 2:
        return None
    protein_complex = predictions[prediction_state].protein_complex
    coordinates = [chain_atom_coordinates(protein_complex[name]) for name in copies]
    if len({len(position) for position, _ in coordinates}) > 1:
        return None
    assembly = jnp.concatenate([position for position, _ in coordinates])
    rotated = jnp.concatenate([position for position, _ in coordinates[1:] + coordinates[:1]])
    valid_mask = jnp.concatenate([mask for _, mask in coordinates]) * jnp.concatenate([mask for _, mask in coordinates[1:] + coordinates[:1]])
    if float(valid_mask.sum()) < 3:
        return None
    squared_deviation = jnp.square(align_binder_coordinates(rotated, assembly, valid_mask) - assembly).sum(-1)
    return float(jnp.sqrt((squared_deviation * valid_mask).sum() / valid_mask.sum()))

@filter_metric('Receptor_Chains_Contacted')
def receptor_chains_contacted_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder', target: str='target', cutoff: float=4.0) -> float | None:
    from bindcraft.protein_preparation import RECEPTOR_CHAIN_BREAK_GAP
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    target = resolve_target_chain(predictions[prediction_state].protein_complex, target, prediction_state)
    residue_numbers = np.asarray(protein_states[prediction_state][target].residue_index)
    receptor_chain_index = np.concatenate([[0], np.cumsum(np.diff(residue_numbers) >= RECEPTOR_CHAIN_BREAK_GAP)])
    if receptor_chain_index[-1] < 1:
        return None
    contacted_target_residues = np.asarray(binder_assembly_contact_masks(predictions[prediction_state].protein_complex, binder, target, cutoff)[1])
    return float(len(np.unique(receptor_chain_index[contacted_target_residues])))

@filter_metric('Termini_Distance')
def termini_distance_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder') -> float | None:
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    protein = predictions[prediction_state].protein_complex[binder]
    c_terminus = int(real_residue_count(protein_states[prediction_state][binder].flags)) - 1
    coordinates, mask = chain_atom_coordinates(protein)
    if not (float(mask[0]) and float(mask[c_terminus])):
        return None
    return float(jnp.linalg.norm(coordinates[0] - coordinates[c_terminus]))

def terminus_away_cosine_metric(protein_states: ProteinStates, predictions: StructurePredictions, terminus: str='n', prediction_state: str='complex', binder: str='binder', target: str='target') -> float | None:
    cosine, valid = terminus_target_direction_cosine(protein_states, predictions, resolve_prediction_state(predictions, prediction_state), binder, target, terminus)
    return float(cosine) if float(valid) > 0 else None
filter_metric('N_Terminus_Away_Cosine')(functools.partial(terminus_away_cosine_metric, terminus='n'))
filter_metric('C_Terminus_Away_Cosine')(functools.partial(terminus_away_cosine_metric, terminus='c'))
filter_metric('Termini_Away_Cosine')(functools.partial(terminus_away_cosine_metric, terminus='both'))

@filter_metric('Target_Crop_Length')
def target_crop_length_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', target: str='target') -> float:
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    return float(real_residue_count(protein_states[prediction_state][resolve_target_chain(protein_states[prediction_state], target, prediction_state)].flags))

@filter_metric('MHC_Anchor_Score')
def mhc_anchor_score_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder', species: str='human', coupling_weight: float=0.5, hydrophobicity_weight: float=0.0, mhc_class_ii_weight: float=1.0, temperature: float=0.1) -> float:
    protein_complex = protein_states[resolve_prediction_state(predictions, prediction_state)]
    binder_chains = binder_copy_chains(protein_complex, binder)
    worst_epitope = lambda panel: soft_maximum(jnp.stack([mhc_epitope_score(jax.nn.one_hot(protein_complex[name].sequence.argmax(-1), len(AMINO_ACIDS)), panel, coupling_weight, hydrophobicity_weight, temperature, redesignable_residue_mask(protein_complex[name].flags)) for name in binder_chains]), temperature)
    mhc_class_i_panel, mhc_class_ii_panel = mhc_panels(species)
    return float(worst_epitope(mhc_class_i_panel) + mhc_class_ii_weight * worst_epitope(mhc_class_ii_panel))

@filter_metric('Protease_Site_Score')
def protease_site_score_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder') -> float:
    protein_complex = protein_states[resolve_prediction_state(predictions, prediction_state)]
    return float(pooled_protease_site_score([(jax.nn.one_hot(protein_complex[name].sequence.argmax(-1), len(AMINO_ACIDS)), redesignable_residue_mask(protein_complex[name].flags)) for name in binder_copy_chains(protein_complex, binder)]))

@filter_metric('Exposed_Loop_Fraction')
def exposed_loop_fraction_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder') -> float | None:
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    protein_complex = predictions[prediction_state].protein_complex
    assembly = binder_copy_chains(protein_complex, binder)
    secondary_structure = binder_secondary_structure(protein_complex, binder)
    area = residue_solvent_accessible_area(protein_complex, assembly)
    if secondary_structure is None or area is None or len(secondary_structure) != len(area):
        return None
    loop_residues = ~np.isin(secondary_structure, ('a', 'b'))
    if not loop_residues.any():
        return 0.0
    maximum_area = np.array([MAX_RESIDUE_SASA[amino_acid] for chain in assembly for amino_acid in binder_one_letter_sequence(protein_complex[chain])])
    exposed = area / maximum_area >= SURFACE_RELATIVE_SASA
    return float((loop_residues & exposed).sum()) / float(loop_residues.sum())

@filter_metric('Terminus_Exposure')
def terminus_exposure_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder', terminus_length: int=3) -> float | None:
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    protein_complex = predictions[prediction_state].protein_complex
    assembly = binder_copy_chains(protein_complex, binder)
    area = residue_solvent_accessible_area(protein_complex, assembly)
    sequence = np.concatenate([binder_one_letter_sequence(protein_complex[name]) for name in assembly])
    if area is None or len(area) != len(sequence):
        return None
    relative_area = area / np.array([MAX_RESIDUE_SASA[amino_acid] for amino_acid in sequence])
    terminal_rows, chain_start = [], 0
    for name in assembly:
        c_terminus = int(real_residue_count(protein_states[prediction_state][name].flags)) - 1
        if c_terminus < 0:
            return None
        terminal_rows.append(chain_start + np.concatenate([np.clip(np.arange(terminus_length), 0, c_terminus), np.clip(c_terminus - np.arange(terminus_length), 0, None)]))
        chain_start += len(protein_complex[name])
    return float(relative_area[np.concatenate(terminal_rows)].mean())

def interface_amino_acid_count(protein_states: ProteinStates, predictions: StructurePredictions, amino_acid: str='C', prediction_state: str='complex', binder: str='binder', target: str='target', cutoff: float=4.0) -> float:
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    protein_complex = predictions[prediction_state].protein_complex
    target = resolve_target_chain(protein_complex, target, prediction_state)
    interface_residues = np.asarray(binder_assembly_contact_masks(protein_complex, binder, target, cutoff)[0])
    binder_sequence = np.concatenate([binder_one_letter_sequence(protein_complex[name]) for name in binder_copy_chains(protein_complex, binder)])
    return float((interface_residues & (binder_sequence == amino_acid)).sum())

def paired_cysteine_indices(deviation, pairable) -> set:
    bonded = set()
    for first, second in sorted(zip(*np.nonzero(pairable)), key=lambda pair: deviation[pair]):
        if first not in bonded and second not in bonded:
            bonded.update((first, second))
    return bonded

def binder_assembly_cysteine_pairing(protein_complex: dict[str, Protein], binder: str, distance: float=3.8, tolerance: float=1.0, sequence_separation: int=3) -> tuple[set, tuple[str, ...]]:
    """The cysteines the binder assembly pairs into disulfides, as positions over the chains concatenated in order."""
    chains = binder_copy_chains(protein_complex, binder)
    coordinates = np.concatenate([np.asarray(chain_atom_coordinates(protein_complex[name], 'CB')[0]) for name in chains])
    cysteines = np.concatenate([binder_one_letter_sequence(protein_complex[name]) == 'C' for name in chains])
    if cysteines.sum() < 2:
        return set(), chains
    residue_indices = np.arange(len(cysteines))
    separated = np.abs(residue_indices[:, None] - residue_indices[None, :]) >= sequence_separation
    deviation = np.abs(np.linalg.norm(coordinates[:, None, :] - coordinates[None, :, :], axis=-1) - distance)
    pairable = np.triu(cysteines[:, None] & cysteines[None, :] & separated & (deviation <= tolerance))
    return paired_cysteine_indices(deviation, pairable), chains

def paired_cysteine_mask(protein_complex: dict[str, Protein], binder: str, chain: str, distance: float=3.8, tolerance: float=1.0, sequence_separation: int=3) -> np.ndarray:
    """The residues of one binder chain that Binder_Disulfides counts as a paired cysteine."""
    bonded, chains = binder_assembly_cysteine_pairing(protein_complex, binder, distance, tolerance, sequence_separation)
    start = sum(len(protein_complex[name]) for name in chains[:chains.index(chain)])
    mask = np.zeros(len(protein_complex[chain]), dtype=bool)
    for position in bonded:
        if start <= position < start + len(mask):
            mask[position - start] = True
    return mask

@filter_metric('Binder_Disulfides')
def binder_disulfide_count_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder', distance: float=3.8, tolerance: float=1.0, sequence_separation: int=3) -> float:
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    protein_complex = predictions[prediction_state].protein_complex
    bonded, _chains = binder_assembly_cysteine_pairing(protein_complex, binder, distance, tolerance, sequence_separation)
    return float(len(bonded) // 2)

RESIDUE_MASS = {'A': 71.08, 'R': 156.19, 'N': 114.10, 'D': 115.09, 'C': 103.14, 'Q': 128.13, 'E': 129.12, 'G': 57.05, 'H': 137.14, 'I': 113.16, 'L': 113.16, 'K': 128.17, 'M': 131.19, 'F': 147.18, 'P': 97.12, 'S': 87.08, 'T': 101.10, 'W': 186.21, 'Y': 163.18, 'V': 99.13}
WATER_MASS = 18.02
TERMINUS_PKA = {'amino': 9.69, 'carboxyl': 2.34}
SIDE_CHAIN_PKA = {'D': 3.86, 'E': 4.25, 'C': 8.33, 'Y': 10.07, 'H': 6.00, 'K': 10.53, 'R': 12.48}
BASIC_AMINO_ACIDS = frozenset('HKR')
AROMATIC_EXTINCTION = {'W': 5500.0, 'Y': 1490.0}
CYSTINE_EXTINCTION = 125.0
REPORTED_PH = 7.4

def binder_assembly_sequence(protein_complex: dict[str, Protein], binder: str) -> str:
    return ''.join(''.join(binder_one_letter_sequence(protein_complex[name])) for name in binder_copy_chains(protein_complex, binder))

def binder_chain_sequences(protein_complex: dict[str, Protein], binder: str) -> str:
    return '/'.join(''.join(binder_one_letter_sequence(protein_complex[name])) for name in binder_copy_chains(protein_complex, binder))

def sequence_net_charge(sequence: str, ph: float) -> float:
    charge = 1.0 / (1.0 + 10.0 ** (ph - TERMINUS_PKA['amino'])) - 1.0 / (1.0 + 10.0 ** (TERMINUS_PKA['carboxyl'] - ph))
    for amino_acid, pka in SIDE_CHAIN_PKA.items():
        occurrences = sequence.count(amino_acid)
        charge += occurrences * (1.0 / (1.0 + 10.0 ** (ph - pka)) if amino_acid in BASIC_AMINO_ACIDS else -1.0 / (1.0 + 10.0 ** (pka - ph)))
    return charge

def sequence_isoelectric_point(sequence: str) -> float:
    acidic_ph, basic_ph = (0.0, 14.0)
    for _ in range(50):
        middle = (acidic_ph + basic_ph) / 2
        acidic_ph, basic_ph = (middle, basic_ph) if sequence_net_charge(sequence, middle) > 0 else (acidic_ph, middle)
    return (acidic_ph + basic_ph) / 2

def sequence_mass(sequence: str) -> float:
    return (sum(RESIDUE_MASS[amino_acid] for amino_acid in sequence) + WATER_MASS) / 1000.0

def sequence_charge_at_reported_ph(sequence: str) -> float:
    return sequence_net_charge(sequence, REPORTED_PH)

def sequence_cysteine_count(sequence: str) -> float:
    return float(sequence.count('C'))

def binder_sequence_reading(protein_states: ProteinStates, predictions: StructurePredictions, reading, prediction_state: str='complex', binder: str='binder') -> float | None:
    protein_complex = predictions[resolve_prediction_state(predictions, prediction_state)].protein_complex
    sequence = binder_assembly_sequence(protein_complex, binder)
    return float(reading(sequence)) if sequence else None

filter_metric('Binder_Length')(functools.partial(binder_sequence_reading, reading=len))
filter_metric('Binder_Mass_kDa')(functools.partial(binder_sequence_reading, reading=sequence_mass))
filter_metric('Binder_pI')(functools.partial(binder_sequence_reading, reading=sequence_isoelectric_point))
filter_metric('Binder_Net_Charge')(functools.partial(binder_sequence_reading, reading=sequence_charge_at_reported_ph))
filter_metric('Binder_Cysteines')(functools.partial(binder_sequence_reading, reading=sequence_cysteine_count))

@filter_metric('Binder_Extinction')
def binder_extinction_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder') -> float | None:
    protein_complex = predictions[resolve_prediction_state(predictions, prediction_state)].protein_complex
    sequence = binder_assembly_sequence(protein_complex, binder)
    if not sequence:
        return None
    disulfides = binder_disulfide_count_metric(protein_states, predictions, prediction_state=prediction_state, binder=binder)
    return sum(sequence.count(amino_acid) * coefficient for amino_acid, coefficient in AROMATIC_EXTINCTION.items()) + CYSTINE_EXTINCTION * disulfides

@filter_metric('Binder_Free_Cysteines')
def binder_free_cysteine_metric(protein_states: ProteinStates, predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder') -> float | None:
    protein_complex = predictions[resolve_prediction_state(predictions, prediction_state)].protein_complex
    sequence = binder_assembly_sequence(protein_complex, binder)
    if not sequence:
        return None
    return max(0.0, sequence.count('C') - 2.0 * binder_disulfide_count_metric(protein_states, predictions, prediction_state=prediction_state, binder=binder))

def contacted_residue_names(protein: Protein, contact_mask) -> str:
    sequence = binder_one_letter_sequence(protein)
    residue_index = np.asarray(protein.residue_index)
    return ','.join(f'{sequence[position]}{int(residue_index[position])}' for position in np.flatnonzero(np.asarray(contact_mask)))

def contacted_target_residues(protein: Protein, contact_mask, receptor_chain_layout: tuple[tuple[str, int, int], ...]=()) -> str:
    """The epitope chain by chain, each receptor chain numbered as its own structure numbers it rather than as the fused target holds it."""
    if not receptor_chain_layout:
        return contacted_residue_names(protein, contact_mask)
    sequence, residue_index, contacts = binder_one_letter_sequence(protein), np.asarray(protein.residue_index), np.asarray(contact_mask)
    epitope, start = [], 0
    for _label, residue_count, first_residue in receptor_chain_layout:
        stop = min(start + residue_count, len(sequence))
        offset = first_residue - int(residue_index[start])
        epitope.append(','.join(f'{sequence[position]}{int(residue_index[position]) + offset}' for position in range(start, stop) if contacts[position]))
        start = stop
    return '/'.join(epitope)

def design_sequence_report(predictions: StructurePredictions, prediction_state: str='complex', binder: str='binder', target: str='target', cutoff: float=4.0, receptor_chains: dict[str, tuple[tuple[str, int, int], ...]] | None=None) -> dict[str, str]:
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    protein_complex = predictions[prediction_state].protein_complex
    target = resolve_target_chain(protein_complex, target, prediction_state)
    binder_chains = binder_copy_chains(protein_complex, binder)
    binder_contacts, target_contacts = binder_assembly_contact_masks(protein_complex, binder, target, cutoff)
    chain_offsets = np.cumsum([0] + [len(protein_complex[name]) for name in binder_chains])
    binder_contacts = np.asarray(binder_contacts)
    paratope = [contacted_residue_names(protein_complex[name], binder_contacts[start:end]) for name, start, end in zip(binder_chains, chain_offsets[:-1], chain_offsets[1:])]
    return {'Binder_Sequence': binder_chain_sequences(protein_complex, binder),
            'Interface_Binder_Residues': '/'.join(paratope),
            'Interface_Target_Residues': contacted_target_residues(protein_complex[target], target_contacts, (receptor_chains or {}).get(target, ()))}

for _amino_acid in AMINO_ACIDS:
    filter_metric(f'Interface_{_amino_acid}_Count')(functools.partial(interface_amino_acid_count, amino_acid=_amino_acid))

def state_filter_name(name: str, state_name: str, states: list[str], state_dependent: bool=True) -> str:
    return f'{name}.{state_name}' if state_dependent and len(states) > 1 else name

def design_stage_filters(design_settings: 'BinderDesignSettings', protein_states: ProteinStates, stage: str, iptm: bool=True, plddt: bool=True, campaign_filters: dict[str, DesignFilter] | None=None) -> dict[str, DesignFilter]:
    settings = design_settings.settings
    stage_filters = {}
    #read off the resolved states, for disordered-target crops
    detarget_states = {state.name for state in design_settings.prepared_states if state.objective == 'detarget'}
    complex_states = [name for name in protein_states if name != BINDER_ALONE] or [BINDER_ALONE]
    target_states = [name for name in complex_states if name not in detarget_states and name != BINDER_ALONE] or complex_states
    for state_name in complex_states:
        if iptm and state_name != BINDER_ALONE:
            is_detarget = state_name in detarget_states
            threshold = settings.get(f'max_detarget_iptm_{stage}' if is_detarget else f'min_iptm_{stage}')
            entry = settings.get('losses', {}).get('iptm_loss', {})
            bound_metric, required_states = bind_state_metric(iptm_metric, {**entry, 'prediction_state': state_name})
            stage_filters[state_filter_name('i_pTM', state_name, complex_states)] = DesignFilter(bound_metric, None if threshold is None else float(threshold), not is_detarget, required_states, threshold is not None, state_dependencies=required_states)
    if plddt and settings.get(f'min_plddt_{stage}') is not None:
        for target_name in target_states:
            entry = settings.get('losses', {}).get('plddt_loss', {})
            bound_metric, required_states = bind_state_metric(plddt_metric, {**entry, 'params': resolve_binder_role(plddt_metric, entry.get('params', {}), design_settings.designed_binder_chain), 'prediction_state': target_name})
            stage_filters[state_filter_name('pLDDT', target_name, complex_states)] = DesignFilter(bound_metric, float(settings[f'min_plddt_{stage}']), True, required_states, state_dependencies=required_states)
    for name, design_filter in (campaign_filters or {}).items():
        if design_filter.required_states:
            stage_filters[name] = design_filter
            continue
        #a check named for the off-target reads the states the campaign avoids, which is the only place its threshold means anything
        for target_name in sorted(detarget_states) if name.endswith('_detarget') else target_states:
            bound_metric, required_states = bind_state_metric(design_filter.function, {'prediction_state': target_name})
            if design_filter.state_dependencies is not None:
                resolved_deps: frozenset[str] | None = (design_filter.state_dependencies - {ANY_COMPLEX_STATE}) | required_states
            else:
                # Preserve conservative None (requires all states) for manually constructed unattributed custom filters.
                resolved_deps = None
            stage_filters.setdefault(state_filter_name(name, target_name, complex_states, bool(required_states)), design_filter._replace(function=bound_metric, required_states=required_states, state_dependencies=resolved_deps))
    return stage_filters
