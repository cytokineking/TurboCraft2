# Portions Copyright (c) 2026 Martin Pacesa, University of Zurich, and the BindCraft2 contributors (see LICENSES/BindCraft2-SAL.txt).
# Modifications and additions Copyright (c) 2026 Ariax Bio, LLC (see LICENSE).
# SPDX-License-Identifier: LicenseRef-BindCraft2-SAL AND LicenseRef-AriaxBio-SAL-1.2
from bindcraft._engine import cuda as cuda_engine
from bindcraft._engine import metal as metal_engine
import concurrent.futures
import contextlib
import math
import os
import threading
import time
from collections import deque
from collections.abc import Collection
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, jit as _jax_jit
from typing import NamedTuple
from bindcraft.prediction import ProteinPredictor
from bindcraft.filters import ANY_COMPLEX_STATE, _filter_pass_cache, _in_jax_trace, binder_assembly_sequence, binder_chain_sequences, binder_target_contact_masks, paired_cysteine_mask, confidence_stage_filters, design_sequence_report, design_stage_filters, evaluate_design_filters, protomer_identity_fraction, validates_unbound_binder, INTERFACE_PDAE_METRICS
from bindcraft.loss import align_binder_coordinates, binder_copy_chains, chain_atom_coordinates, chain_residue_slices, multidomain_linker_residues, resolve_prediction_state
from bindcraft.protein import StructurePrediction, StructurePredictions, Protein, ResidueFlags, ProteinStates, has_residue_flag, has_resolved_atom, superposed_on_binder, write_structure, BINDER_ALONE
from bindcraft.campaign_log import binder_optimization, candidate_outcome, redesigns_kept, exhausted_redesign_window
from bindcraft.campaign_output import RANKING_METRIC, REFOLD_STAGE, accepted_state_suffixes, append_campaign_metrics, claim_redesigned_sequence, is_redesigned_sequence, ranking_value, record_redesigned_sequence, release_redesigned_sequence, stage_folder, structure_metadata, target_ordered_row, timing_stamp, weighted_target_order
from bindcraft.protein_preparation import frame_holding_target, receptor_chain_layouts, states_holding_the_frame
from bindcraft.settings import BinderDesignSettings, DEFAULT_SETTINGS

_NOT_DESIGN = int(~ResidueFlags.DESIGN)

class ValidatedBinder(NamedTuple):
    predictions: StructurePredictions
    metrics: dict[str, float | None]
    candidate_number: int = 0
    model_metrics: dict[str, dict[str, float]] = {}

class ValidationEnsemble(NamedTuple):
    predictions: StructurePredictions
    model_predictions: dict[str, StructurePredictions]
    failed_confidence: list[str] = []
    out_of_reach: tuple[str, ...] = ()

INDUCED_FIT_DESIGNED_SHARE = 0.25

def induced_fit_mobile_residues(binder: Protein, binder_alone: Protein, rmsd_threshold: float=2.0, shell: int=1, designed_share: float=INDUCED_FIT_DESIGNED_SHARE) -> Array:
    coordinates, mask = chain_atom_coordinates(binder)
    reference_coordinates, reference_mask = chain_atom_coordinates(binder_alone)
    valid_mask = mask * reference_mask
    deviation = jnp.sqrt(jnp.square(align_binder_coordinates(reference_coordinates, coordinates, valid_mask) - coordinates).sum(-1) + 1e-08)
    resolved_residues = valid_mask > 0
    mobile_residues = (deviation > rmsd_threshold) & resolved_residues
    for _ in range(int(shell)):
        mobile_residues = mobile_residues | jnp.roll(mobile_residues, 1).at[0].set(False) | jnp.roll(mobile_residues, -1).at[-1].set(False)
    mobile_residues = mobile_residues & resolved_residues
    resolved_count = int(resolved_residues.sum())
    held_ceiling = resolved_count - int(designed_share * resolved_count)
    mobile_count = int(mobile_residues.sum())
    if mobile_count > held_ceiling:
        released = jnp.argsort(jnp.where(mobile_residues, deviation, jnp.inf))[:mobile_count - held_ceiling]
        mobile_residues = mobile_residues.at[released].set(False)
    return mobile_residues

def _has_jax_tracer(*values) -> bool:
    for v in values:
        if isinstance(v, jax.core.Tracer):
            return True
        if isinstance(v, Protein):
            if any(
                isinstance(f, jax.core.Tracer)
                for f in (v.sequence, v.atoms, v.atom_mask, v.flags, v.residue_index)
            ):
                return True
        elif isinstance(v, dict):
            if _has_jax_tracer(*v.values()):
                return True
        elif isinstance(v, (tuple, list)):
            if _has_jax_tracer(*v):
                return True
    return False


def _has_jax_array(*values) -> bool:
    for v in values:
        if isinstance(v, Array):
            return True
        if isinstance(v, Protein):
            if any(
                isinstance(f, Array)
                for f in (v.sequence, v.atoms, v.atom_mask, v.flags, v.residue_index)
            ):
                return True
        elif isinstance(v, dict):
            if _has_jax_array(*v.values()):
                return True
        elif isinstance(v, (tuple, list)):
            if _has_jax_array(*v):
                return True
    return False


def _is_concrete_device_array(value) -> bool:
    return isinstance(value, Array) and not isinstance(value, jax.core.Tracer)


def imposed_residues(settings: dict, protein_complex: dict[str, Protein], binder: str, chain: str, target: str, binder_alone: Protein | None=None, design_pae: Array | None=None, trajectory_seed: int=0, cutoff: float=4.0, report: bool=False, *, _use_np: bool | None=None) -> np.ndarray | Array:
    """The residues of one binder chain imposed on the ProteinMPNN output, read off the settings."""
    in_trace = _in_jax_trace()
    use_np = not in_trace and (
        not _has_jax_tracer(protein_complex, binder_alone, design_pae, cutoff)
        if _use_np is None
        else bool(_use_np)
    )
    held: np.ndarray | Array = np.zeros(len(protein_complex[chain]), dtype=bool) if use_np else jnp.zeros(len(protein_complex[chain]), dtype=bool)

    def _combine_mask(cur_held, raw_mask):
        nonlocal use_np
        if use_np and _has_jax_tracer(raw_mask):
            use_np = False
            cur_held = jnp.asarray(cur_held, dtype=bool)
        if use_np:
            return cur_held | np.asarray(raw_mask, dtype=bool)
        return cur_held | jnp.asarray(raw_mask, dtype=bool)

    induced_fit = None

    if binder_alone is not None: #induced fit case: hold what moves between the two states
        raw_if = induced_fit_mobile_residues(protein_complex[chain], binder_alone, float(settings.get('induced_fit_mpnn_threshold', 2.0)), int(settings.get('induced_fit_mpnn_shell', 1)), float(settings.get('induced_fit_mpnn_designed_share', INDUCED_FIT_DESIGNED_SHARE)))
        if use_np and _has_jax_tracer(raw_if):
            use_np = False
            held = jnp.asarray(held, dtype=bool)
        induced_fit = np.asarray(raw_if, dtype=bool) if use_np else raw_if
        held = held | induced_fit

    if not settings.get('redesign_interface', DEFAULT_SETTINGS['redesign_interface']) or induced_fit is not None:
        raw_cm = binder_target_contact_masks(protein_complex[chain], protein_complex[target], cutoff)[0]
        held = _combine_mask(held, raw_cm)

    if settings.get('binder_scaffold'): #fold conditioning case: hold the scaffold framework
        if use_np and not _has_jax_tracer(protein_complex[chain].flags):
            raw_sc = (np.asarray(protein_complex[chain].flags) & int(ResidueFlags.TEMPLATE)) != 0
            held = held | raw_sc
        else:
            held = _combine_mask(held, has_residue_flag(protein_complex[chain].flags, ResidueFlags.TEMPLATE))

    if design_pae is not None and settings.get('weights_multidomain') and settings.get('mpnn_fix_linker', True):
        span = chain_residue_slices(protein_complex)[chain] #multi-domain case: hold the inter-domain linker
        raw_lk = multidomain_linker_residues(settings, protein_complex[chain], design_pae[span, span], trajectory_seed)
        held = _combine_mask(held, raw_lk)

    if settings.get('weights_disulfide'): #disulfide staple case: hold the pair Binder_Disulfides counts
        raw_ds = paired_cysteine_mask(protein_complex, binder, chain, float(settings.get('disulfide_distance', 3.8)), sequence_separation=int(settings.get('disulfide_sequence_separation', 3)))
        held = _combine_mask(held, raw_ds)

    if report and not in_trace:
        print(f'ProteinMPNN: holding {int(held.sum())} of {len(protein_complex[chain])} residue(s) of chain {chain}', flush=True)
    return held

def mark_redesign_residues(protein_complex: dict[str, Protein], binder: str, target: str, settings: dict, cutoff: float=4.0, multi_chain_binder: tuple[str, ...]=(), report: bool=False, report_sink: list[tuple[str, int | Array, int]] | None=None, **trajectory) -> dict[str, Protein]:
    in_trace = _in_jax_trace()
    use_np = (not in_trace) and (not _has_jax_tracer(protein_complex, cutoff, trajectory))
    redesign_complex = dict(protein_complex)
    if use_np:
        target_flags_np = np.asarray(protein_complex[target].flags)
        redesign_complex[target] = protein_complex[target].replace(flags=(target_flags_np & _NOT_DESIGN).astype(np.uint8))
    else:
        redesign_complex[target] = protein_complex[target].replace(flags=(protein_complex[target].flags & _NOT_DESIGN).astype(jnp.uint8))
    binder_names = binder_copy_chains(protein_complex, binder)
    held_residue_masks: dict[str, np.ndarray | Array] = {}
    cpu_dev = _cpu_default_device() if use_np and not _has_jax_array(protein_complex, cutoff, trajectory) else None
    with jax.default_device(cpu_dev) if cpu_dev is not None else contextlib.nullcontext():
        for name in binder_names:
            raw_mask = imposed_residues(
                settings, protein_complex, binder, name, target,
                cutoff=cutoff, report=False, _use_np=use_np, **trajectory,
            )
            if use_np and _has_jax_tracer(raw_mask):
                use_np = False
                redesign_complex[target] = protein_complex[target].replace(
                    flags=(protein_complex[target].flags & _NOT_DESIGN).astype(jnp.uint8)
                )
                held_residue_masks = {k: jnp.asarray(v, dtype=bool) for k, v in held_residue_masks.items()}
            held_residue_masks[name] = np.asarray(raw_mask, dtype=bool) if use_np else raw_mask
    if report and binder_names:
        if use_np:
            pending_items = [(name, int(held_residue_masks[name].sum()), len(protein_complex[name])) for name in binder_names]
            if report_sink is not None:
                report_sink.extend(pending_items)
            else:
                for name, held_count, total_len in pending_items:
                    print(f'ProteinMPNN: holding {held_count} of {total_len} residue(s) of chain {name}', flush=True)
        else:
            if not in_trace:
                pending_tr = [(name, held_residue_masks[name].sum(), len(protein_complex[name])) for name in binder_names]
                if report_sink is not None:
                    report_sink.extend(pending_tr)
                else:
                    counts = jax.device_get([item[1] for item in pending_tr])
                    for (name, _sym, total_len), held_count in zip(pending_tr, counts):
                        print(f'ProteinMPNN: holding {int(held_count)} of {total_len} residue(s) of chain {name}', flush=True)
    if multi_chain_binder:
        if use_np:
            tied_residues = np.stack([held_residue_masks[name] for name in multi_chain_binder]).any(axis=0)
        else:
            tied_residues = jnp.stack([held_residue_masks[name] for name in multi_chain_binder]).any(0)
        held_residue_masks.update({name: tied_residues for name in multi_chain_binder})
    for name, held_residues in held_residue_masks.items():
        if use_np and not _has_jax_tracer(held_residues, protein_complex[name].flags):
            chain_flags_np = np.asarray(protein_complex[name].flags)
            redesign_residue_flags = np.where(held_residues, chain_flags_np & _NOT_DESIGN, chain_flags_np | int(ResidueFlags.DESIGN))
            redesign_complex[name] = protein_complex[name].replace(flags=redesign_residue_flags.astype(np.uint8))
        else:
            redesign_residue_flags = jnp.where(held_residues, protein_complex[name].flags & _NOT_DESIGN, protein_complex[name].flags | int(ResidueFlags.DESIGN))
            redesign_complex[name] = protein_complex[name].replace(flags=redesign_residue_flags.astype(jnp.uint8))
    return redesign_complex

#for oligomers
def share_binder_chain_sequences(protein_complex: dict[str, Protein], binder: str, multi_chain_binder: tuple[str, ...]=()) -> dict[str, Protein]:
    return {name: protein.replace(sequence=protein_complex[binder].sequence) if name in multi_chain_binder and name != binder else protein for name, protein in protein_complex.items()}

#pick which target MPNN sees, for multitargeting
def redesign_target_chain(protein_complex: dict[str, Protein], binder: str) -> str:
    return next(name for name in sorted(protein_complex) if name not in binder_copy_chains(protein_complex, binder))

def prepare_multitarget_redesign(target_states: ProteinStates, binder: str, settings: dict, cutoff: float=4.0, multi_chain_binder: tuple[str, ...]=(), report: bool=False, **trajectory) -> ProteinStates:
    if not target_states:
        return {}
    if (not _in_jax_trace()) and any((not has_resolved_atom(protein_complex[binder].atom_mask, 'CA').any() for protein_complex in target_states.values())):
        raise ValueError(f'Multitarget redesign needs the predicted complex of every positive target; the {binder!r} chain it was given has no backbone')
    redesign_states = {name: mark_redesign_residues(protein_complex, binder, redesign_target_chain(protein_complex, binder), settings, cutoff, multi_chain_binder, report, **trajectory) for name, protein_complex in target_states.items()}
    shared_chains = set.intersection(*(set(protein_complex) for protein_complex in redesign_states.values()))
    first_complex = next(iter(redesign_states.values()))
    binder_chains = set(binder_copy_chains(first_complex, binder)) | set(multi_chain_binder)
    tie_groups: list[tuple[str, ...]] = []
    covered: set[str] = set()
    if multi_chain_binder:
        symmetric_group = tuple(dict.fromkeys(name for name in multi_chain_binder if name in shared_chains))
        if symmetric_group:
            tie_groups.append(symmetric_group)
            covered.update(symmetric_group)
    for name in sorted(shared_chains & binder_chains):
        if name not in covered:
            tie_groups.append((name,))
    for group in tie_groups:
        lengths = {
            (state_name, chain_name): len(protein_complex[chain_name])
            for state_name, protein_complex in redesign_states.items()
            for chain_name in group
        }
        if len(set(lengths.values())) > 1:
            raise ValueError(f'Multitarget redesign tied chains {group} have mismatched lengths: {lengths}')
        group_length = next(iter(lengths.values()))
        use_np = (not _in_jax_trace()) and (not _has_jax_tracer(redesign_states))
        if use_np:
            union_of_held = np.zeros(group_length, dtype=bool)
            for protein_complex in redesign_states.values():
                for chain_name in group:
                    union_of_held |= np.logical_not((np.asarray(protein_complex[chain_name].flags) & int(ResidueFlags.DESIGN)) != 0)
            for protein_complex in redesign_states.values():
                for chain_name in group:
                    flags_np = np.asarray(protein_complex[chain_name].flags)
                    chain_flags = np.where(union_of_held, flags_np & _NOT_DESIGN, flags_np | int(ResidueFlags.DESIGN))
                    protein_complex[chain_name] = protein_complex[chain_name].replace(flags=chain_flags.astype(np.uint8))
        else:
            union_of_held = jnp.zeros(group_length, dtype=bool)
            for protein_complex in redesign_states.values():
                for chain_name in group:
                    union_of_held |= jnp.logical_not(has_residue_flag(protein_complex[chain_name].flags, ResidueFlags.DESIGN))
            for protein_complex in redesign_states.values():
                for chain_name in group:
                    chain_flags = jnp.where(union_of_held, protein_complex[chain_name].flags & _NOT_DESIGN, protein_complex[chain_name].flags | int(ResidueFlags.DESIGN))
                    protein_complex[chain_name] = protein_complex[chain_name].replace(flags=chain_flags.astype(jnp.uint8))
    return redesign_states

def ensemble_mean_predictions(protein_states: ProteinStates, model_predictions: dict[str, StructurePredictions]) -> StructurePredictions:
    # Batch-transfer concrete JAX metric leaves once, skipping any metric group that
    # contains a JAX tracer so weak-type promotion (e.g. BF16 tracer + weak float) is preserved.
    device_leaves: list[Array] = []
    device_pos: dict[int, int] = {}
    state_metric_groups: dict[str, list[tuple[str, list]]] = {}
    state_first_complex: dict[str, dict[str, Protein]] = {}
    for name in protein_states:
        state_outputs = [model_outputs[name] for model_outputs in model_predictions.values() if name in model_outputs]
        if not state_outputs:
            continue
        state_first_complex[name] = state_outputs[0].protein_complex
        metric_names = {metric_name for output in state_outputs for metric_name in output.metrics} - DESIGN_ONLY_METRICS
        groups: list[tuple[str, list]] = []
        for metric_name in metric_names:
            raw_vals = [output.metrics[metric_name] for output in state_outputs if metric_name in output.metrics]
            groups.append((metric_name, raw_vals))
            if not any(isinstance(v, jax.core.Tracer) for v in raw_vals):
                for raw_val in raw_vals:
                    if _is_concrete_device_array(raw_val):
                        obj_id = id(raw_val)
                        if obj_id not in device_pos:
                            device_pos[obj_id] = len(device_leaves)
                            device_leaves.append(raw_val)
        state_metric_groups[name] = groups
    host_leaves = jax.device_get(device_leaves) if device_leaves else []
    host_by_id = {obj_id: host_leaves[idx] for obj_id, idx in device_pos.items()}

    predictions: StructurePredictions = {}
    for name, groups in state_metric_groups.items():
        metrics = {}
        for metric_name, raw_vals in groups:
            if any(isinstance(v, jax.core.Tracer) for v in raw_vals):
                values = raw_vals
            else:
                values = [host_by_id[id(raw)] if id(raw) in host_by_id else raw for raw in raw_vals]
            # Python floats use compensated summation. Keep left-to-right
            # addition for arrays and tracers to preserve dtype promotion.
            if all(type(v) in (int, float) for v in values):
                metrics[metric_name] = sum(values) / len(values)
            else:
                total = values[0]
                for value in values[1:]:
                    total = total + value
                metrics[metric_name] = total / len(values)
        predictions[name] = StructurePrediction(protein_complex=state_first_complex[name], metrics=metrics)
    return predictions

DESIGN_ONLY_METRICS = frozenset({'distogram', 'iptm_per_residue', 'experimentally_resolved_ca'})
REACHABLE_CONFIDENCE_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    'plddt': (0.0, 1.0),
    'ptm': (0.0, 1.0),
    'iptm': (0.0, 1.0),
    'pae': (0.0, None),
}
_PROVED_FILTER_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    'pLDDT': (0.0, 1.0),
    'Unbound_Binder_pLDDT': (0.0, 1.0),
    'Target_pLDDT': (0.0, 1.0),
    'pTM': (0.0, 1.0),
    'i_pTM': (0.0, 1.0),
    'i_pTM_detarget': (0.0, 1.0),
    'i_pAE': (0.0, None),
    'i_pAE_detarget': (0.0, None),
}

def _evaluable_filters(filters: dict, available_states: Collection[str], all_states: Collection[str] | None=None) -> dict:
    """Select only filters whose explicit state dependencies are guaranteed present in available_states."""
    if not filters:
        return {}
    available = set(available_states)
    all_state_set = set(all_states) if all_states is not None else None
    has_all_states = all_state_set is not None and all_state_set <= available
    has_complex_state = any(state != BINDER_ALONE for state in available)
    evaluable = {}
    for name, design_filter in filters.items():
        deps = getattr(design_filter, 'state_dependencies', None)
        if deps is None:
            # Unknown/custom filter without explicit state_dependencies metadata: fail safe to requiring all states.
            if has_all_states:
                evaluable[name] = design_filter
            continue
        needs_any_complex = ANY_COMPLEX_STATE in deps
        concrete = deps - {ANY_COMPLEX_STATE}
        if needs_any_complex:
            if all_states is not None and all_state_set is not None:
                target = 'complex' if 'complex' in all_state_set else next((s for s in all_states if s != BINDER_ALONE), None)
                if target is None:
                    continue
                concrete = concrete | {target}
            elif not has_complex_state:
                continue
        if concrete <= available:
            evaluable[name] = design_filter
    return evaluable

def _select_primary_validation_state(protein_states: ProteinStates, stage_filters: dict, confidence_filters: dict, primary_state: str | None=None) -> str | None:
    if primary_state is not None and primary_state in protein_states and primary_state != BINDER_ALONE:
        return primary_state
    non_monomer_states = [name for name in protein_states if name != BINDER_ALONE]
    if not non_monomer_states:
        return None
    if len(non_monomer_states) == 1:
        return non_monomer_states[0]
    for state_name in non_monomer_states:
        state_conf = _evaluable_filters(confidence_filters, {state_name}, protein_states)
        if any(design_filter.higher and design_filter.threshold is not None for design_filter in state_conf.values()):
            return state_name
    for state_name in non_monomer_states:
        state_stage = _evaluable_filters(stage_filters, {state_name}, protein_states)
        if any(not name.partition('.')[0].endswith('_detarget') and (design_filter.threshold is not None or design_filter.mandatory) for name, design_filter in state_stage.items()):
            return state_name
    for state_name in non_monomer_states:
        if _evaluable_filters(stage_filters, {state_name}, protein_states):
            return state_name
    return non_monomer_states[0]

_PROVED_FILTER_METRICS: dict[str, str] = {
    'pLDDT': 'plddt',
    'Unbound_Binder_pLDDT': 'plddt',
    'Target_pLDDT': 'plddt',
    'pTM': 'ptm',
    'i_pTM': 'iptm',
    'i_pTM_detarget': 'iptm',
    'i_pAE': 'pae',
    'i_pAE_detarget': 'pae',
}

@_jax_jit
def _reachable_affine(total: Array, offset: float, denom: float) -> Array:
    return (total + offset) / denom

def _bounded_metric_names(bounded: dict) -> frozenset[str] | None:
    needed: set[str] = set()
    for name in bounded:
        metric = _PROVED_FILTER_METRICS.get(name.partition('.')[0])
        if metric is None:
            return None
        needed.add(metric)
    return frozenset(needed)

def _bounded_state_names(bounded: dict) -> frozenset[str] | None:
    if not bounded or not all(design_filter.required_states for design_filter in bounded.values()):
        return None
    return frozenset().union(*(design_filter.required_states for design_filter in bounded.values()))

def _is_host_scalar_f32_safe(value) -> bool:
    """Return True only for materialized 0D host scalars that stay FP32 in ensemble_mean_predictions.

    Excludes Python ``float`` and ``np.float64`` so host float64 scores are averaged in
    float64 matching ``ensemble_mean_predictions`` without silent FP32 rounding rejections.
    """
    if isinstance(value, Array):
        return False
    if isinstance(value, (int, np.bool_, np.integer, np.float32)):
        return True
    return (
        isinstance(value, np.ndarray)
        and value.ndim == 0
        and (
            value.dtype in (np.bool_, np.float32)
            or np.issubdtype(value.dtype, np.integer)
        )
    )

def _sum_host_scalars_f32(values: list) -> np.float32:
    total = np.float32(values[0])
    for value in values[1:]:
        total = np.float32(total + np.float32(value))
    return total

def best_reachable_ensemble(
    model_predictions: dict[str, StructurePredictions],
    model_count: int,
    higher: bool,
    metric_names: Collection[str] | None = None,
    state_names: Collection[str] | None = None,
) -> StructurePredictions:
    folded = list(model_predictions.values())
    if not folded:
        return {}
    allowed_metrics = None if metric_names is None else set(metric_names)
    allowed_states = None if state_names is None else set(state_names)
    x64_enabled = bool(getattr(jax.config, 'jax_enable_x64', False))
    predictions: StructurePredictions = {}
    for name in folded[0]:
        if allowed_states is not None and name not in allowed_states:
            continue
        state_outputs = [model_outputs[name] for model_outputs in folded if name in model_outputs]
        available = {metric_name for output in state_outputs for metric_name in output.metrics} - DESIGN_ONLY_METRICS
        if allowed_metrics is not None:
            available &= allowed_metrics
        metrics = {}
        for metric_name in available:
            values = [output.metrics[metric_name] for output in state_outputs if metric_name in output.metrics]
            bounds = REACHABLE_CONFIDENCE_BOUNDS.get(metric_name)
            proved_bound = (bounds[1] if higher else bounds[0]) if bounds else None
            remaining = model_count - len(values)
            use_host_f32 = (not x64_enabled) and all(_is_host_scalar_f32_safe(value) for value in values)
            if remaining == 0 or proved_bound == 0.0:
                if use_host_f32:
                    metrics[metric_name] = np.float32(_sum_host_scalars_f32(values) / np.float32(model_count))
                else:
                    total = values[0]
                    for value in values[1:]:
                        total = total + value
                    metrics[metric_name] = total / model_count
            elif proved_bound is None:
                if use_host_f32:
                    total_f32 = _sum_host_scalars_f32(values)
                    best_f32 = np.float32(total_f32 / np.float32(len(values)))
                    metrics[metric_name] = np.float32(
                        np.float32(total_f32 + np.float32(np.float32(remaining) * best_f32)) / np.float32(model_count)
                    )
                else:
                    total = values[0]
                    for value in values[1:]:
                        total = total + value
                    best = total / len(values)
                    metrics[metric_name] = (total + remaining * best) / model_count
            else:
                if use_host_f32:
                    total_f32 = _sum_host_scalars_f32(values)
                    offset_f32 = np.float32(float(remaining * proved_bound))
                    metrics[metric_name] = np.float32(np.float32(total_f32 + offset_f32) / np.float32(model_count))
                else:
                    total = values[0]
                    for value in values[1:]:
                        total = total + value
                    offset = float(remaining * proved_bound)
                    metrics[metric_name] = _reachable_affine(total, offset, float(model_count)) if isinstance(total, Array) else ((total + offset) / model_count)
        predictions[name] = StructurePrediction(protein_complex=state_outputs[0].protein_complex, metrics=metrics)
    return predictions

def _filter_has_proved_bound(filter_name: str, higher: bool) -> bool:
    bounds = _PROVED_FILTER_BOUNDS.get(filter_name.partition('.')[0])
    if bounds is None:
        return False
    return (bounds[1] if higher else bounds[0]) is not None

def _filter_can_reject_finite(filter_name: str, design_filter) -> bool:
    """Return False when a filter's threshold cannot reject any finite value within proved bounds."""
    threshold = design_filter.threshold
    if threshold is None:
        return False
    if math.isnan(threshold):
        return True
    if math.isinf(threshold):
        return (threshold > 0) if design_filter.higher else (threshold < 0)
    bounds = _PROVED_FILTER_BOUNDS.get(filter_name.partition('.')[0])
    if bounds is None:
        return True
    lower, upper = bounds
    if design_filter.higher:
        return lower is None or threshold > lower
    return upper is None or threshold < upper

def _pruning_oor_filters(stage_filters: dict | None, already_checked_conf: dict) -> dict:
    """Return proved-bound filters that can still fail after ``already_checked_conf`` passed."""
    if not stage_filters:
        return {}
    pruning: dict = {}
    for name, design_filter in stage_filters.items():
        if not _filter_has_proved_bound(name, design_filter.higher):
            continue
        if not _filter_can_reject_finite(name, design_filter):
            continue
        # Any higher=True proved-bound filter that already passed per-model in confidence checks
        # mathematically satisfies best_reachable >= threshold whenever threshold <= upper_bound.
        if design_filter.higher and name in already_checked_conf:
            bounds = _PROVED_FILTER_BOUNDS.get(name.partition('.')[0])
            if bounds is not None and bounds[1] is not None and design_filter.threshold <= bounds[1]:
                continue
        pruning[name] = design_filter
    return pruning

def _build_cascade_plan(
    protein_states: ProteinStates,
    stage_filters: dict | None,
    *,
    primary_state: str | None = None,
    fast_on: bool = False,
) -> tuple[str | None, dict, dict, dict, dict, dict]:
    """Compute identical cascade state and filter partitions for serial and batched validation."""
    confidence_filters = confidence_stage_filters(stage_filters) if stage_filters else {}
    if stage_filters is not None and len(protein_states) > 1 and fast_on:
        candidate_primary = _select_primary_validation_state(protein_states, stage_filters, confidence_filters, primary_state=primary_state)
        if candidate_primary is not None:
            raw_primary_conf = _evaluable_filters(confidence_filters, {candidate_primary}, protein_states)
            raw_primary_stage = _evaluable_filters(stage_filters, {candidate_primary}, protein_states)
            pruning_primary_conf = {
                name: df for name, df in raw_primary_conf.items()
                if _filter_can_reject_finite(name, df)
            }
            primary_oor = _pruning_oor_filters(raw_primary_stage, pruning_primary_conf)
            if pruning_primary_conf or primary_oor:
                remaining_conf = {name: df for name, df in confidence_filters.items() if name not in pruning_primary_conf}
                remaining_stage = {name: df for name, df in stage_filters.items() if name not in raw_primary_stage}
                remaining_oor = _pruning_oor_filters(remaining_stage, remaining_conf)
                return candidate_primary, pruning_primary_conf, primary_oor, remaining_conf, remaining_oor, confidence_filters
    remaining_oor = _pruning_oor_filters(stage_filters, confidence_filters)
    return None, {}, {}, confidence_filters, remaining_oor, confidence_filters

def checks_out_of_reach(stage_filters: dict, protein_states: ProteinStates, model_predictions: dict[str, StructurePredictions], model_count: int) -> list[str]:
    out_of_reach: list[str] = []
    for higher in (True, False):
        bounded = {
            name: design_filter
            for name, design_filter in stage_filters.items()
            if design_filter.threshold is not None and design_filter.higher == higher and _filter_has_proved_bound(name, higher)
        }
        if not bounded:
            continue
        reachable = best_reachable_ensemble(
            model_predictions,
            model_count,
            higher,
            metric_names=_bounded_metric_names(bounded),
            state_names=_bounded_state_names(bounded),
        )
        failed = evaluate_design_filters(bounded, protein_states, reachable)[0]
        out_of_reach += [] if failed is True else list(failed)
    return out_of_reach

def _predict_validation_states(structure_predictor: ProteinPredictor, protein_states: ProteinStates, model_name: str) -> StructurePredictions:
    """Predict validation states, routing eligible ``N >= min_len`` complexes to ``cf-af2`` when available."""
    if bool(getattr(structure_predictor, 'is_validation', False)) and bool(getattr(structure_predictor, 'fast_kernels', True)):
        from bindcraft import _cfaf2_validator

        if _cfaf2_validator.cfaf2_enabled(model_name):
            preds: StructurePredictions = {}
            jax_states: ProteinStates = {}
            for st_name, comp in protein_states.items():
                cf_pred = _cfaf2_validator.try_predict_complex_cfaf2(structure_predictor, comp, model_name)
                if cf_pred is not None:
                    preds[st_name] = cf_pred
                else:
                    jax_states[st_name] = comp
            if jax_states:
                preds.update(structure_predictor.predict(jax_states, model=model_name))
            return {st_name: preds[st_name] for st_name in protein_states if st_name in preds}
        from bindcraft import _tpu_val_template
        from bindcraft._engine import tpu
        if tpu.is_tpu_backend():
            preds = {}
            fallback_states: ProteinStates = {}
            for st_name, comp in protein_states.items():
                hoisted_pred = _tpu_val_template.try_predict_complex_with_hoisted_template(
                    structure_predictor, comp, model_name, dropout=bool(getattr(structure_predictor, 'dropout', False))
                )
                if hoisted_pred is not None:
                    preds[st_name] = hoisted_pred
                else:
                    fallback_states[st_name] = comp
            if fallback_states:
                preds.update(structure_predictor.predict(fallback_states, model=model_name))
            return {st_name: preds[st_name] for st_name in protein_states if st_name in preds}
    return dict(structure_predictor.predict(protein_states, model=model_name))


def predict_validation_ensemble(structure_predictor: ProteinPredictor, protein_states: ProteinStates, models: tuple[str, ...], stage_filters: dict | None=None, *, primary_state: str | None=None) -> ValidationEnsemble:
    from bindcraft.af import accel
    cascade_state, primary_conf_filters, primary_oor_filters, remaining_conf_filters, remaining_oor_filters, confidence_filters = _build_cascade_plan(
        protein_states, stage_filters, primary_state=primary_state, fast_on=accel.fast_kernels_enabled()
    )

    model_predictions: dict[str, StructurePredictions] = {}
    for model_number, model_name in enumerate(models, start=1):
        if cascade_state is not None:
            primary_protein_states = {cascade_state: protein_states[cascade_state]}
            state_preds = _predict_validation_states(structure_predictor, primary_protein_states, model_name)
            model_predictions[model_name] = state_preds
            if primary_conf_filters:
                failed = evaluate_design_filters(primary_conf_filters, primary_protein_states, state_preds)[0]
                if failed is not True:
                    return ValidationEnsemble(ensemble_mean_predictions(protein_states, model_predictions), model_predictions, list(failed))
            if primary_oor_filters:
                primary_model_preds = {m: {cascade_state: preds[cascade_state]} for m, preds in model_predictions.items() if cascade_state in preds}
                out_of_reach = checks_out_of_reach(primary_oor_filters, primary_protein_states, primary_model_preds, len(models))
                if out_of_reach:
                    return ValidationEnsemble(ensemble_mean_predictions(protein_states, model_predictions), model_predictions, [], tuple(out_of_reach))
            remaining_states = {name: state for name, state in protein_states.items() if name not in state_preds}
            if remaining_states:
                merged_preds = {**state_preds, **_predict_validation_states(structure_predictor, remaining_states, model_name)}
                model_predictions[model_name] = {name: merged_preds[name] for name in protein_states if name in merged_preds}
            failed = evaluate_design_filters(remaining_conf_filters, protein_states, model_predictions[model_name])[0] if remaining_conf_filters else True
        else:
            model_predictions[model_name] = _predict_validation_states(structure_predictor, protein_states, model_name)
            failed = evaluate_design_filters(confidence_filters, protein_states, model_predictions[model_name])[0] if confidence_filters else True
        if failed is not True:
            return ValidationEnsemble(ensemble_mean_predictions(protein_states, model_predictions), model_predictions, list(failed))
        if remaining_oor_filters and model_number < len(models):
            out_of_reach = checks_out_of_reach(remaining_oor_filters, protein_states, model_predictions, len(models))
            if out_of_reach:
                return ValidationEnsemble(ensemble_mean_predictions(protein_states, model_predictions), model_predictions, [], tuple(out_of_reach))
    return ValidationEnsemble(ensemble_mean_predictions(protein_states, model_predictions), model_predictions, [])

def predict_validation_ensembles_batched(
    structure_predictor: ProteinPredictor,
    candidate_states: list[ProteinStates],
    models: tuple[str, ...],
    candidate_stage_filters: list[dict | None] | None = None,
    *,
    primary_state: str | None = None,
    batch_width: int | None = None,
    max_batch_cap: int | None = None,
    keys: list[Array] | None = None,
    allow_pad_to_compiled: bool = False,
    out_timings: list[float] | None = None,
    on_candidate_done=None,
) -> tuple[list[ValidationEnsemble], list[int]]:
    """Run T-batched candidate validation across ``candidate_states`` preserving exact cascade semantics.

    Returns ``(ensembles, model_state_call_counts)`` aligned 1:1 with ``candidate_states``:
      1. Runs ``primary_state`` (e.g. complex) in batch across active cascade candidates for each model.
      2. Evaluates ``primary_conf_filters`` and ``primary_oor_filters`` (``checks_out_of_reach``)
         independently per candidate; rejects immediately so failed candidates skip ``binder_alone``
         and all subsequent models.
      3. Runs remaining states (e.g. ``binder_alone``) in batch strictly across surviving candidates.
      4. Runs non-cascade candidates grouped by state name with zero mid-model filter sync.
      5. Evaluates remaining / full confidence and out-of-reach filters independently per candidate.

    When ``out_timings`` is supplied, it is populated in-place with synchronized
    per-candidate elapsed seconds across each candidate's actual complex and
    monomer batches (so e.g. 710 ms complex calls and 35 ms monomer calls are
    attributed proportionally to real compute rather than raw call count).
    """
    from bindcraft import _metal_batched_val
    from bindcraft.af import accel

    n = len(candidate_states)
    if keys is not None and len(keys) != n:
        raise ValueError(f'Expected {n} PRNG keys to match candidate_states, got {len(keys)}.')
    if n == 0:
        if out_timings is not None:
            out_timings[:] = []
        return [], []
    if n == 1:
        sf0 = candidate_stage_filters[0] if candidate_stage_filters else None
        had_key = hasattr(structure_predictor, 'key')
        saved_key = getattr(structure_predictor, 'key', None)
        t0 = time.perf_counter()
        try:
            if keys is not None and had_key:
                structure_predictor.key = keys[0]
            ens0 = predict_validation_ensemble(structure_predictor, candidate_states[0], models, sf0, primary_state=primary_state)
        finally:
            if keys is not None and had_key:
                structure_predictor.key = saved_key
        dt0 = time.perf_counter() - t0
        calls0 = sum(len(mp) for mp in ens0.model_predictions.values())
        if on_candidate_done is not None:
            on_candidate_done(0, ens0.model_predictions, ens0.failed_confidence, ens0.out_of_reach)
        if out_timings is not None:
            out_timings[:] = [dt0]
        return [ens0], [calls0]

    fast_on = accel.fast_kernels_enabled()
    from bindcraft._engine import tpu
    use_tpu = fast_on and tpu.is_tpu_backend()
    model_preds: list[dict[str, StructurePredictions]] = [{} for _ in range(n)]
    failed_conf: list[list[str]] = [[] for _ in range(n)]
    out_of_reach_res: list[tuple[str, ...]] = [() for _ in range(n)]
    active: list[bool] = [True] * n
    call_counts: list[int] = [0] * n
    call_times: list[float] = [0.0] * n

    plans = [
        _build_cascade_plan(
            candidate_states[i],
            candidate_stage_filters[i] if candidate_stage_filters else None,
            primary_state=primary_state,
            fast_on=fast_on,
        )
        for i in range(n)
    ]

    def _run_state_batch(st_name: str, idxs: list[int], model_name: str) -> dict[int, object]:
        if not idxs:
            return {}
        complexes = [candidate_states[idx][st_name] for idx in idxs]
        batch_keys = [keys[idx] for idx in idxs] if keys is not None else None
        t0 = time.perf_counter()
        if use_tpu:
            from bindcraft import _tpu_val_batch
            preds = _tpu_val_batch.batched_predict_candidates(
                structure_predictor, complexes, model_name, is_binder_alone=st_name == BINDER_ALONE)
        else:
            preds = _metal_batched_val.batched_predict_candidates(
                structure_predictor,
                complexes,
                model_name,
                batch_size=batch_width,
                keys=batch_keys,
                max_batch_cap=max_batch_cap,
                allow_pad_to_compiled=allow_pad_to_compiled,
            )
        if preds:
            last_metrics = getattr(preds[-1], "metrics", None)
            if last_metrics is not None:
                jax.block_until_ready(last_metrics)
        per_idx_dt = (time.perf_counter() - t0) / len(idxs)
        for idx in idxs:
            call_counts[idx] += 1
            call_times[idx] += per_idx_dt
        return dict(zip(idxs, preds))

    for model_number, model_name in enumerate(models, start=1):
        live_idxs = [i for i in range(n) if active[i]]
        if not live_idxs:
            break

        primary_by_state: dict[str, list[int]] = {}
        non_cascade_by_state: dict[str, list[int]] = {}
        for i in live_idxs:
            c_state = plans[i][0]
            if c_state is not None:
                primary_by_state.setdefault(c_state, []).append(i)
            else:
                for st_name in candidate_states[i]:
                    non_cascade_by_state.setdefault(st_name, []).append(i)

        # Phase 1: primary state across cascade-eligible active candidates.
        for st_name, idxs in primary_by_state.items():
            st_preds = _run_state_batch(st_name, idxs, model_name)
            for i in idxs:
                model_preds[i][model_name] = {st_name: st_preds[i]}
                _, p_conf_f, p_oor_f, _, _, _ = plans[i]
                p_only_states = {st_name: candidate_states[i][st_name]}
                p_only_preds = {st_name: st_preds[i]}
                if p_conf_f:
                    failed = evaluate_design_filters(p_conf_f, p_only_states, p_only_preds)[0]
                    if failed is not True:
                        failed_conf[i] = list(failed)
                        active[i] = False
                        if on_candidate_done is not None:
                            on_candidate_done(i, model_preds[i], failed_conf[i], out_of_reach_res[i])
                        continue
                if p_oor_f:
                    p_model_preds = {m: {st_name: ps[st_name]} for m, ps in model_preds[i].items() if st_name in ps}
                    oor = checks_out_of_reach(p_oor_f, p_only_states, p_model_preds, len(models))
                    if oor:
                        out_of_reach_res[i] = tuple(oor)
                        active[i] = False
                        if on_candidate_done is not None:
                            on_candidate_done(i, model_preds[i], failed_conf[i], out_of_reach_res[i])

        # Phase 2: remaining states strictly for surviving cascade candidates.
        rem_by_state: dict[str, list[int]] = {}
        for i in live_idxs:
            if not active[i]:
                continue
            c_state = plans[i][0]
            if c_state is not None:
                for st_name in candidate_states[i]:
                    if st_name != c_state:
                        rem_by_state.setdefault(st_name, []).append(i)

        for st_name, idxs in rem_by_state.items():
            st_preds = _run_state_batch(st_name, idxs, model_name)
            for i in idxs:
                model_preds[i][model_name][st_name] = st_preds[i]

        # Non-cascade candidates (e.g. single-state or relaxed-filter runs) grouped by state name.
        for st_name, idxs in non_cascade_by_state.items():
            st_preds = _run_state_batch(st_name, idxs, model_name)
            for i in idxs:
                model_preds[i].setdefault(model_name, {})[st_name] = st_preds[i]

        # Restore exact protein_states key order and evaluate remaining / full filters per candidate.
        for i in live_idxs:
            if not active[i]:
                continue
            p_states = candidate_states[i]
            ordered = {st_name: model_preds[i][model_name][st_name] for st_name in p_states if st_name in model_preds[i][model_name]}
            model_preds[i][model_name] = ordered
            c_state, _, _, r_conf_f, r_oor_f, full_conf_f = plans[i]
            eff_conf = r_conf_f if c_state is not None else full_conf_f
            failed = evaluate_design_filters(eff_conf, p_states, ordered)[0] if eff_conf else True
            if failed is not True:
                failed_conf[i] = list(failed)
                active[i] = False
                if on_candidate_done is not None:
                    on_candidate_done(i, model_preds[i], failed_conf[i], out_of_reach_res[i])
                continue
            if r_oor_f and model_number < len(models):
                oor = checks_out_of_reach(r_oor_f, p_states, model_preds[i], len(models))
                if oor:
                    out_of_reach_res[i] = tuple(oor)
                    active[i] = False
                    if on_candidate_done is not None:
                        on_candidate_done(i, model_preds[i], failed_conf[i], out_of_reach_res[i])
                    continue
            if on_candidate_done is not None and model_number == len(models):
                on_candidate_done(i, model_preds[i], failed_conf[i], out_of_reach_res[i])

    ensembles = [
        ValidationEnsemble(
            ensemble_mean_predictions(candidate_states[i], model_preds[i]),
            model_preds[i],
            failed_conf[i],
            out_of_reach_res[i],
        )
        for i in range(n)
    ]
    if out_timings is not None:
        out_timings[:] = call_times
    return ensembles, call_counts

def per_model_design_scores(stage_filters: dict, protein_states: ProteinStates, model_predictions: dict[str, StructurePredictions], prediction_state: str, binder: str, target: str) -> dict[str, dict[str, float]]:
    scores: dict[str, dict[str, float]] = {}
    with _filter_pass_cache():
        for model_name, predictions in model_predictions.items():
            if set(predictions) < set(protein_states):
                eval_states = {name: state for name, state in protein_states.items() if name in predictions}
                eval_filters = _evaluable_filters(stage_filters, set(predictions), protein_states)
            else:
                eval_states = protein_states
                eval_filters = stage_filters
            scores[model_name] = {
                **evaluate_design_filters(eval_filters, eval_states, predictions)[1],
                **{name: interface_pdae(eval_states, predictions, prediction_state=prediction_state, binder=binder, target=target) for name, interface_pdae in INTERFACE_PDAE_METRICS.items()},
            }
    return scores

def decode_sequence_candidates(mpnn_model: ProteinPredictor, redesign_rotation: ProteinStates, tied_redesign_states: ProteinStates, candidate_count: int) -> list[tuple[str, dict[str, Protein]]]:
    rotation_states = tuple(redesign_rotation)
    states_for_candidates = [rotation_states[index % len(rotation_states)] for index in range(candidate_count)]
    if tied_redesign_states:
        decoded = mpnn_model.predict_tied_candidates(tied_redesign_states, candidate_count)
        return [(state, decoded[index][state].protein_complex) for index, state in enumerate(states_for_candidates)]
    decoded = {
        state: iter(mpnn_model.predict_candidates({state: redesign_rotation[state]}, candidate_count=count))
        for state in rotation_states
        if (count := states_for_candidates.count(state)) > 0
    }
    return [(state, next(decoded[state])[state].protein_complex) for state in states_for_candidates]

class RedesignContext(NamedTuple):
    decode_states: ProteinStates
    joint_decode_states: ProteinStates
    validation_states: ProteinStates
    shared_binder_chains: tuple[str, ...]
    decode_source: str

def prepare_binder_redesign(protein_complex: dict[str, Protein], design_settings: BinderDesignSettings, binder: str, target: str, prediction_state: str, target_states: ProteinStates | None=None, predicted_states: ProteinStates | None=None, multi_chain_binder: tuple[str, ...]=(), binder_alone_complex: dict[str, Protein] | None=None, design_pae: Array | None=None, trajectory_seed: int=0, report_sink: list[tuple[str, Array, int]] | None=None) -> RedesignContext:
    settings = design_settings.settings
    trajectory = {'binder_alone': binder_alone_complex[binder] if binder_alone_complex else None, 'design_pae': design_pae, 'trajectory_seed': trajectory_seed}
    redesign_complex = mark_redesign_residues(protein_complex, binder, target, settings, multi_chain_binder=multi_chain_binder, report=True, report_sink=report_sink, **trajectory)
    #a detarget is validated against but never decoded on
    detarget_states = {state.name for state in design_settings.prepared_states if state.objective == 'detarget'}
    predicted_target_states = {name: state_complex for name, state_complex in (predicted_states or {}).items() if name not in detarget_states}
    decode_states = prepare_multitarget_redesign(predicted_target_states, binder, settings, multi_chain_binder=multi_chain_binder, **trajectory) if len(predicted_target_states) > 1 else {prediction_state: redesign_complex}
    #multitargeting: tied redesign reads every target at once
    joint_decode_states = decode_states if len(decode_states) > 1 and settings.get('multitarget_tied_redesign', True) else {}
    return RedesignContext(decode_states, joint_decode_states, target_states or {prediction_state: redesign_complex}, multi_chain_binder, '+'.join(joint_decode_states))

def distinct_sequence_candidates(mpnn_model: ProteinPredictor, redesign: RedesignContext, protein_complex: dict[str, Protein], binder: str, candidate_count: int, project_folder: str | None=None, redraws: int=3, *, _claimed_out: list[str] | None=None, _prefetched_decoded: list[tuple[str, dict[str, Protein]]] | None=None):
    from bindcraft.af import accel
    drawn: set[str] = set()
    empty_redraws = 0
    fixed_batch = accel.fast_kernels_enabled()
    prefetched = _prefetched_decoded
    while len(drawn) < candidate_count and empty_redraws <= redraws:
        fresh = 0
        request_count = candidate_count if fixed_batch else (candidate_count - len(drawn))
        if prefetched is not None:
            decoded_batch = prefetched
            prefetched = None
        else:
            decoded_batch = decode_sequence_candidates(mpnn_model, redesign.decode_states, redesign.joint_decode_states, request_count)
        for rotation_state, decoded_complex in decoded_batch:
            designed_binder = {name: decoded_complex[name].replace(flags=protein_complex[name].flags) for name in binder_copy_chains(protein_complex, binder)}
            sequence = binder_assembly_sequence(designed_binder, binder)
            if sequence in drawn or (project_folder and claim_redesigned_sequence(project_folder, sequence)):
                continue
            drawn.add(sequence)
            if _claimed_out is not None and project_folder:
                _claimed_out.append(sequence)
            fresh += 1
            yield rotation_state, decoded_complex, designed_binder
            if len(drawn) >= candidate_count:
                break
        empty_redraws = 0 if fresh else empty_redraws + 1


def candidate_validation_states(redesign: RedesignContext, designed_binder: dict[str, Protein], binder: str, unbound_binder: bool=True) -> ProteinStates:
    protein_states = {name: share_binder_chain_sequences({**target_complex, **designed_binder}, binder, redesign.shared_binder_chains) for name, target_complex in redesign.validation_states.items()}
    if unbound_binder:
        protein_states[BINDER_ALONE] = share_binder_chain_sequences(designed_binder, binder, redesign.shared_binder_chains)
    return protein_states

def decoded_sequence_metrics(decoded_complex: dict[str, Protein], binder: str) -> dict[str, float]:
    protomer_identity = protomer_identity_fraction(decoded_complex, binder)
    return {'Protomer_Identity_Fraction': protomer_identity} if protomer_identity is not None else {}

def _cpu_default_device():
    try:
        devices = jax.devices('cpu')
        return devices[0] if devices else None
    except Exception:
        return None


def write_refolded_candidate(refold_folder: str, candidate: str, predictions: StructurePredictions, prediction_state: str, failed_filters: list[str], settings: dict, receptor_chains: dict[str, tuple[tuple[str, int, int], ...]] | None=None, design_settings: BinderDesignSettings | None=None, protein_states: ProteinStates | None=None, *, stage_outputs: list[tuple[str, str]] | None=None) -> str | None:
    """Keep the complexes one redesigned sequence refolded to, one per target it was scored against.

    A multitarget candidate is scored on every target, so a single complex left the stage unable to say
    which target it was, and the other targets unreadable. The suffixes come from the ranking stage's own
    accepted_state_suffixes, so a design reads the same in both stages; below two targets that helper
    returns no suffix and the name is unchanged.

    When ``stage_outputs`` is provided, files are written to same-directory staging
    paths and ``(tmp_path, final_path)`` tuples are appended so callers can publish
    atomically with ``os.replace`` in deterministic order."""
    if failed_filters and not settings.get('save_failed_refolds', DEFAULT_SETTINGS['save_failed_refolds']):
        return None
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    prediction = predictions[prediction_state]
    metadata = structure_metadata('', {}, **{'design': candidate, 'outcome': 'rejected' if failed_filters else 'passed', **({'failed_filters': ','.join(failed_filters)} if failed_filters else {})})
    state_suffixes = accepted_state_suffixes(design_settings.prepared_states, predictions) if design_settings else {}
    #a target that does not hold its own frame is superposed on the binder, so the targets can be read against each other
    framed_states = states_holding_the_frame({name: state for name, state in protein_states.items() if name != BINDER_ALONE}, frame_holding_target(design_settings), design_settings.target_chain_prefix) if design_settings and protein_states else set(predictions)
    written = os.path.join(refold_folder, 'Complexes', f'{candidate}{state_suffixes.get(prediction_state, "")}.cif')
    write_jobs: list[tuple[object, str, object, dict]] = [
        (prediction.protein_complex, written, prediction.metrics.get('plddt'), {**metadata, 'state': prediction_state})
    ]
    for target_state in predictions:
        if target_state in (prediction_state, BINDER_ALONE):
            continue
        state = predictions[target_state]
        if target_state in framed_states:
            state_src: object = state.protein_complex
        else:
            state_src = lambda sc=state.protein_complex, ref=prediction.protein_complex: superposed_on_binder(sc, ref)
        write_jobs.append((
            state_src,
            os.path.join(refold_folder, 'Complexes', f'{candidate}{state_suffixes.get(target_state, f"_{target_state}")}.cif'),
            state.metrics.get('plddt'),
            {**metadata, 'state': target_state},
        ))
    if BINDER_ALONE in predictions and settings.get('save_binder_monomers', DEFAULT_SETTINGS['save_binder_monomers']):
        monomer = predictions[BINDER_ALONE]
        write_jobs.append((
            lambda sc=monomer.protein_complex, ref=prediction.protein_complex: superposed_on_binder(sc, ref),
            os.path.join(refold_folder, 'BinderMonomer', f'{candidate}_monomer.cif'),
            monomer.metrics.get('plddt'),
            metadata,
        ))
    cpu_dev = _cpu_default_device()
    workers = _cif_write_workers()
    if stage_outputs is None and (len(write_jobs) < 2 or workers <= 1):
        ctx = jax.default_device(cpu_dev) if cpu_dev is not None else contextlib.nullcontext()
        with ctx:
            for src, final_path, plddt_arr, meta_dict in write_jobs:
                complex_obj = src() if callable(src) else src
                write_structure(complex_obj, final_path, plddt=plddt_arr, metadata=meta_dict, receptor_chains=receptor_chains)
        return written

    def _stage_one(src, final_path: str, plddt_arr, meta_dict: dict) -> tuple[str, str]:
        tmp_path = f'{final_path}.stage.{os.getpid()}.{threading.get_ident()}.tmp'
        ctx = jax.default_device(cpu_dev) if cpu_dev is not None else contextlib.nullcontext()
        try:
            with ctx:
                complex_obj = src() if callable(src) else src
                write_structure(complex_obj, tmp_path, plddt=plddt_arr, metadata=meta_dict, receptor_chains=receptor_chains)
        except BaseException:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise
        return tmp_path, final_path

    local_staged: list[tuple[str, str]] = []
    first_error: BaseException | None = None
    try:
        if len(write_jobs) < 2 or workers <= 1:
            for job in write_jobs:
                local_staged.append(_stage_one(*job))
        else:
            futs: list[concurrent.futures.Future] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(write_jobs)), thread_name_prefix='tc2_cif_write') as pool:
                try:
                    for job in write_jobs:
                        futs.append(pool.submit(_stage_one, *job))
                except BaseException as exc:
                    first_error = exc
                finally:
                    for fut in futs:
                        try:
                            local_staged.append(fut.result())
                        except BaseException as exc:
                            if first_error is None:
                                first_error = exc
            if first_error is not None:
                raise first_error
        if stage_outputs is not None:
            stage_outputs.extend(local_staged)
            local_staged = []
        else:
            preexisting = {final_path for _, final_path in local_staged if os.path.exists(final_path)}
            published_paths: list[str] = []
            try:
                while local_staged:
                    tmp_path, final_path = local_staged[0]
                    os.replace(tmp_path, final_path)
                    local_staged.pop(0)
                    published_paths.append(final_path)
            except BaseException:
                for pub_path in published_paths:
                    if pub_path not in preexisting:
                        try:
                            os.unlink(pub_path)
                        except OSError:
                            pass
                raise
    finally:
        for tmp_path, _final_path in local_staged:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return written

def select_batched_validation_backend(candidate_count: int, *, tpu_policy=None) -> tuple[str, int | str, int]:
    """Select batched validation backend, giving the active accelerator strict priority."""
    from bindcraft import _cuda_batched_val, _metal_batched_val
    from bindcraft._engine import tpu

    on_metal = metal_engine.is_metal_backend()
    on_tpu = (not on_metal) and tpu.is_tpu_backend()
    on_cuda = (not on_metal) and (not on_tpu) and cuda_engine.is_cuda_backend()
    cuda_raw_mode = _cuda_batched_val.parse_cuda_val_batch_size()
    cuda_chunk_width = _cuda_batched_val.cuda_val_chunk_size(candidate_count)
    metal_raw_mode = _metal_batched_val.parse_metal_val_batch_size()
    metal_chunk_width = _metal_batched_val.metal_val_chunk_size(candidate_count)
    if on_metal:
        if metal_chunk_width >= 2:
            return 'metal', metal_raw_mode, metal_chunk_width
        return 'none', 'auto', 1
    if on_tpu:
        from bindcraft import _tpu_val_batch
        complex_b = getattr(tpu_policy, 'tpu_val_complex_vmap_b', None)
        if not hasattr(tpu_policy, 'tpu_val_complex_vmap_b'):
            complex_b = _tpu_val_batch.parse_tpu_complex_vmap_b()
        width = max(_tpu_val_batch.DEFAULT_BINDER_ALONE_VMAP_B, complex_b or 1)
        return 'tpu', 'auto', min(candidate_count, width)
    if on_cuda:
        if cuda_chunk_width >= 2:
            return 'cuda', cuda_raw_mode, cuda_chunk_width
        return 'none', 'auto', 1
    # CPU / simulated test environment: allow explicit integer override (>= 2) or mocked chunk width (>= 2).
    explicit_cuda = (isinstance(cuda_raw_mode, int) and cuda_raw_mode >= 2) or (cuda_chunk_width >= 2)
    explicit_metal = (isinstance(metal_raw_mode, int) and metal_raw_mode >= 2) or (metal_chunk_width >= 2)
    if explicit_cuda and not explicit_metal:
        return 'cuda', cuda_raw_mode, cuda_chunk_width
    if explicit_metal and not explicit_cuda:
        return 'metal', metal_raw_mode, metal_chunk_width
    return 'none', 'auto', 1


def _candidate_postprocess_workers() -> int:
    raw = os.environ.get('TC2_CPU_POSTPROCESS_WORKERS', '').strip()
    if raw:
        return max(0, int(raw))
    return 2 if (os.cpu_count() or 1) >= 4 else 1


def _snapshot_immutable_numpy_many(*values):
    """Copy JAX/NumPy array leaves to immutable host NumPy arrays via one batched ``device_get``.

    Memoizes immutable ``Protein`` objects and array copies by ``id()`` so shared
    complex references between ``ensemble.predictions`` and ``model_predictions``
    keep ``_FILTER_PASS_CACHE`` hits intact in async CPU post-processing threads.
    """
    device_leaves: list = []
    device_pos: dict[int, int] = {}

    def _collect(value) -> None:
        if isinstance(value, Protein):
            for field in (value.sequence, value.atoms, value.atom_mask, value.flags, value.residue_index):
                _collect(field)
        elif isinstance(value, StructurePrediction):
            _collect(value.protein_complex)
            for k, v in value.metrics.items():
                if k != 'distogram':
                    _collect(v)
        elif isinstance(value, ValidationEnsemble):
            _collect(value.predictions)
            _collect(value.model_predictions)
        elif isinstance(value, dict):
            for v in value.values():
                _collect(v)
        elif isinstance(value, (tuple, list)):
            for v in value:
                _collect(v)
        elif not isinstance(value, (np.ndarray, np.generic)) and hasattr(value, 'shape') and hasattr(value, 'dtype'):
            obj_id = id(value)
            if obj_id not in device_pos:
                device_pos[obj_id] = len(device_leaves)
                device_leaves.append(value)

    for value in values:
        _collect(value)

    host_leaves = jax.device_get(device_leaves) if device_leaves else []
    arr_memo: dict[int, np.ndarray] = {}
    for obj_id, idx in device_pos.items():
        arr = np.array(host_leaves[idx], copy=True)
        arr.setflags(write=False)
        arr_memo[obj_id] = arr
    protein_memo: dict[int, Protein] = {}

    def _rebuild(value):
        if isinstance(value, Protein):
            pid = id(value)
            cached = protein_memo.get(pid)
            if cached is not None:
                return cached
            snapped = value.replace(
                sequence=_rebuild(value.sequence),
                atoms=_rebuild(value.atoms),
                atom_mask=_rebuild(value.atom_mask),
                flags=_rebuild(value.flags),
                residue_index=_rebuild(value.residue_index),
            )
            protein_memo[pid] = snapped
            return snapped
        if isinstance(value, StructurePrediction):
            metrics = {k: _rebuild(v) for k, v in value.metrics.items() if k != 'distogram'}
            return StructurePrediction(protein_complex=_rebuild(value.protein_complex), metrics=metrics)
        if isinstance(value, ValidationEnsemble):
            return ValidationEnsemble(
                _rebuild(value.predictions),
                _rebuild(value.model_predictions),
                list(value.failed_confidence),
                tuple(value.out_of_reach),
            )
        if isinstance(value, dict):
            return {k: _rebuild(v) for k, v in value.items()}
        if isinstance(value, tuple):
            return tuple(_rebuild(v) for v in value)
        if isinstance(value, list):
            return [_rebuild(v) for v in value]
        if isinstance(value, (np.ndarray, np.generic)):
            aid = id(value)
            cached_arr = arr_memo.get(aid)
            if cached_arr is None:
                cached_arr = np.array(value, copy=True)
                cached_arr.setflags(write=False)
                arr_memo[aid] = cached_arr
            return cached_arr
        if hasattr(value, 'shape') and hasattr(value, 'dtype'):
            return arr_memo[id(value)]
        return value

    return tuple(_rebuild(value) for value in values)


def _snapshot_immutable_numpy(value):
    """Copy JAX/NumPy array leaves to immutable host NumPy arrays for thread-safe CPU post-processing."""
    return _snapshot_immutable_numpy_many(value)[0]


def _compute_candidate_artifacts(
    *,
    cand_num: int,
    rotation_state: str,
    decoded_complex: dict[str, Protein],
    designed_binder: dict[str, Protein],
    protein_states: ProteinStates,
    stage_filters: dict,
    ensemble: ValidationEnsemble,
    validation_models: tuple[str, ...],
    design_settings: BinderDesignSettings,
    binder: str,
    target: str,
    prediction_state: str,
    refold_folder: str | None,
    design: str,
    decode_source: str,
    validation_states_keys: tuple[str, ...],
    receptor_chains,
    candidates_csv: str | None,
    cpu_device=None,
    defer_io: bool = False,
) -> dict:
    """Thread-safe pure-CPU candidate scoring, per-model scoring, and CIF serialization."""
    from bindcraft.af import accel
    settings = design_settings.settings
    ctx = jax.default_device(cpu_device) if cpu_device is not None else contextlib.nullcontext()
    with ctx, accel.fast_kernels_context(accel.fast_kernels_enabled()), _filter_pass_cache():
        predictions = ensemble.predictions
        expected_models = len(validation_models)
        state_model_counts = {
            name: sum(1 for model_preds in ensemble.model_predictions.values() if name in model_preds)
            for name in protein_states
        }
        full_coverage_states = {name for name, count in state_model_counts.items() if count == expected_models}
        all_states_complete = (expected_models > 0 and full_coverage_states == set(protein_states))
        if not all_states_complete:
            max_cov = max(state_model_counts.values(), default=0)
            eval_state_names = full_coverage_states if full_coverage_states else {name for name, count in state_model_counts.items() if count == max_cov and count > 0}
            eval_states = {name: state for name, state in protein_states.items() if name in eval_state_names}
            eval_predictions = {name: predictions[name] for name in eval_state_names if name in predictions}
            eval_filters = _evaluable_filters(stage_filters, set(eval_predictions), protein_states)
        else:
            eval_states = protein_states
            eval_predictions = predictions
            eval_filters = stage_filters
        filter_result, metrics = evaluate_design_filters(eval_filters, eval_states, eval_predictions)
        campaign_failures = [] if filter_result is True else list(filter_result)
        failed_filters = list(ensemble.failed_confidence)
        for name in (*ensemble.out_of_reach, *campaign_failures):
            if name not in failed_filters:
                failed_filters.append(name)
        if not all_states_complete and not failed_filters:
            failed_filters = ['incomplete_validation']
        metrics.update(decoded_sequence_metrics(decoded_complex, binder))
        interface_pdae_scores = {
            name: interface_pdae(protein_states, predictions, prediction_state=prediction_state, binder=binder, target=target)
            for name, interface_pdae in INTERFACE_PDAE_METRICS.items()
        }
        refold_cif_payload = None
        if refold_folder:
            if defer_io:
                refold_cif_payload = (
                    refold_folder,
                    f'{design}_candidate{cand_num}',
                    predictions,
                    prediction_state,
                    list(failed_filters),
                    settings,
                    receptor_chains,
                    design_settings,
                    protein_states,
                )
            else:
                write_refolded_candidate(
                    refold_folder,
                    f'{design}_candidate{cand_num}',
                    predictions,
                    prediction_state,
                    failed_filters,
                    settings,
                    receptor_chains,
                    design_settings,
                    protein_states,
                )
        seq_report = design_sequence_report(
            predictions,
            prediction_state=prediction_state,
            binder=binder,
            target=target,
            receptor_chains=receptor_chains,
        ) if candidates_csv else None
        model_metrics = None
        if not failed_filters and all_states_complete:
            model_metrics = per_model_design_scores(stage_filters, protein_states, ensemble.model_predictions, prediction_state, binder, target)
        return {
            'metrics': metrics,
            'interface_pdae_scores': interface_pdae_scores,
            'failed_filters': failed_filters,
            'all_states_complete': all_states_complete,
            'seq_report': seq_report,
            'model_metrics': model_metrics,
            'predictions': predictions,
            'binder_len': len(binder_chain_sequences(designed_binder, binder).split('/')[0]),
            'fallback_seq': binder_assembly_sequence(designed_binder, binder),
            'refold_cif_payload': refold_cif_payload,
        }


def redesign_and_validate_binders(protein_complex: dict[str, Protein],
                                  structure_predictor: ProteinPredictor,
                                  mpnn_model: ProteinPredictor, design_settings: BinderDesignSettings,
                                  validation_models: tuple[str, ...],
                                  binder: str='binder',
                                  target: str='target',
                                  prediction_state: str='complex',
                                  target_states: ProteinStates | None=None,
                                  predicted_states: ProteinStates | None=None,
                                  multi_chain_binder: tuple[str, ...]=(),
                                  binder_alone_complex: dict[str, Protein] | None=None, #for induced-fit only
                                  design_pae: Array | None=None, #for multi-domain only
                                  trajectory_seed: int=0,
                                  design: str='design',
                                  design_hash: str='',
                                  candidates_csv: str | None=None,
                                  project_folder: str | None=None) -> list[ValidatedBinder]:
    settings = design_settings.settings
    redesign = prepare_binder_redesign(protein_complex, design_settings, binder, target, prediction_state, target_states, predicted_states, multi_chain_binder, binder_alone_complex, design_pae, trajectory_seed)
    candidate_count = settings.get('sequence_candidates', DEFAULT_SETTINGS['sequence_candidates'])
    kept_sequence_count = settings.get('kept_sequences', DEFAULT_SETTINGS['kept_sequences'])
    accepted_sequence_limit = settings.get('enough_passing_sequences', DEFAULT_SETTINGS['enough_passing_sequences']) or candidate_count
    accepted_binders: list[ValidatedBinder] = []
    candidate_number = 0
    unbound_binder = binder_alone_complex is not None or validates_unbound_binder(design_settings.filters)
    refold_folder = stage_folder(project_folder, REFOLD_STAGE) if project_folder else None
    from bindcraft import _cuda_batched_val, _metal_batched_val

    val_backend, raw_batch_mode, val_chunk_width = select_batched_validation_backend(
        candidate_count, tpu_policy=getattr(structure_predictor, 'tpu_runtime_policy', None))
    effective_batch_cap = min(val_chunk_width, accepted_sequence_limit) if val_chunk_width >= 2 else None
    val_batch_width_override = None if raw_batch_mode == 'auto' else (
        min(int(raw_batch_mode), effective_batch_cap) if effective_batch_cap is not None else int(raw_batch_mode)
    )
    if val_backend == 'tpu':
        from bindcraft import _tpu_val_batch as val_mod
    else:
        val_mod = _cuda_batched_val if val_backend == 'cuda' else _metal_batched_val
    use_batched_val = (
        val_backend != 'none'
        and effective_batch_cap is not None
        and effective_batch_cap >= 2
        and candidate_count >= 2
        and len(validation_models) > 0
        and val_mod.supports_batched_validation(structure_predictor)
        and not bool(getattr(structure_predictor, 'dropout', False))
    )
    if use_batched_val and val_backend == 'cuda':
        binder_chains = {name: protein_complex[name] for name in binder_copy_chains(protein_complex, binder)}
        state_complexes = [
            {**target_complex, **binder_chains}
            for target_complex in redesign.validation_states.values()
        ]
        if unbound_binder:
            state_complexes.append(binder_chains)
        use_batched_val = any(
            min(
                _cuda_batched_val.cuda_val_batch_size(
                    candidate_count,
                    padded_len=_cuda_batched_val.resolved_state_padded_length(structure_predictor, st_comp),
                ),
                effective_batch_cap,
            ) >= 2
            for st_comp in state_complexes
        )

    def _finalize_candidate(
        cand_num: int,
        rotation_state: str,
        decoded_complex: dict[str, Protein],
        designed_binder: dict[str, Protein],
        protein_states: ProteinStates,
        stage_filters: dict,
        ensemble: ValidationEnsemble,
        reprediction_started: float,
        reprediction_elapsed: float,
        candidate_seq: str = '',
    ) -> tuple[bool, bool]:
        """Score, log, persist, and promote one candidate; returns (recorded, limit_reached)."""
        predictions = ensemble.predictions
        expected_models = len(validation_models)
        state_model_counts = {
            name: sum(1 for model_preds in ensemble.model_predictions.values() if name in model_preds)
            for name in protein_states
        }
        full_coverage_states = {name for name, count in state_model_counts.items() if count == expected_models}
        all_states_complete = (expected_models > 0 and full_coverage_states == set(protein_states))
        if not all_states_complete:
            max_cov = max(state_model_counts.values(), default=0)
            eval_state_names = full_coverage_states if full_coverage_states else {name for name, count in state_model_counts.items() if count == max_cov and count > 0}
            eval_states = {name: state for name, state in protein_states.items() if name in eval_state_names}
            eval_predictions = {name: predictions[name] for name in eval_state_names if name in predictions}
            eval_filters = _evaluable_filters(stage_filters, set(eval_predictions), protein_states)
        else:
            eval_states = protein_states
            eval_predictions = predictions
            eval_filters = stage_filters
        filter_result, metrics = evaluate_design_filters(eval_filters, eval_states, eval_predictions)
        campaign_failures = [] if filter_result is True else list(filter_result)
        failed_filters = list(ensemble.failed_confidence)
        for name in (*ensemble.out_of_reach, *campaign_failures):
            if name not in failed_filters:
                failed_filters.append(name)
        if not all_states_complete and not failed_filters:
            failed_filters = ['incomplete_validation']
        metrics.update(decoded_sequence_metrics(decoded_complex, binder))
        interface_pdae_scores = {name: interface_pdae(protein_states, predictions, prediction_state=prediction_state, binder=binder, target=target) for name, interface_pdae in INTERFACE_PDAE_METRICS.items()}
        print(candidate_outcome(cand_num, candidate_count, redesign.decode_source or rotation_state, failed_filters, metrics, bool(settings.get('binder_scaffold')), tuple(redesign.validation_states)), flush=True)
        if refold_folder:
            write_refolded_candidate(refold_folder, f'{design}_candidate{cand_num}', predictions, prediction_state, failed_filters, settings, receptor_chain_layouts(design_settings), design_settings, protein_states)
        if candidates_csv:
            append_campaign_metrics(candidates_csv, target_ordered_row({'design': f'{design}_candidate{cand_num}', 'length': len(binder_chain_sequences(designed_binder, binder).split('/')[0]), 'hash': design_hash, 'outcome': 'rejected' if failed_filters else 'passed', 'failed_filters': ','.join(failed_filters), **design_sequence_report(predictions, prediction_state=prediction_state, binder=binder, target=target, receptor_chains=receptor_chain_layouts(design_settings)), **metrics, **interface_pdae_scores, 'Timing': timing_stamp(worker=os.environ.get('BINDCRAFT_WORKER_ID', '0'), start=reprediction_started, reprediction=reprediction_elapsed)}, weighted_target_order(design_settings.prepared_states)))
        recorded = False
        if project_folder:
            record_redesigned_sequence(project_folder, candidate_seq or binder_assembly_sequence(designed_binder, binder))
            recorded = True
        limit_reached = False
        if not failed_filters and all_states_complete:
            model_metrics = per_model_design_scores(stage_filters, protein_states, ensemble.model_predictions, prediction_state, binder, target)
            accepted_binders.append(ValidatedBinder(predictions, {**metrics, **interface_pdae_scores}, cand_num, model_metrics))
            if len(accepted_binders) >= accepted_sequence_limit:
                limit_reached = True
        return recorded, limit_reached

    claimed_pending: list[str] = []
    cand_iter = distinct_sequence_candidates(
        mpnn_model, redesign, protein_complex, binder, candidate_count, project_folder, _claimed_out=claimed_pending
    )
    async_workers = _candidate_postprocess_workers() if not bool(getattr(structure_predictor, 'dropout', False)) else 0
    receptor_chains_cached = receptor_chain_layouts(design_settings)
    target_order_cached = weighted_target_order(design_settings.prepared_states)
    validation_states_keys = tuple(redesign.validation_states)

    def _commit_candidate_artifacts(
        cand_num: int,
        cand_seq: str,
        rotation_state: str,
        reprediction_started: float,
        reprediction_elapsed: float,
        art: dict,
    ) -> tuple[bool, bool]:
        failed_filters = art['failed_filters']
        metrics = art['metrics']
        interface_pdae_scores = art['interface_pdae_scores']
        print(candidate_outcome(cand_num, candidate_count, redesign.decode_source or rotation_state, failed_filters, metrics, bool(settings.get('binder_scaffold')), validation_states_keys), flush=True)
        if candidates_csv:
            append_campaign_metrics(
                candidates_csv,
                target_ordered_row(
                    {
                        'design': f'{design}_candidate{cand_num}',
                        'length': art['binder_len'],
                        'hash': design_hash,
                        'outcome': 'rejected' if failed_filters else 'passed',
                        'failed_filters': ','.join(failed_filters),
                        **(art['seq_report'] or {}),
                        **metrics,
                        **interface_pdae_scores,
                        'Timing': timing_stamp(worker=os.environ.get('BINDCRAFT_WORKER_ID', '0'), start=reprediction_started, reprediction=reprediction_elapsed),
                    },
                    target_order_cached,
                ),
            )
        recorded = False
        if project_folder:
            record_redesigned_sequence(project_folder, cand_seq or art['fallback_seq'])
            recorded = True
        limit_reached = False
        if not failed_filters and art['all_states_complete'] and len(accepted_binders) < accepted_sequence_limit:
            accepted_binders.append(ValidatedBinder(art['predictions'], {**metrics, **interface_pdae_scores}, cand_num, art['model_metrics'] or {}))
            if len(accepted_binders) >= accepted_sequence_limit:
                limit_reached = True
        return recorded, limit_reached

    cpu_device = None
    if async_workers > 0:
        try:
            devs = jax.devices('cpu')
            cpu_device = devs[0] if devs else None
        except Exception:
            cpu_device = None
        if cpu_device is None:
            async_workers = 0

    with contextlib.ExitStack() as stack:
        if val_backend == 'tpu':
            from bindcraft import _tpu_val_template
            stack.enter_context(_tpu_val_template.trajectory_template_cache_scope(structure_predictor))
        executor = stack.enter_context(concurrent.futures.ThreadPoolExecutor(max_workers=async_workers, thread_name_prefix='tc2_cand_post')) if async_workers > 0 else None
        in_flight: deque[tuple[int, str, str, float, float, concurrent.futures.Future]] = deque()
        recorded_seqs: set[str] = set()
        submitted_seqs: list[str] = []

        max_in_flight = max(async_workers, val_chunk_width if use_batched_val else async_workers)

        def _drain_in_flight(*, wait_all: bool, only_completed: bool = False) -> bool:
            limit_hit = False
            while in_flight:
                if only_completed and not in_flight[0][5].done():
                    break
                if not wait_all and not only_completed and len(in_flight) < max_in_flight:
                    break
                c_num, c_seq, rot_st, rep_start, rep_el, fut = in_flight.popleft()
                art = fut.result()
                rec, hit = _commit_candidate_artifacts(c_num, c_seq, rot_st, rep_start, rep_el, art)
                if rec and c_seq:
                    recorded_seqs.add(c_seq)
                if hit:
                    limit_hit = True
                    if not wait_all:
                        break
            return limit_hit

        def _submit_or_finalize(
            cand_num: int,
            rotation_state: str,
            decoded_complex: dict[str, Protein],
            designed_binder: dict[str, Protein],
            protein_states: ProteinStates,
            stage_filters: dict,
            ensemble: ValidationEnsemble,
            reprediction_started: float,
            reprediction_elapsed: float,
            cand_seq: str,
        ) -> tuple[bool, bool, bool]:
            """Return ``(recorded, submitted_async, limit_reached)``."""
            if executor is None:
                with _filter_pass_cache():
                    rec, hit = _finalize_candidate(
                        cand_num,
                        rotation_state,
                        decoded_complex,
                        designed_binder,
                        protein_states,
                        stage_filters,
                        ensemble,
                        reprediction_started,
                        reprediction_elapsed,
                        cand_seq,
                    )
                    return rec, False, hit
            if _drain_in_flight(wait_all=False, only_completed=True):
                return False, False, True
            if _drain_in_flight(wait_all=False, only_completed=False):
                return False, False, True
            dec_np, db_np, ps_np, ens_np = _snapshot_immutable_numpy_many(
                decoded_complex, designed_binder, protein_states, ensemble
            )
            if cand_seq:
                submitted_seqs.append(cand_seq)
            fut = executor.submit(
                _compute_candidate_artifacts,
                cand_num=cand_num,
                rotation_state=rotation_state,
                decoded_complex=dec_np,
                designed_binder=db_np,
                protein_states=ps_np,
                stage_filters=stage_filters,
                ensemble=ens_np,
                validation_models=validation_models,
                design_settings=design_settings,
                binder=binder,
                target=target,
                prediction_state=prediction_state,
                refold_folder=refold_folder,
                design=design,
                decode_source=redesign.decode_source,
                validation_states_keys=validation_states_keys,
                receptor_chains=receptor_chains_cached,
                candidates_csv=candidates_csv,
                cpu_device=cpu_device,
            )
            in_flight.append((cand_num, cand_seq, rotation_state, reprediction_started, reprediction_elapsed, fut))
            return False, True, False

        try:
            if use_batched_val:
                processed = 0
                exhausted = False
                while processed < candidate_count and len(accepted_binders) < accepted_sequence_limit and not exhausted:
                    if executor is not None and len(accepted_binders) + len(in_flight) >= accepted_sequence_limit:
                        if _drain_in_flight(wait_all=True):
                            break
                    # Cap chunk so even if every candidate passes, we never evaluate past accepted_sequence_limit.
                    chunk_target = min(val_chunk_width, candidate_count - processed, accepted_sequence_limit - len(accepted_binders) - len(in_flight))
                    chunk: list[tuple[int, str, dict[str, Protein], dict[str, Protein], str]] = []
                    recorded_flags: list[bool] = []
                    chunk_states = None
                    chunk_filters = None
                    ensembles = None
                    try:
                        for _ in range(chunk_target):
                            try:
                                rotation_state, decoded_complex, designed_binder = next(cand_iter)
                            except StopIteration:
                                exhausted = True
                                break
                            candidate_number += 1
                            cand_seq = claimed_pending.pop() if claimed_pending else (binder_assembly_sequence(designed_binder, binder) if project_folder else '')
                            chunk.append((candidate_number, rotation_state, decoded_complex, designed_binder, cand_seq))
                            recorded_flags.append(False)
                        if not chunk:
                            break
                        processed += len(chunk)
                        chunk_states = [candidate_validation_states(redesign, item[3], binder, unbound_binder) for item in chunk]
                        chunk_filters = [
                            design_stage_filters(design_settings, p_states, 'final', campaign_filters=design_settings.filters)
                            for p_states in chunk_states
                        ]
                        call_timings: list[float] = []
                        reprediction_started = time.time()
                        if val_backend in ('metal', 'tpu'):
                            ensembles, call_counts = predict_validation_ensembles_batched(
                                structure_predictor,
                                chunk_states,
                                validation_models,
                                chunk_filters,
                                primary_state=prediction_state if any(prediction_state in ps for ps in chunk_states) else None,
                                batch_width=val_batch_width_override,
                                max_batch_cap=effective_batch_cap,
                                out_timings=call_timings,
                            )
                        else:
                            ensembles, call_counts = _cuda_batched_val.predict_validation_ensembles_batched(
                                structure_predictor,
                                chunk_states,
                                validation_models,
                                chunk_filters,
                                primary_state=prediction_state if any(prediction_state in ps for ps in chunk_states) else None,
                                batch_width=val_batch_width_override,
                                max_batch_cap=effective_batch_cap,
                                out_timings=call_timings,
                            )
                        chunk_elapsed = time.time() - reprediction_started
                        total_timed = sum(call_timings)
                        total_calls = sum(call_counts)
                        for idx, (cand_num, rotation_state, decoded_complex, designed_binder, cand_seq) in enumerate(chunk):
                            if total_timed > 0.0:
                                share = chunk_elapsed * (call_timings[idx] / total_timed)
                            elif total_calls > 0:
                                share = chunk_elapsed * (call_counts[idx] / total_calls)
                            else:
                                share = chunk_elapsed / len(chunk)
                            recorded, _submitted, limit_reached = _submit_or_finalize(
                                cand_num,
                                rotation_state,
                                decoded_complex,
                                designed_binder,
                                chunk_states[idx],
                                chunk_filters[idx],
                                ensembles[idx],
                                reprediction_started,
                                share,
                                cand_seq,
                            )
                            recorded_flags[idx] = recorded
                            if limit_reached:
                                break
                    finally:
                        if project_folder:
                            to_release: list[str] = []
                            submitted_set = set(submitted_seqs)
                            for idx, item in enumerate(chunk):
                                if item[4] and not recorded_flags[idx] and item[4] not in submitted_set and item[4] not in to_release:
                                    to_release.append(item[4])
                            for seq in claimed_pending:
                                if seq and seq not in to_release:
                                    to_release.append(seq)
                            claimed_pending.clear()
                            for seq in to_release:
                                try:
                                    release_redesigned_sequence(project_folder, seq)
                                except Exception:
                                    pass
                        del ensembles, chunk_states, chunk_filters, chunk
            else:
                while True:
                    if executor is not None and len(accepted_binders) + len(in_flight) >= accepted_sequence_limit:
                        if _drain_in_flight(wait_all=True):
                            break
                    try:
                        rotation_state, decoded_complex, designed_binder = next(cand_iter)
                    except StopIteration:
                        break
                    candidate_number += 1
                    candidate_seq = ''
                    candidate_recorded = False
                    submitted_async = False
                    try:
                        candidate_seq = claimed_pending.pop() if claimed_pending else (binder_assembly_sequence(designed_binder, binder) if project_folder else '')
                        protein_states = candidate_validation_states(redesign, designed_binder, binder, unbound_binder)
                        stage_filters = design_stage_filters(design_settings, protein_states, 'final', campaign_filters=design_settings.filters)
                        reprediction_started = time.time()
                        with _filter_pass_cache():
                            ensemble = predict_validation_ensemble(structure_predictor, protein_states, validation_models, stage_filters, primary_state=prediction_state if prediction_state in protein_states else None)
                        rep_elapsed = time.time() - reprediction_started
                        if executor is None:
                            with _filter_pass_cache():
                                candidate_recorded, limit_reached = _finalize_candidate(
                                    candidate_number,
                                    rotation_state,
                                    decoded_complex,
                                    designed_binder,
                                    protein_states,
                                    stage_filters,
                                    ensemble,
                                    reprediction_started,
                                    rep_elapsed,
                                    candidate_seq,
                                )
                        else:
                            candidate_recorded, submitted_async, limit_reached = _submit_or_finalize(
                                candidate_number,
                                rotation_state,
                                decoded_complex,
                                designed_binder,
                                protein_states,
                                stage_filters,
                                ensemble,
                                reprediction_started,
                                rep_elapsed,
                                candidate_seq,
                            )
                        if limit_reached:
                            break
                    finally:
                        if project_folder:
                            to_release = list(claimed_pending)
                            if candidate_seq and not candidate_recorded and not submitted_async and candidate_seq not in to_release:
                                to_release.append(candidate_seq)
                            claimed_pending.clear()
                            for seq in to_release:
                                try:
                                    release_redesigned_sequence(project_folder, seq)
                                except Exception:
                                    pass
            if in_flight:
                _drain_in_flight(wait_all=True)
        finally:
            if in_flight:
                while in_flight:
                    _c_num, _c_seq, _rot, _rs, _re, fut = in_flight.popleft()
                    try:
                        fut.result()
                    except Exception:
                        pass
            if project_folder and submitted_seqs:
                for seq in submitted_seqs:
                    if seq not in recorded_seqs:
                        try:
                            release_redesigned_sequence(project_folder, seq)
                        except Exception:
                            pass
            try:
                from bindcraft import _cfaf2_validator
                _cfaf2_validator.release_if_low_vram()
            except Exception:
                pass
    kept = sorted(accepted_binders, key=lambda candidate: -ranking_value(candidate.metrics, RANKING_METRIC))[:kept_sequence_count]
    if candidate_number < candidate_count and len(accepted_binders) < accepted_sequence_limit:
        print(exhausted_redesign_window(candidate_number, candidate_count), flush=True)
    print(redesigns_kept(tuple((candidate.candidate_number, ranking_value(candidate.metrics, RANKING_METRIC)) for candidate in kept), len(accepted_binders), candidate_count, RANKING_METRIC), flush=True)
    return kept


ENV_METAL_POOLED_POSTDESIGN = 'TC2_METAL_POOLED_POSTDESIGN'
ENV_METAL_ASYNC_WAVE_FINALIZE = 'TC2_METAL_ASYNC_WAVE_FINALIZE'
_FALSE_ENV_VALUES = frozenset({'0', 'false', 'f', 'no', 'n', 'off'})
_TRUE_ENV_VALUES = frozenset({'1', 'true', 't', 'yes', 'y', 'on'})


def pooled_postdesign_enabled(*, is_metal: bool | None = None) -> bool:
    """Return True when cross-trajectory pooled post-design is enabled (default-ON on Metal)."""

    raw = os.environ.get(ENV_METAL_POOLED_POSTDESIGN, '').strip().lower()
    if raw:
        if raw in _FALSE_ENV_VALUES:
            return False
        if raw in _TRUE_ENV_VALUES:
            return True
    return metal_engine.is_metal_backend() if is_metal is None else bool(is_metal)


def async_wave_finalize_enabled(*, is_metal: bool | None = None) -> bool:
    """Return True when intra-wave and cross-wave CPU finalization overlap is enabled.

    Default-ON on Metal (opt-out via ``TC2_METAL_ASYNC_WAVE_FINALIZE=0``); explicit
    ``=1`` opts in on non-Metal backends for unit verification.
    """

    raw = os.environ.get(ENV_METAL_ASYNC_WAVE_FINALIZE, '').strip().lower()
    if raw:
        if raw in _FALSE_ENV_VALUES:
            return False
        if raw in _TRUE_ENV_VALUES:
            return True
    return metal_engine.is_metal_backend() if is_metal is None else bool(is_metal)


def _compute_candidate_artifacts_from_model_preds(
    *,
    model_preds_np: dict[str, StructurePredictions],
    failed_conf: list[str],
    out_of_reach: tuple[str, ...],
    protein_states_np: ProteinStates,
    **kwargs,
) -> dict:
    """Build ValidationEnsemble on CPU and compute candidate artifacts without touching GPU."""
    cpu_device = kwargs.get('cpu_device')
    ctx = jax.default_device(cpu_device) if cpu_device is not None else contextlib.nullcontext()
    with ctx:
        ens_np = ValidationEnsemble(
            ensemble_mean_predictions(protein_states_np, model_preds_np),
            model_preds_np,
            failed_conf,
            out_of_reach,
        )
    return _compute_candidate_artifacts(
        protein_states=protein_states_np,
        ensemble=ens_np,
        **kwargs,
    )


class PooledRedesignRequest(NamedTuple):
    protein_complex: dict[str, Protein]
    design_settings: BinderDesignSettings
    binder: str = 'binder'
    target: str = 'target'
    prediction_state: str = 'complex'
    target_states: ProteinStates | None = None
    predicted_states: ProteinStates | None = None
    multi_chain_binder: tuple[str, ...] = ()
    binder_alone_complex: dict[str, Protein] | None = None
    design_pae: Array | None = None
    trajectory_seed: int = 0
    design: str = 'design'
    design_hash: str = ''
    candidates_csv: str | None = None
    project_folder: str | None = None
    random_key: Array | None = None


class DeferredCandidateCommit(NamedTuple):
    cand_num: int
    cand_seq: str
    rotation_state: str
    reprediction_started: float
    reprediction_elapsed: float
    artifacts: dict


class PooledRedesignResult(NamedTuple):
    kept: list[ValidatedBinder]
    refold_elapsed_s: float
    mpnn_elapsed_s: float
    val_elapsed_s: float
    scoring_elapsed_s: float
    candidate_count: int
    candidate_number: int
    accepted_count: int
    accepted_sequence_limit: int
    kept_sequence_count: int
    redesign: RedesignContext
    commits: list[DeferredCandidateCommit]
    claimed_pending: list[str]
    target_order: tuple[str, ...]


def _supports_batched_mpnn(mpnn_model: object) -> bool:
    required = ('model_parameters', 'mpnn_config', 'redesigned_amino_acid_bias', 'temperature', '_pad_mpnn_complex', '_cache_lock')
    if not all(hasattr(mpnn_model, attr) for attr in required):
        return False
    from bindcraft.mpnn.modules import ProteinMPNN
    return hasattr(ProteinMPNN, 'encode') and hasattr(ProteinMPNN, 'decode_from_encoded')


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


def _build_batched_mpnn_fn(
    encode_apply,
    decode_apply,
    proteinmpnn_input_features,
    sequence_from_mpnn_alphabet,
    chain_indices: Array,
    grouped_residues: Array | None,
    bias_arr: Array,
    seq_out_dtype,
):
    """Build a JIT-compiled encoder-shared batched MPNN callable with immutable closure bindings."""
    def _one_traj(model_params, traj_sample_keys, atoms, atom_mask, residue_index, sequence, fixed_mask, temperature):
        resolved_ca_mask = has_resolved_atom(atom_mask, 'CA').astype(jnp.float32)
        enc_inputs = proteinmpnn_input_features(
            atoms, resolved_ca_mask, residue_index, chain_indices, fixed_mask, sequence,
            temperature, traj_sample_keys[0], grouped_residues, bias_arr,
        )
        enc = encode_apply(model_params, traj_sample_keys[0], enc_inputs)

        def _one_cand(sample_key):
            mpnn_inputs = proteinmpnn_input_features(
                atoms, resolved_ca_mask, residue_index, chain_indices, fixed_mask, sequence,
                temperature, sample_key, grouped_residues, bias_arr,
            )
            mpnn_prediction = decode_apply(model_params, sample_key, mpnn_inputs, enc)
            sampled_aa = sequence_from_mpnn_alphabet(mpnn_prediction['S'])[..., :20].argmax(-1)
            log_probs = jax.nn.log_softmax(sequence_from_mpnn_alphabet(mpnn_prediction['logits']), axis=-1)[..., :20]
            redesigned_mask = jnp.logical_not(fixed_mask)
            orig_aa = sequence.argmax(-1)
            selected_aa = jnp.where(redesigned_mask, sampled_aa, orig_aa)
            res_nll = -jnp.take_along_axis(log_probs, selected_aa[:, None], axis=-1)[:, 0]
            seq_nll = (res_nll * resolved_ca_mask).sum() / (resolved_ca_mask.sum() + 1e-08)
            rec_mask = (selected_aa == orig_aa).astype(jnp.float32)
            seq_rec = (rec_mask * resolved_ca_mask).sum() / (resolved_ca_mask.sum() + 1e-08)
            updated_seq = jax.nn.one_hot(selected_aa, 20).astype(seq_out_dtype)
            return updated_seq, seq_nll, seq_rec

        return jax.vmap(_one_cand)(traj_sample_keys)

    return jax.jit(jax.vmap(_one_traj, in_axes=(None, 0, 0, 0, 0, 0, 0, None)))


def _batched_mpnn_predict_complexes(
    mpnn_model,
    entries: list[tuple[dict[str, Protein], Array, tuple, tuple[tuple[str, ...], ...]]],
    candidate_count: int,
) -> tuple[list[list[StructurePrediction]], list[Array]]:
    """Run encoder-shared, T-batched FP32 ProteinMPNN across compatible complexes.

    Each entry is ``(protein_complex, root_key, tied_residue_groups, chain_groups)``.
    Preserves exact per-trajectory RNG key splitting (``split(root_key, K + 1)``),
    bias scaling, FP32 logits/Gumbel math, and sequence output dtype. Falls back
    to independent per-trajectory execution for non-Threefry PRNG impls (``rbg`` /
    ``unsafe_rbg``) that are unsafe under outer key ``vmap``.
    """
    import haiku as hk
    from bindcraft.mpnn.modules import ProteinMPNN
    from bindcraft.prediction import concatenate_chain_arrays, residue_chain_ids, split_residue_arrays_by_chain
    from bindcraft.proteinmpnn import (
        expected_mpnn_sequence_dtype,
        proteinmpnn_input_features,
        sequence_from_mpnn_alphabet,
        tied_chain_residue_groups,
    )

    n_items = len(entries)
    if n_items == 0 or candidate_count <= 0:
        return [[] for _ in entries], [entry[1] for entry in entries]

    if n_items > 1 and any(not _prng_supports_key_vmap(entry[1]) for entry in entries):
        fallback_preds: list[list[StructurePrediction]] = []
        fallback_keys: list[Array] = []
        saved_key = getattr(mpnn_model, 'key', None)
        had_key = hasattr(mpnn_model, 'key')
        try:
            for protein_complex, root_key, tied_groups, chain_groups in entries:
                if had_key:
                    mpnn_model.key = root_key
                fallback_preds.append(
                    mpnn_model._predict_complex(
                        protein_complex,
                        tied_residue_groups=tied_groups,
                        chain_groups=chain_groups,
                        candidate_count=candidate_count,
                    )
                )
                fallback_keys.append(mpnn_model.key if had_key else root_key)
        finally:
            if had_key:
                mpnn_model.key = saved_key
        return fallback_preds, fallback_keys

    seq_out_dtype = expected_mpnn_sequence_dtype()
    prepared = []
    groups: dict[tuple, list[int]] = {}
    next_keys: list[Array] = [entry[1] for entry in entries]
    outputs: list[list[StructurePrediction] | None] = [None] * n_items

    for idx, (protein_complex, root_key, tied_groups, chain_groups) in enumerate(entries):
        chain_names = tuple(sorted(protein_complex))
        true_lengths = tuple(len(protein_complex[name]) for name in chain_names)
        padded_complex = mpnn_model._pad_mpnn_complex(protein_complex, chain_groups)
        chain_lengths = tuple(len(padded_complex[name]) for name in chain_names)
        resolved_tied = tied_groups or tied_chain_residue_groups(
            chain_names, chain_lengths, chain_groups or mpnn_model.multi_chain_binders, chain_true_lengths=true_lengths
        )
        chain_arrays = concatenate_chain_arrays(chain_names, padded_complex, 'atoms', 'atom_mask', 'residue_index', 'flags', 'sequence')
        split_keys = jax.random.split(root_key, candidate_count + 1)
        next_keys[idx] = split_keys[0]
        sample_keys = split_keys[1:]
        temp_spec = jax.eval_shape(jnp.asarray, mpnn_model.temperature)
        atoms = chain_arrays['atoms']
        atom_mask = chain_arrays['atom_mask']
        residue_index = chain_arrays['residue_index']
        flags = chain_arrays['flags']
        sequence = chain_arrays['sequence'].astype(jnp.float32)
        fixed_mask = jnp.logical_not(has_residue_flag(flags, ResidueFlags.DESIGN))
        prepared.append((protein_complex, chain_names, true_lengths, chain_lengths, resolved_tied, sample_keys, atoms, atom_mask, residue_index, sequence, fixed_mask))
        sig = (
            chain_lengths,
            resolved_tied,
            int(candidate_count),
            str(atoms.dtype),
            str(atom_mask.dtype),
            str(residue_index.dtype),
            int(atoms.shape[1]),
            tuple(root_key.shape),
            str(root_key.dtype),
            str(temp_spec.dtype),
            bool(temp_spec.weak_type),
            str(seq_out_dtype),
        )
        groups.setdefault(sig, []).append(idx)

    cfg = dict(mpnn_model.mpnn_config)
    encode_apply = hk.transform(lambda inp: ProteinMPNN(**cfg).encode(inp)).apply
    decode_apply = hk.transform(lambda inp, enc: ProteinMPNN(**cfg).decode_from_encoded(inp, enc)).apply
    bias_arr = mpnn_model.redesigned_amino_acid_bias
    temp_arr = jnp.asarray(mpnn_model.temperature)
    params = mpnn_model.model_parameters

    for sig, idxs in groups.items():
        chain_lengths, resolved_tied = sig[0], sig[1]
        with mpnn_model._cache_lock:
            cache = mpnn_model.__dict__.setdefault('_tc2_batched_mpnn_cache', {})
            compiled_fn = cache.get(sig)
        if compiled_fn is None:
            chain_indices = residue_chain_ids(chain_lengths)
            grouped_residues = jnp.asarray(resolved_tied, dtype=jnp.int32) if resolved_tied else None
            compiled_fn = _build_batched_mpnn_fn(
                encode_apply,
                decode_apply,
                proteinmpnn_input_features,
                sequence_from_mpnn_alphabet,
                chain_indices,
                grouped_residues,
                bias_arr,
                seq_out_dtype,
            )
            with mpnn_model._cache_lock:
                existing = cache.get(sig)
                if existing is not None:
                    compiled_fn = existing
                else:
                    cache[sig] = compiled_fn

        def _stack_batch(items):
            if all(isinstance(x, np.ndarray) for x in items):
                return np.stack(items, axis=0)
            return jnp.stack(items, axis=0)

        b_skeys = jnp.stack([prepared[i][5] for i in idxs], axis=0)
        b_atoms = _stack_batch([prepared[i][6] for i in idxs])
        b_mask = _stack_batch([prepared[i][7] for i in idxs])
        b_ridx = _stack_batch([prepared[i][8] for i in idxs])
        b_seq = _stack_batch([prepared[i][9] for i in idxs])
        b_fixed = _stack_batch([prepared[i][10] for i in idxs])
        b_updated_seq, b_nll, b_rec = compiled_fn(params, b_skeys, b_atoms, b_mask, b_ridx, b_seq, b_fixed, temp_arr)
        b_updated_seq_np, b_nll_np, b_rec_np = jax.device_get((b_updated_seq, b_nll, b_rec))
        for local_i, orig_idx in enumerate(idxs):
            p_complex, c_names, t_lens, c_lens = prepared[orig_idx][:4]
            cand_preds: list[StructurePrediction] = []
            for cand_i in range(candidate_count):
                seq_row = b_updated_seq_np[local_i, cand_i]
                offset = 0
                new_complex: dict[str, Protein] = {}
                for name, padded_len, true_len in zip(c_names, c_lens, t_lens):
                    new_complex[name] = p_complex[name].replace(sequence=seq_row[offset : offset + true_len])
                    offset += padded_len
                cand_preds.append(
                    StructurePrediction(
                        protein_complex=new_complex,
                        metrics={'score': b_nll_np[local_i, cand_i], 'seqid': b_rec_np[local_i, cand_i]},
                    )
                )
            outputs[orig_idx] = cand_preds

    if any(out is None for out in outputs):
        raise RuntimeError('Batched ProteinMPNN failed to populate every output slot.')
    return outputs, next_keys  # type: ignore[return-value]


def _decode_wave_mpnn_batch(
    mpnn_model: ProteinPredictor,
    redesigns: list[RedesignContext],
    traj_indices: list[int],
    request_counts: list[int],
    cur_keys: list[Array | None],
) -> dict[int, list[tuple[str, dict[str, Protein]]]]:
    """Decode MPNN candidates for ``traj_indices``, batching compatible trajectories via encoder-shared vmap."""
    if not traj_indices:
        return {}
    if not _supports_batched_mpnn(mpnn_model):
        out: dict[int, list[tuple[str, dict[str, Protein]]]] = {}
        saved_key = getattr(mpnn_model, 'key', None)
        had_key = hasattr(mpnn_model, 'key')
        try:
            for t_idx, count in zip(traj_indices, request_counts):
                if cur_keys[t_idx] is not None and had_key:
                    mpnn_model.key = cur_keys[t_idx]
                red = redesigns[t_idx]
                out[t_idx] = decode_sequence_candidates(mpnn_model, red.decode_states, red.joint_decode_states, count)
                if cur_keys[t_idx] is not None and had_key:
                    cur_keys[t_idx] = mpnn_model.key
        finally:
            if had_key:
                mpnn_model.key = saved_key
        return out

    from bindcraft.proteinmpnn import TIED_STATE_SEPARATION_ANGSTROMS

    # Partition single-state untied (common fast path), tied multitarget, and multi-state rotation.
    by_count: dict[int, list[tuple[int, str, dict[str, Protein], Array, tuple[tuple[str, ...], ...], bool, tuple[str, ...], ProteinStates]]] = {}
    fallback_idxs: list[tuple[int, int]] = []
    for t_idx, count in zip(traj_indices, request_counts):
        if count <= 0:
            continue
        red = redesigns[t_idx]
        t_key = cur_keys[t_idx] if cur_keys[t_idx] is not None else getattr(mpnn_model, 'key', jax.random.PRNGKey(0))
        rotation_states = tuple(red.decode_states)
        if red.joint_decode_states:
            state_names = tuple(sorted(red.joint_decode_states))
            shared_chain_names = tuple(sorted(set.intersection(*(set(pc) for pc in red.joint_decode_states.values()))))
            sep_complex = {
                f'{chain_name}.{state_name}': protein.replace(
                    atoms=protein.atoms.astype(jnp.float32) + jnp.asarray([state_index * TIED_STATE_SEPARATION_ANGSTROMS, 0.0, 0.0], dtype=jnp.float32)
                )
                for state_index, state_name in enumerate(state_names)
                for chain_name, protein in red.joint_decode_states[state_name].items()
            }
            chain_groups = tuple(
                tuple(f'{chain_name}.{state_name}' for chain_name in cg for state_name in state_names)
                for cg in (mpnn_model.multi_chain_binders or tuple((name,) for name in shared_chain_names))
            )
            by_count.setdefault(count, []).append((t_idx, rotation_states[0], sep_complex, t_key, chain_groups, True, rotation_states, red.joint_decode_states))
        elif len(rotation_states) == 1:
            st_name = rotation_states[0]
            by_count.setdefault(count, []).append((t_idx, st_name, red.decode_states[st_name], t_key, (), False, rotation_states, red.decode_states))
        else:
            fallback_idxs.append((t_idx, count))

    result: dict[int, list[tuple[str, dict[str, Protein]]]] = {}
    for count, items in by_count.items():
        mpnn_entries = [(it[2], it[3], (), it[4]) for it in items]
        preds_list, next_keys = _batched_mpnn_predict_complexes(mpnn_model, mpnn_entries, count)
        for it, cand_preds, n_key in zip(items, preds_list, next_keys):
            t_idx, st_name, _comp, _old_key, _cgroups, is_tied, rotation_states, raw_states = it
            cur_keys[t_idx] = n_key
            if is_tied:
                state_names = tuple(sorted(raw_states))
                states_for_cands = [rotation_states[i % len(rotation_states)] for i in range(count)]
                result[t_idx] = [
                    (
                        st,
                        {
                            cn: prot.replace(sequence=cand_preds[i].protein_complex[f'{cn}.{st}'].sequence)
                            for cn, prot in raw_states[st].items()
                        },
                    )
                    for i, st in enumerate(states_for_cands)
                ]
            else:
                result[t_idx] = [(st_name, cp.protein_complex) for cp in cand_preds]

    if fallback_idxs:
        saved_key = getattr(mpnn_model, 'key', None)
        had_key = hasattr(mpnn_model, 'key')
        try:
            for t_idx, count in fallback_idxs:
                if cur_keys[t_idx] is not None and had_key:
                    mpnn_model.key = cur_keys[t_idx]
                red = redesigns[t_idx]
                result[t_idx] = decode_sequence_candidates(mpnn_model, red.decode_states, red.joint_decode_states, count)
                if cur_keys[t_idx] is not None and had_key:
                    cur_keys[t_idx] = mpnn_model.key
        finally:
            if had_key:
                mpnn_model.key = saved_key
    return result


def _cif_write_workers() -> int:
    raw = os.environ.get('TC2_CIF_WRITE_WORKERS', '').strip()
    if raw:
        return max(1, int(raw))
    return min(4, max(1, os.cpu_count() or 1))


def commit_pooled_redesign_result(
    req: PooledRedesignRequest,
    result: PooledRedesignResult,
    *,
    allow_writes: bool = True,
) -> list[ValidatedBinder]:
    """Commit one trajectory's deferred pooled post-design outputs in exact candidate order.

    When ``allow_writes=False`` (e.g. an earlier trajectory in the same wave already hit
    campaign quota ``number_of_final_designs``), writes zero candidate CSV rows, refold
    CIFs, or dedup-ledger records and releases all claimed sequences cleanly.
    """
    def _finalize_one(
        commit: DeferredCandidateCommit,
        staged_pairs: list[tuple[str, str]] | None,
        claimed_seq: str,
    ) -> ValidatedBinder | None:
        art = commit.artifacts
        failed_filters = art['failed_filters']
        metrics = art['metrics']
        interface_pdae_scores = art['interface_pdae_scores']
        if staged_pairs is not None:
            for tmp_path, final_path in staged_pairs:
                os.replace(tmp_path, final_path)
                unpublished_staged.discard((tmp_path, final_path))
        else:
            refold_payload = art.get('refold_cif_payload')
            if refold_payload is not None:
                write_refolded_candidate(*refold_payload)
        print(
            candidate_outcome(
                commit.cand_num,
                result.candidate_count,
                result.redesign.decode_source or commit.rotation_state,
                failed_filters,
                metrics,
                bool(settings.get('binder_scaffold')),
                validation_states_keys,
            ),
            flush=True,
        )
        if req.candidates_csv:
            append_campaign_metrics(
                req.candidates_csv,
                target_ordered_row(
                    {
                        'design': f'{req.design}_candidate{commit.cand_num}',
                        'length': art['binder_len'],
                        'hash': req.design_hash,
                        'outcome': 'rejected' if failed_filters else 'passed',
                        'failed_filters': ','.join(failed_filters),
                        **(art['seq_report'] or {}),
                        **metrics,
                        **interface_pdae_scores,
                        'Timing': timing_stamp(
                            worker=os.environ.get('BINDCRAFT_WORKER_ID', '0'),
                            start=commit.reprediction_started,
                            reprediction=commit.reprediction_elapsed,
                        ),
                    },
                    result.target_order,
                ),
            )
        if req.project_folder:
            record_redesigned_sequence(req.project_folder, claimed_seq)
            recorded_seqs.add(claimed_seq)
            active_claims.discard(claimed_seq)
        if not failed_filters and art['all_states_complete']:
            return ValidatedBinder(
                art['predictions'],
                {**metrics, **interface_pdae_scores},
                commit.cand_num,
                art['model_metrics'] or {},
            )
        return None

    recorded_seqs: set[str] = set()
    active_claims: set[str] = set()
    unpublished_staged: set[tuple[str, str]] = set()
    try:
        if not allow_writes:
            return []
        settings = req.design_settings.settings
        validation_states_keys = tuple(result.redesign.validation_states)
        committed_accepted: list[ValidatedBinder] = []
        skipped_dup = False
        # Phase 1: deterministic serial dedup claiming in exact commit order.
        claimed_entries: list[tuple[DeferredCandidateCommit, str]] = []
        for commit in result.commits:
            art = commit.artifacts
            seq_to_record = commit.cand_seq or art['fallback_seq']
            if req.project_folder:
                if claim_redesigned_sequence(req.project_folder, seq_to_record):
                    skipped_dup = True
                    continue
                active_claims.add(seq_to_record)
            claimed_entries.append((commit, seq_to_record))
        # Phase 2: stage refold CIF writes in parallel under CPU default_device, then
        # atomically os.replace() in strict deterministic commit order.
        max_workers = _cif_write_workers()
        write_jobs = [(idx, commit.artifacts.get('refold_cif_payload')) for idx, (commit, _seq) in enumerate(claimed_entries) if commit.artifacts.get('refold_cif_payload') is not None]
        write_futs: dict[int, concurrent.futures.Future] = {}
        staged_by_idx: dict[int, list[tuple[str, str]]] = {}
        first_error: BaseException | None = None
        if len(write_jobs) >= 2 and max_workers > 1:
            cpu_dev = _cpu_default_device()

            def _stage_one(payload):
                staged: list[tuple[str, str]] = []
                if cpu_dev is not None:
                    with jax.default_device(cpu_dev):
                        write_refolded_candidate(*payload, stage_outputs=staged)
                else:
                    write_refolded_candidate(*payload, stage_outputs=staged)
                return staged

            with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, len(write_jobs)), thread_name_prefix='tc2_cif_write') as pool:
                for idx, payload in write_jobs:
                    write_futs[idx] = pool.submit(_stage_one, payload)
                for idx, fut in write_futs.items():
                    try:
                        staged_pairs = fut.result()
                        staged_by_idx[idx] = staged_pairs
                        unpublished_staged.update(staged_pairs)
                    except BaseException as exc:
                        if first_error is None:
                            first_error = exc
            if first_error is None:
                for idx, (commit, seq_to_record) in enumerate(claimed_entries):
                    maybe_binder = _finalize_one(commit, staged_by_idx.get(idx), seq_to_record)
                    if maybe_binder is not None and len(committed_accepted) < result.accepted_sequence_limit:
                        committed_accepted.append(maybe_binder)
        else:
            for idx, (commit, seq_to_record) in enumerate(claimed_entries):
                maybe_binder = _finalize_one(commit, None, seq_to_record)
                if maybe_binder is not None and len(committed_accepted) < result.accepted_sequence_limit:
                    committed_accepted.append(maybe_binder)
        if first_error is not None:
            raise first_error
        kept_final = (
            sorted(committed_accepted, key=lambda c: -ranking_value(c.metrics, RANKING_METRIC))[:result.kept_sequence_count]
            if skipped_dup
            else result.kept
        )
        accepted_count = len(committed_accepted) if skipped_dup else result.accepted_count
        if result.candidate_number < result.candidate_count and accepted_count < result.accepted_sequence_limit:
            print(exhausted_redesign_window(result.candidate_number, result.candidate_count), flush=True)
        print(
            redesigns_kept(
                tuple((c.candidate_number, ranking_value(c.metrics, RANKING_METRIC)) for c in kept_final),
                accepted_count,
                result.candidate_count,
                RANKING_METRIC,
            ),
            flush=True,
        )
        return kept_final
    finally:
        for tmp_path, _final_path in list(unpublished_staged):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        if req.project_folder:
            to_release: list[str] = []
            for seq in (*active_claims, *result.claimed_pending):
                if seq and seq not in recorded_seqs and seq not in to_release:
                    to_release.append(seq)
            for seq in to_release:
                try:
                    release_redesigned_sequence(req.project_folder, seq)
                except Exception:
                    pass


def redesign_and_validate_binders_pooled(
    requests: list[PooledRedesignRequest],
    structure_predictor: ProteinPredictor,
    mpnn_model: ProteinPredictor,
    validation_models: tuple[str, ...],
    *,
    commit_inline: bool = False,
) -> list[PooledRedesignResult]:
    """Run cross-trajectory pooled MPNN redesign, AF2 validation, and async CPU scoring.

    Pools candidate sequences across all trajectories in a finished wave, grouping
    strictly by identical validation state/primary-state/template-shape signature,
    and dispatches them in uniform full batches (``B=val_chunk_width``) without
    truncating to a single trajectory's ``enough_passing_sequences`` cap.

    Preserves exact per-trajectory RNG keying, dedup ordering, early-stop cutoffs,
    and deterministic ``(traj_idx, cand_idx)`` commit ordering. All disk writes and
    outcome prints are deferred into ``PooledRedesignResult.commits`` unless
    ``commit_inline=True`` is requested.
    """
    from bindcraft import _cuda_batched_val, _metal_batched_val

    m = len(requests)
    if m == 0:
        return []

    redesigns: list[RedesignContext] = []
    candidate_counts: list[int] = []
    kept_limits: list[int] = []
    accepted_limits: list[int] = []
    unbound_flags: list[bool] = []
    refold_folders: list[str | None] = []
    receptor_chains_list: list = []
    target_orders: list[tuple[str, ...]] = []
    validation_states_keys_list: list[tuple[str, ...]] = []
    cur_mpnn_keys: list[Array | None] = []

    held_report_sink: list[tuple[str, Array, int]] = []
    for req in requests:
        settings = req.design_settings.settings
        red = prepare_binder_redesign(
            req.protein_complex,
            req.design_settings,
            req.binder,
            req.target,
            req.prediction_state,
            req.target_states,
            req.predicted_states,
            req.multi_chain_binder,
            req.binder_alone_complex,
            req.design_pae,
            req.trajectory_seed,
            report_sink=held_report_sink,
        )
        c_cnt = int(settings.get('sequence_candidates', DEFAULT_SETTINGS['sequence_candidates']))
        k_cnt = int(settings.get('kept_sequences', DEFAULT_SETTINGS['kept_sequences']))
        a_lim = int(settings.get('enough_passing_sequences', DEFAULT_SETTINGS['enough_passing_sequences']) or c_cnt)
        print(binder_optimization(c_cnt), flush=True)
        redesigns.append(red)
        candidate_counts.append(c_cnt)
        kept_limits.append(k_cnt)
        accepted_limits.append(a_lim)
        unbound_flags.append(req.binder_alone_complex is not None or validates_unbound_binder(req.design_settings.filters))
        refold_folders.append(stage_folder(req.project_folder, REFOLD_STAGE) if req.project_folder else None)
        receptor_chains_list.append(receptor_chain_layouts(req.design_settings))
        target_orders.append(weighted_target_order(req.design_settings.prepared_states))
        validation_states_keys_list.append(tuple(red.validation_states))
        cur_mpnn_keys.append(req.random_key)
    if held_report_sink:
        held_counts = jax.device_get([item[1] for item in held_report_sink])
        for (chain_name, _sym, total_len), held_count in zip(held_report_sink, held_counts):
            print(f'ProteinMPNN: holding {int(held_count)} of {total_len} residue(s) of chain {chain_name}', flush=True)

    max_cand_count = max(candidate_counts, default=0)
    val_backend, raw_batch_mode, val_chunk_width = select_batched_validation_backend(max(max_cand_count * m, max_cand_count))
    val_mod = _cuda_batched_val if val_backend == 'cuda' else _metal_batched_val
    use_batched_val = (
        val_backend != 'none'
        and val_chunk_width >= 2
        and len(validation_models) > 0
        and val_mod.supports_batched_validation(structure_predictor)
        and not bool(getattr(structure_predictor, 'dropout', False))
    )
    # Pooled width lets auto Metal tier policy pick B=10 on short divisible 40-cand
    # monomer waves (and B=8 at complex_192) instead of clamping to chunk width 8.
    val_batch_width_override = None if raw_batch_mode == 'auto' else min(int(raw_batch_mode), val_chunk_width)
    effective_batch_cap = (
        None
        if (val_backend == 'metal' and raw_batch_mode == 'auto')
        else (val_chunk_width if val_chunk_width >= 2 else None)
    )

    # Per-trajectory sequence draw buffers and tracking.
    drawn_sets: list[set[str]] = [set() for _ in range(m)]
    cand_buffers: list[deque[tuple[str, dict[str, Protein], dict[str, Protein], str]]] = [deque() for _ in range(m)]
    empty_redraws: list[int] = [0] * m
    exhausted: list[bool] = [candidate_counts[t] <= 0 for t in range(m)]
    processed: list[int] = [0] * m
    candidate_numbers: list[int] = [0] * m
    accepted_binders: list[list[ValidatedBinder]] = [[] for _ in range(m)]
    commits_per_traj: list[list[DeferredCandidateCommit]] = [[] for _ in range(m)]
    claimed_all: list[list[str]] = [[] for _ in range(m)]
    mpnn_elapsed_per_traj: list[float] = [0.0] * m
    val_elapsed_per_traj: list[float] = [0.0] * m
    scoring_elapsed_per_traj: list[float] = [0.0] * m
    redraw_limit = 3

    from bindcraft.af import accel
    fixed_mpnn_batch = accel.fast_kernels_enabled()

    def _refill_buffers(need_idxs: list[int]) -> None:
        active_need = [t for t in need_idxs if not exhausted[t] and not cand_buffers[t] and empty_redraws[t] <= redraw_limit]
        if not active_need:
            return
        req_counts = [
            candidate_counts[t] if fixed_mpnn_batch else max(1, candidate_counts[t] - len(drawn_sets[t]))
            for t in active_need
        ]
        t0_mpnn = time.perf_counter()
        decoded_by_traj = _decode_wave_mpnn_batch(mpnn_model, redesigns, active_need, req_counts, cur_mpnn_keys)
        mpnn_dt = time.perf_counter() - t0_mpnn
        share = mpnn_dt / len(active_need)
        for t in active_need:
            mpnn_elapsed_per_traj[t] += share
            req = requests[t]
            fresh = 0
            for rotation_state, decoded_complex in decoded_by_traj.get(t, []):
                designed_binder = {name: decoded_complex[name].replace(flags=req.protein_complex[name].flags) for name in binder_copy_chains(req.protein_complex, req.binder)}
                seq = binder_assembly_sequence(designed_binder, req.binder)
                # Only filter against intra-trajectory duplicates and ALREADY-committed durable
                # sequences here; defer cross-trajectory claim_redesigned_sequence strictly to
                # deterministic commit order so unused candidates past early-stop never suppress
                # later trajectories.
                if seq in drawn_sets[t] or (req.project_folder and is_redesigned_sequence(req.project_folder, seq)):
                    continue
                drawn_sets[t].add(seq)
                cand_seq = seq if req.project_folder else ''
                cand_buffers[t].append((rotation_state, decoded_complex, designed_binder, cand_seq))
                fresh += 1
                if len(drawn_sets[t]) >= candidate_counts[t]:
                    break
            empty_redraws[t] = 0 if fresh else empty_redraws[t] + 1
            if empty_redraws[t] > redraw_limit and not cand_buffers[t]:
                exhausted[t] = True

    def _pull_next_for_traj(t: int) -> tuple[str, dict[str, Protein], dict[str, Protein], str] | None:
        while not exhausted[t] and not cand_buffers[t]:
            _refill_buffers([t])
        if not cand_buffers[t]:
            exhausted[t] = True
            return None
        return cand_buffers[t].popleft()

    raw_cpu_workers = os.environ.get('TC2_CPU_POSTPROCESS_WORKERS', '').strip()
    if raw_cpu_workers:
        async_workers = max(0, int(raw_cpu_workers))
    else:
        async_workers = min(4, max(1, os.cpu_count() or 1))
    if bool(getattr(structure_predictor, 'dropout', False)):
        async_workers = 0

    cpu_device = None
    if async_workers > 0:
        try:
            devs = jax.devices('cpu')
            cpu_device = devs[0] if devs else None
        except Exception:
            cpu_device = None
        if cpu_device is None:
            async_workers = 0

    wave_started = time.time()
    wave_error = False
    try:
        # Initial batched MPNN draw for all eligible trajectories in one GPU dispatch.
        _refill_buffers([t for t in range(m) if not exhausted[t]])

        with contextlib.ExitStack() as stack:
            executor = (
                stack.enter_context(concurrent.futures.ThreadPoolExecutor(max_workers=async_workers, thread_name_prefix='tc2_pool_score'))
                if async_workers > 0
                else None
            )
            while True:
                round_items: list[tuple[int, int, str, dict[str, Protein], dict[str, Protein], str, ProteinStates, dict, str | None]] = []
                # Refill any trajectory that ran dry in one batched pass before pulling.
                dry_needed = [
                    t for t in range(m)
                    if not exhausted[t]
                    and not cand_buffers[t]
                    and processed[t] < candidate_counts[t]
                    and len(accepted_binders[t]) < accepted_limits[t]
                ]
                if dry_needed:
                    _refill_buffers(dry_needed)
                for t in range(m):
                    if exhausted[t]:
                        continue
                    max_take = min(candidate_counts[t] - processed[t], accepted_limits[t] - len(accepted_binders[t]))
                    if max_take <= 0:
                        continue
                    req = requests[t]
                    for _ in range(max_take):
                        pulled = _pull_next_for_traj(t)
                        if pulled is None:
                            break
                        rotation_state, decoded_complex, designed_binder, cand_seq = pulled
                        candidate_numbers[t] += 1
                        processed[t] += 1
                        p_states = candidate_validation_states(redesigns[t], designed_binder, req.binder, unbound_flags[t])
                        st_filters = design_stage_filters(req.design_settings, p_states, 'final', campaign_filters=req.design_settings.filters)
                        p_state = req.prediction_state if req.prediction_state in p_states else None
                        round_items.append((t, candidate_numbers[t], rotation_state, decoded_complex, designed_binder, cand_seq, p_states, st_filters, p_state))
                if not round_items:
                    break

                # Group strictly by (primary_state, ordered_state_names, template_shape_sig) so mixed
                # lengths/states/templates are never co-batched wrongly.
                grouped_indices: dict[tuple, list[int]] = {}
                for pos, item in enumerate(round_items):
                    p_states, p_state = item[6], item[8]
                    st_sig = tuple(
                        (
                            sn,
                            tuple(
                                (cn, len(p_states[sn][cn]), str(p_states[sn][cn].atoms.dtype), str(p_states[sn][cn].sequence.dtype))
                                for cn in sorted(p_states[sn])
                            ),
                        )
                        for sn in sorted(p_states)
                    )
                    g_key = (p_state, tuple(p_states), st_sig)
                    grouped_indices.setdefault(g_key, []).append(pos)

                round_ensembles: list[ValidationEnsemble | None] = [None] * len(round_items)
                round_rep_starts: list[float] = [0.0] * len(round_items)
                round_rep_elapsed: list[float] = [0.0] * len(round_items)
                pre_submitted_futures: dict[int, concurrent.futures.Future] = {}
                overlap_model_cpu = async_wave_finalize_enabled() and executor is not None

                for g_key, pos_list in grouped_indices.items():
                    g_primary = g_key[0]
                    g_states = [round_items[p][6] for p in pos_list]
                    g_filters = [round_items[p][7] for p in pos_list]
                    g_keys = [requests[round_items[p][0]].random_key for p in pos_list]
                    pass_keys = g_keys if all(k is not None for k in g_keys) else None
                    call_timings: list[float] = []
                    rep_started = time.time()
                    t0_val = time.perf_counter()
                    if use_batched_val and len(pos_list) >= 2:
                        if val_backend == 'metal':
                            _on_cand_done = None
                            if overlap_model_cpu and len(validation_models) > 1:
                                def _on_cand_done(local_i, mp_i, fc_i, oor_i, _pl=pos_list):
                                    pos_i = _pl[local_i]
                                    if pos_i in pre_submitted_futures:
                                        return
                                    t_idx_i, c_num_i, rot_st_i, dec_c_i, des_b_i, _cs_i, p_st_i, st_f_i, _ps_i = round_items[pos_i]
                                    req_i = requests[t_idx_i]
                                    mp_np, dec_c_np, des_b_np, p_st_np = _snapshot_immutable_numpy_many(
                                        mp_i, dec_c_i, des_b_i, p_st_i
                                    )
                                    pre_submitted_futures[pos_i] = executor.submit(
                                        _compute_candidate_artifacts_from_model_preds,
                                        model_preds_np=mp_np,
                                        failed_conf=list(fc_i),
                                        out_of_reach=tuple(oor_i),
                                        cand_num=c_num_i,
                                        rotation_state=rot_st_i,
                                        decoded_complex=dec_c_np,
                                        designed_binder=des_b_np,
                                        protein_states_np=p_st_np,
                                        stage_filters=st_f_i,
                                        validation_models=validation_models,
                                        design_settings=req_i.design_settings,
                                        binder=req_i.binder,
                                        target=req_i.target,
                                        prediction_state=req_i.prediction_state,
                                        refold_folder=refold_folders[t_idx_i],
                                        design=req_i.design,
                                        decode_source=redesigns[t_idx_i].decode_source,
                                        validation_states_keys=validation_states_keys_list[t_idx_i],
                                        receptor_chains=receptor_chains_list[t_idx_i],
                                        candidates_csv=req_i.candidates_csv,
                                        cpu_device=cpu_device,
                                        defer_io=True,
                                    )
                            ensembles, call_counts = predict_validation_ensembles_batched(
                                structure_predictor,
                                g_states,
                                validation_models,
                                g_filters,
                                primary_state=g_primary,
                                batch_width=val_batch_width_override,
                                max_batch_cap=effective_batch_cap,
                                keys=pass_keys,
                                allow_pad_to_compiled=True,
                                out_timings=call_timings,
                                on_candidate_done=_on_cand_done,
                            )
                        else:
                            ensembles, call_counts = _cuda_batched_val.predict_validation_ensembles_batched(
                                structure_predictor,
                                g_states,
                                validation_models,
                                g_filters,
                                primary_state=g_primary,
                                batch_width=val_batch_width_override,
                                max_batch_cap=effective_batch_cap,
                                out_timings=call_timings,
                            )
                    else:
                        ensembles = []
                        call_counts = []
                        had_key = hasattr(structure_predictor, 'key')
                        saved_key = getattr(structure_predictor, 'key', None)
                        try:
                            for idx_local, st_d in enumerate(g_states):
                                if pass_keys is not None and had_key:
                                    structure_predictor.key = pass_keys[idx_local]
                                t_one = time.perf_counter()
                                with _filter_pass_cache():
                                    ens_one = predict_validation_ensemble(structure_predictor, st_d, validation_models, g_filters[idx_local], primary_state=g_primary)
                                call_timings.append(time.perf_counter() - t_one)
                                call_counts.append(sum(len(mp) for mp in ens_one.model_predictions.values()))
                                ensembles.append(ens_one)
                        finally:
                            if pass_keys is not None and had_key:
                                structure_predictor.key = saved_key
                    g_elapsed = time.perf_counter() - t0_val
                    total_timed = sum(call_timings)
                    total_calls = sum(call_counts)
                    for local_i, pos in enumerate(pos_list):
                        if total_timed > 0.0:
                            share = g_elapsed * (call_timings[local_i] / total_timed)
                        elif total_calls > 0:
                            share = g_elapsed * (call_counts[local_i] / total_calls)
                        else:
                            share = g_elapsed / len(pos_list)
                        round_ensembles[pos] = ensembles[local_i]
                        round_rep_starts[pos] = rep_started
                        round_rep_elapsed[pos] = share
                        val_elapsed_per_traj[round_items[pos][0]] += share

                # Compute pure-CPU candidate artifacts concurrently in bounded pool (zero I/O, zero JAX GPU calls).
                t0_score = time.perf_counter()
                futures_or_arts: list[tuple[concurrent.futures.Future | None, dict | None]] = []
                for pos, item in enumerate(round_items):
                    pre_fut = pre_submitted_futures.pop(pos, None)
                    if pre_fut is not None:
                        futures_or_arts.append((pre_fut, None))
                        continue
                    t_idx, c_num, rot_st, dec_c, des_b, _c_seq, p_states, st_filters, _p_state = item
                    ens = round_ensembles[pos]
                    assert ens is not None
                    req = requests[t_idx]
                    if executor is not None:
                        dec_c_snap, des_b_snap, p_states_snap, ens_snap = _snapshot_immutable_numpy_many(
                            dec_c, des_b, p_states, ens
                        )
                    else:
                        dec_c_snap, des_b_snap, p_states_snap, ens_snap = dec_c, des_b, p_states, ens
                    kwargs = dict(
                        cand_num=c_num,
                        rotation_state=rot_st,
                        decoded_complex=dec_c_snap,
                        designed_binder=des_b_snap,
                        protein_states=p_states_snap,
                        stage_filters=st_filters,
                        ensemble=ens_snap,
                        validation_models=validation_models,
                        design_settings=req.design_settings,
                        binder=req.binder,
                        target=req.target,
                        prediction_state=req.prediction_state,
                        refold_folder=refold_folders[t_idx],
                        design=req.design,
                        decode_source=redesigns[t_idx].decode_source,
                        validation_states_keys=validation_states_keys_list[t_idx],
                        receptor_chains=receptor_chains_list[t_idx],
                        candidates_csv=req.candidates_csv,
                        cpu_device=cpu_device,
                        defer_io=True,
                    )
                    if executor is not None:
                        futures_or_arts.append((executor.submit(_compute_candidate_artifacts, **kwargs), None))
                    else:
                        with _filter_pass_cache():
                            futures_or_arts.append((None, _compute_candidate_artifacts(**kwargs)))

                # Collect strictly in deterministic (traj_idx, cand_num) order.
                for pos, item in enumerate(round_items):
                    t_idx, c_num, rot_st, _dec_c, _des_b, c_seq, _p_states, _st_filters, _p_state = item
                    fut, art_val = futures_or_arts[pos]
                    art = fut.result() if fut is not None else art_val
                    assert art is not None
                    commits_per_traj[t_idx].append(
                        DeferredCandidateCommit(
                            cand_num=c_num,
                            cand_seq=c_seq,
                            rotation_state=rot_st,
                            reprediction_started=round_rep_starts[pos],
                            reprediction_elapsed=round_rep_elapsed[pos],
                            artifacts=art,
                        )
                    )
                    if not art['failed_filters'] and art['all_states_complete'] and len(accepted_binders[t_idx]) < accepted_limits[t_idx]:
                        accepted_binders[t_idx].append(
                            ValidatedBinder(
                                art['predictions'],
                                {**art['metrics'], **art['interface_pdae_scores']},
                                c_num,
                                art['model_metrics'] or {},
                            )
                        )
                score_dt = time.perf_counter() - t0_score
                score_share = score_dt / max(1, len({it[0] for it in round_items}))
                for t_idx in {it[0] for it in round_items}:
                    scoring_elapsed_per_traj[t_idx] += score_share

        _total_wave_s = time.time() - wave_started
        results: list[PooledRedesignResult] = []
        for t in range(m):
            kept = sorted(accepted_binders[t], key=lambda c: -ranking_value(c.metrics, RANKING_METRIC))[:kept_limits[t]]
            claimed_seq_set = {c.cand_seq for c in commits_per_traj[t] if c.cand_seq}
            leftover_claimed = [seq for seq in claimed_all[t] if seq not in claimed_seq_set]
            res = PooledRedesignResult(
                kept=kept,
                refold_elapsed_s=mpnn_elapsed_per_traj[t] + val_elapsed_per_traj[t] + scoring_elapsed_per_traj[t],
                mpnn_elapsed_s=mpnn_elapsed_per_traj[t],
                val_elapsed_s=val_elapsed_per_traj[t],
                scoring_elapsed_s=scoring_elapsed_per_traj[t],
                candidate_count=candidate_counts[t],
                candidate_number=candidate_numbers[t],
                accepted_count=len(accepted_binders[t]),
                accepted_sequence_limit=accepted_limits[t],
                kept_sequence_count=kept_limits[t],
                redesign=redesigns[t],
                commits=commits_per_traj[t],
                claimed_pending=leftover_claimed,
                target_order=target_orders[t],
            )
            results.append(res)
            if commit_inline:
                commit_pooled_redesign_result(requests[t], res, allow_writes=True)
        return results
    except BaseException:
        wave_error = True
        raise
    finally:
        if wave_error:
            for t in range(m):
                pf = requests[t].project_folder
                if pf:
                    for seq in claimed_all[t]:
                        if seq:
                            try:
                                release_redesigned_sequence(pf, seq)
                            except Exception:
                                pass
        try:
            from bindcraft import _cfaf2_validator
            _cfaf2_validator.release_if_low_vram()
        except Exception:
            pass
