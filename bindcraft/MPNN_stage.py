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
from bindcraft.filters import ANY_COMPLEX_STATE, _filter_pass_cache, binder_assembly_sequence, binder_chain_sequences, binder_target_contact_masks, paired_cysteine_mask, confidence_stage_filters, design_sequence_report, design_stage_filters, evaluate_design_filters, protomer_identity_fraction, validates_unbound_binder, INTERFACE_PDAE_METRICS
from bindcraft.loss import align_binder_coordinates, binder_copy_chains, chain_atom_coordinates, chain_residue_slices, multidomain_linker_residues, resolve_prediction_state
from bindcraft.protein import StructurePrediction, StructurePredictions, Protein, ResidueFlags, ProteinStates, has_residue_flag, has_resolved_atom, superposed_on_binder, write_structure, BINDER_ALONE
from bindcraft.campaign_log import candidate_outcome, redesigns_kept, exhausted_redesign_window
from bindcraft.campaign_output import RANKING_METRIC, REFOLD_STAGE, accepted_state_suffixes, append_campaign_metrics, claim_redesigned_sequence, ranking_value, record_redesigned_sequence, release_redesigned_sequence, stage_folder, structure_metadata, target_ordered_row, timing_stamp, weighted_target_order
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
    held_ceiling = int(resolved_residues.sum()) - int(designed_share * int(resolved_residues.sum()))
    if int(mobile_residues.sum()) > held_ceiling:
        released = jnp.argsort(jnp.where(mobile_residues, deviation, jnp.inf))[:int(mobile_residues.sum()) - held_ceiling]
        mobile_residues = mobile_residues.at[released].set(False)
    return mobile_residues

def imposed_residues(settings: dict, protein_complex: dict[str, Protein], binder: str, chain: str, target: str, binder_alone: Protein | None=None, design_pae: Array | None=None, trajectory_seed: int=0, cutoff: float=4.0, report: bool=False) -> Array:
    """The residues of one binder chain imposed on the ProteinMPNN output, read off the settings."""
    held = jnp.zeros(len(protein_complex[chain]), dtype=bool)
    induced_fit = None

    if binder_alone is not None: #induced fit case: hold what moves between the two states
        induced_fit = induced_fit_mobile_residues(protein_complex[chain], binder_alone, float(settings.get('induced_fit_mpnn_threshold', 2.0)), int(settings.get('induced_fit_mpnn_shell', 1)), float(settings.get('induced_fit_mpnn_designed_share', INDUCED_FIT_DESIGNED_SHARE)))
        held = held | induced_fit

    if not settings.get('redesign_interface', DEFAULT_SETTINGS['redesign_interface']) or induced_fit is not None:
        held = held | binder_target_contact_masks(protein_complex[chain], protein_complex[target], cutoff)[0]

    if settings.get('binder_scaffold'): #fold conditioning case: hold the scaffold framework
        held = held | has_residue_flag(protein_complex[chain].flags, ResidueFlags.TEMPLATE)

    if design_pae is not None and settings.get('weights_multidomain') and settings.get('mpnn_fix_linker', True):
        span = chain_residue_slices(protein_complex)[chain] #multi-domain case: hold the inter-domain linker
        held = held | multidomain_linker_residues(settings, protein_complex[chain], design_pae[span, span], trajectory_seed)

    if settings.get('weights_disulfide'): #disulfide staple case: hold the pair Binder_Disulfides counts
        held = held | jnp.asarray(paired_cysteine_mask(protein_complex, binder, chain, float(settings.get('disulfide_distance', 3.8)), sequence_separation=int(settings.get('disulfide_sequence_separation', 3))))

    if report:
        print(f'ProteinMPNN: holding {int(held.sum())} of {len(protein_complex[chain])} residue(s) of chain {chain}', flush=True)
    return held

def mark_redesign_residues(protein_complex: dict[str, Protein], binder: str, target: str, settings: dict, cutoff: float=4.0, multi_chain_binder: tuple[str, ...]=(), report: bool=False, **trajectory) -> dict[str, Protein]:
    redesign_complex = dict(protein_complex)
    redesign_complex[target] = protein_complex[target].replace(flags=(protein_complex[target].flags & _NOT_DESIGN).astype(jnp.uint8))
    held_residue_masks = {name: imposed_residues(settings, protein_complex, binder, name, target, cutoff=cutoff, report=report, **trajectory)
                          for name in binder_copy_chains(protein_complex, binder)}
    if multi_chain_binder:
        tied_residues = jnp.stack([held_residue_masks[name] for name in multi_chain_binder]).any(0)
        held_residue_masks.update({name: tied_residues for name in multi_chain_binder})
    for name, held_residues in held_residue_masks.items():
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
    if any((not has_resolved_atom(protein_complex[binder].atom_mask, 'CA').any() for protein_complex in target_states.values())):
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
    predictions: StructurePredictions = {}
    for name in protein_states:
        state_outputs = [model_outputs[name] for model_outputs in model_predictions.values() if name in model_outputs]
        if not state_outputs:
            continue
        metric_names = {metric_name for output in state_outputs for metric_name in output.metrics} - DESIGN_ONLY_METRICS
        metrics = {}
        for metric_name in metric_names:
            values = [output.metrics[metric_name] for output in state_outputs if metric_name in output.metrics]
            metrics[metric_name] = sum(values) / len(values)
        predictions[name] = StructurePrediction(protein_complex=state_outputs[0].protein_complex, metrics=metrics)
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
    out_timings: list[float] | None = None,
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
    if n == 0:
        if out_timings is not None:
            out_timings[:] = []
        return [], []
    if n == 1:
        sf0 = candidate_stage_filters[0] if candidate_stage_filters else None
        t0 = time.perf_counter()
        ens0 = predict_validation_ensemble(structure_predictor, candidate_states[0], models, sf0, primary_state=primary_state)
        dt0 = time.perf_counter() - t0
        calls0 = sum(len(mp) for mp in ens0.model_predictions.values())
        if out_timings is not None:
            out_timings[:] = [dt0]
        return [ens0], [calls0]

    fast_on = accel.fast_kernels_enabled()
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
        t0 = time.perf_counter()
        preds = _metal_batched_val.batched_predict_candidates(
            structure_predictor,
            complexes,
            model_name,
            batch_size=batch_width,
            max_batch_cap=max_batch_cap,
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
                        continue
                if p_oor_f:
                    p_model_preds = {m: {st_name: ps[st_name]} for m, ps in model_preds[i].items() if st_name in ps}
                    oor = checks_out_of_reach(p_oor_f, p_only_states, p_model_preds, len(models))
                    if oor:
                        out_of_reach_res[i] = tuple(oor)
                        active[i] = False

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
                continue
            if r_oor_f and model_number < len(models):
                oor = checks_out_of_reach(r_oor_f, p_states, model_preds[i], len(models))
                if oor:
                    out_of_reach_res[i] = tuple(oor)
                    active[i] = False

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

def prepare_binder_redesign(protein_complex: dict[str, Protein], design_settings: BinderDesignSettings, binder: str, target: str, prediction_state: str, target_states: ProteinStates | None=None, predicted_states: ProteinStates | None=None, multi_chain_binder: tuple[str, ...]=(), binder_alone_complex: dict[str, Protein] | None=None, design_pae: Array | None=None, trajectory_seed: int=0) -> RedesignContext:
    settings = design_settings.settings
    trajectory = {'binder_alone': binder_alone_complex[binder] if binder_alone_complex else None, 'design_pae': design_pae, 'trajectory_seed': trajectory_seed}
    redesign_complex = mark_redesign_residues(protein_complex, binder, target, settings, multi_chain_binder=multi_chain_binder, report=True, **trajectory)
    #a detarget is validated against but never decoded on
    detarget_states = {state.name for state in design_settings.prepared_states if state.objective == 'detarget'}
    predicted_target_states = {name: state_complex for name, state_complex in (predicted_states or {}).items() if name not in detarget_states}
    decode_states = prepare_multitarget_redesign(predicted_target_states, binder, settings, multi_chain_binder=multi_chain_binder, **trajectory) if len(predicted_target_states) > 1 else {prediction_state: redesign_complex}
    #multitargeting: tied redesign reads every target at once
    joint_decode_states = decode_states if len(decode_states) > 1 and settings.get('multitarget_tied_redesign', True) else {}
    return RedesignContext(decode_states, joint_decode_states, target_states or {prediction_state: redesign_complex}, multi_chain_binder, '+'.join(joint_decode_states))

def distinct_sequence_candidates(mpnn_model: ProteinPredictor, redesign: RedesignContext, protein_complex: dict[str, Protein], binder: str, candidate_count: int, project_folder: str | None=None, redraws: int=3, *, _claimed_out: list[str] | None=None):
    from bindcraft.af import accel
    drawn: set[str] = set()
    empty_redraws = 0
    fixed_batch = accel.fast_kernels_enabled()
    while len(drawn) < candidate_count and empty_redraws <= redraws:
        fresh = 0
        request_count = candidate_count if fixed_batch else (candidate_count - len(drawn))
        for rotation_state, decoded_complex in decode_sequence_candidates(mpnn_model, redesign.decode_states, redesign.joint_decode_states, request_count):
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

def write_refolded_candidate(refold_folder: str, candidate: str, predictions: StructurePredictions, prediction_state: str, failed_filters: list[str], settings: dict, receptor_chains: dict[str, tuple[tuple[str, int, int], ...]] | None=None, design_settings: BinderDesignSettings | None=None, protein_states: ProteinStates | None=None) -> str | None:
    """Keep the complexes one redesigned sequence refolded to, one per target it was scored against.

    A multitarget candidate is scored on every target, so a single complex left the stage unable to say
    which target it was, and the other targets unreadable. The suffixes come from the ranking stage's own
    accepted_state_suffixes, so a design reads the same in both stages; below two targets that helper
    returns no suffix and the name is unchanged."""
    if failed_filters and not settings.get('save_failed_refolds', DEFAULT_SETTINGS['save_failed_refolds']):
        return None
    prediction_state = resolve_prediction_state(predictions, prediction_state)
    prediction = predictions[prediction_state]
    metadata = structure_metadata('', {}, **{'design': candidate, 'outcome': 'rejected' if failed_filters else 'passed', **({'failed_filters': ','.join(failed_filters)} if failed_filters else {})})
    state_suffixes = accepted_state_suffixes(design_settings.prepared_states, predictions) if design_settings else {}
    #a target that does not hold its own frame is superposed on the binder, so the targets can be read against each other
    framed_states = states_holding_the_frame({name: state for name, state in protein_states.items() if name != BINDER_ALONE}, frame_holding_target(design_settings), design_settings.target_chain_prefix) if design_settings and protein_states else set(predictions)
    written = os.path.join(refold_folder, 'Complexes', f'{candidate}{state_suffixes.get(prediction_state, "")}.cif')
    write_structure(prediction.protein_complex, written, plddt=prediction.metrics.get('plddt'), metadata={**metadata, 'state': prediction_state}, receptor_chains=receptor_chains)
    for target_state in predictions:
        if target_state in (prediction_state, BINDER_ALONE):
            continue
        state = predictions[target_state]
        state_complex = state.protein_complex if target_state in framed_states else superposed_on_binder(state.protein_complex, prediction.protein_complex)
        write_structure(state_complex, os.path.join(refold_folder, 'Complexes', f'{candidate}{state_suffixes.get(target_state, f"_{target_state}")}.cif'), plddt=state.metrics.get('plddt'), metadata={**metadata, 'state': target_state}, receptor_chains=receptor_chains)
    if BINDER_ALONE in predictions and settings.get('save_binder_monomers', DEFAULT_SETTINGS['save_binder_monomers']):
        monomer = predictions[BINDER_ALONE]
        write_structure(superposed_on_binder(monomer.protein_complex, prediction.protein_complex), os.path.join(refold_folder, 'BinderMonomer', f'{candidate}_monomer.cif'), plddt=monomer.metrics.get('plddt'), metadata=metadata, receptor_chains=receptor_chains)
    return written

def select_batched_validation_backend(candidate_count: int) -> tuple[str, int | str, int]:
    """Select batched validation backend, giving the active accelerator strict priority."""
    from bindcraft import _accel_cuda, _apple, _cuda_batched_val, _metal_batched_val

    on_metal = _apple.is_metal_backend()
    try:
        on_tpu = (not on_metal) and (jax.default_backend().lower() == 'tpu')
    except Exception:
        on_tpu = False
    on_cuda = (not on_metal) and (not on_tpu) and _accel_cuda.is_cuda_backend()
    cuda_raw_mode = _cuda_batched_val.parse_cuda_val_batch_size()
    cuda_chunk_width = _cuda_batched_val.cuda_val_chunk_size(candidate_count)
    metal_raw_mode = _metal_batched_val.parse_metal_val_batch_size()
    metal_chunk_width = _metal_batched_val.metal_val_chunk_size(candidate_count)
    if on_metal:
        if metal_chunk_width >= 2:
            return 'metal', metal_raw_mode, metal_chunk_width
        return 'none', 'auto', 1
    if on_tpu:
        return 'none', 'auto', 1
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


def _snapshot_immutable_numpy(value):
    """Copy JAX/NumPy array leaves to immutable host NumPy arrays for thread-safe CPU post-processing."""
    if isinstance(value, Protein):
        return value.replace(
            sequence=_snapshot_immutable_numpy(value.sequence),
            atoms=_snapshot_immutable_numpy(value.atoms),
            atom_mask=_snapshot_immutable_numpy(value.atom_mask),
            flags=_snapshot_immutable_numpy(value.flags),
            residue_index=_snapshot_immutable_numpy(value.residue_index),
        )
    if isinstance(value, StructurePrediction):
        metrics = {
            k: _snapshot_immutable_numpy(v)
            for k, v in value.metrics.items()
            if k != 'distogram'
        }
        return StructurePrediction(protein_complex=_snapshot_immutable_numpy(value.protein_complex), metrics=metrics)
    if isinstance(value, ValidationEnsemble):
        return ValidationEnsemble(
            _snapshot_immutable_numpy(value.predictions),
            _snapshot_immutable_numpy(value.model_predictions),
            list(value.failed_confidence),
            tuple(value.out_of_reach),
        )
    if isinstance(value, dict):
        return {k: _snapshot_immutable_numpy(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(_snapshot_immutable_numpy(v) for v in value)
    if isinstance(value, list):
        return [_snapshot_immutable_numpy(v) for v in value]
    if hasattr(value, 'shape') and hasattr(value, 'dtype'):
        arr = np.array(jax.device_get(value), copy=True)
        arr.setflags(write=False)
        return arr
    return value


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
        if refold_folder:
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

    val_backend, raw_batch_mode, val_chunk_width = select_batched_validation_backend(candidate_count)
    effective_batch_cap = min(val_chunk_width, accepted_sequence_limit) if val_chunk_width >= 2 else None
    val_batch_width_override = None if raw_batch_mode == 'auto' else (
        min(int(raw_batch_mode), effective_batch_cap) if effective_batch_cap is not None else int(raw_batch_mode)
    )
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

    with contextlib.ExitStack() as stack:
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
            dec_np = _snapshot_immutable_numpy(decoded_complex)
            db_np = _snapshot_immutable_numpy(designed_binder)
            ps_np = _snapshot_immutable_numpy(protein_states)
            ens_np = _snapshot_immutable_numpy(ensemble)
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
                        if val_backend == 'metal':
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
    kept = sorted(accepted_binders, key=lambda candidate: -ranking_value(candidate.metrics, RANKING_METRIC))[:kept_sequence_count]
    if candidate_number < candidate_count and len(accepted_binders) < accepted_sequence_limit:
        print(exhausted_redesign_window(candidate_number, candidate_count), flush=True)
    print(redesigns_kept(tuple((candidate.candidate_number, ranking_value(candidate.metrics, RANKING_METRIC)) for candidate in kept), len(accepted_binders), candidate_count, RANKING_METRIC), flush=True)
    return kept
