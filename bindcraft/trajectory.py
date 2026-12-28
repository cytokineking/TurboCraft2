# Portions Copyright (c) 2026 Martin Pacesa, University of Zurich, and the BindCraft2 contributors (see LICENSES/BindCraft2-SAL.txt).
# Modifications and additions Copyright (c) 2026 Ariax Bio, LLC (see LICENSE).
# SPDX-License-Identifier: LicenseRef-BindCraft2-SAL AND LicenseRef-AriaxBio-SAL-1.1
from bindcraft._engine import kernel_env
from bindcraft._engine import cuda as cuda_engine
from bindcraft._engine import metal as metal_engine
import math
import os
import threading
import time
from collections import OrderedDict
from collections.abc import MutableMapping
import jax
import jax.numpy as jnp
from typing import Any, Callable, NamedTuple
from jax import Array
from bindcraft.campaign_log import hallucination_successful, stage_outcome
from bindcraft.campaign_output import trajectory_output_path
from bindcraft.trajectory_output import TrajectoryRecorder
from bindcraft.epitope_targeting import force_epitope_targeting, restore_wild_type_targets
from bindcraft.prediction import ProteinPredictor, DifferentiableProteinPredictor, collect_shared_chains, split_residue_arrays_by_chain, update_shared_sequences
from bindcraft.filters import binder_beta_sheet_fraction_metric, design_stage_filters, evaluate_design_filters, induced_fit_interface_rmsd_metric, induced_fit_tm_metric, passes_design_filters
from bindcraft.protein_preparation import receptor_chain_layouts, initialize_design_trajectory
from bindcraft.loss import DesignLoss, binder_alone_design_losses, compiled_weighted_design_loss, freeze_induced_fit_interface, induced_fit_hinge_names, induced_fit_reference_losses, interface_mask_residues, weighted_design_loss
from bindcraft.sequence_optimization import SequenceAnnealingOptimizer, OneHotSequenceOptimizer, SequenceOptimizer, SequenceMutationSampler, SemigreedySequenceSampler, LogitSequenceOptimizer, OMITTED_AMINO_ACID_LOGIT, INTERFACE_CUTOFF, finite_grad_guard_enabled, omitted_amino_acid_mask, pseudo_beta_interface_mask
from bindcraft.protein import recorded_number, BINDER_ALONE, Protein, ResidueFlags, StructurePrediction, StructurePredictions, ProteinStates, has_residue_flag, is_binder_chain, is_target_chain, target_chain_name, write_structure
from bindcraft.target_schedule import DesignSchedule, FixedTargetSchedule, IterationLimitedDesignSchedule, MultitargetSchedule, build_design_schedule, build_target_schedule, losses_for_active_states, rotating_round_predictions, stage_filter_predictions
from bindcraft.settings import BinderDesignSettings, DEFAULT_SETTINGS, design_stage_rounds, merged_gradient_sequence_updates

STAGE_NAMES = ('screen', 'refine', 'anneal', 'harden')

class TrajectoryState(NamedTuple):
    protein_states: ProteinStates
    predictions: StructurePredictions
    design_target_states: ProteinStates
    losses: dict[str, DesignLoss]
    binder_alone_reference: StructurePrediction | None = None
    failed: tuple[str, ...] = ()

class StageOperation(NamedTuple):
    name: str
    apply: Callable[[TrajectoryState], TrajectoryState]

class DesignStage(NamedTuple):
    name: str
    sequence_optimizer: SequenceOptimizer
    dropout: bool
    prepare: tuple[StageOperation, ...] = ()
    review: tuple[StageOperation, ...] = ()
    advance: tuple[StageOperation, ...] = ()

def primary_target_state(protein_states: ProteinStates) -> str:
    names = [name for name in protein_states if name != BINDER_ALONE]
    return names[0] if names else next(iter(protein_states))

def binder_alone_state(protein_states: ProteinStates, bound_state: str, target_chain: str) -> ProteinStates:
    return {BINDER_ALONE: {name: protein for name, protein in protein_states[bound_state].items() if not is_target_chain(name, target_chain)}}

def binder_alone_switch_metrics(protein_states: ProteinStates, predictions: StructurePredictions, losses: dict[str, DesignLoss]) -> dict[str, float | None]:
    interface_name = next((name for name in induced_fit_hinge_names(losses) if name.split('.')[0] == 'induced_fit_interface'), None)
    interface_parameters = losses[interface_name].function.keywords if interface_name else {}
    interface_rmsd = induced_fit_interface_rmsd_metric(protein_states, predictions, cutoff=float(interface_parameters.get('cutoff', 8.0)), interface_residues=interface_mask_residues(losses[interface_name].interface_mask)) if interface_name else None
    return {'binder_alone_plddt': float(predictions[BINDER_ALONE].metrics['plddt'].mean()), 'interface_rmsd': interface_rmsd, 'induced_fit_tm': induced_fit_tm_metric(protein_states, predictions)}

def binder_alone_switch_reached(metrics: dict[str, float | None], losses: dict[str, DesignLoss], minimum_plddt: float) -> bool:
    if metrics['binder_alone_plddt'] < minimum_plddt:
        return False
    for name in induced_fit_hinge_names(losses):
        parameters = losses[name].function.keywords
        if name.split('.')[0] == 'induced_fit_interface' and (metrics['interface_rmsd'] or 0.0) < float(parameters.get('interface_rmsd_target', 3.0)):
            return False
    return True

def binder_alone_reference_refresh(design_model: ProteinPredictor, design_settings: BinderDesignSettings) -> Callable[..., StructurePredictions | None]:
    interval = max(1, int(design_settings.settings.get('induced_fit_monomer_chunk', 5)))
    def refresh(protein_states: ProteinStates, sequence_updates: int, sequence_optimizer: SequenceOptimizer | None=None) -> StructurePredictions | None:
        if sequence_updates % interval:
            return None
        sequence_parameters = dict(zip(('softmax_weight', 'one_hot_weight', 'temperature', 'logit_scale'), sequence_optimizer.sequence_parameters())) if sequence_optimizer is not None else {}
        return design_model.predict(binder_alone_state(protein_states, primary_target_state(protein_states), design_settings.target_chain_prefix), **sequence_parameters)
    return refresh

def run_binder_alone_optimization_block(protein_states: ProteinStates, bound_predictions: StructurePredictions, design_model: DifferentiableProteinPredictor, losses: dict[str, DesignLoss], design_settings: BinderDesignSettings, design_stage: str, multi_chain_binders: tuple[tuple[str, ...], ...]=(), recorder: TrajectoryRecorder | None=None) -> tuple[ProteinStates, StructurePredictions]:
    settings = design_settings.settings
    maximum_steps = int(settings.get('induced_fit_monomer_steps', 30))
    if maximum_steps < 1 or not induced_fit_hinge_names(losses):
        return protein_states, bound_predictions
    target_chain = settings.get('target_chain', 'target')
    bound_state = primary_target_state(protein_states)
    monomer_states = binder_alone_state(protein_states, bound_state, target_chain)
    monomer_losses = binder_alone_design_losses(losses, bound_state)
    reference_predictions = {bound_state: bound_predictions[bound_state]}
    sequence_optimizer = SequenceAnnealingOptimizer(iterations=maximum_steps, multi_chain_binders=multi_chain_binders)
    chunk_size, completed_steps, metrics = max(1, int(settings.get('induced_fit_monomer_chunk', 5))), 0, {}
    combined_predictions = None
    while completed_steps < maximum_steps:
        block_steps = min(chunk_size, maximum_steps - completed_steps)
        monomer_states, monomer_predictions = run_gradient_design_stage(monomer_states, design_model, monomer_losses, sequence_optimizer, FixedTargetSchedule(block_steps), record_sequence_update=recorder, reference_predictions=reference_predictions, first_sequence_update=completed_steps)
        if monomer_predictions is None:
            break
        completed_steps += block_steps
        combined_states = {**transfer_binder_sequences(protein_states, monomer_states), **monomer_states}
        combined_predictions = {**bound_predictions, **monomer_predictions}
        metrics = binder_alone_switch_metrics(combined_states, combined_predictions, losses)
        if settings.get('induced_fit_monomer_adaptive', True) and binder_alone_switch_reached(metrics, losses, float(settings.get('induced_fit_monomer_plddt', 0.7))):
            break
    measured = ' '.join(f'{name}={recorded_number(value)}' for name, value in metrics.items() if value is not None)
    print(f'induced fit: binder-alone block after {design_stage}, {completed_steps}/{maximum_steps} steps; {measured}', flush=True)
    if combined_predictions is None:
        return protein_states, bound_predictions
    return transfer_binder_sequences(protein_states, monomer_states), combined_predictions

def transfer_binder_sequences(target_states: ProteinStates, designed_states: ProteinStates) -> ProteinStates:
    return update_shared_sequences(target_states, collect_shared_chains(designed_states)[1])

def pooled_stage_predictions(design_model: ProteinPredictor, protein_states: ProteinStates, filter_models: int, sequence_parameters: dict[str, Array] | None=None) -> StructurePredictions:
    models, sequence_parameters = (tuple(getattr(design_model, 'models', ()))[:filter_models], sequence_parameters or {})
    if len(models) < 2:
        return design_model.predict(protein_states, **sequence_parameters)
    pooled = [design_model.predict(protein_states, model=model, **sequence_parameters) for model in models]
    return {name: StructurePrediction(protein_complex=pooled[0][name].protein_complex, metrics={metric: sum(prediction[name].metrics[metric] for prediction in pooled) / len(pooled) for metric in pooled[0][name].metrics}) for name in pooled[0]}

def rotating_stage_filter_round(design_settings: BinderDesignSettings, target_schedule: DesignSchedule, protein_states: ProteinStates, design_stage: str) -> Callable[[ProteinStates, StructurePredictions], bool] | None:
    if not design_settings.settings.get('multitarget_best_round') or len(design_settings.prepared_states) < 2:
        return None
    stage_filters = design_stage_filters(design_settings, protein_states, design_stage)
    def round_passes_stage_filter(round_states: ProteinStates, predictions: StructurePredictions) -> bool:
        return passes_design_filters(stage_filters, round_states, rotating_round_predictions(target_schedule, predictions)) is True
    return round_passes_stage_filter if stage_filters else None

def _first_iptm_scalar(predictions: StructurePredictions):
    for state_name, pred in predictions.items():
        if state_name == BINDER_ALONE:
            continue
        metrics = getattr(pred, 'metrics', None)
        if metrics is not None and 'iptm' in metrics:
            return metrics['iptm']
    return None


def cuda_async_step_enabled() -> bool:
    """Use the single-step async pipeline by default on CUDA."""
    from bindcraft._engine import tpu
    if metal_engine.is_metal_backend() or tpu.is_tpu_backend():
        return False
    raw = kernel_env('BC2_CUDA_ASYNC_STEP', '').strip().lower()
    if not raw:
        return cuda_engine.is_cuda_backend()
    return raw in ('1', 'true', 't', 'yes', 'y', 'on')


def metal_fused_session_enabled() -> bool:
    """Use prepare_gradient_step_session by default on Metal (opt-out via TC2_METAL_FUSED_SESSION=0)."""
    from bindcraft._engine import tpu
    if cuda_engine.is_cuda_backend() or tpu.is_tpu_backend():
        return False
    raw = kernel_env('TC2_METAL_FUSED_SESSION', '').strip().lower()
    if raw:
        return raw in ('1', 'true', 't', 'yes', 'y', 'on')
    return metal_engine.is_metal_backend()


ENV_TPU_MUTATE_HOIST_SYNC = 'BC2_TPU_MUTATE_HOIST_SYNC'
ENV_TPU_STRIP_BEST_DISTOGRAM = 'BC2_TPU_STRIP_BEST_DISTOGRAM'
_FALSE_ENV_VALUES = frozenset({'0', 'false', 'f', 'no', 'n', 'off'})
_T1_SELECT_BEST_CACHE: OrderedDict[tuple, Callable] = OrderedDict()
_T1_SELECT_BEST_LOCK = threading.Lock()
_MAX_T1_SELECT_BEST_CACHE = 16
_T1_MUTATE_STEP_CACHE: OrderedDict[tuple, Callable] = OrderedDict()
_T1_MUTATE_STEP_LOCK = threading.Lock()
_MAX_T1_MUTATE_STEP_CACHE = 16
_ORIG_COMPILED_WEIGHTED_DESIGN_LOSS = compiled_weighted_design_loss


def tpu_mutate_hoist_sync_enabled() -> bool:
    """Hoist host syncs out of T=1 mutate loop by default on TPU (opt-out ``BC2_TPU_MUTATE_HOIST_SYNC=0``)."""
    raw = os.environ.get(ENV_TPU_MUTATE_HOIST_SYNC, '').strip().lower()
    if raw:
        return raw not in _FALSE_ENV_VALUES
    try:
        from bindcraft._engine import tpu
        return bool(tpu.is_tpu_backend())
    except Exception:
        return False


def _strip_best_distogram_enabled() -> bool:
    if metal_engine.is_metal_backend():
        return kernel_env('TC2_METAL_STRIP_BEST_DISTOGRAM', '1').strip().lower() not in _FALSE_ENV_VALUES
    raw_metal = kernel_env('TC2_METAL_STRIP_BEST_DISTOGRAM', '').strip().lower()
    if jax.default_backend() == 'cpu' and raw_metal:
        return raw_metal not in _FALSE_ENV_VALUES
    from bindcraft._engine import tpu
    cuda = cuda_engine.is_cuda_backend()
    on_tpu = tpu.is_tpu_backend()
    key = ENV_TPU_STRIP_BEST_DISTOGRAM if on_tpu or (
        not cuda and ENV_TPU_STRIP_BEST_DISTOGRAM in os.environ
    ) else 'BC2_CUDA_STRIP_BEST_DISTOGRAM'
    raw = kernel_env(key, '').strip().lower()
    return raw not in _FALSE_ENV_VALUES if raw else cuda or on_tpu


_TRUE_ENV_VALUES = frozenset({'1', 'true', 't', 'yes', 'y', 'on'})


def _t1_zero_sync_enabled() -> bool:
    """Metal default-ON T=1 zero-sync (CUDA/TPU disabled)."""
    if metal_engine.is_metal_backend():
        return kernel_env('TC2_METAL_T1_ZERO_SYNC', '1').strip().lower() not in _FALSE_ENV_VALUES
    from bindcraft._engine import tpu
    if tpu.is_tpu_backend():
        return False
    if not cuda_engine.is_cuda_backend() and kernel_env('TC2_METAL_T1_ZERO_SYNC', '').strip():
        return kernel_env('TC2_METAL_T1_ZERO_SYNC').strip().lower() not in _FALSE_ENV_VALUES
    return False


def _strip_single_prediction_distogram(pred):
    """Return a shallow prediction copy without ``distogram``, avoiding lazy materialization."""
    raw_metrics_holder = getattr(pred, '_metrics', None)
    raw_metrics = getattr(raw_metrics_holder, '_raw', None)
    if isinstance(raw_metrics_holder, MutableMapping) and isinstance(raw_metrics, MutableMapping) and 'distogram' in raw_metrics:
        new_metrics = {k: v for k, v in raw_metrics.items() if k != 'distogram'}
        clone = pred.__class__.__new__(pred.__class__)
        clone.__dict__.update(pred.__dict__)
        clone._metrics = raw_metrics_holder.__class__(
            new_metrics,
            raw_metrics_holder._chain_lengths,
            raw_metrics_holder._true_lengths,
        )
        return clone
    metrics = getattr(pred, 'metrics', None)
    if isinstance(metrics, MutableMapping) and 'distogram' in metrics:
        return StructurePrediction(
            protein_complex=pred.protein_complex,
            metrics={k: v for k, v in metrics.items() if k != 'distogram'},
        )
    return pred


def _strip_predictions_distogram(predictions: StructurePredictions | None) -> StructurePredictions | None:
    """Strip ``distogram`` from every state in ``predictions`` without mutating the input."""
    if predictions is None:
        return None
    stripped: StructurePredictions = {}
    changed = False
    for state_name, pred in predictions.items():
        new_pred = _strip_single_prediction_distogram(pred)
        stripped[state_name] = new_pred
        if new_pred is not pred:
            changed = True
    return stripped if changed else predictions


def _is_array_like(val) -> bool:
    return isinstance(val, jax.Array) or (hasattr(val, 'shape') and hasattr(val, 'dtype'))


def _t1_pred_meta_sig(meta) -> tuple:
    return tuple(
        (m[0], m[1], m[3], m[4], m[5]) if m[1] == 'lazy' else (m[0], m[1], m[2])
        for m in meta
    )


def _t1_pred_tree_sig(packed) -> tuple:
    meta, tree = packed
    treedef = jax.tree_util.tree_structure(tree)
    leaves = jax.tree_util.tree_leaves(tree)
    leaf_sig = tuple((tuple(leaf.shape), str(leaf.dtype)) for leaf in leaves)
    return (_t1_pred_meta_sig(meta), treedef, leaf_sig)


def _t1_tree_leaf_sig(tree) -> tuple:
    return tuple((leaf.shape, str(leaf.dtype)) for leaf in jax.tree_util.tree_leaves(tree))


def _t1_extract_pred_tree(predictions: StructurePredictions, *, strip_distogram: bool = True):
    """Convert ``StructurePredictions`` into a pure array pytree + metadata, or None if unsupported."""
    meta = []
    tree = {}
    for sn, pred in predictions.items():
        raw_holder = getattr(pred, '_metrics', None)
        raw_metrics = getattr(raw_holder, '_raw', None)
        src_complex = getattr(pred, '_source_complex', None)
        if (
            isinstance(raw_holder, MutableMapping)
            and isinstance(raw_metrics, MutableMapping)
            and getattr(pred, '_protein_complex', None) is None
            and isinstance(src_complex, dict)
            and getattr(pred, '_positions', None) is not None
            and getattr(pred, '_mask', None) is not None
        ):
            clean_raw = {k: v for k, v in raw_metrics.items() if (not strip_distogram or k != 'distogram')}
            if not (_is_array_like(pred._positions) and _is_array_like(pred._mask)):
                return None
            if not all(_is_array_like(v) for v in clean_raw.values()):
                return None
            src_tree = {}
            for cn, prot in src_complex.items():
                if not isinstance(prot, Protein):
                    return None
                fields = (prot.sequence, prot.atoms, prot.atom_mask, prot.flags, prot.residue_index)
                if not all(_is_array_like(f) for f in fields):
                    return None
                src_tree[cn] = fields
            # Store source_complex arrays in the pytree so winning-round coordinates
            # stay strictly paired with the winning round's sequence (never step 0's).
            tree[sn] = (pred._positions, pred._mask, clean_raw, src_tree)
            meta.append((sn, 'lazy', pred, raw_holder._chain_lengths, raw_holder._true_lengths, tuple(src_complex.keys()), tuple(sorted(clean_raw.keys()))))
        elif isinstance(pred, StructurePrediction) and isinstance(pred.metrics, MutableMapping):
            clean_m = {k: v for k, v in pred.metrics.items() if (not strip_distogram or k != 'distogram')}
            if not all(_is_array_like(v) for v in clean_m.values()):
                return None
            comp_tree = {}
            for cn, prot in pred.protein_complex.items():
                if not isinstance(prot, Protein):
                    return None
                fields = (prot.sequence, prot.atoms, prot.atom_mask, prot.flags, prot.residue_index)
                if not all(_is_array_like(f) for f in fields):
                    return None
                comp_tree[cn] = fields
            tree[sn] = (comp_tree, clean_m)
            meta.append((sn, 'eager', tuple(pred.protein_complex.keys()), None, None, None, tuple(sorted(clean_m.keys()))))
        else:
            return None
    return tuple(meta), tree


def _t1_rebuild_preds_from_tree(meta, tree) -> StructurePredictions:
    out: StructurePredictions = {}
    for sn, kind, ref_or_keys, c_lens, t_lens, src_chains, _m_keys in meta:
        if kind == 'lazy':
            pos, mask, raw_m, src_tree = tree[sn]
            clone = ref_or_keys.__class__.__new__(ref_or_keys.__class__)
            clone.__dict__.update(ref_or_keys.__dict__)
            clone._positions = pos
            clone._mask = mask
            clone._source_complex = {cn: Protein(*src_tree[cn]) for cn in src_chains}
            clone._protein_complex = None
            clone._metrics = ref_or_keys._metrics.__class__(raw_m, c_lens, t_lens)
            out[sn] = clone
        else:
            comp_tree, clean_m = tree[sn]
            out[sn] = StructurePrediction(
                protein_complex={cn: Protein(*comp_tree[cn]) for cn in ref_or_keys},
                metrics=clean_m,
            )
    return out


def _t1_extract_states_tree(states: ProteinStates):
    tree = {}
    for sn, comp in states.items():
        if not isinstance(comp, dict):
            return None
        comp_tree = {}
        for cn, prot in comp.items():
            if not isinstance(prot, Protein):
                return None
            fields = (prot.sequence, prot.atoms, prot.atom_mask, prot.flags, prot.residue_index)
            if not all(_is_array_like(f) for f in fields):
                return None
            comp_tree[cn] = fields
        tree[sn] = comp_tree
    return tree


def _t1_rebuild_states_from_tree(states_tree) -> ProteinStates:
    return {
        sn: {cn: Protein(*fields) for cn, fields in comp_tree.items()}
        for sn, comp_tree in states_tree.items()
    }


def _get_t1_select_best_fn(cache_key: tuple) -> Callable:
    with _T1_SELECT_BEST_LOCK:
        fn = _T1_SELECT_BEST_CACHE.get(cache_key)
        if fn is not None:
            _T1_SELECT_BEST_CACHE.move_to_end(cache_key)
            return fn

    @jax.jit
    def _update(
        loss_val,
        valid_val,
        alive_in,
        has_finite_in,
        valid_steps_in,
        best_loss_in,
        cand_states_tree,
        cand_preds_tree,
        best_states_tree,
        best_preds_tree,
        dyn_next_tree,
        dyn_prev_tree,
        next_opt_state,
        prev_opt_state,
    ):
        loss_dtype = jnp.result_type(loss_val, best_loss_in)
        loss_arr = jnp.asarray(loss_val, dtype=loss_dtype)
        best_arr = jnp.asarray(best_loss_in, dtype=loss_dtype)
        loss_ok = alive_in & jnp.isfinite(loss_arr)
        is_better = loss_ok & (~has_finite_in | (loss_arr < best_arr))
        new_best_loss = jnp.where(is_better, loss_arr, best_arr)
        new_best_states = jax.tree_util.tree_map(lambda n, o: jnp.where(is_better, n, o), cand_states_tree, best_states_tree)
        new_best_preds = jax.tree_util.tree_map(lambda n, o: jnp.where(is_better, n, o), cand_preds_tree, best_preds_tree)
        new_has_finite = has_finite_in | loss_ok
        step_ok = loss_ok & jnp.asarray(valid_val, dtype=bool)
        new_valid_steps = valid_steps_in + step_ok.astype(jnp.int32)
        out_dyn = jax.tree_util.tree_map(lambda n, o: jnp.where(step_ok, n, o), dyn_next_tree, dyn_prev_tree)
        out_opt = jax.tree_util.tree_map(lambda n, o: jnp.where(step_ok, n, o), next_opt_state, prev_opt_state)
        return new_best_loss, new_best_states, new_best_preds, new_has_finite, step_ok, new_valid_steps, out_dyn, out_opt

    with _T1_SELECT_BEST_LOCK:
        existing = _T1_SELECT_BEST_CACHE.get(cache_key)
        if existing is not None:
            _T1_SELECT_BEST_CACHE.move_to_end(cache_key)
            return existing
        _T1_SELECT_BEST_CACHE[cache_key] = _update
        while len(_T1_SELECT_BEST_CACHE) > _MAX_T1_SELECT_BEST_CACHE:
            _T1_SELECT_BEST_CACHE.popitem(last=False)
    return _update


def _extract_scalar_metrics_dict(predictions: StructurePredictions) -> dict[str, Array]:
    return {
        f'{name}.{key}': value
        for name, prediction in predictions.items()
        for key, value in (
            prediction.scalar_metrics()
            if hasattr(prediction, 'scalar_metrics')
            else {k: v for k, v in prediction.metrics.items() if getattr(v, 'ndim', 0) == 0}
        ).items()
    }


def _get_t1_mutate_step_fn(
    *,
    state_name: str,
    chain_names: tuple[str, ...],
    chain_lengths: tuple[int, ...],
    binder_name: str,
    binder_offset: int,
    losses_ref: dict[str, DesignLoss],
    active_loss_names: tuple[str, ...],
    iface_mask_names: tuple[str, ...],
    metric_names: tuple[str, ...],
    mutation_weighting: str,
    leaf_dtypes: tuple[str, ...],
    do_propose: bool,
    seq_dtype: Any,
    aa_count: int,
) -> Callable:
    """Single-step JIT for T=1 mutate loss + greedy select + optional proposal (zero host sync)."""
    loss_sig = tuple(
        (name, losses_ref[name].function, losses_ref[name].required_states, losses_ref[name].interface_mask is not None)
        for name in active_loss_names
    )
    cache_key = (
        state_name,
        chain_names,
        chain_lengths,
        binder_name,
        int(binder_offset),
        loss_sig,
        metric_names,
        mutation_weighting,
        leaf_dtypes,
        bool(do_propose),
        str(seq_dtype),
        int(aa_count),
    )
    with _T1_MUTATE_STEP_LOCK:
        fn = _T1_MUTATE_STEP_CACHE.get(cache_key)
        if fn is not None:
            _T1_MUTATE_STEP_CACHE.move_to_end(cache_key)
            return fn

    static_entries = tuple((name, losses_ref[name].function, losses_ref[name].required_states) for name in active_loss_names)
    total_len = sum(chain_lengths)
    has_plddt = 'plddt' in metric_names
    has_iface_split = (
        mutation_weighting == 'interface_iptm'
        and 'iptm_per_residue' in metric_names
        and any(is_binder_chain(n) for n in chain_names)
        and any(not is_binder_chain(n) for n in chain_names)
    )

    @jax.jit
    def _step(
        cand_fields,
        pred_fields,
        metrics_d,
        best_loss,
        best_seq,
        prev_plddt,
        prev_iface_w,
        mut_key,
        omitted_mask,
        init_best,
        weights_arr,
        iface_masks_arr,
    ):
        cand_complex = {n: Protein(*f) for n, f in zip(chain_names, cand_fields)}
        pred_complex = {n: Protein(*f) for n, f in zip(chain_names, pred_fields)}
        traced_states = {state_name: cand_complex}
        traced_preds = {state_name: StructurePrediction(protein_complex=pred_complex, metrics=metrics_d)}
        if static_entries:
            m_map = dict(zip(iface_mask_names, iface_masks_arr))
            traced_losses = {
                name: DesignLoss(func, w_val, req_states, m_map.get(name))
                for (name, func, req_states), w_val in zip(static_entries, weights_arr)
            }
            raw_loss_t = weighted_design_loss(traced_losses, traced_states, traced_preds)
            loss_t = jnp.asarray(raw_loss_t, dtype=jnp.result_type(raw_loss_t, best_loss.dtype))
        else:
            loss_t = jnp.asarray(0.0, dtype=best_loss.dtype)

        cand_binder_seq = cand_complex[binder_name].sequence
        is_better = init_best | (loss_t < best_loss)
        new_best_loss = jnp.where(is_better, loss_t, best_loss)
        new_best_seq = jnp.where(is_better, cand_binder_seq, best_seq)

        new_plddt = metrics_d['plddt'] if has_plddt else prev_plddt
        if has_iface_split:
            imask = pseudo_beta_interface_mask(pred_complex, INTERFACE_CUTOFF)
            iconf = jnp.where(imask, 1.0 - metrics_d['iptm_per_residue'], 0.0)
            imean = iconf.sum() / jnp.maximum(imask.sum(), 1.0)
            new_iface_w = jnp.where(imask & (imean > 0), iconf / jnp.maximum(imean, 1e-08), 1.0)
        elif mutation_weighting == 'interface_iptm':
            new_iface_w = prev_iface_w
        else:
            new_iface_w = jnp.ones((total_len,), dtype=jnp.float32)

        if do_propose:
            flags_all = jnp.concatenate([cand_complex[n].flags for n in chain_names], axis=0)
            designed_mask = has_residue_flag(flags_all, ResidueFlags.DESIGN)
            probs = jnp.where(designed_mask, (1.0 - new_plddt) * new_iface_w, 0.0)
            probs = probs / (probs.sum() + 1e-08)
            next_mut_key, res_key, aa_key = jax.random.split(mut_key, 3)
            mut_res_idx = jax.random.choice(res_key, total_len, p=probs)
            chain_mut_idx = mut_res_idx - binder_offset
            cur_aa = jnp.argmax(new_best_seq[chain_mut_idx])
            exclude_cur = jax.nn.one_hot(cur_aa, aa_count) * -100000000.0
            mut_probs = jax.nn.softmax(
                jnp.where(omitted_mask, OMITTED_AMINO_ACID_LOGIT, new_best_seq[chain_mut_idx] + exclude_cur)
            )
            mut_aa = jax.random.choice(aa_key, aa_count, p=mut_probs)
            mut_oh = jax.nn.one_hot(mut_aa, aa_count).astype(seq_dtype)
            next_cand_seq = new_best_seq.at[chain_mut_idx].set(mut_oh)
        else:
            next_mut_key = mut_key
            next_cand_seq = new_best_seq

        return next_cand_seq, new_best_loss, new_best_seq, new_plddt, new_iface_w, next_mut_key

    with _T1_MUTATE_STEP_LOCK:
        existing = _T1_MUTATE_STEP_CACHE.get(cache_key)
        if existing is not None:
            _T1_MUTATE_STEP_CACHE.move_to_end(cache_key)
            return existing
        _T1_MUTATE_STEP_CACHE[cache_key] = _step
        while len(_T1_MUTATE_STEP_CACHE) > _MAX_T1_MUTATE_STEP_CACHE:
            _T1_MUTATE_STEP_CACHE.popitem(last=False)
    return _step


def run_gradient_design_stage(protein_states: ProteinStates, design_model: DifferentiableProteinPredictor, losses: dict[str, DesignLoss], sequence_optimizer: SequenceOptimizer, design_schedule: DesignSchedule, record_sequence_update: Callable[[int, StructurePredictions], None] | None=None, select_best_round: bool=True, select_filtered_round: Callable[[ProteinStates, StructurePredictions], bool] | None=None, reference_predictions: StructurePredictions | None=None, first_sequence_update: int=0, refresh_reference_predictions: Callable[[ProteinStates, int, SequenceOptimizer], StructurePredictions | None] | None=None, early_exit_checkpoints: tuple[tuple[int, float], ...]=(), early_exit_outcome: dict | None=None, shadow_checkpoint_steps: tuple[int, ...]=(), shadow_checkpoint_values: dict[int, float | None] | None=None, _allow_fused: bool=True, _allow_async: bool=True, _initial_best: tuple[float | None, ProteinStates, StructurePredictions] | None=None, _initial_ee_state: tuple[float | None, bool, int] | None=None, _initial_shadow_scalars: list[tuple[int, object]] | None=None, _shadow_start_step: int | None=None) -> tuple[ProteinStates, StructurePredictions | None]:
    from bindcraft.af import accel
    from bindcraft.early_exit import should_evaluate_early_exit_synchronously
    accumulated_gradients: dict[str, list[Array]] = {}
    predictions = None
    sequence_updates = first_sequence_update
    if _initial_best is not None:
        best_design_loss, best_protein_states, best_predictions = _initial_best
        measured_predictions = None
    else:
        best_design_loss, best_protein_states, best_predictions, measured_predictions = (None, protein_states, None, None)
    strip_best_dist = _strip_best_distogram_enabled()
    zero_sync_opt_in = (
        _t1_zero_sync_enabled()
        and select_best_round
        and select_filtered_round is None
        and refresh_reference_predictions is None
        and (record_sequence_update is None or getattr(record_sequence_update, 'is_async_scalar_only', False))
    )
    zs_active = False
    zs_alive = None
    zs_has_finite = None
    zs_valid_steps = None
    zs_best_loss = None
    zs_best_states_tree = None
    zs_best_preds_tree = None
    zs_pred_meta = None
    zs_start_snapshot = None
    zs_start_states = None
    zs_start_key = None
    zs_start_has_key = False
    zs_opt_state_tree = None
    zs_select_fn = None
    zs_select_key = None
    zs_rec_buffer: list[tuple[int, StructurePredictions]] = []
    zs_rec_pending_before: int | None = None
    zs_rec_metric_before: int | None = None
    zs_flushed_valid_steps = 0
    zs_pending_iptm: list[tuple[int, object]] = []
    zs_pending_shadow: list[tuple[int, object]] = []
    zs_seg_start_states = None
    zs_seg_start_key = None
    zs_seg_start_has_key = False
    zs_seg_start_snapshot = None
    zs_seg_rec_pending_before: int | None = None
    zs_seg_rec_metric_before: int | None = None
    zs_seg_shadow_len = 0
    zs_seg_has_finite = False
    zs_seg_best_loss_val: float | None = None
    zs_seg_best_states_tree = None
    zs_seg_best_preds_tree = None
    pending_iptm_scalars: list = []
    if _initial_ee_state is not None:
        running_max_iptm, incomplete_iptm_history, cp_idx = _initial_ee_state
    else:
        running_max_iptm = None
        incomplete_iptm_history = False
        cp_idx = 0
    pending_shadow_scalars: list[tuple[int, object]] = list(_initial_shadow_scalars) if _initial_shadow_scalars is not None else []
    max_shadow_step = max(shadow_checkpoint_steps) if shadow_checkpoint_steps else 0

    def _record_shadow_scalar(update_num: int, preds: StructurePredictions) -> None:
        if max_shadow_step and update_num <= max_shadow_step:
            pending_shadow_scalars.append((update_num, _first_iptm_scalar(preds)))

    def _ingest_iptm_host_val(raw) -> None:
        nonlocal running_max_iptm, incomplete_iptm_history
        if raw is None:
            incomplete_iptm_history = True
            return
        try:
            val = float(raw)
        except (TypeError, ValueError):
            incomplete_iptm_history = True
            return
        if not math.isfinite(val):
            incomplete_iptm_history = True
            return
        if running_max_iptm is None or val > running_max_iptm:
            running_max_iptm = val

    def _evaluate_due_checkpoints(update_num: int) -> bool:
        nonlocal cp_idx
        while cp_idx < len(early_exit_checkpoints) and update_num >= early_exit_checkpoints[cp_idx][0]:
            cp_step, cp_thr = early_exit_checkpoints[cp_idx]
            cp_idx += 1
            if incomplete_iptm_history or running_max_iptm is None:
                continue
            if running_max_iptm < cp_thr:
                if early_exit_outcome is not None:
                    early_exit_outcome.update({
                        'triggered': True,
                        'stage': 'screen',
                        'gate': f'screen@{cp_step}',
                        'update': update_num,
                        'checkpoint': cp_step,
                        'max_iptm': running_max_iptm,
                        'value': running_max_iptm,
                        'threshold': cp_thr,
                        'reason': f'early_exit(screen@{cp_step} max_iptm={running_max_iptm:.3f}<{cp_thr:g})',
                    })
                return True
        return False

    def _check_early_exit(update_num: int, preds: StructurePredictions) -> bool:
        nonlocal incomplete_iptm_history
        _record_shadow_scalar(update_num, preds)
        if not early_exit_checkpoints or cp_idx >= len(early_exit_checkpoints):
            return False
        iptm_ref = _first_iptm_scalar(preds)
        if iptm_ref is None:
            incomplete_iptm_history = True
        else:
            pending_iptm_scalars.append(iptm_ref)
        if update_num < early_exit_checkpoints[cp_idx][0]:
            return False
        if pending_iptm_scalars:
            host_vals = jax.device_get(pending_iptm_scalars)
            pending_iptm_scalars.clear()
            for raw in host_vals:
                _ingest_iptm_host_val(raw)
        return _evaluate_due_checkpoints(update_num)

    async_pipeline = (
        _allow_async
        and accel.fast_kernels_enabled()
        and not should_evaluate_early_exit_synchronously()
        and select_filtered_round is None
        and refresh_reference_predictions is None
        and (record_sequence_update is None or getattr(record_sequence_update, 'is_async_scalar_only', False))
        and (
            isinstance(design_schedule, FixedTargetSchedule)
            or (isinstance(design_schedule, MultitargetSchedule) and design_schedule._is_single_target_noop())
        )
        and not getattr(design_schedule, 'merged_target_gradients', False)
    )
    pending = None

    _UNSET = object()

    def _schedule_is_pure_should_update(schedule) -> bool:
        if isinstance(schedule, FixedTargetSchedule):
            return type(schedule).should_update_sequence is IterationLimitedDesignSchedule.should_update_sequence
        if isinstance(schedule, MultitargetSchedule):
            return (
                type(schedule).should_update_sequence is MultitargetSchedule.should_update_sequence
                and schedule._is_single_target_noop()
                and not schedule.merged_target_gradients
            )
        return False

    def _snapshot_schedule_state(schedule) -> list[tuple[object, str, object]]:
        state: list[tuple[object, str, object]] = []
        if hasattr(schedule, 'completed_sequence_updates'):
            state.append((schedule, 'completed_sequence_updates', schedule.completed_sequence_updates))
        if hasattr(schedule, 'stage_peak_predictions'):
            state.append((schedule, 'stage_peak_predictions', dict(schedule.stage_peak_predictions)))
        if hasattr(schedule, 'latest_stage_predictions'):
            state.append((schedule, 'latest_stage_predictions', dict(schedule.latest_stage_predictions)))
        if hasattr(schedule, 'targets_in_accumulated_gradient'):
            state.append((schedule, 'targets_in_accumulated_gradient', set(schedule.targets_in_accumulated_gradient)))
        if hasattr(schedule, 'design_schedules'):
            for sub in schedule.design_schedules:
                state.extend(_snapshot_schedule_state(sub))
        return state

    def _snapshot_rollback(include_key: bool = False, key_value=_UNSET):
        if include_key:
            if key_value is _UNSET:
                rb_has_key = hasattr(design_model, 'key')
                rb_key = design_model.key if rb_has_key else None
            else:
                rb_has_key = True
                rb_key = key_value
        else:
            rb_has_key = False
            rb_key = None
        rb_has_opt_count = hasattr(sequence_optimizer, 'sequence_update_count')
        rb_opt_count = sequence_optimizer.sequence_update_count if rb_has_opt_count else None
        rb_has_opt_state = hasattr(sequence_optimizer, 'optimizer_state')
        rb_opt_state = sequence_optimizer.optimizer_state if rb_has_opt_state else None
        rb_sched_state = _snapshot_schedule_state(design_schedule)
        rb_has_last_valid = hasattr(sequence_optimizer, 'last_update_valid')
        rb_last_valid = sequence_optimizer.last_update_valid if rb_has_last_valid else None
        return (rb_has_key, rb_key, rb_has_opt_count, rb_opt_count, rb_has_opt_state, rb_opt_state, rb_sched_state, sequence_updates, rb_has_last_valid, rb_last_valid)

    def _restore_rollback(rollback) -> None:
        nonlocal sequence_updates
        rb_has_key, rb_key, rb_has_opt_count, rb_opt_count, rb_has_opt_state, rb_opt_state, rb_sched_state, rb_seq_updates, rb_has_last_valid, rb_last_valid = rollback
        if rb_has_key:
            design_model.key = rb_key
        if rb_has_opt_count:
            sequence_optimizer.sequence_update_count = rb_opt_count
        if rb_has_opt_state:
            sequence_optimizer.optimizer_state = rb_opt_state
        elif hasattr(sequence_optimizer, 'optimizer_state'):
            delattr(sequence_optimizer, 'optimizer_state')
        for obj, attr, val in rb_sched_state:
            setattr(obj, attr, val)
        if rb_has_last_valid:
            sequence_optimizer.last_update_valid = rb_last_valid
        elif hasattr(sequence_optimizer, 'last_update_valid'):
            delattr(sequence_optimizer, 'last_update_valid')
        sequence_updates = rb_seq_updates

    def _is_oom(exc):
        from bindcraft.af2 import is_out_of_memory
        return isinstance(exc, MemoryError) or is_out_of_memory(exc)

    def _consume_pending() -> str:
        nonlocal best_design_loss, best_protein_states, best_predictions, measured_predictions
        nonlocal pending, protein_states, predictions, fused_step
        (p_states_before, p_active_states, p_active_losses, p_preds, p_graph_loss,
         p_update_num, rollback, p_update_valid, p_pre_grad_key) = pending
        pending = None
        try:
            if p_update_valid is not None:
                raw_loss, raw_valid = jax.device_get((p_graph_loss, p_update_valid))
                loss_val = float(raw_loss)
                update_ok = bool(raw_valid)
            else:
                loss_val = float(p_graph_loss)
                update_ok = True
            if not math.isfinite(loss_val):
                try:
                    loss_val = float(weighted_design_loss(p_active_losses, p_active_states, {**p_preds, **(reference_predictions or {})}))
                except KeyError as missing_metric:
                    if missing_metric.args != ('distogram',):
                        raise
        except Exception as exc:
            # A device failure can first surface at readback, even on the last
            # iteration. No callback has run yet. Replay from before sampling.
            if fused_step is None or not _is_oom(exc):
                raise
            _restore_rollback(rollback)
            design_model.key = p_pre_grad_key
            protein_states, predictions = p_states_before, measured_predictions
            fused_step = None
            return 'retry'
        if not math.isfinite(loss_val):
            protein_states = p_states_before
            _restore_rollback(rollback)
            return 'nan'
        measured_predictions = p_preds
        if select_best_round and (best_design_loss is None or loss_val < best_design_loss):
            best_design_loss, best_protein_states, best_predictions = (
                loss_val,
                p_states_before,
                _strip_predictions_distogram(p_preds) if strip_best_dist else p_preds,
            )
        if not update_ok:
            protein_states = p_states_before
            _restore_rollback(rollback)
            return 'nan_grad'
        if p_update_num is not None and record_sequence_update is not None:
            record_sequence_update(p_update_num, p_preds)
        if p_update_num is not None and _check_early_exit(p_update_num, p_preds):
            return 'early_exit'
        return 'ok'

    # Dispatch k+1 before reading k. The normal pending-result consumer owns
    # loss retries, best-round snapshots, checkpoint decisions and telemetry.
    prepare_step = getattr(design_model, 'prepare_gradient_step_session', None)
    fused_step = None
    # On Metal, also fuse T=1 serial grad+opt steps when async_pipeline is False
    # so variable-length / multi-model trajectories stay in a single JIT call.
    prepare_step = getattr(design_model, 'prepare_gradient_step_session', None)
    fused_step = None
    allow_sync_metal_fused = (
        metal_fused_session_enabled()
        and accel.fast_kernels_enabled()
        and select_filtered_round is None
        and refresh_reference_predictions is None
        and (
            isinstance(design_schedule, FixedTargetSchedule)
            or (isinstance(design_schedule, MultitargetSchedule) and design_schedule._is_single_target_noop())
        )
        and not getattr(design_schedule, 'merged_target_gradients', False)
    )
    if not _allow_fused or not (
        ((async_pipeline and (cuda_async_step_enabled() or metal_fused_session_enabled())) or allow_sync_metal_fused)
        and _schedule_is_pure_should_update(design_schedule)
    ):
        prepare_step = None

    def _flush_zs_segment(*, is_final: bool) -> str:
        """Coalesced single-barrier flush for the current zero-sync segment."""
        nonlocal zs_active, zs_flushed_valid_steps, sequence_updates
        nonlocal best_protein_states, best_predictions, measured_predictions
        nonlocal zs_seg_start_states, zs_seg_start_key, zs_seg_start_has_key, zs_seg_start_snapshot
        nonlocal zs_seg_rec_pending_before, zs_seg_rec_metric_before, zs_seg_shadow_len
        nonlocal zs_seg_has_finite, zs_seg_best_loss_val, zs_seg_best_states_tree, zs_seg_best_preds_tree
        iptm_refs = [ref for _u, ref in zs_pending_iptm if ref is not None]
        shadow_refs = [ref for _u, ref in zs_pending_shadow if ref is not None]
        payload: list[object] = [zs_has_finite, zs_alive, zs_valid_steps]
        if not is_final:
            payload.append(zs_best_loss)
        payload.extend(iptm_refs)
        payload.extend(shadow_refs)
        try:
            raw = jax.device_get(tuple(payload))
        except Exception as exc:
            if not _is_oom(exc):
                raise
            return 'oom_replay'
        has_finite_host = bool(raw[0])
        alive_host = bool(raw[1])
        valid_steps_host = int(raw[2])
        if not alive_host:
            # A non-finite graph loss or invalid gradient occurred in this segment.
            # Do NOT emit buffered callbacks or fabricate partial rollback state:
            # roll back the segment and replay synchronously (_allow_fused=False) so
            # recoverable NaN graph losses hit the upstream weighted_design_loss retry
            # and unrecoverable NaNs match RNG key, optimizer_state, last_update_valid,
            # and recorder rows bit-for-bit.
            return 'oom_replay'
        offset = 3
        best_loss_host: float | None = None
        if not is_final:
            best_loss_host = float(raw[offset])
            offset += 1
        iptm_host_iter = iter(raw[offset : offset + len(iptm_refs)])
        offset += len(iptm_refs)
        shadow_host_iter = iter(raw[offset : offset + len(shadow_refs)]) if zs_pending_shadow else None
        resolved_iptm = [
            (upd_num, None if ref is None else next(iptm_host_iter))
            for upd_num, ref in zs_pending_iptm
        ]
        zs_pending_iptm.clear()
        if shadow_host_iter is not None:
            resolved_shadow: list[tuple[int, object]] = []
            for upd_num, ref in zs_pending_shadow:
                if ref is None:
                    resolved_shadow.append((upd_num, None))
                else:
                    try:
                        s_val = float(next(shadow_host_iter))
                    except (TypeError, ValueError, StopIteration):
                        s_val = None
                    resolved_shadow.append((upd_num, s_val if (s_val is not None and math.isfinite(s_val)) else None))
        else:
            resolved_shadow = list(zs_pending_shadow)
        zs_pending_shadow.clear()

        new_valid_count = max(0, valid_steps_host - zs_flushed_valid_steps)
        if record_sequence_update is not None:
            for upd_num, rec_preds in zs_rec_buffer[:new_valid_count]:
                record_sequence_update(upd_num, rec_preds)
        zs_rec_buffer.clear()
        if resolved_shadow:
            pending_shadow_scalars.extend(resolved_shadow[:new_valid_count])
        for _upd_num, host_val in resolved_iptm[:new_valid_count]:
            _ingest_iptm_host_val(host_val)

        zs_flushed_valid_steps = valid_steps_host
        if early_exit_checkpoints and cp_idx < len(early_exit_checkpoints) and sequence_updates >= early_exit_checkpoints[cp_idx][0]:
            if _evaluate_due_checkpoints(sequence_updates):
                if has_finite_host:
                    best_protein_states = _t1_rebuild_states_from_tree(zs_best_states_tree)
                    best_predictions = _t1_rebuild_preds_from_tree(zs_pred_meta, zs_best_preds_tree)
                else:
                    measured_predictions = None
                zs_active = False
                return 'early_exit'

        if is_final:
            if has_finite_host:
                best_protein_states = _t1_rebuild_states_from_tree(zs_best_states_tree)
                best_predictions = _t1_rebuild_preds_from_tree(zs_pred_meta, zs_best_preds_tree)
            else:
                measured_predictions = None
            zs_active = False
            return 'done'

        # Surviving checkpoint boundary: record segment rollback point for deferred OOM/NaN replay.
        zs_seg_start_states = protein_states
        zs_seg_start_has_key = hasattr(design_model, 'key')
        zs_seg_start_key = design_model.key if zs_seg_start_has_key else None
        zs_seg_start_snapshot = _snapshot_rollback(include_key=False)
        zs_seg_shadow_len = len(pending_shadow_scalars)
        if record_sequence_update is not None:
            if isinstance(getattr(record_sequence_update, '_pending_metric_rows', None), list):
                zs_seg_rec_pending_before = len(record_sequence_update._pending_metric_rows)
            if isinstance(getattr(record_sequence_update, '_metric_rows', None), list):
                zs_seg_rec_metric_before = len(record_sequence_update._metric_rows)
        zs_seg_has_finite = has_finite_host
        zs_seg_best_loss_val = best_loss_host if has_finite_host else None
        zs_seg_best_states_tree = zs_best_states_tree if has_finite_host else None
        zs_seg_best_preds_tree = zs_best_preds_tree if has_finite_host else None
        return 'continue'

    def _replay_zs_unfused() -> tuple[ProteinStates, StructurePredictions | None]:
        """Roll back the failed zero-sync segment and replay remaining steps unfused."""
        zs_rec_buffer.clear()
        zs_pending_iptm.clear()
        zs_pending_shadow.clear()
        if zs_flushed_valid_steps == 0:
            if record_sequence_update is not None:
                if zs_rec_pending_before is not None and isinstance(getattr(record_sequence_update, '_pending_metric_rows', None), list):
                    del record_sequence_update._pending_metric_rows[zs_rec_pending_before:]
                if zs_rec_metric_before is not None and isinstance(getattr(record_sequence_update, '_metric_rows', None), list):
                    del record_sequence_update._metric_rows[zs_rec_metric_before:]
            _restore_rollback(zs_start_snapshot)
            if zs_start_has_key:
                design_model.key = zs_start_key
            return run_gradient_design_stage(
                zs_start_states,
                design_model,
                losses,
                sequence_optimizer,
                design_schedule,
                record_sequence_update=record_sequence_update,
                select_best_round=select_best_round,
                select_filtered_round=select_filtered_round,
                reference_predictions=reference_predictions,
                first_sequence_update=first_sequence_update,
                refresh_reference_predictions=refresh_reference_predictions,
                early_exit_checkpoints=early_exit_checkpoints,
                early_exit_outcome=early_exit_outcome,
                shadow_checkpoint_steps=shadow_checkpoint_steps,
                shadow_checkpoint_values=shadow_checkpoint_values,
                _allow_fused=False,
                _allow_async=False,
                _initial_best=_initial_best,
                _initial_ee_state=_initial_ee_state,
                _initial_shadow_scalars=_initial_shadow_scalars,
                _shadow_start_step=_shadow_start_step,
            )
        if record_sequence_update is not None:
            if zs_seg_rec_pending_before is not None and isinstance(getattr(record_sequence_update, '_pending_metric_rows', None), list):
                del record_sequence_update._pending_metric_rows[zs_seg_rec_pending_before:]
            if zs_seg_rec_metric_before is not None and isinstance(getattr(record_sequence_update, '_metric_rows', None), list):
                del record_sequence_update._metric_rows[zs_seg_rec_metric_before:]
        del pending_shadow_scalars[zs_seg_shadow_len:]
        _restore_rollback(zs_seg_start_snapshot)
        if zs_seg_start_has_key:
            design_model.key = zs_seg_start_key
        seg_init_best = (
            (
                zs_seg_best_loss_val,
                _t1_rebuild_states_from_tree(zs_seg_best_states_tree),
                _t1_rebuild_preds_from_tree(zs_pred_meta, zs_seg_best_preds_tree),
            )
            if zs_seg_has_finite
            else _initial_best
        )
        return run_gradient_design_stage(
            zs_seg_start_states,
            design_model,
            losses,
            sequence_optimizer,
            design_schedule,
            record_sequence_update=record_sequence_update,
            select_best_round=select_best_round,
            select_filtered_round=select_filtered_round,
            reference_predictions=reference_predictions,
            first_sequence_update=zs_seg_start_snapshot[7],
            refresh_reference_predictions=refresh_reference_predictions,
            early_exit_checkpoints=early_exit_checkpoints,
            early_exit_outcome=early_exit_outcome,
            shadow_checkpoint_steps=shadow_checkpoint_steps,
            shadow_checkpoint_values=shadow_checkpoint_values,
            _allow_fused=False,
            _allow_async=False,
            _initial_best=seg_init_best,
            _initial_ee_state=(running_max_iptm, incomplete_iptm_history, cp_idx),
            _initial_shadow_scalars=list(pending_shadow_scalars),
            _shadow_start_step=first_sequence_update if _shadow_start_step is None else _shadow_start_step,
        )

    while True:
        if design_schedule.is_complete(predictions):
            if pending is not None and _consume_pending() == 'retry':
                continue
            break
        active_protein_states = design_schedule.select_protein_states(protein_states, predictions)
        if not async_pipeline:
            # Release prior step device outputs before launching the next gradient step so XLA's
            # BFC allocator reuses identical buffer addresses (avoids per-step cuGraphCreate).
            predictions = None
            chain_gradients = None
            chain_gradient = None
            graph_design_loss = None
            step_update_valid = None
            update_valid = None
            sync_rollback = None
            pre_update_rollback = None
        softmax_weight, one_hot_weight, temperature, logit_scale = sequence_optimizer.sequence_parameters()
        active_losses = losses_for_active_states(losses, active_protein_states)
        step_protein_states = protein_states
        pre_grad_has_key = (async_pipeline or allow_sync_metal_fused) and hasattr(design_model, 'key')
        pre_grad_key = design_model.key if pre_grad_has_key else None
        grad_kwargs = dict(softmax_weight=softmax_weight, one_hot_weight=one_hot_weight,
                           temperature=temperature, logit_scale=logit_scale,
                           reference_predictions=reference_predictions)
        if prepare_step is not None:
            try:
                fused_step = prepare_step(active_protein_states, sequence_optimizer)
            except Exception as exc:
                if not _is_oom(exc):
                    raise
            prepare_step = None
        if fused_step is not None:
            try:
                predictions, candidate, graph_design_loss, opt_state, valid = fused_step(
                    active_protein_states, active_losses, **grad_kwargs
                )
            except Exception as exc:
                # Only model sampling has advanced. No optimizer or schedule
                # mutation occurs until dispatch (including retries) succeeds.
                if pre_grad_has_key:
                    design_model.key = pre_grad_key
                if not _is_oom(exc):
                    raise
                if pending is not None and _consume_pending() not in ('ok', 'retry'):
                    break
                if zs_active:
                    return _replay_zs_unfused()
                fused_step = None
                # Replay exactly this step with the smaller unfused executable.
                continue
        else:
            predictions, chain_gradients, graph_design_loss = design_model.sequence_gradients(
                active_protein_states, active_losses, **grad_kwargs
            )
        if fused_step is not None and zero_sync_opt_in and (async_pipeline or allow_sync_metal_fused):
            # Zero-sync T=1 fused path: keep best-round selection & alive/valid freeze
            # strictly on-device with segmented checkpoint jax.device_get barriers.
            cand_states_tree = _t1_extract_states_tree(step_protein_states)
            cand_preds_packed = _t1_extract_pred_tree(predictions, strip_distogram=strip_best_dist)
            next_states_cand = transfer_binder_sequences(protein_states, candidate)
            next_states_tree = _t1_extract_states_tree(next_states_cand)
            opt_tree_leaves_ok = (opt_state is None) or all(
                _is_array_like(leaf) for leaf in jax.tree_util.tree_leaves(opt_state)
            )
            zs_meta_sig = (
                tuple((m[0], m[1], m[3], m[4], m[5], m[6]) for m in cand_preds_packed[0])
                if cand_preds_packed is not None
                else None
            )
            zs_pred_leaf_sig = (
                _t1_tree_leaf_sig(cand_preds_packed[1])
                if cand_preds_packed is not None
                else None
            )
            zs_active_sig = (
                tuple((m[0], m[1], m[3], m[4], m[5], m[6]) for m in zs_pred_meta)
                if zs_pred_meta is not None
                else None
            )
            zs_active_leaf_sig = (
                _t1_tree_leaf_sig(zs_best_preds_tree)
                if zs_active and zs_best_preds_tree is not None
                else None
            )
            zs_compat = (
                cand_states_tree is not None
                and cand_preds_packed is not None
                and next_states_tree is not None
                and opt_tree_leaves_ok
                and (not zs_active or (zs_meta_sig == zs_active_sig and zs_pred_leaf_sig == zs_active_leaf_sig))
            )
            if not zs_compat:
                if zs_active:
                    # Prediction representation, metric keys, or leaf shapes/dtypes changed mid-stage:
                    # flush buffered segment rows/best state cleanly before falling back
                    # to ordinary async so callback order and best-round state stay exact.
                    seg_status = _flush_zs_segment(is_final=False)
                    if seg_status == 'oom_replay':
                        return _replay_zs_unfused()
                    if seg_status in ('stopped', 'early_exit', 'done'):
                        if pre_grad_has_key:
                            design_model.key = pre_grad_key
                        break
                    if select_best_round and zs_seg_has_finite:
                        best_design_loss = zs_seg_best_loss_val
                        best_protein_states = _t1_rebuild_states_from_tree(zs_seg_best_states_tree)
                        best_predictions = _t1_rebuild_preds_from_tree(zs_pred_meta, zs_seg_best_preds_tree)
                    zs_active = False
                elif pending is not None:
                    p_status = _consume_pending()
                    if p_status == 'retry':
                        continue
                    if p_status != 'ok':
                        if p_status == 'early_exit' and pre_grad_has_key:
                            design_model.key = pre_grad_key
                        break
                zero_sync_opt_in = False
            if zs_compat:
                loss_dtype = getattr(graph_design_loss, 'dtype', None)
                if loss_dtype is None:
                    loss_dtype = jnp.asarray(graph_design_loss).dtype
                if not zs_active:
                    zs_start_states = step_protein_states
                    zs_start_has_key = pre_grad_has_key
                    zs_start_key = pre_grad_key
                    zs_start_snapshot = _snapshot_rollback(include_key=False)
                    if record_sequence_update is not None:
                        if isinstance(getattr(record_sequence_update, '_pending_metric_rows', None), list):
                            zs_rec_pending_before = len(record_sequence_update._pending_metric_rows)
                        if isinstance(getattr(record_sequence_update, '_metric_rows', None), list):
                            zs_rec_metric_before = len(record_sequence_update._metric_rows)
                    zs_seg_start_states = zs_start_states
                    zs_seg_start_has_key = zs_start_has_key
                    zs_seg_start_key = zs_start_key
                    zs_seg_start_snapshot = zs_start_snapshot
                    zs_seg_rec_pending_before = zs_rec_pending_before
                    zs_seg_rec_metric_before = zs_rec_metric_before
                    zs_seg_shadow_len = len(pending_shadow_scalars)
                    if _initial_best is not None and _initial_best[0] is not None:
                        zs_has_finite = jnp.asarray(True)
                        zs_best_loss = jnp.asarray(_initial_best[0], dtype=loss_dtype)
                        zs_best_states_tree = _t1_extract_states_tree(_initial_best[1]) or cand_states_tree
                        init_preds_packed = _t1_extract_pred_tree(_initial_best[2], strip_distogram=strip_best_dist)
                        if (
                            init_preds_packed is not None
                            and tuple((m[0], m[1], m[3], m[4], m[5], m[6]) for m in init_preds_packed[0]) == zs_meta_sig
                            and _t1_tree_leaf_sig(init_preds_packed[1]) == zs_pred_leaf_sig
                        ):
                            zs_pred_meta, zs_best_preds_tree = init_preds_packed
                        else:
                            zs_has_finite = jnp.asarray(False)
                            zs_best_loss = jnp.asarray(jnp.inf, dtype=loss_dtype)
                            zs_best_states_tree = cand_states_tree
                            zs_pred_meta, zs_best_preds_tree = cand_preds_packed
                    else:
                        zs_has_finite = jnp.asarray(False)
                        zs_best_loss = jnp.asarray(jnp.inf, dtype=loss_dtype)
                        zs_best_states_tree = cand_states_tree
                        zs_pred_meta, zs_best_preds_tree = cand_preds_packed
                    zs_alive = jnp.asarray(True)
                    zs_valid_steps = jnp.asarray(0, dtype=jnp.int32)
                    zs_opt_state_tree = opt_state if opt_state is not None else ()
                    zs_active = True
                prev_opt_val = getattr(sequence_optimizer, 'optimizer_state', None)
                prev_opt_arg = prev_opt_val if (prev_opt_val is not None) else zs_opt_state_tree
                next_opt_arg = opt_state if opt_state is not None else ()
                # Select ONLY changed state leaves (typically designed binder sequences) so
                # immutable target atoms/atom_mask/flags/residue_index/sequence preserve exact
                # Python object identity (keeping _PreparedNativeCall and static-embed caches at 100% hit rate).
                dyn_keys = []
                dyn_next = []
                dyn_prev = []
                for sn, comp_prev in cand_states_tree.items():
                    comp_next = next_states_tree[sn]
                    for cn, fields_prev in comp_prev.items():
                        fields_next = comp_next[cn]
                        for fi, (fn_val, fp_val) in enumerate(zip(fields_next, fields_prev)):
                            if fn_val is not fp_val:
                                dyn_keys.append((sn, cn, fi))
                                dyn_next.append(fn_val)
                                dyn_prev.append(fp_val)
                dyn_keys_t = tuple(dyn_keys)
                dyn_next_t = tuple(dyn_next)
                dyn_prev_t = tuple(dyn_prev)
                step_sig = (
                    dyn_keys_t,
                    str(loss_dtype),
                    str(getattr(zs_best_loss, 'dtype', '')),
                    zs_pred_leaf_sig,
                    _t1_tree_leaf_sig(zs_best_preds_tree),
                    tuple(
                        (leaf.shape, str(leaf.dtype))
                        for leaf in jax.tree_util.tree_leaves((cand_states_tree, cand_preds_packed[1], dyn_next_t, dyn_prev_t, prev_opt_arg, next_opt_arg))
                    ),
                )
                try:
                    if step_sig != zs_select_key:
                        zs_select_key = step_sig
                        zs_select_fn = _get_t1_select_best_fn(step_sig)
                    valid_arg = valid if valid is not None else jnp.asarray(True)
                    (
                        zs_best_loss,
                        zs_best_states_tree,
                        zs_best_preds_tree,
                        zs_has_finite,
                        zs_alive,
                        zs_valid_steps,
                        out_dyn_t,
                        out_opt_tree,
                    ) = zs_select_fn(
                        graph_design_loss,
                        valid_arg,
                        zs_alive,
                        zs_has_finite,
                        zs_valid_steps,
                        zs_best_loss,
                        cand_states_tree,
                        cand_preds_packed[1],
                        zs_best_states_tree,
                        zs_best_preds_tree,
                        dyn_next_t,
                        dyn_prev_t,
                        next_opt_arg,
                        prev_opt_arg,
                    )
                except Exception as exc:
                    if not _is_oom(exc):
                        raise
                    return _replay_zs_unfused()
                if dyn_keys_t:
                    mutated_fields: dict[tuple[str, str], dict[int, object]] = {}
                    for (sn, cn, fi), arr_val in zip(dyn_keys_t, out_dyn_t):
                        mutated_fields.setdefault((sn, cn), {})[fi] = arr_val
                    rebuilt_states: ProteinStates = {}
                    for sn, comp_prev in step_protein_states.items():
                        new_comp = None
                        for cn, prot_prev in comp_prev.items():
                            f_updates = mutated_fields.get((sn, cn))
                            if f_updates is not None:
                                if new_comp is None:
                                    new_comp = dict(comp_prev)
                                fields_list = [
                                    prot_prev.sequence,
                                    prot_prev.atoms,
                                    prot_prev.atom_mask,
                                    prot_prev.flags,
                                    prot_prev.residue_index,
                                ]
                                for fi, arr_val in f_updates.items():
                                    fields_list[fi] = arr_val
                                new_comp[cn] = Protein(*fields_list)
                        rebuilt_states[sn] = comp_prev if new_comp is None else new_comp
                    protein_states = rebuilt_states
                else:
                    protein_states = step_protein_states
                if opt_state is not None:
                    sequence_optimizer.optimizer_state = out_opt_tree
                    zs_opt_state_tree = out_opt_tree
                sequence_optimizer.last_update_valid = valid
                sequence_optimizer.sequence_update_count += 1
                design_schedule.record_sequence_update()
                sequence_updates += 1
                stripped_step_preds = _strip_predictions_distogram(predictions) if strip_best_dist else predictions
                if record_sequence_update is not None:
                    zs_rec_buffer.append((sequence_updates, stripped_step_preds))
                if early_exit_checkpoints and cp_idx < len(early_exit_checkpoints):
                    zs_pending_iptm.append((sequence_updates, _first_iptm_scalar(stripped_step_preds)))
                if max_shadow_step and sequence_updates <= max_shadow_step:
                    zs_pending_shadow.append((sequence_updates, _first_iptm_scalar(stripped_step_preds)))
                measured_predictions = stripped_step_preds
                predictions = None
                if early_exit_checkpoints and cp_idx < len(early_exit_checkpoints) and sequence_updates >= early_exit_checkpoints[cp_idx][0]:
                    is_sched_done = bool(design_schedule.is_complete(measured_predictions)) if _schedule_is_pure_should_update(design_schedule) else False
                    seg_status = _flush_zs_segment(is_final=is_sched_done)
                    if seg_status == 'oom_replay':
                        return _replay_zs_unfused()
                    if seg_status in ('stopped', 'early_exit', 'done'):
                        break
                continue
        if async_pipeline:
            # Snapshot the post-grad key for NaN rollback (matches sync break on NaN/nan_grad after step k-1 ran grad)
            # and pre-grad key for rolling back speculative step k on early_exit / recorder exception.
            post_grad_has_key = hasattr(design_model, 'key')
            post_grad_key = design_model.key if post_grad_has_key else None
            step_rollback = _snapshot_rollback(post_grad_has_key, post_grad_key)
            spec_rollback = _snapshot_rollback(pre_grad_has_key, pre_grad_key)
            step_update_num = None
            step_update_valid = None
            if fused_step is not None:
                protein_states = transfer_binder_sequences(protein_states, candidate)
                sequence_optimizer.optimizer_state = opt_state
                sequence_optimizer.last_update_valid = step_update_valid = valid
                sequence_optimizer.sequence_update_count += 1
                should_update = True
            else:
                for name, chain_gradient in chain_gradients.items():
                    accumulated_gradients.setdefault(name, []).append(chain_gradient)
                should_update = design_schedule.should_update_sequence(active_protein_states, predictions, accumulated_gradients)
                if should_update:
                    protein_states = transfer_binder_sequences(protein_states, sequence_optimizer.update_sequence(active_protein_states, accumulated_gradients))
                    step_update_valid = getattr(sequence_optimizer, 'last_update_valid', None)
                    accumulated_gradients = {}
            if should_update:
                design_schedule.record_sequence_update()
                sequence_updates += 1
                step_update_num = sequence_updates
            if pending is not None:
                try:
                    prev_status = _consume_pending()
                except Exception:
                    protein_states = step_protein_states
                    _restore_rollback(spec_rollback)
                    raise
                if prev_status == 'retry':
                    continue
                if prev_status in ('nan', 'nan_grad'):
                    break
                if prev_status == 'early_exit':
                    # Step k-1 was accepted and hit early exit: undo speculative step k completely so counters/schedule/RNG/last_update_valid match sync mode.
                    protein_states = step_protein_states
                    _restore_rollback(spec_rollback)
                    break
            pending = (step_protein_states, active_protein_states, active_losses, predictions,
                       graph_design_loss, step_update_num, step_rollback, step_update_valid, pre_grad_key)
            continue
        if fused_step is not None and not async_pipeline:
            # Synchronous T=1 fused serial step: matches unfused parity (Δloss == 0.0)
            # with a single JIT gradient+optimizer dispatch.
            sync_rollback = _snapshot_rollback(include_key=False)
            candidate_states = transfer_binder_sequences(protein_states, candidate)
            step_update_valid = valid
            try:
                if step_update_valid is not None:
                    raw_loss, raw_valid = jax.device_get((graph_design_loss, step_update_valid))
                    design_loss = float(raw_loss)
                    update_ok = bool(raw_valid)
                else:
                    design_loss = float(graph_design_loss)
                    update_ok = True
                if not math.isfinite(design_loss):
                    try:
                        design_loss = float(weighted_design_loss(active_losses, active_protein_states, {**predictions, **(reference_predictions or {})}))
                    except KeyError as missing_metric:
                        if missing_metric.args != ('distogram',):
                            raise
            except Exception as exc:
                # A deferred device OOM can first surface at readback; roll back
                # RNG/optimizer/schedule state and replay this step unfused.
                if not _is_oom(exc):
                    raise
                _restore_rollback(sync_rollback)
                if pre_grad_has_key:
                    design_model.key = pre_grad_key
                fused_step = None
                continue
            if not math.isfinite(design_loss):
                _restore_rollback(sync_rollback)
                break
            measured_predictions = predictions
            if select_best_round and (best_design_loss is None or design_loss < best_design_loss):
                best_design_loss, best_protein_states, best_predictions = (
                    design_loss,
                    protein_states,
                    _strip_predictions_distogram(predictions) if strip_best_dist else predictions,
                )
            if not update_ok:
                _restore_rollback(sync_rollback)
                break
            protein_states = candidate_states
            sequence_optimizer.optimizer_state = opt_state
            sequence_optimizer.last_update_valid = step_update_valid
            sequence_optimizer.sequence_update_count += 1
            design_schedule.record_sequence_update()
            sequence_updates += 1
            if record_sequence_update is not None:
                record_sequence_update(sequence_updates, predictions)
            if _check_early_exit(sequence_updates, predictions):
                break
            continue

        for name, chain_gradient in chain_gradients.items():
            accumulated_gradients.setdefault(name, []).append(chain_gradient)
        pure_should_update = _schedule_is_pure_should_update(design_schedule)
        if pure_should_update:
            should_update = design_schedule.should_update_sequence(active_protein_states, predictions, accumulated_gradients)
            if should_update and finite_grad_guard_enabled():
                # Speculatively dispatch the guarded device update (non-blocking, freezes non-finite state)
                # and coalesce (graph_design_loss, last_update_valid) into one D2H barrier per step.
                sync_rollback = _snapshot_rollback(include_key=False)
                candidate_states = transfer_binder_sequences(protein_states, sequence_optimizer.update_sequence(active_protein_states, accumulated_gradients))
                step_update_valid = getattr(sequence_optimizer, 'last_update_valid', None)
                if step_update_valid is not None:
                    raw_loss, raw_valid = jax.device_get((graph_design_loss, step_update_valid))
                    design_loss = float(raw_loss)
                    update_ok = bool(raw_valid)
                else:
                    design_loss = float(graph_design_loss)
                    update_ok = True
                if not math.isfinite(design_loss):
                    try:
                        design_loss = float(weighted_design_loss(active_losses, active_protein_states, {**predictions, **(reference_predictions or {})}))
                    except KeyError as missing_metric:
                        if missing_metric.args != ('distogram',):
                            raise
                if not math.isfinite(design_loss):
                    _restore_rollback(sync_rollback)
                    break
                measured_predictions = predictions
                if select_best_round and (best_design_loss is None or design_loss < best_design_loss):
                    best_design_loss, best_protein_states, best_predictions = (
                        design_loss,
                        protein_states,
                        _strip_predictions_distogram(predictions) if strip_best_dist else predictions,
                    )
                if select_filtered_round is not None and select_filtered_round(protein_states, predictions):
                    best_protein_states, best_predictions = (protein_states, predictions)
                if best_predictions is not None:
                    measured_predictions = None
                if not update_ok:
                    _restore_rollback(sync_rollback)
                    break
                protein_states = candidate_states
                accumulated_gradients = {}
                design_schedule.record_sequence_update()
                sequence_updates += 1
                if record_sequence_update is not None:
                    record_sequence_update(sequence_updates, predictions)
                if _check_early_exit(sequence_updates, predictions):
                    break
                if refresh_reference_predictions is not None:
                    reference_predictions = refresh_reference_predictions(protein_states, sequence_updates, sequence_optimizer) or reference_predictions
                continue
        design_loss = float(graph_design_loss)
        if not math.isfinite(design_loss):
            try:
                design_loss = float(weighted_design_loss(active_losses, active_protein_states, {**predictions, **(reference_predictions or {})}))
            except KeyError as missing_metric:
                if missing_metric.args != ('distogram',):
                    raise
        if not math.isfinite(design_loss):
            break
        measured_predictions = predictions
        if select_best_round and (best_design_loss is None or design_loss < best_design_loss):
            best_design_loss, best_protein_states, best_predictions = (
                design_loss,
                protein_states,
                _strip_predictions_distogram(predictions) if strip_best_dist else predictions,
            )
        if select_filtered_round is not None and select_filtered_round(protein_states, predictions):
            best_protein_states, best_predictions = (protein_states, predictions)
        if best_predictions is not None:
            measured_predictions = None
        pre_update_rollback = None
        if not pure_should_update:
            # Verify loss finiteness before calling schedules that may mutate peak/accumulator state.
            pre_update_rollback = _snapshot_rollback(include_key=False)
            should_update = design_schedule.should_update_sequence(active_protein_states, predictions, accumulated_gradients)
        if should_update:
            sync_rollback = _snapshot_rollback(include_key=False) if pre_update_rollback is None else pre_update_rollback
            candidate_states = transfer_binder_sequences(protein_states, sequence_optimizer.update_sequence(active_protein_states, accumulated_gradients))
            update_valid = getattr(sequence_optimizer, 'last_update_valid', None)
            if update_valid is not None and not bool(update_valid):
                _restore_rollback(sync_rollback)
                break
            protein_states = candidate_states
            accumulated_gradients = {}
            design_schedule.record_sequence_update()
            sequence_updates += 1
            if record_sequence_update is not None:
                record_sequence_update(sequence_updates, predictions)
            if _check_early_exit(sequence_updates, predictions):
                break
            if refresh_reference_predictions is not None:
                reference_predictions = refresh_reference_predictions(protein_states, sequence_updates, sequence_optimizer) or reference_predictions
    if zs_active:
        seg_status = _flush_zs_segment(is_final=True)
        if seg_status == 'oom_replay':
            return _replay_zs_unfused()
    if shadow_checkpoint_steps and shadow_checkpoint_values is not None:
        # Single end-of-stage batched device transfer (or zero transfers when already
        # materialized by zero-sync flush): zero per-step GPU synchronization.
        device_refs = [ref for _, ref in pending_shadow_scalars if ref is not None and not isinstance(ref, (int, float))]
        host_iter = iter(jax.device_get(device_refs)) if device_refs else iter(())
        seen_updates: dict[int, float | None] = {}
        for upd_num, ref in pending_shadow_scalars:
            if ref is None:
                seen_updates[upd_num] = None
            elif isinstance(ref, (int, float)):
                val = float(ref)
                seen_updates[upd_num] = val if math.isfinite(val) else None
            else:
                try:
                    val = float(next(host_iter))
                except (TypeError, ValueError, StopIteration):
                    val = None
                seen_updates[upd_num] = val if (val is not None and math.isfinite(val)) else None
        shadow_base = first_sequence_update if _shadow_start_step is None else _shadow_start_step
        for cp_step in sorted(shadow_checkpoint_steps):
            vals = [seen_updates.get(step) for step in range(shadow_base + 1, cp_step + 1)]
            if not vals or any(v is None for v in vals):
                shadow_checkpoint_values[cp_step] = None
            else:
                shadow_checkpoint_values[cp_step] = max(vals)
    winning_states, winning_predictions = (best_protein_states, best_predictions) if best_predictions is not None else (protein_states, measured_predictions)
    if winning_predictions is not None:
        winning_predictions = {name: pred.materialize() if hasattr(pred, 'materialize') else pred for name, pred in winning_predictions.items()}
    return winning_states, winning_predictions


def run_sequence_mutation_stage(protein_states: ProteinStates, design_model: ProteinPredictor, losses: dict[str, DesignLoss], mutation_sampler: SequenceMutationSampler, design_schedule: DesignSchedule, record_sequence_update: Callable[[int, StructurePredictions], None] | None=None, reference_predictions: StructurePredictions | None=None, refresh_reference_predictions: Callable[..., StructurePredictions | None] | None=None) -> tuple[ProteinStates, StructurePredictions]:
    from bindcraft.af import accel
    strip_dist = _strip_best_distogram_enabled()
    can_hoist_mutate = (
        tpu_mutate_hoist_sync_enabled()
        and accel.fast_kernels_enabled()
        and compiled_weighted_design_loss is _ORIG_COMPILED_WEIGHTED_DESIGN_LOSS
        and type(mutation_sampler) is SemigreedySequenceSampler
        and not mutation_sampler.multi_chain_binders
        and mutation_sampler.mutation_weighting in ('interface_iptm', 'plddt')
        and not reference_predictions
        and refresh_reference_predictions is None
        and (record_sequence_update is None or getattr(record_sequence_update, 'is_async_scalar_only', False))
        and isinstance(design_schedule, FixedTargetSchedule)
        and type(design_schedule).should_update_sequence is IterationLimitedDesignSchedule.should_update_sequence
        and len(protein_states) == 1
    )
    if can_hoist_mutate:
        state_name = next(iter(protein_states))
        comp0 = protein_states[state_name]
        chain_names = tuple(sorted(comp0))
        chain_lengths = tuple(len(comp0[n]) for n in chain_names)
        designed = [
            (n, sum(chain_lengths[:i]))
            for i, n in enumerate(chain_names)
            if bool(has_residue_flag(comp0[n].flags, ResidueFlags.DESIGN).any())
        ]
        if len(designed) == 1 and all(entry.required_states <= {state_name} for entry in losses.values()):
            binder_name, binder_offset = designed[0]
            orig_states = protein_states
            orig_binder = comp0[binder_name]
            seq_dtype = orig_binder.sequence.dtype
            aa_count = int(orig_binder.sequence.shape[-1])
            active_loss_names = tuple(name for name, entry in losses.items() if entry.required_states <= {state_name})
            default_loss_dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
            weights_arr = tuple(jnp.asarray(losses[n].weight, dtype=default_loss_dtype) for n in active_loss_names)
            iface_mask_names = tuple(n for n in active_loss_names if losses[n].interface_mask is not None)
            iface_masks_arr = tuple(losses[n].interface_mask for n in iface_mask_names)
            omitted_mask = mutation_sampler.omitted_amino_acid_masks.setdefault(
                binder_name, omitted_amino_acid_mask(orig_binder.sequence).any(0)
            )
            total_len = sum(chain_lengths)
            if mutation_sampler.chain_plddt:
                prev_plddt = jnp.concatenate(
                    [mutation_sampler.chain_plddt.get(n, jnp.zeros(len(comp0[n]), dtype=jnp.float32)) for n in chain_names]
                )
            else:
                prev_plddt = jnp.zeros((total_len,), dtype=jnp.float32)
            prev_iface_w = mutation_sampler.interface_weights(chain_names, comp0)
            if prev_iface_w.ndim == 0:
                prev_iface_w = jnp.ones((total_len,), dtype=jnp.float32)
            mut_key = mutation_sampler.key
            if mutation_sampler.best_design_loss is not None and mutation_sampler.best_protein_states is not None:
                init_loss_dtype = jnp.result_type(mutation_sampler.best_design_loss, default_loss_dtype)
                best_loss = jnp.asarray(mutation_sampler.best_design_loss, dtype=init_loss_dtype)
                best_seq = mutation_sampler.best_protein_states[state_name][binder_name].sequence
                has_init_best = True
            else:
                best_loss = jnp.asarray(jnp.inf, dtype=default_loss_dtype)
                best_seq = orig_binder.sequence
                has_init_best = False
            cand_seq = orig_binder.sequence
            predictions = None
            last_stripped_preds = None
            sequence_updates = 0
            mut_step_cache: dict[tuple, Callable] = {}
            rec_scalar_only = isinstance(record_sequence_update, TrajectoryRecorder) and record_sequence_update.is_async_scalar_only
            rec_buffer: list = []
            hoist_ok = True

            def _commit_hoisted_state() -> None:
                nonlocal protein_states
                mutation_sampler.key = mut_key
                if sequence_updates > 0:
                    mutation_sampler.best_design_loss = best_loss
                    best_complex = {**comp0, binder_name: orig_binder.replace(sequence=best_seq)}
                    mutation_sampler.best_protein_states = {state_name: best_complex}
                    split_p = split_residue_arrays_by_chain(chain_names, chain_lengths, plddt=prev_plddt, iw=prev_iface_w)
                    mutation_sampler.chain_plddt.update({n: split_p[n]['plddt'] for n in chain_names})
                    if mutation_sampler.mutation_weighting == 'interface_iptm':
                        mutation_sampler.chain_interface_weights.update({n: split_p[n]['iw'] for n in chain_names})
                    protein_states = transfer_binder_sequences(orig_states, {state_name: best_complex})
                    if record_sequence_update is not None:
                        if rec_scalar_only:
                            for upd_num, scalar_dict in rec_buffer:
                                record_sequence_update._pending_metric_rows.append(
                                    (record_sequence_update.design_stage, upd_num, scalar_dict)
                                )
                        else:
                            for upd_num, rec_preds in rec_buffer:
                                record_sequence_update(upd_num, rec_preds)
                        rec_buffer.clear()

            while not design_schedule.is_complete(predictions):
                active_comp = {**comp0, binder_name: orig_binder.replace(sequence=cand_seq)}
                candidate_states = {state_name: active_comp}
                raw_preds = design_model.predict(candidate_states)
                pred_obj = raw_preds[state_name]
                if not all(
                    _is_array_like(f)
                    for n in chain_names
                    for f in (
                        pred_obj.protein_complex[n].sequence,
                        pred_obj.protein_complex[n].atoms,
                        pred_obj.protein_complex[n].atom_mask,
                        pred_obj.protein_complex[n].flags,
                        pred_obj.protein_complex[n].residue_index,
                    )
                ) or not all(_is_array_like(v) for v in pred_obj.metrics.values()):
                    # Commit all accumulated hoisted sampler state and buffered recorder
                    # rows before scoring this step through the ordinary sampler path.
                    _commit_hoisted_state()
                    design_loss = compiled_weighted_design_loss(losses, candidate_states, raw_preds)
                    stripped = _strip_predictions_distogram(raw_preds) if strip_dist else raw_preds
                    predictions = stripped
                    protein_states = transfer_binder_sequences(protein_states, mutation_sampler.select_best_sequence(design_loss, stripped))
                    design_schedule.record_sequence_update()
                    sequence_updates += 1
                    if record_sequence_update is not None:
                        record_sequence_update(sequence_updates, stripped)
                    hoist_ok = False
                    break
                cand_fields = tuple(
                    (active_comp[n].sequence, active_comp[n].atoms, active_comp[n].atom_mask, active_comp[n].flags, active_comp[n].residue_index)
                    for n in chain_names
                )
                pred_fields = tuple(
                    (
                        pred_obj.protein_complex[n].sequence,
                        pred_obj.protein_complex[n].atoms,
                        pred_obj.protein_complex[n].atom_mask,
                        pred_obj.protein_complex[n].flags,
                        pred_obj.protein_complex[n].residue_index,
                    )
                    for n in chain_names
                )
                metrics_d = dict(pred_obj.metrics)
                metric_names = tuple(metrics_d.keys())
                remaining = int(design_schedule.iterations) - int(design_schedule.completed_sequence_updates)
                do_propose = remaining > 1
                local_key = (metric_names, do_propose)
                step_fn = mut_step_cache.get(local_key)
                if step_fn is None:
                    leaf_dtypes = tuple(
                        str(getattr(v, 'dtype', type(v)))
                        for v in jax.tree_util.tree_leaves((cand_fields, pred_fields, metrics_d, best_loss, weights_arr, iface_masks_arr))
                    )
                    step_fn = _get_t1_mutate_step_fn(
                        state_name=state_name,
                        chain_names=chain_names,
                        chain_lengths=chain_lengths,
                        binder_name=binder_name,
                        binder_offset=binder_offset,
                        losses_ref=losses,
                        active_loss_names=active_loss_names,
                        iface_mask_names=iface_mask_names,
                        metric_names=metric_names,
                        mutation_weighting=mutation_sampler.mutation_weighting,
                        leaf_dtypes=leaf_dtypes,
                        do_propose=do_propose,
                        seq_dtype=seq_dtype,
                        aa_count=aa_count,
                    )
                    mut_step_cache[local_key] = step_fn
                init_best_arg = jnp.asarray((not has_init_best) and (sequence_updates == 0))
                cand_seq, best_loss, best_seq, prev_plddt, prev_iface_w, mut_key = step_fn(
                    cand_fields,
                    pred_fields,
                    metrics_d,
                    best_loss,
                    best_seq,
                    prev_plddt,
                    prev_iface_w,
                    mut_key,
                    omitted_mask,
                    init_best_arg,
                    weights_arr,
                    iface_masks_arr,
                )
                # Drop distogram immediately after the on-device loss evaluation.
                metrics_d.pop('distogram', None)
                last_stripped_preds = {state_name: StructurePrediction(protein_complex=pred_obj.protein_complex, metrics=metrics_d)}
                predictions = last_stripped_preds
                design_schedule.record_sequence_update()
                sequence_updates += 1
                if record_sequence_update is not None:
                    if rec_scalar_only:
                        rec_buffer.append((sequence_updates, _extract_scalar_metrics_dict(last_stripped_preds)))
                    else:
                        rec_buffer.append((sequence_updates, last_stripped_preds))
            if hoist_ok:
                # Single end-of-mutate sync (instead of 2x host sync per step).
                _commit_hoisted_state()
                return protein_states, last_stripped_preds
            else:
                initial_sequence_scored = True
                while not design_schedule.is_complete(predictions):
                    active_protein_states = design_schedule.select_protein_states(protein_states, predictions)
                    candidate_states = mutation_sampler.propose_sequence_mutation(active_protein_states) if initial_sequence_scored else active_protein_states
                    initial_sequence_scored = True
                    predictions = design_model.predict(candidate_states)
                    design_loss = compiled_weighted_design_loss(losses, candidate_states, {**predictions, **(reference_predictions or {})})
                    if strip_dist:
                        predictions = _strip_predictions_distogram(predictions)
                    protein_states = transfer_binder_sequences(protein_states, mutation_sampler.select_best_sequence(design_loss, predictions))
                    design_schedule.record_sequence_update()
                    sequence_updates += 1
                    if record_sequence_update is not None:
                        record_sequence_update(sequence_updates, predictions)
                return protein_states, predictions
    predictions, initial_sequence_scored = None, False
    sequence_updates = 0
    while not design_schedule.is_complete(predictions):
        active_protein_states = design_schedule.select_protein_states(protein_states, predictions)
        candidate_states = mutation_sampler.propose_sequence_mutation(active_protein_states) if initial_sequence_scored else active_protein_states
        initial_sequence_scored = True
        predictions = design_model.predict(candidate_states)
        design_loss = compiled_weighted_design_loss(losses, candidate_states, {**predictions, **(reference_predictions or {})})
        if strip_dist:
            predictions = _strip_predictions_distogram(predictions)
        protein_states = transfer_binder_sequences(protein_states, mutation_sampler.select_best_sequence(design_loss, predictions))
        design_schedule.record_sequence_update()
        sequence_updates += 1
        if record_sequence_update is not None:
            record_sequence_update(sequence_updates, predictions)
        if refresh_reference_predictions is not None:
            reference_predictions = refresh_reference_predictions(protein_states, sequence_updates) or reference_predictions
    return protein_states, predictions

def restore_wild_type_target_operation(design_settings: BinderDesignSettings, wild_type_states: ProteinStates) -> StageOperation:
    def restore_wild_type_target(trajectory: TrajectoryState) -> TrajectoryState:
        return trajectory._replace(protein_states=restore_wild_type_targets(trajectory.protein_states, wild_type_states, design_settings.settings), design_target_states=wild_type_states)
    return StageOperation('restore the wild-type target', restore_wild_type_target)

def pooled_prediction_operation(design_settings: BinderDesignSettings, design_model: ProteinPredictor, sequence_optimizer: SequenceOptimizer) -> StageOperation:
    def pool_multitarget_predictions(trajectory: TrajectoryState) -> TrajectoryState:
        protein_states = transfer_binder_sequences(trajectory.design_target_states, trajectory.protein_states)
        sequence_parameters = dict(zip(('softmax_weight', 'one_hot_weight', 'temperature', 'logit_scale'), sequence_optimizer.sequence_parameters()))
        return trajectory._replace(protein_states=protein_states, predictions=pooled_stage_predictions(design_model, protein_states, int(design_settings.settings.get('multitarget_filter_models', 1)), sequence_parameters))
    return StageOperation('pool the multitarget predictions', pool_multitarget_predictions)

def beta_sheet_budget_operation(design_settings: BinderDesignSettings, design_model: DifferentiableProteinPredictor, sequence_optimizers: dict[str, SequenceOptimizer]) -> StageOperation:
    settings = design_settings.settings
    def widen_budget_for_beta_sheet(trajectory: TrajectoryState) -> TrajectoryState:
        raw_trigger = settings.get('betasheet_reopt_trigger')
        trigger = float(DEFAULT_SETTINGS['betasheet_reopt_trigger'] if raw_trigger is None else raw_trigger)
        if trigger >= 1.0:
            return trajectory
        raw_refine = settings.get('betasheet_reopt_extra_refine_steps')
        extra_refine = int(DEFAULT_SETTINGS['betasheet_reopt_extra_refine_steps'] if raw_refine is None else raw_refine)
        raw_anneal = settings.get('betasheet_reopt_extra_anneal_steps')
        extra_anneal = int(DEFAULT_SETTINGS['betasheet_reopt_extra_anneal_steps'] if raw_anneal is None else raw_anneal)
        raw_recycles = settings.get('betasheet_reopt_recycles')
        target_recycles = design_model.num_recycle if raw_recycles is None else int(raw_recycles)
        if extra_refine == 0 and extra_anneal == 0 and target_recycles == design_model.num_recycle:
            return trajectory
        beta_sheet_fraction = binder_beta_sheet_fraction_metric(trajectory.protein_states, trajectory.predictions, binder=design_settings.designed_binder_chain)
        if beta_sheet_fraction is not None and beta_sheet_fraction > trigger:
            sequence_optimizers['refine'].iterations += extra_refine
            sequence_optimizers['anneal'].iterations += extra_anneal
            design_model.num_recycle = target_recycles
        return trajectory
    return StageOperation('widen the budget for a beta-sheet binder', widen_budget_for_beta_sheet)

def freeze_induced_fit_operation() -> StageOperation:
    def freeze_induced_fit_hinge(trajectory: TrajectoryState) -> TrajectoryState:
        losses = freeze_induced_fit_interface(trajectory.losses, trajectory.protein_states, trajectory.predictions)
        unfrozen = any((name.split('.')[0] == 'induced_fit_interface' and losses[name].interface_mask is None for name in induced_fit_hinge_names(losses)))
        return trajectory._replace(losses=losses, failed=('induced_fit_interface has no frozen interface',) if unfrozen else ())
    return StageOperation('freeze the induced-fit interface', freeze_induced_fit_hinge)

def binder_alone_operation(design_settings: BinderDesignSettings, design_model: DifferentiableProteinPredictor, multi_chain_binders: tuple[tuple[str, ...], ...], recorder: TrajectoryRecorder | None, stage_name: str) -> StageOperation:
    def optimize_binder_alone(trajectory: TrajectoryState) -> TrajectoryState:
        if recorder is not None:
            recorder.design_stage = f'{stage_name}_binder_alone'
        protein_states, predictions = run_binder_alone_optimization_block(trajectory.protein_states, trajectory.predictions, design_model, trajectory.losses, design_settings, stage_name, multi_chain_binders, recorder)
        return trajectory._replace(protein_states=protein_states, predictions=predictions, binder_alone_reference=predictions.get(BINDER_ALONE, trajectory.binder_alone_reference))
    return StageOperation('fold the binder alone', optimize_binder_alone)

def build_stage_plan(design_settings: BinderDesignSettings, losses: dict[str, DesignLoss], multi_chain_binders: tuple[tuple[str, ...], ...], design_model: DifferentiableProteinPredictor, wild_type_states: ProteinStates, recorder: TrajectoryRecorder | None=None) -> tuple[DesignStage, ...]:
    settings = design_settings.settings
    stage_rounds = merged_gradient_sequence_updates(design_settings)
    induced_fit_hinge = bool(induced_fit_hinge_names(losses))
    multitarget = len(design_settings.prepared_states) > 1
    sequence_optimizers = {'screen': LogitSequenceOptimizer(iterations=stage_rounds['screen'], start_softmax_weight=0.0, end_softmax_weight=0.9, multi_chain_binders=multi_chain_binders),
                           'refine': LogitSequenceOptimizer(iterations=stage_rounds['refine'], start_softmax_weight=0.9, end_softmax_weight=1.0, multi_chain_binders=multi_chain_binders),
                           'anneal': SequenceAnnealingOptimizer(iterations=stage_rounds['anneal'], multi_chain_binders=multi_chain_binders),
                           'harden': OneHotSequenceOptimizer(iterations=stage_rounds['harden'], multi_chain_binders=multi_chain_binders)}
    stage_plan = []
    for name in STAGE_NAMES:
        prepare, review, advance = [], [], []
        if name == 'harden' and settings.get('forced_targeting'):
            prepare.append(restore_wild_type_target_operation(design_settings, wild_type_states))
        if multitarget:
            review.append(pooled_prediction_operation(design_settings, design_model, sequence_optimizers[name]))
        if name == 'screen':
            review.append(beta_sheet_budget_operation(design_settings, design_model, sequence_optimizers))
        if name == 'screen' and induced_fit_hinge:
            advance.append(freeze_induced_fit_operation())
        if induced_fit_hinge and name != 'harden':
            advance.append(binder_alone_operation(design_settings, design_model, multi_chain_binders, recorder, name))
        stage_plan.append(DesignStage(name, sequence_optimizers[name], name != 'harden', tuple(prepare), tuple(review), tuple(advance)))
    return tuple(stage_plan)

def required_final_states(design_settings: BinderDesignSettings, losses: dict[str, DesignLoss]) -> tuple[str, ...]:
    switches_conformation = any(BINDER_ALONE in group for group in design_settings.binder_shapes) or any(name.startswith('fold_switching') for name in losses)
    return (BINDER_ALONE,) if induced_fit_hinge_names(losses) or switches_conformation else ()

def run_stage_operations(operations: tuple[StageOperation, ...], trajectory: TrajectoryState) -> TrajectoryState:
    for operation in operations:
        trajectory = operation.apply(trajectory)
        if trajectory.failed:
            break
    return trajectory

def induced_fit_reference_arguments(losses: dict[str, DesignLoss], binder_alone_reference: StructurePrediction | None, design_model: ProteinPredictor, design_settings: BinderDesignSettings) -> dict:
    if binder_alone_reference is None:
        return {'losses': losses}
    return {'losses': induced_fit_reference_losses(losses, BINDER_ALONE), 'reference_predictions': {BINDER_ALONE: binder_alone_reference}, 'refresh_reference_predictions': binder_alone_reference_refresh(design_model, design_settings)}

def judge_stage(trajectory: TrajectoryState, design_settings: BinderDesignSettings, target_schedule: DesignSchedule, filter_stage: str) -> tuple[TrajectoryState, dict[str, float]]:
    stage_filters = design_stage_filters(design_settings, trajectory.protein_states, filter_stage)
    filter_predictions = stage_filter_predictions(target_schedule, trajectory.predictions, design_settings.settings.get('multitarget_cumulative_filter', len(design_settings.prepared_states) > 1))
    filter_result, measured = evaluate_design_filters(stage_filters, trajectory.protein_states, filter_predictions) if stage_filters else (True, {})
    return (trajectory if filter_result is True else trajectory._replace(predictions=filter_predictions, failed=tuple(filter_result))), measured

def gate_predictions(design_settings: BinderDesignSettings, design_model: ProteinPredictor, protein_states: ProteinStates, losses: dict[str, DesignLoss]) -> StructurePredictions:
    draws = int(design_settings.settings.get('mutate_gate_draws') or 1)
    if draws <= 1:
        return design_model.predict(protein_states)
    best_loss, best_predictions = None, None
    for _ in range(draws):
        predictions = design_model.predict(protein_states)
        design_loss = float(compiled_weighted_design_loss(losses, protein_states, predictions))
        if best_loss is None or design_loss < best_loss:
            best_loss, best_predictions = design_loss, predictions
    return best_predictions

def run_mutation_polish(design_settings: BinderDesignSettings, design_model: DifferentiableProteinPredictor, protein_states: ProteinStates, wild_type_states: ProteinStates, losses: dict[str, DesignLoss], binder_alone_reference: StructurePrediction | None, multi_chain_binders: tuple[tuple[str, ...], ...], mutation_random_key: Array, conformation_random_key: Array, target_names: tuple[str, ...], recorder: TrajectoryRecorder | None) -> tuple[ProteinStates, StructurePredictions, str | None]:
    settings = design_settings.settings
    mutate_steps = design_stage_rounds(settings)['mutate']
    if recorder is not None:
        recorder.design_stage = 'mutate'
    design_model.dropout = False
    #pLDDT weighting, for multitargeting
    mutation_sampler = SemigreedySequenceSampler(key=mutation_random_key, multi_chain_binders=multi_chain_binders, mutation_weighting='plddt' if len(design_settings.prepared_states) > 1 else 'interface_iptm')
    design_schedule = build_design_schedule(design_settings, wild_type_states, losses, mutate_steps, conformation_random_key)
    if len(design_settings.prepared_states) > 1:
        protein_states = transfer_binder_sequences(wild_type_states, protein_states)
        design_schedule = FixedTargetSchedule(mutate_steps)
    protein_states, predictions = run_sequence_mutation_stage(protein_states, design_model, mutation_sampler=mutation_sampler, design_schedule=design_schedule, record_sequence_update=recorder, **induced_fit_reference_arguments(losses, binder_alone_reference, design_model, design_settings))
    protein_states = transfer_binder_sequences(wild_type_states, protein_states)
    predictions = gate_predictions(design_settings, design_model, protein_states, losses)
    stage_filters = design_stage_filters(design_settings, protein_states, 'mutate')
    filter_result, measured = evaluate_design_filters(stage_filters, protein_states, predictions) if stage_filters else (True, {})
    print(stage_outcome('mutate', filter_result is True, () if filter_result is True else tuple(filter_result), target_names, measured), flush=True)
    return protein_states, predictions, None if filter_result is True else 'mutate'

def run_trajectory(design_settings: BinderDesignSettings, design_model: DifferentiableProteinPredictor, key: Array, trajectory_directory: str | None=None, targets: dict[str, Protein] | None=None, *, desperation_rung: int=0, active_autotune: bool=False, early_exit_info: dict | None=None, binder_chains: dict[str, Protein] | None=None) -> tuple[ProteinStates, StructurePredictions, str | None]:
    from bindcraft.early_exit import evaluate_policy_shadow, extract_single_target_iptm, extract_single_target_plddt, resolve_early_exit_plan
    settings = design_settings.settings
    ee_plan = resolve_early_exit_plan(settings, tuple(design_settings.prepared_states), desperation_rung=desperation_rung, active_autotune=active_autotune)
    early_exit_policy = ee_plan.active_policy
    shadow_mode = ee_plan.effective_mode == 'shadow'
    stage_durations_s: dict[str, float] = {}
    shadow_screen_checkpoints: dict[int, float | None] = {}
    screen_stage_metrics: dict[str, float] = {}
    refine_stage_metrics: dict[str, float] | None = None
    stock_screen_passed = False
    stock_refine_passed = False
    ee_trigger: dict | None = None
    binder_initialization_key, mutation_random_key = jax.random.split(key)
    conformation_random_key = jax.random.split(binder_initialization_key)[1]
    protein_states, multi_chain_binders, losses = initialize_design_trajectory(design_settings, binder_initialization_key, targets, binder_chains=binder_chains)
    keep_frames = bool(settings.get('save_design_frames') or settings.get('save_design_animations') or settings.get('save_loss_plots'))
    recorder = TrajectoryRecorder(trajectory_directory, keep_frames, receptor_chain_layouts(design_settings), keep_sequences=bool(settings.get('save_design_sequences'))) if trajectory_directory is not None else None
    target_names = tuple(state.name for state in design_settings.prepared_states)
    wild_type_states = protein_states
    #focused epitope case
    if settings.get('forced_targeting'):
        protein_states = force_epitope_targeting(protein_states, settings)
        if recorder is not None:
            for name, protein_complex in protein_states.items():
                write_structure({chain: protein for chain, protein in protein_complex.items() if chain == target_chain_name(design_settings.target_chain_prefix, name)}, trajectory_output_path(trajectory_directory, f'forced_targeting_{name}.pdb'), receptor_chains=receptor_chain_layouts(design_settings))
    stage_plan = build_stage_plan(design_settings, losses, multi_chain_binders, design_model, wild_type_states, recorder)
    target_schedule = build_target_schedule(design_settings, protein_states, stage_plan[0].sequence_optimizer.iterations, stage_plan[0].name)
    trajectory, failed_stage = TrajectoryState(protein_states, {}, protein_states, losses), None
    screen_gate_iptm: float | None = None
    for stage in stage_plan:
        stage_t0 = time.perf_counter()
        if recorder is not None:
            recorder.design_stage = stage.name
            recorder.sequence_parameters = stage.sequence_optimizer.sequence_parameters
        trajectory = run_stage_operations(stage.prepare, trajectory)
        design_model.dropout = stage.dropout and settings.get('design_dropout', DEFAULT_SETTINGS['design_dropout'])
        design_schedule = build_design_schedule(design_settings, trajectory.design_target_states, trajectory.losses, stage.sequence_optimizer.iterations, conformation_random_key, target_schedule, stage.name)
        stage_ee: dict = {}
        stage_checkpoints = early_exit_policy.screen_checkpoints if (early_exit_policy is not None and stage.name == 'screen') else ()
        stage_shadow_steps = ee_plan.shadow_checkpoint_steps() if (shadow_mode and stage.name == 'screen') else ()
        protein_states, predictions = run_gradient_design_stage(trajectory.protein_states, design_model, sequence_optimizer=stage.sequence_optimizer, design_schedule=design_schedule, record_sequence_update=recorder, select_best_round=len(design_settings.prepared_states) < 2, select_filtered_round=rotating_stage_filter_round(design_settings, target_schedule, trajectory.protein_states, stage.name), early_exit_checkpoints=stage_checkpoints, early_exit_outcome=stage_ee, shadow_checkpoint_steps=stage_shadow_steps, shadow_checkpoint_values=shadow_screen_checkpoints if stage_shadow_steps else None, **induced_fit_reference_arguments(trajectory.losses, trajectory.binder_alone_reference, design_model, design_settings))
        if stage_ee.get('triggered'):
            stage_durations_s[stage.name] = time.perf_counter() - stage_t0
            ee_trigger = stage_ee
            trajectory = trajectory._replace(protein_states=protein_states, predictions=predictions or {}, failed=(stage_ee['reason'],))
            print(stage_outcome(stage.name, False, trajectory.failed, target_names, {'i_pTM': stage_ee['max_iptm']}), flush=True)
            failed_stage = stage.name
            break
        if predictions is None:
            trajectory = trajectory._replace(predictions={}, failed=('no finite round',))
        else:
            trajectory = run_stage_operations(stage.review, trajectory._replace(protein_states=protein_states, predictions=predictions))
        stage_metrics: dict[str, float] = {}
        if not trajectory.failed:
            trajectory, stage_metrics = judge_stage(trajectory, design_settings, target_schedule, stage.name)
        if stage.name == 'screen':
            screen_stage_metrics = dict(stage_metrics)
            stock_screen_passed = not trajectory.failed
            screen_gate_iptm = extract_single_target_iptm(stage_metrics)
        elif stage.name == 'refine':
            refine_stage_metrics = dict(stage_metrics)
            stock_refine_passed = not trajectory.failed
        if not trajectory.failed and early_exit_policy is not None:
            if stage.name == 'screen':
                screen_hit = early_exit_policy.evaluate_screen_gate(stage_metrics)
                if screen_hit is not None:
                    ee_trigger = screen_hit
                    trajectory = trajectory._replace(failed=(screen_hit['reason'],))
            elif stage.name == 'refine':
                refine_hit = early_exit_policy.evaluate_refine_gate(screen_gate_iptm, stage_metrics)
                if refine_hit is not None:
                    ee_trigger = refine_hit
                    trajectory = trajectory._replace(failed=(refine_hit['reason'],))
        if not trajectory.failed:
            trajectory = run_stage_operations(stage.advance, trajectory)
        stage_durations_s[stage.name] = time.perf_counter() - stage_t0
        print(stage_outcome(stage.name, not trajectory.failed, trajectory.failed, target_names, stage_metrics), flush=True)
        if trajectory.failed:
            failed_stage = stage.name
            break
    protein_states, predictions, losses = trajectory.protein_states, trajectory.predictions, trajectory.losses
    if failed_stage is None and design_stage_rounds(settings)['mutate']:
        mut_t0 = time.perf_counter()
        protein_states, predictions, failed_stage = run_mutation_polish(design_settings, design_model, protein_states, wild_type_states, losses, trajectory.binder_alone_reference, multi_chain_binders, mutation_random_key, conformation_random_key, target_names, recorder)
        stage_durations_s['mutate'] = time.perf_counter() - mut_t0
    if failed_stage is None:
        stage_filters = design_stage_filters(design_settings, protein_states, 'final')
        filter_result, measured = evaluate_design_filters(stage_filters, protein_states, predictions) if stage_filters else (True, {})
        failed_stage = None if filter_result is True else 'final'
        print(hallucination_successful() if filter_result is True else stage_outcome('final', False, tuple(filter_result), target_names, measured), flush=True)
    if BINDER_ALONE in required_final_states(design_settings, losses) and BINDER_ALONE not in predictions:
        predictions = {**predictions, **design_model.predict(binder_alone_state(protein_states, primary_target_state(protein_states), design_settings.target_chain_prefix))}
    if recorder is not None:
        recorder.write_trajectory_outputs(settings)
    if early_exit_info is not None:
        early_exit_info.update({
            'requested_mode': ee_plan.requested_mode,
            'effective_mode': ee_plan.effective_mode,
            'bypass_reason': ee_plan.bypass_reason,
            'modality_family': ee_plan.modality_family,
            'gate': ee_trigger['gate'] if ee_trigger else '',
            'value': ee_trigger['value'] if ee_trigger else None,
            'threshold': ee_trigger['threshold'] if ee_trigger else None,
            'reason': ee_trigger['reason'] if ee_trigger else '',
            'stage_durations_s': stage_durations_s,
        })
        if shadow_mode:
            s_ip = extract_single_target_iptm(screen_stage_metrics)
            s_pl = extract_single_target_plddt(screen_stage_metrics)
            r_ip = extract_single_target_iptm(refine_stage_metrics) if refine_stage_metrics else None
            r_pl = extract_single_target_plddt(refine_stage_metrics) if refine_stage_metrics else None
            max_sr = max(s_ip, r_ip) if (s_ip is not None and r_ip is not None) else None
            early_exit_info['shadow'] = {
                'screen_checkpoints': {str(k): v for k, v in sorted(shadow_screen_checkpoints.items())},
                'stock_screen_passed': stock_screen_passed,
                'stock_refine_passed': stock_refine_passed,
                'screen_iptm': s_ip,
                'screen_plddt': s_pl,
                'refine_iptm': r_ip,
                'refine_plddt': r_pl,
                'max_sr_iptm': max_sr,
                'decisions': {
                    mode_name: evaluate_policy_shadow(
                        pol,
                        shadow_screen_checkpoints,
                        screen_stage_metrics,
                        refine_stage_metrics,
                        stock_screen_passed=stock_screen_passed,
                        stock_refine_passed=stock_refine_passed,
                    )
                    for mode_name, pol in ee_plan.shadow_policies
                },
            }
    return protein_states, predictions, failed_stage
