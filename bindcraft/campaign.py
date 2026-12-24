# Portions Copyright (c) 2026 Martin Pacesa, University of Zurich, and the BindCraft2 contributors (see LICENSES/BindCraft2-SAL.txt).
# Modifications and additions Copyright (c) 2026 Ariax Bio, LLC (see LICENSE).
# SPDX-License-Identifier: LicenseRef-BindCraft2-SAL AND LicenseRef-AriaxBio-SAL-1.0
from collections import deque
import concurrent.futures
import contextvars
import gc
import json
import os
import threading
import time
from dataclasses import dataclass
import jax
import jax.numpy as jnp
import numpy as np
from bindcraft import _apple, protein_preparation as _protein_preparation
from bindcraft._tpu_tuning import is_v6e_or_newer
from bindcraft.af2 import AlphaFoldDesignModel, MONOMER_POOL, MULTIMER_POOL, _settings_variable_length, af2_length_bucket, campaign_length_bucket, pad_design_chains, padded_prediction_length
from bindcraft.campaign_output import CAMPAIGN_METADATA_NAME, SUMMARY_FILENAME, trajectory_output_path, CampaignProgress, DEFAULT_PROJECT_FOLDER, RANKING_METRIC, RANK_STAGE, REFOLD_STAGE, TRAJECTORY_STAGE, accepted_state_suffixes, accepted_table, append_accepted_design, append_campaign_metrics, archive_trajectory_folder, campaign_folders, claimed_trajectory_directory, designed_span_stamp, discard_trajectory_structures, drawn_weight_stamp, model_score_stamp, rank_accepted_designs, read_metric_rows, reprediction_facts, structure_metadata, stage_folder, stage_table, target_ordered_row, timing_stamp, update_accepted_design_metrics, weighted_target_order, write_campaign_metadata, write_campaign_summary
from bindcraft.campaign_log import binder_optimization, campaign_budget_exhausted, campaign_closed, campaign_header, campaign_label, design_worker_index, speaks_for_the_campaign, trajectory_already_designed, trajectory_design_label, trajectory_header
from bindcraft.design_identity import design_hash, design_name, output_hash, runtime_fingerprint
from bindcraft.parameter_sweep import arm_trajectory_budget, autotuned_settings, autotuned_stamp, parameter_sweep_arms, parameter_sweep_options, sweep_block_budgets, write_sweep_record
from bindcraft.MPNN_stage import redesign_and_validate_binders, select_batched_validation_backend
from bindcraft.filters import INTERFACE_PDAE_METRICS, all_atom_clashes_metric, backbone_clashes_metric, binder_chain_sequences, design_sequence_report, design_stage_filters, evaluate_design_filters, residue_confidence_tracks, validates_unbound_binder
from bindcraft.design_workers import dispatch_design_workers, report_campaign_close, running_as_design_worker, selected_design_gpus
from bindcraft.desperation import desperate_settings_with_rung
from bindcraft.loss import DISTOGRAM_DEPENDENT_LOSSES
from bindcraft.model_weights import model_weights
from bindcraft.preflight import cleaned_campaign_settings, preflight_campaign
from bindcraft.protein import BINDER_ALONE, Protein, ResidueFlags, StructurePrediction, has_residue_flag, relax_protein_complex, superposed_on_binder, write_structure
from bindcraft.proteinmpnn import ProteinMPNNSequenceModel, compile_logging_enabled, expected_mpnn_sequence_dtype, expected_predicted_atoms_dtype, expected_validation_dtypes
from bindcraft.settings import DEFAULT_SETTINGS, PRESET_TIERS, build_design_settings, design_seeds_from_given_coordinates, parse_setting_overrides, read_campaign_metadata, read_settings, requested_core_profiles, requested_preset_names, resolve_cyclic_offset_mode, resolve_fast_kernels, resolve_validation_crop_flank, resolve_validation_model, select_design_and_validation_models, target_state_names, validation_seeds_from_given_coordinates
from bindcraft.protein_preparation import crops_a_disordered_target, receptor_chain_layouts, design_residue_count, frame_holding_target, initialize_design_trajectory, prepare_targets, states_holding_the_frame, target_frame_report, sampled_trajectory_values, sampled_trajectory_values_with_binder, validation_target_states
from bindcraft.target_schedule import losses_for_active_states
from bindcraft.trajectory import primary_target_state, run_trajectory
from bindcraft.trajectory_output import copy_trajectory_animation

DEFAULT_TRAJECTORY_ONLY_BUDGET = 100

def campaign_trajectory_budget(settings: dict) -> int | None:
    max_trajectories = settings.get('max_trajectories') or (DEFAULT_TRAJECTORY_ONLY_BUDGET if settings.get('trajectory_only') else None)
    arms = parameter_sweep_arms(settings)
    return arm_trajectory_budget(max_trajectories, len(arms)) if arms else max_trajectories

def scored_trajectory_metrics(design_settings, protein_states, predictions) -> dict[str, float]:
    #score the hallucinated pose on the same battery the refold stage runs, so the trajectory table is comparable rather than a dump of the optimiser's own loss terms
    if not predictions:
        return {}
    binder_chain = design_settings.designed_binder_chain
    target_prefix = design_settings.target_chain_prefix
    primary = next((name for name in target_state_names(design_settings) if name in predictions), primary_target_state(protein_states))
    stage_filters = design_stage_filters(design_settings, protein_states, 'final', campaign_filters=design_settings.filters)
    _result, metrics = evaluate_design_filters(stage_filters, protein_states, predictions)
    for name, interface_pdae in INTERFACE_PDAE_METRICS.items():
        value = interface_pdae(protein_states, predictions, prediction_state=primary, binder=binder_chain, target=f'{target_prefix}_{primary}')
        if value is not None:
            metrics[name] = value
    metrics['Binder_Sequence'] = binder_chain_sequences(predictions[primary].protein_complex, binder_chain)
    return metrics

def settings_provenance(settings: dict, setting_overrides: tuple[str, ...] | list[str]=()) -> dict[str, str]:
    #which preset file each tier drew from, and any overrides passed on top, recorded on every row of every table
    tiers = {'settings_core': requested_core_profiles(settings) or ('default',)}
    for tier in PRESET_TIERS:
        tiers[f'settings_{tier}'] = requested_preset_names(settings, tier)
    provenance = {name: ';'.join(names) for name, names in tiers.items() if names}
    if setting_overrides:
        provenance['settings_overrides'] = ' '.join(str(override) for override in setting_overrides)
    return provenance

def binder_protomer_length(protein_complex: dict, binder: str) -> int:
    return len(binder_chain_sequences(protein_complex, binder).split('/')[0])

def refuse_predictor_without_distogram(settings: dict, design_model) -> None:
    if getattr(design_model, 'provides_distogram', True):
        return
    needed = sorted(name for name in (settings.get('losses') or {}) if name.split('.')[0] in DISTOGRAM_DEPENDENT_LOSSES)
    if needed:
        raise ValueError(f"{type(design_model).__name__} returns no distogram, and these losses read one: {', '.join(needed)}. Use a predictor that provides a distogram, or drop those losses.")

def apply_desperation_settings(design_model, validation_model, settings: dict) -> None:
    design_model.num_recycle = int(settings.get('design_recycles', DEFAULT_SETTINGS['design_recycles']))
    for prediction_model in (design_model, validation_model):
        if prediction_model is not None:
            prediction_model.target_flexibility = float(settings.get('target_flexibility', DEFAULT_SETTINGS['target_flexibility']))
    if design_model is not None:
        design_model.large_complex_initialization = design_seeds_from_given_coordinates(settings)
    if validation_model is not None:
        validation_model.large_complex_initialization = validation_seeds_from_given_coordinates(settings)

def desperate_prediction_pools(design_model, validation_model, settings: dict, build_validation_model) -> tuple:
    selected_models = select_design_and_validation_models(settings, MULTIMER_POOL, MONOMER_POOL)
    design_model.models = tuple(model for model in selected_models.design_models if model in design_model.model_families) or design_model.models
    if validation_model is None or all(model in validation_model.model_families for model in selected_models.validation_models):
        return validation_model, selected_models.validation_models
    print(f"desperation: validation moves to the {resolve_validation_model(settings)} pool {selected_models.validation_models}, held out of the {len(design_model.models)} models design was narrowed to {design_model.models}", flush=True)
    return build_validation_model(selected_models.validation_models), selected_models.validation_models

def relaxed_accepted_design(validated_binder, primary_target: str, design_name: str, settings: dict) -> dict | None:
    try:
        relaxed_complex = relax_protein_complex(validated_binder.predictions[primary_target].protein_complex, {name[len('relax_'):]: value for name, value in settings.items() if name.startswith('relax_') and name != 'relax_accepted_designs'})
    except Exception as relax_failure:
        print(f'{design_name}: relaxation failed, keeping only the design as predicted ({relax_failure})', flush=True)
        return None
    relaxed_predictions = {primary_target: StructurePrediction(protein_complex=relaxed_complex, metrics=validated_binder.predictions[primary_target].metrics)}
    for check, clash_metric in (('Backbone_Clashes', backbone_clashes_metric), ('All_Atom_Clashes', all_atom_clashes_metric)):
        if check in validated_binder.metrics:
            validated_binder.metrics[f'Relaxed_{check}'] = clash_metric({}, relaxed_predictions, prediction_state=primary_target)
    validated_binder.metrics['Relaxed'] = 1.0
    return relaxed_complex

def _padded_state_shape_key(protein_states: dict) -> tuple:
    """Canonical gradient compile signature matching complex-aligned pad_design_chains shapes."""
    return tuple(
        (state_name, tuple((chain_name, len(protein)) for chain_name, protein in sorted(protein_complex.items())))
        for state_name, protein_complex in sorted(protein_states.items())
    )

def _padded_binder_total_length(
    drawn_binder_length: int,
    bucket_size: int,
    binder_copies: int = 1,
    binder_chain_lengths: tuple[int, ...] | None = None,
) -> int:
    """Return total padded binder residues matching af2.padded_prediction_complex per-copy padding."""
    if bucket_size <= 1:
        return int(drawn_binder_length)
    if binder_chain_lengths is not None:
        return sum(padded_prediction_length(int(cl), bucket_size) for cl in binder_chain_lengths)
    copies = max(1, int(binder_copies))
    if copies <= 1:
        return padded_prediction_length(int(drawn_binder_length), bucket_size)
    base_len, rem = divmod(int(drawn_binder_length), copies)
    return sum(
        padded_prediction_length(base_len + (1 if idx < rem else 0), bucket_size)
        for idx in range(copies)
    )


def _grad_length_bucket_key(
    drawn_binder_length: int,
    trajectory_targets: dict,
    bucket_size: int,
    target_pad_length: int = 0,
    binder_copies: int = 1,
    binder_chain_lengths: tuple[int, ...] | None = None,
    binder_chain_designed: tuple[bool, ...] | None = None,
) -> tuple:
    """Complex-aligned gradient bucket key matching pad_design_chains for variable-length campaigns."""
    copies = max(1, int(binder_copies))
    n_binder_chains = len(binder_chain_lengths) if binder_chain_lengths is not None else copies
    target_lens = tuple(
        (name, max(len(p), target_pad_length) if target_pad_length else len(p))
        for name, p in sorted(trajectory_targets.items())
    )
    has_held = (
        binder_chain_lengths is not None
        and binder_chain_designed is not None
        and len(binder_chain_designed) == len(binder_chain_lengths)
        and not all(binder_chain_designed)
    )
    if bucket_size <= 1:
        if has_held:
            assert binder_chain_lengths is not None and binder_chain_designed is not None
            effective_binder = sum(
                int(cl) if is_des else (max(int(cl), target_pad_length) if target_pad_length else int(cl))
                for cl, is_des in zip(binder_chain_lengths, binder_chain_designed)
            )
            return (effective_binder, n_binder_chains, target_lens)
        return (int(drawn_binder_length), n_binder_chains, target_lens)
    if has_held:
        assert binder_chain_lengths is not None and binder_chain_designed is not None
        designed_lens = [int(cl) for cl, is_des in zip(binder_chain_lengths, binder_chain_designed) if is_des]
        held_total = sum(
            (max(int(cl), target_pad_length) if target_pad_length else int(cl))
            for cl, is_des in zip(binder_chain_lengths, binder_chain_designed)
            if not is_des
        )
        if len(designed_lens) == 1 and len(target_lens) == 1:
            t_name, t_len = target_lens[0]
            aligned_total = padded_prediction_length(designed_lens[0] + held_total + t_len, bucket_size)
            return ((t_name, t_len, aligned_total),)
        binder_bucket = sum(padded_prediction_length(cl, bucket_size) for cl in designed_lens) + held_total
        return (
            binder_bucket,
            n_binder_chains,
            tuple((t_name, t_len, padded_prediction_length(binder_bucket + t_len, bucket_size)) for t_name, t_len in target_lens),
        )
    if n_binder_chains <= 1 and len(target_lens) == 1:
        t_name, t_len = target_lens[0]
        aligned_total = padded_prediction_length(int(drawn_binder_length) + t_len, bucket_size)
        return ((t_name, t_len, aligned_total),)
    binder_bucket = _padded_binder_total_length(
        drawn_binder_length, bucket_size, binder_copies=copies, binder_chain_lengths=binder_chain_lengths
    )
    return (
        binder_bucket,
        n_binder_chains,
        tuple((t_name, t_len, padded_prediction_length(binder_bucket + t_len, bucket_size)) for t_name, t_len in target_lens),
    )

def _bucket_key_max_residues(bucket_key: tuple) -> int:
    """Return the maximum padded complex residue count encoded by a _grad_length_bucket_key tuple."""
    if not bucket_key:
        return 0
    if len(bucket_key) == 1 and isinstance(bucket_key[0], tuple) and len(bucket_key[0]) == 3:
        return int(bucket_key[0][2])
    if len(bucket_key) == 3 and isinstance(bucket_key[2], tuple):
        if bucket_key[2] and isinstance(bucket_key[2][0], tuple) and len(bucket_key[2][0]) == 3:
            return max((int(item[2]) for item in bucket_key[2]), default=int(bucket_key[0]))
        return int(bucket_key[0]) + max((int(item[1]) for item in bucket_key[2]), default=0)
    return 0


def trajectory_length_bucket(design_settings, key: jax.Array, trajectory_number: int, target_pad_length: int = 0, known_targets: dict | None = None) -> tuple:
    traj_key = jax.random.fold_in(key, trajectory_number)
    if not design_settings.binder.scaffold:
        binder_init_key, conf_key = jax.random.split(jax.random.split(traj_key)[0])
        length_key, _ = jax.random.split(binder_init_key)
        copies = max(1, int(getattr(design_settings.binder, 'copies', 1)))
        protomer_len = int(_protein_preparation.sampled_binder_length(design_settings.binder.lengths, length_key))
        drawn_len = protomer_len * copies
        if known_targets is not None and not crops_a_disordered_target(design_settings):
            targets = known_targets
        else:
            trajectory_seed = int(jax.random.randint(conf_key, (), 0, 2 ** 30))
            targets = prepare_targets(design_settings, trajectory_seed)
        return _grad_length_bucket_key(
            drawn_len,
            targets,
            af2_length_bucket(design_settings.settings),
            target_pad_length=target_pad_length,
            binder_copies=copies,
            binder_chain_lengths=(protomer_len,) * copies,
        )
    binder_init_key, conf_key = jax.random.split(jax.random.split(traj_key)[0])
    binder_chains = _protein_preparation.prepare_binder_chains(design_settings, binder_init_key)
    chain_lens = tuple(len(p) for p in binder_chains.values())
    chain_designed = tuple(bool(has_residue_flag(p.flags, ResidueFlags.DESIGN).any()) for p in binder_chains.values())
    if known_targets is not None and not crops_a_disordered_target(design_settings):
        targets = known_targets
    else:
        trajectory_seed = int(jax.random.randint(conf_key, (), 0, 2 ** 30))
        targets = prepare_targets(design_settings, trajectory_seed)
    return _grad_length_bucket_key(
        sum(chain_lens),
        targets,
        af2_length_bucket(design_settings.settings),
        target_pad_length=target_pad_length,
        binder_copies=max(1, int(getattr(design_settings.binder, 'copies', 1))),
        binder_chain_lengths=chain_lens,
        binder_chain_designed=chain_designed,
    )

def resolved_attention_route(design_settings, alphafold_model, key: jax.Array) -> str:
    # Keep design_hash's attention_backend canonical across fast_kernels=true|false so
    # --core benchmark A/B runs and resume: true pair 1:1. Actual runtime kernel/fallback
    # state is recorded in campaign_metadata.json.
    return alphafold_model.attention_backend

def _bg_compile_forced() -> bool:
    return os.environ.get('BC2_BG_COMPILE', '').strip().lower() == 'force'


def _model_compile_config(model) -> tuple:
    lock = getattr(model, '_state_lock', None)
    if lock is not None:
        with lock:
            return (model.num_recycle, model.target_flexibility, model.large_complex_initialization)
    return (getattr(model, 'num_recycle', 0), getattr(model, 'target_flexibility', 0.0), getattr(model, 'large_complex_initialization', False))


def _single_state_gradient_slices(protein_states: dict, losses: dict) -> list[tuple[dict, dict]]:
    """Match MultitargetSchedule's single-active-state gradient calls when len(states) > 1."""
    if len(protein_states) <= 1:
        return [(protein_states, losses)]
    slices = []
    for state_name in sorted(protein_states):
        if state_name == BINDER_ALONE:
            continue
        active = {state_name: protein_states[state_name]}
        slices.append((active, losses_for_active_states(losses, active)))
    return slices or [(protein_states, losses)]


def _background_compile_allowed(max_state_residues: int = 0, *, include_next_bucket: bool = False) -> bool:
    if _apple.is_metal_backend():
        return False
    if os.environ.get('BC2_BG_COMPILE', '1').strip().lower() in ('0', 'false', 'f', 'no', 'n', 'off'):
        return False
    from bindcraft import _accel_cuda, _accel_tpu
    if _accel_tpu.is_tpu_backend():
        if os.environ.get('BC2_TPU_BG_COMPILE', '1').strip().lower() in ('0', 'false', 'f', 'no', 'n', 'off'):
            return False
        hbm_gib = _accel_tpu.effective_tpu_hbm_gib()
        if hbm_gib <= 0.0:
            return _bg_compile_forced()
        if max_state_residues > 640:
            return hbm_gib >= 32.0
        if include_next_bucket:
            return hbm_gib >= (14.5 if max_state_residues <= 320 else 28.0)
        return hbm_gib >= (12.0 if max_state_residues <= 320 else 15.0)
    if not _accel_cuda.is_cuda_backend():
        return False
    vram_gib = _accel_cuda.effective_cuda_vram_gib()
    if vram_gib <= 0.0:
        return _bg_compile_forced()
    if max_state_residues > 640:
        return vram_gib >= 40.0
    if include_next_bucket:
        min_vram = 16.0 if max_state_residues <= 320 else 28.0
        return vram_gib >= min_vram
    min_vram = 11.5 if max_state_residues <= 320 else 16.0
    return vram_gib >= min_vram


def _bg_compile_workers() -> int:
    """Return bounded background compiler worker count (1..3 on TPU; defaults to 2 on v6e+, 1 elsewhere)."""
    from bindcraft import _accel_tpu
    if not _accel_tpu.is_tpu_backend():
        return 1
    raw = os.environ.get('BC2_TPU_BG_COMPILE_WORKERS', '').strip()
    if not raw:
        return 2 if is_v6e_or_newer() else 1
    try:
        return max(1, min(3, int(raw)))
    except ValueError:
        return 2 if is_v6e_or_newer() else 1


def _early_bg_compile_enabled() -> bool:
    """Return True when early TPU background warmup (before first grad) is enabled (default on v6e+, off on v5e)."""
    from bindcraft import _accel_tpu
    if not _accel_tpu.is_tpu_backend():
        return False
    raw = os.environ.get('BC2_TPU_EARLY_BG_COMPILE', '').strip().lower()
    if not raw:
        return is_v6e_or_newer()
    return raw in ('1', 'true', 't', 'yes', 'y', 'on')


def _process_rss_mib() -> float | None:
    try:
        with open('/proc/self/statm', encoding='utf-8') as fh:
            rss_pages = int(fh.read().split()[1])
        return round((rss_pages * os.sysconf('SC_PAGE_SIZE')) / (1024.0 * 1024.0), 1)
    except Exception:
        return None


def _log_compile(event: str, **fields) -> None:
    if not compile_logging_enabled():
        return
    if 't' not in fields:
        fields['t'] = f'{time.monotonic():.3f}'
    rss = _process_rss_mib()
    if rss is not None and 'rss_mib' not in fields:
        fields['rss_mib'] = f'{rss:.1f}'
    parts = ' '.join(f'{k}={v}' for k, v in fields.items())
    print(f'[tc2-compile] {event}' + (f' {parts}' if parts else ''), flush=True)


def _cast_complex_dtypes(protein_complex: dict, atoms_dtype, sequence_dtype) -> dict:
    atoms_dt = jnp.dtype(atoms_dtype)
    seq_dt = jnp.dtype(sequence_dtype)
    return {
        name: protein.replace(
            atoms=protein.atoms.astype(atoms_dt) if protein.atoms.dtype != atoms_dt else protein.atoms,
            sequence=protein.sequence.astype(seq_dt) if protein.sequence.dtype != seq_dt else protein.sequence,
        )
        for name, protein in protein_complex.items()
    }


def _has_matching_prediction_exec(
    model,
    model_name: str,
    padded_len: int,
    cfg: tuple | None,
    *,
    atoms_dtype,
    sequence_dtype,
) -> bool:
    """Check whether ``model`` holds an in-memory compiled executable matching shape AND dtypes."""
    if hasattr(model, 'has_matching_prediction_exec'):
        return bool(model.has_matching_prediction_exec(
            model_name, padded_len, cfg=cfg,
            atoms_dtype=atoms_dtype, sequence_dtype=sequence_dtype,
        ))
    return False


def _validation_warmup_states(
    design_settings,
    trajectory_random_key: jax.Array,
    trajectory_seed: int,
    targets: dict | None=None,
) -> dict:
    init_key, _ = jax.random.split(trajectory_random_key)
    protein_states, _multi_chain_binders, _losses = initialize_design_trajectory(design_settings, init_key, targets)
    target_states = {name: comp for name, comp in protein_states.items() if name != BINDER_ALONE}
    val_states = dict(validation_target_states(design_settings, target_states, trajectory_seed))
    needs_unbound = (
        BINDER_ALONE in protein_states
        or validates_unbound_binder(design_settings.filters)
        or any(BINDER_ALONE in group for group in design_settings.binder_shapes)
    )
    if needs_unbound and val_states:
        first_complex = next(iter(val_states.values()))
        binder_only = {c: p for c, p in first_complex.items() if c in design_settings.binder_chains}
        if binder_only:
            val_states[BINDER_ALONE] = binder_only
    binder_chains = set(getattr(design_settings, 'binder_chains', ()))
    casted: dict = {}
    for state_name, comp in val_states.items():
        if state_name == BINDER_ALONE:
            atoms_dt, seq_dt = expected_validation_dtypes(unbound=True)
        else:
            target_chains = {c: p for c, p in comp.items() if c not in binder_chains}
            atoms_dt, seq_dt = expected_validation_dtypes(target_chains, unbound=False)
        casted[state_name] = _cast_complex_dtypes(comp, atoms_dt, seq_dt)
    return casted


def _validation_effective_batch_cap(design_settings, validation_model) -> tuple[int, int] | None:
    """Return ``(sequence_candidates, effective_cap)`` matching MPNN_stage batched validation policy."""
    from bindcraft import _cuda_batched_val

    if validation_model is None or not _cuda_batched_val.supports_batched_validation(validation_model):
        return None
    if bool(getattr(validation_model, 'dropout', False)):
        return None
    settings = design_settings.settings
    seq_candidates = int(settings.get('sequence_candidates', DEFAULT_SETTINGS['sequence_candidates']))
    if seq_candidates < 2:
        return None
    enough_raw = settings.get('enough_passing_sequences', DEFAULT_SETTINGS['enough_passing_sequences'])
    accepted_limit = int(enough_raw) if enough_raw else seq_candidates
    if accepted_limit < 2:
        return None
    val_backend, _raw_mode, val_chunk_width = select_batched_validation_backend(seq_candidates)
    if val_backend != 'cuda' or val_chunk_width < 2:
        return None
    effective_cap = min(val_chunk_width, accepted_limit)
    if effective_cap < 2:
        return None
    return seq_candidates, effective_cap


def _validation_state_batch_width(val_batch_cap: tuple[int, int] | None, padded_len: int) -> int:
    if val_batch_cap is None:
        return 1
    from bindcraft import _cuda_batched_val

    seq_candidates, effective_cap = val_batch_cap
    return min(
        _cuda_batched_val.cuda_val_batch_size(seq_candidates, padded_len=int(padded_len)),
        effective_cap,
    )


def _compile_validation_states(
    validation_model,
    v_states: dict,
    val_rep: str,
    design_settings,
    *,
    compile_blocking: bool,
) -> bool:
    """Precompile validation states, prioritizing batched unbound before serial fallbacks."""
    from bindcraft import _cuda_batched_val

    val_batch_cap = _validation_effective_batch_cap(design_settings, validation_model)
    if val_batch_cap is None or not v_states:
        validation_model.predict(v_states, model=val_rep, compile_only=True, compile_blocking=compile_blocking)
        return bool(getattr(getattr(validation_model, '_tls', None), 'predict_compile_ready', True))

    state_widths: dict[str, int] = {}
    for st_name, comp in v_states.items():
        vlen = _cuda_batched_val.resolved_state_padded_length(validation_model, comp)
        state_widths[st_name] = _validation_state_batch_width(val_batch_cap, vlen)

    batched_order = sorted(
        (name for name, width in state_widths.items() if width >= 2),
        key=lambda name: (0 if name == BINDER_ALONE else 1, name),
    )
    if not batched_order:
        validation_model.predict(v_states, model=val_rep, compile_only=True, compile_blocking=compile_blocking)
        return bool(getattr(getattr(validation_model, '_tls', None), 'predict_compile_ready', True))

    all_ready = True
    for st_name in batched_order:
        ready = _cuda_batched_val.compile_batched_prediction(
            validation_model,
            v_states[st_name],
            val_rep,
            state_widths[st_name],
            compile_blocking=compile_blocking,
        )
        all_ready = all_ready and bool(ready)

    # Keep serial complex warmup (e.g. complex_192) ahead of lower-priority serial unbound fallback.
    serial_complex_states = {
        st_name: comp for st_name, comp in v_states.items() if st_name != BINDER_ALONE and state_widths[st_name] <= 1
    }
    if serial_complex_states:
        validation_model.predict(serial_complex_states, model=val_rep, compile_only=True, compile_blocking=compile_blocking)
        all_ready = all_ready and bool(getattr(getattr(validation_model, '_tls', None), 'predict_compile_ready', True))

    serial_fallback_states = {
        st_name: comp
        for st_name in sorted(v_states, key=lambda name: (1 if name == BINDER_ALONE else 0, name))
        if (st_name == BINDER_ALONE or state_widths[st_name] >= 2)
        for comp in (v_states[st_name],)
    }
    if serial_fallback_states:
        validation_model.predict(serial_fallback_states, model=val_rep, compile_only=True, compile_blocking=compile_blocking)
        all_ready = all_ready and bool(getattr(getattr(validation_model, '_tls', None), 'predict_compile_ready', True))
    return all_ready


def _representative_models_by_family(model, model_names: tuple[str, ...]) -> tuple[str, ...]:
    seen: set = set()
    reps: list[str] = []
    for name in model_names:
        family = model.model_families.get(name)
        if family is not None and family not in seen:
            seen.add(family)
            reps.append(name)
    return tuple(reps)


class _CampaignBackgroundCompiler:
    """Bounded background XLA precompiler (1 worker default; opt-in 1..3 on TPU).

    Overlaps design-predict (mutate), ProteinMPNN, and held-out validation compilation
    with foreground gradient work without unbounded compiler fan-out.
    """

    def __init__(self, max_workers: int | None = None) -> None:
        eff_workers = _bg_compile_workers() if max_workers is None else max(1, min(3, int(max_workers)))
        self.max_workers = eff_workers
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=eff_workers, thread_name_prefix='tc2_bg_compile')
        self._lock = threading.Lock()
        self._queued: set[tuple] = set()
        self._pending: list[concurrent.futures.Future] = []
        self._task_keys: dict[int, tuple] = {}
        self._closed = False
        _log_compile('bg_pool', max_workers=eff_workers)

    def submit_once(self, task_key: tuple, fn) -> None:
        ctx = contextvars.copy_context()
        from bindcraft.af import accel
        fast_override = accel._FAST_KERNELS_CTX.get()
        def _wrapped() -> None:
            t0 = time.perf_counter()
            ready = None
            tname = threading.current_thread().name
            _log_compile('bg_start', task=task_key[0], thread=tname, key=task_key)
            try:
                def _run():
                    if fast_override is not None:
                        with accel.fast_kernels_context(fast_override):
                            return fn()
                    return fn()
                ready = ctx.run(_run)
            except Exception as compile_failure:
                print(f'background compile ({task_key[0]}) skipped, leaving it to execution ({compile_failure})', flush=True)
            finally:
                _log_compile('bg_done', task=task_key[0], thread=tname, elapsed=f'{time.perf_counter() - t0:.3f}s', ready=ready)
                # Deduplicate in-flight tasks only; the models own compile-cache residency.
                with self._lock:
                    self._queued.discard(task_key)
        with self._lock:
            if self._closed or task_key in self._queued:
                return
            self._queued.add(task_key)
            try:
                fut = self._executor.submit(_wrapped)
            except RuntimeError:
                self._queued.discard(task_key)
                return
            alive: list[concurrent.futures.Future] = []
            for f in self._pending:
                if not f.done():
                    alive.append(f)
                else:
                    self._task_keys.pop(id(f), None)
            alive.append(fut)
            self._pending = alive
            self._task_keys[id(fut)] = task_key
        _log_compile('bg_submit', task=task_key[0], max_workers=self.max_workers, key=task_key)

    def wait_idle(self) -> None:
        """Wait for all in-flight background tasks (including any queued while waiting)."""
        t0 = time.perf_counter()
        waited = False
        while True:
            with self._lock:
                pending: list[concurrent.futures.Future] = []
                names: list[str] = []
                for f in self._pending:
                    if not f.done():
                        pending.append(f)
                        tk = self._task_keys.get(id(f))
                        names.append(str(tk[0]) if tk else 'unknown')
                    else:
                        self._task_keys.pop(id(f), None)
                self._pending = pending
            if not pending:
                if waited:
                    _log_compile('wait_idle_done', elapsed=f'{time.perf_counter() - t0:.3f}s')
                return
            if not waited:
                _log_compile('wait_idle_start', pending=len(pending), tasks=names)
                waited = True
            for fut in pending:
                try:
                    fut.result()
                except Exception:
                    pass

    def close(self, wait: bool=True) -> None:
        with self._lock:
            self._closed = True
        self._executor.shutdown(wait=wait, cancel_futures=True)


def _trajectory_binder_chain_specs(design_settings, trajectory_random_key: jax.Array, drawn_binder_length: int, *, binder_chains: dict[str, Protein] | None=None) -> tuple[tuple[int, ...], tuple[bool, ...]]:
    """Return (chain_lengths, chain_has_design_flags) matching initialize_design_trajectory."""
    if getattr(design_settings.binder, 'scaffold', None):
        if binder_chains is None:
            binder_init_key, _ = jax.random.split(jax.random.split(trajectory_random_key)[0])
            binder_chains = _protein_preparation.prepare_binder_chains(design_settings, binder_init_key)
        lens = tuple(len(p) for p in binder_chains.values())
        designed = tuple(bool(has_residue_flag(p.flags, ResidueFlags.DESIGN).any()) for p in binder_chains.values())
        return lens, designed
    copies = max(1, int(getattr(design_settings.binder, 'copies', 1)))
    base_len, rem = divmod(int(drawn_binder_length), copies)
    lens = tuple(base_len + (1 if idx < rem else 0) for idx in range(copies))
    return lens, (True,) * len(lens)


def _trajectory_binder_chain_lengths(design_settings, trajectory_random_key: jax.Array, drawn_binder_length: int) -> tuple[int, ...]:
    """Return per-chain binder residue lengths matching initialize_design_trajectory / trajectory_length_bucket."""
    return _trajectory_binder_chain_specs(design_settings, trajectory_random_key, drawn_binder_length)[0]


def _make_bg_scheduler(
    *,
    bg_compiler: _CampaignBackgroundCompiler,
    alphafold_model,
    validation_model,
    validation_models: tuple[str, ...],
    design_settings,
    key: jax.Array,
    trajectory_random_key: jax.Array,
    trajectory_seed: int,
    trajectory_targets: dict,
    drawn_binder_length: int,
    trajectory_length: int,
    next_length_bucket: object | None,
    next_trajectory_number: int,
    design_reps: tuple[str, ...],
    design_cfg: tuple,
    val_cfg: tuple | None,
    compiled_length_buckets: set,
    compiled_buckets_lock: threading.Lock,
    binder_chain_lengths: tuple[int, ...] | None = None,
    binder_chain_designed: tuple[bool, ...] | None = None,
    mpnn_model=None,
    include_next_bucket: bool = True,
    submitted_skip_keys: set | None = None,
):
    """Build a snapshot-bound background compile scheduler with zero loop-variable capture."""
    bucket_size = getattr(alphafold_model, 'length_bucket_size', 32)
    target_pad_len = getattr(alphafold_model, 'target_pad_length', 0)
    copies = max(1, int(getattr(design_settings.binder, 'copies', 1)))
    if binder_chain_lengths is not None:
        eff_binder_lens = tuple(int(cl) for cl in binder_chain_lengths)
        eff_binder_designed = (
            tuple(bool(flag) for flag in binder_chain_designed)
            if binder_chain_designed is not None and len(binder_chain_designed) == len(eff_binder_lens)
            else None
        )
    else:
        base_len, rem = divmod(int(drawn_binder_length), copies)
        eff_binder_lens = tuple(base_len + (1 if idx < rem else 0) for idx in range(copies))
        eff_binder_designed = None
    # Exact padded predict complex length key owned by AlphaFoldDesignModel!
    predict_complex_lens = tuple(
        AlphaFoldDesignModel.predicted_length_for_chains(
            eff_binder_lens, len(p), bucket_size=bucket_size, target_pad_length=target_pad_len, binder_chain_designed=eff_binder_designed
        )
        for _, p in sorted(trajectory_targets.items())
    )
    needs_unbound_val = (
        validates_unbound_binder(design_settings.filters)
        or any(BINDER_ALONE in group for group in design_settings.binder_shapes)
    )
    has_val_crop_flank = crops_a_disordered_target(design_settings) and bool(resolve_validation_crop_flank(design_settings.settings))
    val_crop_flank = int(resolve_validation_crop_flank(design_settings.settings) or 0) if has_val_crop_flank else 0
    cropped_state_names = {
        getattr(st, 'name', None)
        for st in getattr(design_settings, 'prepared_states', ())
        if getattr(st, 'crop_length_bounds', None) is not None and getattr(st, 'name', None) is not None
    }
    val_bucket = getattr(validation_model, 'length_bucket_size', bucket_size) if validation_model is not None else bucket_size
    val_tpad = getattr(validation_model, 'target_pad_length', target_pad_len) if validation_model is not None else target_pad_len
    unbound_val_len = AlphaFoldDesignModel.predicted_length_for_chains(
        eff_binder_lens, 0, bucket_size=val_bucket, target_pad_length=val_tpad, binder_chain_designed=eff_binder_designed
    )
    # Add validation crop flanks BEFORE bucket rounding ONLY on cropped targets (matching validation_target_states).
    val_complex_lens = tuple(
        AlphaFoldDesignModel.predicted_length_for_chains(
            eff_binder_lens,
            len(p) + (2 * val_crop_flank if (not cropped_state_names or t_name in cropped_state_names) else 0),
            bucket_size=val_bucket,
            target_pad_length=val_tpad,
            binder_chain_designed=eff_binder_designed,
        )
        for t_name, p in sorted(trajectory_targets.items())
    )
    val_predict_lens = val_complex_lens + ((unbound_val_len,) if needs_unbound_val else ())
    force_bg = _bg_compile_forced()

    design_max_res = max(predict_complex_lens, default=unbound_val_len)
    val_max_res = max(val_predict_lens, default=design_max_res)
    future_max_res = max(design_max_res, _bucket_key_max_residues(next_length_bucket)) if next_length_bucket is not None else design_max_res

    def _schedule() -> None:
        # Expected runtime dtypes matching AF2 prediction + ProteinMPNN outputs.
        mpnn_atoms_dt = expected_predicted_atoms_dtype()
        mpnn_seq_out_dt = expected_mpnn_sequence_dtype()
        bound_val_atoms_dt, bound_val_seq_dt = expected_validation_dtypes(trajectory_targets, unbound=False)
        unbound_val_atoms_dt, unbound_val_seq_dt = expected_validation_dtypes(unbound=True)
        # Design predict consumes initial trajectory states (target template + binder logits, fp16).
        design_pred_atoms_dt = jnp.result_type(*(p.atoms.dtype for p in trajectory_targets.values())) if trajectory_targets else jnp.float16
        design_pred_seq_dt = jnp.result_type(*(p.sequence.dtype for p in trajectory_targets.values())) if trajectory_targets else jnp.float16

        # Priority 1: design model's forward predict (used by mutate at end of current trajectory).
        # Skip only when already loaded in-process RAM with matching shape AND dtypes; if only on
        # persistent disk cache, preload in the background during T1's gradient steps so mutate
        # never stalls foreground tracing/deserialization.
        if _background_compile_allowed(design_max_res):
            for d_rep in design_reps:
                d_fam = alphafold_model.model_families[d_rep]
                d_skip_key = ('design_predict', predict_complex_lens, d_fam, design_cfg, str(design_pred_atoms_dt), str(design_pred_seq_dt))
                if hasattr(alphafold_model, 'has_matching_prediction_exec'):
                    design_ready = all(
                        _has_matching_prediction_exec(
                            alphafold_model, d_rep, clen, design_cfg,
                            atoms_dtype=design_pred_atoms_dt, sequence_dtype=design_pred_seq_dt,
                        )
                        for clen in predict_complex_lens
                    )
                else:
                    design_ready = (
                        design_cfg is not None
                        and hasattr(alphafold_model, 'has_in_memory_prediction_shape')
                        and all(
                            alphafold_model.has_in_memory_prediction_shape(
                                d_rep, clen, num_recycle=design_cfg[0], target_flexibility=design_cfg[1], large_complex_initialization=design_cfg[2]
                            )
                            for clen in predict_complex_lens
                        )
                    )
                if not force_bg and design_ready:
                    continue
                if submitted_skip_keys is not None and d_skip_key in submitted_skip_keys:
                    continue
                def _compile_design_predict(rep_name=d_rep) -> bool:
                    p_states, _mcb, _ls = initialize_design_trajectory(design_settings, jax.random.split(trajectory_random_key)[0], trajectory_targets)
                    alphafold_model.predict(p_states, model=rep_name, compile_only=True, compile_blocking=False)
                    return bool(getattr(getattr(alphafold_model, '_tls', None), 'predict_compile_ready', True))
                if submitted_skip_keys is not None:
                    submitted_skip_keys.add(d_skip_key)
                bg_compiler.submit_once(d_skip_key, _compile_design_predict)

        # Priority 2a: ProteinMPNN sequence redesign (used immediately after mutate, before validation).
        if mpnn_model is not None and hasattr(mpnn_model, 'compile_candidates'):
            seq_candidates = int(design_settings.settings.get('sequence_candidates', DEFAULT_SETTINGS['sequence_candidates']))
            if seq_candidates > 0:
                detarget_states = {
                    getattr(st, 'name', None)
                    for st in getattr(design_settings, 'prepared_states', ())
                    if getattr(st, 'objective', None) == 'detarget' and getattr(st, 'name', None) is not None
                }
                positive_targets = tuple(
                    (t_name, p)
                    for t_name, p in sorted(trajectory_targets.items())
                    if t_name != BINDER_ALONE and t_name not in detarget_states
                )
                if positive_targets:
                    mpnn_tied = bool(len(positive_targets) > 1 and design_settings.settings.get('multitarget_tied_redesign', True))
                    mpnn_bucket = int(getattr(mpnn_model, 'length_bucket_size', bucket_size))
                    mpnn_tpad = int(getattr(mpnn_model, 'target_pad_length', target_pad_len))
                    mpnn_state_shapes, mpnn_max_res = ProteinMPNNSequenceModel.plan_candidate_shapes(
                        eff_binder_lens,
                        tuple((t_name, len(p)) for t_name, p in positive_targets),
                        bucket_size=mpnn_bucket,
                        target_pad_length=mpnn_tpad,
                        tied=mpnn_tied,
                        binder_chain_designed=eff_binder_designed,
                    )
                    if _background_compile_allowed(mpnn_max_res):
                        eff_mpnn_atoms_dt = jnp.float32 if mpnn_tied else mpnn_atoms_dt
                        mpnn_tied_lengths = eff_binder_lens if (mpnn_tied or getattr(mpnn_model, 'multi_chain_binders', ())) else ()
                        mpnn_skip_key = (
                            'mpnn_predict',
                            id(mpnn_model),
                            mpnn_state_shapes,
                            seq_candidates,
                            mpnn_tied,
                            mpnn_bucket,
                            mpnn_tpad,
                            str(eff_mpnn_atoms_dt),
                            str(mpnn_seq_out_dt),
                            mpnn_tied_lengths,
                        )
                        mpnn_skip = submitted_skip_keys is not None and mpnn_skip_key in submitted_skip_keys
                        if not mpnn_skip:
                            def _compile_mpnn(
                                _detargets=detarget_states,
                                _seq_candidates=seq_candidates,
                                _tied=mpnn_tied,
                            ) -> bool:
                                p_states, _mcb, _ls = initialize_design_trajectory(
                                    design_settings,
                                    jax.random.split(trajectory_random_key)[0],
                                    trajectory_targets,
                                )
                                decode_states = {
                                    n: c for n, c in p_states.items()
                                    if n != BINDER_ALONE and n not in _detargets
                                }
                                if not decode_states:
                                    return True
                                if _tied and hasattr(mpnn_model, 'compile_tied_candidates'):
                                    return bool(mpnn_model.compile_tied_candidates(
                                        decode_states,
                                        candidate_count=_seq_candidates,
                                        compile_blocking=False,
                                    ))
                                rotation = tuple(decode_states)
                                assigned = [rotation[i % len(rotation)] for i in range(_seq_candidates)]
                                ready = True
                                for state_name in rotation:
                                    cnt = assigned.count(state_name)
                                    if cnt > 0 and not mpnn_model.compile_candidates(
                                        {state_name: decode_states[state_name]},
                                        candidate_count=cnt,
                                        compile_blocking=False,
                                    ):
                                        ready = False
                                return ready
                            if submitted_skip_keys is not None:
                                submitted_skip_keys.add(mpnn_skip_key)
                            bg_compiler.submit_once(mpnn_skip_key, _compile_mpnn)

        # Priority 2b: held-out validation model (batched unbound first, then serial complex + unbound fallback).
        if validation_model is not None and validation_models and _background_compile_allowed(val_max_res):
            from bindcraft import _cuda_batched_val

            val_reps = _representative_models_by_family(validation_model, validation_models)
            val_batch_cap = _validation_effective_batch_cap(design_settings, validation_model)
            val_batch_lens_and_widths = tuple(
                dict.fromkeys(
                    (vlen, bs)
                    for vlen in val_predict_lens
                    if (bs := _validation_state_batch_width(val_batch_cap, vlen)) >= 2
                )
            )
            for val_rep in val_reps:
                val_fam = validation_model.model_families[val_rep]
                v_skip_key = (
                    'val_predict',
                    val_predict_lens,
                    val_fam,
                    val_cfg,
                    val_batch_lens_and_widths,
                    str(bound_val_atoms_dt),
                    str(bound_val_seq_dt),
                    str(unbound_val_atoms_dt),
                    str(unbound_val_seq_dt),
                )
                if hasattr(validation_model, 'has_matching_prediction_exec'):
                    bound_ready = all(
                        _has_matching_prediction_exec(
                            validation_model, val_rep, vlen, val_cfg,
                            atoms_dtype=bound_val_atoms_dt, sequence_dtype=bound_val_seq_dt,
                        )
                        for vlen in val_complex_lens
                    )
                    unbound_ready = (not needs_unbound_val) or _has_matching_prediction_exec(
                        validation_model, val_rep, unbound_val_len, val_cfg,
                        atoms_dtype=unbound_val_atoms_dt, sequence_dtype=unbound_val_seq_dt,
                    )
                    serial_ready = bound_ready and unbound_ready
                else:
                    serial_ready = (
                        val_cfg is not None
                        and hasattr(validation_model, 'has_in_memory_prediction_shape')
                        and all(
                            validation_model.has_in_memory_prediction_shape(
                                val_rep, vlen, num_recycle=val_cfg[0], target_flexibility=val_cfg[1], large_complex_initialization=val_cfg[2]
                            )
                            for vlen in val_predict_lens
                        )
                    )
                batched_ready = (
                    not val_batch_lens_and_widths
                    or (
                        val_cfg is not None
                        and _cuda_batched_val.has_in_memory_batched_prediction_length(
                            validation_model,
                            val_rep,
                            val_batch_lens_and_widths,
                            num_recycle=val_cfg[0],
                            target_flexibility=val_cfg[1],
                            large_complex_initialization=val_cfg[2],
                        )
                    )
                )
                if submitted_skip_keys is not None and v_skip_key in submitted_skip_keys:
                    continue
                if not force_bg and not has_val_crop_flank and val_cfg is not None and serial_ready and batched_ready:
                    continue
                def _compile_val(rep_name=val_rep) -> bool:
                    v_t0 = time.perf_counter()
                    v_states = _validation_warmup_states(design_settings, trajectory_random_key, trajectory_seed, targets=trajectory_targets)
                    for s_name, s_comp in v_states.items():
                        sample_p = next(iter(s_comp.values()), None)
                        if sample_p is not None:
                            _log_compile('val_warmup', model=rep_name, state=s_name, atoms_dtype=sample_p.atoms.dtype, sequence_dtype=sample_p.sequence.dtype)
                    ready = _compile_validation_states(validation_model, v_states, rep_name, design_settings, compile_blocking=False)
                    _log_compile('val_warmup_result', model=rep_name, ready=ready, elapsed=f'{time.perf_counter() - v_t0:.3f}s')
                    return ready
                if submitted_skip_keys is not None:
                    submitted_skip_keys.add(v_skip_key)
                bg_compiler.submit_once(v_skip_key, _compile_val)

        # Priority 3: next trajectory's length bucket lookahead (gated by max of current & future padded bucket size)
        if include_next_bucket and next_length_bucket is not None and _background_compile_allowed(future_max_res, include_next_bucket=True):
            with compiled_buckets_lock:
                already = next_length_bucket in compiled_length_buckets
            if not already:
                def _compile_next() -> bool:
                    n_states, _mcb, n_losses = initialize_design_trajectory(design_settings, jax.random.split(jax.random.fold_in(key, next_trajectory_number))[0])
                    grad_slices = _single_state_gradient_slices(n_states, n_losses)
                    grad_ready = True
                    for d_rep in design_reps:
                        for active_states, active_losses in grad_slices:
                            alphafold_model.sequence_gradients(active_states, active_losses, model=d_rep, compile_only=True, compile_blocking=False)
                            if not getattr(getattr(alphafold_model, '_tls', None), 'grad_compile_ready', True):
                                grad_ready = False
                    pred_ready = True
                    for d_rep in design_reps:
                        alphafold_model.predict(n_states, model=d_rep, compile_only=True, compile_blocking=False)
                        if not getattr(getattr(alphafold_model, '_tls', None), 'predict_compile_ready', True):
                            pred_ready = False
                    all_ready = grad_ready and pred_ready
                    if all_ready:
                        with compiled_buckets_lock:
                            compiled_length_buckets.add(next_length_bucket)
                    return all_ready
                bg_compiler.submit_once(('next_bucket', next_length_bucket, design_cfg), _compile_next)

    return _schedule

def _prefetch_campaign_mol1_msas(project_folder: str, settings: dict) -> None:
    """Fetch and cache target-only ColabFold MSAs once at campaign start before spawning workers."""
    from bindcraft._mol1 import resolve_mol1_config
    from bindcraft._mol1_inputs import (
        DEFAULT_MSA_INLINE_TIMEOUT_SECONDS,
        campaign_target_entries,
        fetch_colabfold_target_msas,
        is_fasta_path,
        read_structure_chains,
        resolve_existing_structure_path,
        resolve_mol1_msa_server,
        selected_chain_names,
    )
    cfg = resolve_mol1_config(settings)
    if not cfg.use_msa:
        return
    unique_seqs: list[str] = []
    for entry in campaign_target_entries(settings):
        if entry.get('objective') == 'detarget' and not cfg.score_detargets:
            continue
        raw_tpath = entry.get('target_path') or ''
        if not raw_tpath or is_fasta_path(raw_tpath):
            continue
        resolved = resolve_existing_structure_path(raw_tpath, project_folder)
        if not resolved:
            continue
        try:
            chains_map = read_structure_chains(resolved)
        except Exception:
            continue
        avail = list(chains_map.keys())
        sel = selected_chain_names(entry.get('chains', ''), avail) or avail
        for ch in sel:
            if ch in chains_map and chains_map[ch].sequence not in unique_seqs:
                unique_seqs.append(chains_map[ch].sequence)
    if not unique_seqs:
        return
    msa_dir = (
        os.path.join(project_folder, 'mol1_msas')
        if parameter_sweep_arms(settings)
        else os.path.join(stage_folder(project_folder, RANK_STAGE), 'mol1', 'msas')
    )
    fetch_colabfold_target_msas(
        unique_seqs,
        msa_dir,
        server_url=resolve_mol1_msa_server(cfg.msa_server, settings),
        timeout_seconds=DEFAULT_MSA_INLINE_TIMEOUT_SECONDS,
        quiet=False,
    )


def _background_cpu_postprocess_workers() -> int:
    from bindcraft.MPNN_stage import _candidate_postprocess_workers
    return _candidate_postprocess_workers()


def _background_cpu_device():
    try:
        devices = jax.devices('cpu')
        return devices[0] if devices else None
    except Exception:
        return None


def _snapshot_to_numpy(value):
    """Copy JAX/array leaves inside Protein/StructurePrediction trees to host NumPy arrays."""
    if isinstance(value, Protein):
        return value.replace(
            sequence=np.asarray(jax.device_get(value.sequence)),
            atoms=np.asarray(jax.device_get(value.atoms)),
            atom_mask=np.asarray(jax.device_get(value.atom_mask)),
            flags=np.asarray(jax.device_get(value.flags)),
            residue_index=np.asarray(jax.device_get(value.residue_index)),
        )
    if isinstance(value, StructurePrediction):
        metrics = {
            k: np.asarray(jax.device_get(v)) if hasattr(v, 'shape') and hasattr(v, 'dtype') else v
            for k, v in value.metrics.items()
            if k != 'distogram'
        }
        return StructurePrediction(protein_complex=_snapshot_to_numpy(value.protein_complex), metrics=metrics)
    if isinstance(value, dict):
        return {k: _snapshot_to_numpy(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(_snapshot_to_numpy(v) for v in value)
    if isinstance(value, list):
        return [_snapshot_to_numpy(v) for v in value]
    if hasattr(value, 'shape') and hasattr(value, 'dtype'):
        return np.asarray(jax.device_get(value))
    return value


class _BackgroundCpuPostProcessor:
    """Bounded CPU thread pool that overlaps filters, CIF writes, and archiving with Metal GPU steps.

    Ordered tasks commit strictly in FIFO submission order, while compute tasks run concurrently
    up to `max_workers`. Exceptions are captured and re-raised on the main thread during drain/close.
    """

    def __init__(self, max_workers: int, cpu_device=None) -> None:
        self.max_workers = max(1, int(max_workers))
        self.cpu_device = _background_cpu_device() if cpu_device is None else cpu_device
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.max_workers,
            thread_name_prefix='tc2_cpu_post',
        )
        self._lock = threading.Lock()
        self._pending: deque[concurrent.futures.Future] = deque()
        self._ordered_tail: concurrent.futures.Future | None = None
        self._closed = False

    def _run_in_context(self, ctx: contextvars.Context, fast_override, fn, args, kwargs):
        from bindcraft.af import accel
        def _invoke():
            if self.cpu_device is not None:
                with jax.default_device(self.cpu_device):
                    if fast_override is not None:
                        with accel.fast_kernels_context(fast_override):
                            return fn(*args, **kwargs)
                    return fn(*args, **kwargs)
            if fast_override is not None:
                with accel.fast_kernels_context(fast_override):
                    return fn(*args, **kwargs)
            return fn(*args, **kwargs)
        return ctx.run(_invoke)

    def _drain_completed_prefix(self) -> None:
        while True:
            with self._lock:
                if not self._pending or not self._pending[0].done():
                    return
                fut = self._pending.popleft()
            fut.result()

    def _wait_for_capacity(self) -> None:
        self._drain_completed_prefix()
        while True:
            with self._lock:
                if len(self._pending) < self.max_workers:
                    return
                oldest = self._pending.popleft()
            oldest.result()

    def submit_compute(self, fn, *args, **kwargs) -> concurrent.futures.Future:
        """Submit CPU-only analysis (e.g. filters/CIF snapshot) without stalling prior ordered commits."""
        self._wait_for_capacity()
        ctx = contextvars.copy_context()
        from bindcraft.af import accel
        fast_override = accel._FAST_KERNELS_CTX.get()
        with self._lock:
            if self._closed:
                raise RuntimeError('background CPU post-processor is closed')
            fut = self._executor.submit(self._run_in_context, ctx, fast_override, fn, args, kwargs)
            self._pending.append(fut)
            return fut

    def submit_ordered(self, fn, *args, **kwargs) -> concurrent.futures.Future:
        """Submit a task whose execution and commit preserve strict FIFO submission order."""
        self._wait_for_capacity()
        ctx = contextvars.copy_context()
        from bindcraft.af import accel
        fast_override = accel._FAST_KERNELS_CTX.get()
        with self._lock:
            if self._closed:
                raise RuntimeError('background CPU post-processor is closed')
            prev = self._ordered_tail

            def _chained():
                if prev is not None:
                    try:
                        prev.result()
                    except Exception:
                        pass
                return self._run_in_context(ctx, fast_override, fn, args, kwargs)

            fut = self._executor.submit(_chained)
            self._ordered_tail = fut
            self._pending.append(fut)
            return fut

    def wait_all(self) -> None:
        first_error: BaseException | None = None
        while True:
            with self._lock:
                if not self._pending:
                    self._ordered_tail = None
                    break
                fut = self._pending.popleft()
            try:
                fut.result()
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    def close(self, wait: bool=True) -> None:
        with self._lock:
            self._closed = True
        first_error: BaseException | None = None
        if wait:
            try:
                self.wait_all()
            except BaseException as exc:
                first_error = exc
        self._executor.shutdown(wait=wait, cancel_futures=not wait)
        if first_error is not None:
            raise first_error


def _is_gpu_shared() -> bool:
    if os.environ.get('BINDCRAFT_GPU_SHARED') == '1':
        return True
    raw_metal_workers = os.environ.get('TC2_METAL_WORKER_COUNT', '').strip()
    try:
        return bool(raw_metal_workers) and int(raw_metal_workers) > 1
    except ValueError:
        return False


def _flush_active_backend_cache() -> None:
    gc.collect()
    if _apple.is_metal_backend():
        _apple.maybe_clear_metal_cache(force=True)
    else:
        from bindcraft import _accel_cuda
        if _accel_cuda.is_cuda_backend():
            _accel_cuda.trim_cuda_async_mempool()


def _drain_mol1_catchup_queue(project_folder: str, settings: dict, catchup_queue, bg_compiler=None, *, force: bool=False) -> None:
    if catchup_queue is None or not catchup_queue or not settings.get('mol1'):
        return
    if bg_compiler is not None:
        bg_compiler.wait_idle()
    is_metal = _apple.is_metal_backend()
    gpu_shared = _is_gpu_shared()
    from bindcraft._mol1 import inline_mol1_memory_cap_gb, live_cuda_free_gib, live_metal_headroom_gib
    from bindcraft._mol1_inputs import DEFAULT_MSA_INLINE_TIMEOUT_SECONDS
    from bindcraft._gpu_env import visible_cuda_device_tokens
    from bindcraft.mol1_rank import score_campaign_mol1

    def _run_batch(batch: list[str]) -> list[str]:
        free_gib = live_metal_headroom_gib() if is_metal else live_cuda_free_gib()
        mem_cap = inline_mol1_memory_cap_gb(free_gib, is_metal=is_metal)
        cvd_tokens = visible_cuda_device_tokens()
        gpu_devices = [cvd_tokens[0]] if (cvd_tokens and not is_metal) else [None]
        print(f'mol1 catch-up: validating {len(batch)} queued design(s)', flush=True)
        _out, rows, _counts = score_campaign_mol1(
            project_folder,
            table='accepted',
            only_designs=set(batch),
            settings_override=settings,
            msa_timeout_seconds=DEFAULT_MSA_INLINE_TIMEOUT_SECONDS,
            gpu_devices=gpu_devices,
            memory_gb=mem_cap,
            quiet=False,
        )
        still_deferred = [
            str(r.get('design') or '')
            for r in rows
            if str(r.get('design') or '') in batch and str(r.get('Mol1_Status') or '').strip().lower() in ('', 'deferred')
        ]
        return still_deferred

    catchup_queue.drain_ready(
        settings=settings,
        flush_cache_fn=_flush_active_backend_cache,
        headroom_fn=live_metal_headroom_gib if is_metal else live_cuda_free_gib,
        run_batch_fn=_run_batch,
        gpu_shared=gpu_shared,
        is_metal=is_metal,
        force=force,
    )


def _score_newly_accepted_mol1(project_folder: str, accepted_names: list[str], settings: dict, bg_compiler=None, catchup_queue=None) -> None:
    """Run optional inline Mol-1 validation on newly committed accepted designs without blocking BC2 acceptance."""
    if not accepted_names or not settings.get('mol1'):
        return
    from bindcraft import _accel_tpu, _tpu
    from bindcraft._mol1 import inline_mol1_memory_cap_gb, live_cuda_free_gib, live_metal_headroom_gib, resolve_mol1_inline_mode, should_run_inline_mol1
    from bindcraft._mol1_inputs import DEFAULT_MSA_INLINE_TIMEOUT_SECONDS
    is_tpu = bool(_accel_tpu.is_tpu_backend() or os.environ.get('BINDCRAFT_TPU_PARENT_CHIPS', '').strip() or _tpu.tpu_requested())
    if is_tpu:
        _allow_tpu, reason = should_run_inline_mol1(settings, is_tpu=True)
        print(f'mol1 inline deferred for {len(accepted_names)} accepted design(s) ({reason})', flush=True)
        update_accepted_design_metrics(project_folder, {d: {'Mol1_Status': 'deferred'} for d in accepted_names})
        if catchup_queue is not None:
            catchup_queue.enqueue(accepted_names)
        return
    inline_mode = resolve_mol1_inline_mode(settings)
    gpu_shared = _is_gpu_shared()
    if inline_mode == 'never' or (inline_mode == 'auto' and gpu_shared):
        reason = 'deferred by mol1_inline=never' if inline_mode == 'never' else 'GPU shared across multiple design workers'
        print(f'mol1 inline deferred for {len(accepted_names)} accepted design(s) ({reason})', flush=True)
        update_accepted_design_metrics(project_folder, {d: {'Mol1_Status': 'deferred'} for d in accepted_names})
        return
    if bg_compiler is not None:
        bg_compiler.wait_idle()
    is_metal = _apple.is_metal_backend()
    if is_metal:
        _apple.maybe_clear_metal_cache(force=True)
    else:
        from bindcraft import _accel_cuda
        if _accel_cuda.is_cuda_backend():
            _accel_cuda.trim_cuda_async_mempool()
    free_gib = live_metal_headroom_gib() if is_metal else live_cuda_free_gib()
    allow_inline, reason = should_run_inline_mol1(
        settings,
        gpu_shared=gpu_shared,
        is_metal=is_metal,
        free_cuda_gib=None if is_metal else free_gib,
        free_metal_gib=free_gib if is_metal else None,
    )
    if not allow_inline:
        print(f'mol1 inline deferred for {len(accepted_names)} accepted design(s) ({reason})', flush=True)
        update_accepted_design_metrics(project_folder, {d: {'Mol1_Status': 'deferred'} for d in accepted_names})
        if catchup_queue is not None:
            catchup_queue.enqueue(accepted_names)
        return
    mem_cap = inline_mol1_memory_cap_gb(free_gib, is_metal=is_metal)
    from bindcraft._gpu_env import visible_cuda_device_tokens
    from bindcraft.mol1_rank import score_campaign_mol1
    cvd_tokens = visible_cuda_device_tokens()
    gpu_devices = [cvd_tokens[0]] if (cvd_tokens and not is_metal) else [None]
    try:
        score_campaign_mol1(
            project_folder,
            table='accepted',
            only_designs=set(accepted_names),
            settings_override=settings,
            msa_timeout_seconds=DEFAULT_MSA_INLINE_TIMEOUT_SECONDS,
            gpu_devices=gpu_devices,
            memory_gb=mem_cap,
            quiet=False,
        )
    except Exception as exc:
        print(f'mol1 inline validation deferred ({exc}); accepted designs preserved in 3_Ranked/ for catch-up', flush=True)
        update_accepted_design_metrics(project_folder, {d: {'Mol1_Status': 'deferred'} for d in accepted_names})
        if catchup_queue is not None:
            catchup_queue.enqueue(accepted_names)


def _finalize_campaign_mol1(project_folder: str, settings: dict, *, workers_exited: bool) -> None:
    """Catch up any deferred Mol-1 designs at campaign close, refresh summary.csv, and print a coverage summary."""
    if not settings.get('mol1'):
        return
    from bindcraft import _tpu
    from bindcraft.mol1_rank import _count_row_statuses, score_campaign_mol1
    parent_tpu_chips = [tok.strip() for tok in os.environ.get('BINDCRAFT_TPU_PARENT_CHIPS', '').split(',') if tok.strip()]
    is_tpu = bool(parent_tpu_chips or _tpu.tpu_requested())
    if not workers_exited:
        try:
            jax.clear_caches()
        except Exception:
            pass
        gc.collect()
        if is_tpu:
            pass
        elif _apple.is_metal_backend():
            _apple.maybe_clear_metal_cache(force=True)
        else:
            from bindcraft import _accel_cuda
            if _accel_cuda.is_cuda_backend():
                _accel_cuda.trim_cuda_async_mempool()
    if is_tpu:
        chips = parent_tpu_chips or _tpu.visible_tpu_chips()
        if parent_tpu_chips and os.environ.get('BINDCRAFT_TPU_PARENT_RESOLVED', '').strip() == '1':
            allowed_gpus: list[str | None] = list(parent_tpu_chips)
        else:
            selector = os.environ.get('BINDCRAFT_TPU_IDS', os.environ.get('BINDCRAFT_GPU_IDS', settings.get('gpu_ids')))
            try:
                selected, _missing = _tpu.resolve_tpu_chip_selection(chips, selector) if chips else ([], [])
                allowed_gpus = list(selected) if selected else (list(chips) or [None])
            except ValueError:
                allowed_gpus = list(chips) or [None]
    elif _apple.is_metal_backend():
        allowed_gpus = [None]
    else:
        try:
            selected = selected_design_gpus(os.environ.get('BINDCRAFT_GPU_IDS', settings.get('gpu_ids')))
            allowed_gpus = list(selected) if selected else [None]
        except ValueError:
            allowed_gpus = [None]
    from bindcraft._mol1_inputs import load_campaign_settings
    arm_overrides = dict(parameter_sweep_arms(settings))
    for folder in campaign_folders(project_folder):
        rows = read_metric_rows(accepted_table(folder))
        if not rows:
            continue
        arm_settings = {**settings, **arm_overrides.get(os.path.basename(folder), {})}
        # Persisted campaign metadata takes precedence over catch-up launch settings so resumed runs preserve scientific provenance.
        persisted = load_campaign_settings(folder)
        effective_arm_settings = {**arm_settings, **persisted} if persisted else arm_settings
        deferred = [r for r in rows if str(r.get('Mol1_Status') or '').strip().lower() in ('', 'deferred')]
        if deferred:
            print(f'mol1 catch-up: validating {len(deferred)} deferred design(s) in {folder}', flush=True)
            try:
                _out, rows, _scored = score_campaign_mol1(
                    folder,
                    table='accepted',
                    only_deferred=True,
                    settings_override=effective_arm_settings,
                    gpu_devices=allowed_gpus,
                    quiet=False,
                )
                write_campaign_summary(folder)
                counts = _count_row_statuses(rows)
            except Exception as exc:
                print(f'mol1 catch-up skipped ({exc})', flush=True)
                counts = _count_row_statuses(rows)
                counts['deferred'] = max(counts.get('deferred', 0), len(deferred))
        else:
            counts = _count_row_statuses(rows)
        unv = f" unverified_pose={counts['unverified_pose']}" if counts.get('unverified_pose') else ''
        print(
            f"mol1 campaign summary ({folder}): {len(rows)} accepted | "
            f"ok={counts.get('ok', 0)}{unv} pose_mismatch={counts.get('pose_mismatch', 0)} "
            f"clash={counts.get('clash', 0)} deferred={counts.get('deferred', 0)} failed={counts.get('failed', 0)}",
            flush=True,
        )
        if len(rows) > 0 and counts.get('ok', 0) == 0 and counts.get('deferred', 0) == 0:
            print(
                f"Warning: 0/{len(rows)} accepted design(s) in {folder} passed the Mol-1 Tier-0 pose/clash gate (ok=0).",
                flush=True,
            )
        if counts.get('deferred', 0) > 0:
            print(f'complete deferred Mol-1 validation with:\n  turbocraft2 mol1-rank {folder}', flush=True)


def write_trajectory_design(design_settings, protein_states, predictions, trajectory_directory: str, receptor_chains: dict) -> None:
    """The fold the hallucination stage ended on, before ProteinMPNN redraws its sequence and before the monomer checks.

    save_design_frames keeps every sequence update, which is thousands of files nobody reads; this keeps
    the one structure the gradient actually built, so what redesign made of the binder can be read
    against what was handed to it. A multitarget trajectory writes the pose it reached on each target,
    and an induced-fit or fold-switching one writes the unbound fold beside them, since the pair is the
    switch."""
    primary_target = next((name for name in target_state_names(design_settings) if name in predictions), primary_target_state(protein_states))
    primary_complex = predictions[primary_target].protein_complex
    framed_states = states_holding_the_frame({name: state_complex for name, state_complex in protein_states.items() if name != BINDER_ALONE}, frame_holding_target(design_settings), design_settings.target_chain_prefix)
    state_suffixes = accepted_state_suffixes(design_settings.prepared_states, predictions)
    for state, prediction in predictions.items():
        suffix = '_monomer' if state == BINDER_ALONE else state_suffixes.get(state, '')
        #every state but the one holding the target frame is read against the binder it shares
        on_its_own_frame = state == primary_target or state in framed_states
        written_complex = prediction.protein_complex if on_its_own_frame else superposed_on_binder(prediction.protein_complex, primary_complex)
        write_structure(written_complex, trajectory_output_path(trajectory_directory, f'trajectory{suffix}.cif'), plddt=prediction.metrics.get('plddt'),
                        metadata=structure_metadata(campaign_label(design_settings.settings), prediction.metrics, design_settings, state=state, stage='trajectory'),
                        residue_metrics=residue_confidence_tracks(predictions, state), receptor_chains=receptor_chains)

def _claim_metal_batched_slots(
    *,
    first_slot: dict,
    target_batch_size: int,
    campaign_progress: CampaignProgress,
    pending_claims: deque,
    settings: dict,
    project_folder: str,
    autotune: bool,
    alphafold_model,
    key: jax.Array,
    trajectories_dir: str,
    compiled_length_buckets: set,
    compiled_buckets_lock: threading.Lock,
) -> tuple[list[dict], list]:
    """Claim up to ``target_batch_size - 1`` additional compatible trajectories for a T-batched run."""
    from bindcraft import _metal_batched_design as _mbd

    slots = [first_slot]
    batch_items = [first_slot['batch_item']]
    extra_claims: list[int] = []
    try:
        while len(slots) < target_batch_size:
            next_claimed = pending_claims.popleft() if pending_claims else campaign_progress.claim_trajectory()
            if next_claimed is None:
                break
            t_num, t_acc = next_claimed
            extra_claims.append(t_num)
            t_aut = autotuned_settings(campaign_progress, settings, project_folder) if autotune else settings
            t_active_aut = bool(autotuned_stamp(settings, t_aut))
            t_tuned, t_desp, t_rung = desperate_settings_with_rung(t_aut, project_folder)
            if t_tuned != first_slot['tuned_settings'] or t_active_aut != first_slot['active_autotune'] or t_rung != first_slot['desperation_rung']:
                pending_claims.appendleft(next_claimed)
                extra_claims.pop()
                break
            t_ds = first_slot['design_settings']
            t_key = jax.random.fold_in(key, t_num)
            t_drawn, t_targets, t_binder_chains = sampled_trajectory_values_with_binder(t_ds, t_key)
            t_route = resolved_attention_route(t_ds, alphafold_model, t_key)
            t_id, _ = design_hash(t_tuned, {**t_drawn, 'design_models': list(alphafold_model.models), 'attention_backend': t_route}, t_targets)
            t_name = design_name(trajectory_design_label(settings, tuple(state.objective for state in t_ds.prepared_states)), t_drawn['binder_length'], t_id, settings.get('hash_design_names', True), t_num)
            t_dir = os.path.join(trajectories_dir, t_name)
            if not claimed_trajectory_directory(t_dir):
                print(trajectory_already_designed(t_name), flush=True)
                campaign_progress.finish_trajectory(t_num, committed=False)
                extra_claims.pop()
                continue
            campaign_progress.register_claim_design(t_num, t_name)
            b_size = af2_length_bucket(settings)
            t_pad = getattr(alphafold_model, 'target_pad_length', 0)
            b_lens, b_des = _trajectory_binder_chain_specs(t_ds, t_key, int(t_drawn['binder_length']), binder_chains=t_binder_chains)
            t_bucket = _grad_length_bucket_key(
                int(t_drawn['binder_length']),
                t_targets,
                b_size,
                target_pad_length=t_pad,
                binder_copies=max(1, int(getattr(t_ds.binder, 'copies', 1))),
                binder_chain_lengths=b_lens,
                binder_chain_designed=b_des,
            )
            if t_bucket != first_slot['grad_bucket_key']:
                # Park incompatible claim so the next iteration picks it up cleanly.
                pending_claims.appendleft((t_num, t_acc, {
                    'trajectory_number': t_num, 'accepted_design_count': t_acc, 'tuned_settings': t_tuned,
                    'desperation': t_desp, 'desperation_rung': t_rung, 'active_autotune': t_active_aut,
                    'design_settings': t_ds, 'trajectory_random_key': t_key, 'drawn': t_drawn,
                    'trajectory_targets': t_targets, 'binder_chains': t_binder_chains, 'identity': t_id, 'name': t_name,
                    'trajectory_directory': t_dir, 'grad_bucket_key': t_bucket,
                }))
                extra_claims.pop()
                break
            t_states, t_mcb, t_losses = initialize_design_trajectory(t_ds, jax.random.split(t_key)[0], t_targets, binder_chains=t_binder_chains)
            t_keep_frames = bool(t_tuned.get('save_design_frames') or t_tuned.get('save_design_animations') or t_tuned.get('save_loss_plots'))
            from bindcraft.trajectory_output import TrajectoryRecorder
            t_rec = TrajectoryRecorder(t_dir, t_keep_frames, receptor_chain_layouts(t_ds), keep_sequences=bool(t_tuned.get('save_design_sequences')))
            t_item = _mbd.TrajectoryBatchItem(
                trajectory_number=t_num,
                key=t_key,
                protein_states=t_states,
                losses=t_losses,
                multi_chain_binders=t_mcb,
                target_names=tuple(state.name for state in t_ds.prepared_states),
                design_settings=t_ds,
                trajectory_directory=t_dir,
                desperation_rung=t_rung,
                active_autotune=t_active_aut,
                recorder=t_rec,
            )
            compat, _reason = _mbd.items_templates_compatible(alphafold_model, [batch_items[0], t_item])
            if not compat:
                pending_claims.appendleft((t_num, t_acc, {
                    'trajectory_number': t_num, 'accepted_design_count': t_acc, 'tuned_settings': t_tuned,
                    'desperation': t_desp, 'desperation_rung': t_rung, 'active_autotune': t_active_aut,
                    'design_settings': t_ds, 'trajectory_random_key': t_key, 'drawn': t_drawn,
                    'trajectory_targets': t_targets, 'binder_chains': t_binder_chains, 'identity': t_id, 'name': t_name,
                    'trajectory_directory': t_dir, 'grad_bucket_key': t_bucket, 'batch_item': t_item,
                }))
                extra_claims.pop()
                break
            with compiled_buckets_lock:
                compiled_length_buckets.add(t_bucket)
            slots.append({
                'trajectory_number': t_num, 'accepted_design_count': t_acc, 'tuned_settings': t_tuned,
                'desperation': t_desp, 'desperation_rung': t_rung, 'active_autotune': t_active_aut,
                'design_settings': t_ds, 'trajectory_random_key': t_key, 'drawn': t_drawn,
                'trajectory_targets': t_targets, 'binder_chains': t_binder_chains, 'identity': t_id, 'name': t_name,
                'trajectory_directory': t_dir, 'grad_bucket_key': t_bucket, 'compiled_fresh': False,
                'batch_item': t_item,
            })
            batch_items.append(t_item)
        return slots, batch_items
    except BaseException:
        for c_num in reversed(extra_claims):
            campaign_progress.finish_trajectory(c_num, committed=False)
        raise


def run_campaign_arm(settings: dict, project_folder: str, alphafold_model, validation_model, mpnn_model, key: jax.Array, max_trajectories: int | None, build_validation_model, autotune: bool=True, closing: bool=True, metadata: dict[str, str] | None=None, print_close: bool=True) -> int:
    rt_fp = (metadata or {}).get('runtime_fingerprint')
    if not rt_fp:
        rt_fp, _rt_basis = runtime_fingerprint(settings, backend=jax.default_backend().lower())
    requested_designs = int(settings.get('number_of_final_designs', 1))
    design_settings = build_design_settings(settings)
    target_chain_prefix = design_settings.target_chain_prefix
    receptor_chains = receptor_chain_layouts(design_settings)
    trajectories_dir = stage_folder(project_folder, TRAJECTORY_STAGE)
    accepted_dir = stage_folder(project_folder, RANK_STAGE)
    relaxed_dir = os.path.join(accepted_dir, 'relaxed')
    trajectories_csv = stage_table(project_folder, TRAJECTORY_STAGE)
    candidates_csv = stage_table(project_folder, REFOLD_STAGE)
    campaign_progress = CampaignProgress(project_folder, requested_designs, max_trajectories)
    compiled_length_buckets: set = set()
    compiled_buckets_lock = threading.Lock()
    fast_kernels_on = bool(getattr(alphafold_model, 'fast_kernels', False))
    bg_compiler = _CampaignBackgroundCompiler() if (fast_kernels_on and not _apple.is_metal_backend()) else None
    post_workers = _background_cpu_postprocess_workers()
    cpu_post = _BackgroundCpuPostProcessor(post_workers) if post_workers > 0 else None
    mol1_catchup_queue = None
    if settings.get('mol1') and _apple.is_metal_backend():
        from bindcraft._mol1 import Mol1CatchUpQueue
        mol1_catchup_queue = Mol1CatchUpQueue()
    worker_label = f" | worker {os.environ['BINDCRAFT_WORKER_ID']}" if 'BINDCRAFT_WORKER_ID' in os.environ else ''
    primary_exception = False
    pending_batch_claims: deque = deque()
    batched_runners: dict[int, object] = {}
    if speaks_for_the_campaign() and len(design_settings.prepared_states) > 1:
        print(target_frame_report(prepare_targets(design_settings), frame_holding_target(design_settings)), flush=True)
    if mpnn_model is None and speaks_for_the_campaign():
        print(f'trajectory-only: no ProteinMPNN redesign, no design will be accepted; stopping at max_trajectories={max_trajectories}', flush=True)
    try:
        while True:
            if mol1_catchup_queue is not None and mol1_catchup_queue and not _is_gpu_shared():
                _drain_mol1_catchup_queue(project_folder, settings, mol1_catchup_queue, bg_compiler=bg_compiler)
            preprepared_slot = None
            if pending_batch_claims:
                popped = pending_batch_claims.popleft()
                if len(popped) == 3:
                    trajectory_number, accepted_design_count, preprepared_slot = popped
                else:
                    trajectory_number, accepted_design_count = popped
            else:
                claimed = campaign_progress.claim_trajectory()
                if claimed is None:
                    break
                trajectory_number, accepted_design_count = claimed
            trajectory_committed = False
            traj_exc_active = False
            batch_slots: list[dict] = []
            try:
                if preprepared_slot is not None:
                    autotuned_only_settings = preprepared_slot['tuned_settings']
                    active_autotune = preprepared_slot['active_autotune']
                    tuned_settings = preprepared_slot['tuned_settings']
                    desperation = preprepared_slot['desperation']
                    desperation_rung = preprepared_slot['desperation_rung']
                    design_settings = preprepared_slot['design_settings']
                    trajectory_random_key = preprepared_slot['trajectory_random_key']
                    drawn = preprepared_slot['drawn']
                    trajectory_targets = preprepared_slot['trajectory_targets']
                    drawn_binder_chains = preprepared_slot.get('binder_chains')
                    identity = preprepared_slot['identity']
                    name = preprepared_slot['name']
                    trajectory_directory = preprepared_slot['trajectory_directory']
                    grad_bucket_key = preprepared_slot['grad_bucket_key']
                    if bg_compiler is not None:
                        bg_compiler.wait_idle()
                    validation_model, validation_models = desperate_prediction_pools(alphafold_model, validation_model, tuned_settings, build_validation_model)
                    for prediction_model in (alphafold_model, validation_model, mpnn_model):
                        if prediction_model is not None:
                            prediction_model.key = trajectory_random_key
                    apply_desperation_settings(alphafold_model, validation_model, tuned_settings)
                    autotuned = autotuned_stamp(settings, tuned_settings)
                    print(trajectory_header(trajectory_number, name, accepted_design_count, requested_designs, worker_label, autotuned), flush=True)
                    bucket_size = af2_length_bucket(settings)
                    target_pad_len = getattr(alphafold_model, 'target_pad_length', 0)
                    trajectory_length = padded_prediction_length(drawn['binder_length'], bucket_size)
                    binder_chain_lengths, binder_chain_designed = _trajectory_binder_chain_specs(design_settings, trajectory_random_key, int(drawn['binder_length']), binder_chains=drawn_binder_chains)
                else:
                    autotuned_only_settings = autotuned_settings(campaign_progress, settings, project_folder) if autotune else settings
                    active_autotune = bool(autotuned_stamp(settings, autotuned_only_settings))
                    tuned_settings, desperation, desperation_rung = desperate_settings_with_rung(autotuned_only_settings, project_folder)
                    if desperation:
                        print(desperation, flush=True)
                    design_settings = build_design_settings(tuned_settings) if tuned_settings != design_settings.settings else design_settings
                    trajectory_random_key = jax.random.fold_in(key, trajectory_number)
                    if bg_compiler is not None:
                        # Drain any still-in-flight background compile from the previous trajectory BEFORE
                        # mutating model pools/keys/desperation settings so prior BG tasks never observe
                        # trajectory k+1's mutated config or overlap trajectory k+1's first gradient.
                        bg_compiler.wait_idle()
                    validation_model, validation_models = desperate_prediction_pools(alphafold_model, validation_model, tuned_settings, build_validation_model)
                    for prediction_model in (alphafold_model, validation_model, mpnn_model):
                        if prediction_model is not None:
                            prediction_model.key = trajectory_random_key
                    apply_desperation_settings(alphafold_model, validation_model, tuned_settings)
                    autotuned = autotuned_stamp(settings, tuned_settings)
                    drawn, trajectory_targets, drawn_binder_chains = sampled_trajectory_values_with_binder(design_settings, trajectory_random_key)
                    attention_route = resolved_attention_route(design_settings, alphafold_model, trajectory_random_key)
                    identity, _hashed_values = design_hash(tuned_settings, {**drawn, 'design_models': list(alphafold_model.models), 'attention_backend': attention_route}, trajectory_targets)
                    name = design_name(trajectory_design_label(settings, tuple(state.objective for state in design_settings.prepared_states)), drawn['binder_length'], identity, settings.get('hash_design_names', True), trajectory_number)
                    print(trajectory_header(trajectory_number, name, accepted_design_count, requested_designs, worker_label, autotuned), flush=True)
                    trajectory_directory = os.path.join(trajectories_dir, name)
                    if not claimed_trajectory_directory(trajectory_directory):
                        print(trajectory_already_designed(name), flush=True)
                        continue
                    campaign_progress.register_claim_design(trajectory_number, name)
                    bucket_size = af2_length_bucket(settings)
                    target_pad_len = getattr(alphafold_model, 'target_pad_length', 0)
                    trajectory_length = padded_prediction_length(drawn['binder_length'], bucket_size)
                    binder_chain_lengths, binder_chain_designed = _trajectory_binder_chain_specs(design_settings, trajectory_random_key, int(drawn['binder_length']), binder_chains=drawn_binder_chains)
                    grad_bucket_key = _grad_length_bucket_key(
                        int(drawn['binder_length']),
                        trajectory_targets,
                        bucket_size,
                        target_pad_length=target_pad_len,
                        binder_copies=max(1, int(getattr(design_settings.binder, 'copies', 1))),
                        binder_chain_lengths=binder_chain_lengths,
                        binder_chain_designed=binder_chain_designed,
                    )
                with compiled_buckets_lock:
                    compiled_fresh = grad_bucket_key not in compiled_length_buckets
                    compiled_length_buckets.add(grad_bucket_key)
                from bindcraft import _metal_batched_design as _mbd
                metal_batch_size = 1
                if (
                    bg_compiler is None
                    and _mbd.parse_design_batch_size_env() != 1
                    and _mbd.can_batch_campaign_settings(tuned_settings, design_settings)
                    and hasattr(alphafold_model, '_compiled_sequence_gradients')
                    and hasattr(alphafold_model, '_compiled_complex_prediction')
                ):
                    remaining_trajectories = None
                    if campaign_progress.max_trajectories:
                        unclaimed_rem = max(
                            0,
                            int(campaign_progress.max_trajectories)
                            - (int(campaign_progress._last_completed) + int(campaign_progress._last_in_flight)),
                        )
                        remaining_trajectories = 1 + len(pending_batch_claims) + unclaimed_rem
                    metal_batch_size = _mbd.resolve_metal_design_batch_size(
                        _bucket_key_max_residues(grad_bucket_key),
                        variable_length=_settings_variable_length(tuned_settings),
                        fast_kernels=bool(getattr(alphafold_model, 'fast_kernels', False)),
                        remaining_trajectories=remaining_trajectories,
                    )
                if metal_batch_size > 1:
                    if preprepared_slot is not None and 'batch_item' in preprepared_slot:
                        first_item = preprepared_slot['batch_item']
                    else:
                        f_states, f_mcb, f_losses = initialize_design_trajectory(design_settings, jax.random.split(trajectory_random_key)[0], trajectory_targets, binder_chains=drawn_binder_chains)
                        f_keep_frames = bool(tuned_settings.get('save_design_frames') or tuned_settings.get('save_design_animations') or tuned_settings.get('save_loss_plots'))
                        from bindcraft.trajectory_output import TrajectoryRecorder
                        f_rec = TrajectoryRecorder(trajectory_directory, f_keep_frames, receptor_chain_layouts(design_settings), keep_sequences=bool(tuned_settings.get('save_design_sequences')))
                        first_item = _mbd.TrajectoryBatchItem(
                            trajectory_number=trajectory_number,
                            key=trajectory_random_key,
                            protein_states=f_states,
                            losses=f_losses,
                            multi_chain_binders=f_mcb,
                            target_names=tuple(state.name for state in design_settings.prepared_states),
                            design_settings=design_settings,
                            trajectory_directory=trajectory_directory,
                            desperation_rung=desperation_rung,
                            active_autotune=active_autotune,
                            recorder=f_rec,
                        )
                    first_slot = {
                        'trajectory_number': trajectory_number, 'accepted_design_count': accepted_design_count,
                        'tuned_settings': tuned_settings, 'desperation': desperation, 'desperation_rung': desperation_rung,
                        'active_autotune': active_autotune, 'design_settings': design_settings,
                        'trajectory_random_key': trajectory_random_key, 'drawn': drawn,
                        'trajectory_targets': trajectory_targets, 'identity': identity, 'name': name,
                        'trajectory_directory': trajectory_directory, 'grad_bucket_key': grad_bucket_key,
                        'compiled_fresh': compiled_fresh, 'batch_item': first_item, 'committed': False,
                    }
                    batch_slots, batch_items = _claim_metal_batched_slots(
                        first_slot=first_slot,
                        target_batch_size=metal_batch_size,
                        campaign_progress=campaign_progress,
                        pending_claims=pending_batch_claims,
                        settings=settings,
                        project_folder=project_folder,
                        autotune=autotune,
                        alphafold_model=alphafold_model,
                        key=key,
                        trajectories_dir=trajectories_dir,
                        compiled_length_buckets=compiled_length_buckets,
                        compiled_buckets_lock=compiled_buckets_lock,
                    )
                    for extra_slot in batch_slots[1:]:
                        extra_slot['committed'] = False
                        print(trajectory_header(extra_slot['trajectory_number'], extra_slot['name'], extra_slot['accepted_design_count'], requested_designs, worker_label, autotuned), flush=True)
                    runner = batched_runners.get(metal_batch_size)
                    if runner is None:
                        runner = _mbd.BatchedGradientDesignRunner(
                            alphafold_model,
                            metal_batch_size,
                            seed=int(tuned_settings.get('campaign_seed') or 0),
                        )
                        batched_runners[metal_batch_size] = runner
                    batch_traj_ids_csv = ','.join(str(s['trajectory_number']) for s in batch_slots)
                    print(f'batched design start: T={metal_batch_size} active={len(batch_slots)} trajectories={batch_traj_ids_csv}', flush=True)
                    batch_started = time.time()
                    batch_results = runner.run_batch(batch_items)
                    batch_wall_s = time.time() - batch_started
                    per_traj_s = batch_wall_s / max(1, len(batch_slots))
                    print(f'batched design: T={metal_batch_size} active={len(batch_slots)} wall={batch_wall_s:.1f}s ({per_traj_s:.1f}s/traj) trajectories={batch_traj_ids_csv}', flush=True)
                    for slot, b_res in zip(batch_slots, batch_results):
                        slot['design_started'] = batch_started
                        slot['design_elapsed_s'] = per_traj_s
                        slot['result'] = (b_res.protein_states, b_res.predictions, b_res.failed_stage, b_res.early_exit_info)
                else:
                    has_multiple_lengths = bool(design_settings.binder.scaffold) or len(set(design_settings.binder.lengths)) > 1
                    more_trajectories_expected = campaign_progress.has_remaining_budget()
                    allow_lookahead = (
                        tuned_settings.get('compile_next_length', True)
                        and not _apple.is_metal_backend()
                        and design_worker_index() is None
                        and has_multiple_lengths
                        and more_trajectories_expected
                    )
                    next_length_bucket = None
                    next_lookahead_trajectory = trajectory_number + 1
                    if allow_lookahead:
                        cand_bucket = trajectory_length_bucket(
                            design_settings,
                            key,
                            next_lookahead_trajectory,
                            target_pad_length=target_pad_len,
                            known_targets=trajectory_targets,
                        )
                        with compiled_buckets_lock:
                            if cand_bucket not in compiled_length_buckets:
                                next_length_bucket = cand_bucket
                    if bg_compiler is not None:
                        traj_submitted_skip_keys: set = set()
                        bg_common_kwargs = dict(
                            bg_compiler=bg_compiler,
                            alphafold_model=alphafold_model,
                            validation_model=validation_model,
                            validation_models=tuple(validation_models),
                            design_settings=design_settings,
                            key=key,
                            trajectory_random_key=trajectory_random_key,
                            trajectory_seed=drawn['trajectory_seed'],
                            trajectory_targets=trajectory_targets,
                            drawn_binder_length=int(drawn['binder_length']),
                            trajectory_length=trajectory_length,
                            next_length_bucket=next_length_bucket,
                            next_trajectory_number=next_lookahead_trajectory,
                            design_reps=_representative_models_by_family(alphafold_model, tuple(alphafold_model.models)),
                            design_cfg=_model_compile_config(alphafold_model),
                            val_cfg=_model_compile_config(validation_model) if validation_model is not None else None,
                            compiled_length_buckets=compiled_length_buckets,
                            compiled_buckets_lock=compiled_buckets_lock,
                            binder_chain_lengths=binder_chain_lengths,
                            binder_chain_designed=binder_chain_designed,
                            mpnn_model=mpnn_model,
                            submitted_skip_keys=traj_submitted_skip_keys,
                        )
                        schedule_bg = _make_bg_scheduler(**bg_common_kwargs, include_next_bucket=True)
                        if _early_bg_compile_enabled():
                            schedule_early_bg = _make_bg_scheduler(**bg_common_kwargs, include_next_bucket=False)
                            _log_compile('early_bg_dispatch', trajectory=trajectory_number, max_workers=getattr(bg_compiler, 'max_workers', 1))
                            schedule_early_bg()
                        if hasattr(alphafold_model, 'set_post_first_gradient_hook'):
                            # Always defer next-bucket lookahead (and post-grad fallback scheduling) until step 1's execution fence completes:
                            # prevents GIL/XLA contention on cold compile AND cuDNN graph.deserialize races
                            # on the first execution of a lookahead-precompiled bucket.
                            alphafold_model.set_post_first_gradient_hook(schedule_bg)
                        elif not _early_bg_compile_enabled():
                            schedule_bg()
                    design_started = time.time()
                    ee_info: dict = {}
                    try:
                        protein_states, predictions, failed_stage = run_trajectory(design_settings, alphafold_model, trajectory_random_key, trajectory_directory=trajectory_directory, targets=trajectory_targets, desperation_rung=desperation_rung, active_autotune=active_autotune, early_exit_info=ee_info, binder_chains=drawn_binder_chains)
                    finally:
                        if hasattr(alphafold_model, 'set_post_first_gradient_hook'):
                            alphafold_model.set_post_first_gradient_hook(None)
                    batch_slots = [{
                        'trajectory_number': trajectory_number, 'accepted_design_count': accepted_design_count,
                        'tuned_settings': tuned_settings, 'desperation': desperation, 'desperation_rung': desperation_rung,
                        'active_autotune': active_autotune, 'design_settings': design_settings,
                        'trajectory_random_key': trajectory_random_key, 'drawn': drawn,
                        'trajectory_targets': trajectory_targets, 'identity': identity, 'name': name,
                        'trajectory_directory': trajectory_directory, 'grad_bucket_key': grad_bucket_key,
                        'compiled_fresh': compiled_fresh, 'committed': False,
                        'design_started': design_started, 'design_elapsed_s': time.time() - design_started,
                        'result': (protein_states, predictions, failed_stage, ee_info),
                    }]
                for slot in batch_slots:
                    trajectory_number = slot['trajectory_number']
                    design_settings = slot['design_settings']
                    drawn = slot['drawn']
                    identity = slot['identity']
                    name = slot['name']
                    trajectory_directory = slot['trajectory_directory']
                    compiled_fresh = slot['compiled_fresh']
                    desperation_rung = slot['desperation_rung']
                    active_autotune = slot['active_autotune']
                    design_started = slot['design_started']
                    design_elapsed_s = slot['design_elapsed_s']
                    protein_states, predictions, failed_stage, ee_info = slot['result']
                    if 'batch_item' in slot:
                        # Restore each batched trajectory's independent RNG key before
                        # serial MPNN redesign and AF2 validation (matches serial T=1).
                        slot_key = slot['trajectory_random_key']
                        for prediction_model in (alphafold_model, validation_model, mpnn_model):
                            if prediction_model is not None:
                                prediction_model.key = slot_key
                    target_order = weighted_target_order(design_settings.prepared_states)
                    traj_metrics_future = None
                    save_design_traj = bool(settings.get('save_design_trajectory') and predictions)
                    if (
                        cpu_post is not None
                        and cpu_post.cpu_device is not None
                        and failed_stage is None
                        and mpnn_model is not None
                    ):
                        np_states = _snapshot_to_numpy(protein_states)
                        np_preds = _snapshot_to_numpy(predictions)
                        ds_snap, tdir_snap, rchains_snap = design_settings, trajectory_directory, receptor_chains

                        def _score_and_write_trajectory():
                            scored = scored_trajectory_metrics(ds_snap, np_states, np_preds)
                            if save_design_traj:
                                write_trajectory_design(ds_snap, np_states, np_preds, tdir_snap, rchains_snap)
                            return scored

                        traj_metrics_future = cpu_post.submit_compute(_score_and_write_trajectory)
                        metrics = {}
                    else:
                        metrics = scored_trajectory_metrics(design_settings, protein_states, predictions) if failed_stage is None else {}
                        if save_design_traj:
                            write_trajectory_design(design_settings, protein_states, predictions, trajectory_directory, receptor_chains)
                    ee_requested = ee_info.get('requested_mode', 'off')
                    ee_row_fields = {}
                    if ee_requested != 'off':
                        ee_val = ee_info.get('value')
                        ee_thr = ee_info.get('threshold')
                        ee_row_fields = {
                            'early_exit_requested': ee_requested,
                            'early_exit_effective': ee_info.get('effective_mode', ''),
                            'early_exit_bypass_reason': ee_info.get('bypass_reason', ''),
                            'early_exit_gate': ee_info.get('gate', ''),
                            'early_exit_value': '' if ee_val is None else f'{ee_val:.6f}',
                            'early_exit_threshold': '' if ee_thr is None else f'{ee_thr:g}',
                        }
                    accepted_from_trajectory = 0
                    refold_elapsed_s = 0.0
                    accepted_raw_iptms: list[float] = []
                    accepted_names: list[str] = []
                    quota_met = len(batch_slots) > 1 and campaign_progress.campaign_status()[0] >= requested_designs
                    if failed_stage is None and mpnn_model is not None and not quota_met:
                        if _apple.is_metal_backend():
                            _apple.maybe_clear_metal_cache(force=False)
                        refold_started = time.time()
                        print(binder_optimization(settings.get('sequence_candidates', DEFAULT_SETTINGS['sequence_candidates'])), flush=True)
                        primary_target = next((name_ for name_ in target_state_names(design_settings) if name_ in predictions), primary_target_state(protein_states))
                        binder_chains = design_settings.binder_chains
                        binder_chain = design_settings.designed_binder_chain
                        binder_alone_complex = predictions[BINDER_ALONE].protein_complex if BINDER_ALONE in predictions else None
                        framed_states = states_holding_the_frame({name_: complex_ for name_, complex_ in protein_states.items() if name_ != BINDER_ALONE}, frame_holding_target(design_settings), target_chain_prefix)
                        validated_binders = redesign_and_validate_binders(predictions[primary_target].protein_complex, validation_model, mpnn_model, design_settings, validation_models, binder=binder_chain, target=f'{target_chain_prefix}_{primary_target}', prediction_state=primary_target, target_states=validation_target_states(design_settings, {name_: protein_complex for name_, protein_complex in protein_states.items() if name_ != BINDER_ALONE}, drawn['trajectory_seed']), predicted_states={name_: prediction.protein_complex for name_, prediction in predictions.items() if name_ != BINDER_ALONE}, multi_chain_binder=binder_chains if design_settings.binder.copies > 1 and design_settings.oligomer_tie == 'symmetric' else (), binder_alone_complex=binder_alone_complex, design_pae=predictions[primary_target].metrics.get('pae'), trajectory_seed=drawn['trajectory_seed'], design=name, design_hash=identity, candidates_csv=candidates_csv, project_folder=project_folder)
                        refold_elapsed_s = time.time() - refold_started
                        if _apple.is_metal_backend():
                            _apple.maybe_clear_metal_cache(force=False)
                        # Resolve background trajectory scoring/CIF write AFTER MPNN+AF2 validation
                        # (preserving full CPU/GPU overlap) and BEFORE committing accepted candidates
                        # so a background metric/CIF error can never leave accepted rows orphaned.
                        if traj_metrics_future is not None:
                            metrics = traj_metrics_future.result()
                            traj_metrics_future = None
                        extract_shadow_iptm = None
                        if ee_requested == 'shadow':
                            from bindcraft.early_exit import extract_single_target_iptm as extract_shadow_iptm
                        for candidate_index, validated_binder in enumerate(validated_binders):
                            candidate_name = f'{name}_seq{candidate_index}'
                            relaxed_complex = relaxed_accepted_design(validated_binder, primary_target, candidate_name, settings) if settings.get('relax_accepted_designs') else None
                            primary_complex = validated_binder.predictions[primary_target].protein_complex
                            candidate_metadata = structure_metadata(campaign_label(settings), {**validated_binder.metrics, **model_score_stamp(validated_binder.model_metrics)}, design_settings, **{**designed_span_stamp(primary_complex, receptor_chains), **(metadata or {}), 'design': candidate_name, 'design_hash': identity, 'validation_models': ' '.join(validation_models), **reprediction_facts(mpnn_model, validation_model), **drawn_weight_stamp(drawn)})
                            state_suffixes = accepted_state_suffixes(design_settings.prepared_states, validated_binder.predictions)
                            written_files: list[str] = []
                            primary_cif = os.path.join(accepted_dir, f'{candidate_name}{state_suffixes[primary_target]}.cif')
                            write_structure(primary_complex, primary_cif, plddt=validated_binder.predictions[primary_target].metrics.get('plddt'), metadata={**candidate_metadata, 'state': primary_target}, residue_metrics=residue_confidence_tracks(validated_binder.predictions, primary_target, binder_chain, f'{target_chain_prefix}_{primary_target}'), receptor_chains=receptor_chains)
                            written_files.append(primary_cif)
                            #for multitargeting and detargeting
                            for target_state in validated_binder.predictions:
                                if target_state in (primary_target, BINDER_ALONE):
                                    continue
                                state_complex = validated_binder.predictions[target_state].protein_complex
                                state_cif = os.path.join(accepted_dir, f'{candidate_name}{state_suffixes[target_state]}.cif')
                                write_structure(state_complex if target_state in framed_states else superposed_on_binder(state_complex, primary_complex), state_cif, plddt=validated_binder.predictions[target_state].metrics.get('plddt'), metadata={**candidate_metadata, 'state': target_state}, residue_metrics=residue_confidence_tracks(validated_binder.predictions, target_state, binder_chain, f'{target_chain_prefix}_{target_state}'), receptor_chains=receptor_chains)
                                written_files.append(state_cif)
                            #conformational switching case
                            if binder_alone_complex is not None and settings.get('save_binder_monomers', True):
                                monomer_cif = os.path.join(accepted_dir, f'{candidate_name}_monomer.cif')
                                write_structure(superposed_on_binder(validated_binder.predictions[BINDER_ALONE].protein_complex, primary_complex), monomer_cif, plddt=validated_binder.predictions[BINDER_ALONE].metrics.get('plddt'), metadata=candidate_metadata, residue_metrics=residue_confidence_tracks(validated_binder.predictions, BINDER_ALONE, binder_chain), receptor_chains=receptor_chains)
                                written_files.append(monomer_cif)
                            #relaxation case
                            if relaxed_complex is not None:
                                relaxed_cif = os.path.join(relaxed_dir, f'{candidate_name}{state_suffixes[primary_target]}.cif')
                                write_structure(relaxed_complex, relaxed_cif, plddt=validated_binder.predictions[primary_target].metrics.get('plddt'), metadata={**candidate_metadata, 'state': primary_target}, residue_metrics=residue_confidence_tracks(validated_binder.predictions, primary_target, binder_chain, f'{target_chain_prefix}_{primary_target}'), receptor_chains=receptor_chains)
                                written_files.append(relaxed_cif)
                            copied_anim = copy_trajectory_animation(trajectory_directory, os.path.join(accepted_dir, f'{candidate_name}.html'))
                            if copied_anim:
                                written_files.append(copied_anim)
                            accepted_seq_report = design_sequence_report(validated_binder.predictions, prediction_state=primary_target, binder=binder_chain, target=f'{target_chain_prefix}_{primary_target}', receptor_chains=receptor_chains)
                            accepted_out_hash = output_hash(accepted_seq_report.get('Binder_Sequence', ''), validated_binder.metrics)
                            accepted_row = target_ordered_row({'design': candidate_name, 'length': binder_protomer_length(primary_complex, binder_chain), 'hash': identity, 'runtime_fingerprint': rt_fp, 'output_hash': accepted_out_hash, **validated_binder.metrics, **accepted_seq_report, **(metadata or {})}, weighted_target_order(design_settings.prepared_states))
                            new_accepted_count = campaign_progress.commit_accepted_design(accepted_row)
                            if new_accepted_count is None:
                                for extra_path in written_files:
                                    try:
                                        os.unlink(extra_path)
                                    except OSError:
                                        pass
                                if campaign_progress.last_commit_reject_reason == 'quota':
                                    break
                                continue
                            accepted_design_count = new_accepted_count
                            accepted_from_trajectory += 1
                            if extract_shadow_iptm is not None:
                                raw_ip = extract_shadow_iptm(validated_binder.metrics)
                                if raw_ip is not None:
                                    accepted_raw_iptms.append(raw_ip)
                            accepted_names.append(candidate_name)
                            if accepted_design_count >= requested_designs:
                                break
                    if traj_metrics_future is not None:
                        metrics = traj_metrics_future.result()
                        traj_metrics_future = None
                    trajectory_row = target_ordered_row({'design': name, 'trajectory': trajectory_number, 'length': drawn['binder_length'], 'hash': identity, 'runtime_fingerprint': rt_fp, 'output_hash': output_hash(metrics.get('Binder_Sequence', ''), metrics, terminated=failed_stage or ''), 'terminated': failed_stage or '', 'autotuned': autotuned, **ee_row_fields, **drawn_weight_stamp(drawn), **metrics, 'Timing': timing_stamp(worker=os.environ.get('BINDCRAFT_WORKER_ID', '0'), start=design_started, design=design_elapsed_s, compiled=int(compiled_fresh)), **(metadata or {})}, target_order)
                    # Commit the trajectory row AFTER redesign & accepted promotion finish so a crash during
                    # redesign reclaims the trajectory budget instead of falsely marking the trajectory complete.
                    append_campaign_metrics(trajectories_csv, trajectory_row)
                    slot['committed'] = True
                    trajectory_committed = True
                    if 'batch_item' in slot:
                        print(f'batched slot done: trajectory={trajectory_number} design_s={design_elapsed_s:.3f} refold_s={refold_elapsed_s:.3f}', flush=True)
                    if accepted_names and settings.get('mol1'):
                        _score_newly_accepted_mol1(project_folder, accepted_names, settings, bg_compiler, catchup_queue=mol1_catchup_queue)
                    should_discard = not accepted_from_trajectory and not settings.get('save_failed_trajectories', True)
                    should_archive = bool(settings.get('archive_trajectories'))
                    shadow_payload = None
                    if ee_requested == 'shadow':
                        from bindcraft.early_exit import EARLY_EXIT_POLICY_VERSION, extract_single_target_iptm as _extract_iptm
                        shadow_payload = {
                            'policy_version': EARLY_EXIT_POLICY_VERSION,
                            'design': name,
                            'hash': identity,
                            'trajectory': trajectory_number,
                            'length': int(drawn['binder_length']),
                            'modality_family': ee_info.get('modality_family', ''),
                            'early_exit_requested': ee_requested,
                            'early_exit_effective': ee_info.get('effective_mode', ''),
                            'early_exit_bypass_reason': ee_info.get('bypass_reason', ''),
                            'desperation_rung': desperation_rung,
                            'active_autotune': active_autotune,
                            'terminated': failed_stage or '',
                            'trajectory_iptm': _extract_iptm(metrics),
                            'accepted_count': accepted_from_trajectory,
                            'accepted_iptms': accepted_raw_iptms,
                            'best_accepted_iptm': max(accepted_raw_iptms) if accepted_raw_iptms else None,
                            'design_s': design_elapsed_s,
                            'refold_s': refold_elapsed_s,
                            'compiled': bool(compiled_fresh),
                            'stage_durations_s': ee_info.get('stage_durations_s', {}),
                            'shadow': ee_info.get('shadow'),
                        }
                    if shadow_payload is not None or should_discard or should_archive:
                        def _finalize_io(_proj=project_folder, _shadow=shadow_payload, _tdir=trajectory_directory, _discard=should_discard, _archive=should_archive):
                            if _shadow is not None:
                                from bindcraft.early_exit import append_shadow_record
                                append_shadow_record(_proj, _shadow)
                            if _discard:
                                discard_trajectory_structures(_tdir)
                            if _archive:
                                archive_trajectory_folder(_tdir)
                        if cpu_post is not None:
                            cpu_post.submit_ordered(_finalize_io)
                        else:
                            _finalize_io()
            except BaseException:
                traj_exc_active = True
                raise
            finally:
                any_uncommitted = (not all(s.get('committed', False) for s in batch_slots)) if batch_slots else (not trajectory_committed)
                if any_uncommitted and cpu_post is not None:
                    try:
                        cpu_post.wait_all()
                    except BaseException:
                        if not traj_exc_active:
                            raise
                if batch_slots:
                    for slot in batch_slots:
                        campaign_progress.finish_trajectory(slot['trajectory_number'], committed=bool(slot.get('committed', False)))
                else:
                    campaign_progress.finish_trajectory(trajectory_number, committed=trajectory_committed)
    except BaseException:
        primary_exception = True
        raise
    finally:
        while pending_batch_claims:
            parked = pending_batch_claims.popleft()
            campaign_progress.finish_trajectory(parked[0], committed=False)
        try:
            if not primary_exception and mol1_catchup_queue is not None and mol1_catchup_queue and not _is_gpu_shared():
                _drain_mol1_catchup_queue(project_folder, settings, mol1_catchup_queue, bg_compiler=bg_compiler)
        finally:
            try:
                if cpu_post is not None:
                    try:
                        cpu_post.close(wait=True)
                    except BaseException:
                        if not primary_exception:
                            raise
            finally:
                if bg_compiler is not None:
                    bg_compiler.close()
    accepted_design_count, trajectory_count = campaign_progress.campaign_status()
    if design_worker_index() is None:
        if closing and print_close and accepted_design_count < requested_designs and max_trajectories and trajectory_count >= max_trajectories:
            print('\n' + campaign_budget_exhausted(max_trajectories, trajectory_count, accepted_design_count, requested_designs), flush=True)
        rank_accepted_designs(project_folder)
        write_campaign_summary(project_folder)
        if closing and print_close:
            print(campaign_closed(accepted_design_count, trajectory_count, 'Mol1_i_pTM' if settings.get('mol1') else RANKING_METRIC), flush=True)
    return trajectory_count

def print_campaign_header(settings: dict, project_folder: str, design_settings) -> None:
    protein_states, _multi_chain_binders, losses = initialize_design_trajectory(design_settings, jax.random.PRNGKey(design_settings.seed))
    chain_residues = {state: {chain: len(protein) for chain, protein in protein_complex.items()} for state, protein_complex in protein_states.items()}
    campaign = campaign_label(settings) or os.path.basename(os.path.normpath(project_folder))
    for line in campaign_header(campaign, settings, chain_residues, {name: loss.weight for name, loss in losses.items()}, tuple(design_settings.prepared_states)):
        print(line, flush=True)

def run_campaign(settings: dict, project_folder: str, af2_weights: str | None=None, mpnn_weights: str | None=None, key: jax.Array | None=None, max_trajectories: int | None=None, metadata: dict[str, str] | None=None, print_close: bool=True) -> int:
    if max_trajectories is None:
        max_trajectories = settings.get('max_trajectories')
    if (not mpnn_weights or settings.get('trajectory_only')) and max_trajectories is None:
        max_trajectories = DEFAULT_TRAJECTORY_ONLY_BUDGET
    arms = parameter_sweep_arms(settings)
    if not arms:
        progress = CampaignProgress(project_folder, int(settings.get('number_of_final_designs', 1)), max_trajectories)
        if progress.is_complete():
            if design_worker_index() is None:
                summary_path = os.path.join(project_folder, SUMMARY_FILENAME)
                table_mtimes = [
                    os.path.getmtime(p)
                    for p in (stage_table(project_folder, TRAJECTORY_STAGE), accepted_table(project_folder))
                    if os.path.exists(p)
                ]
                if not os.path.exists(summary_path) or (table_mtimes and os.path.getmtime(summary_path) < max(table_mtimes)):
                    rank_accepted_designs(project_folder)
                    write_campaign_summary(project_folder)
            accepted_design_count, trajectory_count = progress.campaign_status()
            if design_worker_index() is None and print_close:
                print(campaign_closed(accepted_design_count, trajectory_count, 'Mol1_i_pTM' if settings.get('mol1') else RANKING_METRIC), flush=True)
            return trajectory_count
    from bindcraft.af import accel
    fast_kernels = resolve_fast_kernels(settings)
    if _apple.is_metal_backend():
        from bindcraft import _accel_metal
        _accel_metal.enable_metal_threefry(fast_kernels)
    with accel.fast_kernels_context(fast_kernels):
        key = jax.random.PRNGKey(settings.get('campaign_seed') or 0) if key is None else key
        selected_models = select_design_and_validation_models(settings, MULTIMER_POOL, MONOMER_POOL)
        if selected_models.validation_pool_exhausted:
            print(f'validation held out on the monomer pool {selected_models.validation_models}: the {len(selected_models.design_models)} design models leave nothing of the multimer pool for a held-out validation set', flush=True)
        design_plan = campaign_design_plan(settings)
        design_settings = design_plan.design_settings
        if speaks_for_the_campaign():
            print_campaign_header(settings, project_folder, design_settings)
        alphafold_model = design_plan.design_model(selected_models.design_models, af2_weights, settings)
        refuse_predictor_without_distogram(settings, alphafold_model)
        mpnn_model = design_plan.mpnn_model(mpnn_weights, settings)
        build_validation_model = lambda validation_models: design_plan.validation_model(validation_models, af2_weights, settings)
        validation_model = build_validation_model(selected_models.validation_models) if mpnn_model else None
        if not arms:
            return run_campaign_arm(settings, project_folder, alphafold_model, validation_model, mpnn_model, key, max_trajectories, build_validation_model, autotune=settings.get('autotune', True), metadata=metadata, print_close=print_close)
        arm_trajectories = arm_trajectory_budget(max_trajectories, len(arms))
        reached = {}
        for budget in sweep_block_budgets(arm_trajectories, int(parameter_sweep_options(settings)['block_trajectories'])):
            for arm, overrides in arms:
                arm_settings = {**settings, 'number_of_final_designs': arm_trajectories * int(settings.get('kept_sequences', DEFAULT_SETTINGS['kept_sequences'])), **overrides}
                print(f"\n=== sweep arm {arm} | {overrides or 'campaign settings'} | through trajectory {budget} of {arm_trajectories} ===", flush=True)
                reached[arm] = run_campaign_arm(arm_settings, os.path.join(project_folder, arm), alphafold_model, validation_model, mpnn_model, key, budget, build_validation_model, autotune=False, closing=False, metadata=metadata)
            if speaks_for_the_campaign():
                print(f'sweep record: {write_sweep_record(project_folder, design_settings, arms)}', flush=True)
        return sum(reached.values())

def launch_campaign(settings_path: str, setting_overrides: list[str] | tuple[str, ...]=(), metadata_path: str | None=None, af2_weights: str | None=None, mpnn_weights: str | None=None) -> int:
    from bindcraft.af import accel
    settings = cleaned_campaign_settings(read_settings(settings_path, parse_setting_overrides(setting_overrides)))
    fast_kernels = resolve_fast_kernels(settings)
    if _apple.is_metal_backend():
        from bindcraft import _accel_metal
        _accel_metal.enable_metal_threefry(fast_kernels)
    with accel.fast_kernels_context(fast_kernels):
        from bindcraft import _tpu
        active_backend = jax.default_backend().lower()
        cpu_parent_mode = bool(os.environ.get('BINDCRAFT_TPU_PARENT_CHIPS', '').strip())
        tpu_expected = _tpu.tpu_requested() or os.environ.get('BINDCRAFT_TPU_SINGLE_CHIP_RESOLVED', '').strip() == '1'
        if active_backend != 'tpu' and not cpu_parent_mode and tpu_expected:
            raise RuntimeError(
                f"TPU execution was requested (TPU_VISIBLE_CHIPS={os.environ.get('TPU_VISIBLE_CHIPS')!r}, "
                f"TPU_ACCELERATOR_TYPE={os.environ.get('TPU_ACCELERATOR_TYPE')!r}, "
                f"JAX_PLATFORMS={os.environ.get('JAX_PLATFORMS')!r}), but JAX initialized on backend "
                f"{active_backend!r} instead of 'tpu'. Refusing unintended CPU fallback."
            )
        target_backend = 'tpu' if (active_backend == 'tpu' or cpu_parent_mode) else active_backend
        device_kind: str | None = None
        if active_backend == 'tpu':
            tpu_devs = jax.devices()
            if (running_as_design_worker() or os.environ.get('BINDCRAFT_TPU_SINGLE_CHIP_RESOLVED', '').strip() == '1') and len(tpu_devs) != 1:
                raise RuntimeError(
                    f"TPU design process (worker={os.environ.get('BINDCRAFT_WORKER_ID', 'in-process')}) expected exactly 1 visible JAX device, "
                    f"got {len(tpu_devs)}: {tpu_devs} (TPU_VISIBLE_CHIPS={os.environ.get('TPU_VISIBLE_CHIPS')!r})"
                )
            d0 = tpu_devs[0]
            device_kind = getattr(d0, 'device_kind', None)
            if running_as_design_worker() or os.environ.get('BINDCRAFT_TPU_SINGLE_CHIP_RESOLVED', '').strip() == '1':
                print(
                    f"tpu worker isolation: worker={os.environ.get('BINDCRAFT_WORKER_ID', 'in-process')} "
                    f"TPU_VISIBLE_CHIPS={os.environ.get('TPU_VISIBLE_CHIPS')!r} jax_devices=1 "
                    f"device={d0} kind={device_kind}",
                    flush=True,
                )
        rt_fp, rt_basis = runtime_fingerprint(settings, backend=target_backend, device_kind=device_kind)
        row_metadata = {**settings_provenance(settings, tuple(setting_overrides)), **(read_campaign_metadata(metadata_path) or {}), 'runtime_fingerprint': rt_fp}
        file_metadata = {**row_metadata, 'runtime_config': json.dumps(rt_basis, sort_keys=True)}
        project_folder = settings.get('project_folder', DEFAULT_PROJECT_FOLDER)
        if af2_weights is None or mpnn_weights is None:
            resolved_af2_weights, resolved_mpnn_weights = model_weights()
            af2_weights = resolved_af2_weights if af2_weights is None else af2_weights
            mpnn_weights = resolved_mpnn_weights if mpnn_weights is None else mpnn_weights
        loaded_checkpoints = preflight_campaign(settings, project_folder, af2_weights, mpnn_weights)
        already_complete = (
            not parameter_sweep_arms(settings)
            and os.path.isfile(os.path.join(project_folder, f'{CAMPAIGN_METADATA_NAME}.json'))
            and CampaignProgress(project_folder, int(settings.get('number_of_final_designs', 1)), campaign_trajectory_budget(settings)).is_complete()
        )
        if not running_as_design_worker():
            if not already_complete:
                write_campaign_metadata(project_folder, settings, settings_path, loaded_checkpoints, file_metadata)
            if settings.get('mol1'):
                _prefetch_campaign_mol1_msas(project_folder, settings)
        worker_status = dispatch_design_workers(settings, os.path.join(project_folder, 'workers'), design_residue_count(settings), worker_arguments=('--metadata', str(metadata_path)) if metadata_path else (), trajectory_budget=campaign_trajectory_budget(settings), report_close=not bool(settings.get('mol1')))
        if worker_status is not None:
            if parameter_sweep_arms(settings):
                print(f'sweep record: {write_sweep_record(project_folder, build_design_settings(settings), parameter_sweep_arms(settings))}', flush=True)
            if settings.get('mol1') and not running_as_design_worker():
                _finalize_campaign_mol1(project_folder, settings, workers_exited=True)
                report_campaign_close(tuple(campaign_folders(project_folder)) or (project_folder,), int(settings.get('number_of_final_designs', 1)), settings.get('max_trajectories'), ranking_metric='Mol1_i_pTM')
            return worker_status
        run_campaign(settings, project_folder, af2_weights=af2_weights, mpnn_weights=mpnn_weights, metadata=row_metadata, print_close=not bool(settings.get('mol1')))
        if settings.get('mol1') and not running_as_design_worker():
            _finalize_campaign_mol1(project_folder, settings, workers_exited=False)
            report_campaign_close(tuple(campaign_folders(project_folder)) or (project_folder,), int(settings.get('number_of_final_designs', 1)), settings.get('max_trajectories'), ranking_metric='Mol1_i_pTM')
        return 0


def warmup_campaign(settings_path: str, setting_overrides: list[str] | tuple[str, ...]=(), af2_weights: str | None=None, mpnn_weights: str | None=None) -> int:
    """Pre-compile a campaign's design, ProteinMPNN, and validation XLA graphs into the persistent cache."""
    if _apple.is_metal_backend():
        print('warmup skipped on Apple Silicon Metal: Metal backend does not use a persistent XLA disk cache', flush=True)
        return 0
    from bindcraft.af import accel
    settings = cleaned_campaign_settings(read_settings(settings_path, parse_setting_overrides(setting_overrides)))
    fast_kernels = resolve_fast_kernels(settings)
    with accel.fast_kernels_context(fast_kernels):
        if af2_weights is None or mpnn_weights is None:
            resolved_af2_weights, resolved_mpnn_weights = model_weights()
            af2_weights = resolved_af2_weights if af2_weights is None else af2_weights
            mpnn_weights = resolved_mpnn_weights if mpnn_weights is None else mpnn_weights
        selected_models = select_design_and_validation_models(settings, MULTIMER_POOL, MONOMER_POOL)
        design_plan = campaign_design_plan(settings)
        design_settings = design_plan.design_settings
        alphafold_model = design_plan.design_model(selected_models.design_models, af2_weights, settings)
        refuse_predictor_without_distogram(settings, alphafold_model)
        mpnn_model = design_plan.mpnn_model(mpnn_weights, settings)
        validation_model = design_plan.validation_model(selected_models.validation_models, af2_weights, settings) if not settings.get('trajectory_only') else None
        apply_desperation_settings(alphafold_model, validation_model, settings)
        # Enumerate every reachable (grad_bucket, predict_complex_buckets) combination across binder_lengths.
        bucket_size = design_plan.length_bucket_size if design_plan.af2_length_bucket_size is None else design_plan.af2_length_bucket_size
        target_lens = tuple(len(p) for _, p in sorted(prepare_targets(design_settings, longest_crop=True).items()))
        binder_copies = max(1, int(design_settings.binder.copies))
        needs_unbound_val = (
            validates_unbound_binder(design_settings.filters)
            or any(BINDER_ALONE in group for group in design_settings.binder_shapes)
        )
        seq_candidates = int(settings.get('sequence_candidates', DEFAULT_SETTINGS['sequence_candidates']))
        positive_target_count = sum(1 for state in design_settings.prepared_states if state.objective != 'detarget')
        tied_mpnn_warmup = bool(
            mpnn_model is not None
            and seq_candidates > 0
            and (
                (positive_target_count > 1 and settings.get('multitarget_tied_redesign', True))
                or design_plan.multi_chain_binders
            )
        )
        lengths = design_settings.binder.lengths
        if lengths:
            by_shape: dict[tuple, int] = {}
            for length in lengths:
                length_i = int(length)
                grad_b = padded_prediction_length(length_i, bucket_size)
                binder_lens = (length_i,) * binder_copies
                pred_bs = tuple(
                    AlphaFoldDesignModel.predicted_length_for_chains(
                        binder_lens, tl, bucket_size=bucket_size, target_pad_length=design_plan.target_pad_length
                    )
                    for tl in target_lens
                )
                unbound_b = (
                    AlphaFoldDesignModel.predicted_length_for_chains(
                        binder_lens, 0, bucket_size=bucket_size, target_pad_length=design_plan.target_pad_length
                    )
                    if needs_unbound_val else 0
                )
                by_shape.setdefault((grad_b, pred_bs, unbound_b, length_i if tied_mpnn_warmup else 0), length_i)
            rep_lengths = tuple(by_shape[k] for k in sorted(by_shape))
        else:
            rep_lengths = (None,)
        design_reps = _representative_models_by_family(alphafold_model, selected_models.design_models)
        val_reps = _representative_models_by_family(validation_model, selected_models.validation_models) if validation_model is not None else ()
        warmed_grad_buckets: set = set()
        warmed_pred_shapes: set = set()
        warmed_val_shapes: set = set()
        detarget_states = {state.name for state in design_settings.prepared_states if state.objective == 'detarget'}
        t_start = time.perf_counter()
        key = jax.random.PRNGKey(settings.get('campaign_seed') or 0)
        for rep_len in rep_lengths:
            ds_override = build_design_settings({**settings, 'binder_lengths': [rep_len, rep_len]}) if rep_len is not None else design_settings
            p_states, _mcb, losses = initialize_design_trajectory(ds_override, jax.random.split(key)[0])
            grad_bucket = _padded_state_shape_key(pad_design_chains(p_states, bucket_size, design_plan.target_pad_length)) if rep_len is not None else 'scaffold'
            t0 = time.perf_counter()
            if grad_bucket not in warmed_grad_buckets:
                for active_states, active_losses in _single_state_gradient_slices(p_states, losses):
                    for d_rep in design_reps:
                        alphafold_model.sequence_gradients(active_states, active_losses, model=d_rep, compile_only=True, compile_blocking=True)
                warmed_grad_buckets.add(grad_bucket)
            t1 = time.perf_counter()
            pred_key = alphafold_model.prediction_state_lengths(p_states)
            if pred_key not in warmed_pred_shapes:
                for d_rep in design_reps:
                    alphafold_model.predict(p_states, model=d_rep, compile_only=True, compile_blocking=True)
                warmed_pred_shapes.add(pred_key)
            t2 = time.perf_counter()
            val_s = 0.0
            if validation_model is not None:
                from bindcraft import _cuda_batched_val

                v_states = _validation_warmup_states(ds_override, key, 0)
                val_dtype_sig = tuple(
                    (s_name, str(next(iter(s_comp.values())).atoms.dtype), str(next(iter(s_comp.values())).sequence.dtype))
                    for s_name, s_comp in sorted(v_states.items()) if s_comp
                )
                val_batch_cap = _validation_effective_batch_cap(ds_override, validation_model)
                val_batch_entries = []
                for st_name, comp in sorted(v_states.items()):
                    vlen = _cuda_batched_val.resolved_state_padded_length(validation_model, comp)
                    val_batch_entries.append((st_name, vlen, _validation_state_batch_width(val_batch_cap, vlen)))
                val_key = (validation_model.prediction_state_lengths(v_states), val_dtype_sig, tuple(val_batch_entries))
                if val_key not in warmed_val_shapes:
                    for val_rep in val_reps:
                        _log_compile('val_warmup', model=val_rep, key=val_key)
                        _compile_validation_states(validation_model, v_states, val_rep, ds_override, compile_blocking=True)
                    warmed_val_shapes.add(val_key)
                val_s = time.perf_counter() - t2
            mpnn_s = 0.0
            if mpnn_model is not None and seq_candidates > 0:
                decode_states = {n: c for n, c in p_states.items() if n != BINDER_ALONE and n not in detarget_states}
                if decode_states:
                    tied_mode = bool(len(decode_states) > 1 and settings.get('multitarget_tied_redesign', True))
                    t3 = time.perf_counter()
                    if tied_mode:
                        mpnn_model.compile_tied_candidates(decode_states, candidate_count=seq_candidates, compile_blocking=True)
                    else:
                        rotation = tuple(decode_states)
                        assigned = [rotation[i % len(rotation)] for i in range(seq_candidates)]
                        for state_name in rotation:
                            cnt = assigned.count(state_name)
                            if cnt > 0:
                                mpnn_model.compile_candidates({state_name: decode_states[state_name]}, candidate_count=cnt, compile_blocking=True)
                    mpnn_s = time.perf_counter() - t3
            label = f'binder_len={rep_len}' if rep_len is not None else 'scaffold'
            print(f'warmup [{label}]: design_grad={t1 - t0:.1f}s design_pred={t2 - t1:.1f}s val_pred={val_s:.1f}s mpnn={mpnn_s:.1f}s', flush=True)
        print(f'warmup complete in {time.perf_counter() - t_start:.1f}s', flush=True)
        return 0

@dataclass
class CampaignDesignPlan:
    design_settings: object
    subbatch_size: int | None | str
    attention_backend: str
    use_cueq: bool
    use_remat: bool
    length_bucket_size: int
    multi_chain_binders: tuple
    target_pad_length: int
    fast_kernels: bool = True
    variable_length: bool = False
    af2_length_bucket_size: int | None = None

    def _effective_af2_length_bucket(self) -> int:
        return self.length_bucket_size if self.af2_length_bucket_size is None else self.af2_length_bucket_size

    def design_model(self, design_models, af2_weights: str | None, settings: dict) -> AlphaFoldDesignModel:
        return AlphaFoldDesignModel(
            presets=design_models,
            data_dir=af2_weights,
            max_cache_size=16,
            num_recycle=settings.get('design_recycles', DEFAULT_SETTINGS['design_recycles']),
            models=design_models,
            cyclic_offset_mode=resolve_cyclic_offset_mode(settings),
            subbatch_size=self.subbatch_size,
            attention_backend=self.attention_backend,
            use_cueq=self.use_cueq,
            use_remat=self.use_remat,
            length_bucket_size=self._effective_af2_length_bucket(),
            multi_chain_binders=self.multi_chain_binders,
            target_pad_length=self.target_pad_length,
            amino_acid_bias=self.design_settings.binder.amino_acid_bias,
            fast_kernels=self.fast_kernels,
            variable_length=self.variable_length,
            target_chain=self.design_settings.target_chain_prefix,
        )

    def validation_model(self, validation_models, af2_weights: str | None, settings: dict) -> AlphaFoldDesignModel:
        return AlphaFoldDesignModel(
            presets=validation_models,
            data_dir=af2_weights,
            max_cache_size=16,
            num_recycle=settings.get('validation_recycles', 3),
            cyclic_offset_mode=resolve_cyclic_offset_mode(settings),
            subbatch_size=self.subbatch_size,
            attention_backend=self.attention_backend,
            use_cueq=self.use_cueq,
            use_remat=self.use_remat,
            length_bucket_size=self._effective_af2_length_bucket(),
            dropout=False,
            multi_chain_binders=self.multi_chain_binders,
            target_pad_length=self.target_pad_length,
            fast_kernels=self.fast_kernels,
            is_validation=True,
            variable_length=self.variable_length,
            target_chain=self.design_settings.target_chain_prefix,
        )

    def mpnn_model(self, mpnn_weights: str | None, settings: dict) -> ProteinMPNNSequenceModel | None:
        if not mpnn_weights or settings.get('trajectory_only'):
            return None
        return ProteinMPNNSequenceModel(
            data_dir=mpnn_weights,
            max_cache_size=16,
            model_name=settings.get('mpnn_model', 'v_48_020'),
            variant=settings.get('mpnn_variant', 'negative'),
            omitted_amino_acids=self.design_settings.binder.omitted_amino_acids,
            amino_acid_bias=self.design_settings.binder.amino_acid_bias,
            multi_chain_binders=self.multi_chain_binders,
            length_bucket_size=self.length_bucket_size,
            target_pad_length=self.target_pad_length,
        )

def campaign_design_plan(settings: dict) -> CampaignDesignPlan:
    length_bucket_size = campaign_length_bucket(settings)
    af2_bucket_size = af2_length_bucket(settings)
    design_settings = build_design_settings(settings)
    target_lengths = {len(protein) for protein in prepare_targets(design_settings, longest_crop=True).values()}
    target_pad_length = padded_prediction_length(max(target_lengths), length_bucket_size) if len(target_lengths) > 1 else 0
    variable_length = _settings_variable_length(settings) or bool(target_pad_length)
    return CampaignDesignPlan(design_settings=design_settings,
                              subbatch_size=settings.get('subbatch_size', 'auto'),
                              attention_backend=settings.get('attention_backend', 'auto'),
                              use_cueq=bool(settings.get('use_cueq', False)),
                              use_remat=bool(settings.get('use_remat', True)),
                              length_bucket_size=length_bucket_size,
                              multi_chain_binders=(design_settings.binder_chains,) if design_settings.binder.copies > 1 and design_settings.oligomer_tie == 'symmetric' else (),
                              target_pad_length=target_pad_length,
                              fast_kernels=resolve_fast_kernels(settings),
                              variable_length=variable_length,
                              af2_length_bucket_size=af2_bucket_size)

def campaign_design_model(design_plan: CampaignDesignPlan, design_models, af2_weights: str | None, settings: dict) -> AlphaFoldDesignModel:
    return design_plan.design_model(design_models, af2_weights, settings)
