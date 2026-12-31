# Portions Copyright (c) 2026 Martin Pacesa, University of Zurich, and the BindCraft2 contributors (see LICENSES/BindCraft2-SAL.txt).
# Modifications and additions Copyright (c) 2026 Ariax Bio, LLC (see LICENSE).
# SPDX-License-Identifier: LicenseRef-BindCraft2-SAL AND LicenseRef-AriaxBio-SAL-1.2
"""Empirical early-exit trajectory pruning and shadow auditing for TurboCraft2."""
from __future__ import annotations

from bindcraft._engine import metal as metal_engine
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

from bindcraft.settings import (
    DEFAULT_SETTINGS,
    design_stage_rounds,
    requested_preset_names,
    resolve_binder_lengths,
)

EARLY_EXIT_MODES = ('off', 'shadow', 'safe', 'balanced')
DEFAULT_EARLY_EXIT_MODE = 'safe'
EARLY_EXIT_POLICY_VERSION = 'v1'
CALIBRATED_IPTM_FLOOR = 0.70
SHADOW_LOG_FILENAME = 'early_exit_shadow.jsonl'

from bindcraft._engine import bundled_dir
_SHIPPED_SCAFFOLDS_DIR = bundled_dir('scaffolds')
_SHIPPED_SCAFFOLD_FILES = {
    'vhh': 'VHH.cif',
    'scfv': 'scFv.cif',
    'fab': 'Fab.cif',
    'arp': 'ARP.cif',
}
_CALIBRATED_FAMILIES = frozenset({
    'vhh', 'scfv', 'fab', 'arp', 'peptide', 'cyclic_peptide', 'binder',
})
_FT_CALIBRATED_FAMILIES = frozenset({'vhh', 'scfv', 'arp', 'binder'})


@dataclass(frozen=True)
class EarlyExitPolicy:
    mode: str
    modality_family: str
    expected_all_rounds: tuple[int, int, int, int, int] = (50, 25, 45, 5, 15)
    screen_checkpoints: tuple[tuple[int, float], ...] = ()
    screen_gate_threshold: float | None = None
    screen_gate_max_plddt: float | None = None
    refine_max_sr_threshold: float | None = None
    refine_max_sr_max_plddt: float | None = None

    def describe(self) -> str:
        parts = [f'screen@{step}<{thr:g}' for step, thr in self.screen_checkpoints]
        if self.screen_gate_threshold is not None:
            seg = f'screen<{self.screen_gate_threshold:g}'
            if self.screen_gate_max_plddt is not None:
                seg += f'&pLDDT<{self.screen_gate_max_plddt:g}'
            parts.append(seg)
        if self.refine_max_sr_threshold is not None:
            seg = f'refine max(S,R)<{self.refine_max_sr_threshold:g}'
            if self.refine_max_sr_max_plddt is not None:
                seg += f'&pLDDT<{self.refine_max_sr_max_plddt:g}'
            parts.append(seg)
        return f'{self.mode} ({self.modality_family}: {", ".join(parts)})'

    def evaluate_screen_gate(self, stage_metrics: dict[str, float]) -> dict | None:
        if self.screen_gate_threshold is None:
            return None
        iptm = extract_single_target_iptm(stage_metrics)
        if iptm is None or iptm >= self.screen_gate_threshold:
            return None
        if self.screen_gate_max_plddt is not None:
            plddt = extract_single_target_plddt(stage_metrics)
            if plddt is None or plddt >= self.screen_gate_max_plddt:
                return None
            return {
                'stage': 'screen',
                'gate': 'screen_gate',
                'value': iptm,
                'plddt': plddt,
                'threshold': self.screen_gate_threshold,
                'plddt_threshold': self.screen_gate_max_plddt,
                'reason': f'early_exit(screen iptm={iptm:.3f}<{self.screen_gate_threshold:g} & plddt={plddt:.3f}<{self.screen_gate_max_plddt:g})',
            }
        return {
            'stage': 'screen',
            'gate': 'screen_gate',
            'value': iptm,
            'threshold': self.screen_gate_threshold,
            'reason': f'early_exit(screen iptm={iptm:.3f}<{self.screen_gate_threshold:g})',
        }

    def evaluate_refine_gate(self, screen_gate_iptm: float | None, stage_metrics: dict[str, float]) -> dict | None:
        if self.refine_max_sr_threshold is None:
            return None
        if screen_gate_iptm is None or not math.isfinite(screen_gate_iptm):
            return None
        refine_gate_iptm = extract_single_target_iptm(stage_metrics)
        if refine_gate_iptm is None or not math.isfinite(refine_gate_iptm):
            return None
        best_sr = max(screen_gate_iptm, refine_gate_iptm)
        if best_sr >= self.refine_max_sr_threshold:
            return None
        if self.refine_max_sr_max_plddt is not None:
            plddt = extract_single_target_plddt(stage_metrics)
            if plddt is None or plddt >= self.refine_max_sr_max_plddt:
                return None
            return {
                'stage': 'refine',
                'gate': 'refine_gate',
                'value': best_sr,
                'plddt': plddt,
                'threshold': self.refine_max_sr_threshold,
                'plddt_threshold': self.refine_max_sr_max_plddt,
                'reason': f'early_exit(refine max_sr_iptm={best_sr:.3f}<{self.refine_max_sr_threshold:g} & plddt={plddt:.3f}<{self.refine_max_sr_max_plddt:g})',
            }
        return {
            'stage': 'refine',
            'gate': 'refine_gate',
            'value': best_sr,
            'threshold': self.refine_max_sr_threshold,
            'reason': f'early_exit(refine max_sr_iptm={best_sr:.3f}<{self.refine_max_sr_threshold:g})',
        }


@dataclass(frozen=True)
class EarlyExitPlan:
    requested_mode: str
    effective_mode: str
    modality_family: str
    bypass_reason: str = ''
    active_policy: EarlyExitPolicy | None = None
    shadow_policies: tuple[tuple[str, EarlyExitPolicy], ...] = ()

    def describe(self) -> str:
        if self.active_policy is not None:
            return self.active_policy.describe()
        if self.effective_mode == 'shadow' and self.shadow_policies:
            inner = '; '.join(pol.describe() for _, pol in self.shadow_policies)
            return f'shadow ({self.modality_family}: {inner})'
        if self.effective_mode == 'bypassed':
            return f'{self.requested_mode} requested, bypassed ({self.bypass_reason})'
        return self.effective_mode

    def shadow_checkpoint_steps(self) -> tuple[int, ...]:
        steps = {step for _, pol in self.shadow_policies for step, _ in pol.screen_checkpoints}
        return tuple(sorted(steps))


def _fixed_scaffold_policies(family: str) -> dict[tuple[str, str], EarlyExitPolicy]:
    return {
        (family, 'safe'): EarlyExitPolicy(
            mode='safe',
            modality_family=family,
            expected_all_rounds=(50, 25, 45, 5, 15),
            screen_checkpoints=((35, 0.30),),
            refine_max_sr_threshold=0.50,
        ),
        (family, 'balanced'): EarlyExitPolicy(
            mode='balanced',
            modality_family=family,
            expected_all_rounds=(50, 25, 45, 5, 15),
            screen_checkpoints=((35, 0.40),),
            refine_max_sr_threshold=0.55,
        ),
    }


def _peptide_policies(family: str) -> dict[tuple[str, str], EarlyExitPolicy]:
    return {
        (family, 'safe'): EarlyExitPolicy(
            mode='safe',
            modality_family=family,
            expected_all_rounds=(50, 75, 45, 5, 15),
            screen_checkpoints=((35, 0.30),),
            refine_max_sr_threshold=0.55,
        ),
        (family, 'balanced'): EarlyExitPolicy(
            mode='balanced',
            modality_family=family,
            expected_all_rounds=(50, 75, 45, 5, 15),
            screen_checkpoints=((40, 0.42),),
            refine_max_sr_threshold=0.60,
        ),
    }


# Calibrated across 5,747 per-step trajectories (121 campaigns, 21 targets, 757 winners)
# and cross-checked on stage-boundary gates across 30,566 historical trajectories (201 campaigns, 796 winners).
# large_binder (250-600 aa) is excluded after showing 0.00% savings on 6/7 campaigns.
MODALITY_POLICIES: dict[tuple[str, str], EarlyExitPolicy] = {
    **_fixed_scaffold_policies('vhh'),
    **_fixed_scaffold_policies('scfv'),
    **_fixed_scaffold_policies('fab'),
    **_fixed_scaffold_policies('arp'),
    **_peptide_policies('peptide'),
    **_peptide_policies('cyclic_peptide'),
    ('binder', 'safe'): EarlyExitPolicy(
        mode='safe',
        modality_family='binder',
        expected_all_rounds=(50, 25, 45, 5, 15),
        screen_gate_threshold=0.20,
        screen_gate_max_plddt=0.70,
        refine_max_sr_threshold=0.35,
        refine_max_sr_max_plddt=0.70,
    ),
    ('binder', 'balanced'): EarlyExitPolicy(
        mode='balanced',
        modality_family='binder',
        expected_all_rounds=(50, 25, 45, 5, 15),
        screen_gate_threshold=0.20,
        refine_max_sr_threshold=0.40,
    ),
}


def normalize_early_exit_mode(raw) -> str:
    if raw is None or raw is False:
        return 'off'
    if isinstance(raw, bool):
        raise ValueError("early_exit must be one of 'off', 'shadow', 'safe', or 'balanced' (not true)")
    mode = str(raw).strip().lower()
    if mode not in EARLY_EXIT_MODES:
        raise ValueError(f"early_exit must be one of {', '.join(EARLY_EXIT_MODES)}, got {raw!r}")
    return mode


def _weight_enabled(value) -> bool:
    """Return True if a scalar or sampled list/tuple loss weight can activate a feature (fail closed on non-finite)."""
    if value is None:
        return False
    if isinstance(value, (list, tuple)):
        return any(_weight_enabled(item) for item in value)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return True
    return (not math.isfinite(number)) or number != 0.0


def _matches_shipped_scaffold(settings: dict, family: str) -> bool:
    raw = settings.get('binder_scaffold')
    if not raw or family not in _SHIPPED_SCAFFOLD_FILES:
        return False
    expected = (_SHIPPED_SCAFFOLDS_DIR / _SHIPPED_SCAFFOLD_FILES[family]).resolve()
    candidate = Path(str(raw))
    # Resolve the effective scaffold path ONCE: if a local relative file exists (e.g. ./scaffolds/VHH.cif),
    # compare ONLY that effective path and do not silently match the shipped repo file instead.
    if candidate.is_absolute() or candidate.exists():
        effective = candidate
    else:
        effective = _SHIPPED_SCAFFOLDS_DIR.parent / candidate
    try:
        return effective.resolve() == expected
    except OSError:
        return False


def _parsed_lengths(settings: dict) -> tuple[int, int] | None:
    try:
        resolved = resolve_binder_lengths(settings.get('binder_lengths'))
    except (TypeError, ValueError):
        return None
    if resolved:
        return min(resolved), max(resolved)
    return None


def _is_compatible_with_family(settings: dict, family: str) -> bool:
    if int(settings.get('copies', 1) or 1) > 1 or settings.get('weights_multidomain'):
        return False
    has_scaffold = bool(settings.get('binder_scaffold'))
    is_cyclic = bool(settings.get('cyclize_peptide'))
    bounds = _parsed_lengths(settings)

    if family in _SHIPPED_SCAFFOLD_FILES:
        return _matches_shipped_scaffold(settings, family) and not is_cyclic
    if has_scaffold:
        return False
    if family == 'cyclic_peptide':
        return is_cyclic and (bounds is None or (bounds[0] >= 5 and bounds[1] <= 35))
    if is_cyclic:
        return False
    if family == 'peptide':
        return bounds is not None and bounds[0] >= 5 and bounds[1] <= 35
    if family == 'binder':
        return bounds is not None and bounds[0] >= 36 and bounds[1] < 200
    return False


def detect_modality_family(settings: dict) -> str:
    """Resolve modality family from normalized preset identity plus effective settings."""
    if settings.get('modality') is not None:
        names = requested_preset_names(settings, 'modality')
        if len(names) != 1:
            return ','.join(names) or 'custom_unknown'
        mod = names[0].strip().lower()
        if mod not in _CALIBRATED_FAMILIES:
            return mod
        return mod if _is_compatible_with_family(settings, mod) else f'custom_{mod}'

    # Fallback for raw dicts that bypassed load_settings()
    if settings.get('weights_multidomain'):
        return 'multidomain'
    if int(settings.get('copies', 1) or 1) > 1:
        return 'homo_oligomer'
    if settings.get('binder_scaffold'):
        for fam in _SHIPPED_SCAFFOLD_FILES:
            if _matches_shipped_scaffold(settings, fam) and not settings.get('cyclize_peptide'):
                return fam
        return 'custom_scaffold'
    if settings.get('cyclize_peptide'):
        return 'cyclic_peptide' if _is_compatible_with_family(settings, 'cyclic_peptide') else 'custom_cyclic_peptide'
    bounds = _parsed_lengths(settings)
    if bounds is not None:
        lo, hi = bounds
        if lo >= 5 and hi <= 35:
            return 'peptide'
        if lo >= 36 and hi < 200:
            return 'binder'
        if lo >= 200:
            return 'large_binder'
    return 'custom_unknown'


def _single_target_name(settings: dict, prepared_states: tuple) -> str | None:
    if prepared_states and len(prepared_states) == 1:
        return getattr(prepared_states[0], 'name', None)
    targets = settings.get('targets') or []
    if isinstance(targets, list) and len(targets) == 1 and isinstance(targets[0], dict):
        return targets[0].get('name')
    return None


def _acceptance_iptm_threshold(settings: dict, target_name: str | None = None) -> float | None:
    """Return enabled lower-bound acceptance i_pTM threshold, or None when absent/inverted/inapplicable."""
    filters = settings.get('filters')
    if not isinstance(filters, dict):
        return None
    entry = filters.get('i_pTM')
    if not isinstance(entry, dict):
        return None
    if entry.get('higher', True) is not True:
        return None
    params = entry.get('params')
    nested_state = params.get('prediction_state') if isinstance(params, dict) else None
    pred_state = entry['prediction_state'] if 'prediction_state' in entry else nested_state
    if pred_state is not None and target_name is not None and str(pred_state) != str(target_name):
        return None
    thr = entry.get('threshold')
    if thr is None:
        return None
    try:
        val = float(thr)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _final_iptm_threshold(settings: dict) -> float | None:
    raw = settings.get('min_iptm_final', DEFAULT_SETTINGS.get('min_iptm_final', 0.70))
    if raw is None:
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _betasheet_reopt_changes_budget(settings: dict, design_recycles: int) -> bool:
    raw_ref = settings.get('betasheet_reopt_extra_refine_steps')
    extra_ref = int(DEFAULT_SETTINGS['betasheet_reopt_extra_refine_steps'] if raw_ref is None else raw_ref)
    raw_ann = settings.get('betasheet_reopt_extra_anneal_steps')
    extra_ann = int(DEFAULT_SETTINGS['betasheet_reopt_extra_anneal_steps'] if raw_ann is None else raw_ann)
    raw_rec = settings.get('betasheet_reopt_recycles')
    extra_rec = design_recycles if raw_rec is None else int(raw_rec)
    return extra_ref != 0 or extra_ann != 0 or extra_rec != design_recycles


def _has_disordered_target_crop(settings: dict, prepared_states: tuple) -> bool:
    if settings.get('idr_crop_count') or settings.get('crop_fasta_sequence'):
        return True
    if any(getattr(state, 'crop_length_bounds', None) is not None for state in prepared_states):
        return True
    targets = settings.get('targets') or []
    if isinstance(targets, list):
        for target in targets:
            if isinstance(target, dict):
                tpath = str(target.get('target_path') or '').lower()
                if tpath.endswith(('.fasta', '.fa', '.faa')):
                    return True
    return False


def resolve_early_exit_plan(
    settings: dict,
    prepared_states: tuple = (),
    *,
    desperation_rung: int = 0,
    active_autotune: bool = False,
) -> EarlyExitPlan:
    """Resolve full early-exit execution plan (off, shadow, safe, balanced, or bypassed).

    Desperation & hard_target policy:
      - Active at desperation rungs 0 and 1 (hard_target: True only touches validation).
      - Active when users manually configure hard_target: True.
      - Auto-bypassed whenever desperation enters rung >= 2, or whenever
        target_flexibility > 0 or design_recycles != 1.
    """
    from bindcraft.parameter_sweep import parameter_sweep_options

    mode = normalize_early_exit_mode(settings.get('early_exit', DEFAULT_EARLY_EXIT_MODE))
    family = detect_modality_family(settings)
    if mode == 'off':
        return EarlyExitPlan(requested_mode='off', effective_mode='off', modality_family=family)

    def _bypass(reason: str) -> EarlyExitPlan:
        return EarlyExitPlan(
            requested_mode=mode,
            effective_mode='bypassed',
            modality_family=family,
            bypass_reason=reason,
        )

    if desperation_rung >= 2:
        return _bypass(f'desperation rung {desperation_rung} (>= 2)')

    raw_flex = settings.get('target_flexibility', DEFAULT_SETTINGS.get('target_flexibility', 0.0))
    try:
        target_flex = 0.0 if raw_flex is None else float(raw_flex)
    except (TypeError, ValueError):
        return _bypass(f'invalid target_flexibility={raw_flex!r}')
    if not math.isfinite(target_flex) or target_flex != 0.0:
        return _bypass(f'target_flexibility={target_flex:g} (!= 0)')

    raw_recycles = settings.get('design_recycles', DEFAULT_SETTINGS.get('design_recycles', 1))
    design_recycles = 1 if raw_recycles is None else int(raw_recycles)
    if design_recycles != 1:
        return _bypass(f'design_recycles={design_recycles} (!= 1)')

    if settings.get('trajectory_only'):
        return _bypass('trajectory_only mode')
    if parameter_sweep_options(settings) is not None:
        return _bypass('parameter_sweep enabled')
    if settings.get('binder_shapes'):
        return _bypass('manual binder_shapes conformational switching')

    if prepared_states:
        if len(prepared_states) != 1 or getattr(prepared_states[0], 'objective', 'target') != 'target':
            return _bypass('multi-target or detarget campaign')
    else:
        targets = settings.get('targets') or []
        if isinstance(targets, list) and len(targets) != 1:
            return _bypass('multi-target campaign')
        if isinstance(targets, list) and len(targets) == 1 and isinstance(targets[0], dict):
            if targets[0].get('objective', 'target') != 'target':
                return _bypass('detarget campaign')

    if _has_disordered_target_crop(settings, prepared_states):
        return _bypass('disordered/FASTA target cropping')
    if settings.get('weights_induced_fit_interface') or settings.get('weights_fold_switching'):
        return _bypass('induced-fit or fold-switching objective')
    if int(settings.get('copies', 1) or 1) > 1:
        return _bypass('multi-chain oligomer binder')
    if settings.get('large_complex_initialization'):
        return _bypass('large_complex_initialization')
    if active_autotune:
        return _bypass('active autotune overrides')
    if _betasheet_reopt_changes_budget(settings, design_recycles):
        return _bypass('beta-sheet budget reoptimization enabled')
    if _weight_enabled(settings.get('weights_disulfide')):
        return _bypass('disulfide_staple not calibrated')
    if _weight_enabled(settings.get('weights_non_helical')):
        return _bypass('mixed_topology not calibrated')

    target_name = _single_target_name(settings, prepared_states)
    acc_iptm = _acceptance_iptm_threshold(settings, target_name)
    fin_iptm = _final_iptm_threshold(settings)
    if acc_iptm is None or acc_iptm < CALIBRATED_IPTM_FLOOR:
        return _bypass(f'missing or relaxed acceptance i_pTM filter ({acc_iptm})')
    if fin_iptm is None or fin_iptm < CALIBRATED_IPTM_FLOOR:
        return _bypass(f'relaxed final i_pTM filter ({fin_iptm})')

    if settings.get('forced_targeting') and family not in _FT_CALIBRATED_FAMILIES:
        return _bypass(f'forced_targeting not calibrated for {family!r}')

    rounds = design_stage_rounds(settings)
    actual_all_rounds = tuple(int(rounds[stage]) for stage in ('screen', 'refine', 'anneal', 'harden', 'mutate'))
    pol_safe = MODALITY_POLICIES.get((family, 'safe'))
    pol_bal = MODALITY_POLICIES.get((family, 'balanced'))
    selected = (pol_safe or pol_bal) if mode == 'shadow' else MODALITY_POLICIES.get((family, mode))
    if selected is None:
        return _bypass(f'modality {family!r} not calibrated')
    if actual_all_rounds != selected.expected_all_rounds:
        return _bypass(f'custom stage rounds {actual_all_rounds} != calibrated {selected.expected_all_rounds}')

    if mode == 'shadow':
        shadow_pair = tuple((m, p) for m, p in (('safe', pol_safe), ('balanced', pol_bal)) if p is not None)
        return EarlyExitPlan(
            requested_mode='shadow',
            effective_mode='shadow',
            modality_family=family,
            shadow_policies=shadow_pair,
        )
    return EarlyExitPlan(
        requested_mode=mode,
        effective_mode=mode,
        modality_family=family,
        active_policy=selected,
    )


def evaluate_policy_shadow(
    policy: EarlyExitPolicy,
    screen_checkpoints: dict[int, float | None],
    screen_metrics: dict[str, float],
    refine_metrics: dict[str, float] | None,
    *,
    stock_screen_passed: bool = True,
    stock_refine_passed: bool = True,
) -> dict:
    """Evaluate the first hypothetical exit triggered by `policy` on full-precision measurements.

    Mid-screen checkpoints are evaluated regardless of later stock filter failure;
    boundary gates only apply when the corresponding stock stage actually passed.
    """
    for cp_step, cp_thr in policy.screen_checkpoints:
        val = screen_checkpoints.get(cp_step)
        if val is not None and math.isfinite(val) and val < cp_thr:
            return {
                'triggered': True,
                'stage': 'screen',
                'gate': f'screen@{cp_step}',
                'value': val,
                'threshold': cp_thr,
                'reason': f'early_exit(screen@{cp_step} max_iptm={val:.3f}<{cp_thr:g})',
            }
    if stock_screen_passed and screen_metrics:
        s_hit = policy.evaluate_screen_gate(screen_metrics)
        if s_hit is not None:
            return {'triggered': True, **s_hit}
    if stock_screen_passed and stock_refine_passed and refine_metrics:
        screen_iptm = extract_single_target_iptm(screen_metrics)
        r_hit = policy.evaluate_refine_gate(screen_iptm, refine_metrics)
        if r_hit is not None:
            return {'triggered': True, **r_hit}
    return {
        'triggered': False,
        'stage': None,
        'gate': None,
        'value': None,
        'threshold': None,
        'reason': None,
    }


def append_shadow_record(project_folder: str, record: dict) -> str:
    """Atomically append one strict JSONL record to `<project_folder>/early_exit_shadow.jsonl`."""
    os.makedirs(project_folder, exist_ok=True)
    path = os.path.join(project_folder, SHADOW_LOG_FILENAME)
    line = json.dumps(record, sort_keys=False, allow_nan=False) + '\n'
    try:
        import fcntl
    except ImportError:
        fcntl = None
    with open(path, 'a', encoding='utf-8') as handle:
        if fcntl is not None:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            handle.write(line)
            handle.flush()
        finally:
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    return path


def _extract_single_target_metric(metrics: dict[str, float], metric_name: str) -> float | None:
    if not metrics:
        return None
    prefix = f'{metric_name}.'
    for key, val in metrics.items():
        if key == metric_name or key.startswith(prefix):
            try:
                fval = float(val)
            except (TypeError, ValueError):
                return None
            return fval if math.isfinite(fval) else None
    return None


def extract_single_target_iptm(metrics: dict[str, float]) -> float | None:
    """Extract finite scalar i_pTM from judge_stage or validation metrics for a single-target run."""
    return _extract_single_target_metric(metrics, 'i_pTM')


def should_evaluate_early_exit_synchronously() -> bool:
    """Return True on synchronous backends (Apple Silicon Metal) where 1-step pipeline lag wastes a full step."""
    return metal_engine.is_metal_backend()


def extract_single_target_plddt(metrics: dict[str, float]) -> float | None:
    """Extract finite scalar binder pLDDT from judge_stage metrics for a single-target run."""
    return _extract_single_target_metric(metrics, 'pLDDT')
