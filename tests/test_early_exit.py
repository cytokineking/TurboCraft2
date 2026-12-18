"""Tests for empirical early-exit trajectory pruning (default safe)."""
from types import SimpleNamespace
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from bindcraft import cli
from bindcraft.af import accel
from bindcraft.design_identity import design_setting_values, hash_values
from bindcraft.early_exit import (
    EARLY_EXIT_POLICY_VERSION,
    append_shadow_record,
    detect_modality_family,
    evaluate_policy_shadow,
    normalize_early_exit_mode,
    resolve_early_exit_plan,
)
from bindcraft.parameter_sweep import autotune_review, stage_loss_thirds
from bindcraft.settings import load_settings
from bindcraft.trajectory import run_gradient_design_stage


def resolve_early_exit_policy(settings, prepared_states=(), *, desperation_rung=0, active_autotune=False):
    plan = resolve_early_exit_plan(
        settings,
        prepared_states,
        desperation_rung=desperation_rung,
        active_autotune=active_autotune,
    )
    if plan.active_policy is not None:
        return plan.active_policy, 'active'
    if plan.effective_mode in ('off', 'shadow'):
        return None, plan.effective_mode
    return None, plan.bypass_reason


def _vhh_settings(**extra):
    base = {
        'modality': 'VHH',
        'targets': [{'name': 'pdl1_igv', 'target_path': 'dummy.pdb', 'chains': 'A'}],
        'early_exit': 'balanced',
    }
    base.update(extra)
    return load_settings(base)


def test_cli_and_settings_parsing():
    paths, assigns = cli.split_campaign_presets(['campaign.json', '--modality', 'VHH', '--early-exit', 'balanced'])
    assert paths == ['campaign.json']
    assert 'early_exit="balanced"' in assigns

    paths2, assigns2 = cli.split_campaign_presets(['campaign.json', '--early-exit=safe'])
    assert paths2 == ['campaign.json']
    assert 'early_exit="safe"' in assigns2

    assert normalize_early_exit_mode(None) == 'off'
    assert normalize_early_exit_mode(False) == 'off'
    assert normalize_early_exit_mode('shadow') == 'shadow'
    assert normalize_early_exit_mode('SAFE') == 'safe'
    assert normalize_early_exit_mode('balanced') == 'balanced'
    paths3, assigns3 = cli.split_campaign_presets(['campaign.json', '--early-exit', 'shadow'])
    assert paths3 == ['campaign.json']
    assert 'early_exit="shadow"' in assigns3
    with pytest.raises(ValueError):
        normalize_early_exit_mode(True)
    with pytest.raises(ValueError):
        normalize_early_exit_mode('aggressive')
    with pytest.raises(ValueError):
        _vhh_settings(early_exit='bogus')


def test_design_identity_hash_unchanged_by_early_exit():
    s_default = load_settings({'modality': 'VHH', 'targets': [{'name': 'pdl1_igv', 'target_path': 'dummy.pdb', 'chains': 'A'}]})
    assert s_default['early_exit'] == 'safe'
    pol_def, reason_def = resolve_early_exit_policy(s_default)
    assert pol_def is not None and pol_def.mode == 'safe' and reason_def == 'active'
    s_bench = load_settings({'core': 'benchmark', 'modality': 'VHH', 'targets': [{'name': 'pdl1_igv', 'target_path': 'dummy.pdb', 'chains': 'A'}]})
    assert s_bench['early_exit'] == 'off'
    assert resolve_early_exit_policy(s_bench) == (None, 'off')
    s_off = _vhh_settings(early_exit='off')
    s_shd = _vhh_settings(early_exit='shadow')
    s_safe = _vhh_settings(early_exit='safe')
    s_bal = _vhh_settings(early_exit='balanced')
    h0 = hash_values(design_setting_values(s_default))
    assert hash_values(design_setting_values(s_off)) == h0
    assert hash_values(design_setting_values(s_shd)) == h0
    assert hash_values(design_setting_values(s_safe)) == h0
    assert hash_values(design_setting_values(s_bal)) == h0


def test_campaign_header_reports_early_exit_status():
    from bindcraft.campaign_log import campaign_header
    s_vhh = _vhh_settings(early_exit='balanced')
    hdr_vhh = '\n'.join(campaign_header('test_vhh', s_vhh, {'pdl1_igv': {'binder': 125, 'target_pdl1_igv': 115}}, {}))
    assert 'early_exit balanced (vhh: screen@35<0.4, refine max(S,R)<0.55)' in hdr_vhh

    s_scfv = load_settings({'modality': 'scFv', 'targets': [{'name': 'p', 'target_path': 'x.pdb', 'chains': 'A'}], 'early_exit': 'balanced'})
    hdr_scfv = '\n'.join(campaign_header('test_scfv', s_scfv, {'p': {'binder': 225, 'target_p': 115}}, {}))
    assert 'early_exit balanced (scfv: screen@35<0.4, refine max(S,R)<0.55)' in hdr_scfv

    s_md = load_settings({'modality': 'multidomain', 'targets': [{'name': 'p', 'target_path': 'x.pdb', 'chains': 'A'}], 'early_exit': 'balanced'})
    hdr_md = '\n'.join(campaign_header('test_md', s_md, {'p': {'binder': 200, 'target_p': 115}}, {}))
    assert 'early_exit balanced requested, bypassed' in hdr_md

    s_off = _vhh_settings(early_exit='off')
    hdr_off = '\n'.join(campaign_header('test_off', s_off, {'pdl1_igv': {'binder': 125, 'target_pdl1_igv': 115}}, {}))
    assert 'early_exit' not in hdr_off


def test_desperation_rungs_and_hard_target_policy():
    # Rung 0 (default desperation=True) -> ACTIVE
    s = _vhh_settings(desperation=True, early_exit='balanced')
    pol, reason = resolve_early_exit_policy(s, desperation_rung=0)
    assert pol is not None and reason == 'active'
    assert pol.screen_checkpoints == ((35, 0.40),)
    assert pol.refine_max_sr_threshold == 0.55

    # Rung 1 (hard_target: True only) -> ACTIVE
    s_r1 = _vhh_settings(desperation=True, hard_target=True, early_exit='balanced')
    pol_r1, reason_r1 = resolve_early_exit_policy(s_r1, desperation_rung=1)
    assert pol_r1 is not None and reason_r1 == 'active'

    # Manual hard_target: True at rung 0 -> ACTIVE
    s_ht = _vhh_settings(desperation=False, hard_target=True, early_exit='safe')
    pol_ht, reason_ht = resolve_early_exit_policy(s_ht, desperation_rung=0)
    assert pol_ht is not None and reason_ht == 'active'
    assert pol_ht.screen_checkpoints == ((35, 0.30),)
    assert pol_ht.refine_max_sr_threshold == 0.50

    # Rung 2+ -> BYPASSED
    for rung in (2, 3, 4, 5, 6, 7):
        pol_rx, reason_rx = resolve_early_exit_policy(s, desperation_rung=rung)
        assert pol_rx is None
        assert f'rung {rung}' in reason_rx

    # Manual target_flexibility > 0 -> BYPASSED
    pol_tf, reason_tf = resolve_early_exit_policy(_vhh_settings(target_flexibility=0.25))
    assert pol_tf is None and 'target_flexibility' in reason_tf

    # Manual design_recycles != 1 -> BYPASSED
    pol_dr, reason_dr = resolve_early_exit_policy(_vhh_settings(design_recycles=3))
    assert pol_dr is None and 'design_recycles' in reason_dr


def test_eligibility_guards_and_modalities():
    # Stock VHH with autotune=True (no active overrides), hotspots, humanize -> ACTIVE
    s_hs = _vhh_settings(autotune=True, humanize=True, targets=[{'name': 'p', 'target_path': 'x.pdb', 'chains': 'A', 'hotspots': '54,56'}])
    pol, _ = resolve_early_exit_policy(s_hs, active_autotune=False)
    assert pol is not None

    # Active autotune override -> BYPASSED
    pol_at, r_at = resolve_early_exit_policy(s_hs, active_autotune=True)
    assert pol_at is None and 'autotune' in r_at

    # Forced targeting -> ACTIVE only for modalities with >= 2 productive FT targets
    for mod in ('VHH', 'scFv', 'ARP', 'binder'):
        s_ft = load_settings({
            'modality': mod,
            'targets': [{'name': 'p', 'target_path': 'x.pdb', 'chains': 'A', 'hotspots': '54,56'}],
            'forced_targeting': True,
            'early_exit': 'balanced',
        })
        pol_ft, r_ft = resolve_early_exit_policy(s_ft)
        assert pol_ft is not None and r_ft == 'active'

    # Forced targeting -> BYPASSED for Fab, peptide, cyclic_peptide (single-target FT data / near-zero savings)
    for mod in ('Fab', 'peptide', 'cyclic_peptide'):
        s_ft = load_settings({
            'modality': mod,
            'targets': [{'name': 'p', 'target_path': 'x.pdb', 'chains': 'A', 'hotspots': '54,56'}],
            'forced_targeting': True,
            'early_exit': 'balanced',
        })
        pol_ft, r_ft = resolve_early_exit_policy(s_ft)
        assert pol_ft is None and 'forced_targeting' in r_ft

    # Multi-target -> BYPASSED
    pol_mt, r_mt = resolve_early_exit_policy(_vhh_settings(targets=[
        {'name': 't1', 'target_path': 'a.pdb', 'chains': 'A'},
        {'name': 't2', 'target_path': 'b.pdb', 'chains': 'A'},
    ]))
    assert pol_mt is None and 'multi-target' in r_mt

    # Relaxed acceptance or final i_pTM -> BYPASSED
    pol_rf, _ = resolve_early_exit_policy(_vhh_settings(min_iptm_final=0.5))
    assert pol_rf is None
    pol_ra, _ = resolve_early_exit_policy(_vhh_settings(filters={'i_pTM': {'threshold': 0.5, 'higher': True}}))
    assert pol_ra is None
    pol_rn, _ = resolve_early_exit_policy(_vhh_settings(filters={'i_pTM': {'threshold': None, 'higher': True}}))
    assert pol_rn is None

    # Custom stage rounds / beta-sheet expansion -> BYPASSED
    pol_cs, _ = resolve_early_exit_policy(_vhh_settings(screen_steps=60))
    assert pol_cs is None
    pol_bs, _ = resolve_early_exit_policy(_vhh_settings(betasheet_reopt_extra_anneal_steps=10))
    assert pol_bs is None

    # All 7 calibrated modalities resolve cleanly in both safe and balanced modes
    expected = {
        'VHH':            ('vhh',            (50, 25, 45), ((35, 0.30),), ((35, 0.40),), 0.50, 0.55),
        'scFv':           ('scfv',           (50, 25, 45), ((35, 0.30),), ((35, 0.40),), 0.50, 0.55),
        'Fab':            ('fab',            (50, 25, 45), ((35, 0.30),), ((35, 0.40),), 0.50, 0.55),
        'ARP':            ('arp',            (50, 25, 45), ((35, 0.30),), ((35, 0.40),), 0.50, 0.55),
        'binder':         ('binder',         (50, 25, 45), (),            (),            0.35, 0.40),
        'peptide':        ('peptide',        (50, 75, 45), ((35, 0.30),), ((40, 0.42),), 0.55, 0.60),
        'cyclic_peptide': ('cyclic_peptide', (50, 75, 45), ((35, 0.30),), ((40, 0.42),), 0.55, 0.60),
    }
    for mod, (fam, rounds, safe_cps, bal_cps, safe_g, bal_g) in expected.items():
        s_safe = load_settings({'modality': mod, 'targets': [{'name': 't', 'target_path': 'x.pdb', 'chains': 'A'}], 'early_exit': 'safe'})
        s_bal = load_settings({'modality': mod, 'targets': [{'name': 't', 'target_path': 'x.pdb', 'chains': 'A'}], 'early_exit': 'balanced'})
        assert detect_modality_family(s_safe) == fam
        p_safe, r_safe = resolve_early_exit_policy(s_safe)
        p_bal, r_bal = resolve_early_exit_policy(s_bal)
        assert p_safe is not None and r_safe == 'active'
        assert p_bal is not None and r_bal == 'active'
        assert p_safe.expected_all_rounds[:3] == rounds
        assert p_safe.screen_checkpoints == safe_cps
        assert p_safe.refine_max_sr_threshold == safe_g
        assert p_bal.screen_checkpoints == bal_cps
        assert p_bal.refine_max_sr_threshold == bal_g

    # Uncalibrated modalities (including large_binder after Wave 2+3 showed 0.00% savings on 6/7 campaigns) remain bypassed
    for mod in ('large_binder', 'fold_switch', 'homo_oligomer', 'induced_fit', 'multidomain'):
        sm = load_settings({'modality': mod, 'targets': [{'name': 't', 'target_path': 'x.pdb', 'chains': 'A'}], 'early_exit': 'balanced'})
        pm, rm = resolve_early_exit_policy(sm)
        assert pm is None and rm != 'active'


def test_binder_safe_plddt_guarded_boundary_gates():
    s_safe = load_settings({'modality': 'binder', 'targets': [{'name': 't', 'target_path': 'x.pdb', 'chains': 'A'}], 'early_exit': 'safe'})
    pol, reason = resolve_early_exit_policy(s_safe)
    assert pol is not None and reason == 'active'
    assert 'pLDDT<0.7' in pol.describe()

    # Prunes when BOTH i_pTM and pLDDT are below threshold
    assert pol.evaluate_screen_gate({'i_pTM': 0.15, 'pLDDT': 0.65}) is not None
    assert pol.evaluate_refine_gate(0.25, {'i_pTM': 0.30, 'pLDDT': 0.68}) is not None

    # Preserves well-folded late-docking outliers (reproducing real S=0.10, Ps=0.77, R=0.09, Pr=0.78 winners!)
    assert pol.evaluate_screen_gate({'i_pTM': 0.10, 'pLDDT': 0.77}) is None
    assert pol.evaluate_refine_gate(0.10, {'i_pTM': 0.09, 'pLDDT': 0.78}) is None

    # Preserves refine if screen_gate_iptm >= 0.35 even when refine drops (max(S, R) protection)
    assert pol.evaluate_refine_gate(0.60, {'i_pTM': 0.20, 'pLDDT': 0.60}) is None

    # Fail-safe when pLDDT metric is absent or non-finite
    assert pol.evaluate_screen_gate({'i_pTM': 0.10}) is None
    assert pol.evaluate_screen_gate({'i_pTM': 0.10, 'pLDDT': float('nan')}) is None
    assert pol.evaluate_refine_gate(0.10, {'i_pTM': 0.10}) is None


class _FakePred:
    def __init__(self, iptm_val, tag):
        self.metrics = {'iptm': jnp.asarray(iptm_val, dtype=jnp.float32)}
        self.tag = tag
        self.materialized = False

    def materialize(self):
        self.materialized = True
        return self


class _FakeSchedule:
    def __init__(self, total_steps):
        self.total_steps = total_steps
        self.completed_sequence_updates = 0
        self.merged_target_gradients = False

    def is_complete(self, _preds):
        return self.completed_sequence_updates >= self.total_steps

    def select_protein_states(self, states, _preds):
        return states

    def should_update_sequence(self, _states, _preds, _grads):
        return True

    def record_sequence_update(self):
        self.completed_sequence_updates += 1


class _FakeOpt:
    def __init__(self):
        self.sequence_update_count = 0
        self.optimizer_state = 0

    def sequence_parameters(self):
        return (0.5, 0.0, 1.0, 1.0)

    def update_sequence(self, states, _grads):
        self.sequence_update_count += 1
        self.optimizer_state += 1
        return {'complex': {'binder': states['complex']['binder'] + 1}}


class _FakeModel:
    def __init__(self, iptm_series, loss_series):
        self.iptm_series = iptm_series
        self.loss_series = loss_series
        self.calls = 0
        self.key = jax.random.PRNGKey(0)

    def sequence_gradients(self, states, losses, **_kw):
        idx = self.calls
        self.calls += 1
        ip = self.iptm_series[min(idx, len(self.iptm_series) - 1)]
        lv = self.loss_series[min(idx, len(self.loss_series) - 1)]
        return {'complex': _FakePred(ip, idx)}, {'binder': jnp.asarray(1.0)}, jnp.asarray(lv, dtype=jnp.float32)


class _DummyFixedSchedule(_FakeSchedule):
    pass


def test_gradient_stage_early_exit_async_and_sync_parity(monkeypatch):
    from bindcraft import trajectory as traj_mod

    monkeypatch.setattr(traj_mod, 'FixedTargetSchedule', _DummyFixedSchedule)
    monkeypatch.setattr(traj_mod, 'transfer_binder_sequences', lambda states, updated: updated)
    monkeypatch.setattr(traj_mod, 'losses_for_active_states', lambda losses, _states: losses)

    # 1. Surviving trajectory with a severe single-step blip at step 20 (after peaking at 0.35 on step 12)
    iptms_survive = [0.10] * 50
    iptms_survive[11] = 0.35   # step 12 peak -> survives @20<0.18
    iptms_survive[19] = 0.05   # step 20 blip -> MUST NOT false-kill!
    iptms_survive[29] = 0.52   # step 30 peak -> survives @32<0.45
    iptms_survive[31] = 0.08   # step 32 blip -> MUST NOT false-kill!
    losses_survive = [1.0 - 0.01 * i for i in range(50)]

    for fast_on in (False, True):
        monkeypatch.setattr(accel, 'fast_kernels_enabled', lambda v=fast_on: v)
        out_ee = {}
        m_off = _FakeModel(iptms_survive, losses_survive)
        s_off, p_off = run_gradient_design_stage(
            {'complex': {'binder': 0}}, m_off, {}, _FakeOpt(), _DummyFixedSchedule(50),
        )
        m_on = _FakeModel(iptms_survive, losses_survive)
        s_on, p_on = run_gradient_design_stage(
            {'complex': {'binder': 0}}, m_on, {}, _FakeOpt(), _DummyFixedSchedule(50),
            early_exit_checkpoints=((20, 0.18), (32, 0.45)),
            early_exit_outcome=out_ee,
        )
        assert not out_ee.get('triggered')
        assert m_on.calls == 50
        assert s_on == s_off
        assert p_on['complex'].tag == p_off['complex'].tag

    # 2. Dead trajectory pruned at @20 in both sync and async (at most 1 speculative step in async)
    iptms_dead = [0.12] * 50
    losses_dead = [1.0] * 50
    for fast_on, max_calls in ((False, 20), (True, 21)):
        monkeypatch.setattr(accel, 'fast_kernels_enabled', lambda v=fast_on: v)
        out_ee = {}
        m_dead = _FakeModel(iptms_dead, losses_dead)
        run_gradient_design_stage(
            {'complex': {'binder': 0}}, m_dead, {}, _FakeOpt(), _DummyFixedSchedule(50),
            early_exit_checkpoints=((20, 0.18), (32, 0.45)),
            early_exit_outcome=out_ee,
        )
        assert out_ee.get('triggered') is True
        assert out_ee['checkpoint'] == 20
        assert out_ee['max_iptm'] == pytest.approx(0.12, abs=1e-5)
        assert m_dead.calls == max_calls

    # 3. Missing/non-finite iptm never false-kills
    iptms_nan = [float('nan')] * 50
    monkeypatch.setattr(accel, 'fast_kernels_enabled', lambda: True)
    out_nan = {}
    m_nan = _FakeModel(iptms_nan, losses_dead)
    run_gradient_design_stage(
        {'complex': {'binder': 0}}, m_nan, {}, _FakeOpt(), _DummyFixedSchedule(50),
        early_exit_checkpoints=((20, 0.18),),
        early_exit_outcome=out_nan,
    )
    assert not out_nan.get('triggered')
    assert m_nan.calls == 50


def test_stage_loss_thirds_ignores_early_exited_truncated_screen():
    rows_20 = [{'phase': 'screen', 't.iptm_loss': 0.5} for _ in range(20)]
    rows_50 = [{'phase': 'screen', 't.iptm_loss': 0.5} for _ in range(50)]
    assert stage_loss_thirds(rows_20, 'screen', frozenset({'iptm_loss'}), {}, expected_rounds=50) is None
    assert stage_loss_thirds(rows_50, 'screen', frozenset({'iptm_loss'}), {}, expected_rounds=50) == (0.5, 0.5, 0.5)


def test_p1_desperation_rung1_stays_active_with_campaign_logic(tmp_path):
    """Regression: desperation rung 1 (hard_target: True) must NOT trigger active_autotune bypass."""
    import csv
    from bindcraft.campaign_output import TRAJECTORY_STAGE, stage_table
    from bindcraft.desperation import desperate_settings_with_rung
    from bindcraft.parameter_sweep import autotuned_stamp

    s = _vhh_settings(desperation=True, desperation_trajectories=5, early_exit='balanced')
    tcsv = stage_table(str(tmp_path), TRAJECTORY_STAGE)
    import os
    os.makedirs(os.path.dirname(tcsv), exist_ok=True)

    def _write_rows(n):
        with open(tcsv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['design', 'hash', 'terminated'])
            w.writeheader()
            for i in range(n):
                w.writerow({'design': f'd{i}', 'hash': f'h{i}', 'terminated': 'screen'})

    # Rung 0 (4 fruitless < 5): active
    _write_rows(4)
    active_at0 = bool(autotuned_stamp(s, s))
    tuned0, warn0, rung0 = desperate_settings_with_rung(s, str(tmp_path))
    assert rung0 == 0 and not warn0 and not active_at0
    pol0, r0 = resolve_early_exit_policy(tuned0, desperation_rung=rung0, active_autotune=active_at0)
    assert pol0 is not None and r0 == 'active'

    # Rung 1 (5 fruitless -> hard_target: True): active_autotune computed BEFORE desperation stays False -> ACTIVE!
    _write_rows(5)
    active_at1 = bool(autotuned_stamp(s, s))
    tuned1, warn1, rung1 = desperate_settings_with_rung(s, str(tmp_path))
    assert rung1 == 1 and tuned1['hard_target'] is True and 'rung 1' in warn1
    assert active_at1 is False
    pol1, r1 = resolve_early_exit_policy(tuned1, desperation_rung=rung1, active_autotune=active_at1)
    assert pol1 is not None and r1 == 'active'

    # Rung 2 (55 fruitless -> target_flexibility=0.5): BYPASSED!
    _write_rows(55)
    tuned2, warn2, rung2 = desperate_settings_with_rung(s, str(tmp_path))
    assert rung2 == 2 and 'rung 2' in warn2
    pol2, r2 = resolve_early_exit_policy(tuned2, desperation_rung=rung2, active_autotune=False)
    assert pol2 is None and 'rung 2' in r2


def test_p1_eligibility_guard_edge_cases():
    # design_recycles=0 must NOT silently coerce to 1
    pol, reason = resolve_early_exit_policy(_vhh_settings(design_recycles=0))
    assert pol is None and 'design_recycles=0' in reason

    # filters=None must bypass (not default to 0.70)
    pol, reason = resolve_early_exit_policy(_vhh_settings(filters=None))
    assert pol is None and 'acceptance i_pTM' in reason

    # filters.i_pTM.higher=False is an upper bound, not lower bound -> bypass
    pol, reason = resolve_early_exit_policy(_vhh_settings(filters={'i_pTM': {'threshold': 0.7, 'higher': False}}))
    assert pol is None and 'acceptance i_pTM' in reason

    # Manual conformational switching, parameter_sweep, trajectory_only -> bypass
    pol, reason = resolve_early_exit_policy(_vhh_settings(binder_shapes=[['A']]))
    assert pol is None and 'binder_shapes' in reason
    pol, reason = resolve_early_exit_policy(_vhh_settings(parameter_sweep={'weights_iptm_loss': [0.1, 0.2]}))
    assert pol is None and 'parameter_sweep' in reason
    pol, reason = resolve_early_exit_policy(_vhh_settings(trajectory_only=True))
    assert pol is None and 'trajectory_only' in reason

    # Custom harden/mutate budgets -> bypass
    pol, reason = resolve_early_exit_policy(_vhh_settings(harden_steps=10))
    assert pol is None and 'stage rounds' in reason
    pol, reason = resolve_early_exit_policy(_vhh_settings(mutate_steps=25))
    assert pol is None and 'stage rounds' in reason

    # Custom non-shipped scaffold or incompatible modality/length override -> bypass
    s_custom_scaf = _vhh_settings(binder_scaffold='custom/my_VHH_clone.cif')
    assert detect_modality_family(s_custom_scaf) == 'custom_vhh'
    pol, _ = resolve_early_exit_policy(s_custom_scaf)
    assert pol is None

    s_span = load_settings({'modality': 'binder', 'binder_lengths': [60, 260], 'targets': [{'name': 't', 'target_path': 'x.pdb', 'chains': 'A'}], 'early_exit': 'balanced'})
    assert detect_modality_family(s_span) == 'custom_binder'
    assert resolve_early_exit_policy(s_span)[0] is None


def test_p2_fail_open_on_incomplete_metrics(monkeypatch):
    from bindcraft import trajectory as traj_mod

    # 1. Refine gate requires BOTH finite screen_gate_iptm and refine_gate_iptm
    pol, _ = resolve_early_exit_policy(_vhh_settings(early_exit='balanced'))
    assert pol is not None
    assert pol.evaluate_refine_gate(None, {'i_pTM': 0.40}) is None
    assert pol.evaluate_refine_gate(0.40, {}) is None
    assert pol.evaluate_refine_gate(float('nan'), {'i_pTM': 0.40}) is None
    assert pol.evaluate_refine_gate(0.40, {'i_pTM': float('nan')}) is None
    assert pol.evaluate_refine_gate(0.40, {'i_pTM': 0.45}) is not None

    # 2. Partial NaN inside screen steps 1..20 must fail open (bypass checkpoint)
    monkeypatch.setattr(traj_mod, 'FixedTargetSchedule', _DummyFixedSchedule)
    monkeypatch.setattr(traj_mod, 'transfer_binder_sequences', lambda states, updated: updated)
    monkeypatch.setattr(traj_mod, 'losses_for_active_states', lambda losses, _states: losses)
    iptms_partial_nan = [0.10] * 50
    iptms_partial_nan[4] = float('nan')
    losses_ok = [1.0] * 50
    for fast_on in (False, True):
        monkeypatch.setattr(accel, 'fast_kernels_enabled', lambda v=fast_on: v)
        out_ee = {}
        m = _FakeModel(iptms_partial_nan, losses_ok)
        run_gradient_design_stage(
            {'complex': {'binder': 0}}, m, {}, _FakeOpt(), _DummyFixedSchedule(50),
            early_exit_checkpoints=((20, 0.18), (32, 0.45)),
            early_exit_outcome=out_ee,
        )
        assert not out_ee.get('triggered')
        assert m.calls == 50


def test_shadow_mode_full_precision_zero_per_step_sync_and_jsonl(monkeypatch, tmp_path):
    import json
    from bindcraft import trajectory as traj_mod
    from bindcraft.campaign_log import campaign_header

    s_shd = _vhh_settings(early_exit='shadow')
    plan = resolve_early_exit_plan(s_shd)
    assert plan.effective_mode == 'shadow'
    assert plan.active_policy is None
    assert dict(plan.shadow_policies).keys() == {'safe', 'balanced'}
    assert plan.shadow_checkpoint_steps() == (35,)
    hdr = '\n'.join(campaign_header('test_shd', s_shd, {'pdl1_igv': {'binder': 125, 'target_pdl1_igv': 115}}, {}))
    assert 'early_exit shadow (vhh:' in hdr

    # Full-precision value 0.3991 (< 0.40 balanced @35, >= 0.30 safe @35) that 2-decimal rounding would turn into 0.40!
    monkeypatch.setattr(traj_mod, 'FixedTargetSchedule', _DummyFixedSchedule)
    monkeypatch.setattr(traj_mod, 'transfer_binder_sequences', lambda states, updated: updated)
    monkeypatch.setattr(traj_mod, 'losses_for_active_states', lambda losses, _states: losses)
    iptms = [0.22] * 50
    iptms[28] = 0.3991
    losses = [1.0 - 0.01 * i for i in range(50)]

    real_device_get = jax.device_get
    for fast_on in (False, True):
        monkeypatch.setattr(accel, 'fast_kernels_enabled', lambda v=fast_on: v)
        calls = {'n': 0}
        def _counting_device_get(x):
            calls['n'] += 1
            return real_device_get(x)
        monkeypatch.setattr(jax, 'device_get', _counting_device_get)
        shadow_vals = {}
        m = _FakeModel(iptms, losses)
        run_gradient_design_stage(
            {'complex': {'binder': 0}}, m, {}, _FakeOpt(), _DummyFixedSchedule(50),
            shadow_checkpoint_steps=plan.shadow_checkpoint_steps(),
            shadow_checkpoint_values=shadow_vals,
        )
        assert m.calls == 50
        assert calls['n'] == 1  # single end-of-stage batched device_get, zero per-step sync!
        assert shadow_vals[35] == pytest.approx(0.3991, abs=1e-5)

        pol_map = dict(plan.shadow_policies)
        dec_safe = evaluate_policy_shadow(pol_map['safe'], shadow_vals, {'i_pTM': 0.52}, {'i_pTM': 0.56})
        dec_bal = evaluate_policy_shadow(pol_map['balanced'], shadow_vals, {'i_pTM': 0.52}, {'i_pTM': 0.56})
        assert dec_safe['triggered'] is False
        assert dec_bal['triggered'] is True
        assert dec_bal['gate'] == 'screen@35'
        assert dec_bal['value'] == pytest.approx(0.3991, abs=1e-5)

    p = append_shadow_record(str(tmp_path), {'design': 'd1', 'hash': 'abc', 'shadow': {'safe': False}})
    lines = open(p, encoding='utf-8').read().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])['hash'] == 'abc'


def test_p1_autotune_excludes_empirical_full_length_exits_and_preserves_off(monkeypatch, tmp_path):
    from bindcraft import parameter_sweep as ps

    # Peptide has explicit refine_steps=75 (eligible for autotune stage adjustment)
    s_pep = load_settings({
        'modality': 'peptide',
        'targets': [{'name': 't', 'target_path': 'x.pdb', 'chains': 'A'}],
        'autotune': True,
        'autotune_loss_weights': False,
    })

    # 10 trajectories: 7 full-length refine empirical exits + 3 normal passing runs.
    # Without excluding empirical exits, 7/10 rejections (>50%) would push refine_steps 75 -> 90!
    traj_rows = []
    for i in range(10):
        is_ee = i < 7
        traj_rows.append({
            'design': f'd{i}',
            'terminated': 'refine' if is_ee else '',
            'early_exit_effective': 'balanced',
            'early_exit_gate': 'refine_gate' if is_ee else '',
        })

    # Flat/slightly descending loss rows for 75 refine steps (so only rejection rate could increase refine_steps)
    def _fake_recorded(_folder, _design):
        return [{'phase': 'refine', 't.iptm_loss': 0.50 - 0.001 * k} for k in range(75)] + [
            {'phase': 'screen', 't.iptm_loss': 0.80 - 0.002 * k} for k in range(50)
        ]

    monkeypatch.setattr(ps, 'recorded_trajectory_rows', _fake_recorded)
    record = {'reviewed': 0, 'accepted': 0, 'loss': None, 'overrides': {}, 'restores': {}, 'alternating': False}
    new_rec, _report = autotune_review(s_pep, str(tmp_path), record, traj_rows, accepted_designs=0)
    assert 'refine_steps' not in new_rec['overrides']

    # Conversely, in normal `off` mode (no early_exit_gate), incomplete histories (e.g. 60/75 rows)
    # still preserve legacy behavior (not dropped by expected_rounds).
    off_rows = [{'design': f'off{i}', 'terminated': 'refine'} for i in range(6)]
    monkeypatch.setattr(ps, 'recorded_trajectory_rows', lambda _f, _d: [
        {'phase': 'refine', 't.iptm_loss': 0.60 - 0.005 * k} for k in range(60)
    ] + [{'phase': 'screen', 't.iptm_loss': 0.80 - 0.002 * k} for k in range(50)])
    new_off, _ = autotune_review(s_pep, str(tmp_path), record, off_rows, accepted_designs=0)
    assert new_off['overrides'].get('refine_steps', 75) > 75


def test_p1_1_shadow_respects_stock_stage_failure_precedence():
    """Shadow boundary gates must NOT fire when the stock stage filter already rejected the trajectory."""
    s_binder = load_settings({
        'modality': 'binder',
        'targets': [{'name': 't', 'target_path': 'x.pdb', 'chains': 'A'}],
        'early_exit': 'shadow',
    })
    pol_map = dict(resolve_early_exit_plan(s_binder).shadow_policies)
    pol_bal = pol_map['balanced']
    pol_safe = pol_map['safe']

    # Stock screen failed with low i_pTM/pLDDT -> shadow MUST report triggered=False (stock killed it first)
    d_bal_sf = evaluate_policy_shadow(
        pol_bal, {}, {'i_pTM': 0.12, 'pLDDT': 0.55}, None,
        stock_screen_passed=False, stock_refine_passed=False,
    )
    assert d_bal_sf['triggered'] is False
    d_safe_sf = evaluate_policy_shadow(
        pol_safe, {}, {'i_pTM': 0.12, 'pLDDT': 0.55}, None,
        stock_screen_passed=False, stock_refine_passed=False,
    )
    assert d_safe_sf['triggered'] is False

    # Stock screen passed, stock refine failed -> screen_gate still allowed if screen failed it,
    # but refine_gate MUST NOT fire when stock refine already rejected!
    d_bal_rf = evaluate_policy_shadow(
        pol_bal, {}, {'i_pTM': 0.25, 'pLDDT': 0.72}, {'i_pTM': 0.30, 'pLDDT': 0.70},
        stock_screen_passed=True, stock_refine_passed=False,
    )
    assert d_bal_rf['triggered'] is False
    d_bal_rp = evaluate_policy_shadow(
        pol_bal, {}, {'i_pTM': 0.25, 'pLDDT': 0.72}, {'i_pTM': 0.30, 'pLDDT': 0.70},
        stock_screen_passed=True, stock_refine_passed=True,
    )
    assert d_bal_rp['triggered'] is True and d_bal_rp['gate'] == 'refine_gate'

    # Mid-screen checkpoint DOES happen before stock screen filter, so screen@35 still fires even if stock screen fails later
    vhh_bal = dict(resolve_early_exit_plan(_vhh_settings(early_exit='shadow')).shadow_policies)['balanced']
    d_vhh_cp = evaluate_policy_shadow(
        vhh_bal, {35: 0.20}, {'i_pTM': 0.15}, None,
        stock_screen_passed=False, stock_refine_passed=False,
    )
    assert d_vhh_cp['triggered'] is True and d_vhh_cp['gate'] == 'screen@35'
    # Whereas if screen@35 passed (>=0.40) and stock refine failed, refine_gate must NOT fire
    d_vhh_rf = evaluate_policy_shadow(
        vhh_bal, {35: 0.45}, {'i_pTM': 0.45}, {'i_pTM': 0.48},
        stock_screen_passed=True, stock_refine_passed=False,
    )
    assert d_vhh_rf['triggered'] is False


def test_p1_2_modality_list_env_lengths_and_relative_scaffold(monkeypatch, tmp_path):
    # CLI-style list modality: ['binder'] with incompatible peptide lengths -> custom_binder -> bypassed
    s_list_bad = load_settings({
        'modality': ['binder'],
        'binder_lengths': [10, 15],
        'targets': [{'name': 't', 'target_path': 'x.pdb', 'chains': 'A'}],
        'early_exit': 'balanced',
    })
    assert detect_modality_family(s_list_bad) == 'custom_binder'
    assert resolve_early_exit_policy(s_list_bad)[0] is None

    # CLI-style list modality: ['VHH'] -> vhh -> active
    s_list_ok = load_settings({
        'modality': ['VHH'],
        'targets': [{'name': 't', 'target_path': 'x.pdb', 'chains': 'A'}],
        'early_exit': 'balanced',
    })
    assert detect_modality_family(s_list_ok) == 'vhh'
    assert resolve_early_exit_policy(s_list_ok)[0] is not None

    # BINDCRAFT_BINDER_LENGTHS env override pushing binder into large_binder range -> bypassed
    s_binder = load_settings({
        'modality': 'binder',
        'targets': [{'name': 't', 'target_path': 'x.pdb', 'chains': 'A'}],
        'early_exit': 'balanced',
    })
    assert detect_modality_family(s_binder) == 'binder'
    monkeypatch.setenv('BINDCRAFT_BINDER_LENGTHS', '260,275')
    assert detect_modality_family(s_binder) == 'custom_binder'
    assert resolve_early_exit_policy(s_binder)[0] is None
    monkeypatch.delenv('BINDCRAFT_BINDER_LENGTHS')

    # Relative scaffold path resolves against repo root even when cwd is outside the repo
    s_rel = _vhh_settings(binder_scaffold='scaffolds/VHH.cif')
    monkeypatch.chdir(tmp_path)
    assert detect_modality_family(s_rel) == 'vhh'
    assert resolve_early_exit_policy(s_rel)[0] is not None


def test_p1_3_extended_eligibility_guards():
    # Empty dict parameter_sweep still triggers parameter_sweep_options -> bypass
    pol, reason = resolve_early_exit_policy(_vhh_settings(parameter_sweep={}))
    assert pol is None and 'parameter_sweep' in reason

    # Beta-sheet reoptimization guards: recycles != design_recycles or negative extra steps -> bypass
    pol, reason = resolve_early_exit_policy(_vhh_settings(betasheet_reopt_recycles=0))
    assert pol is None and 'beta-sheet' in reason
    pol, reason = resolve_early_exit_policy(_vhh_settings(betasheet_reopt_extra_refine_steps=-5))
    assert pol is None and 'beta-sheet' in reason

    # filters.i_pTM.prediction_state (both top-level AND nested params.prediction_state)
    pol, reason = resolve_early_exit_policy(_vhh_settings(
        filters={'i_pTM': {'threshold': 0.7, 'higher': True, 'prediction_state': 'other_target'}}
    ))
    assert pol is None and 'acceptance i_pTM' in reason
    pol_nested_bad, reason_nb = resolve_early_exit_policy(_vhh_settings(
        filters={'i_pTM': {'threshold': 0.7, 'higher': True, 'params': {'prediction_state': 'other_target'}}}
    ))
    assert pol_nested_bad is None and 'acceptance i_pTM' in reason_nb
    pol_top_wins, reason_tw = resolve_early_exit_policy(_vhh_settings(
        filters={'i_pTM': {'threshold': 0.7, 'higher': True, 'prediction_state': 'pdl1_igv', 'params': {'prediction_state': 'other_target'}}}
    ))
    assert pol_top_wins is not None and reason_tw == 'active'
    pol_ok, reason_ok = resolve_early_exit_policy(_vhh_settings(
        filters={'i_pTM': {'threshold': 0.7, 'higher': True, 'prediction_state': 'pdl1_igv'}}
    ))
    assert pol_ok is not None and reason_ok == 'active'

    # Non-finite or negative target_flexibility -> bypass
    for bad_flex in (float('nan'), float('inf'), -0.1):
        s_bad_flex = dict(_vhh_settings())
        s_bad_flex['target_flexibility'] = bad_flex
        pol_bf, reason_bf = resolve_early_exit_policy(s_bad_flex)
        assert pol_bf is None and 'target_flexibility' in reason_bf

    # FASTA / disordered target cropping -> bypass
    pol, reason = resolve_early_exit_policy(_vhh_settings(
        targets=[{'name': 'idp', 'target_path': 'target.fasta', 'chains': 'A'}]
    ))
    assert pol is None and 'disordered/FASTA' in reason
    pol, reason = resolve_early_exit_policy(_vhh_settings(crop_fasta_sequence=True))
    assert pol is None and 'disordered/FASTA' in reason

    # Uncalibrated active-loss property presets: disulfide_staple & mixed_topology -> bypass
    pol, reason = resolve_early_exit_policy(_vhh_settings(disulfide_staple=True))
    assert pol is None and 'disulfide_staple' in reason
    pol, reason = resolve_early_exit_policy(_vhh_settings(mixed_topology=True))
    assert pol is None and 'mixed_topology' in reason


def test_p1_4_policy_version_and_strict_jsonl(tmp_path):
    import json
    assert EARLY_EXIT_POLICY_VERSION == 'v1'
    out = append_shadow_record(str(tmp_path), {'policy_version': EARLY_EXIT_POLICY_VERSION, 'iptm': 0.8123456})
    rows = [json.loads(line) for line in open(out, encoding='utf-8').read().splitlines()]
    assert rows == [{'policy_version': 'v1', 'iptm': 0.8123456}]
    with pytest.raises(ValueError):
        append_shadow_record(str(tmp_path), {'iptm': float('nan')})


def test_p1_1_run_trajectory_shadow_stock_rejection_integration(monkeypatch):
    """End-to-end run_trajectory() check: stock screen failure prevents false shadow screen_gate attribution."""
    from bindcraft import trajectory as traj_mod

    s_binder = load_settings({
        'modality': 'binder',
        'targets': [{'name': 't', 'target_path': 'x.pdb', 'chains': 'A'}],
        'early_exit': 'shadow',
    })
    design_settings = SimpleNamespace(
        settings=s_binder,
        prepared_states=(SimpleNamespace(name='t', objective='target', crop_length_bounds=None),),
        target_chain_prefix='target',
    )
    fake_stage = SimpleNamespace(
        name='screen',
        prepare=(),
        review=(),
        advance=(),
        dropout=False,
        sequence_optimizer=SimpleNamespace(iterations=50, sequence_parameters=lambda: ()),
    )

    monkeypatch.setattr(traj_mod, 'initialize_design_trajectory', lambda _ds, _k, _t: ({'t': {}}, (), {}))
    monkeypatch.setattr(traj_mod, 'build_stage_plan', lambda *_a, **_kw: (fake_stage,))
    monkeypatch.setattr(traj_mod, 'build_target_schedule', lambda *_a, **_kw: None)
    monkeypatch.setattr(traj_mod, 'build_design_schedule', lambda *_a, **_kw: None)
    monkeypatch.setattr(traj_mod, 'run_stage_operations', lambda _ops, tr: tr)
    monkeypatch.setattr(traj_mod, 'rotating_stage_filter_round', lambda *_a, **_kw: None)
    monkeypatch.setattr(traj_mod, 'induced_fit_reference_arguments', lambda *_a, **_kw: {})
    monkeypatch.setattr(traj_mod, 'required_final_states', lambda *_a, **_kw: ())
    monkeypatch.setattr(traj_mod, 'run_gradient_design_stage', lambda states, *_a, **_kw: (states, {'t': object()}))

    # judge_stage fails stock screen filter while still returning low measured i_pTM/pLDDT
    monkeypatch.setattr(
        traj_mod,
        'judge_stage',
        lambda tr, _ds, _ts, _name: (tr._replace(failed=('pLDDT<0.5',)), {'i_pTM': 0.14, 'pLDDT': 0.42}),
    )

    ee_info = {}
    _, _, failed_stage = traj_mod.run_trajectory(
        design_settings, SimpleNamespace(dropout=False), jax.random.PRNGKey(0), early_exit_info=ee_info,
    )
    assert failed_stage == 'screen'
    assert ee_info['effective_mode'] == 'shadow'
    sh = ee_info['shadow']
    assert sh['stock_screen_passed'] is False
    assert sh['stock_refine_passed'] is False
    assert sh['screen_iptm'] == pytest.approx(0.14)
    assert sh['decisions']['safe']['triggered'] is False
    assert sh['decisions']['balanced']['triggered'] is False


def test_astra_p1_11_list_negative_weights_and_local_vhh_scaffold_collision(tmp_path, monkeypatch):
    """Astra P1 #11: list/negative weights_disulfide & weights_non_helical bypass cleanly; local ./scaffolds/VHH.cif does not match shipped VHH."""
    from bindcraft.early_exit import resolve_early_exit_plan

    base = _vhh_settings(early_exit='safe')
    # List-valued weights must not raise TypeError and must bypass!
    plan_list = resolve_early_exit_plan({**base, 'weights_disulfide': [0.0, 1.0]})
    assert plan_list.effective_mode == 'bypassed' and 'disulfide' in plan_list.bypass_reason
    plan_neg = resolve_early_exit_plan({**base, 'weights_non_helical': -0.5})
    assert plan_neg.effective_mode == 'bypassed' and 'mixed_topology' in plan_neg.bypass_reason

    # Distinct local relative scaffolds/VHH.cif must NOT silently match the shipped scaffolds/VHH.cif!
    local_scaf = tmp_path / 'scaffolds' / 'VHH.cif'
    local_scaf.parent.mkdir(parents=True)
    local_scaf.write_text('data_custom_scaffold\n')
    monkeypatch.chdir(tmp_path)
    plan_local = resolve_early_exit_plan({**base, 'binder_scaffold': 'scaffolds/VHH.cif'})
    assert plan_local.effective_mode == 'bypassed'
    assert plan_local.modality_family != 'VHH'


def test_supplemental_ledger_matches_frozen_v1_policies():
    """Keep benchmarks/ledger/supplemental/early_exit_v1.json locked to MODALITY_POLICIES."""
    import json
    from pathlib import Path
    from bindcraft.early_exit import DEFAULT_EARLY_EXIT_MODE, EARLY_EXIT_POLICY_VERSION, MODALITY_POLICIES

    ledger_path = Path(__file__).resolve().parent.parent / 'benchmarks' / 'ledger' / 'supplemental' / 'early_exit_v1.json'
    data = json.loads(ledger_path.read_text(encoding='utf-8'))
    assert data['policy_version'] == EARLY_EXIT_POLICY_VERSION
    assert data['default_mode'] == DEFAULT_EARLY_EXIT_MODE
    pols = data['frozen_v1_policies']
    for group in ('fixed_scaffolds', 'peptides', 'binder'):
        g = pols[group]
        for fam in g['families']:
            for mode in ('safe', 'balanced'):
                rt = MODALITY_POLICIES[(fam, mode)]
                spec = g[mode]
                assert list(rt.expected_all_rounds) == g['expected_all_rounds']
                assert [list(x) for x in rt.screen_checkpoints] == spec.get('screen_checkpoints', [])
                assert rt.screen_gate_threshold == spec.get('screen_gate_threshold')
                assert rt.screen_gate_max_plddt == spec.get('screen_gate_max_plddt')
                assert rt.refine_max_sr_threshold == spec.get('refine_max_sr_threshold')
                assert rt.refine_max_sr_max_plddt == spec.get('refine_max_sr_max_plddt')
