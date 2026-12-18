# Copyright (c) 2026 Ariax Bio, LLC (see LICENSE).
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
"""Crash-resume, canonical metadata, GPU visibility, and Phase 1/2A cleanup tests."""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import pytest


def test_dead_claim_reaped_reclaims_budget_and_cleans_orphan_dir(tmp_path):
    """Killing a worker after claim + dir creation must reclaim budget and delete orphan dir on resume."""
    from bindcraft.campaign_output import (
        CampaignProgress,
        TRAJECTORY_STAGE,
        stage_folder,
    )

    orphan = os.path.join(stage_folder(str(tmp_path), TRAJECTORY_STAGE), 'design_orphan_1')
    crasher = """
import os, sys
from pathlib import Path
from bindcraft.campaign_output import CampaignProgress, TRAJECTORY_STAGE, claimed_trajectory_directory, stage_folder
proj = sys.argv[1]
prog = CampaignProgress(proj, requested_designs=1, max_trajectories=2)
t1, acc = prog.claim_trajectory()
assert (t1, acc) == (1, 0)
orphan = os.path.join(stage_folder(proj, TRAJECTORY_STAGE), 'design_orphan_1')
assert claimed_trajectory_directory(orphan)
(Path(orphan) / 'partial.cif').write_text('partial')
prog.register_claim_design(t1, 'design_orphan_1')
os._exit(137)
"""
    res = subprocess.run([sys.executable, '-c', crasher, str(tmp_path)], cwd=str(tmp_path), capture_output=True, text=True)
    assert res.returncode == 137, res.stderr
    assert os.path.isdir(orphan)

    # Resume: kernel released flock -> dead claim reaped, orphan dir removed, budget NOT consumed, monotonic next_trajectory advances!
    prog2 = CampaignProgress(str(tmp_path), requested_designs=1, max_trajectories=2)
    assert not prog2.is_complete()
    assert prog2.campaign_status() == (0, 0)
    assert not os.path.exists(orphan)

    t2, _ = prog2.claim_trajectory()
    assert t2 == 2
    prog2.finish_trajectory(t2, committed=True)
    t3, _ = prog2.claim_trajectory()
    assert t3 == 3
    prog2.finish_trajectory(t3, committed=True)
    assert prog2.claim_trajectory() is None
    assert prog2.campaign_status() == (0, 2)
    assert prog2.is_complete()


def test_dead_claim_after_trajectory_csv_commit_counts_as_completed_and_keeps_dir(tmp_path):
    """Killing a worker AFTER terminal !_Trajectories.csv commit must count completed and preserve trajectory dir."""
    from bindcraft.campaign_output import (
        CampaignProgress,
        TRAJECTORY_STAGE,
        stage_folder,
    )

    tdir = os.path.join(stage_folder(str(tmp_path), TRAJECTORY_STAGE), 'design_done_1')
    crasher = """
import os, sys
from bindcraft.campaign_output import CampaignProgress, TRAJECTORY_STAGE, append_campaign_metrics, claimed_trajectory_directory, stage_folder, stage_table
proj = sys.argv[1]
prog = CampaignProgress(proj, requested_designs=1, max_trajectories=2)
t1, _ = prog.claim_trajectory()
assert t1 == 1
tdir = os.path.join(stage_folder(proj, TRAJECTORY_STAGE), 'design_done_1')
assert claimed_trajectory_directory(tdir)
prog.register_claim_design(t1, 'design_done_1')
append_campaign_metrics(stage_table(proj, TRAJECTORY_STAGE), {'design': 'design_done_1', 'trajectory': 1, 'length': 80})
os._exit(137)
"""
    res = subprocess.run([sys.executable, '-c', crasher, str(tmp_path)], cwd=str(tmp_path), capture_output=True, text=True)
    assert res.returncode == 137, res.stderr

    prog2 = CampaignProgress(str(tmp_path), requested_designs=1, max_trajectories=2)
    assert prog2.campaign_status() == (0, 1)
    assert os.path.isdir(tdir)
    t2, _ = prog2.claim_trajectory()
    assert t2 == 2
    prog2.finish_trajectory(t2, committed=True)
    assert prog2.claim_trajectory() is None


def test_dead_claim_does_not_delete_archived_trajectory_or_remote_host_claim(tmp_path):
    """Reaping must never touch a remote host's claim or an already-archived trajectory."""
    from bindcraft.campaign_output import CampaignProgress

    state = {
        'next_trajectory': 2,
        'completed': 0,
        'accepted': 0,
        'active': {
            '1': {'host': 'some-other-nfs-node.invalid', 'pid': 99999999, 'design': 'remote_1'},
        },
    }
    (tmp_path / '.campaign_state.json').write_text(json.dumps(state))
    prog = CampaignProgress(str(tmp_path), requested_designs=1, max_trajectories=2)
    # Remote claim stays active (takes 1 in-flight slot), so only 1 more trajectory can be claimed.
    t2, _ = prog.claim_trajectory()
    assert t2 == 3
    assert prog.claim_trajectory() is None


def test_legacy_state_format_migrates_cleanly_preserving_autotune(tmp_path):
    """Legacy state reconciles against durable CSVs (never trusts inflated legacy counters) and preserves autotune."""
    from bindcraft.campaign_output import (
        CampaignProgress,
        TRAJECTORY_STAGE,
        append_accepted_design,
        append_campaign_metrics,
        stage_table,
    )

    # 1. Inflated legacy counters with NO durable CSVs must reconcile to (0, 0) instead of false completion!
    inflated = {'trajectories': 1, 'accepted': 1}
    (tmp_path / '.campaign_state.json').write_text(json.dumps(inflated))
    prog_empty = CampaignProgress(str(tmp_path), requested_designs=1, max_trajectories=1)
    assert not prog_empty.is_complete()
    assert prog_empty.campaign_status() == (0, 0)

    # 2. Legacy state with real durable CSVs reconciles exact counts and preserves autotune.
    sub = tmp_path / 'with_csvs'
    sub.mkdir()
    for i in range(1, 5):
        append_campaign_metrics(stage_table(str(sub), TRAJECTORY_STAGE), {'design': f'd{i}', 'trajectory': i, 'length': 80})
    append_accepted_design(str(sub), {'design': 'd1_seq0', 'i_pDAE': 0.85, 'Binder_Sequence': 'AAA'})
    legacy = {
        'trajectories': 4,
        'accepted': 1,
        'autotune': {'reviewed': 4, 'accepted': 1, 'loss': 0.5, 'overrides': {'x': 1}, 'restores': {}, 'alternating': False},
    }
    (sub / '.campaign_state.json').write_text(json.dumps(legacy))
    prog = CampaignProgress(str(sub), requested_designs=3, max_trajectories=6)
    assert prog.campaign_status() == (1, 4)
    with prog.locked_progress() as st:
        assert st['completed'] == 4
        assert st['next_trajectory'] == 4
        assert st['accepted'] == 1
        assert st['autotune']['overrides'] == {'x': 1}


def test_unreadable_state_rebuilds_from_out_of_order_trajectories_without_clobbering_live_sibling(tmp_path):
    """Corrupt .campaign_state.json rebuilds next_trajectory = max(trajectory) and skips live sibling dirs."""
    from bindcraft.campaign_output import (
        CampaignProgress,
        TRAJECTORY_STAGE,
        append_campaign_metrics,
        claimed_trajectory_directory,
        stage_folder,
        stage_table,
    )

    # Out-of-order completion: trajectory 5 finished before 1..4 (only 2 rows in CSV, max trajectory ID = 5).
    csv_path = stage_table(str(tmp_path), TRAJECTORY_STAGE)
    append_campaign_metrics(csv_path, {'design': 'd2', 'trajectory': 2, 'length': 80})
    append_campaign_metrics(csv_path, {'design': 'd5', 'trajectory': 5, 'length': 80})

    # Corrupt state file while a live sibling holds trajectory 6's directory.
    (tmp_path / '.campaign_state.json').write_text('{corrupt json')
    sibling_dir = os.path.join(stage_folder(str(tmp_path), TRAJECTORY_STAGE), 'd6_sibling')
    assert claimed_trajectory_directory(sibling_dir)

    prog = CampaignProgress(str(tmp_path), requested_designs=1, max_trajectories=4)
    assert prog.campaign_status() == (0, 2)  # 2 completed rows out of budget 4
    t_next, _ = prog.claim_trajectory()
    assert t_next == 6  # max(2, 5) + 1 = 6, never reusing 3/4/5!

    # Collision with live sibling dir: finish_trajectory(committed=False) must NOT consume budget or delete sibling dir!
    assert not claimed_trajectory_directory(sibling_dir)
    prog.finish_trajectory(t_next, committed=False)
    assert os.path.isdir(sibling_dir)
    assert prog.campaign_status() == (0, 2)
    t_after, _ = prog.claim_trajectory()
    assert t_after == 7


def test_concurrent_subprocess_final_acceptance_enforces_exact_requested_designs(tmp_path):
    """Two real subprocess workers racing to commit the final accepted design must stop at exact requested_designs."""
    from bindcraft.campaign_output import RANK_STAGE, accepted_table, read_metric_rows, stage_folder

    rank_dir = stage_folder(str(tmp_path), RANK_STAGE)
    os.makedirs(rank_dir, exist_ok=True)
    barrier_file = tmp_path / 'go.flag'

    worker_code = """
import os, sys, time
from pathlib import Path
from bindcraft.campaign_output import CampaignProgress, RANK_STAGE, stage_folder

proj, idx, barrier = sys.argv[1], int(sys.argv[2]), sys.argv[3]
prog = CampaignProgress(proj, requested_designs=1, max_trajectories=10)
while not os.path.exists(barrier):
    time.sleep(0.01)
design = f'race_design_{idx}'
cif = os.path.join(stage_folder(proj, RANK_STAGE), f'{design}.cif')
Path(cif).write_text('data_model\\n')
res = prog.commit_accepted_design({'design': design, 'i_pDAE': 0.8 + 0.01 * idx, 'Binder_Sequence': 'AAA'})
if res is None:
    os.unlink(cif)
    print('LOST')
else:
    print(f'WON:{res}')
"""
    p0 = subprocess.Popen([sys.executable, '-c', worker_code, str(tmp_path), '0', str(barrier_file)], cwd=str(tmp_path), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    p1 = subprocess.Popen([sys.executable, '-c', worker_code, str(tmp_path), '1', str(barrier_file)], cwd=str(tmp_path), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    time.sleep(0.15)
    barrier_file.write_text('go')
    out0, err0 = p0.communicate(timeout=15)
    out1, err1 = p1.communicate(timeout=15)
    assert p0.returncode == 0, err0
    assert p1.returncode == 0, err1

    results = sorted([out0.strip(), out1.strip()])
    assert results == ['LOST', 'WON:1'], results

    rows = read_metric_rows(accepted_table(str(tmp_path)))
    assert len(rows) == 1
    assert rows[0]['rank'] == '1'
    cifs = list(Path(rank_dir).glob('*.cif'))
    assert len(cifs) == 1
    assert cifs[0].stem == rows[0]['design']


def test_commit_accepted_design_legacy_same_directory_does_not_deadlock(tmp_path):
    """Legacy flat layout puts .campaign_state.json and accepted.csv in the same dir; commit must not self-deadlock."""
    from bindcraft.campaign_output import CampaignProgress, read_metric_rows

    # Trigger legacy layout via trajectories.csv + accepted.csv in project root.
    (tmp_path / 'trajectories.csv').write_text('design,trajectory\nt0,1\n')
    (tmp_path / 'accepted.csv').write_text('design,i_pDAE\nold_0,0.7\n')
    prog = CampaignProgress(str(tmp_path), requested_designs=2, max_trajectories=5)
    res = prog.commit_accepted_design({'design': 'new_1', 'i_pDAE': 0.9})
    assert res == 2
    assert len(read_metric_rows(str(tmp_path / 'accepted.csv'))) == 2
    assert len(read_metric_rows(str(tmp_path / 'ranked.csv'))) == 2


def test_redesigned_sequence_split_does_not_poison_ledger_on_crash(tmp_path):
    """is_redesigned_sequence must NOT write to .redesigned_sequences.txt until record_redesigned_sequence is called."""
    from bindcraft.campaign_output import is_redesigned_sequence, record_redesigned_sequence

    assert not is_redesigned_sequence(str(tmp_path), 'ACDEFGHIK')
    # Simulated crash before commit -> on resume, sequence is still eligible!
    assert not is_redesigned_sequence(str(tmp_path), 'ACDEFGHIK')
    record_redesigned_sequence(str(tmp_path), 'ACDEFGHIK')
    assert is_redesigned_sequence(str(tmp_path), 'ACDEFGHIK')


def test_canonical_metadata_precedence_a_to_b_to_a_and_no_checkpoint_hashing(tmp_path, monkeypatch):
    """Format-2 campaign_metadata.json overrides legacy hashed siblings (A -> B -> A) and never hashes checkpoints."""
    import hashlib
    from bindcraft.campaign_output import (
        read_campaign_metadata_record,
        read_campaign_metadata_settings,
        write_campaign_metadata,
    )

    # Fake checkpoint file — ensure hashlib.sha256 is NEVER called on its contents!
    ckpt = tmp_path / 'fake_af2_weights.npz'
    ckpt.write_bytes(b'NOT_HASHED_BYTES' * 100)
    real_sha256 = hashlib.sha256
    hashed_chunks: list[bytes] = []

    def _spy_sha256(data=b'', *args, **kwargs):
        if data:
            hashed_chunks.append(bytes(data))
        return real_sha256(data, *args, **kwargs)

    monkeypatch.setattr(hashlib, 'sha256', _spy_sha256)

    settings_file = tmp_path / 'settings.json'
    settings_file.write_text('{}')

    # Run A on clean folder -> format 2, no original_settings, no checkpoint SHA-256 reads
    write_campaign_metadata(str(tmp_path), {'project_folder': str(tmp_path), 'early_exit': 'off'}, str(settings_file), (str(ckpt),))
    assert not any(b'NOT_HASHED_BYTES' in chunk for chunk in hashed_chunks)
    rec_a = read_campaign_metadata_record(str(tmp_path))
    assert rec_a['metadata_format'] == 2
    assert rec_a['settings']['early_exit'] == 'off'
    assert 'original_settings' not in rec_a
    assert rec_a['checkpoints'][str(ckpt)] == {'size_bytes': ckpt.stat().st_size}

    # Even if a legacy hashed sibling has a newer mtime, canonical format-2 campaign_metadata.json MUST win!
    legacy_sibling = tmp_path / 'campaign_metadata_deadbeef.json'
    legacy_sibling.write_text(json.dumps({'settings': {'target': 'LEGACY', 'x': 99}}))
    future = time.time() + 3600
    os.utime(legacy_sibling, (future, future))
    assert read_campaign_metadata_settings(str(tmp_path))['early_exit'] == 'off'

    # Run B (changed override) -> updates canonical settings, preserves original_settings = A, NO new sibling!
    write_campaign_metadata(str(tmp_path), {'project_folder': str(tmp_path), 'early_exit': 'safe'}, str(settings_file), (str(ckpt),))
    assert list(tmp_path.glob('campaign_metadata_*.json')) == [legacy_sibling]
    rec_b = read_campaign_metadata_record(str(tmp_path))
    assert rec_b['settings']['early_exit'] == 'safe'
    assert rec_b['original_settings']['early_exit'] == 'off'

    # Run A again (reverted back to A) -> settings is A again (not stale B), original_settings cleared since settings == original!
    write_campaign_metadata(str(tmp_path), {'project_folder': str(tmp_path), 'early_exit': 'off'}, str(settings_file), (str(ckpt),))
    rec_a2 = read_campaign_metadata_record(str(tmp_path))
    assert rec_a2['settings']['early_exit'] == 'off'
    assert 'original_settings' not in rec_a2


def test_disabled_desperation_short_circuits_without_reading_csvs(tmp_path, monkeypatch):
    """desperation=False and trajectory_only=True must return immediately without scanning CSV tables."""
    from bindcraft import campaign_output, desperation

    def _boom(*args, **kwargs):
        raise AssertionError('read_metric_rows should not be called when desperation is disabled')

    monkeypatch.setattr(desperation, 'read_metric_rows', _boom)
    monkeypatch.setattr(campaign_output, 'read_metric_rows', _boom)

    s1 = {'desperation': False}
    assert desperation.desperate_settings_with_rung(s1, str(tmp_path)) == (s1, '', 0)

    s2 = {'desperation': True, 'trajectory_only': True}
    assert desperation.desperate_settings_with_rung(s2, str(tmp_path)) == (s2, '', 0)


def test_mol1_rank_parse_gpu_devices_fails_closed_when_cuda_disabled(monkeypatch):
    """CUDA_VISIBLE_DEVICES='' or '-1' must fail closed even if --gpus 0 is explicitly passed."""
    from bindcraft.mol1_rank import _parse_gpu_devices

    for disabled_val in ('', '-1', 'none', 'NoDevFiles'):
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', disabled_val)
        assert _parse_gpu_devices('') == [None]
        for explicit in ('0', 'all', '0,1'):
            with pytest.raises(ValueError, match='disables CUDA'):
                _parse_gpu_devices(explicit)


def test_completed_campaign_run_campaign_exits_before_loading_weights(tmp_path, monkeypatch):
    """Resuming a completed campaign must exit via CampaignProgress.is_complete() without loading AF2/MPNN."""
    from bindcraft import campaign
    from bindcraft.campaign_output import CampaignProgress

    prog = CampaignProgress(str(tmp_path), requested_designs=1, max_trajectories=5)
    t1, _ = prog.claim_trajectory()
    prog.commit_accepted_design({'design': 'd1_seq0', 'i_pDAE': 0.85})
    prog.finish_trajectory(t1, committed=True)
    assert prog.is_complete()

    def _should_not_run(*args, **kwargs):
        raise AssertionError('Should not initialize models for an already-completed campaign')

    monkeypatch.setattr(campaign, 'select_design_and_validation_models', _should_not_run)
    monkeypatch.setattr(campaign, 'campaign_design_plan', _should_not_run)

    trajs = campaign.run_campaign(
        {'project_folder': str(tmp_path), 'number_of_final_designs': 1, 'max_trajectories': 5},
        str(tmp_path),
    )
    assert trajs == 1


def test_atomic_write_structure_writes_valid_cif_without_leaving_partial(tmp_path):
    """write_structure writes atomically via .partial + os.replace and leaves no .partial files behind."""
    import jax.numpy as jnp
    from bindcraft.protein import ATOM_INDEX, Protein, write_structure

    atoms = jnp.zeros((3, 37, 3), dtype=jnp.float32)
    atoms = atoms.at[:, ATOM_INDEX['N'], 0].set(jnp.array([0.0, 3.8, 7.6]))
    atoms = atoms.at[:, ATOM_INDEX['CA'], 0].set(jnp.array([1.4, 5.2, 9.0]))
    atoms = atoms.at[:, ATOM_INDEX['C'], 0].set(jnp.array([2.8, 6.6, 10.4]))
    mask = jnp.zeros((3, 37), dtype=bool)
    mask = mask.at[:, ATOM_INDEX['N']].set(True)
    mask = mask.at[:, ATOM_INDEX['CA']].set(True)
    mask = mask.at[:, ATOM_INDEX['C']].set(True)
    prot = Protein(
        sequence=jnp.eye(20, dtype=jnp.float32)[:3],
        atoms=atoms,
        atom_mask=mask,
        residue_index=jnp.array([1, 2, 3], dtype=jnp.int32),
        flags=jnp.zeros((3,), dtype=jnp.int32),
    )
    out = tmp_path / 'out.cif'
    write_structure({'binder_0': prot}, str(out))
    assert out.is_file()
    assert out.stat().st_size > 0
    assert list(tmp_path.glob('*.partial')) == []


def test_astra_p1_1_2_3_4_5_crash_ownership_uniqueness_and_reconciliation(tmp_path):
    """Regressions for Astra P1 #1, #2, #3, #4, #5: live-sibling corrupt state, sequence uniqueness, quota lag, empty reconcile, PID reuse & traversal guard."""
    from bindcraft.campaign_output import (
        CampaignProgress,
        RANK_STAGE,
        TRAJECTORY_STAGE,
        accepted_table,
        append_campaign_metrics,
        claim_redesigned_sequence,
        rank_accepted_designs,
        read_metric_rows,
        record_redesigned_sequence,
        stage_folder,
        stage_table,
    )

    # P1 #3: Live sibling holding flock claim survives .campaign_state.json corruption -> Worker B NEVER steals traj 1!
    p3_dir = tmp_path / 'p3_live_sibling'
    p3_dir.mkdir()
    claimed_flag = p3_dir / 'claimed.flag'
    release_flag = p3_dir / 'release.flag'
    sibling_a = """
import os, sys, time
from pathlib import Path
from bindcraft.campaign_output import CampaignProgress, TRAJECTORY_STAGE, append_campaign_metrics, stage_table
proj, claimed_f, release_f = sys.argv[1], sys.argv[2], sys.argv[3]
prog = CampaignProgress(proj, requested_designs=1, max_trajectories=2)
t1, _ = prog.claim_trajectory()
assert t1 == 1
Path(claimed_f).write_text('1')
while not os.path.exists(release_f):
    time.sleep(0.02)
append_campaign_metrics(stage_table(proj, TRAJECTORY_STAGE), {'design': 'd1', 'trajectory': 1, 'length': 80})
prog.finish_trajectory(t1, committed=True)
"""
    pa = subprocess.Popen([sys.executable, '-c', sibling_a, str(p3_dir), str(claimed_flag), str(release_flag)], cwd=str(p3_dir), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    for _ in range(200):
        if claimed_flag.exists():
            break
        time.sleep(0.02)
    assert claimed_flag.exists()
    # Corrupt state while Worker A is alive!
    (p3_dir / '.campaign_state.json').write_text('{corrupted!')
    prog_b = CampaignProgress(str(p3_dir), requested_designs=1, max_trajectories=2)
    t_b, _ = prog_b.claim_trajectory()
    assert t_b == 2  # Must NOT steal trajectory 1 from live Worker A!
    prog_b.finish_trajectory(t_b, committed=False)
    release_flag.write_text('go')
    _, err_a = pa.communicate(timeout=15)
    assert pa.returncode == 0, err_a
    assert prog_b.campaign_status() == (0, 1)  # Worker A's completion was NOT lost!

    # P1 #2: Concurrent sequence claims across two processes + commit_accepted_design sequence dedup!
    p2_dir = tmp_path / 'p2_seq_race'
    p2_dir.mkdir()
    b_flag = p2_dir / 'go.flag'
    seq_worker = """
import os, sys, time
from bindcraft.campaign_output import claim_redesigned_sequence
proj, barrier = sys.argv[1], sys.argv[2]
while not os.path.exists(barrier):
    time.sleep(0.01)
already = claim_redesigned_sequence(proj, 'ACDEFGHIK')
print('DUP' if already else 'CLAIMED', flush=True)
time.sleep(0.25)
"""
    s0 = subprocess.Popen([sys.executable, '-c', seq_worker, str(p2_dir), str(b_flag)], cwd=str(p2_dir), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    s1 = subprocess.Popen([sys.executable, '-c', seq_worker, str(p2_dir), str(b_flag)], cwd=str(p2_dir), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    time.sleep(0.15)
    b_flag.write_text('go')
    o0, e0 = s0.communicate(timeout=15)
    o1, e1 = s1.communicate(timeout=15)
    assert s0.returncode == 0 and s1.returncode == 0, (e0, e1)
    assert sorted([o0.strip(), o1.strip()]) == ['CLAIMED', 'DUP']
    # After both processes exit without committing, kernel released flock -> sequence is claimable again!
    assert claim_redesigned_sequence(str(p2_dir), 'ACDEFGHIK') is False
    record_redesigned_sequence(str(p2_dir), 'ACDEFGHIK')
    assert claim_redesigned_sequence(str(p2_dir), 'ACDEFGHIK') is True

    # commit_accepted_design rejects duplicate Binder_Sequence even under distinct design IDs AND enforces quota vs CSV!
    p4_dir = tmp_path / 'p4_quota'
    p4_dir.mkdir()
    prog4 = CampaignProgress(str(p4_dir), requested_designs=2, max_trajectories=5)
    assert prog4.commit_accepted_design({'design': 'd1_seq0', 'i_pDAE': 0.85, 'Binder_Sequence': 'AAA/BBB'}) == 1
    assert prog4.commit_accepted_design({'design': 'd2_seq0', 'i_pDAE': 0.90, 'Binder_Sequence': 'AAABBB'}) is None
    assert prog4.last_commit_reject_reason == 'duplicate_sequence'
    # Simulate state lag behind durable CSV: reset state['accepted']=0 while 1 row exists with requested_designs=1!
    prog4_one = CampaignProgress(str(p4_dir), requested_designs=1, max_trajectories=5)
    with prog4_one.locked_progress() as st:
        st['accepted'] = 0
    assert prog4_one.commit_accepted_design({'design': 'd3_seq0', 'i_pDAE': 0.95, 'Binder_Sequence': 'CCC'}) is None
    assert prog4_one.last_commit_reject_reason == 'quota'
    assert len(read_metric_rows(accepted_table(str(p4_dir)))) == 1

    # P1 #4c: rank_accepted_designs reconciles to empty header-only CSV when ALL structures are missing AND syncs state!
    rank_accepted_designs(str(p4_dir))
    assert read_metric_rows(accepted_table(str(p4_dir))) == []
    assert prog4_one.campaign_status()[0] == 0

    # P1 #5: Stale self-PID claim without flock is reaped (never blocks indefinitely), AND '../escape' never deleted!
    p5_dir = tmp_path / 'p5_pid_reuse'
    p5_dir.mkdir()
    outside = tmp_path / 'should_not_be_deleted'
    outside.mkdir()
    (outside / 'keep.txt').write_text('safe')
    (p5_dir / '.campaign_state.json').write_text(json.dumps({
        'next_trajectory': 1, 'completed': 0, 'accepted': 0,
        'active': {'1': {'host': platform.node(), 'pid': os.getpid(), 'design': '../should_not_be_deleted'}},
    }))
    prog5 = CampaignProgress(str(p5_dir), requested_designs=1, max_trajectories=1)
    assert not prog5.is_complete()
    assert prog5.campaign_status() == (0, 0)
    assert (outside / 'keep.txt').is_file()


def test_astra_p1_8_10_12_held_chain_planning_cuda_mask_and_legacy_mol1(tmp_path, monkeypatch):
    """Regressions for Astra P1 #8 (held scaffold chain=704), P1 #10 (CUDA_VISIBLE_DEVICES=0,-1,1 & 1,0), and P1 #12 (legacy Mol-1)."""
    import jax.numpy as jnp
    from bindcraft import _gpu_env, af2, mol1_rank
    from bindcraft.campaign_output import CampaignProgress, rank_accepted_designs, read_metric_rows, update_accepted_design_metrics
    from bindcraft.protein import ATOM_INDEX, Protein, ResidueFlags
    from bindcraft.proteinmpnn import ProteinMPNNSequenceModel

    # P1 #8: Held second binder chain (33 designed + 31 held + 300 target, tpad=320, bucket=32) -> exact 704!
    def _p(n, design):
        flag = int(ResidueFlags.DESIGN) if design else int(ResidueFlags.TEMPLATE)
        return Protein(
            sequence=jnp.zeros((n, 20), dtype=jnp.float16),
            atoms=jnp.zeros((n, len(ATOM_INDEX), 3), dtype=jnp.float16),
            atom_mask=jnp.ones((n, len(ATOM_INDEX)), dtype=bool),
            flags=jnp.full((n,), flag, dtype=jnp.uint8),
            residue_index=jnp.arange(n, dtype=jnp.int32),
        )

    comp = {'binder_0': _p(33, True), 'binder_1': _p(31, False), 'target_complex': _p(300, False)}
    actual_padded = sum(len(p) for p in af2.padded_prediction_complex(comp, 32, 320).values())
    assert actual_padded == 704
    assert af2.AlphaFoldDesignModel.predicted_length_for_chains((33, 31), 300, bucket_size=32, target_pad_length=320, binder_chain_designed=(True, False)) == 704
    _, mpnn_max = ProteinMPNNSequenceModel.plan_candidate_shapes((33, 31), (('complex', 300),), bucket_size=32, target_pad_length=320, tied=False, binder_chain_designed=(True, False))
    assert mpnn_max == 704

    # P1 #10: CUDA_VISIBLE_DEVICES termination at first disabling/invalid token + logical ordinal mapping when discovery unavailable!
    assert _gpu_env.visible_cuda_device_tokens({'CUDA_VISIBLE_DEVICES': '0,-1,1'}) == ['0']
    assert _gpu_env.visible_cuda_device_tokens({'CUDA_VISIBLE_DEVICES': '0,-2,1'}) == ['0']
    assert _gpu_env.visible_cuda_device_tokens({'CUDA_VISIBLE_DEVICES': 'GPU-abc,foo,1'}) == ['GPU-abc']
    monkeypatch.setattr(mol1_rank, 'visible_design_gpus', lambda: [])
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '1,0')
    assert mol1_rank._parse_gpu_devices('0') == ['1']
    assert mol1_rank._parse_gpu_devices('1') == ['0']

    # P1 #8b: bucket_size=1 held-chain gradient planning accounts for target_pad_length on held chains (673, not 384)!
    from bindcraft.campaign import _bucket_key_max_residues, _grad_length_bucket_key
    key_b1 = _grad_length_bucket_key(
        64, {'complex': _p(300, False)}, bucket_size=1, target_pad_length=320,
        binder_copies=1, binder_chain_lengths=(33, 31), binder_chain_designed=(True, False),
    )
    assert _bucket_key_max_residues(key_b1) == 673

    # P1 #12: Legacy flat layout (`accepted.csv` + `ranked.csv`) preserves Mol-1 enrichments even when accepted.csv has blank Mol1 columns!
    leg = tmp_path / 'legacy_mol1'
    leg.mkdir()
    (leg / 'trajectories.csv').write_text('design,trajectory\nt1,1\n')
    (leg / 'accepted.csv').write_text('design,i_pDAE,Binder_Sequence,Mol1_Status,Mol1_i_pTM\ndA,0.85,AAA,,\ndB,0.80,BBB,,\n')
    (leg / 'accepted').mkdir()
    (leg / 'accepted' / 'dA.cif').write_text('data_model\n')
    (leg / 'accepted' / 'dB.cif').write_text('data_model\n')
    update_accepted_design_metrics(str(leg), {'dA': {'Mol1_i_pTM': 0.91, 'Mol1_Status': 'ok'}})
    update_accepted_design_metrics(str(leg), {'dB': {'Mol1_Status': 'deferred'}})
    rows_after_b = {r['design']: r for r in read_metric_rows(str(leg / 'ranked.csv'))}
    assert rows_after_b['dA']['Mol1_Status'] == 'ok'
    assert rows_after_b['dB']['Mol1_Status'] == 'deferred'
    rank_accepted_designs(str(leg))
    rows_after_rank = {r['design']: r for r in read_metric_rows(str(leg / 'ranked.csv'))}
    assert rows_after_rank['dA']['Mol1_Status'] == 'ok'
    assert rows_after_rank['dB']['Mol1_Status'] == 'deferred'
    # Legacy missing-structure reconciliation also updates accepted.csv so new designs aren't blocked by stale quota!
    (leg / 'accepted' / 'dA.cif').unlink()
    (leg / 'accepted' / 'dB.cif').unlink()
    rank_accepted_designs(str(leg))
    assert read_metric_rows(str(leg / 'ranked.csv')) == []
    assert read_metric_rows(str(leg / 'accepted.csv')) == []
    prog_leg = CampaignProgress(str(leg), requested_designs=1, max_trajectories=5)
    assert prog_leg.commit_accepted_design({'design': 'dC', 'i_pDAE': 0.92, 'Binder_Sequence': 'CCC'}) == 1


def test_astra_recheck_no_deadlock_idempotent_completion_and_fd_hygiene(tmp_path, monkeypatch):
    """Regressions for Astra re-check P1-A (no recursive flock deadlock), P1-B (idempotent completion + strict ownership), and FD/sequence hygiene."""
    import subprocess
    import sys
    from bindcraft import campaign_output as co

    # P1-A: Dead-claim recovery when `.redesigned_sequences.txt` exists MUST NOT deadlock on recursive flock!
    p_dead = tmp_path / 'p_no_deadlock'
    p_dead.mkdir()
    child = """
import sys
from bindcraft.campaign_output import CampaignProgress, claim_redesigned_sequence
proj = sys.argv[1]
prog = CampaignProgress(proj, requested_designs=1, max_trajectories=2)
t1, _ = prog.claim_trajectory()
assert t1 == 1
assert claim_redesigned_sequence(proj, 'ACDEFGHIK') is False
"""
    res = subprocess.run([sys.executable, '-c', child, str(p_dead)], cwd=str(p_dead), capture_output=True, text=True, timeout=15)
    assert res.returncode == 0, res.stderr
    assert (p_dead / '.redesigned_sequences.txt').is_file()
    prog = co.CampaignProgress(str(p_dead), requested_designs=1, max_trajectories=2)
    t2, _ = prog.claim_trajectory()  # Must reap dead traj 1 without deadlocking!
    assert t2 == 2
    prog.finish_trajectory(t2, committed=False)

    # P1-B: Corrupt state rebuild after traj 1 already wrote trajectories.csv MUST NOT double-count when owner finishes;
    # AND non-owner CampaignProgress MUST NOT clear or mutate a tokenized live claim!
    p_idem = tmp_path / 'p_idem'
    p_idem.mkdir()
    owner = co.CampaignProgress(str(p_idem), requested_designs=2, max_trajectories=2)
    t1, _ = owner.claim_trajectory()
    assert t1 == 1
    owner.register_claim_design(t1, 'd1')
    # Non-owner attempts to overwrite design or finish owner's live claim -> ignored!
    intruder = co.CampaignProgress(str(p_idem), requested_designs=2, max_trajectories=2)
    intruder.register_claim_design(t1, 'hijacked')
    intruder.finish_trajectory(t1, committed=True)
    assert intruder.campaign_status() == (0, 0)
    # Owner writes durable row, then state file corrupts and gets rebuilt before owner calls finish_trajectory!
    co.append_campaign_metrics(co.stage_table(str(p_idem), co.TRAJECTORY_STAGE), {'design': 'd1', 'trajectory': 1, 'length': 80})
    (p_idem / '.campaign_state.json').write_text('{broken')
    assert intruder.campaign_status() == (0, 1)
    owner.finish_trajectory(t1, committed=True)
    assert owner.campaign_status() == (0, 1)  # NOT 2!
    t2_next, _ = owner.claim_trajectory()
    assert t2_next == 2  # Budget of 2 still grants trajectory 2!
    owner.finish_trajectory(t2_next, committed=False)

    # Sequence reconciliation race: dead worker published refold CSV row before crash; another worker recording Y reaps X AND reseeds ledger!
    p_seq = tmp_path / 'p_seq_resync'
    p_seq.mkdir()
    dead_seq_worker = """
import sys
from bindcraft.campaign_output import REFOLD_STAGE, append_campaign_metrics, claim_redesigned_sequence, stage_table
proj = sys.argv[1]
assert claim_redesigned_sequence(proj, 'SEQ_PUBLISHED') is False
append_campaign_metrics(stage_table(proj, REFOLD_STAGE), {'design': 'd1_seq0', 'Binder_Sequence': 'SEQ_PUBLISHED'})
"""
    r_seq = subprocess.run([sys.executable, '-c', dead_seq_worker, str(p_seq)], cwd=str(p_seq), capture_output=True, text=True, timeout=15)
    assert r_seq.returncode == 0, r_seq.stderr
    assert co.claim_redesigned_sequence(str(p_seq), 'SEQ_OTHER') is False
    co.record_redesigned_sequence(str(p_seq), 'SEQ_OTHER')
    # SEQ_PUBLISHED must now be in durable ledger (cannot be reclaimed!)
    assert co.claim_redesigned_sequence(str(p_seq), 'SEQ_PUBLISHED') is True

    # Failed state publication on claim_trajectory MUST clean up lock file & FD!
    p_fail = tmp_path / 'p_fail_claim'
    p_fail.mkdir()
    prog_fail = co.CampaignProgress(str(p_fail), requested_designs=1, max_trajectories=1)
    real_replace = co.os.replace
    def _boom_replace(src, dst):
        if str(dst).endswith('.campaign_state.json'):
            raise OSError('simulated disk full')
        return real_replace(src, dst)
    monkeypatch.setattr(co.os, 'replace', _boom_replace)
    with pytest.raises(OSError, match='simulated disk full'):
        prog_fail.claim_trajectory()
    monkeypatch.setattr(co.os, 'replace', real_replace)
    assert prog_fail._active_tokens == {}
    claims_dir = p_fail / '.claims'
    assert not claims_dir.exists() or list(claims_dir.iterdir()) == []
    t_ok, _ = prog_fail.claim_trajectory()
    assert t_ok == 1
    prog_fail.finish_trajectory(t_ok, committed=False)

    # Sequence locks MUST release FD & unlink seq_*.lock as soon as process has no pending sequences!
    for i in range(4):
        pd = tmp_path / f'p_fd_{i}'
        pd.mkdir()
        assert co.claim_redesigned_sequence(str(pd), f'SEQ_{i}') is False
        co.record_redesigned_sequence(str(pd), f'SEQ_{i}')
        assert os.path.realpath(str(pd)) not in co._PROCESS_SEQ_LOCKS
        cdir = pd / '.claims'
        assert not cdir.exists() or not any(p.name.startswith('seq_') for p in cdir.iterdir())
