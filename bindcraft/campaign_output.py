# Portions Copyright (c) 2026 Martin Pacesa, University of Zurich, and the BindCraft2 contributors (see LICENSES/BindCraft2-SAL.txt).
# Modifications and additions Copyright (c) 2026 Ariax Bio, LLC (see LICENSE).
# SPDX-License-Identifier: LicenseRef-BindCraft2-SAL AND LicenseRef-AriaxBio-SAL-1.0
import fcntl
import functools
import hashlib
import io
import json
import atexit
import csv
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import threading
import uuid
import zipfile
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from collections import Counter
from collections.abc import Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bindcraft.settings import BinderDesignSettings, PreparedTargetState
    from bindcraft.af2 import AlphaFoldDesignModel
    from bindcraft.proteinmpnn import ProteinMPNNSequenceModel
from bindcraft._scaffold_edits import ResidueFlags
from bindcraft.campaign_log import ALWAYS_SUPPRESSED_METRICS, VERSION, campaign_metadata_written, length_choices, recorded_number, sampled_binder_lengths

DEFAULT_PROJECT_FOLDER = 'Binders'
CAMPAIGN_METADATA_NAME = 'campaign_metadata'
TRAJECTORY_STAGE, REFOLD_STAGE, RANK_STAGE = '1_Trajectories', '2_Refolded', '3_Ranked'
DESIGN_STAGES = (TRAJECTORY_STAGE, REFOLD_STAGE, RANK_STAGE)
STAGE_TABLE_NAMES = {TRAJECTORY_STAGE: '!_Trajectories.csv', REFOLD_STAGE: '!_Refolded.csv', RANK_STAGE: '!_Ranked.csv'}
ACCEPTED_FILENAME = 'accepted.csv'
LEGACY_STAGE_TABLES = {TRAJECTORY_STAGE: 'trajectories.csv', REFOLD_STAGE: 'candidates.csv', RANK_STAGE: 'ranked.csv'}
LEGACY_STAGE_FOLDERS = {TRAJECTORY_STAGE: 'trajectories', REFOLD_STAGE: 'refolded', RANK_STAGE: 'accepted'}
STRUCTURE_SUFFIXES = ('.cif', '.pdb', '.mmcif', '.ent')
SCORED_FILENAME = 'scored.csv'
CONFIDENCE_METRIC = 'Binder_pLDDT'
RANKING_METRIC = 'i_pDAE'
TARGET_VALUE_SEPARATOR = ';'
TARGET_NAME_COLUMN = 'targets'
TARGET_WEIGHT_COLUMN = 'target_weights'
REDESIGNED_FILENAME = '.redesigned_sequences.txt'
SUMMARY_FIELDS = ('campaign', 'scope', 'metric', 'samples', 'mean', 'std', 'min', 'max')
SUMMARY_FILENAME = 'summary.csv'
TRAJECTORY_ARCHIVE_SUFFIX = '.zip'
TRAJECTORY_SCOPE = 'trajectory'

def written_before_the_stages(project_folder: str) -> bool:
    if any(os.path.isdir(os.path.join(project_folder, stage)) for stage in DESIGN_STAGES):
        return False
    return any(os.path.exists(os.path.join(project_folder, name)) for name in LEGACY_STAGE_TABLES.values()) or any(os.path.isdir(os.path.join(project_folder, name)) for name in LEGACY_STAGE_FOLDERS.values())

def stage_folder(project_folder: str, stage: str) -> str:
    return os.path.join(project_folder, LEGACY_STAGE_FOLDERS.get(stage, stage) if written_before_the_stages(project_folder) else stage)

def stage_table(project_folder: str, stage: str) -> str:
    if written_before_the_stages(project_folder):
        return os.path.join(project_folder, LEGACY_STAGE_TABLES[stage])
    return os.path.join(project_folder, stage, STAGE_TABLE_NAMES[stage])

def accepted_table(project_folder: str) -> str:
    return os.path.join(project_folder, ACCEPTED_FILENAME) if written_before_the_stages(project_folder) else stage_table(project_folder, RANK_STAGE)

@contextmanager
def locked_campaign_folder(path: str):
    directory = os.path.dirname(path) or '.'
    os.makedirs(directory, exist_ok=True)
    folder = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(folder, fcntl.LOCK_EX)
        yield
    finally:
        os.close(folder)

def structure_paths(folder: str) -> list[str]:
    return sorted(str(path) for path in Path(folder).iterdir() if path.suffix.lower() in STRUCTURE_SUFFIXES) if os.path.isdir(folder) else []

def csv_row_count(path: str) -> int:
    if not os.path.exists(path):
        return 0
    with open(path, newline='') as csv_file:
        return max(0, sum(1 for _ in csv.reader(csv_file)) - 1)

def is_recorded_reading(value) -> bool:
    return isinstance(value, float) or (getattr(value, 'ndim', None) == 0 and getattr(value, 'dtype', None) is not None and value.dtype.kind == 'f')

DESIGN_IDENTITY_COLUMNS = ('rank', 'BC2_Rank', 'trajectory', 'design', 'length', 'outcome')
LEADING_CONFIDENCE_COLUMNS = ('Mol1_i_pTM', 'Mol1_Best_i_pTM', 'Mol1_iB_RMSD', 'Mol1_Fnat', 'Mol1_Epitope_RMSD', 'Mol1_Pose_RMSD', 'Mol1_Pose_Pass', 'Mol1_Status', RANKING_METRIC, 'i_pTM', 'pLDDT', 'pTM', 'i_pAE', 'Unbound_Binder_pLDDT', 'Target_pLDDT')
SEQUENCE_COLUMNS = ('Binder_Sequence', 'Interface_Binder_Residues', 'Interface_Target_Residues')
TRAILING_METADATA_COLUMNS = ('Timing', 'failed_filters', 'hash', 'phase', 'round', 'terminated', 'autotuned', TARGET_NAME_COLUMN, TARGET_WEIGHT_COLUMN, 'settings_core', 'settings_modality', 'settings_property', 'settings_target', 'settings_overrides')

def column_reading_order(column: str) -> int:
    base = column.split('.')[0]
    if column in DESIGN_IDENTITY_COLUMNS:
        return 0
    if column in TRAILING_METADATA_COLUMNS:
        return 5
    if base in SEQUENCE_COLUMNS:
        return 1
    if base in LEADING_CONFIDENCE_COLUMNS or column in LEADING_CONFIDENCE_COLUMNS:
        return 2
    return 4 if base in ALWAYS_SUPPRESSED_METRICS else 3

BAND_DECLARED_ORDERS = {0: DESIGN_IDENTITY_COLUMNS, 1: SEQUENCE_COLUMNS, 2: LEADING_CONFIDENCE_COLUMNS, 5: TRAILING_METADATA_COLUMNS}

def declared_column_position(column: str, band: int) -> int:
    declared = BAND_DECLARED_ORDERS.get(band, ())
    name = column if column in declared else column.split('.')[0]
    return declared.index(name) if name in declared else len(declared)

def ordered_csv_columns(column_names) -> list[str]:
    ordered = list(dict.fromkeys(column_names))
    return [column for band in range(6) for column in sorted((name for name in ordered if column_reading_order(name) == band), key=lambda name, band=band: (declared_column_position(name, band), ordered.index(name)))]

def recorded_row(row: dict) -> dict:
    return {name: recorded_number(value) if is_recorded_reading(value) else value for name, value in row.items()}

def append_metric_row(csv_path: str, row: dict) -> None:
    if os.path.exists(csv_path):
        try:
            file_size = os.path.getsize(csv_path)
        except OSError:
            file_size = 0
        if file_size > 0:
            with open(csv_path, 'rb') as raw_file:
                header_line = raw_file.readline()
                raw_file.seek(-1, os.SEEK_END)
                last_byte = raw_file.read(1)
            if header_line and last_byte == b'\n':
                existing_columns = next(csv.reader([header_line.decode('utf-8')]), [])
                if existing_columns and all(name in existing_columns for name in row) and ordered_csv_columns(existing_columns) == existing_columns:
                    with open(csv_path, 'a', newline='') as metrics_file:
                        writer = csv.DictWriter(metrics_file, fieldnames=existing_columns, restval='')
                        writer.writerow(recorded_row(row))
                        metrics_file.flush()
                    return
    previous_rows, column_names = ([], [])
    if os.path.exists(csv_path):
        with open(csv_path, newline='') as metrics_file:
            reader = csv.DictReader(metrics_file)
            previous_rows = list(reader)
            column_names = list(reader.fieldnames or [])
    column_names = ordered_csv_columns(column_names + [name for name in row if name not in column_names])
    os.makedirs(os.path.dirname(csv_path) or '.', exist_ok=True)
    partial_path = f'{csv_path}.{platform.node()}.{os.getpid()}.{threading.get_ident()}.partial'
    with open(partial_path, 'w', newline='') as metrics_file:
        writer = csv.DictWriter(metrics_file, fieldnames=column_names, restval='')
        writer.writeheader()
        writer.writerows(previous_rows + [recorded_row(row)])
    os.replace(partial_path, csv_path)

def append_campaign_metrics(csv_path: str, row: dict) -> None:
    #every recorded row carries the version that wrote it, so an old run is recognisable from its tables alone
    with locked_campaign_folder(csv_path):
        append_metric_row(csv_path, {**row, 'bindcraft_version': VERSION})

COMPLETED_TRAJECTORY = 'completed'
CLAIMS_DIRNAME = '.claims'
REDESIGNED_PENDING_FILENAME = '.redesigned_pending.json'
_PROCESS_SEQ_LOCKS: dict[str, tuple[str, int]] = {}
_PROCESS_SEQ_LOCKS_GUARD = threading.Lock()

def _pid_alive(pid: int) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    proc_stat = f'/proc/{pid}/stat'
    if os.path.exists(proc_stat):
        try:
            text = Path(proc_stat).read_text()
            rparen = text.rfind(')')
            if rparen != -1 and text[rparen + 2:rparen + 3] == 'Z':
                return False
        except OSError:
            pass
    return True

def _claim_lock_alive(project_folder: str, lock_name: str, host: str) -> bool:
    """Return True if a process-lifetime advisory flock file is actively held (or owned by a remote host)."""
    if host and host != platform.node():
        return True
    if not lock_name or os.path.basename(lock_name) != lock_name:
        return False
    lock_path = os.path.join(project_folder, CLAIMS_DIRNAME, lock_name)
    if not os.path.isfile(lock_path):
        return False
    try:
        fd = os.open(lock_path, os.O_RDWR)
    except OSError:
        return False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        except OSError:
            return True
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        return False
    finally:
        os.close(fd)

def _open_claim_lock(project_folder: str, lock_name: str, payload: dict) -> int:
    claims_dir = os.path.join(project_folder, CLAIMS_DIRNAME)
    os.makedirs(claims_dir, exist_ok=True)
    lock_path = os.path.join(claims_dir, lock_name)
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.ftruncate(fd, 0)
        os.write(fd, json.dumps(payload, sort_keys=True).encode('utf-8'))
        os.fsync(fd)
        return fd
    except BaseException:
        os.close(fd)
        raise

def _update_claim_lock(fd: int, payload: dict) -> None:
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        os.ftruncate(fd, 0)
        os.write(fd, json.dumps(payload, sort_keys=True).encode('utf-8'))
    except OSError:
        pass

def _close_and_unlink_claim_lock(project_folder: str, lock_name: str, fd: int | None) -> None:
    if lock_name and os.path.basename(lock_name) == lock_name:
        try:
            os.unlink(os.path.join(project_folder, CLAIMS_DIRNAME, lock_name))
        except OSError:
            pass
    if fd is not None:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass

def _safe_remove_orphan_trajectory_dir(project_folder: str, design: str) -> None:
    design = str(design or '').strip()
    if not design or os.path.basename(design) != design or design in ('.', '..'):
        return
    if os.sep in design or (os.altsep and os.altsep in design):
        return
    trajectories_dir = stage_folder(project_folder, TRAJECTORY_STAGE)
    if not os.path.isdir(trajectories_dir):
        return
    orphan_dir = os.path.join(trajectories_dir, design)
    if os.path.islink(orphan_dir) or not os.path.isdir(orphan_dir):
        return
    if os.path.exists(f'{orphan_dir}{TRAJECTORY_ARCHIVE_SUFFIX}'):
        return
    try:
        base_real = os.path.realpath(trajectories_dir)
        orphan_real = os.path.realpath(orphan_dir)
    except OSError:
        return
    if os.path.dirname(orphan_real) != base_real:
        return
    shutil.rmtree(orphan_dir, ignore_errors=True)

def _cleanup_process_sequence_locks() -> None:
    with _PROCESS_SEQ_LOCKS_GUARD:
        entries = list(_PROCESS_SEQ_LOCKS.items())
        _PROCESS_SEQ_LOCKS.clear()
    for root_real, (lock_name, fd) in entries:
        _close_and_unlink_claim_lock(root_real, lock_name, fd)

atexit.register(_cleanup_process_sequence_locks)

def _release_process_sequence_lock_if_idle(project_folder: str, pending: dict[str, dict]) -> None:
    root_real = os.path.realpath(project_folder)
    to_close: tuple[str, int] | None = None
    with _PROCESS_SEQ_LOCKS_GUARD:
        existing = _PROCESS_SEQ_LOCKS.get(root_real)
        if existing is not None:
            lock_name, fd = existing
            if not any(isinstance(info, dict) and info.get('lock_file') == lock_name for info in pending.values()):
                _PROCESS_SEQ_LOCKS.pop(root_real, None)
                to_close = (lock_name, fd)
    if to_close is not None:
        _close_and_unlink_claim_lock(root_real, to_close[0], to_close[1])

def _process_sequence_lock_name(project_folder: str) -> str:
    root_real = os.path.realpath(project_folder)
    with _PROCESS_SEQ_LOCKS_GUARD:
        existing = _PROCESS_SEQ_LOCKS.get(root_real)
        if existing is not None:
            lock_name, fd = existing
            if os.path.isfile(os.path.join(project_folder, CLAIMS_DIRNAME, lock_name)):
                return lock_name
            _close_and_unlink_claim_lock(project_folder, '', fd)
        lock_name = f'seq_{os.getpid()}_{uuid.uuid4().hex[:10]}.lock'
        fd = _open_claim_lock(project_folder, lock_name, {'host': platform.node(), 'pid': os.getpid()})
        _PROCESS_SEQ_LOCKS[root_real] = (lock_name, fd)
        return lock_name

class CampaignProgress:
    def __init__(self, project_folder: str, requested_designs: int, max_trajectories: int | None=None):
        self.project_folder = project_folder
        self.requested_designs = int(requested_designs)
        self.max_trajectories = max_trajectories
        self.state_path = os.path.join(project_folder, '.campaign_state.json')
        self._last_completed = 0
        self._last_in_flight = 0
        self._active_tokens: dict[int, tuple[str, str, int]] = {}  # traj_num -> (token, lock_name, fd)
        self.last_commit_reject_reason: str = ''
        os.makedirs(project_folder, exist_ok=True)

    def _durable_table_counts(self) -> tuple[list[dict], int, int, int]:
        traj_rows = read_metric_rows(stage_table(self.project_folder, TRAJECTORY_STAGE))
        max_traj_id = 0
        for row in traj_rows:
            raw = str(row.get('trajectory') or '').strip()
            if raw.isdigit():
                max_traj_id = max(max_traj_id, int(raw))
        completed = len(traj_rows)
        accepted = csv_row_count(accepted_table(self.project_folder))
        return traj_rows, completed, max_traj_id, accepted

    def _scan_claim_locks(self, committed_ids: set[str], committed_designs: set[str]) -> tuple[dict[str, dict], int]:
        """Reconstruct live claims from kernel-held `.claims/claim_*.lock` files and clean dead ones."""
        claims_dir = os.path.join(self.project_folder, CLAIMS_DIRNAME)
        live_active: dict[str, dict] = {}
        max_claim_id = 0
        if not os.path.isdir(claims_dir):
            return live_active, max_claim_id
        for entry in sorted(os.listdir(claims_dir)):
            if not (entry.startswith('claim_') and entry.endswith('.lock')):
                continue
            lock_path = os.path.join(claims_dir, entry)
            try:
                claim = json.loads(Path(lock_path).read_text())
            except (OSError, ValueError):
                claim = {}
            host = str(claim.get('host') or '')
            if _claim_lock_alive(self.project_folder, entry, host):
                traj_raw = claim.get('trajectory')
                if isinstance(traj_raw, int) and traj_raw > 0:
                    max_claim_id = max(max_claim_id, traj_raw)
                    design = str(claim.get('design') or '').strip()
                    already_counted = (str(traj_raw) in committed_ids) or bool(design and design in committed_designs)
                    live_active[str(traj_raw)] = {
                        'host': host,
                        'pid': claim.get('pid', -1),
                        'token': str(claim.get('token') or ''),
                        'lock_file': entry,
                        **({'design': design} if design else {}),
                        **({'already_counted': True} if already_counted else {}),
                    }
            else:
                design = str(claim.get('design') or '').strip()
                traj_key = str(claim.get('trajectory') or '').strip()
                if design and traj_key not in committed_ids and design not in committed_designs:
                    _safe_remove_orphan_trajectory_dir(self.project_folder, design)
                try:
                    os.unlink(lock_path)
                except OSError:
                    pass
        return live_active, max_claim_id

    def recovered_state(self) -> dict:
        traj_rows, completed, max_traj_id, accepted = self._durable_table_counts()
        committed_ids = {str(row.get('trajectory') or '').strip() for row in traj_rows if str(row.get('trajectory') or '').strip()}
        committed_designs = {str(row.get('design') or '').strip() for row in traj_rows if str(row.get('design') or '').strip()}
        live_active, max_claim_id = self._scan_claim_locks(committed_ids, committed_designs)
        return {
            'next_trajectory': max(completed, max_traj_id, max_claim_id),
            'completed': completed,
            'accepted': accepted,
            'active': live_active,
        }

    def _normalize_state(self, state) -> dict:
        if not isinstance(state, dict):
            return self.recovered_state()
        if 'completed' not in state:
            # Legacy v1.1.1 state counters could advance before durable publication; reconcile against durable tables.
            legacy_traj = max(0, int(state.get('trajectories', 0) or 0))
            _rows, dur_completed, max_traj_id, dur_accepted = self._durable_table_counts()
            state['completed'] = dur_completed
            state['next_trajectory'] = max(int(state.get('next_trajectory', 0) or 0), legacy_traj, dur_completed, max_traj_id)
            state['accepted'] = dur_accepted
        state.pop('trajectories', None)
        state['completed'] = max(0, int(state.get('completed', 0) or 0))
        state['next_trajectory'] = max(int(state.get('next_trajectory', 0) or 0), state['completed'])
        state['accepted'] = max(0, int(state.get('accepted', 0) or 0))
        raw_active = state.get('active')
        state['active'] = dict(raw_active) if isinstance(raw_active, dict) else {}
        return state

    def _is_claim_alive(self, traj_key: str, claim: dict) -> bool:
        host = str(claim.get('host') or '')
        if host and host != platform.node():
            return True
        lock_file = str(claim.get('lock_file') or '')
        if lock_file:
            return _claim_lock_alive(self.project_folder, lock_file, host)
        # Legacy active entry without a process-lifetime flock file: a same-PID entry not owned by
        # this CampaignProgress instance is stale (PID reuse), never live.
        pid = claim.get('pid', -1)
        if pid == os.getpid():
            return int(traj_key) in self._active_tokens if str(traj_key).isdigit() else False
        return _pid_alive(pid)

    def _reap_dead_claims(self, state: dict) -> bool:
        active = state.get('active')
        if not active:
            return False
        dead_keys = [
            traj_key
            for traj_key, claim in active.items()
            if not isinstance(claim, dict) or not self._is_claim_alive(traj_key, claim)
        ]
        if not dead_keys:
            return False
        traj_rows = read_metric_rows(stage_table(self.project_folder, TRAJECTORY_STAGE))
        committed_ids = {str(row.get('trajectory') or '').strip() for row in traj_rows if str(row.get('trajectory') or '').strip()}
        committed_designs = {str(row.get('design') or '').strip() for row in traj_rows if str(row.get('design') or '').strip()}
        reaped_committed = 0
        for traj_key in dead_keys:
            claim = active.pop(traj_key, {})
            if not isinstance(claim, dict):
                continue
            design = str(claim.get('design') or '').strip()
            was_committed = (str(traj_key) in committed_ids) or bool(design and design in committed_designs)
            if was_committed:
                if not claim.get('already_counted'):
                    reaped_committed += 1
            elif design:
                _safe_remove_orphan_trajectory_dir(self.project_folder, design)
            lock_file = str(claim.get('lock_file') or '')
            if lock_file and os.path.basename(lock_file) == lock_file:
                try:
                    os.unlink(os.path.join(self.project_folder, CLAIMS_DIRNAME, lock_file))
                except OSError:
                    pass
        if reaped_committed or len(traj_rows) > state['completed']:
            for live_key, live_claim in active.items():
                if not isinstance(live_claim, dict):
                    continue
                live_design = str(live_claim.get('design') or '').strip()
                if (str(live_key) in committed_ids) or bool(live_design and live_design in committed_designs):
                    live_claim['already_counted'] = True
            state['completed'] = max(state['completed'] + reaped_committed, len(traj_rows))
        table_path = accepted_table(self.project_folder)
        if os.path.exists(table_path):
            state['accepted'] = csv_row_count(table_path)
        ledger_path = os.path.join(self.project_folder, REDESIGNED_FILENAME)
        if os.path.exists(ledger_path):
            _resync_redesigned_ledger_locked(self.project_folder, ledger_path)
        return True

    @contextmanager
    def locked_progress(self):
        with locked_campaign_folder(self.state_path):
            try:
                loaded = json.loads(Path(self.state_path).read_text())
                state = self._normalize_state(loaded)
            except (OSError, ValueError) as unreadable:
                if os.path.exists(self.state_path):
                    print(f'campaign state rebuilt from the recorded tables: {self.state_path} was not readable ({unreadable})', flush=True)
                state = self.recovered_state()
            self._reap_dead_claims(state)
            yield state
            partial_path = f'{self.state_path}.{platform.node()}.{os.getpid()}.{threading.get_ident()}.partial'
            Path(partial_path).write_text(json.dumps(state, sort_keys=True))
            os.replace(partial_path, self.state_path)

    def is_complete(self) -> bool:
        if not os.path.exists(self.state_path) and not os.path.exists(stage_table(self.project_folder, TRAJECTORY_STAGE)) and not os.path.exists(accepted_table(self.project_folder)):
            return False
        with self.locked_progress() as state:
            if state['accepted'] >= self.requested_designs:
                return True
            return bool(self.max_trajectories and (state['completed'] + len(state['active'])) >= self.max_trajectories)

    def has_remaining_budget(self) -> bool:
        if not self.max_trajectories:
            return True
        return (self._last_completed + self._last_in_flight) < self.max_trajectories

    def claim_trajectory(self) -> tuple[int, int] | None:
        opened: tuple[int, str, int] | None = None
        try:
            with self.locked_progress() as state:
                if state['accepted'] >= self.requested_designs:
                    return None
                in_flight = len(state['active'])
                if self.max_trajectories and (state['completed'] + in_flight) >= self.max_trajectories:
                    return None
                state['next_trajectory'] += 1
                trajectory_number = state['next_trajectory']
                token = uuid.uuid4().hex[:12]
                lock_name = f'claim_{trajectory_number}_{token}.lock'
                claim_payload = {
                    'trajectory': trajectory_number,
                    'token': token,
                    'host': platform.node(),
                    'pid': os.getpid(),
                    'lock_file': lock_name,
                }
                fd = _open_claim_lock(self.project_folder, lock_name, claim_payload)
                opened = (trajectory_number, lock_name, fd)
                self._active_tokens[trajectory_number] = (token, lock_name, fd)
                state['active'][str(trajectory_number)] = claim_payload
                self._last_completed = state['completed']
                self._last_in_flight = len(state['active'])
                accepted = state['accepted']
            return trajectory_number, accepted
        except BaseException:
            if opened is not None:
                traj_num, lock_name, fd = opened
                self._active_tokens.pop(traj_num, None)
                _close_and_unlink_claim_lock(self.project_folder, lock_name, fd)
            raise

    def register_claim_design(self, trajectory_number: int, design: str) -> None:
        owned = self._active_tokens.get(trajectory_number)
        with self.locked_progress() as state:
            claim = state['active'].get(str(trajectory_number))
            if not isinstance(claim, dict):
                return
            claim_token = str(claim.get('token') or '')
            if claim_token and (owned is None or claim_token != owned[0]):
                return
            claim['design'] = design
            if owned is not None:
                _update_claim_lock(owned[2], claim)

    def finish_trajectory(self, trajectory_number: int, committed: bool=True) -> None:
        owned = self._active_tokens.pop(trajectory_number, None)
        try:
            with self.locked_progress() as state:
                claim = state['active'].get(str(trajectory_number))
                if isinstance(claim, dict):
                    claim_token = str(claim.get('token') or '')
                    if claim_token and (owned is None or claim_token != owned[0]):
                        return
                    state['active'].pop(str(trajectory_number), None)
                    if committed and not claim.get('already_counted'):
                        state['completed'] += 1
                elif committed and owned is not None:
                    # State file was recreated without our entry; sync idempotently against durable rows.
                    traj_rows = read_metric_rows(stage_table(self.project_folder, TRAJECTORY_STAGE))
                    if traj_rows:
                        committed_ids = {str(row.get('trajectory') or '').strip() for row in traj_rows if str(row.get('trajectory') or '').strip()}
                        committed_designs = {str(row.get('design') or '').strip() for row in traj_rows if str(row.get('design') or '').strip()}
                        for live_key, live_claim in state['active'].items():
                            if not isinstance(live_claim, dict):
                                continue
                            live_design = str(live_claim.get('design') or '').strip()
                            if (str(live_key) in committed_ids) or bool(live_design and live_design in committed_designs):
                                live_claim['already_counted'] = True
                        state['completed'] = max(state['completed'], len(traj_rows))
                    else:
                        state['completed'] += 1
        finally:
            if owned is not None:
                _close_and_unlink_claim_lock(self.project_folder, owned[1], owned[2])

    def commit_accepted_design(self, row: dict, metric: str=RANKING_METRIC) -> int | None:
        """Atomically enforce requested_designs & sequence uniqueness against durable rows, append+rank, and update accepted count.

        Returns the new accepted count, or None if rejected (see `self.last_commit_reject_reason`).
        """
        self.last_commit_reject_reason = ''
        table_path = accepted_table(self.project_folder)
        state_dir = os.path.realpath(os.path.dirname(self.state_path) or '.')
        table_dir = os.path.realpath(os.path.dirname(table_path) or '.')
        same_dir = (state_dir == table_dir)

        def _commit_under_rank_lock(state: dict) -> int | None:
            existing_rows = read_metric_rows(table_path)
            if len(existing_rows) >= self.requested_designs:
                state['accepted'] = len(existing_rows)
                self.last_commit_reject_reason = 'quota'
                return None
            design_id = str(row.get('design') or '').strip()
            if design_id and any(str(r.get('design') or '').strip() == design_id for r in existing_rows):
                state['accepted'] = len(existing_rows)
                self.last_commit_reject_reason = 'duplicate_design'
                return None
            norm_seq = str(row.get('Binder_Sequence') or '').replace('/', '').strip()
            if norm_seq and any(str(r.get('Binder_Sequence') or '').replace('/', '').strip() == norm_seq for r in existing_rows):
                state['accepted'] = len(existing_rows)
                self.last_commit_reject_reason = 'duplicate_sequence'
                return None
            _, total_rows = _append_and_rank_accepted_locked(self.project_folder, row, metric)
            state['accepted'] = total_rows
            return state['accepted']

        with self.locked_progress() as state:
            if same_dir:
                return _commit_under_rank_lock(state)
            with locked_campaign_folder(table_path):
                return _commit_under_rank_lock(state)

    def record_accepted_design(self) -> int:
        with self.locked_progress() as state:
            state['accepted'] += 1
            return state['accepted']

    def campaign_status(self) -> tuple[int, int]:
        with self.locked_progress() as state:
            return state['accepted'], state['completed']

def redesigned_binder_sequences(project_folder: str) -> set[str]:
    return {row['Binder_Sequence'].replace('/', '') for path in (stage_table(project_folder, REFOLD_STAGE), accepted_table(project_folder))
            for row in read_metric_rows(path) if row.get('Binder_Sequence')}

def _ensure_redesigned_ledger_locked(project_folder: str, path: str) -> set[str]:
    if not os.path.exists(path):
        seeds = sorted(redesigned_binder_sequences(project_folder))
        partial_path = f'{path}.{platform.node()}.{os.getpid()}.{threading.get_ident()}.partial'
        Path(partial_path).write_text(''.join(f'{drawn}\n' for drawn in seeds))
        os.replace(partial_path, path)
        return set(seeds)
    return set(Path(path).read_text().split())

def _resync_redesigned_ledger_locked(project_folder: str, path: str) -> set[str]:
    existing = _ensure_redesigned_ledger_locked(project_folder, path)
    durable = redesigned_binder_sequences(project_folder)
    missing = sorted(durable - existing)
    if missing:
        with open(path, 'a') as redesigned_file:
            redesigned_file.write(''.join(f'{seq}\n' for seq in missing))
        existing.update(missing)
    return existing

def _load_pending_sequences_locked(project_folder: str, pending_path: str) -> tuple[dict[str, dict], bool]:
    try:
        raw = json.loads(Path(pending_path).read_text()) if os.path.isfile(pending_path) else {}
    except (OSError, ValueError):
        raw = {}
    if not isinstance(raw, dict):
        raw = {}
    live: dict[str, dict] = {}
    live_locks: set[str] = set()
    reaped = False
    for seq, info in raw.items():
        if not isinstance(info, dict):
            reaped = True
            continue
        lock_name = str(info.get('lock_file') or '')
        host = str(info.get('host') or '')
        if _claim_lock_alive(project_folder, lock_name, host):
            live[seq] = info
            if lock_name:
                live_locks.add(lock_name)
        else:
            reaped = True
            if lock_name and os.path.basename(lock_name) == lock_name:
                try:
                    os.unlink(os.path.join(project_folder, CLAIMS_DIRNAME, lock_name))
                except OSError:
                    pass
    # Sweep any dead unreferenced `seq_*.lock` files left behind by crashed processes.
    claims_dir = os.path.join(project_folder, CLAIMS_DIRNAME)
    if os.path.isdir(claims_dir):
        for entry in os.listdir(claims_dir):
            if not (entry.startswith('seq_') and entry.endswith('.lock')) or entry in live_locks:
                continue
            if not _claim_lock_alive(project_folder, entry, ''):
                try:
                    os.unlink(os.path.join(claims_dir, entry))
                except OSError:
                    pass
    return live, reaped

def _write_pending_sequences_locked(pending_path: str, pending: dict[str, dict]) -> None:
    partial_path = f'{pending_path}.{platform.node()}.{os.getpid()}.{threading.get_ident()}.partial'
    Path(partial_path).write_text(json.dumps(pending, sort_keys=True))
    os.replace(partial_path, pending_path)

def claim_redesigned_sequence(project_folder: str, sequence: str) -> bool:
    """Atomically reserve `sequence` across concurrent workers; returns True if already seen/claimed."""
    path = os.path.join(project_folder, REDESIGNED_FILENAME)
    pending_path = os.path.join(project_folder, REDESIGNED_PENDING_FILENAME)
    with locked_campaign_folder(path):
        pending, reaped = _load_pending_sequences_locked(project_folder, pending_path)
        seen = _resync_redesigned_ledger_locked(project_folder, path) if reaped else _ensure_redesigned_ledger_locked(project_folder, path)
        if sequence in seen or sequence in pending:
            if reaped:
                _write_pending_sequences_locked(pending_path, pending)
            _release_process_sequence_lock_if_idle(project_folder, pending)
            return True
        lock_name = _process_sequence_lock_name(project_folder)
        pending[sequence] = {'host': platform.node(), 'lock_file': lock_name}
        try:
            _write_pending_sequences_locked(pending_path, pending)
        except BaseException:
            pending.pop(sequence, None)
            _release_process_sequence_lock_if_idle(project_folder, pending)
            raise
        return False

def release_redesigned_sequence(project_folder: str, sequence: str) -> None:
    """Release an uncommitted provisional sequence reservation owned by this process."""
    path = os.path.join(project_folder, REDESIGNED_FILENAME)
    pending_path = os.path.join(project_folder, REDESIGNED_PENDING_FILENAME)
    if not os.path.isfile(pending_path):
        _release_process_sequence_lock_if_idle(project_folder, {})
        return
    root_real = os.path.realpath(project_folder)
    with _PROCESS_SEQ_LOCKS_GUARD:
        owned = _PROCESS_SEQ_LOCKS.get(root_real)
        owned_lock = owned[0] if owned is not None else ''
    with locked_campaign_folder(path):
        pending, reaped = _load_pending_sequences_locked(project_folder, pending_path)
        if reaped:
            _resync_redesigned_ledger_locked(project_folder, path)
        entry = pending.get(sequence)
        removed = False
        if isinstance(entry, dict) and ((not entry.get('lock_file')) or (owned_lock and entry.get('lock_file') == owned_lock)):
            pending.pop(sequence, None)
            removed = True
        if removed or reaped:
            _write_pending_sequences_locked(pending_path, pending)
        _release_process_sequence_lock_if_idle(project_folder, pending)

def is_redesigned_sequence(project_folder: str, sequence: str) -> bool:
    """Read-only check whether a redesigned sequence has already been durably recorded."""
    path = os.path.join(project_folder, REDESIGNED_FILENAME)
    with locked_campaign_folder(path):
        return sequence in _ensure_redesigned_ledger_locked(project_folder, path)

def record_redesigned_sequence(project_folder: str, sequence: str) -> None:
    """Promote a redesigned sequence into the durable ledger after its refolded outputs are committed."""
    path = os.path.join(project_folder, REDESIGNED_FILENAME)
    pending_path = os.path.join(project_folder, REDESIGNED_PENDING_FILENAME)
    with locked_campaign_folder(path):
        pending: dict[str, dict] = {}
        reaped = False
        if os.path.isfile(pending_path):
            pending, reaped = _load_pending_sequences_locked(project_folder, pending_path)
        seen = _resync_redesigned_ledger_locked(project_folder, path) if reaped else _ensure_redesigned_ledger_locked(project_folder, path)
        if sequence not in seen:
            with open(path, 'a') as redesigned_file:
                redesigned_file.write(f'{sequence}\n')
        if os.path.isfile(pending_path):
            removed = pending.pop(sequence, None) is not None
            if removed or reaped:
                _write_pending_sequences_locked(pending_path, pending)
        _release_process_sequence_lock_if_idle(project_folder, pending)

def redesigned_sequence(project_folder: str, sequence: str) -> bool:
    path = os.path.join(project_folder, REDESIGNED_FILENAME)
    with locked_campaign_folder(path):
        seen = _ensure_redesigned_ledger_locked(project_folder, path)
        if sequence in seen:
            return True
        with open(path, 'a') as redesigned_file:
            redesigned_file.write(f'{sequence}\n')
        return False

def accepted_state_suffix(state: 'PreparedTargetState', protein_complex: dict) -> str:
    if not state.crop_index:
        return state.name
    residue_index = protein_complex[state.target_chain].residue_index
    return f'{state.source_target}_{int(residue_index[0]) + 1}-{int(residue_index[-1]) + 1}'

def accepted_state_suffixes(prepared_states, predictions) -> dict[str, str]:
    states = {state.name: state for state in prepared_states if state.name in predictions}
    if len(states) < 2:
        return {name: '' for name in states}
    return {name: f'_{accepted_state_suffix(state, predictions[name].protein_complex)}' for name, state in states.items()}

def trajectory_output_path(trajectory_directory: str, filename: str) -> str:
    return os.path.join(trajectory_directory, f'{os.path.basename(trajectory_directory.rstrip(os.sep))}_{filename}')

def numeric_value(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None

def weighted_target_order(prepared_states) -> tuple[tuple[str, float], ...]:
    return tuple((state.name, float(state.weight)) for state in sorted(prepared_states, key=lambda state: (-float(state.weight), state.name)))

def target_ordered_row(row: dict, targets: tuple[tuple[str, float], ...]) -> dict:
    if len(targets) < 2:
        return row
    target_names = [name for name, _ in targets]
    collapsed, per_target = {}, {}
    for name, value in row.items():
        base, _, state = name.rpartition('.')
        if base and state in target_names:
            per_target.setdefault(base, {})[state] = value
        else:
            collapsed[name] = value
    for base, readings in per_target.items():
        if base in collapsed:
            readings.setdefault(target_names[0], collapsed.pop(base))
        collapsed[base] = TARGET_VALUE_SEPARATOR.join('' if readings.get(state) is None else f'{recorded_number(readings[state]):g}' if isinstance(readings[state], float) else str(readings[state]) for state in target_names)
    collapsed[TARGET_NAME_COLUMN] = TARGET_VALUE_SEPARATOR.join(target_names)
    collapsed[TARGET_WEIGHT_COLUMN] = TARGET_VALUE_SEPARATOR.join(f'{weight:g}' for _, weight in targets)
    return collapsed

def recorded_target_values(value) -> list[float]:
    if value is None:
        return []
    return [number for number in (numeric_value(part) for part in str(value).split(TARGET_VALUE_SEPARATOR)) if number is not None]

def per_target_readings(row: dict, metric: str) -> dict[str, float]:
    raw = row.get(metric)
    if raw is None:
        return {}
    raw_parts = str(raw).split(TARGET_VALUE_SEPARATOR)
    names = [name for name in str(row.get(TARGET_NAME_COLUMN) or '').split(TARGET_VALUE_SEPARATOR) if name]
    if len(names) == len(raw_parts):
        return {name: number for name, part in zip(names, raw_parts) if (number := numeric_value(part)) is not None}
    values = [number for part in raw_parts if (number := numeric_value(part)) is not None]
    if len(names) != len(values):
        names = [str(position) for position in range(len(values))] if len(values) > 1 else ['']
    return dict(zip(names, values))

def mean_target_value(value) -> float | None:
    values = recorded_target_values(value)
    return statistics.fmean(values) if values else None

def on_target_mean(row: dict, metric: str) -> float | None:
    #rank on the attract (positive-weight) targets only: preserve positional alignment across empty `;` slots so a missing positive target never averages in a detarget reading
    raw = row.get(metric)
    if raw is None:
        return None
    parsed_parts = [numeric_value(part) for part in str(raw).split(TARGET_VALUE_SEPARATOR)]
    raw_weights = row.get(TARGET_WEIGHT_COLUMN)
    if raw_weights is not None:
        weight_parts = [numeric_value(part) for part in str(raw_weights).split(TARGET_VALUE_SEPARATOR)]
        if len(weight_parts) == len(parsed_parts):
            attract = [value for value, weight in zip(parsed_parts, weight_parts) if value is not None and weight is not None and weight > 0]
            if attract:
                return statistics.fmean(attract)
            if any(weight is not None and weight > 0 for weight in weight_parts):
                return None
    values = [value for value in parsed_parts if value is not None]
    return statistics.fmean(values) if values else None

def read_metric_rows(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, newline='') as metrics_file:
        return list(csv.DictReader(metrics_file))

def timing_stamp(**fields) -> str:
    return ';'.join(f'{name}={round(value, 2) if isinstance(value, float) else value}' for name, value in fields.items())

def parse_timing(cell: str) -> dict[str, str]:
    return {name: value for name, _, value in (pair.partition('=') for pair in cell.split(';')) if name}

def campaign_timing(project_folder: str) -> dict:
    trajectory_rows, candidate_rows = read_metric_rows(stage_table(project_folder, TRAJECTORY_STAGE)), read_metric_rows(stage_table(project_folder, REFOLD_STAGE))
    designs: dict[str, dict] = {}
    for row in trajectory_rows:
        stamp = parse_timing(row.get('Timing', ''))
        if stamp:
            designs[row['design']] = {'worker': stamp.get('worker', ''), 'compiled': stamp.get('compiled') == '1', 'design_seconds': float(stamp.get('design', 0.0)), 'reprediction_seconds': 0.0}
    for row in candidate_rows:
        stamp, design = parse_timing(row.get('Timing', '')), row.get('design', '').rsplit('_candidate', 1)[0]
        if stamp and design in designs:
            designs[design]['reprediction_seconds'] += float(stamp.get('reprediction', 0.0))
    stamps = [stamp for stamp in (parse_timing(row.get('Timing', '')) for row in trajectory_rows + candidate_rows) if stamp.get('start')]
    workers = sorted({design['worker'] for design in designs.values()})
    return {'designs': designs, 'design_count': len(designs),
            'wall_seconds': max((float(stamp['start']) + float(stamp.get('design') or stamp.get('reprediction') or 0.0) for stamp in stamps), default=0.0) - min((float(stamp['start']) for stamp in stamps), default=0.0),
            'per_worker': {worker: {'designs': sum(design['worker'] == worker for design in designs.values()),
                                    'design_seconds': sum(design['design_seconds'] for design in designs.values() if design['worker'] == worker),
                                    'reprediction_seconds': sum(design['reprediction_seconds'] for design in designs.values() if design['worker'] == worker)} for worker in workers}}

def trajectory_metric_means(metric_rows: list[dict]) -> dict[tuple[str, str], float]:
    recorded_values: dict[tuple[str, str], list[float]] = {}
    for row in metric_rows:
        design_stage = row.get('phase') or TRAJECTORY_SCOPE
        for metric, value in row.items():
            number = numeric_value(value) if metric not in ('phase', 'round') else None
            if number is None:
                continue
            for scope in dict.fromkeys((design_stage, TRAJECTORY_SCOPE)):
                recorded_values.setdefault((scope, metric), []).append(number)
    return {key: statistics.fmean(values) for key, values in recorded_values.items()}

def summary_row(campaign: str, scope: str, metric: str, values: list[float]) -> dict:
    return {'campaign': campaign, 'scope': scope, 'metric': metric, 'samples': len(values), 'mean': statistics.fmean(values), 'std': statistics.pstdev(values) if len(values) > 1 else 0.0, 'min': min(values), 'max': max(values)}

def claimed_trajectory_directory(trajectory_directory: str) -> bool:
    if os.path.exists(f'{trajectory_directory}{TRAJECTORY_ARCHIVE_SUFFIX}'):
        return False
    try:
        os.makedirs(trajectory_directory)
        return True
    except FileExistsError:
        return False

def trajectory_directories(project_folder: str) -> list[str]:
    trajectories_directory = stage_folder(project_folder, TRAJECTORY_STAGE)
    return [os.path.join(trajectories_directory, name) for name in sorted(os.listdir(trajectories_directory)) if os.path.isdir(os.path.join(trajectories_directory, name))] if os.path.isdir(trajectories_directory) else []

def trajectory_archives(project_folder: str) -> list[str]:
    trajectories_directory = stage_folder(project_folder, TRAJECTORY_STAGE)
    return sorted(str(path) for path in Path(trajectories_directory).glob(f'*{TRAJECTORY_ARCHIVE_SUFFIX}')) if os.path.isdir(trajectories_directory) else []

def archived_metric_rows(archive_path: str, filename: str) -> list[dict]:
    with zipfile.ZipFile(archive_path) as archive:
        member = next((entry for entry in archive.namelist() if os.path.basename(entry).endswith(filename)), None)
        return list(csv.DictReader(io.TextIOWrapper(archive.open(member), newline=''))) if member else []

def trajectory_metric_rows(project_folder: str, filename: str='losses.csv') -> list[list[dict]]:
    archives = trajectory_archives(project_folder)
    archived_names = {os.path.basename(path)[:-len(TRAJECTORY_ARCHIVE_SUFFIX)] for path in archives}
    unarchived_dirs = [directory for directory in trajectory_directories(project_folder) if os.path.basename(directory) not in archived_names]
    return [read_metric_rows(trajectory_output_path(directory, filename)) for directory in unarchived_dirs] + [archived_metric_rows(path, filename) for path in archives]

def recorded_trajectory_rows(project_folder: str, design: str, filename: str='losses.csv') -> list[dict]:
    trajectory_directory = os.path.join(stage_folder(project_folder, TRAJECTORY_STAGE), design)
    archive_path = f'{trajectory_directory}{TRAJECTORY_ARCHIVE_SUFFIX}'
    if os.path.isdir(trajectory_directory):
        return read_metric_rows(trajectory_output_path(trajectory_directory, filename))
    return archived_metric_rows(archive_path, filename) if os.path.exists(archive_path) else []

def archive_trajectory_folder(trajectory_directory: str) -> str | None:
    if not os.path.isdir(trajectory_directory):
        return None
    archive_path = f'{trajectory_directory}{TRAJECTORY_ARCHIVE_SUFFIX}'
    partial_path = f'{archive_path}.{platform.node()}.{os.getpid()}.{threading.get_ident()}.partial'
    with zipfile.ZipFile(partial_path, 'w', zipfile.ZIP_DEFLATED) as archive:
        for directory, _, filenames in os.walk(trajectory_directory):
            for filename in sorted(filenames):
                written_path = os.path.join(directory, filename)
                archive.write(written_path, os.path.relpath(written_path, os.path.dirname(trajectory_directory)))
    os.replace(partial_path, archive_path)
    shutil.rmtree(trajectory_directory)
    return archive_path

DISCARDED_TRAJECTORY_SUFFIXES = ('.cif', '.pdb', '.npz')

def discard_trajectory_structures(trajectory_directory: str) -> int:
    discarded = [path for path in Path(trajectory_directory).rglob('*') if path.is_file() and path.suffix.lower() in DISCARDED_TRAJECTORY_SUFFIXES] if os.path.isdir(trajectory_directory) else []
    for path in discarded:
        path.unlink()
    return len(discarded)

def restore_trajectory_archive(archive_path: str) -> str:
    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(os.path.dirname(archive_path))
    os.remove(archive_path)
    return archive_path[:-len(TRAJECTORY_ARCHIVE_SUFFIX)]

def archive_campaign_trajectories(project_folder: str) -> list[str]:
    return [path for path in (archive_trajectory_folder(directory) for directory in trajectory_directories(project_folder)) if path]

def restore_campaign_trajectories(project_folder: str) -> list[str]:
    return [restore_trajectory_archive(archive_path) for archive_path in trajectory_archives(project_folder)]

def campaign_status_counts(project_folder: str, recorded_trajectories: int) -> dict[str, float]:
    trajectory_rows = read_metric_rows(stage_table(project_folder, TRAJECTORY_STAGE))
    accepted_rows = read_metric_rows(accepted_table(project_folder))
    candidate_rows = read_metric_rows(stage_table(project_folder, REFOLD_STAGE))
    terminated_stages = Counter((row.get('terminated') or 'completed') for row in trajectory_rows)
    counts = {'trajectories': float(max(len(trajectory_rows), recorded_trajectories)), 'redesign_candidates': float(len(candidate_rows)), 'accepted_designs': float(len(accepted_rows))}
    counts.update({f'terminated:{stage}': float(count) for stage, count in sorted(terminated_stages.items())})
    return counts

def summarize_campaign(project_folder: str, campaign: str | None=None) -> list[dict]:
    campaign = campaign or os.path.basename(os.path.normpath(project_folder))
    recorded_values: dict[tuple[str, str], list[float]] = {}
    recorded_trajectories = 0
    for metric_rows in trajectory_metric_rows(project_folder):
        if not metric_rows:
            continue
        recorded_trajectories += 1
        for key, value in trajectory_metric_means(metric_rows).items():
            recorded_values.setdefault(key, []).append(value)
    for scope, path in (('final', stage_table(project_folder, TRAJECTORY_STAGE)), ('candidate', stage_table(project_folder, REFOLD_STAGE)), ('accepted', accepted_table(project_folder))):
        for row in read_metric_rows(path):
            for metric, value in row.items():
                if metric in ('rank', 'BC2_Rank', 'design', 'terminated', 'failed_filters', 'Mol1_Status', TARGET_NAME_COLUMN, TARGET_WEIGHT_COLUMN):
                    continue
                for target_name, number in per_target_readings(row, metric).items():
                    recorded_values.setdefault((f'{scope}:{target_name}' if target_name else scope, metric), []).append(number)
    status_rows = [summary_row(campaign, 'campaign', metric, [count]) for metric, count in campaign_status_counts(project_folder, recorded_trajectories).items()]
    return status_rows + [summary_row(campaign, scope, metric, values) for (scope, metric), values in sorted(recorded_values.items())]

def write_csv_rows(rows: list[dict], path: str, column_names=SUMMARY_FIELDS) -> str:
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    partial_path = f'{path}.{platform.node()}.{os.getpid()}.{threading.get_ident()}.partial'
    with open(partial_path, 'w', newline='') as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(column_names), restval='')
        writer.writeheader()
        writer.writerows([recorded_row(row) for row in rows])
    os.replace(partial_path, path)
    return path

def write_campaign_summary(project_folder: str, campaign: str | None=None) -> str | None:
    rows = summarize_campaign(project_folder, campaign)
    return write_csv_rows(rows, os.path.join(project_folder, SUMMARY_FILENAME)) if rows else None

def ranking_value(row: dict, metric: str) -> float:
    value = on_target_mean(row, metric)
    return -math.inf if value is None else value

def accepted_structure_present(rank_folder: str, design: str) -> bool:
    written = list(Path(rank_folder).glob(f'{design}.cif')) + list(Path(rank_folder).glob(f'{design}_*.cif'))
    return any(not path.name.endswith('_monomer.cif') for path in written)

def _prior_bc2_tie_key(row: dict, orig_idx: int, total: int, already_mol1_ranked: bool) -> tuple[int, int]:
    raw_bc2 = str(row.get('BC2_Rank') or '').strip()
    if raw_bc2.isdigit():
        return (0, int(raw_bc2))
    if not already_mol1_ranked:
        raw_rank = str(row.get('rank') or '').strip()
        if raw_rank.isdigit():
            return (0, int(raw_rank))
    return (1, total + orig_idx)

def _rank_rows_with_mol1(rows: list[dict], bc2_metric: str=RANKING_METRIC) -> list[dict]:
    from bindcraft._mol1 import has_mol1_scores, mol1_row_sort_key
    indexed = list(enumerate(rows))
    already_mol1 = has_mol1_scores(rows) and any(str(r.get('BC2_Rank') or '').strip().isdigit() for r in rows)
    total = len(rows)
    bc2_sorted = sorted(
        indexed,
        key=lambda pair: (-ranking_value(pair[1], bc2_metric), _prior_bc2_tie_key(pair[1], pair[0], total, already_mol1), pair[0]),
    )
    bc2_ranks = {orig_idx: pos for pos, (orig_idx, _) in enumerate(bc2_sorted, start=1)}
    enriched = [{**row, 'BC2_Rank': bc2_ranks[orig_idx]} for orig_idx, row in indexed]
    ordered = sorted(enriched, key=lambda row: mol1_row_sort_key(row, on_target_mean_fn=on_target_mean, bc2_metric=bc2_metric))
    return [{**row, 'rank': rank} for rank, row in enumerate(ordered, start=1)]

def _write_ranked_rows(project_folder: str, accepted_rows: list[dict], metric: str) -> str | None:
    if not accepted_rows:
        return None
    from bindcraft._mol1 import has_mol1_scores
    use_mol1 = metric == 'Mol1_i_pTM' or (metric == RANKING_METRIC and has_mol1_scores(accepted_rows))
    if use_mol1:
        ranked_rows = _rank_rows_with_mol1(accepted_rows, bc2_metric=RANKING_METRIC)
    else:
        ranked_rows = [{**row, 'rank': rank} for rank, row in enumerate(sorted(accepted_rows, key=lambda row: -ranking_value(row, metric)), start=1)]
    all_columns = list(dict.fromkeys(name for row in ranked_rows for name in row))
    return write_csv_rows(ranked_rows, stage_table(project_folder, RANK_STAGE), ordered_csv_columns(all_columns))

def _merge_legacy_mol1_enrichments(project_folder: str, rows: list[dict]) -> list[dict]:
    """In legacy flat layouts (`accepted.csv` != `ranked.csv`), preserve prior Mol-1 enrichments from `ranked.csv`."""
    acc_path = accepted_table(project_folder)
    rank_path = stage_table(project_folder, RANK_STAGE)
    if acc_path == rank_path or not os.path.exists(rank_path):
        return rows
    ranked_by_design = {
        str(r.get('design') or ''): r
        for r in read_metric_rows(rank_path)
        if str(r.get('design') or '')
    }
    if not ranked_by_design:
        return rows
    merged = []
    for row in rows:
        prior = ranked_by_design.get(str(row.get('design') or ''))
        if prior:
            carried = {
                k: v for k, v in prior.items()
                if (k.startswith('Mol1_') or k == 'BC2_Rank') and v not in ('', None) and not row.get(k)
            }
            merged.append({**row, **carried} if carried else row)
        else:
            merged.append(row)
    return merged

def write_ranked_designs(project_folder: str, metric: str, reconcile: bool=False) -> str | None:
    acc_path = accepted_table(project_folder)
    rank_path = stage_table(project_folder, RANK_STAGE)
    original_rows = read_metric_rows(acc_path)
    accepted_rows = _merge_legacy_mol1_enrichments(project_folder, original_rows)
    if reconcile:
        rank_folder = stage_folder(project_folder, RANK_STAGE)
        accepted_rows = [row for row in accepted_rows if accepted_structure_present(rank_folder, row.get('design', ''))]
        if acc_path != rank_path and len(accepted_rows) != len(original_rows):
            acc_cols = ordered_csv_columns(name for row in (original_rows or accepted_rows) for name in row)
            if acc_cols:
                surviving_designs = {str(r.get('design') or '') for r in accepted_rows}
                surviving_acc = [r for r in original_rows if str(r.get('design') or '') in surviving_designs]
                write_csv_rows(surviving_acc, acc_path, acc_cols)
        if not accepted_rows and original_rows:
            cols = ordered_csv_columns(name for row in original_rows for name in row)
            return write_csv_rows([], rank_path, cols)
    return _write_ranked_rows(project_folder, accepted_rows, metric)

def rank_accepted_designs(project_folder: str, metric: str=RANKING_METRIC) -> str | None:
    acc_path = accepted_table(project_folder)
    if not os.path.exists(acc_path):
        return None
    with locked_campaign_folder(acc_path):
        written = write_ranked_designs(project_folder, metric, reconcile=True)
        remaining = csv_row_count(stage_table(project_folder, RANK_STAGE))
    state_path = os.path.join(project_folder, '.campaign_state.json')
    if os.path.exists(state_path):
        prog = CampaignProgress(project_folder, 0)
        with prog.locked_progress() as state:
            state['accepted'] = remaining
    return written

def _append_and_rank_accepted_locked(project_folder: str, row: dict, metric: str=RANKING_METRIC) -> tuple[str | None, int]:
    """Append one accepted row and rank in a single atomic write when accepted and ranked share one CSV."""
    acc_path = accepted_table(project_folder)
    rank_path = stage_table(project_folder, RANK_STAGE)
    existing_rows = read_metric_rows(acc_path)
    design_id = str(row.get('design') or '').strip()
    if design_id and any(str(r.get('design') or '').strip() == design_id for r in existing_rows):
        written = _write_ranked_rows(project_folder, _merge_legacy_mol1_enrichments(project_folder, existing_rows), metric)
        return written, len(existing_rows)
    updated_rows = existing_rows + [recorded_row(row)]
    if acc_path == rank_path:
        written = _write_ranked_rows(project_folder, updated_rows, metric)
        return written, len(updated_rows)
    # Legacy flat layout keeps accepted.csv separate from ranked.csv.
    append_metric_row(acc_path, row)
    written = _write_ranked_rows(project_folder, _merge_legacy_mol1_enrichments(project_folder, updated_rows), metric)
    return written, len(updated_rows)

def append_accepted_design(project_folder: str, row: dict, metric: str=RANKING_METRIC) -> str | None:
    with locked_campaign_folder(accepted_table(project_folder)):
        written, _ = _append_and_rank_accepted_locked(project_folder, row, metric)
        return written

def update_accepted_design_metrics(project_folder: str, updates_by_design: dict[str, dict], metric: str=RANKING_METRIC) -> str | None:
    if not updates_by_design:
        return None
    table_path = accepted_table(project_folder)
    if not os.path.exists(table_path):
        return None
    with locked_campaign_folder(table_path):
        rows = _merge_legacy_mol1_enrichments(project_folder, read_metric_rows(table_path))
        if not rows:
            return None
        merged = [{**row, **updates_by_design[row.get('design', '')]} if row.get('design', '') in updates_by_design else row for row in rows]
        return _write_ranked_rows(project_folder, merged, metric)

@functools.cache
def source_revision() -> str:
    source_tree = str(Path(__file__).resolve().parents[1])
    try:
        revision = subprocess.run(['git', '-C', source_tree, 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        for pkg in ('turbocraft2', 'bindcraft'):
            try:
                return f'{pkg} {version(pkg)}'
            except PackageNotFoundError:
                continue
        return 'unknown source'
    uncommitted = subprocess.run(['git', '-C', source_tree, 'status', '--porcelain'], capture_output=True, text=True).stdout.strip()
    return f'{revision}-dirty' if uncommitted else revision

def campaign_modality_switches(settings: dict) -> tuple[str, ...]:
    from bindcraft.parameter_sweep import modality_loss_weight_axes
    from bindcraft.settings import requested_campaign_features
    return tuple(feature.switch for feature in requested_campaign_features(settings) if feature.switch) + modality_loss_weight_axes(settings)

def json_compatible(value):
    if isinstance(value, Mapping):
        return {name: json_compatible(item) for name, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_compatible(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return 'NaN' if math.isnan(value) else ('Infinity' if value > 0 else '-Infinity')
    return value

def settings_digest(settings: dict) -> str:
    return hashlib.sha256(json.dumps(json_compatible(settings), indent=2, sort_keys=True, default=str).encode()).hexdigest()[:12]

def campaign_facts(design_settings: 'BinderDesignSettings') -> dict[str, str]:
    settings = design_settings.settings
    lengths = design_settings.binder.lengths
    facts = {'targets': ' '.join(f'{state.name}({state.objective})' for state in design_settings.prepared_states),
             'hotspots': ' '.join(f'{state.name}:{state.hotspots}' for state in design_settings.prepared_states if state.hotspots),
             'binder_length_range': f'{min(lengths)}-{max(lengths)}' if lengths else '',
             'modality_switches': ' '.join(campaign_modality_switches(settings)),
             'settings_digest': settings_digest(settings),
             'written': datetime.now(timezone.utc).isoformat(timespec='seconds')}
    return {name: value for name, value in facts.items() if value}

def structure_metadata(campaign: str, metrics: dict, design_settings: 'BinderDesignSettings | None'=None, **labels: str) -> dict:
    scalars = {name: recorded_number(value) for name, value in metrics.items() if isinstance(value, (int, float)) or (hasattr(value, 'ndim') and value.ndim == 0)}
    return {'bindcraft_version': VERSION, 'bindcraft_revision': source_revision(), **({'campaign': campaign} if campaign else {}), **(campaign_facts(design_settings) if design_settings is not None else {}), **labels, **scalars}

def reprediction_facts(mpnn_model: 'ProteinMPNNSequenceModel', validation_model: 'AlphaFoldDesignModel') -> dict[str, str]:
    return {'mpnn_model': str(mpnn_model.model_name), 'mpnn_variant': str(mpnn_model.variant), 'mpnn_temperature': str(mpnn_model.temperature), 'validation_recycles': str(validation_model.num_recycle)}

def flagged_residue_spans(chain_letter: str, protein, flag: ResidueFlags) -> list[str]:
    numbers = [number for number, flags in zip(protein.residue_index.tolist(), protein.flags.tolist()) if flags & int(flag)]
    runs = []
    for number in numbers:
        if runs and number == runs[-1][-1] + 1:
            runs[-1].append(number)
        else:
            runs.append([number])
    return [f'{chain_letter}{run[0]}' if len(run) == 1 else f'{chain_letter}{run[0]}-{run[-1]}' for run in runs]

def designed_span_stamp(protein_complex: dict, receptor_chains: dict[str, tuple[tuple[str, int, int], ...]] | None=None) -> dict[str, str]:
    from bindcraft.protein import is_binder_chain, written_chains
    #the letter a written structure gives the binder moves when a multi-chain receptor takes more than one, so the spans are read off the same split
    letters = {written.complex_chain: written.letter for written in written_chains(protein_complex, receptor_chains)}
    stamped = {}
    for name, flag in (('redesigned_residues', ResidueFlags.DESIGN), ('paratope_residues', ResidueFlags.CONTACT)):
        spans = [span for chain in sorted(protein_complex) if is_binder_chain(chain) for span in flagged_residue_spans(letters[chain], protein_complex[chain], flag)]
        if spans:
            stamped[name] = ','.join(spans)
    return stamped

def drawn_weight_stamp(drawn: dict) -> dict[str, str]:
    return {name: f'{value:g}' for name, value in drawn.items() if name.startswith('weights_')}

def model_score_stamp(model_metrics: dict[str, dict[str, float]]) -> dict[str, float]:
    return {f'{metric}.{model_name}': recorded_number(value) for model_name, metrics in model_metrics.items() for metric, value in metrics.items() if isinstance(value, (int, float)) and not isinstance(value, bool)}

def design_model_scores(structure: str) -> dict[str, dict[str, float]]:
    from bindcraft.protein import read_structure_metadata, stamp_keyword
    stamp = read_structure_metadata(structure)
    models = tuple(stamp.get('validation_models', '').split())
    scores: dict[str, dict[str, float]] = {}
    for name, value in stamp.items():
        model_name = next((model for model in models if name.endswith(stamp_keyword(f'.{model}'))), None)
        if model_name is None:
            continue
        scores.setdefault(model_name, {})[name[:-len(model_name) - 1]] = float(value)
    return scores

CAMPAIGN_METADATA_FORMAT = 2

def _checkpoint_summary(path: str) -> dict[str, int]:
    try:
        return {'size_bytes': os.path.getsize(path)}
    except OSError:
        return {}

def read_campaign_metadata_record(project_folder: str) -> dict | None:
    """Read authoritative campaign metadata, preferring canonical format >= 2 over legacy hashed siblings."""
    root = Path(project_folder)
    if not root.is_dir():
        return None
    base_path = root / f'{CAMPAIGN_METADATA_NAME}.json'
    base_payload: dict | None = None
    if base_path.is_file():
        try:
            loaded = json.loads(base_path.read_text())
            if isinstance(loaded, dict) and isinstance(loaded.get('settings'), dict):
                base_payload = loaded
        except (OSError, ValueError):
            base_payload = None
    if base_payload is not None and int(base_payload.get('metadata_format') or 1) >= CAMPAIGN_METADATA_FORMAT:
        return base_payload
    siblings = sorted(
        root.glob(f'{CAMPAIGN_METADATA_NAME}_*.json'),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for path in siblings:
        try:
            loaded = json.loads(path.read_text())
            if isinstance(loaded, dict) and isinstance(loaded.get('settings'), dict):
                return loaded
        except (OSError, ValueError):
            continue
    return base_payload

def read_campaign_metadata_settings(project_folder: str) -> dict:
    record = read_campaign_metadata_record(project_folder)
    return dict(record['settings']) if record and isinstance(record.get('settings'), dict) else {}

def write_campaign_metadata(project_folder: str, settings: dict, settings_path: str, checkpoint_paths: tuple[str, ...], metadata: dict[str, str] | None=None) -> str:
    from bindcraft.settings import resolved_campaign_facts
    lengths = sampled_binder_lengths(settings)
    os.makedirs(project_folder, exist_ok=True)
    metadata_path = os.path.join(project_folder, f'{CAMPAIGN_METADATA_NAME}.json')
    existing = read_campaign_metadata_record(project_folder)
    original_settings = None
    if existing is not None:
        prev_orig = existing.get('original_settings')
        prev_settings = prev_orig if isinstance(prev_orig, dict) else existing.get('settings')
        if isinstance(prev_settings, dict) and json_compatible(prev_settings) != json_compatible(settings):
            original_settings = prev_settings
    record = {
        'metadata_format': CAMPAIGN_METADATA_FORMAT,
        'version': VERSION,
        'revision': source_revision(),
        'settings_path': str(Path(settings_path).resolve()),
        'settings': settings,
        **({'original_settings': original_settings} if original_settings is not None else {}),
        'resolved': resolved_campaign_facts(settings),
        **({'sampled_binder_lengths': length_choices(lengths)} if lengths else {}),
        'settings_digest': settings_digest(settings),
        'checkpoints': {path: _checkpoint_summary(path) for path in checkpoint_paths},
        **({'metadata': metadata} if metadata else {}),
    }
    record_text = json.dumps(json_compatible(record), indent=2, sort_keys=True)
    partial_path = f'{metadata_path}.{platform.node()}.{os.getpid()}.{threading.get_ident()}.partial'
    Path(partial_path).write_text(record_text)
    os.replace(partial_path, metadata_path)
    print(campaign_metadata_written(record['version'], record['settings_path'], metadata_path), flush=True)
    return metadata_path

def _has_campaign_stage(path: str) -> bool:
    return any(
        os.path.exists(stage_table(path, stage)) or os.path.isdir(stage_folder(path, stage))
        for stage in DESIGN_STAGES
    ) or os.path.exists(accepted_table(path))

def campaign_folders(path: str) -> list[str]:
    if not os.path.isdir(path):
        return []
    if _has_campaign_stage(path):
        return [path]
    subfolders = [
        os.path.join(path, name)
        for name in sorted(os.listdir(path))
        if os.path.isdir(os.path.join(path, name)) and not name.startswith('.')
    ]
    matched = [sub for sub in subfolders if _has_campaign_stage(sub)]
    return matched or subfolders

def main(arguments: list[str] | None=None) -> None:
    paths = list(sys.argv[1:] if arguments is None else arguments) or [DEFAULT_PROJECT_FOLDER]
    if {'-h', '--help'} & set(paths):
        print('usage: bindcraft campaign_output [<campaign folder> ...]')
        return
    from bindcraft._mol1 import has_mol1_scores
    combined: list[dict] = []
    for path in paths:
        for project_folder in campaign_folders(path):
            ranked_path = rank_accepted_designs(project_folder)
            if ranked_path:
                ranked_metric = 'Mol1_i_pTM' if has_mol1_scores(read_metric_rows(ranked_path)) else RANKING_METRIC
                print(f'{os.path.basename(os.path.normpath(project_folder))} accepted designs ranked by {ranked_metric}: {ranked_path}', flush=True)
            rows = summarize_campaign(project_folder)
            if not rows:
                continue
            write_csv_rows(rows, os.path.join(project_folder, SUMMARY_FILENAME))
            combined.extend(rows)
        if len(campaign_folders(path)) > 1:
            write_csv_rows([row for row in combined], os.path.join(path, SUMMARY_FILENAME))
    for row in combined:
        if row['scope'] == 'campaign':
            print(f"{row['campaign']} {row['metric']}={row['mean']:g}", flush=True)
    print(f'{len(combined)} summary rows over {len({row["campaign"] for row in combined})} campaign(s)', flush=True)
if __name__ == '__main__':
    main()
