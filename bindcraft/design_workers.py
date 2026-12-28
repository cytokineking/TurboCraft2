# Portions Copyright (c) 2026 Martin Pacesa, University of Zurich, and the BindCraft2 contributors (see LICENSES/BindCraft2-SAL.txt).
# Modifications and additions Copyright (c) 2026 Ariax Bio, LLC (see LICENSE).
# SPDX-License-Identifier: LicenseRef-BindCraft2-SAL AND LicenseRef-AriaxBio-SAL-1.1
from bindcraft._engine import metal as metal_engine
import ctypes
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
import tempfile
from collections.abc import Mapping

DESIGN_ACTIVATION_BYTES_PER_RESIDUE_PAIR = 38000
DESIGN_MODEL_RESIDENT_GB = 3.4
DESIGN_MEMORY_SAFETY_FACTOR = 2.0
# Post-cKDTree fast_kernels footprint calibrated on RTX PRO 6000 (N=179 -> 4.80 GiB, N=457 -> 13.10 GiB) + 20% headroom.
FAST_DESIGN_ACTIVATION_BYTES_PER_RESIDUE_PAIR = 47000
FAST_DESIGN_MODEL_RESIDENT_GB = 3.3
FAST_DESIGN_MEMORY_SAFETY_FACTOR = 1.20
GPU_MEMORY_HEADROOM_GB = 4.0
MAXIMUM_WORKERS_PER_GPU = 8
# Barrier-synchronized CUDA 13 sweeps (RTX PRO 6000 Blackwell) show a single worker with
# fused TurboCraft2 kernels saturates GPU compute even at Small N=179 (k=1,2,4 all 4.65 steps/s)
# while k=2 doubles VRAM and regresses Medium (-8%). Explicit --set workers_per_gpu=N overrides.
AUTOMATIC_WORKERS_PER_GPU = 1
LEGACY_AUTOMATIC_WORKERS_PER_GPU = 7
TRAJECTORY_ONLY_WORKERS_PER_GPU = 1
METAL_GPU_DEVICE_ID = 'metal:0'
CUDA_UUID_BYTES = 16

def running_as_design_worker() -> bool:
    return 'BINDCRAFT_WORKER_ID' in os.environ

def cuda_driver_call(driver, entry: str, *arguments) -> None:
    status = getattr(driver, entry)(*arguments)
    if status:
        raise OSError(f'{entry} returned CUDA driver status {status}')

def design_gpu_uuid(driver, ordinal: int) -> str:
    device, blob = ctypes.c_int(), (ctypes.c_char * CUDA_UUID_BYTES)()
    cuda_driver_call(driver, 'cuDeviceGet', ctypes.byref(device), ordinal)
    cuda_driver_call(driver, 'cuDeviceGetUuid', blob, device)
    digits = blob.raw.hex()
    return 'GPU-' + '-'.join((digits[:8], digits[8:12], digits[12:16], digits[16:20], digits[20:]))

def visible_design_gpus() -> list[str]:
    try:
        driver, count = ctypes.CDLL('libcuda.so.1'), ctypes.c_int()
        cuda_driver_call(driver, 'cuInit', 0)
        cuda_driver_call(driver, 'cuDeviceGetCount', ctypes.byref(count))
        return [design_gpu_uuid(driver, ordinal) for ordinal in range(count.value)]
    except OSError:
        return []

def selected_design_gpus(gpu_ids: str | int | list | None=None) -> list[str]:
    gpus = visible_design_gpus()
    if gpu_ids in (None, '', 'all'):
        return gpus
    named = gpu_ids.split(',') if isinstance(gpu_ids, str) else gpu_ids if isinstance(gpu_ids, (list, tuple)) else [gpu_ids]
    aliases = {str(ordinal): uuid for ordinal, uuid in enumerate(gpus)} | {uuid: uuid for uuid in gpus}
    requested = [str(device).strip() for device in named if str(device).strip()]
    missing = [device for device in requested if device not in aliases]
    if missing:
        from bindcraft.preflight import CampaignPreflightError
        raise CampaignPreflightError(f'requested GPUs {missing} are not visible to this process')
    return list(dict.fromkeys(aliases[device] for device in requested))

def visible_design_tpus() -> list[str]:
    parent_chips = os.environ.get('BINDCRAFT_TPU_PARENT_CHIPS', '').strip()
    if parent_chips:
        return [tok.strip() for tok in parent_chips.split(',') if tok.strip()]
    from bindcraft._engine import tpu as tpu_platform
    return tpu_platform.visible_tpu_chips()

def selected_design_tpus(tpu_ids: str | int | list | None=None) -> list[str]:
    chips = visible_design_tpus()
    # Parent already resolved logical ordinals to physical chip IDs; never re-index them.
    if os.environ.get('BINDCRAFT_TPU_PARENT_RESOLVED', '').strip() == '1' and os.environ.get('BINDCRAFT_TPU_PARENT_CHIPS', '').strip():
        return chips
    if os.environ.get('BINDCRAFT_TPU_SINGLE_CHIP_RESOLVED', '').strip() == '1' and len(chips) == 1:
        return chips
    from bindcraft._engine import tpu as tpu_platform
    selected, missing = tpu_platform.resolve_tpu_chip_selection(chips, tpu_ids)
    if missing:
        from bindcraft.preflight import CampaignPreflightError
        raise CampaignPreflightError(f'requested TPU chips {missing} are not visible to this process')
    return selected

def design_gpu_memory_gb() -> dict[str, tuple[float, float]]:
    try:
        listing = subprocess.run(['nvidia-smi', '--query-gpu=uuid,memory.free,memory.total', '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return {}
    memory = {}
    for row in [[field.strip() for field in line.split(',')] for line in listing.splitlines() if line.strip()]:
        try:
            uuid, free_mib, total_mib = row
            memory[uuid] = (float(free_mib) / 1024, float(total_mib) / 1024)
        except ValueError:
            continue
    return memory

def estimate_design_memory_gb(residue_count: int, *, fast_kernels: bool=True) -> float:
    if fast_kernels:
        return FAST_DESIGN_MEMORY_SAFETY_FACTOR * (FAST_DESIGN_MODEL_RESIDENT_GB + FAST_DESIGN_ACTIVATION_BYTES_PER_RESIDUE_PAIR * int(residue_count) ** 2 / 1e9)
    return DESIGN_MEMORY_SAFETY_FACTOR * (DESIGN_MODEL_RESIDENT_GB + DESIGN_ACTIVATION_BYTES_PER_RESIDUE_PAIR * int(residue_count) ** 2 / 1e9)

def design_worker_memory_fractions(free_gb: float, total_gb: float, worker_memory_gb: list[float]) -> list[float]:
    if not total_gb or len(worker_memory_gb) < 2:
        return [0.0] * len(worker_memory_gb)
    packed_share = max(0.0, free_gb - GPU_MEMORY_HEADROOM_GB) / sum(worker_memory_gb)
    return [round(packed_share * memory_gb / total_gb, 3) for memory_gb in worker_memory_gb]

def design_workers_per_gpu(settings: dict, free_gb: float, residue_count: int | None) -> int:
    from bindcraft.settings import resolve_fast_kernels
    requested = str(os.environ.get('BINDCRAFT_WORKERS_PER_GPU', settings.get('workers_per_gpu', 'auto'))).lower()
    worker_ceiling = max(1, int(os.environ.get('BINDCRAFT_MAX_WORKERS_PER_GPU', settings.get('max_workers_per_gpu', MAXIMUM_WORKERS_PER_GPU))))
    fast_kernels = resolve_fast_kernels(settings)
    if requested == 'auto':
        if settings.get('trajectory_only') or not (residue_count and free_gb):
            workers_per_gpu = TRAJECTORY_ONLY_WORKERS_PER_GPU
        elif not fast_kernels:
            workers_per_gpu = LEGACY_AUTOMATIC_WORKERS_PER_GPU
        else:
            workers_per_gpu = AUTOMATIC_WORKERS_PER_GPU
    else:
        workers_per_gpu = int(requested)
    if residue_count and free_gb:
        usable_gb = max(0.0, free_gb - GPU_MEMORY_HEADROOM_GB)
        workers_per_gpu = min(workers_per_gpu, int(usable_gb // estimate_design_memory_gb(residue_count, fast_kernels=fast_kernels)))
    return max(1, min(worker_ceiling, workers_per_gpu))

HOST_MEMORY_PER_WORKER_GB = 4.0

def _env_positive_int(env: Mapping[str, str], name: str) -> int | None:
    raw = str(env.get(name, '')).strip()
    if not raw:
        return None
    val = int(raw)
    return val if val > 0 else None

def _metal_backend_selected() -> bool:
    return metal_engine.metal_requested()

def _total_and_available_ram_gib() -> tuple[float | None, float | None]:
    if sys.platform == 'darwin':
        try:
            from bindcraft._engine.metal import memory as mem_policy
            snap = mem_policy.query_unified_memory()
            if snap.total_bytes > 0:
                avail_bytes = max(0, snap.total_bytes - snap.claimed_bytes)
                return float(snap.total_bytes) / float(1 << 30), float(avail_bytes) / float(1 << 30)
        except Exception:
            pass
    try:
        import psutil
        vm = psutil.virtual_memory()
        total_gib = float(vm.total) / float(1 << 30)
        avail_gib = float(min(int(vm.available), int(vm.total))) / float(1 << 30)
        return total_gib, avail_gib
    except Exception:
        pass
    total_gib: float | None = None
    avail_gib: float | None = None
    if sys.platform == 'darwin':
        try:
            out = subprocess.run(['sysctl', '-n', 'hw.memsize'], capture_output=True, text=True, timeout=5, check=True).stdout.strip()
            total_gib = float(int(out)) / float(1 << 30)
        except (OSError, ValueError, subprocess.SubprocessError):
            total_gib = None
        return total_gib, avail_gib
    try:
        with open('/proc/meminfo') as meminfo:
            for line in meminfo:
                if line.startswith('MemTotal:'):
                    total_gib = float(int(line.split()[1])) / float(1 << 20)
                elif line.startswith('MemAvailable:'):
                    avail_gib = float(int(line.split()[1])) / float(1 << 20)
    except (OSError, ValueError):
        pass
    return total_gib, avail_gib

def _metal_budget_decision(
    worker_count: int,
    *,
    system_ram_gib: float | None=None,
    available_ram_gib: float | None=None,
    env: Mapping[str, str] | None=None,
):
    from bindcraft._engine.metal import memory as mem_policy
    if mem_policy is None:
        return None

    environ = os.environ if env is None else env
    planner_env = {k: str(v) for k, v in environ.items() if k != 'METALJAX_MEM_BUDGET_MB'}
    workers = max(1, int(worker_count))
    if system_ram_gib is not None or available_ram_gib is not None:
        if system_ram_gib is None:
            total_gib, queried_avail = _total_and_available_ram_gib()
            if total_gib is None:
                return None
            avail_gib = queried_avail if available_ram_gib is None else float(available_ram_gib)
        else:
            total_gib = float(system_ram_gib)
            avail_gib = total_gib if available_ram_gib is None else float(available_ram_gib)
        if not math.isfinite(total_gib) or total_gib <= 0.0:
            return None
        eff_avail = min(max(0.0, avail_gib), total_gib)
        total_bytes = int(total_gib * (1 << 30))
        claimed_bytes = max(0, total_bytes - int(eff_avail * (1 << 30)))
        snapshot = mem_policy.UnifiedMemorySnapshot(
            total_bytes=total_bytes,
            free_bytes=int(eff_avail * (1 << 30)),
            speculative_bytes=0,
            active_bytes=0,
            inactive_bytes=0,
            wired_bytes=claimed_bytes,
            purgeable_bytes=0,
            file_backed_bytes=0,
            anonymous_bytes=0,
            compressor_bytes=0,
            claimed_bytes=claimed_bytes,
            reclaimable_bytes=0,
            pressure_level=1,
            source='planner_override',
        )
        self_fp = 0
    else:
        snapshot = None
        self_fp = None
    decision = mem_policy.compute_memory_budget(
        snapshot,
        env=planner_env,
        self_footprint_bytes=self_fp,
        worker_count=workers,
        include_cbuf_env=False,
    )
    if decision.snapshot.total_bytes <= 0:
        return None
    return decision

def _metal_usable_memory_mb(
    total_gib: float | None,
    available_gib: float | None,
    env: Mapping[str, str],
) -> int | None:
    if total_gib is None or not math.isfinite(total_gib) or total_gib <= 0.0:
        return None
    decision = _metal_budget_decision(1, system_ram_gib=total_gib, available_ram_gib=available_gib, env=env)
    if decision is None:
        return None
    usable_mb = decision.budget_bytes // (1 << 20)
    explicit_budget = _env_positive_int(env, 'METALJAX_MEM_BUDGET_MB')
    if explicit_budget is not None:
        usable_mb = min(usable_mb, explicit_budget)
    return max(0, int(usable_mb))

def partition_metal_memory_budget_mb(
    worker_count: int,
    *,
    system_ram_gib: float | None=None,
    available_ram_gib: float | None=None,
    env: Mapping[str, str] | None=None,
) -> int:
    """Partition reclaim-aware Apple Silicon unified memory across concurrent Metal workers via _metal_memory_policy."""
    environ = os.environ if env is None else env
    workers = max(1, int(worker_count))
    explicit_budget = _env_positive_int(environ, 'METALJAX_MEM_BUDGET_MB')
    decision = _metal_budget_decision(
        workers,
        system_ram_gib=system_ram_gib,
        available_ram_gib=available_ram_gib,
        env=environ,
    )
    if decision is None:
        usable_mb = explicit_budget if explicit_budget is not None else 256 * workers
        return max(256, usable_mb // workers)
    budget_mb = decision.budget_bytes // (1 << 20)
    if explicit_budget is not None:
        budget_mb = min(budget_mb, max(256, explicit_budget // workers))
    return max(256, int(budget_mb))

def resolve_metal_worker_count(
    settings: dict,
    residue_count: int | None=None,
    *,
    trajectory_budget: int | None=None,
    system_ram_gib: float | None=None,
    available_ram_gib: float | None=None,
    variable_length: bool | None=None,
    env: Mapping[str, str] | None=None,
) -> int:
    """Choose concurrent Metal design worker count for Apple Silicon unified memory.

    Automatic Metal execution is frozen at 1 worker because a single worker with
    fused TurboCraft2 kernels saturates GPU compute without duplicating JIT
    compiles or unified-memory footprints. Explicit ``workers_per_gpu=N`` still
    opts in, capped by unified-memory safety guards and ``TC2_METAL_MAX_WORKERS``.
    """
    del variable_length
    from bindcraft.settings import resolve_fast_kernels
    environ = os.environ if env is None else env
    requested = str(environ.get('BINDCRAFT_WORKERS_PER_GPU', settings.get('workers_per_gpu', 'auto'))).strip().lower() or 'auto'
    raw_metal_max = str(environ.get('TC2_METAL_MAX_WORKERS', '')).strip()
    env_metal_max = int(raw_metal_max) if raw_metal_max else None
    if requested == 'auto' or requested == '1' or (env_metal_max is not None and env_metal_max <= 1):
        return 1
    if trajectory_budget is not None and int(trajectory_budget) < 2:
        return 1
    design_worker_limit = _env_positive_int(environ, 'BINDCRAFT_DESIGN_WORKERS') or (int(settings['design_workers']) if settings.get('design_workers') else None)
    if design_worker_limit == 1:
        return 1

    if system_ram_gib is None:
        total_gib, queried_avail = _total_and_available_ram_gib()
        avail_gib = queried_avail if available_ram_gib is None else available_ram_gib
    else:
        total_gib = float(system_ram_gib)
        avail_gib = total_gib if available_ram_gib is None else float(available_ram_gib)

    workers = max(1, int(requested))
    if env_metal_max is not None:
        workers = min(workers, env_metal_max)

    env_global_max = _env_positive_int(environ, 'BINDCRAFT_MAX_WORKERS_PER_GPU')
    setting_max = int(settings['max_workers_per_gpu']) if settings.get('max_workers_per_gpu') else None
    global_max = env_global_max if env_global_max is not None else setting_max
    if global_max is not None:
        workers = min(workers, max(1, global_max))
    if design_worker_limit is not None:
        workers = min(workers, design_worker_limit)
    if trajectory_budget is not None:
        workers = min(workers, max(1, int(trajectory_budget)))

    if total_gib is not None and residue_count and int(residue_count) > 0:
        usable_mb = _metal_usable_memory_mb(total_gib, avail_gib, environ)
        if usable_mb is not None:
            fast_kernels = resolve_fast_kernels(settings)
            est_gb = estimate_design_memory_gb(int(residue_count), fast_kernels=fast_kernels)
            if est_gb > 0:
                workers = min(workers, int((usable_mb / 1024.0) // est_gb))
    return max(1, workers)

def available_host_memory_gb() -> float:
    try:
        for line in open('/proc/meminfo'):
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) / 1e6
    except OSError:
        pass
    try:
        import psutil
        return float(psutil.virtual_memory().available) / 1e9
    except Exception:
        return 0.0

def host_memory_worker_ceiling(gpu_count: int) -> int:
    available_gb = available_host_memory_gb()
    if not available_gb or gpu_count < 1:
        return MAXIMUM_WORKERS_PER_GPU
    return max(1, int(available_gb // HOST_MEMORY_PER_WORKER_GB) // gpu_count)

def cgroup_cpu_quota() -> int:
    #mostly for docker
    try:
        quota, period = open('/sys/fs/cgroup/cpu.max').read().split()
        if quota != 'max':
            return max(1, int(int(quota) / int(period)))
    except (OSError, ValueError):
        pass
    try:
        quota = int(open('/sys/fs/cgroup/cpu/cpu.cfs_quota_us').read())
        period = int(open('/sys/fs/cgroup/cpu/cpu.cfs_period_us').read())
        if quota > 0 and period > 0:
            return max(1, quota // period)
    except (OSError, ValueError):
        pass
    return 0

def allocated_host_cpus() -> list[int]:
    if hasattr(os, 'sched_getaffinity'):
        cpus = sorted(os.sched_getaffinity(0))
        quota = cgroup_cpu_quota()
        return cpus[:quota] if quota and quota < len(cpus) else cpus
    return list(range(os.cpu_count() or 1))

HOST_CPUS_PER_WORKER = 2

def worker_cpu_slices(worker_count: int) -> list[list[int]]:
    if not hasattr(os, 'sched_setaffinity'):
        return [[] for _ in range(worker_count)]
    cpus = allocated_host_cpus()
    if worker_count < 2 or len(cpus) < HOST_CPUS_PER_WORKER * worker_count:
        return [[] for _ in range(worker_count)]
    share = len(cpus) // worker_count
    return [cpus[index * share:(index + 1) * share] for index in range(worker_count)]

PACKED_LAUNCH_STAGGER_SECONDS = 0.0

def design_worker_launch_stagger(settings: dict) -> float:
    from bindcraft._engine import tpu as tpu_platform
    if tpu_platform.tpu_requested() or os.environ.get('BINDCRAFT_TPU_PARENT_CHIPS', '').strip():
        tpu_stagger = os.environ.get('BC2_TPU_WORKER_STAGGER', '')
        if tpu_stagger.strip() != '':
            return max(0.0, float(tpu_stagger))
    return float(os.environ.get('BINDCRAFT_WORKER_LAUNCH_STAGGER', settings.get('worker_launch_stagger', PACKED_LAUNCH_STAGGER_SECONDS)))

def campaign_length_buckets(settings: dict) -> tuple[tuple[int, ...], ...]:
    from bindcraft.af2 import af2_length_bucket, padded_prediction_length
    from bindcraft.protein_preparation import crops_a_disordered_target, prepare_targets
    from bindcraft.settings import build_design_settings
    design_settings = build_design_settings(settings)
    binder_lengths = None if design_settings.binder.scaffold else design_settings.binder.lengths  #fold conditioning case
    unique_lengths = sorted(set(binder_lengths or ()))
    bucket_size = af2_length_bucket(settings)
    target_offset = 0
    if len(unique_lengths) > 1 and design_settings.binder.copies == 1 and design_settings.targets and not crops_a_disordered_target(design_settings):
        try:
            target_lengths = {len(protein) for protein in prepare_targets(design_settings, longest_crop=True, validation_crop=True).values()}
            if len(target_lengths) == 1:
                target_offset = next(iter(target_lengths))
        except Exception:
            target_offset = 0
    buckets: dict[int, list[int]] = {}
    for length in unique_lengths:
        buckets.setdefault(padded_prediction_length(target_offset + length, bucket_size), []).append(length)
    return tuple(tuple(bucket_lengths) for _, bucket_lengths in sorted(buckets.items()))

def assign_worker_length_buckets(plan: list[dict], length_buckets: tuple[tuple[int, ...], ...]) -> list[dict]:
    if len(length_buckets) < 2 or len(plan) < 2:
        return plan
    widest_first = sorted(length_buckets, key=len, reverse=True)
    for worker_index, worker in enumerate(plan):
        share = (widest_first[worker_index % len(length_buckets)],) if len(plan) >= len(length_buckets) else length_buckets[worker_index::len(plan)]
        worker['lengths'] = tuple(length for bucket_lengths in share for length in bucket_lengths)
    return plan

def worker_residue_count(settings: dict, worker: dict, residue_count: int | None) -> int:
    from bindcraft.protein_preparation import design_residue_count
    return design_residue_count({**settings, 'binder_lengths': list(worker['lengths'])}) if worker.get('lengths') else residue_count or 0

def _plan_tpu_design_workers(settings: dict, residue_count: int | None=None, trajectory_budget: int | None=None) -> list[dict]:
    selector = os.environ.get('BINDCRAFT_TPU_IDS', os.environ.get('BINDCRAFT_GPU_IDS', settings.get('gpu_ids')))
    chips = selected_design_tpus(selector)
    if not chips:
        return []
    worker_limit = int(os.environ.get('BINDCRAFT_DESIGN_WORKERS', settings.get('design_workers') or 0))
    # One isolated worker process per physical TPU chip (libtpu requires 1x1x1 bounds per process).
    plan = [{'tpu': chip, 'card': card, 'memory_fraction': 0.0} for card, chip in enumerate(chips)]
    host_ceiling = max(1, host_memory_worker_ceiling(len(chips)) * len(chips))
    worker_limits = [limit for limit in (worker_limit, trajectory_budget, host_ceiling) if limit]
    plan = assign_worker_length_buckets(plan[:min(worker_limits)] if worker_limits else plan, campaign_length_buckets(settings))
    for worker in plan:
        worker['residue_count'] = worker_residue_count(settings, worker, residue_count)
    for worker, cpus in zip(plan, worker_cpu_slices(len(plan))):
        worker['cpus'] = cpus
    return plan

def plan_design_workers(settings: dict, residue_count: int | None=None, trajectory_budget: int | None=None) -> list[dict]:
    from bindcraft._engine import tpu as tpu_platform
    if os.environ.get('BINDCRAFT_TPU_PARENT_CHIPS', '').strip() or tpu_platform.tpu_requested():
        return _plan_tpu_design_workers(settings, residue_count, trajectory_budget)
    gpus = selected_design_gpus(os.environ.get('BINDCRAFT_GPU_IDS', settings.get('gpu_ids')))
    if not gpus and _metal_backend_selected():
        count = resolve_metal_worker_count(settings, residue_count, trajectory_budget=trajectory_budget)
        plan = [{'gpu': METAL_GPU_DEVICE_ID, 'card': 0, 'memory_fraction': 0.0, 'backend': 'metal'} for _ in range(count)]
        plan = assign_worker_length_buckets(plan, campaign_length_buckets(settings))
        for worker in plan:
            worker['residue_count'] = worker_residue_count(settings, worker, residue_count)
        budget_mb = partition_metal_memory_budget_mb(len(plan)) if (len(plan) >= 2 or os.environ.get('METALJAX_MEM_BUDGET_MB', '').strip()) else None
        for worker in plan:
            worker['metal_worker_count'] = len(plan)
            if budget_mb is not None:
                worker['metal_budget_mb'] = budget_mb
        return plan
    gpu_memory = design_gpu_memory_gb()
    worker_limit = int(os.environ.get('BINDCRAFT_DESIGN_WORKERS', settings.get('design_workers') or 0))
    plan = []
    host_ceiling = host_memory_worker_ceiling(len(gpus))
    for card, gpu in enumerate(gpus):
        packed = min(host_ceiling, design_workers_per_gpu(settings, gpu_memory.get(gpu, (0.0, 0.0))[0], residue_count))
        plan += [{'gpu': gpu, 'card': card, 'memory_fraction': 0.0} for _ in range(packed)]
    worker_limits = [limit for limit in (worker_limit, trajectory_budget) if limit]
    plan = assign_worker_length_buckets(plan[:min(worker_limits)] if worker_limits else plan, campaign_length_buckets(settings))
    for worker in plan:
        worker['residue_count'] = worker_residue_count(settings, worker, residue_count)
    from bindcraft.settings import resolve_fast_kernels
    fast_kernels = resolve_fast_kernels(settings)
    for gpu in dict.fromkeys(worker['gpu'] for worker in plan):
        packed = [worker for worker in plan if worker['gpu'] == gpu]
        needed_gb = [estimate_design_memory_gb(worker['residue_count'], fast_kernels=fast_kernels) for worker in packed]
        for worker, memory_fraction in zip(packed, design_worker_memory_fractions(*gpu_memory.get(gpu, (0.0, 0.0)), needed_gb)):
            worker['memory_fraction'] = memory_fraction
        for worker, cpus in zip(plan, worker_cpu_slices(len(plan))):
            worker['cpus'] = cpus
    return plan

BLOCK_OPENING = '=== trajectory '

def trajectory_block_number(line: str) -> int | None:
    opening = line.strip()
    if not opening.startswith(BLOCK_OPENING):
        return None
    number, _, _ = opening[len(BLOCK_OPENING):].partition(' ')
    return int(number) if number.isdigit() else None

class TrajectoryOrderedConsole:

    def __init__(self) -> None:
        self.console_lock = threading.Lock()
        self.designing: dict[int, int] = {}
        self.finished: dict[int, str] = {}

    def hand_over(self, worker_index: int, trajectory_number: int | None, block: str, designing: int | None) -> None:
        with self.console_lock:
            if designing is None:
                self.designing.pop(worker_index, None)
            else:
                self.designing[worker_index] = designing
            if trajectory_number is None:
                print(block, end='', flush=True)
            elif block:
                self.finished[trajectory_number] = block
            oldest_designing = min(self.designing.values(), default=None)
            for number in sorted(self.finished):
                if oldest_designing is not None and number > oldest_designing:
                    break
                print(self.finished.pop(number), end='', flush=True)

    def aside(self, note: str) -> None:
        with self.console_lock:
            print(note, flush=True)

def relay_worker_output(stream, log_file, console: TrajectoryOrderedConsole, worker_index: int=0) -> None:
    block, trajectory_number = [], None
    try:
        for line in stream:
            log_file.write(line)
            opening = trajectory_block_number(line)
            if opening is None:
                block.append(line)
                continue
            console.hand_over(worker_index, trajectory_number, ''.join(block), opening)
            block, trajectory_number = [line], opening
    finally:
        console.hand_over(worker_index, trajectory_number, ''.join(block), None)

def worker_stop_reason(exit_code: int) -> str:
    if exit_code >= 0:
        return f'exited {exit_code}'
    try:
        return f'killed by {signal.Signals(-exit_code).name}'
    except ValueError:
        return f'killed by signal {-exit_code}'

def campaign_exit_status(exit_codes: list[int]) -> int:
    failure = next((exit_code for exit_code in exit_codes if exit_code), 0)
    return 128 - failure if failure < 0 else failure

def _compile_logging_enabled() -> bool:
    return os.environ.get('BC2_LOG_COMPILES', '').strip().lower() in ('1', 'true', 't', 'yes', 'y', 'on')

def supervise_design_worker(process: subprocess.Popen, log_file, console: TrajectoryOrderedConsole, worker_index: int) -> None:
    log_compiles = _compile_logging_enabled()
    try:
        relay_worker_output(process.stdout, log_file, console, worker_index)
    finally:
        rc = process.wait()
        if log_compiles:
            console.aside(f'[tc2-compile] worker_exit worker={worker_index} t={time.monotonic():.3f} rc={rc}')
        if rc:
            console.aside(f'campaign lost design worker {worker_index}, {worker_stop_reason(rc)} | {log_file.name}')

def report_campaign_close(project_folders: tuple[str, ...], requested_designs: int=0, max_trajectories: int | None=None, ranking_metric: str | None=None) -> None:
    from bindcraft._mol1 import has_mol1_scores
    from bindcraft.campaign_log import campaign_budget_exhausted, campaign_closed
    from bindcraft.campaign_output import CampaignProgress, RANKING_METRIC, accepted_table, read_metric_rows
    for project_folder in project_folders:
        accepted_design_count, trajectory_count = CampaignProgress(project_folder, 0).campaign_status()
        if requested_designs and accepted_design_count < requested_designs and max_trajectories and trajectory_count >= max_trajectories:
            print('\n' + campaign_budget_exhausted(max_trajectories, trajectory_count, accepted_design_count, requested_designs), flush=True)
        metric = ranking_metric or ('Mol1_i_pTM' if has_mol1_scores(read_metric_rows(accepted_table(project_folder))) else RANKING_METRIC)
        print(campaign_closed(accepted_design_count, trajectory_count, metric), flush=True)

class _WorkerLaunchTerminated(BaseException):

    def __init__(self, signum: int) -> None:
        super().__init__(f'received signal {signum}')
        self.signum = int(signum)


def _signal_worker_group(process: subprocess.Popen, session_pids: set[int], sig: int) -> None:
    if process.pid in session_pids:
        try:
            os.killpg(process.pid, sig)
            return
        except OSError:
            pass
    try:
        if sig == signal.SIGTERM:
            process.terminate()
        else:
            process.kill()
    except OSError:
        pass


def _stop_worker_processes(
    processes: list[subprocess.Popen],
    session_pids: set[int],
    sigterm_sent: set[int],
    grace_seconds: float=5.0,
) -> None:
    for process in processes:
        if process.poll() is None and process.pid not in sigterm_sent:
            sigterm_sent.add(process.pid)
            _signal_worker_group(process, session_pids, signal.SIGTERM)
    deadline = time.monotonic() + grace_seconds
    for process in processes:
        if process.poll() is not None:
            continue
        remaining = max(0.0, deadline - time.monotonic())
        try:
            process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            _signal_worker_group(process, session_pids, signal.SIGKILL)
            try:
                process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass


def launch_design_workers(plan: list[dict], log_directory: str, worker_command: list[str], launch_stagger_seconds: float=0.0, project_folders: tuple[str, ...]=(), requested_designs: int=0, max_trajectories: int | None=None, report_close: bool=True) -> int:
    os.makedirs(log_directory, exist_ok=True)
    processes, session_pids, sigterm_sent, log_files, relays, console = [], set(), set(), [], [], TrajectoryOrderedConsole()
    workers_on_card, launch_order = {}, []
    for worker_index, worker in enumerate(plan):
        device_key = f"tpu:{worker['tpu']}" if worker.get('tpu') is not None else worker['gpu']
        rung = workers_on_card[device_key] = workers_on_card.get(device_key, -1) + 1
        launch_order.append((rung, worker_index, worker))
    prev_handlers: dict[int, object] = {}
    term_signum: list[int] = []
    install_signals = threading.current_thread() is threading.main_thread()
    if install_signals:
        def _handle_term_signal(signum: int, _frame) -> None:
            first = not term_signum
            if first:
                term_signum.append(int(signum))
            for proc in list(processes):
                if proc.poll() is None and proc.pid not in sigterm_sent:
                    sigterm_sent.add(proc.pid)
                    _signal_worker_group(proc, session_pids, signal.SIGTERM)
            if first:
                raise _WorkerLaunchTerminated(signum)

        for sig in (signal.SIGTERM, getattr(signal, 'SIGHUP', None)):
            if sig is None:
                continue
            prev_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _handle_term_signal)
    launched_rung = 0
    launched_tpu_count = 0
    log_compiles = _compile_logging_enabled()
    try:
        try:
            for rung, worker_index, worker in sorted(launch_order):
                is_tpu = worker.get('tpu') is not None
                is_metal_worker = (not is_tpu) and worker.get('backend') == 'metal'
                if is_tpu and launched_tpu_count > 0 and launch_stagger_seconds > 0.0:
                    time.sleep(launch_stagger_seconds)
                elif not is_tpu and rung != launched_rung and launch_stagger_seconds:
                    time.sleep(launch_stagger_seconds)
                launched_rung = rung
                if is_tpu:
                    launched_tpu_count += 1
                device_key = f"tpu:{worker['tpu']}" if is_tpu else worker['gpu']
                gpu_shared = '0' if is_tpu else ('1' if workers_on_card.get(device_key, 0) >= 1 else '0')
                environment = {**os.environ, 'BINDCRAFT_WORKER_ID': str(worker_index), 'BINDCRAFT_WORKER_COUNT': str(len(plan)), 'BINDCRAFT_GPU_SHARED': gpu_shared}
                if is_tpu:
                    environment.update({
                        'TPU_VISIBLE_CHIPS': str(worker['tpu']),
                        'TPU_CHIPS_PER_HOST_BOUNDS': '1,1,1',
                        'TPU_HOST_BOUNDS': '1,1,1',
                    })
                    environment.pop('BINDCRAFT_TPU_PARENT_CHIPS', None)
                    environment.pop('BINDCRAFT_TPU_PARENT_RESOLVED', None)
                    environment.pop('BINDCRAFT_TPU_SINGLE_CHIP_RESOLVED', None)
                    orig_jp = environment.pop('BINDCRAFT_TPU_PARENT_ORIG_JAX_PLATFORMS', None)
                    if orig_jp is not None:
                        if orig_jp == '__UNSET__':
                            environment.pop('JAX_PLATFORMS', None)
                        else:
                            environment['JAX_PLATFORMS'] = orig_jp
                elif is_metal_worker:
                    from bindcraft._engine.metal import memory as mem_policy
                    if mem_policy is not None:
                        mem_policy.strip_auto_mlx_cbuf_env(environment)
                        worker_res = worker.get('residue_count') or None
                        if worker_res:
                            try:
                                cbuf_updates = mem_policy.resolve_cbuf_env(env=environment, residue_count=int(worker_res))
                            except ValueError:
                                cbuf_updates = mem_policy.resolve_cbuf_env(env=environment, profile=mem_policy.DEFAULT_CBUF_PROFILE)
                            if cbuf_updates:
                                environment.update(cbuf_updates)
                                environment[mem_policy.AUTO_MLX_CBUF_ENV] = '1'
                                environment[mem_policy.AUTO_MLX_CBUF_KEYS_ENV] = ','.join(sorted(cbuf_updates))
                    environment['TC2_METAL_WORKER_COUNT'] = str(worker.get('metal_worker_count', len(plan)))
                    if worker.get('metal_budget_mb'):
                        environment['METALJAX_MEM_BUDGET_MB'] = str(int(worker['metal_budget_mb']))
                else:
                    environment['CUDA_VISIBLE_DEVICES'] = worker['gpu']
                if not is_tpu and worker.get('memory_fraction'):
                    environment['XLA_PYTHON_CLIENT_MEM_FRACTION'] = str(worker['memory_fraction'])
                if worker.get('lengths'):
                    environment['BINDCRAFT_BINDER_LENGTHS'] = ','.join(str(length) for length in worker['lengths'])
                if worker.get('cpus'):
                    environment['BINDCRAFT_WORKER_CPUS'] = ','.join(str(cpu) for cpu in worker['cpus'])
                dev_tag = f'tpu_{worker["card"]}' if is_tpu else f'gpu_{worker["card"]}'
                log_file = open(os.path.join(log_directory, f'{os.getpid()}_worker_{worker_index:02d}_{dev_tag}.log'), 'a', buffering=1)
                log_files.append(log_file)
                process = subprocess.Popen(worker_command, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=is_metal_worker)
                processes.append(process)
                if is_metal_worker:
                    session_pids.add(process.pid)
                relay = threading.Thread(target=supervise_design_worker, args=(process, log_file, console, worker_index), daemon=True)
                relay.start()
                relays.append(relay)
                if is_tpu:
                    extra = f' t={time.monotonic():.3f}' if log_compiles else ''
                    print(f'worker={worker_index} tpu={worker["card"]} chip={worker["tpu"]} log={log_file.name}{extra}', flush=True)
                else:
                    print(f'worker={worker_index} gpu={worker["card"]} log={log_file.name}', flush=True)
            for relay in relays:
                relay.join()
            exit_codes = [process.wait() for process in processes]
            lost = sum(1 for exit_code in exit_codes if exit_code)
            if lost:
                console.aside(f'campaign closed {lost} of {len(exit_codes)} design worker(s) short: their trajectories are abandoned, and each is named above with its log')
            if project_folders:
                from bindcraft.campaign_output import campaign_folders, rank_accepted_designs, write_campaign_summary
                expanded_folders = tuple(folder for root_folder in project_folders for folder in campaign_folders(root_folder))
                for folder in expanded_folders:
                    rank_accepted_designs(folder)
                    write_campaign_summary(folder)
            else:
                expanded_folders = ()
            if report_close:
                report_campaign_close(expanded_folders or project_folders, requested_designs, max_trajectories)
            return campaign_exit_status(exit_codes)
        except _WorkerLaunchTerminated as exc:
            return 128 + exc.signum
    finally:
        _stop_worker_processes(processes, session_pids, sigterm_sent)
        for sig, prev in prev_handlers.items():
            try:
                signal.signal(sig, prev)
            except (OSError, ValueError):
                pass
        for log_file in log_files:
            log_file.close()

def dispatch_design_workers(settings: dict, log_directory: str, residue_count: int | None=None, worker_command: list[str] | None=None, project_folders: tuple[str, ...]=(), worker_arguments: tuple[str, ...]=(), trajectory_budget: int | None=None, report_close: bool=True) -> int | None:
    parent_tpu_cpu_only = bool(os.environ.get('BINDCRAFT_TPU_PARENT_CHIPS', '').strip())
    if running_as_design_worker() or (not settings.get('auto_multi_gpu', True) and not parent_tpu_cpu_only):
        return None
    plan = plan_design_workers(settings, residue_count, trajectory_budget)
    if not plan and parent_tpu_cpu_only and settings.get('mol1'):
        # Keep the CPU-only TPU parent off VFIO even when auto_multi_gpu=False by running 1 child worker.
        chips = visible_design_tpus()
        if chips:
            plan = [{'tpu': chips[0], 'card': chips[0], 'residue_count': residue_count, 'lengths': ()}]
    if trajectory_budget and len(plan) >= trajectory_budget:
        print(f'campaign fan-out held to {len(plan)} design worker(s) by a budget of {trajectory_budget} trajectories: a worker beyond the budget claims none', flush=True)
    if not plan:
        return None
    is_tpu_plan = all(worker.get('tpu') is not None for worker in plan)
    if is_tpu_plan:
        visible_tpus = visible_design_tpus()
        if len(plan) == 1 and not parent_tpu_cpu_only and not settings.get('mol1') and (not visible_tpus or plan[0]['tpu'] == visible_tpus[0]):
            return None
    else:
        visible = visible_design_gpus()
        # Route even 1-worker CUDA `--mol1` runs through a child worker so JAX exits and releases
        # 100% of GPU VRAM before end-of-campaign Mol-1 catch-up runs in the 0-VRAM parent.
        if len(plan) == 1 and not settings.get('mol1') and (not visible or plan[0]['gpu'] == visible[0]):
            return None
    worker_settings_path: str | None = None
    if worker_command is None:
        from bindcraft.campaign_output import json_compatible
        os.makedirs(log_directory, exist_ok=True)
        worker_settings_path = os.path.join(log_directory, f'campaign_settings.{os.getpid()}.json')
        handle, partial_path = tempfile.mkstemp(dir=log_directory, prefix='campaign_settings.', suffix='.partial')
        with os.fdopen(handle, 'w') as settings_file:
            settings_file.write(json.dumps(json_compatible(settings), sort_keys=True))
        os.replace(partial_path, worker_settings_path)
        worker_command = [sys.executable, '-u', '-m', 'bindcraft.cli', 'design', worker_settings_path, *worker_arguments]
    from bindcraft.settings import resolve_fast_kernels
    fast_kernels = resolve_fast_kernels(settings)
    if is_tpu_plan:
        print(f"campaign fan-out: {len(plan)} design workers on TPUs {','.join(str(worker['card']) for worker in plan)}", flush=True)
        for worker_index, worker in enumerate(plan):
            if worker.get('lengths'):
                print(f"worker={worker_index} tpu={worker['card']} chip={worker['tpu']} draws {len(worker['lengths'])} binder lengths from {min(worker['lengths'])} to {max(worker['lengths'])}, folded at {worker['residue_count']} padded residues", flush=True)
    elif plan[0].get('backend') == 'metal':
        budget_note = f" (budget {plan[0]['metal_budget_mb'] / 1024:.1f} GiB each)" if plan[0].get('metal_budget_mb') else ''
        print(f'campaign fan-out: {len(plan)} design workers on Apple Silicon Metal{budget_note}', flush=True)
        for worker_index, worker in enumerate(plan):
            if worker.get('lengths'):
                print(f"worker={worker_index} gpu={worker['card']} draws {len(worker['lengths'])} binder lengths from {min(worker['lengths'])} to {max(worker['lengths'])}, folded at {worker['residue_count']} padded residues at {estimate_design_memory_gb(worker['residue_count'], fast_kernels=fast_kernels):.1f} GB", flush=True)
    else:
        memory_note = f' at {estimate_design_memory_gb(residue_count, fast_kernels=fast_kernels):.1f} GB each' if residue_count and (not any(worker.get('lengths') for worker in plan)) else ''
        print(f"campaign fan-out: {len(plan)} design workers on GPUs {','.join(str(worker['card']) for worker in plan)}{memory_note}", flush=True)
        for worker_index, worker in enumerate(plan):
            if worker.get('lengths'):
                print(f"worker={worker_index} gpu={worker['card']} draws {len(worker['lengths'])} binder lengths from {min(worker['lengths'])} to {max(worker['lengths'])}, folded at {worker['residue_count']} padded residues at {estimate_design_memory_gb(worker['residue_count'], fast_kernels=fast_kernels):.1f} GB", flush=True)
    try:
        return launch_design_workers(plan, log_directory, worker_command, design_worker_launch_stagger(settings), project_folders or tuple(folder for folder in (settings.get('project_folder'),) if folder), int(settings.get('number_of_final_designs', 1)), trajectory_budget, report_close=report_close)
    finally:
        if worker_settings_path is not None:
            try:
                os.unlink(worker_settings_path)
            except OSError:
                pass
