# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
"""Host hardware telemetry, preflight gates, 4-cache hermetic isolation, and 50ms PID-scoped NVML polling."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from benchmarks.spec import (
    PREFLIGHT_MAX_IDLE_MIB,
    PREFLIGHT_MAX_IDLE_TEMP_C,
    PREFLIGHT_MIN_POWER_RATIO,
    classify_hardware_sku,
)

# Environment variables cleared from every benchmark child subprocess so host state never leaks
POLLUTED_ENV_KEYS: tuple[str, ...] = (
    "PYTHONPATH",
    "PYTEST_ADDOPTS",
    "PYTHONOPTIMIZE",
    "XLA_FLAGS",
    "BC2_XLA_EXTRA",
    "BC2_TRITON_GEMM",
    "BC2_FAST_KERNELS",
    "BC2_BG_COMPILE",
    "BC2_NATIVE",
    "BC2_NATIVE_DISABLE",
    "BC2_CUDA_TRI_MUL_IMPL",
    "BC2_CUDA_TRI_MUL",
    "BC2_CUDA_TRIMUL_POST_BIAS",
    "BC2_CUDA_LN_IMPL",
    "BC2_CUDA_FUSED_LN",
    "BC2_CUDA_FLASH_ATTN",
    "BC2_CUDA_MAX_UNCHUNKED_LEN",
    "BC2_CUDA_SELFTEST_CACHE",
    "BC2_SKIP_DEAD_DROPOUT",
    "BC2_ALLOW_CUDA_CHUNKED_ATTENTION",
    "XLA_PYTHON_CLIENT_PREALLOCATE",
    "XLA_PYTHON_CLIENT_ALLOCATOR",
    "XLA_PYTHON_CLIENT_MEM_FRACTION",
    "XLA_CLIENT_MEM_FRACTION",
    "JAX_PLATFORMS",
    "JAX_PLATFORM_NAME",
    "JAX_ENABLE_COMPILATION_CACHE",
    "JAX_COMPILATION_CACHE_DIR",
    "TRITON_CACHE_DIR",
    "CUDA_CACHE_PATH",
    "CUDA_CACHE_DISABLE",
    "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS",
    "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES",
    "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES",
    "JAX_THREEFRY_GPU_KERNEL_LOWERING",
    "JAX_DEFAULT_MATMUL_PRECISION",
    "BINDCRAFT_WORKER_ID",
    "BINDCRAFT_WORKER_CPUS",
    "BINDCRAFT_WORKERS_PER_GPU",
    "BINDCRAFT_BINDER_LENGTHS",
)


def _safe_float(val: str | None) -> float | None:
    if val is None:
        return None
    s = val.strip()
    if not s or s.upper() in ("N/A", "[N/A]", "[NOT SUPPORTED]", "UNKNOWN"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _run_text(cmd: list[str], timeout: float = 10.0) -> str | None:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=timeout).strip()
    except Exception:
        return None


def _cpu_model_name() -> str:
    if sys.platform == "darwin":
        return _run_text(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor() or "apple_silicon"
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _system_ram_gib() -> float | None:
    if sys.platform == "darwin":
        raw = _run_text(["sysctl", "-n", "hw.memsize"])
        val = _safe_float(raw)
        return round(val / (1024.0 ** 3), 2) if val else None
    try:
        with open("/proc/meminfo", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    kb = float(line.split()[1])
                    return round(kb / (1024.0 ** 2), 2)
    except OSError:
        pass
    return None


def _select_nvidia_row(lines: list[str], requested_visible: str | None) -> list[str]:
    """Select the exact physical GPU row matching an explicit index or UUID."""
    rows = [[p.strip() for p in ln.split(",")] for ln in lines if ln.strip()]
    if not rows:
        return []
    selector = (requested_visible if requested_visible is not None else os.environ.get("CUDA_VISIBLE_DEVICES", "")).strip()
    if selector:
        first = selector.split(",")[0].strip()
        # Match by UUID prefix/exact first
        for r in rows:
            if len(r) >= 3 and (r[2] == first or r[2].startswith(first)):
                return r
        # Match by numeric physical index
        if first.isdigit():
            idx = int(first)
            for r in rows:
                if r[0].isdigit() and int(r[0]) == idx:
                    return r
            if 0 <= idx < len(rows):
                return rows[idx]
    return rows[0]


def collect_host_telemetry(
    py_bin: str | None = None,
    *,
    cuda_visible_devices: str | None = None,
) -> dict[str, Any]:
    """Collect narrow hardware-class & software-stack telemetry for one pinned device."""
    info: dict[str, Any] = {
        "hostname": platform.node(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu_model": _cpu_model_name(),
        "cpu_count_logical": os.cpu_count(),
        "system_ram_gib": _system_ram_gib(),
        "cuda_visible_devices_requested": cuda_visible_devices if cuda_visible_devices is not None else os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    if hasattr(os, "sched_getaffinity"):
        try:
            info["cpu_affinity_count"] = len(os.sched_getaffinity(0))
        except OSError:
            pass

    target_py = os.path.abspath(py_bin) if py_bin else sys.executable
    pkg_script = (
        "import importlib.metadata, json; "
        "pkgs=['jax','jaxlib','jax-cuda13-plugin','jax-cuda13-pjrt','jax-cuda12-plugin',"
        "'cuequivariance','cuequivariance-jax','cuequivariance-ops-cu13','cuequivariance-ops-jax-cu13',"
        "'cuequivariance-ops-cu12','cuequivariance-ops-jax-cu12','triton','biotite','scipy','numpy',"
        "'optax','dm-haiku','metaljax','nvidia-cudnn-cu13','nvidia-cublas-cu13','nvidia-cuda-nvrtc-cu13']; "
        "out={}; "
        "\nfor p in pkgs:\n"
        "  try: out[p]=importlib.metadata.version(p)\n"
        "  except Exception: pass\n"
        "print(json.dumps(out, sort_keys=True))"
    )
    pkg_raw = _run_text([target_py, "-c", pkg_script], timeout=15.0)
    if pkg_raw:
        try:
            info["packages"] = json.loads(pkg_raw)
        except Exception:
            info["packages"] = {}
    else:
        info["packages"] = {}

    if sys.platform == "darwin" and platform.machine() == "arm64":
        info["apple_chip"] = info["cpu_model"]
        info["macos_version"] = platform.mac_ver()[0]
        info["backend"] = "metal" if "metaljax" in info["packages"] else "cpu"
    else:
        fields = [
            "index", "name", "uuid", "pci.bus_id", "pci.device_id", "memory.total",
            "memory.used", "driver_version", "compute_cap", "power.limit",
            "power.default_limit", "power.max_limit", "temperature.gpu",
            "clocks.max.sm", "clocks.current.sm", "mig.mode.current",
        ]
        raw = _run_text([
            "nvidia-smi",
            f"--query-gpu={','.join(fields)}",
            "--format=csv,noheader,nounits",
        ])
        if raw:
            lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
            info["host_gpu_count"] = len(lines)
            parts = _select_nvidia_row(lines, cuda_visible_devices)
            if len(parts) >= len(fields):
                info["backend"] = "cuda"
                info["gpu_index"] = int(parts[0]) if parts[0].isdigit() else 0
                info["gpu_name"] = parts[1]
                info["gpu_uuid"] = parts[2]
                info["pci_bus_id"] = parts[3]
                info["pci_device_id"] = parts[4]
                info["gpu_memory_total_mib"] = _safe_float(parts[5])
                info["gpu_memory_total_gib"] = (
                    round(float(info["gpu_memory_total_mib"]) / 1024.0, 2)
                    if info["gpu_memory_total_mib"] is not None
                    else None
                )
                info["idle_memory_used_mib"] = _safe_float(parts[6])
                info["driver_version"] = parts[7]
                info["compute_capability"] = parts[8]
                info["power_limit_w"] = _safe_float(parts[9])
                info["power_default_limit_w"] = _safe_float(parts[10])
                info["power_max_limit_w"] = _safe_float(parts[11])
                info["idle_temp_c"] = _safe_float(parts[12])
                info["max_sm_clock_mhz"] = _safe_float(parts[13])
                info["idle_sm_clock_mhz"] = _safe_float(parts[14])
                info["mig_mode"] = parts[15]
                # Single canonical device pin for all child processes & telemetry monitoring
                info["pinned_cuda_visible_devices"] = info["gpu_uuid"] or str(info["gpu_index"])
        else:
            info["backend"] = "cpu"

    info["hardware_sku"] = classify_hardware_sku(info)
    return info


def check_host_preflight(telemetry: dict[str, Any], *, expected_epoch: str = "") -> dict[str, Any]:
    """Verify host meets clean benchmark preconditions (backend, epoch package lock, TDP, idle VRAM, thermals)."""
    issues: list[str] = []
    warnings_list: list[str] = []
    backend = str(telemetry.get("backend") or "cpu").lower()
    pkgs = telemetry.get("packages") or {}

    if expected_epoch.startswith("cuda"):
        if backend != "cuda":
            issues.append(f"Epoch {expected_epoch!r} requires CUDA backend, but host resolved {backend!r}")
        if "jax0.11.2" in expected_epoch:
            jax_pkgs = ("jax", "jaxlib", "jax-cuda13-plugin", "jax-cuda13-pjrt") if "cuda13" in expected_epoch else ("jax", "jaxlib")
            for pkg in jax_pkgs:
                if pkgs.get(pkg) != "0.11.2":
                    issues.append(f"Epoch {expected_epoch!r} requires {pkg}==0.11.2, got {pkgs.get(pkg)!r}")
        if "cueq0.14.0" in expected_epoch:
            cueq_pkgs = ("cuequivariance", "cuequivariance-jax", "cuequivariance-ops-cu13", "cuequivariance-ops-jax-cu13") if "cuda13" in expected_epoch else ("cuequivariance", "cuequivariance-jax")
            for pkg in cueq_pkgs:
                if pkgs.get(pkg) != "0.14.0":
                    issues.append(f"Epoch {expected_epoch!r} requires {pkg}==0.14.0, got {pkgs.get(pkg)!r}")
    if expected_epoch.startswith("metal"):
        if backend != "metal":
            issues.append(f"Epoch {expected_epoch!r} requires Metal backend (metaljax installed), got {backend!r}")
        if "jax0.11.2" in expected_epoch:
            for pkg in ("jax", "jaxlib"):
                if pkgs.get(pkg) != "0.11.2":
                    issues.append(f"Epoch {expected_epoch!r} requires {pkg}==0.11.2, got {pkgs.get(pkg)!r}")
        if "metaljax0.11.9" in expected_epoch:
            mj = str(pkgs.get("metaljax") or "")
            if mj not in ("0.11.9", "0.11.9+fbc3", "0.11.9+fbc4"):
                issues.append(f"Epoch {expected_epoch!r} requires metaljax in (0.11.9, 0.11.9+fbc3, 0.11.9+fbc4), got {pkgs.get('metaljax')!r}")

    if backend == "cuda":
        p_lim = telemetry.get("power_limit_w")
        p_ref = telemetry.get("power_default_limit_w") or telemetry.get("power_max_limit_w")
        if p_lim and p_ref and p_ref > 0 and (p_lim / p_ref) < PREFLIGHT_MIN_POWER_RATIO:
            issues.append(f"GPU power cap {p_lim:.0f}W < {PREFLIGHT_MIN_POWER_RATIO:.0%} of default {p_ref:.0f}W")
        idle_mib = telemetry.get("idle_memory_used_mib")
        if idle_mib is not None and idle_mib > PREFLIGHT_MAX_IDLE_MIB:
            issues.append(f"GPU idle memory {idle_mib:.0f} MiB > {PREFLIGHT_MAX_IDLE_MIB:.0f} MiB (competing process?)")
        idle_t = telemetry.get("idle_temp_c")
        if idle_t is not None and idle_t > PREFLIGHT_MAX_IDLE_TEMP_C:
            warnings_list.append(f"GPU idle temperature {idle_t:.0f}C > {PREFLIGHT_MAX_IDLE_TEMP_C:.0f}C")
        mig = str(telemetry.get("mig_mode") or "").lower()
        if mig == "enabled":
            warnings_list.append("MIG mode is enabled on selected GPU")
    return {"ok": len(issues) == 0, "issues": issues, "warnings": warnings_list}


def make_hermetic_env(
    *,
    repo_dir: str,
    params_dir: str | None,
    isolation_root: str,
    jax_cache_dir: str | None = None,
    triton_cache_dir: str | None = None,
    cuda_cache_dir: str | None = None,
    xdg_cache_dir: str | None = None,
    cuda_visible_devices: str | None = None,
    extra_env: dict[str, str] | None = None,
) -> tuple[dict[str, str], dict[str, str]]:
    """Build a 4-cache hermetic subprocess environment with uniform persistent cache thresholds.

    Explicitly sets JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 and
    JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=-1 so b972681, v1.0.0, and v1.0.1 share
    an identical persistent compilation cache policy.
    """
    home_dir = os.path.join(isolation_root, "home")
    tmp_dir = os.path.join(isolation_root, "tmp")
    xdg_dir = xdg_cache_dir or os.path.join(isolation_root, "xdg_cache")
    jax_dir = jax_cache_dir or os.path.join(isolation_root, "jax_cache")
    triton_dir = triton_cache_dir or os.path.join(isolation_root, "triton_cache")
    cuda_dir = cuda_cache_dir or os.path.join(isolation_root, "cuda_compute_cache")

    for d in (home_dir, tmp_dir, xdg_dir, jax_dir, triton_dir, cuda_dir):
        os.makedirs(d, mode=0o700, exist_ok=True)

    env = os.environ.copy()
    for k in list(env.keys()):
        if k in POLLUTED_ENV_KEYS or k.startswith(("BC2_", "JAX_")):
            env.pop(k, None)

    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONPATH"] = os.path.realpath(repo_dir)
    if params_dir:
        env["BINDCRAFT_AF2_PARAMS"] = os.path.realpath(params_dir)
    env["HOME"] = home_dir
    env["XDG_CACHE_HOME"] = xdg_dir
    env["TMPDIR"] = tmp_dir
    env["TEMP"] = tmp_dir
    env["TMP"] = tmp_dir
    env["JAX_COMPILATION_CACHE_DIR"] = jax_dir
    env["TRITON_CACHE_DIR"] = triton_dir
    env["CUDA_CACHE_PATH"] = cuda_dir
    # Uniform cache persistence thresholds across b972681, v1.0.0, and v1.0.1+
    env["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "0"
    env["JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES"] = "-1"
    if cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)
    if extra_env:
        env.update(extra_env)

    cache_paths = {
        "home": home_dir,
        "tmp": tmp_dir,
        "xdg_cache": xdg_dir,
        "jax_cache": jax_dir,
        "triton_cache": triton_dir,
        "cuda_cache": cuda_dir,
    }
    return env, cache_paths


def cache_dir_stats(cache_root: str | Path) -> dict[str, Any]:
    root = Path(cache_root)
    if not root.is_dir():
        return {"files": 0, "total_mib": 0.0, "large_files_ge_1mib": 0, "shape_markers": 0}
    files = [p for p in root.rglob("*") if p.is_file() and not p.name.endswith(".lock") and not p.name.startswith(".")]
    markers = [p for p in root.rglob(".tc2_shape_*.ok") if p.is_file()]
    total_bytes = sum(p.stat().st_size for p in files)
    large = sum(1 for p in files if p.stat().st_size >= 1024 * 1024)
    return {
        "files": len(files),
        "total_mib": round(total_bytes / (1024.0 ** 2), 2),
        "large_files_ge_1mib": large,
        "shape_markers": len(markers),
    }


def _descendant_pids(root_pid: int) -> set[int]:
    """Return {root_pid} plus any live child/descendant PIDs (fast /proc walk on Linux, ps fallback)."""
    pids = {root_pid}
    if os.path.isdir("/proc"):
        children: dict[int, list[int]] = {}
        try:
            for entry in os.listdir("/proc"):
                if not entry.isdigit():
                    continue
                try:
                    with open(f"/proc/{entry}/stat", "rb") as fh:
                        data = fh.read()
                    rparen = data.rfind(b")")
                    if rparen < 0:
                        continue
                    fields = data[rparen + 2:].split()
                    if len(fields) >= 2:
                        ppid = int(fields[1])
                        children.setdefault(ppid, []).append(int(entry))
                except OSError:
                    continue
        except OSError:
            pass
        stack = [root_pid]
        while stack:
            cur = stack.pop()
            for ch in children.get(cur, ()):
                if ch not in pids:
                    pids.add(ch)
                    stack.append(ch)
        return pids

    raw = _run_text(["ps", "-eo", "pid=,ppid="], timeout=2.0)
    if not raw:
        return pids
    children = {}
    for line in raw.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            children.setdefault(int(parts[1]), []).append(int(parts[0]))
    stack = [root_pid]
    while stack:
        cur = stack.pop()
        for ch in children.get(cur, ()):
            if ch not in pids:
                pids.add(ch)
                stack.append(ch)
    return pids


class GpuTelemetryMonitor:
    """50 ms PID-scoped NVML peak VRAM + clock/power/thermal telemetry monitor.

    Uses zero-fork `pynvml` + `/proc` descendant walks on Linux (falling back to `nvidia-smi`
    if `pynvml` is absent). On macOS, samples host RSS cleanly. Keeps PID and board peaks
    explicitly separate (never silently substituting board peak into PID peak).
    Call `summary()` AFTER exiting the `with` context manager so the sampler thread has joined.
    """

    def __init__(self, *, gpu_index: int = 0, interval_s: float = 0.05) -> None:
        self.gpu_index = int(gpu_index)
        self.interval_s = float(interval_s)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._root_pid: int | None = None
        self._lock = threading.Lock()

        self.instrument: str = "none"
        self.baseline_board_mib: float = 0.0
        self.peak_board_mib: float = 0.0
        self.peak_pid_mib: float = 0.0
        self.pid_samples_seen: int = 0
        self.peak_host_rss_mib: float = 0.0
        self.sm_clocks_mhz: list[float] = []
        self.power_draws_w: list[float] = []
        self.temps_c: list[float] = []
        self.sample_count: int = 0
        self._nvml = None
        self._nvml_handle = None

    def set_root_pid(self, pid: int) -> None:
        with self._lock:
            self._root_pid = int(pid)

    def _init_backend(self) -> bool:
        if sys.platform == "darwin":
            self.instrument = "darwin_ps_rss_250ms"
            self.interval_s = max(self.interval_s, 0.25)
            return True
        for mod_name in ("pynvml", "nvidia_smi"):
            try:
                nvml = __import__(mod_name)
                if hasattr(nvml, "nvmlInit"):
                    nvml.nvmlInit()
                    handle = nvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
                    self._nvml = nvml
                    self._nvml_handle = handle
                    self.instrument = "pynvml_50ms"
                    return True
            except Exception:
                continue
        if shutil.which("nvidia-smi"):
            self.instrument = "nvidia_smi_100ms"
            self.interval_s = max(self.interval_s, 0.10)
            return True
        return False

    def _poll_once(self, poll_slow_stats: bool) -> None:
        with self._lock:
            root_pid = self._root_pid

        if self.instrument == "darwin_ps_rss_250ms":
            if root_pid is not None:
                tree = _descendant_pids(root_pid)
                pid_arg = ",".join(str(p) for p in sorted(tree))
                raw = _run_text(["ps", "-o", "rss=", "-p", pid_arg], timeout=2.0)
                if raw:
                    kb = sum(float(x) for x in raw.split() if x.isdigit())
                    mib = kb / 1024.0
                    if mib > self.peak_host_rss_mib:
                        self.peak_host_rss_mib = mib
                    self.sample_count += 1
            return

        if self._nvml is not None and self._nvml_handle is not None:
            nvml = self._nvml
            h = self._nvml_handle
            try:
                mem = nvml.nvmlDeviceGetMemoryInfo(h)
                board_mib = float(mem.used) / (1024.0 ** 2)
                if board_mib > self.peak_board_mib:
                    self.peak_board_mib = board_mib
                if root_pid is not None:
                    tree = _descendant_pids(root_pid)
                    procs = nvml.nvmlDeviceGetComputeRunningProcesses(h)
                    matched = [
                        int(getattr(p, "usedGpuMemory", 0) or 0)
                        for p in procs
                        if int(getattr(p, "pid", -1)) in tree
                    ]
                    if matched:
                        self.pid_samples_seen += 1
                        pid_mib = float(sum(matched)) / (1024.0 ** 2)
                        if pid_mib > self.peak_pid_mib:
                            self.peak_pid_mib = pid_mib
                if poll_slow_stats:
                    try:
                        self.sm_clocks_mhz.append(float(nvml.nvmlDeviceGetClockInfo(h, nvml.NVML_CLOCK_SM)))
                    except Exception:
                        pass
                    try:
                        self.power_draws_w.append(float(nvml.nvmlDeviceGetPowerUsage(h)) / 1000.0)
                    except Exception:
                        pass
                    try:
                        self.temps_c.append(float(nvml.nvmlDeviceGetTemperature(h, nvml.NVML_TEMPERATURE_GPU)))
                    except Exception:
                        pass
                self.sample_count += 1
            except Exception:
                pass
            return

        if self.instrument == "nvidia_smi_100ms":
            raw = _run_text([
                "nvidia-smi",
                "-i", str(self.gpu_index),
                "--query-gpu=memory.used,clocks.current.sm,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
            ], timeout=2.0)
            if raw:
                parts = [p.strip() for p in raw.splitlines()[0].split(",")]
                if len(parts) >= 4:
                    bm = _safe_float(parts[0])
                    if bm is not None and bm > self.peak_board_mib:
                        self.peak_board_mib = bm
                    if poll_slow_stats:
                        clk = _safe_float(parts[1])
                        pw = _safe_float(parts[2])
                        tc = _safe_float(parts[3])
                        if clk is not None:
                            self.sm_clocks_mhz.append(clk)
                        if pw is not None:
                            self.power_draws_w.append(pw)
                        if tc is not None:
                            self.temps_c.append(tc)
                    self.sample_count += 1
            if root_pid is not None:
                praw = _run_text([
                    "nvidia-smi",
                    "-i", str(self.gpu_index),
                    "--query-compute-apps=pid,used_gpu_memory",
                    "--format=csv,noheader,nounits",
                ], timeout=2.0)
                if praw:
                    tree = _descendant_pids(root_pid)
                    pid_mib = 0.0
                    hit = False
                    for ln in praw.splitlines():
                        pp = [x.strip() for x in ln.split(",")]
                        if len(pp) >= 2 and pp[0].isdigit() and int(pp[0]) in tree:
                            v = _safe_float(pp[1])
                            if v is not None:
                                pid_mib += v
                                hit = True
                    if hit:
                        self.pid_samples_seen += 1
                        if pid_mib > self.peak_pid_mib:
                            self.peak_pid_mib = pid_mib

    def _run(self) -> None:
        step = 0
        slow_every = max(1, int(round(0.25 / self.interval_s)))
        while not self._stop.is_set():
            self._poll_once(poll_slow_stats=(step % slow_every == 0))
            step += 1
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "GpuTelemetryMonitor":
        if self._init_backend():
            self._poll_once(poll_slow_stats=True)
            self.baseline_board_mib = self.peak_board_mib
            self._thread = threading.Thread(target=self._run, daemon=True, name="tc2_bench_nvml")
            self._thread.start()
        return self

    def __exit__(self, *_args) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml = None
            self._nvml_handle = None

    def board_event(self) -> dict[str, Any]:
        """Report board samples separately from process peaks, after monitor exit."""
        peak = int(self.peak_board_mib * 1024**2) if self.peak_board_mib > 0 else None
        return {
            "source": self.instrument,
            "board_peak_bytes": peak,
            "sample_interval_s": self.interval_s if peak is not None else None,
            "outcome": "success" if peak is not None else "unknown",
            "reason": None if peak is not None else "board_telemetry_unavailable",
        }

    def summary(self) -> dict[str, Any]:
        def _pct(vals: list[float], q: float) -> float | None:
            if not vals:
                return None
            s = sorted(vals)
            idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
            return round(s[idx], 1)

        if self.pid_samples_seen > 0 and self.peak_pid_mib > 0:
            peak_source = "pid"
            eff_peak_gib: float | None = round(self.peak_pid_mib / 1024.0, 3)
        elif self.peak_board_mib > 0:
            peak_source = "board"
            eff_peak_gib = round(self.peak_board_mib / 1024.0, 3)
        else:
            peak_source = "none"
            eff_peak_gib = None

        return {
            "instrument": self.instrument,
            "sample_count": self.sample_count,
            "pid_samples_seen": self.pid_samples_seen,
            "peak_source": peak_source,
            "baseline_board_gib": round(self.baseline_board_mib / 1024.0, 3),
            "peak_board_gib": round(self.peak_board_mib / 1024.0, 3) if self.peak_board_mib > 0 else None,
            "peak_pid_gib": round(self.peak_pid_mib / 1024.0, 3) if self.pid_samples_seen > 0 else None,
            "effective_peak_gib": eff_peak_gib,
            "peak_host_rss_gib": round(self.peak_host_rss_mib / 1024.0, 3) if self.peak_host_rss_mib > 0 else None,
            "sm_clock_mhz_p50": _pct(self.sm_clocks_mhz, 0.50),
            "sm_clock_mhz_p95": _pct(self.sm_clocks_mhz, 0.95),
            "power_draw_w_p50": _pct(self.power_draws_w, 0.50),
            "power_draw_w_p95": _pct(self.power_draws_w, 0.95),
            "temp_c_max": round(max(self.temps_c), 1) if self.temps_c else None,
        }


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
