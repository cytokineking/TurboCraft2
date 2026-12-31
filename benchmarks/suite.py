#!/usr/bin/env python3
# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Canonical TurboCraft2 Epoch-Ledger Benchmark Suite Runner.

Supports:
  --tiers canary,micro,campaign,capacity (or 'all')
  --arms b972681,v1.0.0,v1.0.1 (detached git worktrees sharing ONE locked virtualenv!)
  --hero-extras (pdl1_vhh multimer validation, workers_per_gpu=auto comparison, fast_kernels=false parity)
  --qualify-cuda (CUDA selfcheck + boundary/Threefry/direct-API/cache qualification before benchmarking)
  --abort-on-red (stop early if Canary host-qualification gate returns 'red' or 'failed')
  --seed-canary (persist initial Canary calibration block onto frozen v1.0.0 anchor record)
  --events-jsonl PATH (new .jsonl sidecar and replicates under LEDGER_DIR/diagnostics only)
    Recursive statistics tools must exclude records with a diagnostic marker.
  --detailed-events (also observe compiler, policy and background events)
  --dry-run (print resolved plan, SKUs, and CLI commands without launching GPU workloads)

Example (full Epoch-1 seed on a CUDA GPU):
  python -m benchmarks.suite \
    --arms b972681,v1.0.0,v1.0.1=<COMMIT_SHA> \
    --tiers canary,micro,campaign,capacity \
    --seed-canary \
    --abort-on-red \
    --hero-extras \
    --qualify-cuda \
    --params-dir /path/to/af2_params \
    --ledger-dir benchmarks/ledger
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from collections import Counter
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmarks import LEDGER_SCHEMA_VERSION
from benchmarks.ledger import (
    atomic_write_json,
    check_canary_against_ledger,
    extract_canary_metrics,
    verify_campaign_pairing,
    write_ledger_record,
)
from benchmarks.spec import (
    CAMPAIGN_CASES,
    CANARY_ANCHOR_SHA,
    CANARY_ANCHOR_VERSION,
    CANARY_PROBE_NAMES,
    CAPACITY_RUNGS,
    CUDA13_EPOCH_ID,
    EXPECTED_DEFAULT_STAGE_ROUNDS,
    EXPECTED_DEFAULT_TOTAL_ROUNDS,
    METAL_EPOCH_ID,
    METAL_FBC7_EPOCH_ID,
    MICRO_CASES,
    TPU_EPOCH_ID,
    UPSTREAM_PARENT_SHA,
    UPSTREAM_PARENT_VERSION,
    CampaignCaseSpec,
    CapacityRungSpec,
    MicroCaseSpec,
    build_campaign_cli_args,
    build_warmup_cli_args,
)
from benchmarks.telemetry import (
    AF2_CAMPAIGN_MODELS,
    GpuTelemetryMonitor,
    cache_dir_stats,
    check_host_preflight,
    collect_env_overrides,
    collect_host_telemetry,
    make_hermetic_env,
    parse_metaljax_timing,
    snapshot_runtime_env,
    validate_af2_params_dir,
)

# Set only by the CLI for the duration of a diagnostic arm. Old worktrees
# need no copy of the observer, and untraced children never import it.
_EVENT_SETTINGS = ContextVar("benchmark_event_settings", default=None)

# Strict import-isolation preamble shared by ALL child scripts:
# Strips any editable-install finder mapped to another checkout, pins sys.path[0] to repo,
# restricts bindcraft.__path__ strictly to the active worktree, and raises explicit
# RuntimeError (immune to PYTHONOPTIMIZE) on any out-of-tree import.
_IMPORT_GUARD_PREAMBLE = r"""
import os, sys
_repo = os.path.realpath(os.environ["PYTHONPATH"])
sys.path = [_repo] + [p for p in sys.path if os.path.realpath(p) != _repo]
sys.meta_path = [
    f for f in sys.meta_path
    if "turbocraft2" not in (getattr(f, "__name__", "") + repr(f)).lower()
    and "bindcraft" not in (getattr(f, "__name__", "") + repr(f)).lower()
]
import bindcraft
_actual = os.path.realpath(bindcraft.__file__)
if not _actual.startswith(_repo + os.sep):
    raise RuntimeError(f"Out-of-tree bindcraft import: {_actual} vs {_repo}")
_pkg_dir = os.path.join(_repo, "bindcraft")
bindcraft.__path__ = [_pkg_dir]

def _backend_module(kind):
    # The same child scripts run against both current and historical arms.
    from importlib import import_module
    if bool(getattr(bindcraft, "__ariax_formers_explicit_api__", False)):
        if kind == "cuda":
            return import_module("bindcraft.af.cuda_fallback")
        if kind == "metal":
            return import_module("bindcraft._engine.metal").kernels
        return import_module("bindcraft._engine." + kind)
    legacy = "_tpu" if kind == "tpu" else "_accel_" + kind
    return import_module("bindcraft." + legacy)
_event_log = globals().get("_event_log")
"""

CLI_IMPORT_SHIM = _IMPORT_GUARD_PREAMBLE + r"""
import atexit, json as _json
# Refuse silent AF2 weight download inside any benchmarked CLI process.
try:
    import bindcraft.model_weights as _mw
    def _refuse_dl(destination):
        raise RuntimeError(
            f"Benchmark refused AF2 weight download to {destination}; pre-stage weights and set BINDCRAFT_AF2_PARAMS"
        )
    _mw.download_alphafold_parameters = _refuse_dl
    _orig_af2_params = _mw.alphafold_parameters
    def _checked_af2_params(download=True):
        return _orig_af2_params(download=False)
    _mw.alphafold_parameters = _checked_af2_params
except Exception:
    pass
import bindcraft.cli as _bc_cli
_jax_cache_events = {}
_jax_listener_registered = False
def _register_jax_cache_listener():
    global _jax_listener_registered
    if _jax_listener_registered:
        return
    try:
        import jax.monitoring as _jm
        _jm.register_event_listener(
            lambda name: _jax_cache_events.__setitem__(name, _jax_cache_events.get(name, 0) + 1)
            if "compilation_cache" in name
            else None
        )
        _jax_listener_registered = True
    except Exception:
        pass
def _is_tpu_preinit():
    if "jax" in sys.modules or "BINDCRAFT_WORKER_ID" in os.environ:
        return False
    try:
        return bool(_backend_module("tpu").tpu_requested())
    except Exception:
        return False
_orig_ucc = getattr(_bc_cli, "use_campaign_compile_cache", None)
if callable(_orig_ucc):
    def _traced_ucc(*args, **kwargs):
        res = _orig_ucc(*args, **kwargs)
        if _event_log and _detailed:
            _event_module["install_observers"](_event_log, background=True)
        if not _is_tpu_preinit():
            _register_jax_cache_listener()
        return res
    _bc_cli.use_campaign_compile_cache = _traced_ucc
_orig_pinned_env = getattr(_bc_cli, "_pinned_env", None)
if callable(_orig_pinned_env):
    from contextlib import contextmanager as _cm
    @_cm
    def _traced_pinned_env(updates):
        with _orig_pinned_env(updates):
            if os.environ.get("JAX_PLATFORMS", "").strip().lower() != "cpu":
                _register_jax_cache_listener()
            yield
    _bc_cli._pinned_env = _traced_pinned_env
atexit.register(
    lambda: print("TC2_JAX_CACHE_EVENTS:" + _json.dumps(_jax_cache_events, sort_keys=True), flush=True)
    if _jax_cache_events
    else None
)
print("TC2_EFFECTIVE_ALLOCATOR:" + (os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR") or "default"), flush=True)
_bc_cli.main(sys.argv[1:])
"""

# Shared output & parameter synchronization helper.
# `materialize_lazy=True` (used in Tier 1 microbenchmarks) forces identical materialized
# StructurePrediction outputs across eager (b972681/v1.0.0) and lazy (v1.0.1+) arms;
# `materialize_lazy=False` (used in Tier 3 capacity ladder) preserves real runtime VRAM.
_SYNC_TREE_SNIPPET = r"""
from collections.abc import Mapping as _Mapping

def sync_tree(obj, *, materialize_lazy=False):
    if isinstance(obj, jax.Array):
        jax.block_until_ready(obj)
        return
    if isinstance(obj, (tuple, list)):
        for x in obj:
            sync_tree(x, materialize_lazy=materialize_lazy)
        return
    if isinstance(obj, dict):
        for v in obj.values():
            sync_tree(v, materialize_lazy=materialize_lazy)
        return
    # Handle _LazyMetricsDict (MutableMapping backed by ._raw / ._trimmed)
    raw_map = getattr(obj, "_raw", None)
    if isinstance(raw_map, dict) and not materialize_lazy:
        sync_tree(raw_map, materialize_lazy=False)
        trimmed_map = getattr(obj, "_trimmed", None)
        if isinstance(trimmed_map, dict):
            sync_tree(trimmed_map, materialize_lazy=False)
        return
    if isinstance(obj, _Mapping):
        for v in obj.values():
            sync_tree(v, materialize_lazy=materialize_lazy)
        return
    # Handle _LazyStructurePrediction (stay lazy for capacity VRAM, or materialize for symmetric Tier 1 micro parity)
    if hasattr(obj, "_positions") and hasattr(obj, "_metrics") and not materialize_lazy:
        if getattr(obj, "_protein_complex", None) is None:
            for attr in ("_positions", "_mask", "_metrics"):
                val = getattr(obj, attr, None)
                if val is not None:
                    sync_tree(val, materialize_lazy=False)
            return
    # Standard StructurePrediction / Protein (also triggers lazy properties when materialize_lazy=True)
    for attr in ("protein_complex", "metrics", "sequence", "atoms", "atom_mask", "flags", "residue_index"):
        val = getattr(obj, attr, None)
        if val is not None:
            sync_tree(val, materialize_lazy=materialize_lazy)
"""

# The existing child fences still define all synchronized samples. Detailed
# hooks start only after imports, configuration and existing input preparation.
_PROBE_EVENTS = r"""
if _event_log:
    _event_log.identity["raw_size"] = int(real_len)
    if _detailed:
        _event_module["install_observers"](_event_log)

    def record_sample(event, start_ns, index=0):
        plan = getattr(model, "last_subbatch_size", "auto")
        _event_log.emit(event, start_ns=start_ns, sample=index, outcome="success",
                        source="synchronized_probe", selected_plan="full" if plan is None else
                        (str(plan) if plan != "auto" else None), reason="cache_not_attributed")
    _sample_start = time.monotonic_ns()
"""

# Authoritative ExecutedGraphRecord extraction, integrity gate, and TPU provenance helper
# injected into isolated child scripts (reusing benchmarks.telemetry for env/weights/provenance).
_EXECUTABLE_INSPECT_SNIPPET = r"""
import importlib.util as _ilu
import math as _math
import os as _os
import sys as _sys
_harness_dir = _os.environ.get("TC2_BENCH_HARNESS_DIR") or globals().get("_repo") or ""
_telem_path = _os.path.join(_harness_dir, "benchmarks", "telemetry.py") if _harness_dir else ""
if _telem_path and _os.path.isfile(_telem_path):
    _added_hdir = _harness_dir not in _sys.path
    if _added_hdir:
        _sys.path.insert(0, _harness_dir)
    try:
        _tspec = _ilu.spec_from_file_location("_tc2_harness_telemetry", _telem_path)
        _telemetry = _ilu.module_from_spec(_tspec)
        _tspec.loader.exec_module(_telemetry)
    finally:
        if _added_hdir:
            try:
                _sys.path.remove(_harness_dir)
            except ValueError:
                pass
else:
    from benchmarks import telemetry as _telemetry

def _child_provenance(params_dir):
    import importlib.metadata as _md
    import platform as _pf
    pkgs = {}
    for pname in ("jax", "jaxlib", "libtpu"):
        try:
            pkgs[pname] = _md.version(pname)
        except Exception:
            pkgs[pname] = None
    try:
        devs = jax.devices()
    except Exception:
        devs = []
    d0 = devs[0] if devs else None
    git_prov = _telemetry._git_provenance(_repo)
    git_sha = git_prov.get("git_sha")
    if not git_sha:
        sha_file = os.path.join(_repo, ".git_sha")
        if os.path.isfile(sha_file):
            try:
                git_sha = open(sha_file, encoding="utf-8").read().strip() or None
            except Exception:
                pass
    fp_info = _telemetry.compute_checkpoint_fingerprint(params_dir, min_file_bytes=1)
    ckpt_fp = (
        {k: fp_info[k] for k in ("fingerprint", "file_count", "total_bytes")}
        if isinstance(fp_info, dict)
        else None
    )
    env_snap = _telemetry.snapshot_runtime_env()
    return {
        "git_sha": git_sha,
        "git_tree": git_prov.get("git_tree_hash"),
        "device_kind": getattr(d0, "device_kind", None),
        "chip_count": len(devs),
        "python": _pf.python_version(),
        "jax": pkgs["jax"],
        "jaxlib": pkgs["jaxlib"],
        "libtpu": pkgs["libtpu"],
        "checkpoint_fingerprint": ckpt_fp,
        "LIBTPU_INIT_ARGS": env_snap.get("LIBTPU_INIT_ARGS", ""),
        "XLA_FLAGS": env_snap.get("XLA_FLAGS", ""),
        "BC2_ENV": {k: v for k, v in env_snap.items() if k.startswith("BC2_")},
    }

def _block_weight_download():
    try:
        from bindcraft import model_weights as _mw
        def _blocked(destination):
            raise RuntimeError(f"Benchmark refused AF2 weight download to {destination}")
        _mw.download_alphafold_parameters = _blocked
    except Exception:
        pass

def _device_memory_stats():
    try:
        stats = jax.devices()[0].memory_stats() or {}
        return {k: v for k, v in stats.items() if isinstance(v, (int, float, bool, str))}
    except Exception:
        return {}

def _thaw_record_value(val):
    from collections.abc import Mapping as _RecMapping
    if isinstance(val, _RecMapping):
        return {k: _thaw_record_value(v) for k, v in val.items()}
    if isinstance(val, (tuple, list)):
        return [_thaw_record_value(x) for x in val]
    return val

def _record_to_dict(rec):
    if rec is None:
        return None
    if hasattr(rec, "to_dict") and callable(rec.to_dict):
        return rec.to_dict()
    if isinstance(rec, dict):
        return _thaw_record_value(rec)
    fields = (
        "role", "model", "requested_attention_backend", "executed_attention_backend",
        "executed_subbatch_size", "tri_attn_override", "tpu_kernel_policy",
        "admission_status", "admission_metric", "admission_estimate_bytes",
        "admission_budget_bytes", "memory_report", "hlo_report",
        "fallback_history", "compile_wall_s", "executable_fingerprint",
    )
    out = {f: _thaw_record_value(getattr(rec, f)) for f in fields if hasattr(rec, f)}
    return out if out else None

def _extract_execution_info(model, mode):
    exec_attr = "last_executed_grad_record" if mode == "grad" else "last_executed_val_record"
    alias_attr = "last_grad_record" if mode == "grad" else "last_val_record"
    compiled_attr = "last_compiled_grad_record" if mode == "grad" else "last_compiled_val_record"
    rec_obj = getattr(model, exec_attr, None)
    if rec_obj is None:
        rec_obj = getattr(model, alias_attr, None)
    source = "executed_graph_record"
    if rec_obj is None:
        rec_obj = getattr(model, compiled_attr, None)
        if rec_obj is not None:
            source = "compiled_graph_record"
    raw_record = _record_to_dict(rec_obj)
    if raw_record is None:
        return {
            "source": "missing",
            "execution_record": None,
            "memory_analysis": {},
            "hlo_routing": {},
            "fallback_history": [],
            "executed_attention_backend": None,
            "executed_subbatch_size": None,
        }
    exec_mem = dict(raw_record.get("memory_report") or {})
    if exec_mem and "total_bytes" not in exec_mem and "claimed_bytes" in exec_mem:
        exec_mem["total_bytes"] = int(exec_mem["claimed_bytes"] or 0)
    exec_hlo = dict(raw_record.get("hlo_report") or {})
    fb = raw_record.get("fallback_history")
    return {
        "source": source,
        "execution_record": raw_record,
        "memory_analysis": exec_mem,
        "hlo_routing": exec_hlo,
        "fallback_history": list(fb) if isinstance(fb, (list, tuple)) else [],
        "executed_attention_backend": raw_record.get("executed_attention_backend"),
        "executed_subbatch_size": raw_record.get("executed_subbatch_size"),
    }

def _validate_probe_integrity(mode, exec_info, output_summary, timings=None, *, require_exec_record=True):
    errors = []
    if require_exec_record:
        exec_be = exec_info.get("executed_attention_backend")
        if not exec_be or str(exec_be).strip().lower() in ("unknown", "none"):
            errors.append(f"missing executed_attention_backend (got {exec_be!r})")
        mem = exec_info.get("memory_analysis") or {}
        if not mem or ("total_bytes" not in mem and "claimed_bytes" not in mem):
            errors.append("missing memory_analysis")
        else:
            _mem_tot = int(mem.get("total_bytes") if mem.get("total_bytes") is not None else (mem.get("claimed_bytes") or 0))
            _mem_peak = int(mem.get("peak_memory_in_bytes") or 0)
            _mem_temp = int(mem.get("temp_size_in_bytes") or 0)
            if _mem_tot <= 0 and _mem_peak <= 0 and _mem_temp <= 0:
                errors.append("memory_analysis has zero/missing required bytes (peak/temp/total <= 0)")
        hlo = exec_info.get("hlo_routing") or {}
        if not hlo or not hlo.get("hlo_available"):
            errors.append("missing hlo_routing")
    out_sum = output_summary or {}
    if out_sum.get("error"):
        errors.append(f"output_summary error: {out_sum['error']}")
    def _is_finite_num(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and _math.isfinite(float(v))
    if isinstance(timings, dict):
        for tk, tv in timings.items():
            if not _is_finite_num(tv) or float(tv) <= 0.0:
                errors.append(f"null or non-positive timing {tk}: {tv!r}")
    if mode == "grad":
        if not out_sum.get("loss_finite") or not _is_finite_num(out_sum.get("loss")):
            errors.append(f"non-finite or missing grad loss: {out_sum.get('loss')!r}")
        gnorms = out_sum.get("grad_l2_norms")
        if not isinstance(gnorms, dict) or not gnorms:
            errors.append(f"missing grad_l2_norms (got {type(gnorms).__name__})")
        else:
            bad_g = [k for k, v in gnorms.items() if not _is_finite_num(v)]
            if bad_g:
                errors.append(f"non-finite grad_l2_norms: {bad_g}")
    else:
        for mk in ("iptm", "plddt"):
            if mk in out_sum:
                if not _is_finite_num(out_sum[mk]):
                    errors.append(f"non-finite val metric {mk}: {out_sum[mk]!r}")
            else:
                errors.append(f"missing val metric {mk}")
    return errors

def _tpu_summary_dict(model):
    if jax.default_backend().lower() != "tpu":
        return {}
    try:
        _accel_tpu = _backend_module("tpu")
        return _accel_tpu.tpu_runtime_summary(
            fast_kernels=getattr(model, "fast_kernels", True),
            attention_backend=getattr(model, "attention_backend", None),
        )
    except Exception:
        return {}

def _summarize_scalar_out(out, mode):
    summary = {}
    try:
        if mode == "grad":
            loss_val = float(jax.device_get(out[2]))
            summary["loss"] = round(loss_val, 6) if _math.isfinite(loss_val) else str(loss_val)
            summary["loss_finite"] = bool(_math.isfinite(loss_val))
            grads = out[1]
            if isinstance(grads, dict):
                g_norms = {}
                for k, v in grads.items():
                    arr = jax.device_get(v)
                    gn = float((arr.astype("float64") ** 2).sum() ** 0.5)
                    g_norms[k] = round(gn, 6) if _math.isfinite(gn) else str(gn)
                summary["grad_l2_norms"] = g_norms
        else:
            preds = out
            if isinstance(preds, dict) and preds:
                p0 = next(iter(preds.values()))
                mets = getattr(p0, "metrics", None)
                if mets is not None:
                    for mk in ("iptm", "ptm", "plddt"):
                        try:
                            if mk in mets:
                                mv = jax.device_get(mets[mk])
                                scalar = float(mv.mean()) if getattr(mv, "ndim", 0) > 0 else float(mv)
                                summary[mk] = round(scalar, 6) if _math.isfinite(scalar) else str(scalar)
                        except Exception:
                            pass
    except Exception as exc:
        summary["error"] = str(exc)
    return summary
"""

# Shared Metal/CUDA kernel execution & memory inspection snippet for child scripts.
# Older benchmark snapshots may lack accel.metal_execution_report.
_KERNEL_TELEMETRY_SNIPPET = r"""
def collect_jax_memory_stats():
    try:
        raw = jax.devices()[0].memory_stats() or {}
        out = {}
        for k in ("bytes_in_use", "peak_bytes_in_use", "bytes_reserved", "peak_bytes_reserved"):
            v = raw.get(k)
            if v is not None:
                out[k] = int(v)
        return out
    except Exception:
        return {}


def jax_peak_gib(mem_stats=None):
    ms = collect_jax_memory_stats() if mem_stats is None else mem_stats
    peak = ms.get("peak_bytes_in_use")
    return round(float(peak) / (1024.0 ** 3), 4) if peak is not None else None


def collect_child_metal_env():
    prefixes = ("METALJAX_", "MLX_", "TC2_METAL_", "BC2_METAL_")
    keys = ("BC2_FAST_KERNELS", "BINDCRAFT_METAL_RESERVE_GIB")
    return {
        k: str(v)
        for k, v in sorted(os.environ.items())
        if k in keys or k.startswith(prefixes)
    }


def inspect_kernel_execution(model, policy_attn):
    fk = bool(getattr(model, "fast_kernels", True))
    backend_name = str(jax.default_backend()).lower()
    if backend_name == "metal":
        try:
            from bindcraft.af import accel as _bc_accel
            if hasattr(_bc_accel, "metal_execution_report"):
                rep = _bc_accel.metal_execution_report(fast_kernels=fk, attention_backend=policy_attn)
                mk = rep.get("metal_kernels_active") or {}
                return (
                    str(rep.get("executed_attention_backend") or policy_attn),
                    str(rep.get("tri_mul_mode") or "stock"),
                    mk,
                    mk.get("dylib_sha256"),
                    mk.get("caps"),
                )
        except Exception:
            pass
        try:
            _accel_metal = _backend_module("metal")
            summary = _accel_metal.metal_runtime_summary(fast_kernels=fk)
            plugin = summary.get("plugin") or {}
            raw_flash = str(summary.get("flash_triangle_attention") or "portable")
            eff_fk = bool(summary.get("fast_kernels", False))
            if policy_attn == "stock":
                exec_attn = "stock"
                flash_mode = "stock"
                qkvg_active = False
            elif eff_fk and raw_flash.startswith("nax"):
                exec_attn = "metal_nax_flash"
                flash_mode = raw_flash
                qkvg_active = ("_qkvg" in raw_flash)
            elif eff_fk and "simdgroup" in raw_flash:
                exec_attn = "metal_simdgroup_flash"
                flash_mode = raw_flash
                qkvg_active = ("_qkvg" in raw_flash)
            elif policy_attn == "chunked":
                exec_attn = "metal_chunked"
                flash_mode = raw_flash if eff_fk else "stock"
                qkvg_active = False
            else:
                exec_attn = str(policy_attn)
                flash_mode = raw_flash if eff_fk else "stock"
                qkvg_active = False
            tri_mul_impl = str(summary.get("tri_mul_impl") or "stock")
            mk = {
                "flash": flash_mode,
                "qkvg": bool(qkvg_active),
                "pg4": bool(tri_mul_impl == "metal_pg4"),
                "tri_mul_impl": tri_mul_impl,
                "haiku_ln": bool(summary.get("haiku_layernorm_ffi", False)),
                "threefry": bool(summary.get("threefry_ffi", False)),
                "caps": plugin.get("caps"),
                "dylib_sha256": plugin.get("sha256"),
                "plugin_version": plugin.get("version"),
            }
            return exec_attn, tri_mul_impl, mk, plugin.get("sha256"), plugin.get("caps")
        except Exception:
            return str(policy_attn), "stock", None, None, None
    tri_mul_mode = "stock"
    if backend_name != "tpu":
        try:
            _accel_cuda = _backend_module("cuda")
            if _accel_cuda.is_cuda_backend():
                if hasattr(_accel_cuda, "active_tri_mul_mode"):
                    tri_mul_mode = _accel_cuda.active_tri_mul_mode(fk)
                else:
                    tri_mul_mode = "pg4" if fk else "stock"
        except Exception:
            pass
    return str(policy_attn), tri_mul_mode, None, None, None


def _cuda_summary_dict(model, policy_attn, padded_len=None):
    if str(jax.default_backend()).lower() in ("metal", "tpu"):
        return None
    try:
        _accel_cuda = _backend_module("cuda")
        if not _accel_cuda.is_cuda_backend():
            return None
        return _accel_cuda.cuda_runtime_summary(
            fast_kernels=bool(getattr(model, "fast_kernels", True)),
            attention_backend=policy_attn,
            n_res=int(padded_len) if padded_len is not None else None,
            use_remat=bool(getattr(model, "use_remat", True)),
            validation_mode=bool(getattr(model, "is_validation", False)),
        )
    except Exception:
        return None


def collect_metal_dispatch_telemetry(model, policy_attn):
    fk = bool(getattr(model, "fast_kernels", True))
    if str(jax.default_backend()).lower() != "metal":
        return {}
    try:
        from bindcraft.af import accel as _bc_accel
        if hasattr(_bc_accel, "metal_execution_report"):
            rep = _bc_accel.metal_execution_report(fast_kernels=fk, attention_backend=policy_attn)
            return {
                "metal_simdgroup_flash_available": rep.get("simdgroup_flash_available"),
                "metal_align_impl": rep.get("align_impl"),
                "metal_active_kernels": rep.get("active_kernels"),
                "metal_dispatch_policy": rep.get("dispatch_policy"),
            }
    except Exception:
        pass
    try:
        _accel_metal = _backend_module("metal")
        summary = _accel_metal.metal_runtime_summary(fast_kernels=fk)
        return {
            "metal_simdgroup_flash_available": summary.get("simdgroup_flash_available"),
            "metal_align_impl": summary.get("align_impl"),
            "metal_active_kernels": summary.get("active_kernels"),
            "metal_dispatch_policy": summary.get("dispatch_policy"),
        }
    except Exception:
        return {}
"""

# Isolated Tier 1 microbenchmark child script (compatible with b972681, v1.0.0, and v1.0.1+)
MICRO_CHILD_SCRIPT = _IMPORT_GUARD_PREAMBLE + r"""
import inspect, json, statistics, time
import jax
import jax.numpy as jnp
from bindcraft.af2 import AlphaFoldDesignModel, padded_prediction_length
from bindcraft.protein_preparation import initialize_design_trajectory
from bindcraft.settings import build_design_settings, read_settings
""" + _SYNC_TREE_SNIPPET + _EXECUTABLE_INSPECT_SNIPPET + _KERNEL_TELEMETRY_SNIPPET + r"""
cfg = json.loads(sys.argv[1])
_telemetry.validate_af2_params_dir(cfg["params_dir"], required_models=(cfg["model_name"],), min_file_bytes=1)
_block_weight_download()


mem_stats_before = _device_memory_stats()
settings_dict = {
    "target": cfg["target_preset"],
    "binder_lengths": [cfg["binder_len"], cfg["binder_len"]],
    "campaign_seed": 0,
    "autotune": False,
    "desperation": False,
}
tmp_json = os.path.join(cfg["scratch_dir"], "micro_settings.json")
with open(tmp_json, "w", encoding="utf-8") as fh:
    json.dump(settings_dict, fh)
resolved = read_settings(tmp_json)
design_settings = build_design_settings(resolved)
p_states, multi_chain_binders, losses = initialize_design_trajectory(
    design_settings, jax.random.PRNGKey(0)
)
real_len = sum(len(p) for p in next(iter(p_states.values())).values())

init_sig = inspect.signature(AlphaFoldDesignModel.__init__).parameters
model_kwargs = {
    "presets": (cfg["model_name"],),
    "data_dir": cfg["params_dir"],
    "num_recycle": int(cfg["num_recycle"]),
    "dropout": bool(cfg["dropout"]),
    "subbatch_size": cfg["subbatch_size"],
    "attention_backend": cfg.get("attention_backend") or "auto",
    "use_cueq": False,
    "use_remat": True,
    "multi_chain_binders": multi_chain_binders,
}
if "fast_kernels" in init_sig and cfg.get("fast_kernels") is not None:
    model_kwargs["fast_kernels"] = bool(cfg["fast_kernels"])
if "is_validation" in init_sig:
    model_kwargs["is_validation"] = (cfg["mode"] == "val")

model = AlphaFoldDesignModel(**model_kwargs)

# Fence ALL inputs, model parameters, and model RNG keys AFTER construction and BEFORE t0
sync_tree(p_states)
sync_tree(losses)
sync_tree(getattr(model, "model_parameters", {}))
if getattr(model, "key", None) is not None:
    sync_tree(model.key)

def run_once():
    if cfg["mode"] == "grad":
        out = model.sequence_gradients(p_states, losses, model=cfg["model_name"])
    else:
        out = model.predict(p_states, model=cfg["model_name"])
    # Materialize lazy predictions symmetrically in Tier 1 microbenchmarks so eager & lazy arms execute identical work
    sync_tree(out, materialize_lazy=True)
    return out

""" + _PROBE_EVENTS + r"""
# Cold call (compilation + first synchronized execution)
t0 = time.perf_counter()
out0 = run_once()
cold_total_s = time.perf_counter() - t0
if _event_log:
    record_sample("first_call", _sample_start)
output_summary = _summarize_scalar_out(out0, cfg["mode"])
del out0

# Warmup calls
for _ in range(int(cfg["warmup_reps"])):
    out_w = run_once()
    del out_w

# Timed synchronized calls
samples_ms = []
for _ in range(int(cfg["timed_reps"])):
    if _event_log:
        _sample_start = time.monotonic_ns()
    ts = time.perf_counter()
    out_t = run_once()
    samples_ms.append((time.perf_counter() - ts) * 1000.0)
    if _event_log:
        record_sample("warm_sample", _sample_start, len(samples_ms))
    del out_t

samples_sorted = sorted(samples_ms)
med_ms = statistics.median(samples_sorted)
iqr_ms = (
    statistics.quantiles(samples_sorted, n=4)[2] - statistics.quantiles(samples_sorted, n=4)[0]
    if len(samples_sorted) >= 4
    else (samples_sorted[-1] - samples_sorted[0])
)

bucket = getattr(model, "length_bucket_size", 32)
target_len = real_len - int(cfg["binder_len"])
try:
    from bindcraft.af2 import pad_design_chains
    _padded_st = pad_design_chains(p_states, bucket, getattr(model, "target_pad_length", 0))
    grad_padded_len = sum(len(p) for p in next(iter(_padded_st.values())).values())
except Exception:
    grad_padded_len = target_len + padded_prediction_length(int(cfg["binder_len"]), bucket)
val_padded_len = padded_prediction_length(real_len, bucket)

exec_subbatch = None
shape_sb = getattr(model, "shape_subbatch_size", None)
if isinstance(shape_sb, dict) and shape_sb:
    exec_subbatch = next(iter(shape_sb.values()))
elif cfg["mode"] == "val":
    last_sb = getattr(model, "last_subbatch_size", "auto")
    if last_sb != "auto":
        exec_subbatch = last_sb
    else:
        try:
            from bindcraft.af2 import resolve_subbatch_size
            sig_rs = inspect.signature(resolve_subbatch_size).parameters
            rk = {}
            if "fast_kernels" in sig_rs:
                rk["fast_kernels"] = getattr(model, "fast_kernels", True)
            if "attention_backend" in sig_rs:
                rk["attention_backend"] = getattr(model, "attention_backend", "auto")
            if "is_inference" in sig_rs:
                rk["is_inference"] = True
            exec_subbatch = resolve_subbatch_size(val_padded_len, model.subbatch_size, **rk)
        except Exception:
            exec_subbatch = model.subbatch_size

policy_attn = getattr(model, "last_attention_backend", getattr(model, "attention_backend", "unknown"))
requested_attn = getattr(model, "requested_attention_backend", None) or cfg.get("attention_backend") or "auto"
exec_attn_kernel, tri_mul_mode, metal_kernels_active, metal_plugin_sha256, metal_plugin_caps = inspect_kernel_execution(model, policy_attn)
metal_dispatch_meta = collect_metal_dispatch_telemetry(model, policy_attn)
mem_stats = collect_jax_memory_stats()

mem_stats_after = _device_memory_stats()
exec_info = _extract_execution_info(model, cfg["mode"])
mem_analysis = exec_info["memory_analysis"]
hlo_info = exec_info["hlo_routing"]
fallback_history = exec_info["fallback_history"]
native_routing = getattr(model, "last_tpu_routing", None)
backend_str = str(jax.default_backend()).lower()
exec_attn_out = (
    exec_attn_kernel
    if backend_str == "metal"
    else (exec_info["executed_attention_backend"] or exec_attn_kernel or "unknown")
)
exec_subbatch = exec_info["executed_subbatch_size"] if exec_info["executed_subbatch_size"] is not None else exec_subbatch
integrity_errors = _validate_probe_integrity(
    cfg["mode"],
    exec_info,
    output_summary,
    timings={"cold_total_s": cold_total_s, "warm_median_ms": med_ms},
    require_exec_record=bool(cfg.get("require_exec_record", True)),
)
prov = _child_provenance(cfg["params_dir"])
_cuda_sum = _cuda_summary_dict(model, policy_attn, grad_padded_len if cfg["mode"] == "grad" else val_padded_len)

out = {
    "ok": len(integrity_errors) == 0,
    "integrity_errors": integrity_errors,
    "execution_record_source": exec_info["source"],
    "execution_record": exec_info["execution_record"],
    "provenance": prov,
    "mode": cfg["mode"],
    "model_name": cfg["model_name"],
    "real_len": int(real_len),
    "padded_len": int(grad_padded_len if cfg["mode"] == "grad" else val_padded_len),
    "cold_total_s": round(cold_total_s, 4),
    "warm_median_ms": round(med_ms, 3),
    "warm_iqr_ms": round(iqr_ms, 3),
    # A first-call overhead estimate, never evidence of a cache miss.
    "net_compile_s": round(max(0.0, cold_total_s - med_ms / 1000.0), 4),
    "samples_ms": [round(x, 3) for x in samples_ms],
    "jax_peak_vram_gib": jax_peak_gib(mem_stats),
    "jax_memory_stats": mem_stats,
    "memory_analysis": mem_analysis,
    "hlo_routing": hlo_info,
    "fallback_history": fallback_history,
    "native_tpu_routing": native_routing if isinstance(native_routing, dict) else None,
    "tpu_runtime_summary": _tpu_summary_dict(model),
    "cuda_runtime_summary": _cuda_sum,
    "remat_policy": (_cuda_sum or {}).get("remat_policy"),
    "device_memory_stats_before": mem_stats_before,
    "device_memory_stats_after": mem_stats_after,
    "output_summary": output_summary,
    "requested_attention_backend": requested_attn,
    "policy_attention_backend": policy_attn,
    "executed_attention_backend": exec_attn_out,
    "executed_subbatch_size": exec_subbatch,
    "tri_mul_mode": tri_mul_mode,
    "metal_kernels_active": metal_kernels_active,
    "metal_plugin_sha256": metal_plugin_sha256,
    "metal_plugin_caps": metal_plugin_caps,
    "metal_env_overrides": collect_child_metal_env(),
    **metal_dispatch_meta,
    "fast_kernels": getattr(model, "fast_kernels", False),
    "backend": jax.default_backend(),
    "effective_env": _telemetry.snapshot_runtime_env(),
    "effective_allocator": os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR") or "default",
    "effective_jax_cache_dir": str(getattr(jax.config, "jax_compilation_cache_dir", "") or ""),
    "effective_min_compile_secs": getattr(jax.config, "jax_persistent_cache_min_compile_time_secs", None),
    "effective_min_entry_bytes": getattr(jax.config, "jax_persistent_cache_min_entry_size_bytes", None),
}
print("TC2_BENCH_JSON:" + json.dumps(out), flush=True)
"""

# Isolated Tier 3 Capacity Rung child script (forced unchunked subbatch_size=None)
CAPACITY_CHILD_SCRIPT = _IMPORT_GUARD_PREAMBLE + r"""
import inspect, json, statistics, time
import jax
from bindcraft.af2 import AlphaFoldDesignModel, padded_prediction_length
from bindcraft.protein_preparation import initialize_design_trajectory
from bindcraft.settings import build_design_settings, read_settings
""" + _SYNC_TREE_SNIPPET + _EXECUTABLE_INSPECT_SNIPPET + _KERNEL_TELEMETRY_SNIPPET + r"""
cfg = json.loads(sys.argv[1])
_telemetry.validate_af2_params_dir(cfg["params_dir"], required_models=(cfg["model_name"],), min_file_bytes=1)
_block_weight_download()


mem_stats_before = _device_memory_stats()
settings_dict = {
    "target": cfg["target_preset"],
    "binder_lengths": [cfg["binder_len"], cfg["binder_len"]],
    "campaign_seed": 0,
    "autotune": False,
    "desperation": False,
}
tmp_json = os.path.join(cfg["scratch_dir"], "cap_settings.json")
with open(tmp_json, "w", encoding="utf-8") as fh:
    json.dump(settings_dict, fh)
resolved = read_settings(tmp_json)
design_settings = build_design_settings(resolved)
p_states, multi_chain_binders, losses = initialize_design_trajectory(
    design_settings, jax.random.PRNGKey(0)
)
real_len = sum(len(p) for p in next(iter(p_states.values())).values())

init_sig = inspect.signature(AlphaFoldDesignModel.__init__).parameters
model_kwargs = {
    "presets": (cfg["model_name"],),
    "data_dir": cfg["params_dir"],
    "num_recycle": int(cfg["num_recycle"]),
    "dropout": bool(cfg["dropout"]),
    "subbatch_size": cfg.get("subbatch_size", None),  # None = forced unchunked probe; "auto" = normal admission
    "attention_backend": cfg.get("attention_backend") or "auto",
    "use_cueq": False,
    "use_remat": True,
    "multi_chain_binders": multi_chain_binders,
}
if "fast_kernels" in init_sig and cfg.get("fast_kernels") is not None:
    model_kwargs["fast_kernels"] = bool(cfg["fast_kernels"])

model = AlphaFoldDesignModel(**model_kwargs)

bucket = getattr(model, "length_bucket_size", 32)
target_len = real_len - int(cfg["binder_len"])
try:
    from bindcraft.af2 import pad_design_chains
    _padded_st = pad_design_chains(p_states, bucket, getattr(model, "target_pad_length", 0))
    grad_padded_len = sum(len(p) for p in next(iter(_padded_st.values())).values())
except Exception:
    grad_padded_len = target_len + padded_prediction_length(int(cfg["binder_len"]), bucket)

# Fence ALL inputs, weights, and RNG keys before timing
sync_tree(p_states)
sync_tree(losses)
sync_tree(getattr(model, "model_parameters", {}))
if getattr(model, "key", None) is not None:
    sync_tree(model.key)

# Report what default subbatch_size='auto' policy would select at grad_padded_len
# (computed independently of this model's forced subbatch_size=None!)
auto_unchunked_eligible = None
try:
    sb_ladder = getattr(model, "subbatch_ladder", None)
    sig_l = inspect.signature(sb_ladder).parameters if callable(sb_ladder) else {}
    if callable(sb_ladder) and len(sig_l) == 0:
        # Upstream b972681: subbatch_ladder() always starts at None for subbatch_size='auto'
        auto_unchunked_eligible = True
    else:
        from bindcraft.af2 import resolve_subbatch_size
        sig_rs = inspect.signature(resolve_subbatch_size).parameters
        rk = {}
        if "fast_kernels" in sig_rs:
            rk["fast_kernels"] = getattr(model, "fast_kernels", True)
        if "attention_backend" in sig_rs:
            rk["attention_backend"] = getattr(model, "attention_backend", "auto")
        auto_unchunked_eligible = (resolve_subbatch_size(grad_padded_len, "auto", **rk) is None)
except Exception:
    pass

""" + _PROBE_EVENTS + r"""
t0 = time.perf_counter()
out0 = model.sequence_gradients(p_states, losses, model=cfg["model_name"])
sync_tree(out0)
cold_total_s = time.perf_counter() - t0
if _event_log:
    record_sample("first_call", _sample_start)
output_summary = _summarize_scalar_out(out0, "grad")
del out0  # Release before warm steps so prior outputs never inflate memory frontier

warm_ms = []
for _ in range(2):
    if _event_log:
        _sample_start = time.monotonic_ns()
    ts = time.perf_counter()
    out_w = model.sequence_gradients(p_states, losses, model=cfg["model_name"])
    sync_tree(out_w)
    warm_ms.append((time.perf_counter() - ts) * 1000.0)
    if _event_log:
        record_sample("warm_sample", _sample_start, len(warm_ms))
    del out_w

policy_attn = getattr(model, "last_attention_backend", getattr(model, "attention_backend", "unknown"))
requested_attn = getattr(model, "requested_attention_backend", None) or cfg.get("attention_backend") or "auto"
exec_attn_kernel, tri_mul_mode, metal_kernels_active, metal_plugin_sha256, metal_plugin_caps = inspect_kernel_execution(model, policy_attn)
metal_dispatch_meta = collect_metal_dispatch_telemetry(model, policy_attn)
mem_stats = collect_jax_memory_stats()
mem_stats_after = _device_memory_stats()
exec_info = _extract_execution_info(model, "grad")
backend_str = str(jax.default_backend()).lower()
is_metal_backend = (backend_str == "metal")
is_tpu_backend = (backend_str == "tpu")
exec_attn_rec = exec_info["executed_attention_backend"]
exec_attn = exec_attn_kernel if is_metal_backend else (exec_attn_rec or exec_attn_kernel or "unknown")
shape_sb = getattr(model, "shape_subbatch_size", None)
exec_sb_shape = next(iter(shape_sb.values())) if (isinstance(shape_sb, dict) and shape_sb) else None
exec_sb = exec_info["executed_subbatch_size"] if exec_info["executed_subbatch_size"] is not None else exec_sb_shape
mem_analysis = exec_info["memory_analysis"]
hlo_info = exec_info["hlo_routing"]
fallback_history = exec_info["fallback_history"]
native_routing = getattr(model, "last_tpu_routing", None)
warm_grad_med_ms = statistics.median(warm_ms)
integrity_errors = _validate_probe_integrity(
    "grad",
    exec_info,
    output_summary,
    timings={"cold_total_s": cold_total_s, "warm_grad_ms": warm_grad_med_ms},
    require_exec_record=bool(cfg.get("require_exec_record", True)),
)
fallback_occurred = bool(fallback_history and any(
    isinstance(ev, dict) and ev.get("event") in ("fallback_to_chunked", "runtime_oom_fallback_to_chunked")
    for ev in fallback_history
)) or (not is_metal_backend and exec_attn == "chunked" and cfg.get("attention_backend") != "chunked")

tpu_summary = _tpu_summary_dict(model) if is_tpu_backend else {}
exec_rec = exec_info.get("execution_record") or {}
exec_tri_override = exec_rec.get("tri_attn_override")
exec_dispatch_modes = set()
for _ev in fallback_history:
    if isinstance(_ev, dict) and _ev.get("event") == "selected":
        for _dm in (_ev.get("dispatch_modes") or ()):
            exec_dispatch_modes.add(str(_dm))
_small_thresh = tpu_summary.get("tri_attn_small_threshold")
if _small_thresh is None and isinstance(native_routing, dict):
    _small_thresh = native_routing.get("small_threshold")
_native_mode = (native_routing.get("mode") if isinstance(native_routing, dict) else None)
tpu_bchunk_expected = bool(
    is_tpu_backend
    and exec_attn == "pallas"
    and (
        exec_tri_override == "bchunk"
        or _native_mode == "bchunk"
        or ("bchunk" in exec_dispatch_modes and not (exec_dispatch_modes - {"bchunk"}))
        or (isinstance(_small_thresh, (int, float)) and _small_thresh > 0 and grad_padded_len < _small_thresh)
    )
)
tpu_bchunk_verified = (bool(hlo_info.get("has_bchunk")) if hlo_info.get("hlo_available") else None) if is_tpu_backend else None
tpu_mosaic_expected = bool(
    is_tpu_backend
    and tpu_summary.get("flash_triangle_attention") == "pallas_tpu_tri_attn"
    and not tpu_bchunk_expected
)
# NEVER mistake generic Mosaic calls (like pallas_ln) for triangle attention calls!
tpu_tri_attn_present = bool(hlo_info.get("has_tc2_tri_attn_call"))
tpu_mosaic_verified = (tpu_tri_attn_present if hlo_info.get("hlo_available") else None) if is_tpu_backend else None
prov = _child_provenance(cfg["params_dir"])

# On Metal, attention_backend='auto' natively selects the 'chunked' policy token / FlashAttention kernel while subbatch_size remains None;
# only subbatch_size != None (any backend), explicit fallback, or non-Metal chunked attention counts as chunked_fallback!
used_chunked = (exec_sb is not None) or (
    not is_metal_backend
    and ((exec_attn == "chunked") if exec_attn_rec else (policy_attn == "chunked"))
)
if integrity_errors:
    status = "integrity_failed"
elif used_chunked:
    status = "chunked_fallback"
elif tpu_mosaic_expected and tpu_mosaic_verified is False:
    if tpu_bchunk_verified is True and exec_attn == "pallas":
        # Small-shape bchunk routed legitimately through the native Pallas path.
        status = "ok"
    else:
        status = "no_mosaic_in_hlo"
elif tpu_bchunk_expected and tpu_bchunk_verified is False:
    status = "no_bchunk_in_hlo"
else:
    status = "ok"

out = {
    "status": status,
    "ok": (status == "ok") and (len(integrity_errors) == 0),
    "integrity_errors": integrity_errors,
    "execution_record_source": exec_info["source"],
    "execution_record": exec_info["execution_record"],
    "provenance": prov,
    "total_len": int(cfg["total_len"]),
    "real_len": int(real_len),
    "grad_padded_len": int(grad_padded_len),
    "cold_total_s": round(cold_total_s, 4),
    "warm_grad_ms": round(statistics.median(warm_ms), 3),
    "warm_samples_ms": [round(x, 3) for x in warm_ms],
    "jax_peak_vram_gib": jax_peak_gib(mem_stats),
    "jax_memory_stats": mem_stats,
    "memory_analysis": mem_analysis,
    "hlo_routing": hlo_info,
    "fallback_history": fallback_history,
    "fallback_occurred": fallback_occurred,
    "tpu_routing": {
        "is_tpu": is_tpu_backend,
        "requested_attention_backend": cfg.get("attention_backend") or "auto",
        "executed_attention_backend": exec_attn,
        "executed_subbatch_size": exec_sb,
        "fallback_occurred": fallback_occurred,
        "tpu_mosaic_expected": tpu_mosaic_expected,
        "tpu_mosaic_verified": tpu_mosaic_verified,
        "tpu_bchunk_expected": tpu_bchunk_expected,
        "tpu_bchunk_verified": tpu_bchunk_verified,
        "has_tc2_tri_attn_call": bool(hlo_info.get("has_tc2_tri_attn_call")),
        "tc2_tri_attn_count": int(hlo_info.get("tc2_tri_attn_count", 0) or 0),
        "other_mosaic_count": int(hlo_info.get("other_mosaic_count", 0) or 0),
        "has_bchunk": bool(hlo_info.get("has_bchunk")),
        "has_query_chunk": bool(hlo_info.get("has_query_chunk")),
        "has_mosaic_custom_call": bool(hlo_info.get("has_mosaic_custom_call")),
        "tpu_custom_call_count": int(hlo_info.get("tpu_custom_call_count", 0) or 0),
        "hlo_has_tpu_custom_call": bool(hlo_info.get("hlo_has_tpu_custom_call") or (hlo_info.get("tpu_custom_call_count", 0) or 0) > 0),
        "hlo_has_mosaic": bool(hlo_info.get("hlo_has_mosaic") or hlo_info.get("has_mosaic_custom_call")),
        "hlo_custom_call_targets": hlo_info.get("hlo_custom_call_targets", []),
        "mosaic_call_names": hlo_info.get("mosaic_call_names", []),
        "native_tpu_routing": native_routing if isinstance(native_routing, dict) else None,
        "tpu_runtime_summary": tpu_summary,
    },
    "device_memory_stats_before": mem_stats_before,
    "device_memory_stats_after": mem_stats_after,
    "output_summary": output_summary,
    "requested_attention_backend": requested_attn,
    "policy_attention_backend": policy_attn,
    "executed_attention_backend": exec_attn,
    "executed_subbatch_size": exec_sb,
    "tri_mul_mode": tri_mul_mode,
    "metal_kernels_active": metal_kernels_active,
    "metal_plugin_sha256": metal_plugin_sha256,
    "metal_plugin_caps": metal_plugin_caps,
    "metal_env_overrides": collect_child_metal_env(),
    **metal_dispatch_meta,
    "auto_unchunked_eligible": auto_unchunked_eligible,
    "fast_kernels": getattr(model, "fast_kernels", False),
    "backend": jax.default_backend(),
    "effective_env": _telemetry.snapshot_runtime_env(),
    "effective_allocator": os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR") or "default",
}
print("TC2_BENCH_JSON:" + json.dumps(out), flush=True)
"""

# Real-CUDA qualification check script (explicit exceptions, immune to PYTHONOPTIMIZE)
CUDA_QUALIFY_CHILD_SCRIPT = _IMPORT_GUARD_PREAMBLE + r"""
import json, tempfile, threading
from types import SimpleNamespace
import numpy as np
import jax
import jax.numpy as jnp
from jax.experimental.compilation_cache import compilation_cache as cc
from bindcraft import af2, cli
_accel_cuda = _backend_module("cuda")
from bindcraft.af import accel
from bindcraft.filters import all_atom_clashes_metric, binder_target_contact_masks
from bindcraft.protein import ATOM_INDEX, Protein, StructurePrediction
from bindcraft.campaign import _CampaignBackgroundCompiler

def check(cond, msg):
    if not cond:
        raise RuntimeError(msg)

results = {"backend": jax.default_backend(), "is_cuda": _accel_cuda.is_cuda_backend()}
check(results["is_cuda"], f"Expected CUDA backend, got {results['backend']}")

# 1. Exact dense vs cKDTree boundary parity on real CUDA (4.0 A FP16 + 63/64/65 boundary batches)
a1 = np.zeros((1, len(ATOM_INDEX), 3), dtype=np.float16)
m1 = np.zeros((1, len(ATOM_INDEX)), dtype=bool); m1[0, 0] = True
a2 = np.zeros((1, len(ATOM_INDEX), 3), dtype=np.float16)
a2[0, 0] = np.array([1.26953125, 0.386474609375, 3.7734375], dtype=np.float16)
m2 = np.zeros((1, len(ATOM_INDEX)), dtype=bool); m2[0, 0] = True
p1 = Protein(jnp.zeros((1, 20), dtype=jnp.float16), jnp.asarray(a1), jnp.asarray(m1), jnp.zeros((1,), dtype=jnp.uint8), jnp.arange(1, dtype=jnp.int32))
p2 = Protein(jnp.zeros((1, 20), dtype=jnp.float16), jnp.asarray(a2), jnp.asarray(m2), jnp.zeros((1,), dtype=jnp.uint8), jnp.arange(1, dtype=jnp.int32))
comp = {"binder": p1, "target_complex": p2}
preds = {"complex": StructurePrediction(protein_complex=comp, metrics={})}
with accel.fast_kernels_context(False):
    c_b = all_atom_clashes_metric({"complex": comp}, preds, cutoff=4.0)
    cm_b = binder_target_contact_masks(p1, p2, cutoff=4.0)
with accel.fast_kernels_context(True):
    c_f = all_atom_clashes_metric({"complex": comp}, preds, cutoff=4.0)
    cm_f = binder_target_contact_masks(p1, p2, cutoff=4.0)
check(c_f == c_b, f"4.0A clash mismatch on CUDA: fast={c_f} vs base={c_b}")
check(bool(cm_f[0][0]) == bool(cm_b[0][0]), "4.0A contact mismatch on CUDA")

for n_pts in (63, 64, 65):
    ca = np.zeros((n_pts, len(ATOM_INDEX), 3), dtype=np.float32)
    ma = np.zeros((n_pts, len(ATOM_INDEX)), dtype=bool); ma[:, 0] = True
    cb = np.zeros((1, len(ATOM_INDEX), 3), dtype=np.float32)
    mb = np.zeros((1, len(ATOM_INDEX)), dtype=bool); mb[0, 0] = True
    ca[:, 0, 0] = np.linspace(3.9995, 4.0005, n_pts, dtype=np.float32)
    pa = Protein(jnp.zeros((n_pts, 20), dtype=jnp.float16), jnp.asarray(ca), jnp.asarray(ma), jnp.zeros((n_pts,), dtype=jnp.uint8), jnp.arange(n_pts, dtype=jnp.int32))
    pb = Protein(jnp.zeros((1, 20), dtype=jnp.float16), jnp.asarray(cb), jnp.asarray(mb), jnp.zeros((1,), dtype=jnp.uint8), jnp.arange(1, dtype=jnp.int32))
    with accel.fast_kernels_context(False):
        mb_a, mb_b = binder_target_contact_masks(pa, pb, cutoff=4.0)
    with accel.fast_kernels_context(True):
        mf_a, mf_b = binder_target_contact_masks(pa, pb, cutoff=4.0)
    check(np.array_equal(np.asarray(mf_a), np.asarray(mb_a)), f"CUDA boundary mismatch n={n_pts}")
    check(np.array_equal(np.asarray(mf_b), np.asarray(mb_b)), f"CUDA target boundary mismatch n={n_pts}")
results["kdtree_cuda_boundary_parity"] = True

# 2. Thread-local Threefry + _CampaignBackgroundCompiler propagation on real CUDA
check(bool(jax.config.jax_threefry_gpu_kernel_lowering) is False, "Initial Threefry should be False")
bg = _CampaignBackgroundCompiler()
seen = []
ev = threading.Event()
try:
    with accel.fast_kernels_context(True):
        check(bool(jax.config.jax_threefry_gpu_kernel_lowering) is True, "Threefry not True inside context")
        def _t():
            seen.append(bool(jax.config.jax_threefry_gpu_kernel_lowering))
            ev.set()
            return True
        bg.submit_once(("qual_tf",), _t)
    check(ev.wait(timeout=10.0), "bg task timed out")
    check(seen == [True], f"bg Threefry saw {seen}")
    check(bool(jax.config.jax_threefry_gpu_kernel_lowering) is False, "Threefry leaked after exit")
finally:
    bg.close(wait=True)
results["threefry_thread_local_and_bg"] = True

# 3. Direct-API AlphaFoldDesignModel._predict_complex actually enters fast_kernels_context
seen_direct = []
orig_run = af2.af_model.RunModel
orig_params = af2.af_data.get_model_haiku_params
try:
    def _fake_runner(config, **kw):
        def _apply(params, key, inputs):
            seen_direct.append((accel.fast_kernels_enabled(), bool(jax.config.jax_threefry_gpu_kernel_lowering)))
            L = inputs["aatype"].shape[0]
            return {"structure_module": {"final_atom_positions": jnp.zeros((L, 37, 3)), "final_atom_mask": jnp.ones((L, 37))}}
        return SimpleNamespace(config=config, apply=_apply)
    af2.af_model.RunModel = _fake_runner
    af2.af_data.get_model_haiku_params = lambda **kw: {}
    dm = af2.AlphaFoldDesignModel("model_1_ptm", data_dir="qual", num_recycle=0, dropout=False, length_bucket_size=4, attention_backend="chunked", subbatch_size=None, fast_kernels=True)
    dm.predict({"complex": {"binder": Protein.empty(4, jax.random.PRNGKey(0))}}, model="model_1_ptm")
finally:
    af2.af_model.RunModel = orig_run
    af2.af_data.get_model_haiku_params = orig_params
check(seen_direct and seen_direct[0] == (True, True), f"Direct API trace missed Threefry context: {seen_direct}")
results["direct_api_threefry_context"] = True

# 4. Live LRUCache A -> compile -> A (0 resets) and A -> B (1 reset)
resets = []
orig_reset = cc.reset_cache
orig_dir = getattr(jax.config, "jax_compilation_cache_dir", None)
cc.reset_cache = lambda: (resets.append(1), orig_reset())[1]
with tempfile.TemporaryDirectory() as td:
    dir_a = os.path.join(td, "cache_a")
    dir_b = os.path.join(td, "cache_b")
    os.makedirs(dir_a); os.makedirs(dir_b)
    try:
        cli._apply_jax_compile_cache(dir_a, set_thresholds=False)
        r_a = len(resets)
        _ = jax.jit(lambda x: x + 1.0)(jnp.ones((4,), dtype=jnp.float32)).block_until_ready()
        cli._apply_jax_compile_cache(dir_a, set_thresholds=False)
        check(len(resets) == r_a, f"Live LRUCache reset unexpectedly on A->A: {len(resets)} vs {r_a}")
        cli._apply_jax_compile_cache(dir_b, set_thresholds=False)
        check(len(resets) == r_a + 1, f"Live LRUCache failed to reset on A->B: {len(resets)} vs {r_a + 1}")
    finally:
        cc.reset_cache = orig_reset
        orig_reset()
        jax.config.update("jax_compilation_cache_dir", orig_dir)
results["cli_live_cache_idempotent_and_switch"] = True

# 5. cuEq attention available + AriaxFormers/cuda_fallback TriMul default
check(_accel_cuda.cueq_tri_attn_available() is True, "cueq_tri_attn_available() returned False")
results["cueq_tri_attn_available"] = True
results["tri_mul_mode_default"] = _accel_cuda.active_tri_mul_mode(True)
check(
    results["tri_mul_mode_default"] in {"stock", "stock+val_cueq", "cueq"},
    f"Unexpected default TriMul: {results['tri_mul_mode_default']}",
)
results["effective_allocator"] = os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR") or "default"
results["ok"] = True
print("TC2_BENCH_JSON:" + json.dumps(results), flush=True)
"""


def _extract_json_marker(stdout: str, marker: str = "TC2_BENCH_JSON:") -> dict[str, Any] | None:
    for line in reversed(stdout.splitlines()):
        idx = line.find(marker)
        if idx >= 0:
            try:
                return json.loads(line[idx + len(marker):].strip())
            except Exception:
                pass
    return None


def _run_monitored_subprocess(
    *,
    cmd: list[str],
    cwd: str,
    env: dict[str, str],
    timeout_s: float,
    gpu_index: int = 0,
    stream_prefix: str | None = None,
    line_callback=None,
    event_stage: str | None = None,
) -> dict[str, Any]:
    """Run a child subprocess in its own process group with a continuous reader thread & GPU monitor.

    Avoids `select()` + buffered `readline()` timestamp distortion, kills the entire process group
    on timeout, and collects `mon.summary()` strictly AFTER the monitor thread has joined.
    """
    lines: list[str] = []
    timed_out = False

    log = None
    settings = _EVENT_SETTINGS.get()
    if settings and event_stage:
        from benchmarks import events
        from uuid import uuid4

        path, detailed, host, arm, sha = settings
        identity = dict(run_id=uuid4().hex, stage=event_stage, arm=arm, host=host, build_id=sha,
                        signature=events.digest(event_stage),
                        cache_lineage=events.digest(env.get("JAX_COMPILATION_CACHE_DIR", "")),
                        requested_plan="full" if event_stage.startswith("capacity/") else "auto")
        log = events.EventLog(path, **identity)
        log.emit("scheduled", detailed=detailed, reason="awaiting_child")
        # Load only this dependency-free observer by path. Never add this
        # checkout to a historical arm's import path.
        preamble = (
            f"import runpy\n_event_module = runpy.run_path({events.__file__!r})\n"
            f"_event_log = _event_module['EventLog']({str(path)!r}, **{identity!r})\n"
            f"_detailed = {detailed!r}\n"
        )
        cmd = [*cmd[:2], preamble + cmd[2], *cmd[3:]]

    with GpuTelemetryMonitor(gpu_index=gpu_index, interval_s=0.05) as mon:
        if log:
            started = time.monotonic_ns()
        t0 = time.monotonic()
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        mon.set_root_pid(proc.pid)
        assert proc.stdout is not None

        retries = 0

        def _drain() -> None:
            nonlocal retries
            for line in iter(proc.stdout.readline, ""):
                ts_rel = time.monotonic() - t0
                lines.append(line)
                if log and "retrying with narrower subbatch size" in line:
                    match = re.search(
                        r"(\d+) padded residues ran out of memory (?:executing|predicting) at subbatch size "
                        r"(None|\d+); retrying with narrower subbatch size (\d+)", line,
                    )
                    if match:
                        retries += 1
                        size, failed, next_plan = match.groups()
                        log.emit("execution_retry", pid=proc.pid, attempt=retries, padded_size=int(size),
                                 failed_plan="full" if failed == "None" else failed, next_plan=next_plan,
                                 source="stdout", outcome="execution_failed", reason="out_of_memory")
                if line_callback is not None:
                    line_callback(ts_rel, line)
                if stream_prefix and (
                    "=== trajectory" in line.lower()
                    or "batched design" in line.lower()
                    or "batched slot done" in line.lower()
                    or "binder optimization" in line.lower()
                    or "campaign done:" in line.lower()
                    or "warmup" in line.lower()
                    or "RESOURCE_EXHAUSTED" in line
                    or "Error" in line
                ):
                    print(f"[{stream_prefix}] {line.rstrip()[:180]}", flush=True)

        reader = threading.Thread(target=_drain, daemon=True, name="tc2_stdout_drain")
        reader.start()
        try:
            rc = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            rc = proc.wait(timeout=30)
        reader.join(timeout=10.0)
        wall_s = time.monotonic() - t0
        if log:
            ended = time.monotonic_ns()

    # Strictly post-join telemetry summary
    telem = mon.summary()
    if log:
        probe = _extract_json_marker("".join(lines)) or {}
        peak = probe.get("jax_peak_vram_gib")
        log.emit("board_memory", pid=proc.pid, **mon.board_event())
        ok = rc == 0 and not timed_out
        log.emit("process", start_ns=started, end_ns=ended, pid=proc.pid, source="child_exit",
                 raw_size=probe.get("real_len"), padded_size=probe.get("padded_len", probe.get("grad_padded_len")),
                 allocator_peak_bytes=round(peak * 1024**3) if peak is not None else None,
                 returncode=rc, outcome=("recovered" if retries else "success") if ok else "execution_failed",
                 reason="timeout" if timed_out else ("nonzero_exit" if rc else
                         ("allocator_unavailable" if peak is None else None)))
    return {
        "returncode": rc,
        "timed_out": timed_out,
        "wall_s": round(wall_s, 4),
        "stdout": "".join(lines),
        "gpu_telemetry": telem,
    }


def _arm_supports_fast_kernels(repo_dir: str) -> bool:
    settings_py = Path(repo_dir) / "bindcraft" / "settings.py"
    return settings_py.is_file() and "'fast_kernels'" in settings_py.read_text(encoding="utf-8", errors="ignore")


def _arm_supports_warmup(repo_dir: str) -> bool:
    cli_py = Path(repo_dir) / "bindcraft" / "cli.py"
    return cli_py.is_file() and "'warmup'" in cli_py.read_text(encoding="utf-8", errors="ignore")


def _arm_has_exec_records(repo_dir: str) -> bool:
    af2_py = Path(repo_dir) / "bindcraft" / "af2.py"
    return af2_py.is_file() and "last_executed_grad_record" in af2_py.read_text(encoding="utf-8", errors="ignore")


def _git_rev_parse(repo_dir: str, ref: str) -> str:
    return subprocess.check_output(
        ["git", "-C", repo_dir, "rev-parse", f"{ref}^{{commit}}"],
        text=True,
    ).strip()


def _git_is_dirty(repo_dir: str) -> bool:
    out = subprocess.check_output(
        ["git", "-C", repo_dir, "status", "--porcelain", "--untracked-files=no"],
        text=True,
    ).strip()
    return bool(out)


def _resolve_stage_tables(proj_path: Path) -> tuple[Path, Path]:
    """Resolve BindCraft2 trajectory and refolded CSV paths matching `campaign_output.stage_table`.

    Current layout: `1_Trajectories/!_Trajectories.csv` and `2_Refolded/!_Refolded.csv`.
    Legacy fallback (only when no stage folder exists): `trajectories.csv` and `candidates.csv` at root.
    """
    has_stage_dirs = any((proj_path / d).is_dir() for d in ("1_Trajectories", "2_Refolded", "3_Ranked"))
    if has_stage_dirs or not ((proj_path / "trajectories.csv").is_file() or (proj_path / "candidates.csv").is_file()):
        return (
            proj_path / "1_Trajectories" / "!_Trajectories.csv",
            proj_path / "2_Refolded" / "!_Refolded.csv",
        )
    return proj_path / "trajectories.csv", proj_path / "candidates.csv"


def _parse_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return [dict(r) for r in csv.DictReader(fh)]


def _parse_timing_field(timing_str: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m in re.finditer(r"([a-zA-Z_]+)=([^\s,;]+)", timing_str or ""):
        k, v = m.group(1), m.group(2)
        try:
            out[k] = float(v)
        except ValueError:
            out[k] = v
    return out


def _read_losses_stage_counts(proj_path: Path, design_name: str) -> tuple[int, dict[str, int], bool]:
    """Read `1_Trajectories/<design>/losses.csv` (or `.zip` archive) and verify exact per-phase 1..N round sequences."""
    rows: list[dict[str, str]] = []
    traj_dir = proj_path / "1_Trajectories" / design_name
    zip_path = proj_path / "1_Trajectories" / f"{design_name}.zip"
    if traj_dir.is_dir():
        for cand in (traj_dir / f"{design_name}_losses.csv", traj_dir / "losses.csv"):
            if cand.is_file():
                rows = _parse_csv_rows(cand)
                break
    elif zip_path.is_file():
        with zipfile.ZipFile(zip_path) as zf:
            member = next((e for e in zf.namelist() if os.path.basename(e).endswith("losses.csv")), None)
            if member is not None:
                with zf.open(member) as fh:
                    rows = list(csv.DictReader(io.TextIOWrapper(fh, newline="", encoding="utf-8")))
    phase_rounds: dict[str, list[int]] = {}
    parse_ok = True
    for r in rows:
        p = (r.get("phase") or r.get("stage") or "").strip()
        rd_raw = (r.get("round") or "").strip()
        if not p or not rd_raw:
            parse_ok = False
            continue
        try:
            if not re.fullmatch(r"\d+", rd_raw):
                raise ValueError(rd_raw)
            rd = int(rd_raw)
        except ValueError:
            parse_ok = False
            continue
        phase_rounds.setdefault(p, []).append(rd)
    phase_counts = {p: len(rds) for p, rds in phase_rounds.items()}
    rounds_valid = (
        parse_ok
        and len(rows) == EXPECTED_DEFAULT_TOTAL_ROUNDS
        and set(phase_rounds.keys()) == set(EXPECTED_DEFAULT_STAGE_ROUNDS.keys())
        and all(phase_rounds[p] == list(range(1, expected_n + 1)) for p, expected_n in EXPECTED_DEFAULT_STAGE_ROUNDS.items())
    )
    return len(rows), phase_counts, rounds_valid


def _preserve_failed_diagnostics(
    *,
    ledger_dir: str | Path,
    arm_label: str,
    case_tag: str,
    proj_path: Path,
    stdout: str,
    errors: list[str],
) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{arm_label}_{case_tag}_{stamp}")
    dst = Path(ledger_dir) / "failed_diagnostics" / safe
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "stdout.log").write_text(stdout, encoding="utf-8")
    (dst / "errors.json").write_text(json.dumps(errors, indent=2) + "\n", encoding="utf-8")
    for rel in (
        "campaign_metadata.json",
        "1_Trajectories/!_Trajectories.csv",
        "2_Refolded/!_Refolded.csv",
        "3_Ranked/!_Ranked.csv",
    ):
        src = proj_path / rel
        if src.is_file():
            out_f = dst / rel
            out_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, out_f)
    return str(dst)


def _normalize_metric_value(raw: str | None) -> str | float | None:
    s = (raw or "").strip()
    if not s:
        return None
    try:
        v = float(s)
    except ValueError:
        return s
    if math.isnan(v):
        return "nan"
    if math.isinf(v):
        return "+inf" if v > 0 else "-inf"
    return float(f"{0.0 if v == 0.0 else v:.6f}")


def _refold_candidate_index(design_name: str, fallback_idx: int) -> int:
    m = re.search(r"_(?:candidate|seq)(\d+)$", (design_name or "").strip())
    return int(m.group(1)) if m else fallback_idx


def _trajectory_output_hash(
    row: dict[str, str],
    refold_rows_for_design: list[dict[str, str]],
    *,
    trajectory_index: int | None = None,
) -> str:
    """Compute a rename-invariant schema_v=2 16-hex SHA256 fingerprint of trajectory + refolded outputs.

    Keyed by stable trajectory/candidate indices, sequence string, and normalized finite/missing/nonfinite
    metrics so renaming a design folder or design prefix never alters `output_hash`.
    """
    seq = (row.get("Binder_Sequence") or "").strip()
    terminated = (row.get("terminated") or "").strip()
    if not seq and not terminated and not refold_rows_for_design:
        return ""
    tid = trajectory_index
    if tid is None and (row.get("trajectory") or "").strip():
        try:
            tid = int(float(row["trajectory"]))
        except ValueError:
            tid = None
    payload: dict[str, Any] = {
        "schema_v": 2,
        "trajectory_index": tid,
        "binder_sequence": seq,
        "terminated": terminated,
        "metrics": {
            key: _normalize_metric_value(row.get(key))
            for key in ("i_pTM", "pLDDT", "i_pAE", "pTM", "Interface_Residues", "Unbound_Binder_pLDDT", "Binder_RMSD")
        },
    }
    if refold_rows_for_design:
        norm_refs = []
        for pos, rr in enumerate(refold_rows_for_design):
            cidx = _refold_candidate_index(rr.get("design") or "", pos + 1)
            norm_refs.append({
                "candidate_index": cidx,
                "binder_sequence": (rr.get("Binder_Sequence") or "").strip(),
                "outcome": (rr.get("outcome") or "").strip(),
                "metrics": {
                    k: _normalize_metric_value(rr.get(k))
                    for k in ("i_pTM", "pLDDT", "i_pAE")
                },
            })
        norm_refs.sort(
            key=lambda r: (
                r["candidate_index"],
                r["binder_sequence"],
                r["outcome"],
                json.dumps(r["metrics"], sort_keys=True, separators=(",", ":")),
            )
        )
        payload["refolded"] = norm_refs
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


def _parse_batched_stdout_markers(
    ts_rel: float,
    line: str,
    batch_events: list[dict[str, Any]],
    traj_done_ts: dict[int, float],
) -> bool:
    """Parse batched-design monotonic stdout markers emitted by ``campaign.py``."""
    m_start = re.search(
        r"batched design start:\s*T=(\d+)\s+active=(\d+)\s+trajectories=([0-9,]+)",
        line,
        re.IGNORECASE,
    )
    if m_start:
        batch_events.append({
            "batch_size": int(m_start.group(1)),
            "active": int(m_start.group(2)),
            "trajectories": [int(x) for x in m_start.group(3).split(",") if x],
            "start_ts": round(ts_rel, 4),
            "end_ts": None,
            "wall_s": None,
        })
        return True
    m_end = re.search(
        r"batched design:\s*T=(\d+)\s+active=(\d+)\s+wall=([0-9.]+)s(?:.*?\btrajectories=([0-9,]+))?",
        line,
        re.IGNORECASE,
    )
    if m_end:
        t_size = int(m_end.group(1))
        active = int(m_end.group(2))
        wall_s = float(m_end.group(3))
        traj_ids = [int(x) for x in m_end.group(4).split(",") if x] if m_end.group(4) else None
        matched = next(
            (ev for ev in reversed(batch_events) if ev.get("end_ts") is None and ev.get("batch_size") == t_size and ev.get("active") == active),
            None,
        )
        if matched is not None:
            matched["end_ts"] = round(ts_rel, 4)
            matched["wall_s"] = wall_s
            if traj_ids and not matched.get("trajectories"):
                matched["trajectories"] = traj_ids
        else:
            batch_events.append({
                "batch_size": t_size,
                "active": active,
                "trajectories": traj_ids,
                "start_ts": None,
                "end_ts": round(ts_rel, 4),
                "wall_s": wall_s,
            })
        return True
    m_done = re.search(r"batched slot done:\s*trajectory=(\d+)", line, re.IGNORECASE)
    if m_done:
        traj_done_ts[int(m_done.group(1))] = round(ts_rel, 4)
        return True
    return False


def parse_campaign_outputs(
    *,
    proj_path: Path,
    process_wall_s: float,
    returncode: int,
    timed_out: bool,
    traj_header_ts: dict[int, float],
    mpnn_start_ts: list[float],
    campaign_done_ts: float | None,
    workers_per_gpu: int | str,
    expected_n_trajs: int,
    expected_seq_candidates: int,
    expected_lengths: tuple[int, ...] | None,
    batch_events: list[dict[str, Any]] | None = None,
    traj_done_ts: dict[int, float] | None = None,
) -> dict[str, Any]:
    """Parse BindCraft2 stage CSVs + metadata + stdout timestamps and strictly validate completeness."""
    traj_csv, refold_csv = _resolve_stage_tables(proj_path)
    traj_rows = _parse_csv_rows(traj_csv)
    refold_rows = _parse_csv_rows(refold_csv)
    meta_path = proj_path / "campaign_metadata.json"
    campaign_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

    # Count and group refolded candidates per base design name (`2_Refolded/!_Refolded.csv` uses `<design>_candidateN`;
    # also tolerate `_seqN` for legacy/ranked tables).
    refolds_by_design: Counter[str] = Counter()
    refold_rows_by_design: dict[str, list[dict[str, str]]] = {}
    for row in refold_rows:
        d = (row.get("design") or "").strip()
        base = re.sub(r"_(?:candidate|seq)\d+$", "", d)
        if base:
            refolds_by_design[base] += 1
            refold_rows_by_design.setdefault(base, []).append(row)

    per_traj: list[dict[str, Any]] = []
    worker_ids: set[str] = set()
    for idx, row in enumerate(traj_rows):
        t_parsed = _parse_timing_field(row.get("Timing", ""))
        dname = (row.get("design") or "").strip()
        dhash = (row.get("hash") or "").strip()
        binder_seq = (row.get("Binder_Sequence") or "").strip()
        tid = int(float(row["trajectory"])) if row.get("trajectory") else (idx + 1)
        out_hash = _trajectory_output_hash(row, refold_rows_by_design.get(dname, []), trajectory_index=tid)
        blen = int(float(row["length"])) if row.get("length") else 0
        if "worker" in t_parsed:
            worker_ids.add(str(t_parsed["worker"]))
        lrows, stage_counts, stage_rounds_valid = _read_losses_stage_counts(proj_path, dname) if dname else (0, {}, False)
        per_traj.append({
            "trajectory": tid,
            "design": dname,
            "hash": dhash,
            "Binder_Sequence": binder_seq,
            "output_hash": out_hash,
            "output_hash_schema_v": 2,
            "length": blen,
            "terminated": (row.get("terminated") or "").strip(),
            "design_s": round(float(t_parsed.get("design", 0.0)), 3),
            "start_epoch_s": float(t_parsed["start"]) if isinstance(t_parsed.get("start"), (int, float)) else None,
            "worker_id": str(t_parsed.get("worker", "0")),
            # A first visit, independent of the persistent cache.
            "compiled_flag": int(float(t_parsed.get("compiled", 0))),
            "refolded_count": int(refolds_by_design.get(dname, 0)),
            "losses_rows": lrows,
            "stage_counts": stage_counts,
            "stage_rounds_valid": stage_rounds_valid,
            "header_ts_s": traj_header_ts.get(tid),
        })

    # Always sort by trajectory ID so pairing & sequential comparisons are deterministic
    per_traj.sort(key=lambda r: r["trajectory"])
    n_done = len(per_traj)
    design_hashes = [r["hash"] for r in per_traj]
    output_hashes = [r["output_hash"] for r in per_traj]
    binder_sequences = [r["Binder_Sequence"] for r in per_traj]
    realized_lengths = [r["length"] for r in per_traj]
    losses_rows_per_traj = [r["losses_rows"] for r in per_traj]
    stage_counts_per_traj = [r["stage_counts"] for r in per_traj]
    is_concurrent = (workers_per_gpu != 1 and str(workers_per_gpu) != "1") or (len(worker_ids) > 1)
    is_batched = bool(batch_events)
    batch_summary: list[dict[str, Any]] = []
    design_batch_size = 1
    first_batch_size_actual = 1

    launch_to_t1_start_s: float | None = traj_header_ts.get(1)
    teardown_s: float | None = round(max(0.0, process_wall_s - campaign_done_ts), 3) if campaign_done_ts is not None else None
    ttfd_s: float | None = None
    t_warm_s: float | None = None
    warm_traj_hr: float | None = None
    warm_spread_pct: float | None = None
    net_cold_overhead_s: float | None = None
    concurrent_traj_hr: float | None = None

    done_ts_map = dict(traj_done_ts) if traj_done_ts else {}
    by_tid = {r["trajectory"]: r for r in per_traj}

    if is_concurrent:
        if n_done > 0 and process_wall_s > 0:
            concurrent_traj_hr = round(3600.0 * n_done / process_wall_s, 3)
    elif is_batched and n_done >= 1:
        # Batched T>1 monotonic decomposition:
        #   - Never treat consecutive trajectory headers (emitted together at batch launch)
        #     as completions.
        #   - Use monotonic batch start/end and per-slot completion timestamps to split
        #     design_s/t vs post_design_s/t accurately.
        #   - Exclude the ENTIRE first batch from warm_throughput_traj_hr.
        all_tids = [r["trajectory"] for r in per_traj]
        tid_cursor = 0
        resolved_batches: list[dict[str, Any]] = []
        for b_idx, raw_b in enumerate(batch_events or []):
            b_size = int(raw_b.get("batch_size") or 1)
            design_batch_size = max(design_batch_size, b_size)
            raw_ids = raw_b.get("trajectories")
            if raw_ids:
                b_ids = [int(x) for x in raw_ids if int(x) in by_tid]
            else:
                active_n = max(0, int(raw_b.get("active") or 0))
                b_ids = all_tids[tid_cursor : tid_cursor + active_n]
                tid_cursor += active_n
            if not b_ids:
                continue
            b_start = raw_b.get("start_ts")
            if b_start is None:
                hdrs = [float(traj_header_ts[t]) for t in b_ids if traj_header_ts.get(t) is not None]
                b_start = min(hdrs) if hdrs else None
            b_end = raw_b.get("end_ts")
            b_wall_raw = raw_b.get("wall_s")
            if b_start is not None and b_end is not None and float(b_end) >= float(b_start):
                b_design_wall = float(b_end) - float(b_start)
            elif b_wall_raw is not None:
                b_design_wall = float(b_wall_raw)
            else:
                b_design_wall = None
            b_design_per_traj = (b_design_wall / len(b_ids)) if b_design_wall is not None else None
            resolved_batches.append({
                "batch_index": b_idx,
                "batch_size": b_size,
                "trajectories": b_ids,
                "start_ts": float(b_start) if b_start is not None else None,
                "end_ts": float(b_end) if b_end is not None else None,
                "design_wall_s": b_design_wall,
                "design_s_per_traj": b_design_per_traj,
                "done_ts": None,
                "post_design_wall_s": None,
            })

        for b_idx, b_info in enumerate(resolved_batches):
            b_ids = b_info["trajectories"]
            b_end = b_info["end_ts"]
            b_d_per_t = b_info["design_s_per_traj"]
            have_all_slot_done = all(tid in done_ts_map for tid in b_ids)
            if have_all_slot_done:
                b_ids_sorted = sorted(b_ids, key=lambda t: float(done_ts_map[t]))
                b_done_ts = float(done_ts_map[b_ids_sorted[-1]])
                b_info["done_ts"] = b_done_ts
                post_parts: list[float] = []
                for k, tid in enumerate(b_ids_sorted):
                    row = by_tid[tid]
                    cur_done = float(done_ts_map[tid])
                    prev_ts = b_end if k == 0 else float(done_ts_map[b_ids_sorted[k - 1]])
                    row["done_ts_s"] = round(cur_done, 3)
                    row["batch_index"] = b_idx
                    row["batch_size"] = b_info["batch_size"]
                    if b_d_per_t is not None:
                        row["design_s"] = round(b_d_per_t, 3)
                    if prev_ts is not None and cur_done >= float(prev_ts):
                        post_s = cur_done - float(prev_ts)
                        post_parts.append(post_s)
                        row["post_design_s"] = round(post_s, 3)
                        if b_d_per_t is not None:
                            row["full_cycle_s"] = round(b_d_per_t + post_s, 3)
                if b_end is not None and b_done_ts >= b_end:
                    b_info["post_design_wall_s"] = b_done_ts - b_end
                elif post_parts:
                    b_info["post_design_wall_s"] = sum(post_parts)
            else:
                # Legacy batched log without per-slot done markers: bound batch end using
                # the next batch's launch timestamp (or campaign_done_ts for the final batch).
                next_start = resolved_batches[b_idx + 1]["start_ts"] if (b_idx + 1) < len(resolved_batches) else campaign_done_ts
                b_done_ts = float(next_start) if next_start is not None else None
                b_info["done_ts"] = b_done_ts
                batch_post = (b_done_ts - b_end) if (b_done_ts is not None and b_end is not None and b_done_ts >= b_end) else None
                b_info["post_design_wall_s"] = batch_post
                post_per_t = (batch_post / len(b_ids)) if batch_post is not None else None
                for tid in b_ids:
                    row = by_tid[tid]
                    row["batch_index"] = b_idx
                    row["batch_size"] = b_info["batch_size"]
                    if b_d_per_t is not None:
                        row["design_s"] = round(b_d_per_t, 3)
                    if post_per_t is not None:
                        row["post_design_s"] = round(post_per_t, 3)
                    if b_d_per_t is not None and post_per_t is not None:
                        row["full_cycle_s"] = round(b_d_per_t + post_per_t, 3)
            batch_summary.append({
                "batch_index": b_idx,
                "batch_size": b_info["batch_size"],
                "trajectories": b_ids,
                "start_ts_s": round(b_info["start_ts"], 3) if b_info["start_ts"] is not None else None,
                "end_ts_s": round(b_end, 3) if b_end is not None else None,
                "done_ts_s": round(b_info["done_ts"], 3) if b_info["done_ts"] is not None else None,
                "design_wall_s": round(b_info["design_wall_s"], 3) if b_info["design_wall_s"] is not None else None,
                "design_s_per_traj": round(b_d_per_t, 3) if b_d_per_t is not None else None,
                "post_design_wall_s": round(b_info["post_design_wall_s"], 3) if b_info["post_design_wall_s"] is not None else None,
                "post_design_s_per_traj": (
                    round(b_info["post_design_wall_s"] / len(b_ids), 3)
                    if b_info["post_design_wall_s"] is not None and b_ids
                    else None
                ),
            })

        # True TTFD: wall time of first completed trajectory (never header-to-header!).
        if done_ts_map:
            ttfd_s = round(float(min(done_ts_map.values())), 3)

        if resolved_batches:
            first_batch = resolved_batches[0]
            first_batch_ids = set(first_batch["trajectories"])
            first_batch_size_actual = len(first_batch_ids)
            first_batch_done = first_batch["done_ts"]
            warm_n = sum(1 for r in per_traj if r["trajectory"] not in first_batch_ids)
            if warm_n >= 1 and first_batch_done is not None and campaign_done_ts is not None and float(campaign_done_ts) > first_batch_done:
                elapsed_warm = float(campaign_done_ts) - first_batch_done
                t_warm_s = round(elapsed_warm / warm_n, 3)
                if t_warm_s > 0:
                    warm_traj_hr = round(3600.0 * warm_n / elapsed_warm, 3)
                    warm_batch_rates: list[float] = []
                    prev_done = first_batch_done
                    for b_info in resolved_batches[1:]:
                        bd = b_info["done_ts"]
                        if bd is not None and bd >= prev_done and b_info["trajectories"]:
                            warm_batch_rates.append((bd - prev_done) / len(b_info["trajectories"]))
                            prev_done = bd
                    warm_spread_pct = (
                        round(((max(warm_batch_rates) - min(warm_batch_rates)) / t_warm_s) * 100.0, 2)
                        if len(warm_batch_rates) >= 2
                        else 0.0
                    )
                net_cold_overhead_s = round(first_batch_done - first_batch_size_actual * t_warm_s, 3)
    elif n_done >= 1:
        # Pure single-clock monotonic decomposition (never mixes stdout header clock with CSV epoch deltas!):
        #   - Cycle i (i < n-1) = traj_header_ts[i+2] - traj_header_ts[i+1]
        #   - Final cycle (i = n-1) = campaign_done_ts - traj_header_ts[n] (strictly excludes teardown!)
        for i in range(n_done - 1):
            h_cur = per_traj[i]["header_ts_s"]
            h_nxt = per_traj[i + 1]["header_ts_s"]
            if h_cur is not None and h_nxt is not None and h_nxt >= h_cur:
                full_c = float(h_nxt) - float(h_cur)
                per_traj[i]["full_cycle_s"] = round(full_c, 3)
                per_traj[i]["post_design_s"] = round(max(0.0, full_c - per_traj[i]["design_s"]), 3)
        h_last = per_traj[-1]["header_ts_s"]
        if campaign_done_ts is not None and h_last is not None and campaign_done_ts >= h_last:
            last_full = float(campaign_done_ts) - float(h_last)
            per_traj[-1]["full_cycle_s"] = round(last_full, 3)
            per_traj[-1]["post_design_s"] = round(max(0.0, last_full - per_traj[-1]["design_s"]), 3)

        # Standardized single-clock TTFD & Warm Throughput:
        #   - n >= 2: TTFD_cold = launch(0.0) -> trajectory 2 header (exact completion of trajectory 1!)
        #   - n == 1: TTFD_cold = launch(0.0) -> campaign_done_ts
        if n_done >= 2 and traj_header_ts.get(2) is not None:
            ttfd_s = round(float(traj_header_ts[2]), 3)
        elif n_done == 1 and campaign_done_ts is not None:
            ttfd_s = round(float(campaign_done_ts), 3)

        if n_done >= 2 and traj_header_ts.get(2) is not None and campaign_done_ts is not None and campaign_done_ts > traj_header_ts[2]:
            elapsed_warm = float(campaign_done_ts) - float(traj_header_ts[2])
            t_warm_s = round(elapsed_warm / (n_done - 1), 3)
            if t_warm_s > 0:
                warm_traj_hr = round(3600.0 * (n_done - 1) / elapsed_warm, 3)
                warm_cycles = [float(r["full_cycle_s"]) for r in per_traj[1:] if r.get("full_cycle_s") is not None]
                warm_spread_pct = (
                    round(((max(warm_cycles) - min(warm_cycles)) / t_warm_s) * 100.0, 2)
                    if len(warm_cycles) >= 2
                    else 0.0
                )
            if ttfd_s is not None:
                net_cold_overhead_s = round(ttfd_s - t_warm_s, 3)

    # Strict integrity gate: non-zero exit, missing tables, wrong counts/lengths, or missing/wrong 140-round traces FAIL `ok`!
    integrity_errors: list[str] = []
    if returncode != 0:
        integrity_errors.append(f"non-zero returncode={returncode}")
    if timed_out:
        integrity_errors.append("process timed out")
    if not traj_csv.is_file():
        integrity_errors.append(f"missing trajectory table: {traj_csv.name}")
    if not refold_csv.is_file():
        integrity_errors.append(f"missing refolded table: {refold_csv.name}")
    if n_done != expected_n_trajs:
        integrity_errors.append(f"completed_trajs={n_done} != expected {expected_n_trajs}")
    expected_ids = list(range(1, expected_n_trajs + 1))
    actual_ids = [r["trajectory"] for r in per_traj]
    if actual_ids != expected_ids:
        integrity_errors.append(f"trajectory IDs {actual_ids} != expected {expected_ids}")
    if any(not h for h in design_hashes):
        integrity_errors.append(f"empty design_hash in {design_hashes!r}")
    terminated = [(r["trajectory"], r["terminated"]) for r in per_traj if r["terminated"]]
    if terminated:
        integrity_errors.append(f"unexpected early termination: {terminated}")
    expected_refolds = expected_n_trajs * expected_seq_candidates
    if len(refold_rows) != expected_refolds:
        integrity_errors.append(f"refolded_count={len(refold_rows)} != expected {expected_refolds}")
    bad_per_traj_ref = [(r["trajectory"], r["refolded_count"]) for r in per_traj if r["refolded_count"] != expected_seq_candidates]
    if bad_per_traj_ref:
        integrity_errors.append(f"per-trajectory refolds != {expected_seq_candidates}: {bad_per_traj_ref}")
    if expected_lengths is not None and tuple(realized_lengths) != tuple(expected_lengths):
        integrity_errors.append(f"realized_lengths={realized_lengths} != expected {list(expected_lengths)}")
    for r in per_traj:
        if (
            r["losses_rows"] != EXPECTED_DEFAULT_TOTAL_ROUNDS
            or r["stage_counts"] != EXPECTED_DEFAULT_STAGE_ROUNDS
            or not r["stage_rounds_valid"]
        ):
            integrity_errors.append(
                f"traj {r['trajectory']} losses trace mismatch: rows={r['losses_rows']} "
                f"stages={r['stage_counts']} rounds_valid={r['stage_rounds_valid']} "
                f"(expected {EXPECTED_DEFAULT_TOTAL_ROUNDS} / {EXPECTED_DEFAULT_STAGE_ROUNDS} with 1..N per phase)"
            )
    if not is_concurrent and n_done >= 1:
        if campaign_done_ts is None:
            integrity_errors.append("missing stdout 'campaign done:' timing marker")
        missing_headers = [tid for tid in range(1, expected_n_trajs + 1) if traj_header_ts.get(tid) is None]
        if missing_headers:
            integrity_errors.append(f"missing stdout trajectory header timing markers for trajectories {missing_headers}")
        missing_cycles = [r["trajectory"] for r in per_traj if r.get("full_cycle_s") is None]
        if missing_cycles:
            integrity_errors.append(f"missing monotonic full_cycle_s for trajectories {missing_cycles}")
        if ttfd_s is None and (not is_batched or done_ts_map):
            integrity_errors.append("missing monotonic ttfd_s timing")
        if is_batched:
            if expected_n_trajs > first_batch_size_actual and t_warm_s is None:
                integrity_errors.append("missing monotonic t_warm_s timing")
        elif expected_n_trajs >= 2 and t_warm_s is None:
            integrity_errors.append("missing monotonic t_warm_s timing")

    refold_accepted_count = sum(
        1 for rr in refold_rows
        if (rr.get("outcome") or "").strip().lower() in ("passed", "accepted")
    )
    refold_failure_reasons: Counter[str] = Counter()
    for rr in refold_rows:
        out_val = (rr.get("outcome") or "").strip()
        if out_val.lower() not in ("passed", "accepted", ""):
            reason = (rr.get("failed_filters") or rr.get("failure_reason") or rr.get("reason") or out_val).strip()
            refold_failure_reasons[reason] += 1

    return {
        "ok": len(integrity_errors) == 0,
        "integrity_errors": integrity_errors,
        "returncode": returncode,
        "timed_out": timed_out,
        "is_concurrent": is_concurrent,
        "is_batched": is_batched,
        "design_batch_size": design_batch_size,
        "batch_summary": batch_summary,
        "effective_workers": max(1, len(worker_ids)),
        "process_wall_s": round(process_wall_s, 4),
        "launch_to_t1_start_s": round(launch_to_t1_start_s, 3) if launch_to_t1_start_s is not None else None,
        "campaign_done_s": round(campaign_done_ts, 3) if campaign_done_ts is not None else None,
        "teardown_s": teardown_s,
        "ttfd_s": ttfd_s,
        "t_warm_s": t_warm_s,
        "warm_throughput_traj_hr": warm_traj_hr,
        "warm_spread_pct": warm_spread_pct,
        "net_cold_overhead_s": net_cold_overhead_s,
        "concurrent_throughput_traj_hr": concurrent_traj_hr,
        "mpnn_start_ts_s": [round(x, 3) for x in mpnn_start_ts],
        "completed_trajs": n_done,
        "refolded_count": len(refold_rows),
        "refold_accepted_count": refold_accepted_count,
        "refold_failure_reasons": dict(refold_failure_reasons),
        "design_hashes": design_hashes,
        "output_hashes": output_hashes,
        "output_hash_schema_v": 2,
        "binder_sequences": binder_sequences,
        "realized_lengths": realized_lengths,
        "losses_rows_per_traj": losses_rows_per_traj,
        "stage_counts_per_traj": stage_counts_per_traj,
        "per_trajectory": per_traj,
        "trajectory_table": str(traj_csv.relative_to(proj_path)),
        "refold_table": str(refold_csv.relative_to(proj_path)),
        "campaign_metadata": campaign_meta,
    }


def run_micro_probe(
    *,
    py_bin: str,
    repo_dir: str,
    params_dir: str,
    work_root: str,
    case: MicroCaseSpec,
    mode: str,
    fast_kernels: bool | None,
    arm_supports_fk: bool,
    gpu_index: int = 0,
    cuda_visible_devices: str | None = None,
    attention_backend: str = "auto",
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run one isolated Tier 1 microbenchmark probe (grad OR val) in a fresh 4-cache subprocess."""
    iso_dir = tempfile.mkdtemp(prefix=f"micro_{case.name}_{mode}_", dir=work_root)
    try:
        env, _ = make_hermetic_env(
            repo_dir=repo_dir,
            params_dir=params_dir,
            isolation_root=iso_dir,
            cuda_visible_devices=cuda_visible_devices,
            extra_env=extra_env,
            verify_params=True,
            required_models=(case.grad_model if mode == "grad" else case.val_model,),
        )
        cfg = {
            "target_preset": case.target_preset,
            "binder_len": case.binder_len,
            "mode": mode,
            "model_name": case.grad_model if mode == "grad" else case.val_model,
            "num_recycle": case.grad_recycles if mode == "grad" else case.val_recycles,
            "dropout": case.grad_dropout if mode == "grad" else case.val_dropout,
            "subbatch_size": "auto",
            "attention_backend": attention_backend,
            "params_dir": os.path.realpath(params_dir),
            "warmup_reps": case.warmup_reps,
            "timed_reps": case.timed_reps,
            "scratch_dir": iso_dir,
            "fast_kernels": fast_kernels if arm_supports_fk else None,
            "require_exec_record": _arm_has_exec_records(repo_dir),
        }
        res = _run_monitored_subprocess(
            cmd=[py_bin, "-c", MICRO_CHILD_SCRIPT, json.dumps(cfg)],
            event_stage=f"micro/{case.name}/{mode}",
            cwd=repo_dir,
            env=env,
            timeout_s=900.0,
            gpu_index=gpu_index,
        )
        parsed = _extract_json_marker(res["stdout"])
        telem = res["gpu_telemetry"]
        timing = parse_metaljax_timing(res["stdout"])
        if res["returncode"] != 0 or res["timed_out"] or parsed is None:
            fail_out: dict[str, Any] = {
                "ok": False,
                "returncode": res["returncode"],
                "timed_out": res["timed_out"],
                "wall_s": res["wall_s"],
                "error_tail": res["stdout"][-2000:],
                "metal_peak_phys_footprint_gib": telem.get("peak_phys_footprint_gib"),
                "macos_pageouts_delta": telem.get("macos_pageouts_delta"),
                "gpu_telemetry": telem,
            }
            if timing is not None:
                fail_out["metaljax_timing"] = timing
            return fail_out
        parsed["process_wall_s"] = res["wall_s"]
        parsed["nvml_peak_vram_gib"] = telem.get("effective_peak_gib")
        parsed["nvml_peak_source"] = telem.get("peak_source")
        parsed["metal_peak_phys_footprint_gib"] = telem.get("peak_phys_footprint_gib")
        parsed["macos_pageouts_delta"] = telem.get("macos_pageouts_delta")
        if timing is not None:
            parsed["metaljax_timing"] = timing
        parsed["gpu_telemetry"] = telem
        return parsed
    finally:
        shutil.rmtree(iso_dir, ignore_errors=True)


def run_tier1_micros(
    *,
    py_bin: str,
    repo_dir: str,
    params_dir: str,
    work_root: str,
    arm_label: str,
    fast_kernels: bool | None,
    arm_supports_fk: bool,
    gpu_index: int = 0,
    cuda_visible_devices: str | None = None,
    probe_filter: tuple[tuple[str, str], ...] | None = None,
    attention_backend: str = "auto",
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for case in MICRO_CASES:
        modes = ("grad", "val")
        if probe_filter is not None:
            modes = tuple(m for m in modes if (case.name, m) in probe_filter)
            if not modes:
                continue
        case_out: dict[str, Any] = {
            "size_label": case.size_label,
            "expected_real_len": case.expected_real_len,
            "expected_grad_pad": case.expected_grad_pad,
            "expected_grad_pad_legacy": case.expected_grad_pad,
            "expected_grad_pad_aligned": case.expected_grad_pad_aligned,
            "expected_val_pad": case.expected_val_pad,
        }
        peaks_jax: list[float] = []
        peaks_nvml: list[float] = []
        peaks_phys: list[float] = []
        for mode in modes:
            print(f"[TIER1:{arm_label}] {case.name} ({mode}) ...", flush=True)
            r = run_micro_probe(
                py_bin=py_bin,
                repo_dir=repo_dir,
                params_dir=params_dir,
                work_root=work_root,
                case=case,
                mode=mode,
                fast_kernels=fast_kernels,
                arm_supports_fk=arm_supports_fk,
                gpu_index=gpu_index,
                cuda_visible_devices=cuda_visible_devices,
                attention_backend=attention_backend,
                extra_env=extra_env,
            )
            case_out[mode] = r
            if r.get("ok"):
                if mode == "grad" and case.expected_grad_pad_aligned is not None and r.get("padded_len") == case.expected_grad_pad_aligned:
                    case_out["expected_grad_pad"] = case.expected_grad_pad_aligned
                if r.get("jax_peak_vram_gib") is not None:
                    peaks_jax.append(float(r["jax_peak_vram_gib"]))
                if r.get("nvml_peak_vram_gib") is not None:
                    peaks_nvml.append(float(r["nvml_peak_vram_gib"]))
                if r.get("metal_peak_phys_footprint_gib") is not None:
                    peaks_phys.append(float(r["metal_peak_phys_footprint_gib"]))
                phys_txt = (
                    f" phys={r['metal_peak_phys_footprint_gib']} GiB pageouts_d={r['macos_pageouts_delta']}"
                    if r.get("metal_peak_phys_footprint_gib") is not None
                    else ""
                )
                print(
                    f"  -> pad={r.get('padded_len')} cold={r['cold_total_s']:.2f}s (compile={r['net_compile_s']:.2f}s) "
                    f"warm={r['warm_median_ms']:.1f}ms (iqr={r['warm_iqr_ms']:.1f}ms) "
                    f"jax_vram={r['jax_peak_vram_gib']} GiB nvml={r['nvml_peak_vram_gib']} GiB ({r['nvml_peak_source']})"
                    f"{phys_txt} attn={r['executed_attention_backend']} sb={r['executed_subbatch_size']} tm={r['tri_mul_mode']}",
                    flush=True,
                )
            else:
                print(f"  -> FAILED rc={r.get('returncode')} timed_out={r.get('timed_out')}", flush=True)
        if peaks_jax:
            case_out["combined_jax_peak_vram_gib"] = round(max(peaks_jax), 4)
        if peaks_nvml:
            case_out["combined_nvml_peak_vram_gib"] = round(max(peaks_nvml), 3)
        if peaks_phys:
            case_out["combined_metal_peak_phys_footprint_gib"] = round(max(peaks_phys), 3)
        out[case.name] = case_out
    return out


def _run_single_campaign_invocation(
    *,
    py_bin: str,
    repo_dir: str,
    params_dir: str,
    ledger_dir: str | Path,
    iso_dir: str,
    proj_dir: str,
    cli_args: list[str],
    arm_label: str,
    case_tag: str,
    workers_per_gpu: int | str,
    expected_n_trajs: int,
    expected_seq_candidates: int,
    expected_lengths: tuple[int, ...] | None,
    shared_cache_dirs: dict[str, str] | None = None,
    require_persistent_cache_hit: bool = False,
    gpu_index: int = 0,
    cuda_visible_devices: str | None = None,
    timeout_s: float = 2400.0,
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Execute one isolated `design` invocation, parse actual stage tables, and preserve diagnostics on error."""
    if shared_cache_dirs is not None:
        env, cache_paths = make_hermetic_env(
            repo_dir=repo_dir,
            params_dir=params_dir,
            isolation_root=iso_dir,
            jax_cache_dir=shared_cache_dirs["jax_cache"],
            triton_cache_dir=shared_cache_dirs["triton_cache"],
            cuda_cache_dir=shared_cache_dirs["cuda_cache"],
            xdg_cache_dir=shared_cache_dirs["xdg_cache"],
            cuda_visible_devices=cuda_visible_devices,
            extra_env=extra_env,
            verify_params=True,
            required_models=AF2_CAMPAIGN_MODELS,
        )
    else:
        env, cache_paths = make_hermetic_env(
            repo_dir=repo_dir,
            params_dir=params_dir,
            isolation_root=iso_dir,
            cuda_visible_devices=cuda_visible_devices,
            extra_env=extra_env,
            verify_params=True,
            required_models=AF2_CAMPAIGN_MODELS,
        )

    traj_header_ts: dict[int, float] = {}
    traj_done_ts: dict[int, float] = {}
    batch_events: list[dict[str, Any]] = []
    mpnn_start_ts: list[float] = []
    campaign_done_box: list[float] = []
    jax_cache_events: dict[str, int] = {}
    effective_allocator_box: list[str] = []

    def _on_line(ts_rel: float, line: str) -> None:
        if line.startswith("TC2_EFFECTIVE_ALLOCATOR:"):
            val = line.split("TC2_EFFECTIVE_ALLOCATOR:", 1)[1].strip()
            if val:
                effective_allocator_box.append(val)
            return
        if line.startswith("TC2_JAX_CACHE_EVENTS:"):
            try:
                jax_cache_events.update(json.loads(line.split("TC2_JAX_CACHE_EVENTS:", 1)[1]))
            except Exception:
                pass
            return
        if _parse_batched_stdout_markers(ts_rel, line, batch_events, traj_done_ts):
            return
        m = re.search(r"===+\s*trajectory\s+(\d+)\s*\|", line, re.IGNORECASE)
        if m:
            tid = int(m.group(1))
            traj_header_ts.setdefault(tid, round(ts_rel, 4))
        elif "binder optimization" in line.lower():
            mpnn_start_ts.append(round(ts_rel, 4))
        elif "campaign done:" in line.lower():
            campaign_done_box.append(round(ts_rel, 4))

    cache_before = cache_dir_stats(cache_paths["jax_cache"])
    res = _run_monitored_subprocess(
        cmd=[py_bin, "-c", CLI_IMPORT_SHIM, *cli_args],
        event_stage=f"campaign/{case_tag}",
        cwd=repo_dir,
        env=env,
        timeout_s=timeout_s,
        gpu_index=gpu_index,
        stream_prefix=f"{arm_label}:{case_tag}",
        line_callback=_on_line,
    )

    proj_path = Path(proj_dir)
    parsed = parse_campaign_outputs(
        proj_path=proj_path,
        process_wall_s=res["wall_s"],
        returncode=res["returncode"],
        timed_out=res["timed_out"],
        traj_header_ts=traj_header_ts,
        mpnn_start_ts=mpnn_start_ts,
        campaign_done_ts=campaign_done_box[-1] if campaign_done_box else None,
        workers_per_gpu=workers_per_gpu,
        expected_n_trajs=expected_n_trajs,
        expected_seq_candidates=expected_seq_candidates,
        expected_lengths=expected_lengths,
        batch_events=batch_events,
        traj_done_ts=traj_done_ts,
    )
    telem = res["gpu_telemetry"]
    parsed["nvml_peak_vram_gib"] = telem.get("effective_peak_gib")
    parsed["nvml_peak_source"] = telem.get("peak_source")
    parsed["metal_peak_phys_footprint_gib"] = telem.get("peak_phys_footprint_gib")
    parsed["macos_pageouts_delta"] = telem.get("macos_pageouts_delta")
    parsed["metal_env_overrides"] = collect_env_overrides(env)
    timing = parse_metaljax_timing(res["stdout"])
    if timing is not None:
        parsed["metaljax_timing"] = timing
    parsed["gpu_telemetry"] = telem
    parsed["effective_env"] = snapshot_runtime_env(env)
    if effective_allocator_box:
        parsed["effective_allocator"] = effective_allocator_box[-1]
    cache_after = cache_dir_stats(cache_paths["jax_cache"])
    delta_files = int(cache_after["files"]) - int(cache_before["files"])
    delta_large = int(cache_after["large_files_ge_1mib"]) - int(cache_before["large_files_ge_1mib"])
    hits = int(jax_cache_events.get("/jax/compilation_cache/cache_hits", 0))
    misses = int(jax_cache_events.get("/jax/compilation_cache/cache_misses", 0))
    parsed["jax_cache_stats"] = cache_after
    parsed["jax_cache_before_large_files"] = int(cache_before["large_files_ge_1mib"])
    parsed["jax_cache_delta_files"] = delta_files
    parsed["jax_cache_delta_large_files"] = delta_large
    parsed["jax_cache_hits"] = hits
    parsed["jax_cache_misses"] = misses
    parsed["jax_cache_events"] = jax_cache_events
    cache_hit_ok = (int(cache_before["large_files_ge_1mib"]) > 0) and (delta_large == 0) and (hits > 0)
    parsed["persistent_cache_hit_verified"] = cache_hit_ok
    if require_persistent_cache_hit and not cache_hit_ok:
        parsed["integrity_errors"].append(
            f"persistent cache hit verification failed: before_large={cache_before['large_files_ge_1mib']}, "
            f"delta_large={delta_large}, hits={hits}, misses={misses}"
        )
        parsed["ok"] = False
    parsed["cache_paths_used"] = cache_paths if shared_cache_dirs is None else None
    parsed["error_tail"] = "" if parsed["ok"] else res["stdout"][-2000:]

    if not parsed["ok"]:
        parsed["diagnostics_dir"] = _preserve_failed_diagnostics(
            ledger_dir=ledger_dir,
            arm_label=arm_label,
            case_tag=case_tag,
            proj_path=proj_path,
            stdout=res["stdout"],
            errors=parsed["integrity_errors"],
        )
    return parsed


def run_tier2_campaigns(
    *,
    py_bin: str,
    repo_dir: str,
    params_dir: str,
    ledger_dir: str | Path,
    work_root: str,
    arm_label: str,
    arm_supports_fk: bool,
    arm_supports_warmup: bool,
    backend: str,
    include_hero_extras: bool,
    fast_kernels_default: bool | None = None,
    gpu_index: int = 0,
    cuda_visible_devices: str | None = None,
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for case in CAMPAIGN_CASES:
        if case.hero_only and not include_hero_extras:
            continue
        if case.fast_kernels_override is not None and not arm_supports_fk:
            continue

        example_path = os.path.join(repo_dir, case.example_relpath)
        if not os.path.isfile(example_path):
            out[case.name] = {"ok": False, "integrity_errors": [f"missing example {example_path}"]}
            continue

        eff_fk = case.fast_kernels_override if case.fast_kernels_override is not None else fast_kernels_default
        # On Metal T>1 batched design (fast_kernels=True), scale fixed-length N<=256 campaigns
        # (T=4) to 8 trajectories (2 full T=4 batches) so warm throughput measures a full warm batch;
        # N>384 (il2r_medium, T=1) and variable-length campaigns (pdl1_vhh) stay at their canonical count.
        eff_n_trajs = case.n_trajs
        eff_expected_lengths = case.expected_lengths
        if (
            backend == "metal"
            and eff_fk is not False
            and case.name == "pdl1_fixed"
            and eff_n_trajs < 8
        ):
            eff_n_trajs = 8
            if case.expected_lengths and len(set(case.expected_lengths)) == 1:
                eff_expected_lengths = (case.expected_lengths[0],) * eff_n_trajs

        print(f"[TIER2:{arm_label}] {case.name} ({eff_n_trajs}t, sc={case.seq_candidates}, w={case.workers_per_gpu}) ...", flush=True)
        iso_cold = tempfile.mkdtemp(prefix=f"camp_{arm_label}_{case.name}_cold_", dir=work_root)
        try:
            proj_cold = os.path.join(iso_cold, "proj_cold")
            cli_args = build_campaign_cli_args(
                example_path=example_path,
                proj_dir=proj_cold,
                case=case,
                arm_supports_fast_kernels=arm_supports_fk,
                n_trajs_override=eff_n_trajs,
                fast_kernels=eff_fk,
            )
            cold_res = _run_single_campaign_invocation(
                py_bin=py_bin,
                repo_dir=repo_dir,
                params_dir=params_dir,
                ledger_dir=ledger_dir,
                iso_dir=iso_cold,
                proj_dir=proj_cold,
                cli_args=cli_args,
                arm_label=arm_label,
                case_tag=f"{case.name}_cold",
                workers_per_gpu=case.workers_per_gpu,
                expected_n_trajs=eff_n_trajs,
                expected_seq_candidates=case.seq_candidates,
                expected_lengths=eff_expected_lengths,
                gpu_index=gpu_index,
                cuda_visible_devices=cuda_visible_devices,
                extra_env=extra_env,
            )
            saved_caches = cold_res.pop("cache_paths_used", None)

            # Run B: Prewarmed fresh process reusing Run A's 4-cache dir (CUDA only; Metal has no XLA disk cache)
            if case.run_prewarmed_after_design and cold_res["ok"] and saved_caches and backend != "metal":
                iso_pw = tempfile.mkdtemp(prefix=f"camp_{arm_label}_{case.name}_pw_", dir=work_root)
                try:
                    proj_pw = os.path.join(iso_pw, "proj_prewarmed")
                    pw_args = build_campaign_cli_args(
                        example_path=example_path,
                        proj_dir=proj_pw,
                        case=case,
                        arm_supports_fast_kernels=arm_supports_fk,
                        n_trajs_override=1,
                        fast_kernels=eff_fk,
                    )
                    pw_expected_len = (case.expected_lengths[0],) if case.expected_lengths else None
                    pw_res = _run_single_campaign_invocation(
                        py_bin=py_bin,
                        repo_dir=repo_dir,
                        params_dir=params_dir,
                        ledger_dir=ledger_dir,
                        iso_dir=iso_pw,
                        proj_dir=proj_pw,
                        cli_args=pw_args,
                        arm_label=arm_label,
                        case_tag=f"{case.name}_prewarmed_after_design",
                        workers_per_gpu=case.workers_per_gpu,
                        expected_n_trajs=1,
                        expected_seq_candidates=case.seq_candidates,
                        expected_lengths=pw_expected_len,
                        shared_cache_dirs=saved_caches,
                        require_persistent_cache_hit=True,
                        gpu_index=gpu_index,
                        cuda_visible_devices=cuda_visible_devices,
                    )
                    pw_res.pop("cache_paths_used", None)
                    cold_res["prewarmed_after_design"] = pw_res
                finally:
                    shutil.rmtree(iso_pw, ignore_errors=True)

            # Run C: Explicit `turbocraft2 warmup` (fresh 4-cache) -> fresh-process 1-traj `design` (v1.0.1+ CUDA)
            if case.run_explicit_warmup and arm_supports_warmup and backend != "metal":
                iso_wu = tempfile.mkdtemp(prefix=f"camp_{arm_label}_{case.name}_wu_", dir=work_root)
                try:
                    proj_wu = os.path.join(iso_wu, "proj_warmup")
                    env_wu, wu_caches = make_hermetic_env(
                        repo_dir=repo_dir,
                        params_dir=params_dir,
                        isolation_root=iso_wu,
                        cuda_visible_devices=cuda_visible_devices,
                        verify_params=True,
                        required_models=AF2_CAMPAIGN_MODELS,
                    )
                    wu_args = build_warmup_cli_args(
                        example_path=example_path,
                        proj_dir=proj_wu,
                        case=case,
                        fast_kernels=eff_fk,
                    )
                    wu_run = _run_monitored_subprocess(
                        cmd=[py_bin, "-c", CLI_IMPORT_SHIM, *wu_args],
                        event_stage=f"warmup/{case.name}",
                        cwd=repo_dir,
                        env=env_wu,
                        timeout_s=1200.0,
                        gpu_index=gpu_index,
                        stream_prefix=f"{arm_label}:{case.name}:warmup",
                    )
                    wu_alloc_vals = [
                        ln.split("TC2_EFFECTIVE_ALLOCATOR:", 1)[1].strip()
                        for ln in wu_run["stdout"].splitlines()
                        if ln.startswith("TC2_EFFECTIVE_ALLOCATOR:")
                    ]
                    wu_info: dict[str, Any] = {
                        "ok": wu_run["returncode"] == 0 and not wu_run["timed_out"],
                        "warmup_wall_s": wu_run["wall_s"],
                        "nvml_peak_vram_gib": wu_run["gpu_telemetry"].get("effective_peak_gib"),
                        "metal_peak_phys_footprint_gib": wu_run["gpu_telemetry"].get("peak_phys_footprint_gib"),
                        "macos_pageouts_delta": wu_run["gpu_telemetry"].get("macos_pageouts_delta"),
                        "jax_cache_stats_after_warmup": cache_dir_stats(wu_caches["jax_cache"]),
                    }
                    if wu_alloc_vals and wu_alloc_vals[-1]:
                        wu_info["effective_allocator"] = wu_alloc_vals[-1]
                    if wu_info["ok"]:
                        iso_wu_run = tempfile.mkdtemp(prefix=f"camp_{arm_label}_{case.name}_afterwu_", dir=work_root)
                        try:
                            proj_afterwu = os.path.join(iso_wu_run, "proj_after_warmup")
                            d_args = build_campaign_cli_args(
                                example_path=example_path,
                                proj_dir=proj_afterwu,
                                case=case,
                                arm_supports_fast_kernels=arm_supports_fk,
                                n_trajs_override=1,
                                fast_kernels=eff_fk,
                            )
                            wu_expected_len = (case.expected_lengths[0],) if case.expected_lengths else None
                            after_res = _run_single_campaign_invocation(
                                py_bin=py_bin,
                                repo_dir=repo_dir,
                                params_dir=params_dir,
                                ledger_dir=ledger_dir,
                                iso_dir=iso_wu_run,
                                proj_dir=proj_afterwu,
                                cli_args=d_args,
                                arm_label=arm_label,
                                case_tag=f"{case.name}_after_warmup",
                                workers_per_gpu=case.workers_per_gpu,
                                expected_n_trajs=1,
                                expected_seq_candidates=case.seq_candidates,
                                expected_lengths=wu_expected_len,
                                shared_cache_dirs=wu_caches,
                                require_persistent_cache_hit=True,
                                gpu_index=gpu_index,
                                cuda_visible_devices=cuda_visible_devices,
                            )
                            after_res.pop("cache_paths_used", None)
                            wu_info["after_warmup_1traj"] = after_res
                            wu_info["ok"] = bool(wu_info["ok"] and after_res.get("ok"))
                        finally:
                            shutil.rmtree(iso_wu_run, ignore_errors=True)
                    cold_res["explicit_warmup"] = wu_info
                finally:
                    shutil.rmtree(iso_wu, ignore_errors=True)

            out[case.name] = cold_res
            phys_txt = (
                f" phys={cold_res['metal_peak_phys_footprint_gib']} GiB pageouts_d={cold_res['macos_pageouts_delta']}"
                if cold_res.get("metal_peak_phys_footprint_gib") is not None
                else ""
            )
            print(
                f"  -> ok={cold_res['ok']} wall={cold_res['process_wall_s']:.1f}s "
                f"ttfd={cold_res['ttfd_s']}s warm={cold_res['t_warm_s']}s "
                f"({cold_res['warm_throughput_traj_hr'] or cold_res['concurrent_throughput_traj_hr']}/hr) "
                f"nvml={cold_res['nvml_peak_vram_gib']} GiB{phys_txt} errs={cold_res['integrity_errors']}",
                flush=True,
            )
        finally:
            shutil.rmtree(iso_cold, ignore_errors=True)
    return out


def _classify_capacity_failure(stdout: str, returncode: int, timed_out: bool) -> tuple[str, float | None]:
    """Classify non-zero capacity exit rigorously: timeout -> guard_refusal -> device_oom -> host_oom -> killed_sigkill -> error."""
    if timed_out:
        return "timeout", None
    tail = stdout[-1500:]
    low = stdout.lower()
    # Check terminal guard refusal BEFORE scanning earlier OOM strings
    if "refusing silent fallback" in tail.lower() or "BC2_ALLOW_CUDA_CHUNKED_ATTENTION" in tail:
        return "guard_refusal", None
    is_resource_oom = any(
        "resource_exhausted" in ln
        and any(tok in ln for tok in ("out of memory", "trying to allocate", "failed to allocate", "oom", "allocator", "device memory", "gpu memory"))
        for ln in low.splitlines()
    )
    if (
        is_resource_oom
        or "cuda_error_out_of_memory" in low
        or "hip_error_out_of_memory" in low
        or "out of memory while trying to allocate" in low
        or "oom when allocating" in low
        or ("out of memory" in low and returncode not in (-9, 137))
    ):
        alloc_match = re.search(r"trying to allocate\s+([0-9.]+)\s*(GiB|MiB)", stdout, re.IGNORECASE)
        failed_alloc_gib = None
        if alloc_match:
            val = float(alloc_match.group(1))
            failed_alloc_gib = round(val if alloc_match.group(2).lower() == "gib" else val / 1024.0, 3)
        return "device_oom", failed_alloc_gib
    if returncode in (-9, 137):
        if any(phrase in low for phrase in ("cannot allocate memory", "out of memory", "out-of-memory", "oom-killer", "oom killer")):
            return "host_oom", None
        return "killed_sigkill", None
    return "error", None


def run_tier3_capacity(
    *,
    py_bin: str,
    repo_dir: str,
    params_dir: str,
    work_root: str,
    arm_label: str,
    fast_kernels: bool | None,
    arm_supports_fk: bool,
    gpu_index: int = 0,
    cuda_visible_devices: str | None = None,
    max_rung_len: int | None = None,
    attention_backend: str = "auto",
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run fresh-subprocess unchunked gradient ladder (179..1280 aa), separating OOM vs chunked fallback."""
    rungs_out: list[dict[str, Any]] = []
    max_ok_len = 0
    first_non_unchunked_len: int | None = None
    first_confirmed_oom_len: int | None = None

    for rung in CAPACITY_RUNGS:
        if max_rung_len is not None and rung.total_len > max_rung_len:
            break
        print(f"[TIER3:{arm_label}] unchunked N={rung.total_len} ({rung.target_preset} + {rung.binder_len}) ...", flush=True)
        iso_dir = tempfile.mkdtemp(prefix=f"cap_{arm_label}_{rung.total_len}_", dir=work_root)
        try:
            env, _ = make_hermetic_env(
                repo_dir=repo_dir,
                params_dir=params_dir,
                isolation_root=iso_dir,
                cuda_visible_devices=cuda_visible_devices,
                extra_env=extra_env,
                verify_params=True,
                required_models=(rung.model,),
            )
            cfg = {
                "total_len": rung.total_len,
                "target_preset": rung.target_preset,
                "binder_len": rung.binder_len,
                "model_name": rung.model,
                "num_recycle": rung.num_recycle,
                "dropout": rung.dropout,
                "attention_backend": attention_backend,
                "params_dir": os.path.realpath(params_dir),
                "scratch_dir": iso_dir,
                "fast_kernels": fast_kernels if arm_supports_fk else None,
                "require_exec_record": _arm_has_exec_records(repo_dir),
            }
            res = _run_monitored_subprocess(
                cmd=[py_bin, "-c", CAPACITY_CHILD_SCRIPT, json.dumps(cfg)],
                event_stage=f"capacity/{rung.total_len}",
                cwd=repo_dir,
                env=env,
                timeout_s=900.0,
                gpu_index=gpu_index,
            )
            parsed = _extract_json_marker(res["stdout"])
            telem = res["gpu_telemetry"]
            timing = parse_metaljax_timing(res["stdout"])
            if res["returncode"] == 0 and not res["timed_out"] and parsed is not None:
                parsed["nvml_peak_vram_gib"] = telem.get("effective_peak_gib")
                parsed["nvml_peak_source"] = telem.get("peak_source")
                parsed["metal_peak_phys_footprint_gib"] = telem.get("peak_phys_footprint_gib")
                parsed["macos_pageouts_delta"] = telem.get("macos_pageouts_delta")
                if timing is not None:
                    parsed["metaljax_timing"] = timing
                parsed["gpu_telemetry"] = telem
                rungs_out.append(parsed)
                if parsed.get("status") == "ok":
                    max_ok_len = rung.total_len
                else:
                    if first_non_unchunked_len is None:
                        first_non_unchunked_len = rung.total_len
                phys_txt = (
                    f" phys={parsed['metal_peak_phys_footprint_gib']} GiB pageouts_d={parsed['macos_pageouts_delta']}"
                    if parsed.get("metal_peak_phys_footprint_gib") is not None
                    else ""
                )
                print(
                    f"  -> status={parsed['status']} pad={parsed.get('grad_padded_len')} "
                    f"warm={parsed.get('warm_grad_ms')}ms jax_vram={parsed.get('jax_peak_vram_gib')} GiB "
                    f"nvml={parsed.get('nvml_peak_vram_gib')} GiB{phys_txt} "
                    f"attn={parsed.get('executed_attention_backend')} tm={parsed.get('tri_mul_mode')} "
                    f"auto_unchunked={parsed.get('auto_unchunked_eligible')}",
                    flush=True,
                )
                if parsed.get("status") == "chunked_fallback":
                    break
            else:
                status, failed_alloc_gib = _classify_capacity_failure(
                    res["stdout"], res["returncode"], res["timed_out"]
                )
                entry = {
                    "status": status,
                    "ok": False,
                    "total_len": rung.total_len,
                    "returncode": res["returncode"],
                    "timed_out": res["timed_out"],
                    "failed_alloc_gib": failed_alloc_gib,
                    "nvml_peak_vram_gib": telem.get("effective_peak_gib"),
                    "metal_peak_phys_footprint_gib": telem.get("peak_phys_footprint_gib"),
                    "macos_pageouts_delta": telem.get("macos_pageouts_delta"),
                    "error_tail": res["stdout"][-1200:],
                }
                if timing is not None:
                    entry["metaljax_timing"] = timing
                rungs_out.append(entry)
                print(
                    f"  -> status={status} failed_alloc_gib={failed_alloc_gib} rc={res['returncode']}",
                    flush=True,
                )
                if first_non_unchunked_len is None:
                    first_non_unchunked_len = rung.total_len
                if status in ("device_oom", "host_oom"):
                    first_confirmed_oom_len = rung.total_len
                    break
                if status in ("guard_refusal", "timeout"):
                    break
        finally:
            shutil.rmtree(iso_dir, ignore_errors=True)

    return {
        "max_unchunked_tested_ok": max_ok_len,
        "first_non_unchunked_len": first_non_unchunked_len,
        "first_confirmed_oom_len": first_confirmed_oom_len,
        "rungs": rungs_out,
    }


def run_cuda_qualification(
    *,
    py_bin: str,
    repo_dir: str,
    params_dir: str,
    work_root: str,
    gpu_index: int = 0,
    cuda_visible_devices: str | None = None,
) -> dict[str, Any]:
    """Run real-CUDA selfcheck + boundary/Threefry/direct-API/live-cache qualification before GPU spend."""
    iso_dir = tempfile.mkdtemp(prefix="qual_cuda_", dir=work_root)
    try:
        env, _ = make_hermetic_env(
            repo_dir=repo_dir,
            params_dir=params_dir,
            isolation_root=iso_dir,
            cuda_visible_devices=cuda_visible_devices,
        )
        sc_res = _run_monitored_subprocess(
            cmd=[
                py_bin,
                "-c",
                _IMPORT_GUARD_PREAMBLE + "\nimport importlib.util as _iu\n_cu_acc = 'cuda13' if _iu.find_spec('jax_plugins.xla_cuda13') else 'cuda12'\nfrom bindcraft.selfcheck import report\nraise SystemExit(report(_cu_acc, shipped_only=True, check_backend=True))\n",
            ],
            cwd=repo_dir,
            env=env,
            timeout_s=180.0,
            gpu_index=gpu_index,
        )
        q_res = _run_monitored_subprocess(
            cmd=[py_bin, "-c", CUDA_QUALIFY_CHILD_SCRIPT],
            cwd=repo_dir,
            env=env,
            timeout_s=300.0,
            gpu_index=gpu_index,
        )
        parsed = _extract_json_marker(q_res["stdout"]) or {"ok": False, "error_tail": q_res["stdout"][-1500:]}
        ok = (sc_res["returncode"] == 0) and (q_res["returncode"] == 0) and bool(parsed.get("ok"))
        print(f"[QUALIFY_CUDA] ok={ok} selfcheck_rc={sc_res['returncode']} probe={parsed}", flush=True)
        return {
            "ok": ok,
            "selfcheck_rc": sc_res["returncode"],
            "selfcheck_tail": sc_res["stdout"][-800:],
            "probe": parsed,
        }
    finally:
        shutil.rmtree(iso_dir, ignore_errors=True)


def _derive_arm_allocator_policy(
    rec_tiers: dict[str, Any],
    qual_result: dict[str, Any] | None = None,
) -> str | list[str]:
    """Derive runtime-observed allocator policy across all executed benchmark child tiers."""
    observed: set[str] = set()

    def _collect(node: Any) -> None:
        if isinstance(node, dict):
            eff = node.get("effective_allocator")
            if isinstance(eff, str) and eff.strip():
                observed.add(eff.strip())
            for v in node.values():
                if isinstance(v, (dict, list)):
                    _collect(v)
        elif isinstance(node, list):
            for item in node:
                if isinstance(item, (dict, list)):
                    _collect(item)

    _collect(rec_tiers.get("micro"))
    _collect(rec_tiers.get("campaign"))
    _collect((rec_tiers.get("capacity") or {}).get("rungs"))
    _collect(qual_result)
    if len(observed) == 1:
        return next(iter(observed))
    if len(observed) > 1:
        return sorted(observed)
    return "unknown"


def _create_worktrees(repo_dir: str, arms: list[tuple[str, str]], wt_root: str) -> list[tuple[str, str, str]]:
    """Create isolated detached git worktrees for EVERY arm ref (never runs against mutable checkout)."""
    created: list[tuple[str, str, str]] = []
    for label, ref in arms:
        sha = _git_rev_parse(repo_dir, "HEAD" if ref == "HEAD" else ref)
        wt_path = os.path.join(wt_root, f"wt_{re.sub(r'[^A-Za-z0-9._-]+', '_', label)}")
        subprocess.check_call(
            ["git", "-C", repo_dir, "worktree", "add", "--detach", wt_path, sha],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        created.append((label, sha, wt_path))
    return created


def _remove_worktrees(repo_dir: str, entries: list[tuple[str, str, str]], wt_root: str) -> None:
    for _label, _sha, wt_path in entries:
        subprocess.run(
            ["git", "-C", repo_dir, "worktree", "remove", "--force", wt_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    shutil.rmtree(wt_root, ignore_errors=True)


def parse_arm_specs(arms_csv: str) -> list[tuple[str, str]]:
    """Parse `--arms` such as 'b972681,v1.0.0,v1.0.1=<SHA>' into [(label, git_ref), ...].

    Only historical pinned anchors (`b972681`, `v1.0.0`) may omit `=REF`; candidate
    versions MUST pass an explicit `label=REF` pin so floating HEAD is never recorded implicitly.
    """
    out: list[tuple[str, str]] = []
    for raw in arms_csv.split(","):
        tok = raw.strip()
        if not tok:
            continue
        if "=" in tok:
            label, ref = tok.split("=", 1)
            label, ref = label.strip(), ref.strip()
            if not label or not ref:
                raise ValueError(f"Invalid arm spec {tok!r}; expected label=git_ref")
            if ref.upper() == "HEAD":
                raise ValueError(f"Floating ref 'HEAD' is disallowed in {tok!r}; pass an immutable commit SHA or release tag.")
            out.append((label, ref))
        elif tok in ("b972681", "v1.0.0"):
            out.append((tok, tok))
        else:
            raise ValueError(
                f"Unpinned arm {tok!r}: pass an explicit commit or tag pin like '{tok}=<SHA>' "
                "(only historical anchors 'b972681' and 'v1.0.0' may omit '=REF')."
            )
    if not out:
        raise ValueError("No arms specified; pass --arms e.g. b972681,v1.0.0,v1.0.1=<SHA>")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TurboCraft2 Canonical Epoch-Ledger Benchmark Suite")
    parser.add_argument("--repo-dir", default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--py-bin", default=sys.executable)
    parser.add_argument("--params-dir", default=os.environ.get("BINDCRAFT_AF2_PARAMS", ""))
    parser.add_argument("--ledger-dir", default=str(Path(__file__).resolve().parent / "ledger"))
    parser.add_argument("--epoch-id", default="")
    parser.add_argument("--arms", required=True, help="Explicitly pinned arms, e.g. b972681,v1.0.0,v1.0.1=<SHA>")
    parser.add_argument("--tiers", default="canary,micro,campaign", help="Comma-separated: canary,micro,campaign,capacity or all")
    parser.add_argument("--hero-extras", action="store_true", help="Include Hero-GPU supplemental cases (pdl1_vhh, auto workers, fast_kernels=false)")
    parser.add_argument("--qualify-cuda", action="store_true", help="Run real-CUDA qualification checks before benchmarking")
    parser.add_argument("--abort-on-red", action="store_true", help="Abort before full suite if Canary gate returns 'red' or 'failed'")
    parser.add_argument("--seed-canary", action="store_true", help="Persist initial immutable Canary calibration onto frozen anchor record")
    parser.add_argument("--skip-preflight-fail", action="store_true", help="Warn instead of failing on TDP/idle VRAM preflight")
    parser.add_argument("--allow-dirty", action="store_true", help="Allow running while main checkout has uncommitted tracked edits")
    parser.add_argument("--cuda-visible-devices", default=None, help="Pin one physical GPU index or UUID for telemetry, preflight, and children")
    parser.add_argument("--max-capacity-len", type=int, default=None, help="Optional ceiling on Tier 3 capacity rungs")
    parser.add_argument("--metal-baseline", action="store_true", help="On Metal, run portable fast_kernels=false arm alongside fast_kernels=true")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved telemetry, arms, and CLI plan without executing GPU code")
    parser.add_argument("--events-jsonl", type=Path, help="New diagnostic event file. Save replicates only.")
    parser.add_argument("--detailed-events", action="store_true", help="Observe JAX lookups, fits and background work")
    args = parser.parse_args(argv)
    if args.events_jsonl and args.events_jsonl.suffix != ".jsonl":
        parser.error("--events-jsonl requires a new file with a .jsonl suffix")
    if args.detailed_events and not args.events_jsonl:
        parser.error("--detailed-events requires --events-jsonl")

    repo_dir = os.path.realpath(args.repo_dir)
    # Preserve venv symlink path (abspath, NOT realpath!) before changing child cwd
    py_bin = os.path.abspath(args.py_bin)
    telemetry = collect_host_telemetry(
        py_bin,
        cuda_visible_devices=args.cuda_visible_devices,
        repo_dir=repo_dir,
    )
    backend = telemetry.get("backend", "cpu")
    sku = telemetry["hardware_sku"]
    gpu_index = int(telemetry.get("gpu_index", 0))
    pinned_cuda_vis = telemetry.get("pinned_cuda_visible_devices") if backend == "cuda" else args.cuda_visible_devices
    _mj_ver = str((telemetry.get("packages") or {}).get("metaljax") or "")
    _default_metal_epoch = METAL_FBC7_EPOCH_ID if "fbc7" in _mj_ver.lower() else METAL_EPOCH_ID
    epoch_id = args.epoch_id or (
        _default_metal_epoch if backend == "metal" else (TPU_EPOCH_ID if backend == "tpu" else CUDA13_EPOCH_ID)
    )
    preflight = check_host_preflight(telemetry, expected_epoch=epoch_id)
    git_dirty = _git_is_dirty(repo_dir)

    tier_tokens = [t.strip().lower() for t in args.tiers.split(",") if t.strip()]
    tiers = {"canary", "micro", "campaign", "capacity"} if "all" in tier_tokens else set(tier_tokens)
    arm_specs = parse_arm_specs(args.arms)

    if args.dry_run:
        plan = {
            "schema_version": LEDGER_SCHEMA_VERSION,
            "epoch_id": epoch_id,
            "hardware_sku": sku,
            "backend": backend,
            "gpu_index": gpu_index,
            "pinned_cuda_visible_devices": pinned_cuda_vis,
            "git_dirty": git_dirty,
            "preflight": preflight,
            "tiers": sorted(tiers),
            "arms": [(lbl, _git_rev_parse(repo_dir, ref)) for lbl, ref in arm_specs],
            "hero_extras": args.hero_extras,
            "telemetry": telemetry,
        }
        print(json.dumps(plan, indent=2))
        return 0

    if git_dirty and not args.allow_dirty:
        print("ERROR: Tracked git files are dirty. Commit changes (or pass --allow-dirty for dev) before benchmarking.", file=sys.stderr)
        return 2

    if not args.params_dir or not os.path.isdir(args.params_dir):
        print(f"ERROR: --params-dir (or BINDCRAFT_AF2_PARAMS) must point to AF2 weights dir, got {args.params_dir!r}", file=sys.stderr)
        return 2
    if backend in ("tpu", "cuda", "metal"):
        try:
            telemetry["checkpoint_fingerprint"] = validate_af2_params_dir(
                args.params_dir, required_models=AF2_CAMPAIGN_MODELS
            )
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

    if not preflight["ok"] and not args.skip_preflight_fail:
        print(f"ERROR: Host preflight failed: {preflight['issues']}", file=sys.stderr)
        return 3

    print(f"=== TurboCraft2 Benchmark Suite ({LEDGER_SCHEMA_VERSION}) ===", flush=True)
    print(f"Epoch: {epoch_id} | SKU: {sku} | GPU#{gpu_index} ({pinned_cuda_vis}) | Preflight: {preflight}", flush=True)

    if args.events_jsonl:
        from uuid import uuid4
        event_path = args.events_jsonl.absolute()
        event_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            event_path.touch(mode=0o600, exist_ok=False)
        except FileExistsError:
            parser.error(f"event file already exists: {event_path}")
        host = "host-" + uuid4().hex[:12]

    work_root = tempfile.mkdtemp(prefix="tc2_bench_work_")
    wt_root = tempfile.mkdtemp(prefix="tc2_bench_wt_")
    requested_wt_specs = list(arm_specs)
    if "canary" in tiers and backend == "cuda" and not any(lbl == CANARY_ANCHOR_VERSION for lbl, _ in requested_wt_specs):
        requested_wt_specs.insert(0, (CANARY_ANCHOR_VERSION, CANARY_ANCHOR_SHA))

    worktrees: list[tuple[str, str, str]] = []
    arm_records: dict[str, dict[str, Any]] = {}
    event_token = _EVENT_SETTINGS.set(None)
    try:
        worktrees = _create_worktrees(repo_dir, requested_wt_specs, wt_root)
        wt_by_label = {lbl: (sha, path) for lbl, sha, path in worktrees}
        if UPSTREAM_PARENT_VERSION in wt_by_label:
            _p_sha = wt_by_label[UPSTREAM_PARENT_VERSION][0]
            if not _p_sha.startswith(UPSTREAM_PARENT_SHA[:12]):
                raise RuntimeError(
                    f"Parent arm {UPSTREAM_PARENT_VERSION!r} resolved to {_p_sha}, expected {UPSTREAM_PARENT_SHA}"
                )
        if CANARY_ANCHOR_VERSION in wt_by_label:
            _c_sha = wt_by_label[CANARY_ANCHOR_VERSION][0]
            if not _c_sha.startswith(CANARY_ANCHOR_SHA[:12]):
                raise RuntimeError(
                    f"Canary anchor {CANARY_ANCHOR_VERSION!r} resolved to {_c_sha}, expected {CANARY_ANCHOR_SHA}"
                )

        # 0. Optional real-CUDA qualification on the latest candidate arm
        qual_result: dict[str, Any] | None = None
        if args.qualify_cuda and backend == "cuda":
            cand_label = arm_specs[-1][0]
            _, cand_path = wt_by_label[cand_label]
            qual_result = run_cuda_qualification(
                py_bin=py_bin,
                repo_dir=cand_path,
                params_dir=args.params_dir,
                work_root=work_root,
                gpu_index=gpu_index,
                cuda_visible_devices=pinned_cuda_vis,
            )
            if not qual_result["ok"]:
                print("ERROR: CUDA qualification failed — aborting before spending benchmark GPU time.", file=sys.stderr)
                return 4

        # 1. Optional Canary host-qualification gate against frozen epoch anchor (v1.0.0)
        canary_gate: dict[str, Any] | None = None
        canary_raw_probes: dict[str, Any] | None = None
        if "canary" in tiers and backend == "cuda":
            c_sha, c_path = wt_by_label[CANARY_ANCHOR_VERSION]
            if not c_sha.startswith(CANARY_ANCHOR_SHA[:12]):
                raise RuntimeError(f"Canary anchor {CANARY_ANCHOR_VERSION} resolved to {c_sha}, expected {CANARY_ANCHOR_SHA}")
            print(f"[CANARY] Running frozen anchor {CANARY_ANCHOR_VERSION} ({c_sha[:8]}) ...", flush=True)
            if args.events_jsonl:
                _EVENT_SETTINGS.set((event_path, args.detailed_events, host, f"canary:{CANARY_ANCHOR_VERSION}", c_sha))
            canary_raw_probes = run_tier1_micros(
                py_bin=py_bin,
                repo_dir=c_path,
                params_dir=args.params_dir,
                work_root=work_root,
                arm_label=f"canary:{CANARY_ANCHOR_VERSION}",
                fast_kernels=True,
                arm_supports_fk=_arm_supports_fast_kernels(c_path),
                gpu_index=gpu_index,
                cuda_visible_devices=pinned_cuda_vis,
                probe_filter=CANARY_PROBE_NAMES,
            )
            cur_metrics = extract_canary_metrics({"tiers": {"canary": canary_raw_probes}})
            canary_gate = check_canary_against_ledger(
                cur_metrics, args.ledger_dir, epoch_id, CANARY_ANCHOR_VERSION, sku
            )
            canary_gate["measured"] = cur_metrics
            print(f"[CANARY] Gate status: {canary_gate['status']} | {canary_gate.get('components')}", flush=True)
            if args.abort_on_red and canary_gate["status"] in ("red", "failed"):
                print(f"ERROR: Canary gate returned {canary_gate['status'].upper()} — refusing to run on invalid/drifted host.", file=sys.stderr)
                return 5

        # 2. Expand Metal portable baseline if requested
        exec_arms: list[tuple[str, str, str, bool | None]] = []
        for label, _ref in arm_specs:
            sha, path = wt_by_label[label]
            if args.metal_baseline and backend == "metal":
                exec_arms.append((f"{label}_metal_fk_off", sha, path, False))
            fk_val: bool | None = None if label == UPSTREAM_PARENT_VERSION else True
            exec_arms.append((label, sha, path, fk_val))

        # 3. Execute requested tiers per arm and persist immutable diagnostic replicates FIRST
        all_ok = True
        if canary_gate is not None and canary_gate["status"] in ("red", "failed"):
            all_ok = False
        for label, sha, path, fk_val in exec_arms:
            if args.events_jsonl:
                _EVENT_SETTINGS.set((event_path, args.detailed_events, host, label, sha))
            supports_fk = _arm_supports_fast_kernels(path)
            supports_wu = _arm_supports_warmup(path)
            rec_tiers: dict[str, Any] = {}

            if (
                label == CANARY_ANCHOR_VERSION
                and canary_raw_probes is not None
                and canary_gate is not None
                and canary_gate["status"] in ("uncalibrated", "green")
                and args.seed_canary
            ):
                rec_tiers["canary"] = canary_raw_probes

            if "micro" in tiers:
                rec_tiers["micro"] = run_tier1_micros(
                    py_bin=py_bin,
                    repo_dir=path,
                    params_dir=args.params_dir,
                    work_root=work_root,
                    arm_label=label,
                    fast_kernels=fk_val,
                    arm_supports_fk=supports_fk,
                    gpu_index=gpu_index,
                    cuda_visible_devices=pinned_cuda_vis,
                )
                for _cn, cdata in rec_tiers["micro"].items():
                    for mkey in ("grad", "val"):
                        if mkey in cdata and not cdata[mkey].get("ok"):
                            all_ok = False

            if "campaign" in tiers:
                rec_tiers["campaign"] = run_tier2_campaigns(
                    py_bin=py_bin,
                    repo_dir=path,
                    params_dir=args.params_dir,
                    ledger_dir=args.ledger_dir,
                    work_root=work_root,
                    arm_label=label,
                    arm_supports_fk=supports_fk,
                    arm_supports_warmup=supports_wu,
                    backend=backend,
                    include_hero_extras=args.hero_extras,
                    fast_kernels_default=fk_val,
                    gpu_index=gpu_index,
                    cuda_visible_devices=pinned_cuda_vis,
                )
                for _cn, cdata in rec_tiers["campaign"].items():
                    if not cdata.get("ok"):
                        all_ok = False
                    if "prewarmed_after_design" in cdata and not cdata["prewarmed_after_design"].get("ok"):
                        all_ok = False
                    if "explicit_warmup" in cdata and not cdata["explicit_warmup"].get("ok"):
                        all_ok = False

            if "capacity" in tiers:
                rec_tiers["capacity"] = run_tier3_capacity(
                    py_bin=py_bin,
                    repo_dir=path,
                    params_dir=args.params_dir,
                    work_root=work_root,
                    arm_label=label,
                    fast_kernels=fk_val,
                    arm_supports_fk=supports_fk,
                    gpu_index=gpu_index,
                    cuda_visible_devices=pinned_cuda_vis,
                    max_rung_len=args.max_capacity_len,
                )
                for rung_rec in rec_tiers["capacity"].get("rungs", []):
                    if rung_rec.get("status") in ("timeout", "error", "killed_sigkill", "integrity_failed"):
                        all_ok = False

            arm_allocator_policy = _derive_arm_allocator_policy(
                rec_tiers,
                qual_result if label == exec_arms[-1][0] else None,
            )
            record: dict[str, Any] = {
                "schema_version": LEDGER_SCHEMA_VERSION,
                "epoch_id": epoch_id,
                "version": label,
                "git_sha": sha,
                "git_dirty": git_dirty,
                "hardware_sku": sku,
                "allocator_policy": arm_allocator_policy,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "telemetry": telemetry,
                "preflight": preflight,
                "canary_gate": canary_gate,
                "cuda_qualification": qual_result if label == exec_arms[-1][0] else None,
                "tiers": rec_tiers,
            }
            # Keep traced samples outside the normal replicate tree. Also mark
            # them explicitly for callers scanning arbitrary subdirectories.
            replicate_root = Path(args.ledger_dir)
            if args.events_jsonl:
                from benchmarks.events import SCHEMA

                replicate_root /= "diagnostics"
                record["diagnostic"] = {
                    "event_schema": SCHEMA,
                    "mode": "detailed" if args.detailed_events else "light",
                    "host": host,
                    "performance_eligible": False,
                }
            rep_path, _ = write_ledger_record(replicate_root, record, write_canonical=False)
            arm_records[label] = record
            print(f"[REPLICATE] Saved {label} -> {rep_path}", flush=True)

        # 4. Strict cross-arm 1:1 pairing verification BEFORE promoting canonical records
        pairing_summary: dict[str, dict[str, Any]] = {}
        pairing_ok = True
        parent_rec_for_pairing = arm_records.get(UPSTREAM_PARENT_VERSION)
        if parent_rec_for_pairing is None and "campaign" in tiers:
            stored_parent_path = (
                Path(args.ledger_dir) / "epochs" / epoch_id / UPSTREAM_PARENT_VERSION / f"{sku}.json"
            )
            if stored_parent_path.is_file():
                parent_rec_for_pairing = json.loads(stored_parent_path.read_text(encoding="utf-8"))
        if parent_rec_for_pairing is not None and "campaign" in tiers:
            p_camps = (parent_rec_for_pairing.get("tiers") or {}).get("campaign", {})
            for label, rec in arm_records.items():
                if label == UPSTREAM_PARENT_VERSION:
                    continue
                c_camps = rec["tiers"].get("campaign", {})
                for cname in ("pdl1_fixed", "pdl1_varlen", "il2r_medium", "pdl1_vhh"):
                    if cname in p_camps and cname in c_camps:
                        pair = verify_campaign_pairing(p_camps[cname], c_camps[cname])
                        pairing_summary[f"{label}:{cname}"] = pair
                        print(f"[PAIRING] {UPSTREAM_PARENT_VERSION} vs {label} on {cname}: paired={pair['paired']} {pair['issues']}", flush=True)
                        if not pair["paired"]:
                            pairing_ok = False

        # 5. Promote canonical ledger JSONs ONLY when ALL arms passed integrity & pairing!
        if not all_ok or not pairing_ok:
            print(
                f"ERROR: Refusing to promote canonical ledger records (all_ok={all_ok}, pairing_ok={pairing_ok}). "
                f"Replicates and failed diagnostics preserved under {args.ledger_dir}.",
                file=sys.stderr,
            )
            return 6

        if args.events_jsonl:
            print(f"[DIAGNOSTIC] Saved {args.events_jsonl} and replicates only", flush=True)
            return 0

        for label, record in arm_records.items():
            record["pairing_verification"] = {
                k.split(":", 1)[1]: v for k, v in pairing_summary.items() if k.startswith(f"{label}:")
            }
            _, canon_path = write_ledger_record(
                args.ledger_dir,
                record,
                write_canonical=True,
                preserve_canary_anchor=True,
            )
            print(f"[CANONICAL] Promoted {label} -> {canon_path}", flush=True)

        return 0
    finally:
        _EVENT_SETTINGS.reset(event_token)
        _remove_worktrees(repo_dir, worktrees, wt_root)
        shutil.rmtree(work_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
