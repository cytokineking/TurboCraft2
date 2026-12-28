#!/usr/bin/env python3
# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Interleaved A/B and thermal-stabilized benchmark harness for Apple Silicon Metal.

Runs every measurement in a fresh isolated child subprocess with hermetic env
sanitization (stripping ambient BC2_*, TC2_*, JAX_*, METALJAX_*, MLX_* unless
explicitly passed per arm), Darwin proc_pid_rusage(RUSAGE_INFO_V4) unified-memory
tracking, vm_stat pageout deltas, MLX/MetalJAX memory_stats(), and optional
METALJAX_TIMING gpu_busy/gpu_idle parsing.

Modes:
  baseline   Matched v1.2.0 small_179 (179 & 192), medium_457 (480 & 483),
             large_617 (640 & 643), grad + val.
  ablations  Single-factor interleaved A/B Metal kernel ablations:
             qkvg, pg4, haiku_ln, d16, msa_row_b1, pad_16_vs_32, mlx_cbuf_ops_mb.
  capacity   Fresh-subprocess N=640, 768, 896, 1024, 1280 grad + val footprint
             and pageout ladder.
  ab         Generic interleaved A/B comparator (A, B, A, B, ...) reporting
             median, IQR, relative delta %, ri_phys_footprint, peak_bytes_in_use,
             METALJAX_TIMING breakdown, and loss parity check.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import statistics
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmarks.spec import MICRO_CASES, MicroCaseSpec
from benchmarks.suite import (
    _IMPORT_GUARD_PREAMBLE,
    _KERNEL_TELEMETRY_SNIPPET,
    _SYNC_TREE_SNIPPET,
    _classify_capacity_failure,
    _extract_json_marker,
    _run_monitored_subprocess,
)
from benchmarks.telemetry import (
    collect_env_overrides,
    collect_host_telemetry,
    make_hermetic_env,
    parse_metaljax_timing,
    sha256_file,
    verify_loaded_metal_plugin_sha256,
)

DEFAULT_CAPACITY_LENS: tuple[int, ...] = (640, 768, 896, 1024, 1280)
ALL_ABLATIONS: tuple[str, ...] = (
    "qkvg",
    "pg4",
    "haiku_ln",
    "d16",
    "msa_row_b1",
    "pad_16_vs_32",
    "mlx_cbuf_ops_mb",
    "mlx_cbuf_profile",
)
# Known target chain lengths in BindCraft2 presets
_TARGET_LENGTHS: dict[str, int] = {
    "hPDL1": 115,
    "hIL2R": 387,
}

# Child script supporting real AF2 grad/val (including exact pad lengths such as 179/192/480/483/640/643)
# plus synthetic weight-free micro-kernel probes for D=16 TriangleAttention and B=1 MSARowAttention.
METAL_PROBE_CHILD_SCRIPT = _IMPORT_GUARD_PREAMBLE + r"""
import inspect, json, math, statistics, time
import jax
import jax.numpy as jnp
""" + _SYNC_TREE_SNIPPET + _KERNEL_TELEMETRY_SNIPPET + r"""
cfg = json.loads(sys.argv[1])
probe_kind = cfg.get("probe_kind", "af2")


def _iqr(vals):
    s = sorted(vals)
    if len(s) >= 4:
        q = statistics.quantiles(s, n=4)
        return q[2] - q[0]
    return s[-1] - s[0] if s else 0.0


def _global_norm(tree):
    leaves = [x for x in jax.tree_util.tree_leaves(tree) if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.inexact)]
    if not leaves:
        return None
    total = sum(jnp.sum(jnp.square(x.astype(jnp.float32))) for x in leaves)
    return float(jnp.sqrt(total))


def _metal_report_generic(fast_kernels, policy_attn):
    class _Shim:
        pass
    s = _Shim()
    s.fast_kernels = bool(fast_kernels)
    return inspect_kernel_execution(s, policy_attn)


def _verify_loaded_plugin_in_child(cfg, dylib_sha256):
    exp_path = cfg.get("expected_plugin_path")
    exp_sha = cfg.get("expected_plugin_sha256")
    if not exp_path:
        return False
    if not exp_sha:
        raise RuntimeError(f"expected_plugin_path={exp_path!r} set without expected_plugin_sha256")
    loaded_path = None
    try:
        ident = _backend_module("metal").metal_plugin_identity()
        loaded_path = ident.get("path")
        if not dylib_sha256:
            dylib_sha256 = ident.get("sha256")
    except Exception:
        pass
    if not dylib_sha256:
        raise RuntimeError(
            f"Loaded Metal plugin SHA-256 unavailable; cannot verify expected {exp_path} ({exp_sha})"
        )
    if str(dylib_sha256).lower() != str(exp_sha).lower():
        raise RuntimeError(
            f"Metal plugin SHA-256 mismatch! expected {exp_path} sha256={exp_sha}, "
            f"but worker loaded {loaded_path or 'unknown'} sha256={dylib_sha256}"
        )
    return True


if probe_kind in ("d16_attn", "msa_row_b1"):
    import haiku as hk
    import ml_collections
    from bindcraft.af import accel
    from bindcraft.af.alphafold.model import modules

    n_res = int(cfg["padded_len"])
    fk = bool(cfg.get("fast_kernels", True))
    rng = jax.random.PRNGKey(int(cfg.get("seed", 17)))
    gc = ml_collections.ConfigDict({
        "subbatch_size": None,
        "zero_init": False,
        "deterministic": True,
        "fast_kernels": fk,
        "attention_backend": "chunked",
        "use_remat": False,
        "bfloat16": True,
    })

    if probe_kind == "d16_attn":
        # Matches template_pair_stack TriangleAttention: num_head=4, key_dim=64, value_dim=64 -> kd=16
        c_mod = ml_collections.ConfigDict({
            "num_head": 4, "orientation": "per_row", "gating": True, "key_dim": 64, "value_dim": 64,
        })
        x0 = (jax.random.normal(rng, (n_res, n_res, 64), dtype=jnp.float32) * 0.2).astype(jnp.bfloat16)
        mask0 = jnp.ones((n_res, n_res), dtype=jnp.bfloat16)
        cot = (jax.random.normal(jax.random.PRNGKey(99), (n_res, n_res, 64), dtype=jnp.float32) * 0.05)

        @hk.transform
        def _mod(pair_act, pair_mask):
            return modules.TriangleAttention(c_mod, gc)(pair_act, pair_mask)

        with accel.fast_kernels_context(fk):
            params = _mod.init(rng, x0, mask0)
            sync_tree((params, x0, mask0, cot))

            def _loss(x):
                y = _mod.apply(params, rng, x, mask0)
                return jnp.sum(y.astype(jnp.float32) * cot)

            step_fn = jax.jit(jax.value_and_grad(_loss))
            t0 = time.perf_counter()
            l0, g0 = step_fn(x0)
            sync_tree((l0, g0))
            cold_total_s = time.perf_counter() - t0
            for _ in range(int(cfg["warmup_reps"])):
                lw, gw = step_fn(x0)
                sync_tree((lw, gw))
            samples_ms = []
            last_loss, last_gnorm = float(l0), _global_norm(g0)
            for _ in range(int(cfg["timed_reps"])):
                ts = time.perf_counter()
                lt, gt = step_fn(x0)
                sync_tree((lt, gt))
                samples_ms.append((time.perf_counter() - ts) * 1000.0)
                last_loss = float(lt)
                last_gnorm = _global_norm(gt)
    else:
        # Matches Evoformer single-seq (B=1) MSARowAttentionWithPairBias: num_head=8, key_dim=256 -> kd=32
        c_mod = ml_collections.ConfigDict({
            "num_head": 8, "orientation": "per_row", "gating": True, "key_dim": 256, "value_dim": 256,
        })
        msa0 = (jax.random.normal(rng, (1, n_res, 256), dtype=jnp.float32) * 0.2).astype(jnp.bfloat16)
        msa_mask0 = jnp.ones((1, n_res), dtype=jnp.bfloat16)
        pair0 = (jax.random.normal(jax.random.PRNGKey(23), (n_res, n_res, 128), dtype=jnp.float32) * 0.2).astype(jnp.bfloat16)
        cot = (jax.random.normal(jax.random.PRNGKey(101), (1, n_res, 256), dtype=jnp.float32) * 0.05)

        @hk.transform
        def _mod(msa_act, msa_mask, pair_act):
            return modules.MSARowAttentionWithPairBias(c_mod, gc)(msa_act, msa_mask, pair_act)

        with accel.fast_kernels_context(fk):
            params = _mod.init(rng, msa0, msa_mask0, pair0)
            sync_tree((params, msa0, msa_mask0, pair0, cot))

            def _loss(m):
                y = _mod.apply(params, rng, m, msa_mask0, pair0)
                return jnp.sum(y.astype(jnp.float32) * cot)

            step_fn = jax.jit(jax.value_and_grad(_loss))
            t0 = time.perf_counter()
            l0, g0 = step_fn(msa0)
            sync_tree((l0, g0))
            cold_total_s = time.perf_counter() - t0
            for _ in range(int(cfg["warmup_reps"])):
                lw, gw = step_fn(msa0)
                sync_tree((lw, gw))
            samples_ms = []
            last_loss, last_gnorm = float(l0), _global_norm(g0)
            for _ in range(int(cfg["timed_reps"])):
                ts = time.perf_counter()
                lt, gt = step_fn(msa0)
                sync_tree((lt, gt))
                samples_ms.append((time.perf_counter() - ts) * 1000.0)
                last_loss = float(lt)
                last_gnorm = _global_norm(gt)

    exec_attn, tri_mul_mode, metal_kernels_active, dylib_sha256, caps = _metal_report_generic(fk, "chunked")
    plugin_verified = _verify_loaded_plugin_in_child(cfg, dylib_sha256)
    mem_stats = collect_jax_memory_stats()
    med_ms = statistics.median(samples_ms)
    out = {
        "ok": True,
        "probe_kind": probe_kind,
        "mode": "grad",
        "dropout": False,
        "real_len": n_res,
        "padded_len": n_res,
        "cold_total_s": round(cold_total_s, 4),
        "warm_median_ms": round(med_ms, 3),
        "warm_iqr_ms": round(_iqr(samples_ms), 3),
        "net_compile_s": round(max(0.0, cold_total_s - med_ms / 1000.0), 4),
        "samples_ms": [round(x, 3) for x in samples_ms],
        "loss_value": last_loss,
        "grad_norm": last_gnorm,
        "cold_loss_value": float(l0),
        "cold_grad_norm": _global_norm(g0),
        "warm_loss_value": last_loss,
        "warm_grad_norm": last_gnorm,
        "warm_parity_step": int(cfg["warmup_reps"]) + int(cfg["timed_reps"]),
        "warm_parity_is_step_ge_2": (int(cfg["warmup_reps"]) + int(cfg["timed_reps"])) >= 2,
        "val_metrics": {},
        "jax_peak_vram_gib": jax_peak_gib(mem_stats),
        "jax_memory_stats": mem_stats,
        "requested_attention_backend": "chunked",
        "policy_attention_backend": "chunked",
        "executed_attention_backend": exec_attn,
        "executed_subbatch_size": None,
        "tri_mul_mode": tri_mul_mode,
        "metal_kernels_active": metal_kernels_active,
        "metal_plugin_sha256": dylib_sha256,
        "metal_plugin_path_verified": plugin_verified,
        "metal_plugin_caps": caps,
        "metal_env_overrides": collect_child_metal_env(),
        "fast_kernels": fk,
        "backend": jax.default_backend(),
    }
    print("TC2_BENCH_JSON:" + json.dumps(out), flush=True)
    raise SystemExit(0)

from bindcraft.af2 import AlphaFoldDesignModel, padded_prediction_length
from bindcraft.protein import ResidueFlags
from bindcraft.protein_preparation import initialize_design_trajectory
from bindcraft.settings import build_design_settings, read_settings

settings_dict = {
    "target": cfg["target_preset"],
    "binder_lengths": [cfg["binder_len"], cfg["binder_len"]],
    "campaign_seed": 0,
    "autotune": False,
    "desperation": False,
}
tmp_json = os.path.join(cfg["scratch_dir"], "metal_ab_settings.json")
with open(tmp_json, "w", encoding="utf-8") as fh:
    json.dump(settings_dict, fh)
resolved = read_settings(tmp_json)
design_settings = build_design_settings(resolved)
p_states, multi_chain_binders, losses = initialize_design_trajectory(
    design_settings, jax.random.PRNGKey(0)
)
real_len = sum(len(p) for p in next(iter(p_states.values())).values())

exact_pad_len = cfg.get("exact_pad_len")
bucket_size = int(cfg.get("length_bucket_size", 32))
if exact_pad_len is not None:
    # Force exact total length (e.g. 179, 192, 464, 480, 483, 624, 640, 643) by padding the
    # single designed chain directly and disabling extra bucket rounding.
    target_total = int(exact_pad_len)
    if target_total < real_len:
        raise ValueError(f"exact_pad_len={target_total} < real_len={real_len}")
    extra = target_total - real_len
    if extra > 0:
        rebuilt = {}
        for sname, comp in p_states.items():
            new_comp = {}
            padded_one = False
            for cname, prot in comp.items():
                is_design = bool(jnp.any((prot.flags & int(ResidueFlags.DESIGN)) != 0))
                if is_design and not padded_one:
                    new_comp[cname] = prot.padded_to(len(prot) + extra)
                    padded_one = True
                else:
                    new_comp[cname] = prot
            rebuilt[sname] = new_comp
        p_states = rebuilt
    bucket_size = 1

init_sig = inspect.signature(AlphaFoldDesignModel.__init__).parameters
model_kwargs = {
    "presets": (cfg["model_name"],),
    "data_dir": cfg["params_dir"],
    "num_recycle": int(cfg["num_recycle"]),
    "dropout": bool(cfg["dropout"]),
    "subbatch_size": cfg.get("subbatch_size", "auto"),
    "length_bucket_size": bucket_size,
    "attention_backend": cfg.get("attention_backend", "auto"),
    "use_cueq": False,
    "use_remat": True,
    "multi_chain_binders": multi_chain_binders,
}
if "fast_kernels" in init_sig and cfg.get("fast_kernels") is not None:
    model_kwargs["fast_kernels"] = bool(cfg["fast_kernels"])
if "is_validation" in init_sig:
    model_kwargs["is_validation"] = (cfg["mode"] == "val")

model = AlphaFoldDesignModel(**model_kwargs)
sync_tree(p_states)
sync_tree(losses)
sync_tree(getattr(model, "model_parameters", {}))
if getattr(model, "key", None) is not None:
    sync_tree(model.key)

materialize = bool(cfg.get("materialize_lazy", True))


def run_once():
    if cfg["mode"] == "grad":
        out_val = model.sequence_gradients(p_states, losses, model=cfg["model_name"])
    else:
        out_val = model.predict(p_states, model=cfg["model_name"])
    sync_tree(out_val, materialize_lazy=materialize)
    return out_val


def _extract_grad_vectors(grads, protein_states):
    import numpy as np
    from bindcraft.protein import ResidueFlags, has_residue_flag

    chain_design_masks = {}
    if isinstance(protein_states, dict):
        for comp in protein_states.values():
            if not isinstance(comp, dict):
                continue
            for cname, prot in comp.items():
                flags = getattr(prot, "flags", None)
                if flags is not None and cname not in chain_design_masks:
                    chain_design_masks[cname] = np.asarray(has_residue_flag(flags, ResidueFlags.DESIGN), dtype=bool)
    all_parts = []
    design_parts = []
    if isinstance(grads, dict):
        for cname in sorted(grads):
            arr = np.asarray(grads[cname], dtype=np.float32)
            all_parts.append(arr.reshape(-1))
            dmask = chain_design_masks.get(cname)
            if dmask is not None and dmask.shape[0] == arr.shape[0]:
                if np.any(dmask):
                    design_parts.append(arr[dmask].reshape(-1))
            elif cname == "binder" or str(cname).startswith("binder_"):
                design_parts.append(arr.reshape(-1))
    else:
        for x in jax.tree_util.tree_leaves(grads):
            if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.inexact):
                all_parts.append(np.asarray(x, dtype=np.float32).reshape(-1))
    all_vec = np.concatenate(all_parts) if all_parts else np.zeros((0,), dtype=np.float32)
    design_vec = np.concatenate(design_parts) if design_parts else np.zeros((0,), dtype=np.float32)
    return all_vec, design_vec


def _finite_float(val):
    try:
        f = float(val)
    except Exception:
        return None, True
    if not math.isfinite(f):
        return None, True
    return f, False


def extract_parity(out_val):
    import numpy as np

    parity_arrays = {}
    has_nonfinite = False
    if cfg["mode"] == "grad":
        try:
            _preds, grads, loss = out_val
            lv, bad_l = _finite_float(loss) if loss is not None else (None, False)
            has_nonfinite = has_nonfinite or bad_l
            all_vec, design_vec = _extract_grad_vectors(grads, p_states) if grads is not None else (np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32))
            if all_vec.size:
                if not np.all(np.isfinite(all_vec)):
                    has_nonfinite = True
                    gn = None
                else:
                    gn = float(np.linalg.norm(all_vec))
                parity_arrays["all_grad"] = all_vec
            else:
                gn = None
            if design_vec.size:
                if not np.all(np.isfinite(design_vec)):
                    has_nonfinite = True
                    dgn = None
                else:
                    dgn = float(np.linalg.norm(design_vec))
                parity_arrays["design_grad"] = design_vec
            else:
                dgn = None
            return lv, gn, dgn, {}, {}, has_nonfinite, parity_arrays
        except Exception:
            return None, None, None, {}, {}, True, {}
    # Unwrap dict[str, StructurePrediction] returned by model.predict().
    state_preds = out_val if isinstance(out_val, dict) else {"state_0": out_val}
    by_state = {}
    flat_metrics = {}
    try:
        for sname in sorted(state_preds):
            sp = state_preds[sname]
            m = getattr(sp, "metrics", None)
            if m is None:
                continue
            st_out = {}
            for k in ("plddt", "ptm", "iptm", "pae", "i_ptm", "i_pae"):
                v = m.get(k) if hasattr(m, "get") else None
                if v is None:
                    continue
                arr = np.asarray(v, dtype=np.float32)
                if not np.all(np.isfinite(arr)):
                    has_nonfinite = True
                    st_out[k] = None
                else:
                    st_out[k] = float(np.mean(arr))
                if k in ("plddt", "pae", "ptm", "iptm"):
                    parity_arrays[f"{sname}__{k}"] = arr
            if st_out:
                by_state[sname] = st_out
        if by_state:
            primary_key = "complex" if "complex" in by_state else next(iter(by_state))
            flat_metrics = dict(by_state[primary_key])
    except Exception:
        has_nonfinite = True
    return None, None, None, flat_metrics, by_state, has_nonfinite, parity_arrays


t0 = time.perf_counter()
out0 = run_once()
cold_total_s = time.perf_counter() - t0
cold_loss_val, cold_grad_norm, cold_design_grad_norm, cold_val_metrics, cold_val_metrics_by_state, cold_has_nonfinite, cold_parity_arrays = extract_parity(out0)
del out0

step_idx = 0
for _ in range(int(cfg["warmup_reps"])):
    step_idx += 1
    out_w = run_once()
    del out_w

samples_ms = []
warm_loss_val = cold_loss_val
warm_grad_norm = cold_grad_norm
warm_design_grad_norm = cold_design_grad_norm
warm_val_metrics = cold_val_metrics
warm_val_metrics_by_state = cold_val_metrics_by_state
warm_has_nonfinite = cold_has_nonfinite
warm_parity_arrays = {}
warm_parity_step = 0
n_timed = int(cfg["timed_reps"])
for t_idx in range(n_timed):
    step_idx += 1
    ts = time.perf_counter()
    out_t = run_once()
    samples_ms.append((time.perf_counter() - ts) * 1000.0)
    if t_idx == n_timed - 1:
        warm_loss_val, warm_grad_norm, warm_design_grad_norm, warm_val_metrics, warm_val_metrics_by_state, warm_has_nonfinite, warm_parity_arrays = extract_parity(out_t)
        warm_parity_step = step_idx
    del out_t

parity_npz_path = cfg.get("parity_npz_path")
npz_payload = {}
for k, v in cold_parity_arrays.items():
    npz_payload[f"cold__{k}"] = v
    npz_payload[k] = v  # legacy alias
for k, v in warm_parity_arrays.items():
    npz_payload[f"warm__{k}"] = v
if parity_npz_path and npz_payload:
    import numpy as np
    np.savez(parity_npz_path, **npz_payload)
else:
    parity_npz_path = None

med_ms = statistics.median(samples_ms)
state_len = sum(len(p) for p in next(iter(p_states.values())).values())
try:
    from bindcraft.af2 import pad_design_chains
    _padded_st = pad_design_chains(p_states, getattr(model, "length_bucket_size", bucket_size), getattr(model, "target_pad_length", 0))
    grad_padded_len = sum(len(p) for p in next(iter(_padded_st.values())).values())
except Exception:
    grad_padded_len = padded_prediction_length(state_len, bucket_size)
val_padded_len = padded_prediction_length(state_len, bucket_size)

shape_sb = getattr(model, "shape_subbatch_size", None)
exec_sb = next(iter(shape_sb.values())) if (isinstance(shape_sb, dict) and shape_sb) else getattr(model, "last_subbatch_size", None)
policy_attn = getattr(model, "last_attention_backend", getattr(model, "attention_backend", "unknown"))
requested_attn = getattr(model, "requested_attention_backend", "auto")
exec_attn, tri_mul_mode, metal_kernels_active, dylib_sha256, caps = inspect_kernel_execution(model, policy_attn)
plugin_verified = _verify_loaded_plugin_in_child(cfg, dylib_sha256)
mem_stats = collect_jax_memory_stats()

out = {
    "ok": True,
    "probe_kind": "af2",
    "mode": cfg["mode"],
    "model_name": cfg["model_name"],
    "dropout": bool(cfg["dropout"]),
    "real_len": int(real_len),
    "padded_len": int(grad_padded_len if cfg["mode"] == "grad" else val_padded_len),
    "length_bucket_size": int(getattr(model, "length_bucket_size", bucket_size)),
    "cold_total_s": round(cold_total_s, 4),
    "warm_median_ms": round(med_ms, 3),
    "warm_iqr_ms": round(_iqr(samples_ms), 3),
    "net_compile_s": round(max(0.0, cold_total_s - med_ms / 1000.0), 4),
    "samples_ms": [round(x, 3) for x in samples_ms],
    "loss_value": cold_loss_val,
    "grad_norm": cold_grad_norm,
    "design_grad_norm": cold_design_grad_norm,
    "val_metrics": cold_val_metrics,
    "val_metrics_by_state": cold_val_metrics_by_state,
    "parity_has_nonfinite": bool(cold_has_nonfinite or warm_has_nonfinite),
    "cold_loss_value": cold_loss_val,
    "cold_grad_norm": cold_grad_norm,
    "cold_design_grad_norm": cold_design_grad_norm,
    "cold_val_metrics": cold_val_metrics,
    "cold_val_metrics_by_state": cold_val_metrics_by_state,
    "cold_parity_has_nonfinite": bool(cold_has_nonfinite),
    "warm_loss_value": warm_loss_val,
    "warm_grad_norm": warm_grad_norm,
    "warm_design_grad_norm": warm_design_grad_norm,
    "warm_val_metrics": warm_val_metrics,
    "warm_val_metrics_by_state": warm_val_metrics_by_state,
    "warm_parity_has_nonfinite": bool(warm_has_nonfinite),
    "warm_parity_step": int(warm_parity_step),
    "warm_parity_is_step_ge_2": bool(warm_parity_step >= 2),
    "parity_npz_path": parity_npz_path,
    "jax_peak_vram_gib": jax_peak_gib(mem_stats),
    "jax_memory_stats": mem_stats,
    "requested_attention_backend": requested_attn,
    "policy_attention_backend": policy_attn,
    "executed_attention_backend": exec_attn,
    "executed_subbatch_size": exec_sb,
    "tri_mul_mode": tri_mul_mode,
    "metal_kernels_active": metal_kernels_active,
    "metal_plugin_sha256": dylib_sha256,
    "metal_plugin_path_verified": plugin_verified,
    "metal_plugin_caps": caps,
    "metal_env_overrides": collect_child_metal_env(),
    "fast_kernels": bool(getattr(model, "fast_kernels", False)),
    "backend": jax.default_backend(),
    "effective_allocator": os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR") or "default",
}
print("TC2_BENCH_JSON:" + json.dumps(out), flush=True)
"""


@dataclass(frozen=True)
class ArmSpec:
    label: str
    env: dict[str, str] = field(default_factory=dict)
    repo_dir: str | None = None
    fast_kernels: bool = True
    length_bucket_size: int = 32
    exact_pad_len: int | None = None
    attention_backend: str = "auto"
    subbatch_size: int | None | str = "auto"


@dataclass(frozen=True)
class CaseSpec:
    name: str
    target_preset: str
    binder_len: int
    exact_pad_len: int | None = None
    probe_kind: str = "af2"
    grad_model: str = "model_1_multimer_v3"
    grad_recycles: int = 1
    val_model: str = "model_4_multimer_v3"
    val_recycles: int = 3
    dropout: bool = False


def parse_arm_spec(spec: str) -> ArmSpec:
    """Parse `label` or `label:KEY=VAL,KEY2=VAL2` into an ArmSpec."""
    raw = spec.strip()
    if not raw:
        raise ValueError("Empty arm specification")
    if ":" not in raw:
        return ArmSpec(label=raw)
    label, kv_str = raw.split(":", 1)
    label = label.strip()
    if not label:
        raise ValueError(f"Missing arm label in {spec!r}")
    env: dict[str, str] = {}
    if kv_str.strip():
        for pair in kv_str.split(","):
            tok = pair.strip()
            if not tok:
                continue
            if "=" not in tok:
                raise ValueError(f"Expected KEY=VAL in arm spec {spec!r}, got {tok!r}")
            k, v = tok.split("=", 1)
            k = k.strip()
            if not k:
                raise ValueError(f"Empty env key in arm spec {spec!r}")
            env[k] = v.strip()
    return ArmSpec(label=label, env=env)


def _stats(vals: list[float]) -> dict[str, float | int | None]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return {"n": 0, "median": None, "iqr": None, "min": None, "max": None}
    s = sorted(clean)
    if len(s) >= 4:
        q = statistics.quantiles(s, n=4)
        iqr = q[2] - q[0]
    else:
        iqr = s[-1] - s[0]
    return {
        "n": len(s),
        "median": round(statistics.median(s), 4),
        "iqr": round(iqr, 4),
        "min": round(s[0], 4),
        "max": round(s[-1], 4),
    }


GM7_LENGTHS: tuple[int, ...] = (200, 300, 400, 500, 600, 700, 800)


def build_gm7_cases() -> list[CaseSpec]:
    """Build GM7 benchmark suite (L in {200, 300, 400, 500, 600, 700, 800}, exact padded lengths)."""
    return [
        CaseSpec("gm7_200", "hPDL1", 85, exact_pad_len=200),
        CaseSpec("gm7_300", "hPDL1", 185, exact_pad_len=300),
        CaseSpec("gm7_400", "hPDL1", 285, exact_pad_len=400),
        CaseSpec("gm7_500", "hIL2R", 113, exact_pad_len=500),
        CaseSpec("gm7_600", "hIL2R", 213, exact_pad_len=600),
        CaseSpec("gm7_700", "hIL2R", 313, exact_pad_len=700),
        CaseSpec("gm7_800", "hIL2R", 413, exact_pad_len=800),
    ]


def build_dropout_cases() -> list[CaseSpec]:
    """Explicit dropout=True companions for the micro cases."""
    return [
        CaseSpec("small_179_drop", "hPDL1", 64, dropout=True),
        CaseSpec("medium_457_drop", "hIL2R", 70, dropout=True),
        CaseSpec("large_617_drop", "hIL2R", 230, dropout=True),
    ]


def _all_named_cases() -> dict[str, CaseSpec]:
    out = {c.name: CaseSpec(c.name, c.target_preset, c.binder_len, dropout=False) for c in MICRO_CASES}
    for c in build_dropout_cases():
        out[c.name] = c
    for c in build_gm7_cases():
        out[c.name] = c
    return out


def _find_case(name: str) -> CaseSpec:
    token = name.strip()
    reg = _all_named_cases()
    if token in reg:
        return reg[token]
    if token.isdigit() and f"gm7_{token}" in reg:
        return reg[f"gm7_{token}"]
    choices = ", ".join(sorted(reg))
    raise ValueError(f"Unknown case {name!r}; expected one of: {choices}")


def resolve_selected_cases(*, suite: str, cases_csv: str, single_case: str) -> list[CaseSpec]:
    """Resolve CLI --suite / --cases / --case into an ordered list of CaseSpecs."""
    if cases_csv.strip():
        return [_find_case(tok) for tok in cases_csv.split(",") if tok.strip()]
    su = suite.strip().lower()
    if su == "gm7":
        return build_gm7_cases()
    if su == "dropout":
        return build_dropout_cases()
    if su == "micro":
        return [CaseSpec(c.name, c.target_preset, c.binder_len, dropout=False) for c in MICRO_CASES]
    return [_find_case(single_case)]


def _find_micro_case(name: str) -> MicroCaseSpec:
    for c in MICRO_CASES:
        if c.name == name:
            return c
    choices = ", ".join(c.name for c in MICRO_CASES)
    raise ValueError(f"Unknown case {name!r}; expected one of: {choices}")


def _resolve_params_dir(raw: str | None) -> str:
    if raw:
        return raw
    env_p = os.environ.get("BINDCRAFT_AF2_PARAMS", "").strip()
    if env_p:
        return env_p
    repo_root = Path(__file__).resolve().parent.parent
    for candidate in (
        repo_root / "params",
        repo_root / "bindcraft" / "weights" / "alphafold",
    ):
        if candidate.is_dir():
            return str(candidate)
    return ""


def _effective_n_for_cooldown(case: CaseSpec, arm: ArmSpec) -> int:
    if arm.exact_pad_len is not None:
        return int(arm.exact_pad_len)
    if case.exact_pad_len is not None:
        return int(case.exact_pad_len)
    base = _TARGET_LENGTHS.get(case.target_preset, 0)
    return base + case.binder_len if base else case.binder_len


def _run_probe(
    *,
    py_bin: str,
    default_repo_dir: str,
    params_dir: str,
    work_root: str,
    case: CaseSpec,
    mode: str,
    arm: ArmSpec,
    warmup_reps: int,
    timed_reps: int,
    timeout_s: float,
    enable_timing: bool,
    materialize_lazy: bool = True,
) -> dict[str, Any]:
    repo_dir = os.path.realpath(arm.repo_dir or default_repo_dir)
    iso_dir = tempfile.mkdtemp(prefix=f"mab_{arm.label}_{case.name}_{mode}_", dir=work_root)
    try:
        extra_env = dict(arm.env)
        if enable_timing:
            extra_env.setdefault("METALJAX_TIMING", "1")
        exp_plugin_path: str | None = None
        exp_plugin_sha: str | None = None
        if "METALJAX_PLUGIN_PATH" in extra_env and extra_env["METALJAX_PLUGIN_PATH"].strip():
            exp_plugin_path = os.path.realpath(extra_env["METALJAX_PLUGIN_PATH"].strip())
            if not os.path.isfile(exp_plugin_path):
                raise RuntimeError(f"Arm {arm.label!r} METALJAX_PLUGIN_PATH does not exist: {exp_plugin_path!r}")
            exp_plugin_sha = sha256_file(exp_plugin_path)
            extra_env["METALJAX_PLUGIN_PATH"] = exp_plugin_path
        env, _ = make_hermetic_env(
            repo_dir=repo_dir,
            params_dir=params_dir or iso_dir,
            isolation_root=iso_dir,
            extra_env=extra_env,
        )
        cfg = {
            "parity_npz_path": os.path.join(work_root, f"parity_{os.path.basename(iso_dir)}.npz"),
            "probe_kind": case.probe_kind,
            "target_preset": case.target_preset,
            "binder_len": case.binder_len,
            "exact_pad_len": arm.exact_pad_len if arm.exact_pad_len is not None else case.exact_pad_len,
            "padded_len": case.exact_pad_len if case.exact_pad_len is not None else case.binder_len,
            "length_bucket_size": arm.length_bucket_size,
            "mode": mode,
            "model_name": case.grad_model if mode == "grad" else case.val_model,
            "num_recycle": case.grad_recycles if mode == "grad" else case.val_recycles,
            "dropout": case.dropout,
            "subbatch_size": arm.subbatch_size,
            "attention_backend": arm.attention_backend,
            "params_dir": os.path.realpath(params_dir) if params_dir else "",
            "warmup_reps": int(warmup_reps),
            "timed_reps": int(timed_reps),
            "scratch_dir": iso_dir,
            "fast_kernels": bool(arm.fast_kernels),
            "materialize_lazy": bool(materialize_lazy),
            "expected_plugin_path": exp_plugin_path,
            "expected_plugin_sha256": exp_plugin_sha,
        }
        res = _run_monitored_subprocess(
            cmd=[py_bin, "-c", METAL_PROBE_CHILD_SCRIPT, json.dumps(cfg)],
            cwd=repo_dir,
            env=env,
            timeout_s=timeout_s,
            gpu_index=0,
        )
        telem = res["gpu_telemetry"]
        timing = parse_metaljax_timing(res["stdout"])
        parsed = _extract_json_marker(res["stdout"])
        if res["returncode"] != 0 or res["timed_out"] or parsed is None:
            status, failed_alloc_gib = _classify_capacity_failure(
                res["stdout"], res["returncode"], res["timed_out"]
            )
            return {
                "ok": False,
                "status": status,
                "arm": arm.label,
                "case": case.name,
                "mode": mode,
                "returncode": res["returncode"],
                "timed_out": res["timed_out"],
                "failed_alloc_gib": failed_alloc_gib,
                "wall_s": res["wall_s"],
                "metal_peak_phys_footprint_gib": telem.get("peak_phys_footprint_gib"),
                "macos_pageouts_delta": telem.get("macos_pageouts_delta"),
                "metal_env_overrides": collect_env_overrides(env),
                "metaljax_timing": timing,
                "error_tail": res["stdout"][-1500:],
                "gpu_telemetry": telem,
            }
        if exp_plugin_path is not None:
            verify_loaded_metal_plugin_sha256(exp_plugin_path, parsed.get("metal_plugin_sha256"))
        parsed["arm"] = arm.label
        parsed["case"] = case.name
        parsed["process_wall_s"] = res["wall_s"]
        parsed["metal_peak_phys_footprint_gib"] = telem.get("peak_phys_footprint_gib")
        parsed["macos_pageouts_delta"] = telem.get("macos_pageouts_delta")
        parsed["metaljax_timing"] = timing
        parsed["gpu_telemetry"] = telem
        return parsed
    finally:
        shutil.rmtree(iso_dir, ignore_errors=True)


_PRIMARY_AF2_TIMING_FNS: tuple[str, ...] = (
    "jit_sequence_design_loss",
    "jit_predict_complex_arrays",
)


def _entry_runtime_ms(entry: dict[str, Any]) -> float:
    for key in ("run_ms", "run", "wall_ms", "eval_ms", "eval"):
        val = entry.get(key)
        if val is not None:
            try:
                return float(val)
            except (TypeError, ValueError):
                continue
    return -1.0


def _select_primary_timing_entry(timing: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(timing, dict):
        return None
    for list_key in ("call_entries", "entries"):
        entries = timing.get(list_key)
        if not isinstance(entries, list) or not entries:
            continue
        fn_entries = [e for e in entries if isinstance(e, dict) and e.get("fn")]
        if not fn_entries:
            continue
        primary = [
            e for e in fn_entries
            if any(tok in str(e.get("fn", "")) for tok in _PRIMARY_AF2_TIMING_FNS)
        ]
        if primary:
            return primary[-1]
        return max(fn_entries, key=_entry_runtime_ms)
    last = timing.get("last")
    return last if isinstance(last, dict) else None


def _summarize_timing_runs(runs: list[dict[str, Any]]) -> dict[str, Any] | None:
    selected = [
        entry
        for entry in (
            _select_primary_timing_entry(r.get("metaljax_timing"))
            for r in runs
        )
        if isinstance(entry, dict)
    ]
    if not selected:
        return None
    out: dict[str, Any] = {}
    for key in (
        "dispatches",
        "cbufs",
        "empty_cbufs",
        "gpu_busy_ms",
        "gpu_idle_ms",
        "gap_ms",
        "queue_ms",
        "wall_ms",
        "gpu_busy_pct",
        "lock",
        "lock_ms",
        "tape",
        "tape_ms",
        "run",
        "run_ms",
        "eval",
        "eval_ms",
        "foot_mb",
        "peak_foot_mb",
        "slice_update_donated",
        "slice_update_copied",
    ):
        vals = [float(x[key]) for x in selected if x.get(key) is not None]
        if vals:
            out[f"{key}_median"] = round(statistics.median(vals), 3)
    return out


def _vector_cosine(a: Any, b: Any) -> float | None:
    import numpy as np

    aa = np.asarray(a, dtype=np.float64).reshape(-1)
    bb = np.asarray(b, dtype=np.float64).reshape(-1)
    if aa.shape != bb.shape or aa.size == 0:
        return None
    if not (np.all(np.isfinite(aa)) and np.all(np.isfinite(bb))):
        return float("nan")
    na = float(np.linalg.norm(aa))
    nb = float(np.linalg.norm(bb))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(aa, bb) / (na * nb))


def _load_run_parity_npz(run: dict[str, Any]) -> dict[str, Any] | None:
    import numpy as np

    path = run.get("parity_npz_path")
    if path and os.path.isfile(path):
        try:
            with np.load(path, allow_pickle=False) as archive:
                return {k: np.asarray(archive[k]) for k in archive.files}
        except Exception:
            return None
    return None


def _compare_pair_arrays(
    run_a: dict[str, Any],
    run_b: dict[str, Any],
    mode: str,
    stage: str,
) -> dict[str, Any]:
    """Compare one exact pair of runs (cross-arm or within-arm consistency) for a stage."""
    import numpy as np

    def _field(run: dict[str, Any], base_key: str) -> Any:
        pref = f"{stage}_{base_key}"
        if pref in run:
            return run.get(pref)
        return run.get(base_key) if stage == "cold" else None

    if bool(_field(run_a, "parity_has_nonfinite")) or bool(_field(run_b, "parity_has_nonfinite")):
        return {"status": "mismatch", "reason": "nonfinite_parity_value"}
    arr_a = _extract_stage_arrays(_load_run_parity_npz(run_a), stage)
    arr_b = _extract_stage_arrays(_load_run_parity_npz(run_b), stage)
    if mode == "grad":
        la_v, lb_v = _field(run_a, "loss_value"), _field(run_b, "loss_value")
        if la_v is None or lb_v is None:
            return {"status": "unavailable", "reason": "missing_loss_values"}
        ma, mb = float(la_v), float(lb_v)
        if not (math.isfinite(ma) and math.isfinite(mb)):
            return {"status": "mismatch", "reason": "nonfinite_loss"}
        abs_diff = abs(mb - ma)
        rel_diff = abs_diff / max(abs(ma), 1e-12)
        ga_v, gb_v = _field(run_a, "grad_norm"), _field(run_b, "grad_norm")
        gn_rel = None
        if ga_v is not None and gb_v is not None:
            gma, gmb = float(ga_v), float(gb_v)
            if not (math.isfinite(gma) and math.isfinite(gmb)):
                return {"status": "mismatch", "reason": "nonfinite_grad_norm"}
            gn_rel = round(abs(gmb - gma) / max(abs(gma), 1e-12), 6)
        dga_v, dgb_v = _field(run_a, "design_grad_norm"), _field(run_b, "design_grad_norm")
        design_gn_rel = None
        design_gma = design_gmb = None
        if dga_v is not None and dgb_v is not None:
            design_gma, design_gmb = float(dga_v), float(dgb_v)
            if not (math.isfinite(design_gma) and math.isfinite(design_gmb)):
                return {"status": "mismatch", "reason": "nonfinite_design_grad_norm"}
            design_gn_rel = round(abs(design_gmb - design_gma) / max(abs(design_gma), 1e-12), 6)
        design_cos = None
        all_cos = None
        if arr_a and arr_b:
            if "design_grad" in arr_a and "design_grad" in arr_b:
                design_cos = _vector_cosine(arr_a["design_grad"], arr_b["design_grad"])
            if "all_grad" in arr_a and "all_grad" in arr_b:
                all_cos = _vector_cosine(arr_a["all_grad"], arr_b["all_grad"])
        if (design_cos is not None and not math.isfinite(design_cos)) or (all_cos is not None and not math.isfinite(all_cos)):
            return {"status": "mismatch", "reason": "nonfinite_grad_vector"}
        if arr_a and arr_b and design_cos is None and all_cos is None:
            return {"status": "unavailable", "reason": "missing_grad_arrays"}
        if gn_rel is None and design_gn_rel is None and design_cos is None:
            return {"status": "unavailable", "reason": "missing_grad_evidence"}
        parity_ok = (
            abs_diff <= max(1e-2, 5e-2 * abs(ma))
            and (gn_rel is None or gn_rel <= 0.10)
            and (design_gn_rel is None or design_gn_rel <= 0.10)
            and (design_cos is None or design_cos >= 0.99)
        )
        return {
            "status": "ok" if parity_ok else "mismatch",
            "loss_a": round(ma, 6),
            "loss_b": round(mb, 6),
            "abs_diff": round(abs_diff, 6),
            "rel_diff": round(rel_diff, 6),
            "grad_norm_rel_diff": gn_rel,
            "design_grad_norm_a": round(design_gma, 6) if design_gma is not None else None,
            "design_grad_norm_b": round(design_gmb, 6) if design_gmb is not None else None,
            "design_grad_norm_rel_diff": design_gn_rel,
            "design_grad_cosine": round(design_cos, 6) if design_cos is not None else None,
            "all_grad_cosine": round(all_cos, 6) if all_cos is not None else None,
        }

    def _state_map_one(r: dict[str, Any]) -> dict[str, dict[str, Any]]:
        by_state = _field(r, "val_metrics_by_state")
        flat_m = _field(r, "val_metrics")
        if isinstance(by_state, dict) and by_state:
            return {st: m for st, m in by_state.items() if isinstance(m, dict)}
        if isinstance(flat_m, dict) and flat_m:
            return {"state_0": flat_m}
        return {}

    ga_m = _state_map_one(run_a)
    gb_m = _state_map_one(run_b)
    common_states = sorted(set(ga_m) & set(gb_m))
    if not common_states:
        return {"status": "unavailable", "reason": "missing_val_metrics"}

    max_abs = 0.0
    nonfinite_seen = False
    by_state_diffs: dict[str, dict[str, dict[str, float]]] = {}
    flat_diffs: dict[str, dict[str, float]] = {}
    for st in common_states:
        keys = sorted(set(ga_m[st].keys()) & set(gb_m[st].keys()))
        st_diffs: dict[str, dict[str, float]] = {}
        for k in keys:
            raw_va, raw_vb = ga_m[st][k], gb_m[st][k]
            if raw_va is None or raw_vb is None or not (math.isfinite(float(raw_va)) and math.isfinite(float(raw_vb))):
                nonfinite_seen = True
                continue
            va, vb = float(raw_va), float(raw_vb)
            d = abs(vb - va)
            if not math.isfinite(d):
                nonfinite_seen = True
                continue
            if d > max_abs:
                max_abs = d
            st_diffs[k] = {"a": round(va, 5), "b": round(vb, 5), "abs_diff": round(d, 5)}
        by_state_diffs[st] = st_diffs
        if not flat_diffs:
            flat_diffs = st_diffs

    array_diffs: dict[str, dict[str, Any]] = {}
    if arr_a and arr_b:
        for key in sorted(set(arr_a) & set(arr_b)):
            xa = np.asarray(arr_a[key], dtype=np.float64)
            xb = np.asarray(arr_b[key], dtype=np.float64)
            if xa.shape != xb.shape or not (np.all(np.isfinite(xa)) and np.all(np.isfinite(xb))):
                nonfinite_seen = True
                array_diffs[key] = {"status": "mismatch", "reason": "shape_or_nonfinite"}
                continue
            diff = np.abs(xb - xa)
            elem_max = float(np.max(diff)) if diff.size else 0.0
            elem_mae = float(np.mean(diff)) if diff.size else 0.0
            metric_tol = 0.05 if key.endswith(("__plddt", "__ptm", "__iptm")) else 2.0
            if not (math.isfinite(elem_max) and math.isfinite(elem_mae)):
                nonfinite_seen = True
            array_diffs[key] = {
                "max_abs_diff": round(elem_max, 5),
                "mae": round(elem_mae, 5),
                "ok": elem_max <= metric_tol,
            }

    if not any(by_state_diffs.values()) and not array_diffs:
        return {"status": "unavailable", "reason": "no_shared_val_metrics"}
    if nonfinite_seen:
        return {
            "status": "mismatch",
            "reason": "nonfinite_or_shape_mismatch",
            "max_abs_diff": None,
            "metrics": flat_diffs,
            "by_state": by_state_diffs,
            "array_diffs": array_diffs,
        }
    arrays_ok = all(bool(v.get("ok", False)) for v in array_diffs.values()) if array_diffs else True
    return {
        "status": "ok" if (max_abs <= 0.05 and arrays_ok) else "mismatch",
        "max_abs_diff": round(max_abs, 5),
        "metrics": flat_diffs,
        "by_state": by_state_diffs,
        "array_diffs": array_diffs,
    }


def _extract_stage_arrays(arr: dict[str, Any] | None, stage: str) -> dict[str, Any] | None:
    if not arr:
        return None
    prefix = f"{stage}__"
    scoped = {k[len(prefix):]: v for k, v in arr.items() if k.startswith(prefix)}
    if scoped:
        return scoped
    if stage == "cold":
        return {k: v for k, v in arr.items() if not k.startswith(("cold__", "warm__"))}
    return None


def _compare_stage_parity(
    runs_a: list[dict[str, Any]],
    runs_b: list[dict[str, Any]],
    mode: str,
    stage: str,
) -> dict[str, Any]:
    """Compare ALL cross-arm run pairs (A1 vs B1, A2 vs B2, ...) AND within-arm consistency (A1 vs A2, B1 vs B2)."""
    ok_a = [r for r in runs_a if r.get("ok")]
    ok_b = [r for r in runs_b if r.get("ok")]
    if not ok_a or not ok_b:
        return {"status": "unavailable", "reason": "missing_ok_runs", "stage": stage}

    cross_checks: list[dict[str, Any]] = []
    n_pairs = min(len(ok_a), len(ok_b))
    for i in range(n_pairs):
        chk = _compare_pair_arrays(ok_a[i], ok_b[i], mode, stage)
        chk["pair"] = f"A{i + 1}_vs_B{i + 1}"
        cross_checks.append(chk)

    within_checks: list[dict[str, Any]] = []
    for arm_tag, arm_runs in (("A", ok_a), ("B", ok_b)):
        for i in range(1, len(arm_runs)):
            chk = _compare_pair_arrays(arm_runs[0], arm_runs[i], mode, stage)
            chk["pair"] = f"{arm_tag}1_vs_{arm_tag}{i + 1}"
            within_checks.append(chk)

    all_checks = [*cross_checks, *within_checks]
    statuses = [c["status"] for c in all_checks]
    if "mismatch" in statuses or len(ok_a) != len(ok_b):
        eff_status = "mismatch"
    elif statuses and all(s == "ok" for s in statuses):
        eff_status = "ok"
    else:
        eff_status = "unavailable"

    primary = dict(cross_checks[0])
    primary.pop("pair", None)
    primary["stage"] = stage
    primary["status"] = eff_status
    primary["pair_checks"] = cross_checks
    primary["within_arm_checks"] = within_checks
    return primary


def _compare_loss_parity(runs_a: list[dict[str, Any]], runs_b: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    """Compare loss/grad (or val metrics) parity on BOTH cold call (step 0) AND warm call (step >= 2)."""
    cold = _compare_stage_parity(runs_a, runs_b, mode, "cold")
    ok_a = [r for r in runs_a if r.get("ok")]
    ok_b = [r for r in runs_b if r.get("ok")]
    has_warm = any("warm_loss_value" in r or "warm_val_metrics" in r for r in (*ok_a, *ok_b))
    warm = _compare_stage_parity(runs_a, runs_b, mode, "warm") if has_warm else None
    steps_a = [r.get("warm_parity_step") for r in ok_a]
    steps_b = [r.get("warm_parity_step") for r in ok_b]
    all_steps = [*steps_a, *steps_b]
    warm_step_ge_2 = bool(
        ok_a and ok_b
        and all(s is not None and int(s) >= 2 for s in all_steps)
        and len({int(s) for s in all_steps}) == 1
    )
    if warm is None:
        overall_status = cold["status"]
    elif cold["status"] == "mismatch" or warm["status"] == "mismatch":
        overall_status = "mismatch"
    elif cold["status"] == "ok" and warm["status"] == "ok":
        overall_status = "ok"
    else:
        overall_status = "unavailable"
    out = dict(cold)
    out.pop("stage", None)
    out["status"] = overall_status
    out["cold_parity"] = cold
    if warm is not None:
        out["warm_parity"] = warm
        out["warm_parity_step_a"] = steps_a[0] if steps_a else None
        out["warm_parity_step_b"] = steps_b[0] if steps_b else None
        out["warm_parity_steps_a"] = steps_a
        out["warm_parity_steps_b"] = steps_b
        out["warm_parity_step_ge_2"] = warm_step_ge_2
    return out


def _ols_linear_slope(vals: list[float]) -> float | None:
    """Ordinary least squares slope (ms per run index) over ordered run timings."""
    n = len(vals)
    if n < 2:
        return None
    x_mean = (n - 1) / 2.0
    y_mean = sum(vals) / n
    num = sum((i - x_mean) * (y - y_mean) for i, y in enumerate(vals))
    den = sum((i - x_mean) ** 2 for i in range(n))
    return round(num / den, 4) if den > 0 else None


def _compute_paired_and_drift(
    ordered_runs: list[tuple[str, dict[str, Any]]],
    schedule: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    paired_deltas: list[dict[str, Any]] = []
    drift_blocks: list[dict[str, Any]] = []
    block_size = 4 if schedule == "abba" else 2
    for b_idx in range(0, len(ordered_runs), block_size):
        chunk = ordered_runs[b_idx : b_idx + block_size]
        if len(chunk) < block_size:
            continue
        tags = [t for t, _r in chunk]
        if not all(r.get("ok") and r.get("warm_median_ms") is not None for _t, r in chunk):
            continue
        ms_vals = [float(r["warm_median_ms"]) for _t, r in chunk]
        if schedule == "abba" and tags == ["A", "B", "B", "A"]:
            a1, b1, b2, a2 = ms_vals
            a_mean = 0.5 * (a1 + a2)
            b_mean = 0.5 * (b1 + b2)
            delta_ms = b_mean - a_mean
            rel_pct = (delta_ms / a_mean) * 100.0 if a_mean > 0 else None
            spd = (a_mean / b_mean) if b_mean > 0 else None
            slope = _ols_linear_slope(ms_vals)
            base_ref = a_mean if a_mean > 0 else 1.0
            paired_deltas.append({
                "block": (b_idx // block_size) + 1,
                "a1_ms": round(a1, 3),
                "b1_ms": round(b1, 3),
                "b2_ms": round(b2, 3),
                "a2_ms": round(a2, 3),
                "a_mean_ms": round(a_mean, 3),
                "b_mean_ms": round(b_mean, 3),
                "delta_ms_b_minus_a": round(delta_ms, 3),
                "relative_delta_pct": round(rel_pct, 2) if rel_pct is not None else None,
                "speedup_a_over_b": round(spd, 4) if spd is not None else None,
            })
            drift_blocks.append({
                "block": (b_idx // block_size) + 1,
                "a2_minus_a1_ms": round(a2 - a1, 3),
                "b2_minus_b1_ms": round(b2 - b1, 3),
                "a2_minus_a1_pct": round(((a2 - a1) / a1) * 100.0, 2) if a1 > 0 else None,
                "b2_minus_b1_pct": round(((b2 - b1) / b1) * 100.0, 2) if b1 > 0 else None,
                "linear_slope_ms_per_run": slope,
                "linear_slope_pct_per_run": round((slope / base_ref) * 100.0, 3) if slope is not None else None,
            })
        elif schedule == "ab" and tags == ["A", "B"]:
            a1, b1 = ms_vals
            paired_deltas.append({
                "block": (b_idx // block_size) + 1,
                "a_ms": round(a1, 3),
                "b_ms": round(b1, 3),
                "delta_ms_b_minus_a": round(b1 - a1, 3),
                "relative_delta_pct": round(((b1 - a1) / a1) * 100.0, 2) if a1 > 0 else None,
                "speedup_a_over_b": round(a1 / b1, 4) if b1 > 0 else None,
            })

    all_ok_ms = [float(r["warm_median_ms"]) for _t, r in ordered_runs if r.get("ok") and r.get("warm_median_ms") is not None]
    a_drifts = [d["a2_minus_a1_ms"] for d in drift_blocks if d.get("a2_minus_a1_ms") is not None]
    b_drifts = [d["b2_minus_b1_ms"] for d in drift_blocks if d.get("b2_minus_b1_ms") is not None]
    drift_summary: dict[str, Any] = {
        "blocks": drift_blocks,
        "a2_minus_a1_ms_median": round(statistics.median(a_drifts), 3) if a_drifts else None,
        "b2_minus_b1_ms_median": round(statistics.median(b_drifts), 3) if b_drifts else None,
        "overall_linear_slope_ms_per_run": _ols_linear_slope(all_ok_ms),
    }
    return paired_deltas, drift_summary


def _check_pageout_gate(runs: list[dict[str, Any]]) -> dict[str, Any]:
    if sys.platform != "darwin":
        return {"checked": False, "ok": True, "violations": []}
    violations = []
    for idx, r in enumerate(runs):
        d = r.get("macos_pageouts_delta")
        if d is None or int(d) != 0:
            violations.append({
                "index": idx,
                "arm": r.get("arm"),
                "case": r.get("case"),
                "mode": r.get("mode"),
                "macos_pageouts_delta": d,
            })
    return {"checked": True, "ok": len(violations) == 0, "violations": violations}


def summarize_ab_pair(
    *,
    name: str,
    case: CaseSpec,
    mode: str,
    arm_a: ArmSpec,
    arm_b: ArmSpec,
    runs_a: list[dict[str, Any]],
    runs_b: list[dict[str, Any]],
    order: list[str],
    schedule: str = "ab",
    ordered_runs: list[tuple[str, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Aggregate interleaved A/B or counterbalanced ABBA runs into summary stats, drift, and parity."""
    ok_a = [r for r in runs_a if r.get("ok")]
    ok_b = [r for r in runs_b if r.get("ok")]
    warm_a = _stats([float(r["warm_median_ms"]) for r in ok_a])
    warm_b = _stats([float(r["warm_median_ms"]) for r in ok_b])
    cold_a = _stats([float(r["cold_total_s"]) for r in ok_a])
    cold_b = _stats([float(r["cold_total_s"]) for r in ok_b])
    phys_a = [float(r["metal_peak_phys_footprint_gib"]) for r in ok_a if r.get("metal_peak_phys_footprint_gib") is not None]
    phys_b = [float(r["metal_peak_phys_footprint_gib"]) for r in ok_b if r.get("metal_peak_phys_footprint_gib") is not None]
    jax_a = [
        float((r.get("jax_memory_stats") or {})["peak_bytes_in_use"]) / (1024.0 ** 3)
        for r in ok_a
        if (r.get("jax_memory_stats") or {}).get("peak_bytes_in_use") is not None
    ]
    jax_b = [
        float((r.get("jax_memory_stats") or {})["peak_bytes_in_use"]) / (1024.0 ** 3)
        for r in ok_b
        if (r.get("jax_memory_stats") or {}).get("peak_bytes_in_use") is not None
    ]
    po_a = [int(r["macos_pageouts_delta"]) for r in ok_a if r.get("macos_pageouts_delta") is not None]
    po_b = [int(r["macos_pageouts_delta"]) for r in ok_b if r.get("macos_pageouts_delta") is not None]

    delta_ms = None
    rel_delta_pct = None
    speedup = None
    if warm_a["median"] is not None and warm_b["median"] is not None and warm_a["median"] > 0 and warm_b["median"] > 0:
        delta_ms = round(warm_b["median"] - warm_a["median"], 3)
        rel_delta_pct = round(((warm_b["median"] - warm_a["median"]) / warm_a["median"]) * 100.0, 2)
        speedup = round(warm_a["median"] / warm_b["median"], 4)

    eff_ordered = ordered_runs if ordered_runs is not None else (
        [("A", r) for r in runs_a] + [("B", r) for r in runs_b]
    )
    paired_deltas, thermal_drift = _compute_paired_and_drift(eff_ordered, schedule)
    pageout_gate = _check_pageout_gate([*runs_a, *runs_b])

    def _arm_meta(runs: list[dict[str, Any]], spec: ArmSpec) -> dict[str, Any]:
        sample = next((r for r in runs if r.get("ok")), {})
        return {
            "label": spec.label,
            "env": spec.env,
            "fast_kernels": spec.fast_kernels,
            "length_bucket_size": spec.length_bucket_size,
            "exact_pad_len": spec.exact_pad_len,
            "ok_count": sum(1 for r in runs if r.get("ok")),
            "total_count": len(runs),
            "padded_len": sample.get("padded_len"),
            "executed_attention_backend": sample.get("executed_attention_backend"),
            "tri_mul_mode": sample.get("tri_mul_mode"),
            "metal_kernels_active": sample.get("metal_kernels_active"),
            "metal_plugin_sha256": sample.get("metal_plugin_sha256"),
            "metal_plugin_path_verified": sample.get("metal_plugin_path_verified"),
            "metal_plugin_caps": sample.get("metal_plugin_caps"),
            "metal_env_overrides": sample.get("metal_env_overrides"),
        }

    return {
        "name": name,
        "case": case.name,
        "dropout": bool(case.dropout),
        "mode": mode,
        "schedule": schedule,
        "execution_order": order,
        "pageout_gate": pageout_gate,
        "arm_a": {
            **_arm_meta(runs_a, arm_a),
            "warm_ms": warm_a,
            "cold_s": cold_a,
            "peak_phys_footprint_gib": _stats(phys_a),
            "peak_bytes_in_use_gib": _stats(jax_a),
            "macos_pageouts_delta_sum": sum(po_a) if po_a else None,
            "macos_pageouts_delta_max": max(po_a) if po_a else None,
            "metaljax_timing": _summarize_timing_runs(ok_a),
        },
        "arm_b": {
            **_arm_meta(runs_b, arm_b),
            "warm_ms": warm_b,
            "cold_s": cold_b,
            "peak_phys_footprint_gib": _stats(phys_b),
            "peak_bytes_in_use_gib": _stats(jax_b),
            "macos_pageouts_delta_sum": sum(po_b) if po_b else None,
            "macos_pageouts_delta_max": max(po_b) if po_b else None,
            "metaljax_timing": _summarize_timing_runs(ok_b),
        },
        "comparison": {
            "delta_ms_b_minus_a": delta_ms,
            "relative_delta_pct": rel_delta_pct,
            "speedup_a_over_b": speedup,
            "paired_deltas": paired_deltas,
            "thermal_drift": thermal_drift,
            "loss_parity": _compare_loss_parity(runs_a, runs_b, mode),
        },
        "runs": {"a": runs_a, "b": runs_b},
    }


def _maybe_cooldown(n_eff: int, cooldown_s: float, cooldown_all_s: float) -> float:
    pause = cooldown_s if n_eff >= 480 else cooldown_all_s
    if pause > 0:
        print(f"  [cooldown] sleeping {pause:.1f}s (N={n_eff}) ...", flush=True)
        time.sleep(pause)
    return pause


def _print_ab_summary(summary: dict[str, Any]) -> None:
    a = summary["arm_a"]
    b = summary["arm_b"]
    cmp = summary["comparison"]
    td = cmp.get("thermal_drift") or {}
    po_gate = summary.get("pageout_gate") or {}
    lp = cmp.get("loss_parity") or {}
    cold_st = (lp.get("cold_parity") or {}).get("status")
    warm_st = (lp.get("warm_parity") or {}).get("status")
    print(
        f"[{summary.get('schedule', 'ab').upper()}:{summary['name']}] mode={summary['mode']} "
        f"dropout={summary.get('dropout')} order={','.join(summary['execution_order'])} "
        f"pageout_gate_ok={po_gate.get('ok')}\n"
        f"  A ({a['label']}): pad={a['padded_len']} warm={a['warm_ms']['median']}ms (iqr={a['warm_ms']['iqr']}) "
        f"phys={a['peak_phys_footprint_gib']['median']} GiB peak_in_use={a['peak_bytes_in_use_gib']['median']} GiB "
        f"attn={a['executed_attention_backend']} tm={a['tri_mul_mode']} sha={str(a.get('metal_plugin_sha256') or '')[:12]}\n"
        f"  B ({b['label']}): pad={b['padded_len']} warm={b['warm_ms']['median']}ms (iqr={b['warm_ms']['iqr']}) "
        f"phys={b['peak_phys_footprint_gib']['median']} GiB peak_in_use={b['peak_bytes_in_use_gib']['median']} GiB "
        f"attn={b['executed_attention_backend']} tm={b['tri_mul_mode']} sha={str(b.get('metal_plugin_sha256') or '')[:12]}\n"
        f"  delta(B-A)={cmp['delta_ms_b_minus_a']}ms ({cmp['relative_delta_pct']}%) "
        f"speedup(A/B)={cmp['speedup_a_over_b']}x "
        f"drift(A2-A1={td.get('a2_minus_a1_ms_median')}ms, B2-B1={td.get('b2_minus_b1_ms_median')}ms, slope={td.get('overall_linear_slope_ms_per_run')}ms/run)\n"
        f"  parity={lp.get('status')} (cold={cold_st}, warm={warm_st}, warm_step={lp.get('warm_parity_step_a')}/{lp.get('warm_parity_step_b')}) "
        f"paired={cmp.get('paired_deltas')}",
        flush=True,
    )


def run_interleaved_ab(
    *,
    name: str,
    py_bin: str,
    default_repo_dir: str,
    params_dir: str,
    work_root: str,
    case: CaseSpec,
    mode: str,
    arm_a: ArmSpec,
    arm_b: ArmSpec,
    repeats: int,
    warmup_reps: int,
    timed_reps: int,
    cooldown_s: float,
    cooldown_all_s: float,
    timeout_s: float,
    enable_timing: bool,
    schedule_kind: str = "ab",
) -> dict[str, Any]:
    """Execute interleaved `A, B, ...` or counterbalanced `A1, B1, B2, A2` runs in isolated subprocesses."""
    runs_a: list[dict[str, Any]] = []
    runs_b: list[dict[str, Any]] = []
    ordered_runs: list[tuple[str, dict[str, Any]]] = []
    order: list[str] = []
    schedule: list[tuple[str, ArmSpec]] = []
    eff_sched = schedule_kind.strip().lower()
    if eff_sched not in ("ab", "abba"):
        raise ValueError(f"Unsupported schedule_kind={schedule_kind!r}; expected 'ab' or 'abba'")
    for _ in range(int(repeats)):
        if eff_sched == "abba":
            schedule.extend([("A", arm_a), ("B", arm_b), ("B", arm_b), ("A", arm_a)])
        else:
            schedule.extend([("A", arm_a), ("B", arm_b)])

    block_size = 4 if eff_sched == "abba" else 2
    for idx, (tag, arm) in enumerate(schedule):
        round_num = (idx // block_size) + 1
        pos_in_block = (idx % block_size) + 1
        print(
            f"[{name}] {eff_sched.upper()} block {round_num}/{repeats} slot {pos_in_block}/{block_size} "
            f"arm {tag} ({arm.label}) {mode} dropout={case.dropout} ...",
            flush=True,
        )
        res = _run_probe(
            py_bin=py_bin,
            default_repo_dir=default_repo_dir,
            params_dir=params_dir,
            work_root=work_root,
            case=case,
            mode=mode,
            arm=arm,
            warmup_reps=warmup_reps,
            timed_reps=timed_reps,
            timeout_s=timeout_s,
            enable_timing=enable_timing,
        )
        order.append(f"{tag}:{arm.label}")
        ordered_runs.append((tag, res))
        if tag == "A":
            runs_a.append(res)
        else:
            runs_b.append(res)
        if res.get("ok"):
            print(
                f"  -> pad={res.get('padded_len')} warm={res['warm_median_ms']:.1f}ms "
                f"cold={res['cold_total_s']:.2f}s phys={res.get('metal_peak_phys_footprint_gib')} GiB "
                f"pageouts_d={res.get('macos_pageouts_delta')} attn={res.get('executed_attention_backend')} "
                f"tm={res.get('tri_mul_mode')} warm_step={res.get('warm_parity_step')}",
                flush=True,
            )
        else:
            print(f"  -> FAILED status={res.get('status')} rc={res.get('returncode')}", flush=True)
        if idx + 1 < len(schedule):
            _maybe_cooldown(_effective_n_for_cooldown(case, arm), cooldown_s, cooldown_all_s)

    summary = summarize_ab_pair(
        name=name,
        case=case,
        mode=mode,
        arm_a=arm_a,
        arm_b=arm_b,
        runs_a=runs_a,
        runs_b=runs_b,
        order=order,
        schedule=eff_sched,
        ordered_runs=ordered_runs,
    )
    _print_ab_summary(summary)
    return summary


def build_baseline_cases() -> list[CaseSpec]:
    """Matched v1.2.0 small_179 (179 & 192), medium_457 (480 & 483), large_617 (640 & 643)."""
    return [
        CaseSpec("small_179_pad179", "hPDL1", 64, exact_pad_len=179),
        CaseSpec("small_179_pad192", "hPDL1", 64, exact_pad_len=192),
        CaseSpec("medium_457_pad480", "hIL2R", 70, exact_pad_len=480),
        CaseSpec("medium_457_pad483", "hIL2R", 70, exact_pad_len=483),
        CaseSpec("large_617_pad640", "hIL2R", 230, exact_pad_len=640),
        CaseSpec("large_617_pad643", "hIL2R", 230, exact_pad_len=643),
    ]


def build_ablation_specs(
    *,
    case: MicroCaseSpec,
    selected: list[str],
    mlx_ops_mb: str,
) -> list[tuple[str, CaseSpec, ArmSpec, ArmSpec]]:
    """Build single-factor Metal kernel ablation pairs."""
    ops_s, mb_s = (p.strip() for p in mlx_ops_mb.split(",", 1))
    af2_case = CaseSpec(case.name, case.target_preset, case.binder_len)
    d16_len = case.expected_grad_pad_aligned or case.expected_val_pad
    specs: dict[str, tuple[str, CaseSpec, ArmSpec, ArmSpec]] = {
        "qkvg": (
            "qkvg",
            af2_case,
            ArmSpec("qkvg_on", env={"TC2_METAL_QKVG": "1", "BC2_METAL_FLASH_QKVG": "1"}),
            ArmSpec("qkvg_off", env={"TC2_METAL_QKVG": "0", "BC2_METAL_FLASH_QKVG": "0"}),
        ),
        "pg4": (
            "pg4",
            af2_case,
            ArmSpec("pg4_on", env={"TC2_METAL_PG4": "1", "BC2_METAL_TRI_MUL_PG4": "1"}),
            ArmSpec("pg4_off", env={"TC2_METAL_PG4": "0", "BC2_METAL_TRI_MUL_PG4": "0"}),
        ),
        "haiku_ln": (
            "haiku_ln",
            af2_case,
            ArmSpec("haiku_ln_on", env={"TC2_METAL_LN": "1", "BC2_METAL_HAIKU_LN": "1"}),
            ArmSpec("haiku_ln_off", env={"TC2_METAL_LN": "0", "BC2_METAL_HAIKU_LN": "0"}),
        ),
        "d16": (
            "d16",
            CaseSpec(f"d16_attn_{d16_len}", case.target_preset, d16_len, exact_pad_len=d16_len, probe_kind="d16_attn"),
            ArmSpec("d16_flash_on", env={"TC2_METAL_FLASH_D16": "1"}),
            ArmSpec("d16_flash_off", env={"TC2_METAL_FLASH_D16": "0"}),
        ),
        "msa_row_b1": (
            "msa_row_b1",
            CaseSpec(f"msa_row_b1_{d16_len}", case.target_preset, d16_len, exact_pad_len=d16_len, probe_kind="msa_row_b1"),
            ArmSpec("msa_b1_flash_on", env={"TC2_METAL_MSA_ROW_FLASH": "1"}),
            ArmSpec("msa_b1_flash_off", env={"TC2_METAL_MSA_ROW_FLASH": "0"}),
        ),
        "pad_16_vs_32": (
            "pad_16_vs_32",
            af2_case,
            ArmSpec("pad_32", env={"TC2_METAL_LENGTH_BUCKET_SIZE": "32"}, length_bucket_size=32),
            ArmSpec("pad_16", env={"TC2_METAL_LENGTH_BUCKET_SIZE": "16"}, length_bucket_size=16),
        ),
        "mlx_cbuf_ops_mb": (
            "mlx_cbuf_ops_mb",
            af2_case,
            ArmSpec("mlx_legacy", env={"TC2_METAL_CBUF_PROFILE": "legacy"}),
            ArmSpec(
                f"mlx_{ops_s}ops_{mb_s}mb",
                env={"MLX_MAX_OPS_PER_BUFFER": ops_s, "MLX_MAX_MB_PER_BUFFER": mb_s},
            ),
        ),
        "mlx_cbuf_profile": (
            "mlx_cbuf_profile",
            af2_case,
            ArmSpec("cbuf_legacy", env={"TC2_METAL_CBUF_PROFILE": "legacy"}),
            ArmSpec("cbuf_balanced", env={"TC2_METAL_CBUF_PROFILE": "balanced"}),
        ),
    }
    out = []
    for key in selected:
        if key not in specs:
            raise ValueError(f"Unknown ablation {key!r}; expected subset of {list(ALL_ABLATIONS)}")
        out.append(specs[key])
    return out


def build_capacity_cases(lens: list[int]) -> list[CaseSpec]:
    cases: list[CaseSpec] = []
    for total_n in lens:
        if total_n <= 387:
            raise ValueError(f"Capacity rung {total_n} must exceed hIL2R target length 387")
        cases.append(CaseSpec(f"cap_{total_n}", "hIL2R", total_n - 387, exact_pad_len=total_n))
    return cases


def _parse_modes(mode_str: str, default_mode: str) -> list[str]:
    raw = (mode_str or default_mode).strip().lower()
    if raw == "both":
        return ["grad", "val"]
    if raw in ("grad", "val"):
        return [raw]
    raise ValueError(f"Invalid --probe-mode {mode_str!r}; expected grad, val, or both")


def _parse_bool(val: str) -> bool:
    low = val.strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean {val!r}")


def _effective_schedule(args: argparse.Namespace) -> str:
    raw = (getattr(args, "schedule", "") or "").strip().lower()
    if raw:
        return raw
    return "abba" if args.mode == "abba" else "ab"


def _apply_plugin_override(env: dict[str, str], plugin_path: str) -> dict[str, str]:
    out = dict(env)
    if plugin_path.strip():
        out["METALJAX_PLUGIN_PATH"] = plugin_path.strip()
    return out


def build_plan(args: argparse.Namespace, repo_dir: str, params_dir: str) -> dict[str, Any]:
    plan: dict[str, Any] = {
        "mode": args.mode,
        "schedule": _effective_schedule(args),
        "repo_dir": repo_dir,
        "params_dir": params_dir,
        "repeats": args.repeats,
        "warmup_reps": args.warmup_reps,
        "timed_reps": args.timed_reps,
        "cooldown_s": args.cooldown_s,
        "cooldown_all_s": args.cooldown_all_s,
        "enable_timing": not args.no_timing,
    }
    if args.mode == "baseline":
        if args.suite or args.cases:
            plan["cases"] = [c.name for c in resolve_selected_cases(suite=args.suite, cases_csv=args.cases, single_case=args.case)]
        else:
            plan["cases"] = [c.name for c in build_baseline_cases()]
        plan["probe_modes"] = _parse_modes(args.probe_mode, "both")
        if args.plugin_a.strip():
            plan["plugin_a"] = args.plugin_a.strip()
    elif args.mode == "ablations":
        selected = [x.strip() for x in args.ablations.split(",") if x.strip()]
        case = _find_micro_case(args.case)
        ab_specs = build_ablation_specs(case=case, selected=selected, mlx_ops_mb=args.mlx_ops_mb)
        plan["case"] = case.name
        plan["probe_modes"] = _parse_modes(args.probe_mode, "grad")
        plan["ablations"] = [
            {
                "name": name,
                "probe_kind": c.probe_kind,
                "arm_a": {"label": a.label, "env": _apply_plugin_override(a.env, args.plugin_a), "bucket": a.length_bucket_size},
                "arm_b": {"label": b.label, "env": _apply_plugin_override(b.env, args.plugin_b or args.plugin_a), "bucket": b.length_bucket_size},
            }
            for name, c, a, b in ab_specs
        ]
    elif args.mode == "capacity":
        lens = [int(x.strip()) for x in args.capacity_lens.split(",") if x.strip()]
        plan["capacity_lens"] = lens
        plan["probe_modes"] = _parse_modes(args.probe_mode, "both")
        if args.plugin_a.strip():
            plan["plugin_a"] = args.plugin_a.strip()
    else:
        if not args.arm_a or not args.arm_b:
            raise ValueError(f"--mode {args.mode} requires --arm-a and --arm-b")
        cases = resolve_selected_cases(suite=args.suite, cases_csv=args.cases, single_case=args.case)
        arm_a = parse_arm_spec(args.arm_a)
        arm_b = parse_arm_spec(args.arm_b)
        plan["cases"] = [c.name for c in cases]
        plan["case"] = cases[0].name
        plan["probe_modes"] = _parse_modes(args.probe_mode, "grad")
        plan["arm_a"] = {"label": arm_a.label, "env": _apply_plugin_override(arm_a.env, args.plugin_a), "repo": args.repo_a or repo_dir}
        plan["arm_b"] = {"label": arm_b.label, "env": _apply_plugin_override(arm_b.env, args.plugin_b), "repo": args.repo_b or repo_dir}
    return plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TurboCraft2 Interleaved A/B, Counterbalanced ABBA & Thermal-Stabilized Metal Harness")
    parser.add_argument("--mode", required=True, choices=("baseline", "ablations", "capacity", "ab", "abba"))
    parser.add_argument("--schedule", default="", choices=("", "ab", "abba"), help="Schedule order: ab (A,B,...) or abba (A1,B1,B2,A2,...)")
    parser.add_argument("--suite", default="", choices=("", "micro", "gm7", "dropout"), help="Named case suite (micro, gm7 [L=200..800], dropout)")
    parser.add_argument("--cases", default="", help="Comma-separated case names (e.g. gm7_200,gm7_400 or 200,400 or small_179_drop)")
    parser.add_argument("--repo-dir", default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--py-bin", default=sys.executable)
    parser.add_argument("--params-dir", default="", help="AF2 params dir (defaults to BINDCRAFT_AF2_PARAMS or repo-relative params/ or bindcraft/weights/alphafold/)")
    parser.add_argument("--case", default="medium_457", help="Case for --mode ab/abba/ablations (micro, *_drop, or gm7_200..gm7_800)")
    parser.add_argument("--probe-mode", default="", help="grad, val, or both (defaults vary by --mode)")
    parser.add_argument("--repeats", type=int, default=3, help="Interleaved A/B rounds or ABBA quads (or reps per baseline case)")
    parser.add_argument("--warmup-reps", type=int, default=2)
    parser.add_argument("--timed-reps", type=int, default=5)
    parser.add_argument("--cooldown-s", type=float, default=15.0, help="Pause in seconds after N >= 480 runs")
    parser.add_argument("--cooldown-all-s", type=float, default=0.0, help="Optional pause in seconds after N < 480 runs")
    parser.add_argument("--timeout-s", type=float, default=900.0)
    parser.add_argument("--no-timing", action="store_true", help="Do not set METALJAX_TIMING=1")
    parser.add_argument("--strict-pageouts", action="store_true", help="Fail non-zero if any run has macos_pageouts_delta != 0 or missing on macOS")
    parser.add_argument("--ablations", default=",".join(ALL_ABLATIONS), help="Comma-separated ablation subset")
    parser.add_argument("--mlx-ops-mb", default="64,512", help="OPS,MB pair for mlx_cbuf_ops_mb ablation B arm")
    parser.add_argument("--capacity-lens", default=",".join(str(n) for n in DEFAULT_CAPACITY_LENS))
    parser.add_argument("--arm-a", default="", help="Arm A spec: label or label:KEY=VAL,KEY2=VAL2")
    parser.add_argument("--arm-b", default="", help="Arm B spec: label or label:KEY=VAL,KEY2=VAL2")
    parser.add_argument("--plugin-a", default="", help="Optional METALJAX_PLUGIN_PATH override for Arm A (SHA-256 verified inside child)")
    parser.add_argument("--plugin-b", default="", help="Optional METALJAX_PLUGIN_PATH override for Arm B (SHA-256 verified inside child)")
    parser.add_argument("--repo-a", default="", help="Optional separate worktree path for Arm A")
    parser.add_argument("--repo-b", default="", help="Optional separate worktree path for Arm B")
    parser.add_argument("--fast-kernels-a", default="true")
    parser.add_argument("--fast-kernels-b", default="true")
    parser.add_argument("--bucket-a", type=int, default=32)
    parser.add_argument("--bucket-b", type=int, default=32)
    parser.add_argument("--exact-pad-a", type=int, default=None)
    parser.add_argument("--exact-pad-b", type=int, default=None)
    parser.add_argument("--output-json", default="", help="Optional path to write full JSON results")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved plan without launching GPU workloads")
    args = parser.parse_args(argv)

    repo_dir = os.path.realpath(args.repo_dir)
    py_bin = os.path.abspath(args.py_bin)
    params_dir = _resolve_params_dir(args.params_dir)
    eff_schedule = _effective_schedule(args)

    plan = build_plan(args, repo_dir, params_dir)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    if args.mode in ("baseline", "capacity", "ab", "abba") and (not params_dir or not os.path.isdir(params_dir)):
        print(
            f"ERROR: --params-dir (or BINDCRAFT_AF2_PARAMS or repo-relative params/) must point to existing AF2 weights; "
            f"got {params_dir!r} (refusing to trigger download).",
            file=sys.stderr,
        )
        return 2
    if args.mode == "ablations":
        selected = [x.strip() for x in args.ablations.split(",") if x.strip()]
        needs_weights = any(k not in ("d16", "msa_row_b1") for k in selected)
        if needs_weights and (not params_dir or not os.path.isdir(params_dir)):
            print(
                f"ERROR: --params-dir must point to existing AF2 weights for {selected}; got {params_dir!r}.",
                file=sys.stderr,
            )
            return 2

    telemetry = collect_host_telemetry(py_bin, repo_dir=repo_dir, params_dir=params_dir or None)
    enable_timing = not args.no_timing
    work_root = tempfile.mkdtemp(prefix="tc2_metal_ab_")
    output: dict[str, Any] = {
        "schema_version": "tc2_metal_ab_v2",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "plan": plan,
        "host_telemetry": telemetry,
        "results": {},
    }
    all_runs_for_pageout: list[dict[str, Any]] = []

    try:
        if args.mode == "baseline":
            probe_modes = _parse_modes(args.probe_mode, "both")
            cases = (
                resolve_selected_cases(suite=args.suite, cases_csv=args.cases, single_case=args.case)
                if (args.suite or args.cases)
                else build_baseline_cases()
            )
            arm = ArmSpec(
                "v1.4.0_metal_default",
                env=_apply_plugin_override({}, args.plugin_a),
                fast_kernels=True,
                length_bucket_size=32,
            )
            results: dict[str, Any] = {}
            for case in cases:
                case_res: dict[str, Any] = {}
                for pm in probe_modes:
                    print(f"[BASELINE] {case.name} ({pm}) dropout={case.dropout} x{args.repeats} ...", flush=True)
                    runs = []
                    for r_idx in range(int(args.repeats)):
                        run = _run_probe(
                            py_bin=py_bin,
                            default_repo_dir=repo_dir,
                            params_dir=params_dir,
                            work_root=work_root,
                            case=case,
                            mode=pm,
                            arm=arm,
                            warmup_reps=args.warmup_reps,
                            timed_reps=args.timed_reps,
                            timeout_s=args.timeout_s,
                            enable_timing=enable_timing,
                        )
                        runs.append(run)
                        all_runs_for_pageout.append(run)
                        if run.get("ok"):
                            print(
                                f"  [rep {r_idx + 1}/{args.repeats}] pad={run.get('padded_len')} "
                                f"warm={run['warm_median_ms']:.1f}ms cold={run['cold_total_s']:.2f}s "
                                f"phys={run.get('metal_peak_phys_footprint_gib')} GiB "
                                f"pageouts_d={run.get('macos_pageouts_delta')} "
                                f"attn={run.get('executed_attention_backend')} tm={run.get('tri_mul_mode')}",
                                flush=True,
                            )
                        else:
                            print(f"  [rep {r_idx + 1}/{args.repeats}] FAILED rc={run.get('returncode')}", flush=True)
                        _maybe_cooldown(_effective_n_for_cooldown(case, arm), args.cooldown_s, args.cooldown_all_s)
                    ok_runs = [r for r in runs if r.get("ok")]
                    case_res[pm] = {
                        "warm_ms": _stats([float(r["warm_median_ms"]) for r in ok_runs]),
                        "cold_s": _stats([float(r["cold_total_s"]) for r in ok_runs]),
                        "peak_phys_footprint_gib": _stats(
                            [float(r["metal_peak_phys_footprint_gib"]) for r in ok_runs if r.get("metal_peak_phys_footprint_gib") is not None]
                        ),
                        "peak_bytes_in_use_gib": _stats(
                            [
                                float((r.get("jax_memory_stats") or {})["peak_bytes_in_use"]) / (1024.0 ** 3)
                                for r in ok_runs
                                if (r.get("jax_memory_stats") or {}).get("peak_bytes_in_use") is not None
                            ]
                        ),
                        "metaljax_timing": _summarize_timing_runs(ok_runs),
                        "runs": runs,
                    }
                results[case.name] = case_res
            output["results"] = results

        elif args.mode == "ablations":
            selected = [x.strip() for x in args.ablations.split(",") if x.strip()]
            case = _find_micro_case(args.case)
            probe_modes = _parse_modes(args.probe_mode, "grad")
            ab_specs = build_ablation_specs(case=case, selected=selected, mlx_ops_mb=args.mlx_ops_mb)
            results = {}
            for ab_name, ab_case, arm_a, arm_b in ab_specs:
                arm_a = ArmSpec(
                    label=arm_a.label,
                    env=_apply_plugin_override(arm_a.env, args.plugin_a),
                    repo_dir=arm_a.repo_dir,
                    fast_kernels=arm_a.fast_kernels,
                    length_bucket_size=arm_a.length_bucket_size,
                    exact_pad_len=arm_a.exact_pad_len,
                    attention_backend=arm_a.attention_backend,
                    subbatch_size=arm_a.subbatch_size,
                )
                arm_b = ArmSpec(
                    label=arm_b.label,
                    env=_apply_plugin_override(arm_b.env, args.plugin_b or args.plugin_a),
                    repo_dir=arm_b.repo_dir,
                    fast_kernels=arm_b.fast_kernels,
                    length_bucket_size=arm_b.length_bucket_size,
                    exact_pad_len=arm_b.exact_pad_len,
                    attention_backend=arm_b.attention_backend,
                    subbatch_size=arm_b.subbatch_size,
                )
                modes = ["grad"] if ab_case.probe_kind != "af2" else probe_modes
                for pm in modes:
                    key = f"{ab_name}_{pm}" if len(modes) > 1 else ab_name
                    summary = run_interleaved_ab(
                        name=key,
                        py_bin=py_bin,
                        default_repo_dir=repo_dir,
                        params_dir=params_dir,
                        work_root=work_root,
                        case=ab_case,
                        mode=pm,
                        arm_a=arm_a,
                        arm_b=arm_b,
                        repeats=args.repeats,
                        warmup_reps=args.warmup_reps,
                        timed_reps=args.timed_reps,
                        cooldown_s=args.cooldown_s,
                        cooldown_all_s=args.cooldown_all_s,
                        timeout_s=args.timeout_s,
                        enable_timing=enable_timing,
                        schedule_kind=eff_schedule,
                    )
                    results[key] = summary
                    all_runs_for_pageout.extend(summary["runs"]["a"])
                    all_runs_for_pageout.extend(summary["runs"]["b"])
            output["results"] = results

        elif args.mode == "capacity":
            lens = [int(x.strip()) for x in args.capacity_lens.split(",") if x.strip()]
            probe_modes = _parse_modes(args.probe_mode, "both")
            cases = build_capacity_cases(lens)
            arm = ArmSpec(
                "capacity_unchunked",
                env=_apply_plugin_override({}, args.plugin_a),
                fast_kernels=True,
                length_bucket_size=32,
                subbatch_size=None,
            )
            results = {}
            for case in cases:
                cap_entry: dict[str, Any] = {}
                for pm in probe_modes:
                    print(f"[CAPACITY] N={case.exact_pad_len} ({pm}) ...", flush=True)
                    run = _run_probe(
                        py_bin=py_bin,
                        default_repo_dir=repo_dir,
                        params_dir=params_dir,
                        work_root=work_root,
                        case=case,
                        mode=pm,
                        arm=arm,
                        warmup_reps=1,
                        timed_reps=2,
                        timeout_s=args.timeout_s,
                        enable_timing=enable_timing,
                        materialize_lazy=False,
                    )
                    cap_entry[pm] = run
                    all_runs_for_pageout.append(run)
                    ms = run.get("jax_memory_stats") or {}
                    peak_in_use = (
                        round(float(ms["peak_bytes_in_use"]) / (1024.0 ** 3), 3)
                        if ms.get("peak_bytes_in_use") is not None
                        else None
                    )
                    print(
                        f"  -> ok={run.get('ok')} status={run.get('status', 'ok')} "
                        f"pad={run.get('padded_len')} warm={run.get('warm_median_ms')}ms "
                        f"phys={run.get('metal_peak_phys_footprint_gib')} GiB "
                        f"peak_in_use={peak_in_use} GiB pageouts_d={run.get('macos_pageouts_delta')} "
                        f"attn={run.get('executed_attention_backend')} tm={run.get('tri_mul_mode')}",
                        flush=True,
                    )
                    _maybe_cooldown(int(case.exact_pad_len or 0), args.cooldown_s, args.cooldown_all_s)
                results[str(case.exact_pad_len)] = cap_entry
            output["results"] = results

        else:
            cases = resolve_selected_cases(suite=args.suite, cases_csv=args.cases, single_case=args.case)
            probe_modes = _parse_modes(args.probe_mode, "grad")
            parsed_a = parse_arm_spec(args.arm_a)
            parsed_b = parse_arm_spec(args.arm_b)
            arm_a = ArmSpec(
                label=parsed_a.label,
                env=_apply_plugin_override(parsed_a.env, args.plugin_a),
                repo_dir=args.repo_a or repo_dir,
                fast_kernels=_parse_bool(args.fast_kernels_a),
                length_bucket_size=args.bucket_a,
                exact_pad_len=args.exact_pad_a,
            )
            arm_b = ArmSpec(
                label=parsed_b.label,
                env=_apply_plugin_override(parsed_b.env, args.plugin_b),
                repo_dir=args.repo_b or repo_dir,
                fast_kernels=_parse_bool(args.fast_kernels_b),
                length_bucket_size=args.bucket_b,
                exact_pad_len=args.exact_pad_b,
            )
            results = {}
            for case in cases:
                for pm in probe_modes:
                    key = f"{case.name}_{pm}"
                    summary = run_interleaved_ab(
                        name=key,
                        py_bin=py_bin,
                        default_repo_dir=repo_dir,
                        params_dir=params_dir,
                        work_root=work_root,
                        case=case,
                        mode=pm,
                        arm_a=arm_a,
                        arm_b=arm_b,
                        repeats=args.repeats,
                        warmup_reps=args.warmup_reps,
                        timed_reps=args.timed_reps,
                        cooldown_s=args.cooldown_s,
                        cooldown_all_s=args.cooldown_all_s,
                        timeout_s=args.timeout_s,
                        enable_timing=enable_timing,
                        schedule_kind=eff_schedule,
                    )
                    results[key] = summary
                    all_runs_for_pageout.extend(summary["runs"]["a"])
                    all_runs_for_pageout.extend(summary["runs"]["b"])
            output["results"] = results

        pageout_gate = _check_pageout_gate(all_runs_for_pageout)
        enforce_pageout = bool(args.strict_pageouts or args.mode in ("ab", "abba") or eff_schedule == "abba")
        enforce_parity = bool(args.mode == "abba" or eff_schedule == "abba")
        parity_violations: list[dict[str, Any]] = []
        if enforce_parity:
            for rkey, summary in (output.get("results") or {}).items():
                lp = ((summary.get("comparison") or {}).get("loss_parity") or {}) if isinstance(summary, dict) else {}
                if lp.get("status") != "ok" or lp.get("warm_parity_step_ge_2") is not True:
                    parity_violations.append({
                        "key": rkey,
                        "status": lp.get("status"),
                        "warm_parity_step_ge_2": lp.get("warm_parity_step_ge_2"),
                        "warm_parity_steps_a": lp.get("warm_parity_steps_a"),
                        "warm_parity_steps_b": lp.get("warm_parity_steps_b"),
                    })
        output["pageout_gate"] = pageout_gate
        output["pageout_gate_enforced"] = enforce_pageout
        output["parity_gate_ok"] = len(parity_violations) == 0
        output["parity_violations"] = parity_violations
        any_failed = any(not r.get("ok") for r in all_runs_for_pageout)

        if args.output_json:
            out_path = Path(args.output_json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
            print(f"[SAVED] {out_path}", flush=True)
        if enforce_pageout and not pageout_gate["ok"]:
            print(
                f"ERROR: macOS pageout gate FAILED (non-zero or missing macos_pageouts_delta): {pageout_gate['violations']}",
                file=sys.stderr,
                flush=True,
            )
            return 3
        if any_failed:
            print("ERROR: One or more benchmark probe runs failed.", file=sys.stderr, flush=True)
            return 1
        if enforce_parity and parity_violations:
            print(
                f"ERROR: ABBA parity gate FAILED (parity mismatch or missing warm step >= 2): {parity_violations}",
                file=sys.stderr,
                flush=True,
            )
            return 4
        return 0
    finally:
        shutil.rmtree(work_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
