#!/usr/bin/env python3
# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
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
    mem_stats = collect_jax_memory_stats()
    med_ms = statistics.median(samples_ms)
    out = {
        "ok": True,
        "probe_kind": probe_kind,
        "mode": "grad",
        "real_len": n_res,
        "padded_len": n_res,
        "cold_total_s": round(cold_total_s, 4),
        "warm_median_ms": round(med_ms, 3),
        "warm_iqr_ms": round(_iqr(samples_ms), 3),
        "net_compile_s": round(max(0.0, cold_total_s - med_ms / 1000.0), 4),
        "samples_ms": [round(x, 3) for x in samples_ms],
        "loss_value": last_loss,
        "grad_norm": last_gnorm,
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
loss_val, grad_norm, design_grad_norm, val_metrics, val_metrics_by_state, has_nonfinite, parity_arrays = extract_parity(out0)
del out0

for _ in range(int(cfg["warmup_reps"])):
    out_w = run_once()
    del out_w

samples_ms = []
for _ in range(int(cfg["timed_reps"])):
    ts = time.perf_counter()
    out_t = run_once()
    samples_ms.append((time.perf_counter() - ts) * 1000.0)
    if cfg["timed_reps"] == 1:
        loss_val, grad_norm, design_grad_norm, val_metrics, val_metrics_by_state, has_nonfinite, parity_arrays = extract_parity(out_t)
    del out_t

parity_npz_path = cfg.get("parity_npz_path")
if parity_npz_path and parity_arrays:
    import numpy as np
    np.savez(parity_npz_path, **parity_arrays)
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
mem_stats = collect_jax_memory_stats()

out = {
    "ok": True,
    "probe_kind": "af2",
    "mode": cfg["mode"],
    "model_name": cfg["model_name"],
    "real_len": int(real_len),
    "padded_len": int(grad_padded_len if cfg["mode"] == "grad" else val_padded_len),
    "length_bucket_size": int(getattr(model, "length_bucket_size", bucket_size)),
    "cold_total_s": round(cold_total_s, 4),
    "warm_median_ms": round(med_ms, 3),
    "warm_iqr_ms": round(_iqr(samples_ms), 3),
    "net_compile_s": round(max(0.0, cold_total_s - med_ms / 1000.0), 4),
    "samples_ms": [round(x, 3) for x in samples_ms],
    "loss_value": loss_val,
    "grad_norm": grad_norm,
    "design_grad_norm": design_grad_norm,
    "val_metrics": val_metrics,
    "val_metrics_by_state": val_metrics_by_state,
    "parity_has_nonfinite": bool(has_nonfinite),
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


def _load_parity_npz(runs: list[dict[str, Any]]) -> dict[str, Any] | None:
    import numpy as np

    for r in runs:
        path = r.get("parity_npz_path")
        if path and os.path.isfile(path):
            try:
                with np.load(path, allow_pickle=False) as archive:
                    return {k: np.asarray(archive[k]) for k in archive.files}
            except Exception:
                return None
    return None


def _compare_loss_parity(runs_a: list[dict[str, Any]], runs_b: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    import numpy as np

    ok_a = [r for r in runs_a if r.get("ok")]
    ok_b = [r for r in runs_b if r.get("ok")]
    if not ok_a or not ok_b:
        return {"status": "unavailable", "reason": "missing_ok_runs"}
    any_nonfinite = any(bool(r.get("parity_has_nonfinite")) for r in (*ok_a, *ok_b))
    arr_a = _load_parity_npz(ok_a)
    arr_b = _load_parity_npz(ok_b)
    if mode == "grad":
        if any_nonfinite:
            return {"status": "mismatch", "reason": "nonfinite_parity_value"}
        la = [float(r["loss_value"]) for r in ok_a if r.get("loss_value") is not None]
        lb = [float(r["loss_value"]) for r in ok_b if r.get("loss_value") is not None]
        ga = [float(r["grad_norm"]) for r in ok_a if r.get("grad_norm") is not None]
        gb = [float(r["grad_norm"]) for r in ok_b if r.get("grad_norm") is not None]
        dga = [float(r["design_grad_norm"]) for r in ok_a if r.get("design_grad_norm") is not None]
        dgb = [float(r["design_grad_norm"]) for r in ok_b if r.get("design_grad_norm") is not None]
        if not la or not lb:
            return {"status": "unavailable", "reason": "missing_loss_values"}
        ma, mb = statistics.median(la), statistics.median(lb)
        if not (math.isfinite(ma) and math.isfinite(mb)):
            return {"status": "mismatch", "reason": "nonfinite_loss"}
        abs_diff = abs(mb - ma)
        rel_diff = abs_diff / max(abs(ma), 1e-12)
        gn_rel = None
        if ga and gb:
            gma, gmb = statistics.median(ga), statistics.median(gb)
            if not (math.isfinite(gma) and math.isfinite(gmb)):
                return {"status": "mismatch", "reason": "nonfinite_grad_norm"}
            gn_rel = round(abs(gmb - gma) / max(abs(gma), 1e-12), 6)
        design_gn_rel = None
        design_gma = design_gmb = None
        if dga and dgb:
            design_gma, design_gmb = statistics.median(dga), statistics.median(dgb)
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
        out: dict[str, Any] = {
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
        return out

    if any_nonfinite:
        return {"status": "mismatch", "reason": "nonfinite_val_metric"}

    # Compare all states when val_metrics_by_state is present; fall back to flat val_metrics.
    def _state_map(runs: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for r in runs:
            by_state = r.get("val_metrics_by_state")
            if isinstance(by_state, dict) and by_state:
                for st, m in by_state.items():
                    if isinstance(m, dict):
                        grouped.setdefault(st, []).append(m)
            elif isinstance(r.get("val_metrics"), dict) and r["val_metrics"]:
                grouped.setdefault("state_0", []).append(r["val_metrics"])
        return grouped

    grouped_a = _state_map(ok_a)
    grouped_b = _state_map(ok_b)
    common_states = sorted(set(grouped_a) & set(grouped_b))
    if not common_states:
        return {"status": "unavailable", "reason": "missing_val_metrics"}

    max_abs = 0.0
    nonfinite_seen = False
    by_state_diffs: dict[str, dict[str, dict[str, float]]] = {}
    flat_diffs: dict[str, dict[str, float]] = {}
    for st in common_states:
        keys = sorted(
            set().union(*[m.keys() for m in grouped_a[st]])
            & set().union(*[m.keys() for m in grouped_b[st]])
        )
        st_diffs: dict[str, dict[str, float]] = {}
        for k in keys:
            raw_va = [m[k] for m in grouped_a[st] if k in m]
            raw_vb = [m[k] for m in grouped_b[st] if k in m]
            if any(v is None or not math.isfinite(float(v)) for v in (*raw_va, *raw_vb)):
                nonfinite_seen = True
                continue
            va = statistics.median([float(v) for v in raw_va])
            vb = statistics.median([float(v) for v in raw_vb])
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
) -> dict[str, Any]:
    """Aggregate interleaved A/B runs into median, IQR, relative delta %, memory, timing, and parity."""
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
            "metal_plugin_caps": sample.get("metal_plugin_caps"),
            "metal_env_overrides": sample.get("metal_env_overrides"),
        }

    return {
        "name": name,
        "case": case.name,
        "mode": mode,
        "execution_order": order,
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
    print(
        f"[AB:{summary['name']}] mode={summary['mode']} order={','.join(summary['execution_order'])}\n"
        f"  A ({a['label']}): pad={a['padded_len']} warm={a['warm_ms']['median']}ms (iqr={a['warm_ms']['iqr']}) "
        f"phys={a['peak_phys_footprint_gib']['median']} GiB peak_in_use={a['peak_bytes_in_use_gib']['median']} GiB "
        f"attn={a['executed_attention_backend']} tm={a['tri_mul_mode']} timing={a['metaljax_timing']}\n"
        f"  B ({b['label']}): pad={b['padded_len']} warm={b['warm_ms']['median']}ms (iqr={b['warm_ms']['iqr']}) "
        f"phys={b['peak_phys_footprint_gib']['median']} GiB peak_in_use={b['peak_bytes_in_use_gib']['median']} GiB "
        f"attn={b['executed_attention_backend']} tm={b['tri_mul_mode']} timing={b['metaljax_timing']}\n"
        f"  delta(B-A)={cmp['delta_ms_b_minus_a']}ms ({cmp['relative_delta_pct']}%) "
        f"speedup(A/B)={cmp['speedup_a_over_b']}x parity={cmp['loss_parity']}",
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
) -> dict[str, Any]:
    """Execute interleaved `A, B, A, B, ...` runs in fresh isolated subprocesses."""
    runs_a: list[dict[str, Any]] = []
    runs_b: list[dict[str, Any]] = []
    order: list[str] = []
    schedule: list[tuple[str, ArmSpec]] = []
    for _ in range(int(repeats)):
        schedule.append(("A", arm_a))
        schedule.append(("B", arm_b))

    for idx, (tag, arm) in enumerate(schedule):
        round_num = (idx // 2) + 1
        print(f"[{name}] round {round_num}/{repeats} arm {tag} ({arm.label}) {mode} ...", flush=True)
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
        if tag == "A":
            runs_a.append(res)
        else:
            runs_b.append(res)
        if res.get("ok"):
            print(
                f"  -> pad={res.get('padded_len')} warm={res['warm_median_ms']:.1f}ms "
                f"cold={res['cold_total_s']:.2f}s phys={res.get('metal_peak_phys_footprint_gib')} GiB "
                f"pageouts_d={res.get('macos_pageouts_delta')} attn={res.get('executed_attention_backend')} "
                f"tm={res.get('tri_mul_mode')}",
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


def build_plan(args: argparse.Namespace, repo_dir: str, params_dir: str) -> dict[str, Any]:
    plan: dict[str, Any] = {
        "mode": args.mode,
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
        plan["cases"] = [c.name for c in build_baseline_cases()]
        plan["probe_modes"] = _parse_modes(args.probe_mode, "both")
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
                "arm_a": {"label": a.label, "env": a.env, "bucket": a.length_bucket_size},
                "arm_b": {"label": b.label, "env": b.env, "bucket": b.length_bucket_size},
            }
            for name, c, a, b in ab_specs
        ]
    elif args.mode == "capacity":
        lens = [int(x.strip()) for x in args.capacity_lens.split(",") if x.strip()]
        plan["capacity_lens"] = lens
        plan["probe_modes"] = _parse_modes(args.probe_mode, "both")
    else:
        if not args.arm_a or not args.arm_b:
            raise ValueError("--mode ab requires --arm-a and --arm-b")
        case = _find_micro_case(args.case)
        arm_a = parse_arm_spec(args.arm_a)
        arm_b = parse_arm_spec(args.arm_b)
        plan["case"] = case.name
        plan["probe_modes"] = _parse_modes(args.probe_mode, "grad")
        plan["arm_a"] = {"label": arm_a.label, "env": arm_a.env, "repo": args.repo_a or repo_dir}
        plan["arm_b"] = {"label": arm_b.label, "env": arm_b.env, "repo": args.repo_b or repo_dir}
    return plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TurboCraft2 Interleaved A/B & Thermal-Stabilized Metal Harness")
    parser.add_argument("--mode", required=True, choices=("baseline", "ablations", "capacity", "ab"))
    parser.add_argument("--repo-dir", default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--py-bin", default=sys.executable)
    parser.add_argument("--params-dir", default="", help="AF2 params dir (defaults to BINDCRAFT_AF2_PARAMS or repo-relative params/ or bindcraft/weights/alphafold/)")
    parser.add_argument("--case", default="medium_457", help="Micro case for --mode ab / --mode ablations (small_179, medium_457, large_617)")
    parser.add_argument("--probe-mode", default="", help="grad, val, or both (defaults vary by --mode)")
    parser.add_argument("--repeats", type=int, default=3, help="Interleaved A/B rounds (or reps per baseline case)")
    parser.add_argument("--warmup-reps", type=int, default=2)
    parser.add_argument("--timed-reps", type=int, default=5)
    parser.add_argument("--cooldown-s", type=float, default=15.0, help="Pause in seconds after N >= 480 runs")
    parser.add_argument("--cooldown-all-s", type=float, default=0.0, help="Optional pause in seconds after N < 480 runs")
    parser.add_argument("--timeout-s", type=float, default=900.0)
    parser.add_argument("--no-timing", action="store_true", help="Do not set METALJAX_TIMING=1")
    parser.add_argument("--ablations", default=",".join(ALL_ABLATIONS), help="Comma-separated ablation subset")
    parser.add_argument("--mlx-ops-mb", default="64,512", help="OPS,MB pair for mlx_cbuf_ops_mb ablation B arm")
    parser.add_argument("--capacity-lens", default=",".join(str(n) for n in DEFAULT_CAPACITY_LENS))
    parser.add_argument("--arm-a", default="", help="Arm A spec: label or label:KEY=VAL,KEY2=VAL2")
    parser.add_argument("--arm-b", default="", help="Arm B spec: label or label:KEY=VAL,KEY2=VAL2")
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

    plan = build_plan(args, repo_dir, params_dir)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    if args.mode in ("baseline", "capacity", "ab") and (not params_dir or not os.path.isdir(params_dir)):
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

    telemetry = collect_host_telemetry(py_bin)
    enable_timing = not args.no_timing
    work_root = tempfile.mkdtemp(prefix="tc2_metal_ab_")
    output: dict[str, Any] = {
        "schema_version": "tc2_metal_ab_v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "plan": plan,
        "host_telemetry": telemetry,
        "results": {},
    }

    try:
        if args.mode == "baseline":
            probe_modes = _parse_modes(args.probe_mode, "both")
            cases = build_baseline_cases()
            arm = ArmSpec("v1.2.0_metal_default", env={}, fast_kernels=True, length_bucket_size=32)
            results: dict[str, Any] = {}
            for case in cases:
                case_res: dict[str, Any] = {}
                for pm in probe_modes:
                    print(f"[BASELINE] {case.name} ({pm}) x{args.repeats} ...", flush=True)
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
                modes = ["grad"] if ab_case.probe_kind != "af2" else probe_modes
                for pm in modes:
                    key = f"{ab_name}_{pm}" if len(modes) > 1 else ab_name
                    results[key] = run_interleaved_ab(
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
                    )
            output["results"] = results

        elif args.mode == "capacity":
            lens = [int(x.strip()) for x in args.capacity_lens.split(",") if x.strip()]
            probe_modes = _parse_modes(args.probe_mode, "both")
            cases = build_capacity_cases(lens)
            arm = ArmSpec("capacity_unchunked", env={}, fast_kernels=True, length_bucket_size=32, subbatch_size=None)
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
            case_spec_m = _find_micro_case(args.case)
            case = CaseSpec(case_spec_m.name, case_spec_m.target_preset, case_spec_m.binder_len)
            probe_modes = _parse_modes(args.probe_mode, "grad")
            parsed_a = parse_arm_spec(args.arm_a)
            parsed_b = parse_arm_spec(args.arm_b)
            arm_a = ArmSpec(
                label=parsed_a.label,
                env=parsed_a.env,
                repo_dir=args.repo_a or repo_dir,
                fast_kernels=_parse_bool(args.fast_kernels_a),
                length_bucket_size=args.bucket_a,
                exact_pad_len=args.exact_pad_a,
            )
            arm_b = ArmSpec(
                label=parsed_b.label,
                env=parsed_b.env,
                repo_dir=args.repo_b or repo_dir,
                fast_kernels=_parse_bool(args.fast_kernels_b),
                length_bucket_size=args.bucket_b,
                exact_pad_len=args.exact_pad_b,
            )
            results = {}
            for pm in probe_modes:
                results[pm] = run_interleaved_ab(
                    name=f"{case.name}_{pm}",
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
                )
            output["results"] = results

        if args.output_json:
            out_path = Path(args.output_json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
            print(f"[SAVED] {out_path}", flush=True)
        return 0
    finally:
        shutil.rmtree(work_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
