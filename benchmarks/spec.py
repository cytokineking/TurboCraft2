# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
"""Canonical benchmark epoch specification, workload tiers, and hardware SKU taxonomy."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any

# Canonical Stack Epochs (immutable dependency locks per hardware backend)
CUDA13_EPOCH_ID = "cuda13-jax0.11.2-cueq0.14.0-e1"
METAL_EPOCH_ID = "metal-jax0.11.2-metaljax0.11.9-e1"
METAL_FBC7_EPOCH_ID = "metal-jax0.11.2-metaljax0.11.9-fbc7-e2"
TPU_EPOCH_ID = "tpu-jax0.11.2-libtpu0.0.48.1-e1"

# Immutable reference commits for Epoch 1
UPSTREAM_PARENT_VERSION = "b972681"
UPSTREAM_PARENT_SHA = "b972681f4910fd4e343f06b70d6b86cde0b22896"
CANARY_ANCHOR_VERSION = "v1.0.0"
CANARY_ANCHOR_SHA = "2ddb1e2b7b580b64832689f63615ae136e71cff1"

# Symmetric log-ratio Canary host-qualification thresholds:
#   abs_log = |ln(current_time / stored_reference_time)|
# Checked symmetrically in BOTH directions (too slow OR unexpectedly fast).
CANARY_GPU_GREEN = 0.03       # <= ~3.0%
CANARY_GPU_AMBER = 0.08       # <= ~8.3%
CANARY_COMPILE_GREEN = 0.05   # <= ~5.1%
CANARY_COMPILE_AMBER = 0.15   # <= ~16.2%

# Host preflight gates for NVIDIA GPUs
PREFLIGHT_MIN_POWER_RATIO = 0.95
PREFLIGHT_MAX_IDLE_MIB = 512.0
PREFLIGHT_MAX_IDLE_TEMP_C = 55.0

# Default 140-round BindCraft2 stage schedule (screen/refine/anneal/harden/mutate)
EXPECTED_DEFAULT_STAGE_ROUNDS = {
    "screen": 50,
    "refine": 25,
    "anneal": 45,
    "harden": 5,
    "mutate": 15,
}
EXPECTED_DEFAULT_TOTAL_ROUNDS = 140

# Realized pdl1_varlen [60, 100] trajectory binder lengths under campaign_seed=0
# T1=74 (gb=96, pb=192), T2=63 (gb=64, pb=192), T3=70 (gb=96, pb=192), T4=94 (gb=96, pb=224)
PDL1_VARLEN_EXPECTED_LENGTHS = (74, 63, 70, 94)


@dataclass(frozen=True)
class MicroCaseSpec:
    name: str
    size_label: str
    target_preset: str
    binder_len: int
    expected_real_len: int
    # Pre-v1.0.2 per-chain grad pad retained for backwards-compatible CUDA Epoch-1 ledger comparisons.
    expected_grad_pad: int
    expected_val_pad: int
    # Complex-aligned grad pad (v1.0.2+ with length_bucket_size=32); matches actual pad on v1.2.0 Metal/CUDA.
    expected_grad_pad_aligned: int | None = None
    grad_model: str = "model_1_multimer_v3"
    grad_recycles: int = 1
    grad_dropout: bool = False
    val_model: str = "model_4_multimer_v3"
    val_recycles: int = 3
    val_dropout: bool = False
    warmup_reps: int = 2
    timed_reps: int = 5


MICRO_CASES: tuple[MicroCaseSpec, ...] = (
    # Single-designed-chain gradient padding aligns total complex residues to DEFAULT_LENGTH_BUCKET=32
    # (matching bindcraft.af2.padded_prediction_complex: 115+64=179->192, 387+70=457->480, 387+230=617->640).
    MicroCaseSpec(
        name="small_179",
        size_label="Small (179 aa)",
        target_preset="hPDL1",
        binder_len=64,
        expected_real_len=179,
        expected_grad_pad=179,
        expected_grad_pad_aligned=192,
        expected_val_pad=192,
        warmup_reps=2,
        timed_reps=7,
    ),
    MicroCaseSpec(
        name="medium_457",
        size_label="Medium (457 aa)",
        target_preset="hIL2R",
        binder_len=70,
        expected_real_len=457,
        expected_grad_pad=483,
        expected_grad_pad_aligned=480,
        expected_val_pad=480,
        warmup_reps=2,
        timed_reps=5,
    ),
    MicroCaseSpec(
        name="large_617",
        size_label="Large (617 aa)",
        target_preset="hIL2R",
        binder_len=230,
        expected_real_len=617,
        expected_grad_pad=643,
        expected_grad_pad_aligned=640,
        expected_val_pad=640,
        warmup_reps=2,
        timed_reps=5,
    ),
)

# Canary runs Small (grad+val) and Medium (grad) on the frozen epoch anchor (v1.0.0)
CANARY_PROBE_NAMES: tuple[tuple[str, str], ...] = (
    ("small_179", "grad"),
    ("small_179", "val"),
    ("medium_457", "grad"),
)
# Metal canary probe set mirrors CUDA probes once a v1.2.0+ Metal anchor is calibrated.
METAL_CANARY_PROBE_NAMES: tuple[tuple[str, str], ...] = CANARY_PROBE_NAMES


def resolve_expected_grad_pad(
    case: MicroCaseSpec,
    *,
    complex_aligned: bool = True,
) -> int:
    """Return complex-aligned (v1.0.2+: 192/480/640) or legacy per-chain (179/483/643) grad pad."""
    if complex_aligned and case.expected_grad_pad_aligned is not None:
        return case.expected_grad_pad_aligned
    return case.expected_grad_pad

# All 6 required Canary metric keys (every one must be finite & > 0 to qualify a host)
CANARY_REQUIRED_KEYS: tuple[str, ...] = tuple(
    f"{case_name}_{mode}_{suffix}"
    for case_name, mode in CANARY_PROBE_NAMES
    for suffix in ("gpu_ms", "compile_s")
)


@dataclass(frozen=True)
class CampaignCaseSpec:
    name: str
    label: str
    example_relpath: str
    binder_lengths: tuple[int, int] | None  # None for scaffolded modalities (e.g., VHH)
    n_trajs: int
    seq_candidates: int
    workers_per_gpu: int | str = 1
    run_prewarmed_after_design: bool = False
    run_explicit_warmup: bool = False
    fast_kernels_override: bool | None = None  # None = arm default; False = parity test
    hero_only: bool = False
    expected_lengths: tuple[int, ...] | None = None
    extra_relaxed_sets: tuple[str, ...] = ()


CAMPAIGN_CASES: tuple[CampaignCaseSpec, ...] = (
    CampaignCaseSpec(
        name="pdl1_fixed",
        label="PD-L1 Small Fixed (179 aa, sc=10)",
        example_relpath="examples/pdl1.json",
        binder_lengths=(64, 64),
        n_trajs=3,
        seq_candidates=10,
        workers_per_gpu=1,
        run_prewarmed_after_design=True,
        run_explicit_warmup=True,
        expected_lengths=(64, 64, 64),
    ),
    CampaignCaseSpec(
        name="pdl1_varlen",
        label="PD-L1 Varlen ([60,100], 4 trajs)",
        example_relpath="examples/pdl1.json",
        binder_lengths=(60, 100),
        n_trajs=4,
        seq_candidates=2,
        workers_per_gpu=1,
        expected_lengths=PDL1_VARLEN_EXPECTED_LENGTHS,
    ),
    CampaignCaseSpec(
        name="il2r_medium",
        label="IL-2R Medium Fixed (457 aa)",
        example_relpath="examples/il2_receptor.json",
        binder_lengths=(70, 70),
        n_trajs=2,
        seq_candidates=2,
        workers_per_gpu=1,
        expected_lengths=(70, 70),
        extra_relaxed_sets=("min_receptor_chains_contacted_final=0",),
    ),
    # Hero-GPU-only supplemental validation & policy checks
    CampaignCaseSpec(
        name="pdl1_vhh",
        label="PD-L1 VHH Multimer-Val (242/244 aa)",
        example_relpath="examples/pdl1_vhh.json",
        binder_lengths=None,
        n_trajs=2,
        seq_candidates=4,
        workers_per_gpu=1,
        hero_only=False,
        extra_relaxed_sets=(
            "min_scaffold_sequence_retained_final=0",
            "min_monomer_plddt_final=0",
            "max_off_paratope_contact_final=1.0",
            "filters.Framework_Packing_Fraction.threshold=1.0",
            "filters.Framework_Packing_Fraction.higher=false",
        ),
    ),
    CampaignCaseSpec(
        name="pdl1_auto_workers",
        label="PD-L1 Default Worker Policy (auto, 6t)",
        example_relpath="examples/pdl1.json",
        binder_lengths=(64, 64),
        n_trajs=6,
        seq_candidates=2,
        workers_per_gpu="auto",
        hero_only=True,
        expected_lengths=(64, 64, 64, 64, 64, 64),
    ),
    CampaignCaseSpec(
        name="pdl1_fast_off",
        label="PD-L1 fast_kernels=false Parity (1t)",
        example_relpath="examples/pdl1.json",
        binder_lengths=(64, 64),
        n_trajs=1,
        seq_candidates=2,
        workers_per_gpu=1,
        fast_kernels_override=False,
        hero_only=True,
        expected_lengths=(64,),
    ),
)


@dataclass(frozen=True)
class CapacityRungSpec:
    total_len: int
    target_preset: str
    binder_len: int
    model: str = "model_1_multimer_v3"
    num_recycle: int = 1
    dropout: bool = False


# Fixed chain layout per rung: 179 uses hPDL1 (115 aa), >=457 uses hIL2R (387 aa)
CAPACITY_RUNGS: tuple[CapacityRungSpec, ...] = (
    CapacityRungSpec(179, "hPDL1", 64),
    CapacityRungSpec(457, "hIL2R", 70),
    CapacityRungSpec(617, "hIL2R", 230),
    CapacityRungSpec(768, "hIL2R", 381),
    CapacityRungSpec(896, "hIL2R", 509),
    CapacityRungSpec(1024, "hIL2R", 637),
    CapacityRungSpec(1152, "hIL2R", 765),
    CapacityRungSpec(1280, "hIL2R", 893),
    CapacityRungSpec(1408, "hIL2R", 1021),
    CapacityRungSpec(1536, "hIL2R", 1149),
    CapacityRungSpec(1664, "hIL2R", 1277),
    CapacityRungSpec(1792, "hIL2R", 1405),
    CapacityRungSpec(1920, "hIL2R", 1533),
    CapacityRungSpec(2048, "hIL2R", 1661),
)


# Base relaxed-filter overrides shared identically across b972681, v1.0.0, and v1.0.1+.
# Explicitly specifies `higher=false` on upper-bound filters (like Binder_RMSD) so modalities
# that don't declare them in default.json don't inherit build_filters()'s default `higher=True`.
BASE_RELAXED_FILTER_SETS: tuple[str, ...] = (
    "save_failed_refolds=true",
    "min_plddt_screen=0",
    "min_plddt_refine=0",
    "min_plddt_anneal=0",
    "min_plddt_harden=0",
    "min_plddt_mutate=0",
    "min_plddt_final=0",
    "min_iptm_anneal=0",
    "min_iptm_harden=0",
    "min_iptm_mutate=0",
    "min_iptm_final=0",
    "confidence_floor=0",
    "betasheet_reopt_trigger=1.0",
    "filters.Unbound_Binder_pLDDT.threshold=0",
    "filters.Unbound_Binder_pLDDT.higher=true",
    "filters.pTM.threshold=0",
    "filters.pTM.higher=true",
    "filters.i_pTM.threshold=0",
    "filters.i_pTM.higher=true",
    "filters.i_pAE.threshold=100",
    "filters.i_pAE.higher=false",
    "filters.Backbone_Clashes.threshold=9999",
    "filters.Backbone_Clashes.higher=false",
    "filters.Interface_Residues.threshold=0",
    "filters.Interface_Residues.higher=true",
    "filters.Binder_RMSD.threshold=999",
    "filters.Binder_RMSD.higher=false",
)


def build_campaign_cli_args(
    *,
    example_path: str,
    proj_dir: str,
    case: CampaignCaseSpec,
    arm_supports_fast_kernels: bool,
    n_trajs_override: int | None = None,
    fast_kernels: bool | None = None,
) -> list[str]:
    """Build exact deterministic `design` CLI arguments compatible with b972681, v1.0.0, and v1.0.1+."""
    n_trajs = case.n_trajs if n_trajs_override is None else int(n_trajs_override)
    args: list[str] = [
        "design",
        example_path,
        "--core",
        "benchmark",
        "--set",
        f"project_folder={proj_dir}",
        "--set",
        f"workers_per_gpu={case.workers_per_gpu}",
        "--set",
        "resume=false",
        "--set",
        f"max_trajectories={n_trajs}",
        "--set",
        f"number_of_final_designs={n_trajs * case.seq_candidates + 10}",
        "--set",
        f"sequence_candidates={case.seq_candidates}",
        "--set",
        f"enough_passing_sequences={case.seq_candidates}",
    ]
    if case.binder_lengths is not None:
        args.extend(["--set", f"binder_lengths={json.dumps(list(case.binder_lengths))}"])
    effective_fk = case.fast_kernels_override if fast_kernels is None else fast_kernels
    if arm_supports_fast_kernels and effective_fk is not None:
        args.extend(["--set", f"fast_kernels={'true' if effective_fk else 'false'}"])
    for ov in BASE_RELAXED_FILTER_SETS:
        args.extend(["--set", ov])
    for ov in case.extra_relaxed_sets:
        args.extend(["--set", ov])
    return args


def build_warmup_cli_args(
    *,
    example_path: str,
    proj_dir: str,
    case: CampaignCaseSpec,
    fast_kernels: bool | None = None,
) -> list[str]:
    """Build exact `warmup` CLI arguments matching `build_campaign_cli_args`."""
    args: list[str] = [
        "warmup",
        example_path,
        "--core",
        "benchmark",
        "--set",
        f"project_folder={proj_dir}",
        "--set",
        f"workers_per_gpu={case.workers_per_gpu}",
        "--set",
        f"sequence_candidates={case.seq_candidates}",
        "--set",
        f"enough_passing_sequences={case.seq_candidates}",
    ]
    if case.binder_lengths is not None:
        args.extend(["--set", f"binder_lengths={json.dumps(list(case.binder_lengths))}"])
    effective_fk = case.fast_kernels_override if fast_kernels is None else fast_kernels
    if effective_fk is not None:
        args.extend(["--set", f"fast_kernels={'true' if effective_fk else 'false'}"])
    for ov in BASE_RELAXED_FILTER_SETS:
        args.extend(["--set", ov])
    for ov in case.extra_relaxed_sets:
        args.extend(["--set", ov])
    return args


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _tpu_chip_count_from_telemetry(telemetry: dict[str, Any]) -> int | None:
    raw_chips = telemetry.get("tpu_chip_count")
    if raw_chips is not None:
        try:
            n = int(raw_chips)
            if n > 0:
                return n
        except (TypeError, ValueError):
            pass
    accel_type = str(telemetry.get("tpu_accelerator_type") or "").strip().lower()
    if accel_type:
        m = re.match(r"^v(\d+)([a-z]*)-(\d+)$", accel_type)
        if m:
            gen = int(m.group(1))
            suffix = m.group(2)
            cnt = int(m.group(3))
            if cnt > 0:
                if (gen == 4 and suffix == "") or (gen == 5 and suffix == "p"):
                    return max(1, min(cnt // 2 if cnt >= 2 else 1, 4))
                return min(cnt, 8)
    return None


def classify_hardware_sku(telemetry: dict[str, Any]) -> str:
    """Return a narrow, form-factor-and-TDP-qualified hardware SKU slug."""
    backend = str(telemetry.get("backend") or "").lower()
    if backend == "metal" or telemetry.get("apple_chip"):
        chip = _slug(str(telemetry.get("apple_chip") or telemetry.get("cpu_model") or "apple_silicon"))
        mem_gb = int(round(float(telemetry.get("system_ram_gib") or 0)))
        return f"{chip}_{mem_gb}gb" if mem_gb else chip
    if backend == "tpu" or telemetry.get("tpu_device_kind"):
        kind = _slug(str(telemetry.get("tpu_device_kind") or telemetry.get("tpu_accelerator_type") or "tpu"))
        if not kind.startswith("tpu"):
            kind = f"tpu_{kind}"
        chip_count = _tpu_chip_count_from_telemetry(telemetry)
        if chip_count is not None and not re.search(rf"_{chip_count}(?:chip)?$", kind):
            kind = f"{kind}_{chip_count}chip"
        hbm_gib = int(round(float(telemetry.get("tpu_hbm_gib") or telemetry.get("tpu_hbm_usable_gib") or 0)))
        return f"{kind}_{hbm_gib}gb" if hbm_gib else kind

    name = str(telemetry.get("gpu_name") or "unknown_gpu")
    name_l = name.lower()
    mem_gib = int(round(float(telemetry.get("gpu_memory_total_mib") or 0) / 1024.0))
    tdp = float(telemetry.get("power_default_limit_w") or telemetry.get("power_limit_w") or 0.0)
    tdp_bucket = int(round(tdp / 25.0) * 25) if tdp > 0 else 0

    if "rtx pro 6000" in name_l:
        if "max-q" in name_l or (0 < tdp <= 350):
            variant = "maxq"
        elif "server" in name_l:
            variant = "server"
        else:
            variant = "blackwell"
        base = f"rtx_pro_6000_{variant}_{mem_gib or 96}gb"
    elif "h100" in name_l:
        if "sxm" in name_l or tdp >= 500:
            ff = "sxm5"
        elif "nvl" in name_l:
            ff = "nvl"
        else:
            ff = "pcie"
        base = f"h100_{ff}_{mem_gib or 80}gb"
    elif "h200" in name_l:
        ff = "sxm" if ("sxm" in name_l or tdp >= 500) else "nvl"
        base = f"h200_{ff}_{mem_gib or 141}gb"
    elif "a100" in name_l:
        ff = "sxm4" if ("sxm" in name_l or tdp >= 350) else "pcie"
        base = f"a100_{ff}_{mem_gib or 80}gb"
    elif "l40s" in name_l:
        mem_label = 48 if (44 <= mem_gib <= 49) else (mem_gib or 48)
        base = f"l40s_{mem_label}gb"
    elif "l40" in name_l:
        mem_label = 48 if (44 <= mem_gib <= 49) else (mem_gib or 48)
        base = f"l40_{mem_label}gb"
    elif "b200" in name_l:
        base = f"b200_{mem_gib or 180}gb"
    else:
        base = f"{_slug(name)}_{mem_gib}gb" if mem_gib else _slug(name)

    return f"{base}_{tdp_bucket}w" if tdp_bucket > 0 else base


def evaluate_canary_gate(
    current_metrics: dict[str, float],
    reference_metrics: dict[str, float],
    *,
    required_keys: tuple[str, ...] = CANARY_REQUIRED_KEYS,
) -> dict[str, Any]:
    """Evaluate symmetric log-ratio Canary host gate across ALL required GPU & compile probes.

    Returns status in {'green', 'amber', 'red', 'failed'}:
      - 'failed' if any required key is missing or non-positive in either current or reference.
      - 'green' / 'amber' / 'red' based on the worst component symmetric |ln(cur / ref)|.
    """
    missing_cur: list[str] = []
    missing_ref: list[str] = []
    components: dict[str, dict[str, Any]] = {}
    worst_rank = 0
    rank_to_label = {0: "green", 1: "amber", 2: "red"}

    keys_to_check = required_keys if required_keys else tuple(sorted(reference_metrics.keys()))
    for key in keys_to_check:
        ref_val = reference_metrics.get(key)
        cur_val = current_metrics.get(key)
        if ref_val is None or not math.isfinite(float(ref_val)) or float(ref_val) <= 0:
            missing_ref.append(key)
            continue
        if cur_val is None or not math.isfinite(float(cur_val)) or float(cur_val) <= 0:
            missing_cur.append(key)
            continue
        is_compile = ("compile" in key) or ("cold" in key)
        green_lim = CANARY_COMPILE_GREEN if is_compile else CANARY_GPU_GREEN
        amber_lim = CANARY_COMPILE_AMBER if is_compile else CANARY_GPU_AMBER
        ratio = float(cur_val) / float(ref_val)
        abs_log = abs(math.log(ratio))
        if abs_log <= green_lim:
            c_rank = 0
        elif abs_log <= amber_lim:
            c_rank = 1
        else:
            c_rank = 2
        worst_rank = max(worst_rank, c_rank)
        components[key] = {
            "kind": "compile" if is_compile else "gpu",
            "current": round(float(cur_val), 4),
            "reference": round(float(ref_val), 4),
            "ratio": round(ratio, 4),
            "abs_log_ratio": round(abs_log, 4),
            "green_limit": green_lim,
            "amber_limit": amber_lim,
            "status": rank_to_label[c_rank],
        }

    if missing_cur or missing_ref or not components:
        return {
            "status": "failed",
            "missing_current": missing_cur,
            "missing_reference": missing_ref,
            "components": components,
        }
    return {
        "status": rank_to_label[worst_rank],
        "missing_current": [],
        "missing_reference": [],
        "components": components,
    }
