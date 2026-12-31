# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Behavioral tests for the TurboCraft2 Epoch-Ledger benchmark suite and SVG plot generator."""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from benchmarks import LEDGER_SCHEMA_VERSION, events
from benchmarks.ledger import (
    check_canary_against_ledger,
    extract_canary_metrics,
    load_epoch_ledger,
    verify_campaign_pairing,
    write_ledger_record,
)
from benchmarks.plot import emit_markdown_summary, generate_all_plots, render_cold_breakdown_svg
from benchmarks.spec import (
    BASE_RELAXED_FILTER_SETS,
    CAMPAIGN_CASES,
    CANARY_ANCHOR_SHA,
    CUDA13_EPOCH_ID,
    METAL_EPOCH_ID,
    UPSTREAM_PARENT_VERSION,
    build_campaign_cli_args,
    build_warmup_cli_args,
    classify_hardware_sku,
    evaluate_canary_gate,
)
from benchmarks.suite import _classify_capacity_failure, parse_arm_specs, parse_campaign_outputs
from benchmarks.telemetry import POLLUTED_ENV_KEYS, check_host_preflight, make_hermetic_env


def test_hardware_sku_classification_separates_form_factors_and_tdps():
    assert classify_hardware_sku({
        "backend": "cuda",
        "gpu_name": "NVIDIA H100 80GB HBM3",
        "gpu_memory_total_mib": 81559,
        "power_default_limit_w": 700,
    }) == "h100_sxm5_80gb_700w"
    assert classify_hardware_sku({
        "backend": "cuda",
        "gpu_name": "NVIDIA H100 PCIe",
        "gpu_memory_total_mib": 81559,
        "power_default_limit_w": 350,
    }) == "h100_pcie_80gb_350w"
    assert classify_hardware_sku({
        "backend": "cuda",
        "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
        "gpu_memory_total_mib": 97887,
        "power_default_limit_w": 600,
    }) == "rtx_pro_6000_blackwell_96gb_600w"
    assert classify_hardware_sku({
        "backend": "cuda",
        "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
        "gpu_memory_total_mib": 97887,
        "power_default_limit_w": 300,
    }) == "rtx_pro_6000_maxq_96gb_300w"
    assert classify_hardware_sku({
        "backend": "cuda",
        "gpu_name": "NVIDIA L40S",
        "gpu_memory_total_mib": 46068,
        "power_default_limit_w": 350,
    }) == "l40s_48gb_350w"
    assert classify_hardware_sku({
        "backend": "metal",
        "apple_chip": "Apple M5 Max",
        "system_ram_gib": 128.0,
    }) == "apple_m5_max_128gb"


def test_four_cache_hermetic_env_and_preflight(tmp_path, monkeypatch):
    assert "XLA_PYTHON_CLIENT_ALLOCATOR" in POLLUTED_ENV_KEYS
    assert "XLA_CLIENT_MEM_FRACTION" in POLLUTED_ENV_KEYS
    for key, val in (
        ("AFM_DISABLE", "1"),
        ("BC2_FAST_KERNELS", "0"),
        ("XLA_FLAGS", "--some_flag=1"),
        ("JAX_THREEFRY_GPU_KERNEL_LOWERING", "1"),
        ("JAX_PLATFORMS", "cpu"),
        ("PYTHONOPTIMIZE", "2"),
        ("XLA_PYTHON_CLIENT_ALLOCATOR", "default"),
        ("XLA_CLIENT_MEM_FRACTION", "0.5"),
    ):
        monkeypatch.setenv(key, val)
    env, paths = make_hermetic_env(
        repo_dir=str(tmp_path / "repo"),
        params_dir=str(tmp_path / "params"),
        isolation_root=str(tmp_path / "iso"),
        cuda_visible_devices="GPU-1234",
    )
    for k in (
        "AFM_DISABLE",
        "BC2_FAST_KERNELS",
        "XLA_FLAGS",
        "JAX_THREEFRY_GPU_KERNEL_LOWERING",
        "JAX_PLATFORMS",
        "PYTHONOPTIMIZE",
        "XLA_PYTHON_CLIENT_ALLOCATOR",
        "XLA_CLIENT_MEM_FRACTION",
    ):
        assert k not in env
    env_override, _ = make_hermetic_env(
        repo_dir=str(tmp_path / "repo"),
        params_dir=str(tmp_path / "params"),
        isolation_root=str(tmp_path / "iso"),
        extra_env={"XLA_PYTHON_CLIENT_ALLOCATOR": "default"},
    )
    assert env_override["XLA_PYTHON_CLIENT_ALLOCATOR"] == "default"
    cache_vals = {env["XDG_CACHE_HOME"], env["JAX_COMPILATION_CACHE_DIR"], env["TRITON_CACHE_DIR"], env["CUDA_CACHE_PATH"]}
    assert len(cache_vals) == 4
    assert all(Path(p).is_dir() for p in paths.values())
    assert env["CUDA_VISIBLE_DEVICES"] == "GPU-1234"

    good_cuda_pkgs = {
        "jax": "0.11.2",
        "jaxlib": "0.11.2",
        "jax-cuda13-plugin": "0.11.2",
        "jax-cuda13-pjrt": "0.11.2",
        "cuequivariance": "0.14.0",
        "cuequivariance-jax": "0.14.0",
        "cuequivariance-ops-cu13": "0.14.0",
        "cuequivariance-ops-jax-cu13": "0.14.0",
    }
    assert check_host_preflight(
        {"backend": "cuda", "packages": good_cuda_pkgs, "power_limit_w": 600, "power_default_limit_w": 600, "idle_memory_used_mib": 120, "idle_temp_c": 38},
        expected_epoch=CUDA13_EPOCH_ID,
    )["ok"] is True
    assert check_host_preflight(
        {"backend": "cuda", "packages": {**good_cuda_pkgs, "jaxlib": "0.0"}, "power_limit_w": 600, "power_default_limit_w": 600, "idle_memory_used_mib": 120, "idle_temp_c": 38},
        expected_epoch=CUDA13_EPOCH_ID,
    )["ok"] is False
    assert check_host_preflight(
        {"backend": "metal", "packages": {"jax": "0.11.2", "jaxlib": "0.11.2", "metaljax": "0.11.9+fbc7"}},
        expected_epoch=METAL_EPOCH_ID,
    )["ok"] is True
    assert check_host_preflight(
        {"backend": "metal", "packages": {"jax": "0.11.2", "jaxlib": "0.11.2", "metaljax": "0.11.9+unknown"}},
        expected_epoch=METAL_EPOCH_ID,
    )["ok"] is False
    assert check_host_preflight({"backend": "cpu", "packages": good_cuda_pkgs}, expected_epoch=CUDA13_EPOCH_ID)["ok"] is False

    with pytest.raises(ValueError, match="Unpinned arm"):
        parse_arm_specs("v1.0.1")
    with pytest.raises(ValueError, match="Floating ref"):
        parse_arm_specs("v1.0.1=HEAD")
    assert parse_arm_specs("b972681,v1.0.0,v1.0.1=a1388f5") == [("b972681", "b972681"), ("v1.0.0", "v1.0.0"), ("v1.0.1", "a1388f5")]


def test_base_relaxed_filters_omit_multichain_override_and_cases_resolve():
    from bindcraft.settings import build_design_settings, parse_setting_overrides, read_settings

    assert "min_receptor_chains_contacted_final=0" not in BASE_RELAXED_FILTER_SETS
    il2r = next(c for c in CAMPAIGN_CASES if c.name == "il2r_medium")
    assert "min_receptor_chains_contacted_final=0" in il2r.extra_relaxed_sets

    repo_root = Path(__file__).resolve().parent.parent
    for cname in ("pdl1_fixed", "pdl1_varlen", "il2r_medium", "pdl1_vhh"):
        case = next(c for c in CAMPAIGN_CASES if c.name == cname)
        args = build_campaign_cli_args(
            example_path=str(repo_root / case.example_relpath),
            proj_dir="proj_test",
            case=case,
            arm_supports_fast_kernels=True,
            fast_kernels=True,
        )
        ov = [args[i + 1] for i in range(len(args) - 1) if args[i] == "--set"]
        if cname == "il2r_medium":
            assert "min_receptor_chains_contacted_final=0" in ov
        else:
            assert "min_receptor_chains_contacted_final=0" not in ov
        ds = build_design_settings(read_settings(str(repo_root / case.example_relpath), parse_setting_overrides(ov)))
        assert ds.filters["Binder_RMSD"].higher is False and ds.filters["Binder_RMSD"].threshold >= 999.0
        for fname, fobj in ds.filters.items():
            if not fobj.mandatory:
                continue
            if fobj.higher:
                assert fobj.threshold <= 0.0, f"{cname} lower-bound {fname} not relaxed: {fobj}"
            else:
                assert fobj.threshold >= 1.0, f"{cname} upper-bound {fname} not relaxed: {fobj}"

    pdl1_fixed = next(c for c in CAMPAIGN_CASES if c.name == "pdl1_fixed")
    args_up = build_campaign_cli_args(
        example_path="examples/pdl1.json",
        proj_dir="p",
        case=pdl1_fixed,
        arm_supports_fast_kernels=False,
        fast_kernels=True,
    )
    assert not any("fast_kernels=" in a for a in args_up)
    wu_args = build_warmup_cli_args(example_path="examples/pdl1.json", proj_dir="p", case=pdl1_fixed, fast_kernels=True)
    assert wu_args[0] == "warmup" and "enough_passing_sequences=10" in wu_args


def test_event_reader_keeps_partial_evidence_and_reports_bad_lines(tmp_path):
    log = events.EventLog(tmp_path / "events.jsonl", run_id="r", arm="A", build_id="b", host="h", stage="synthetic")
    minimal = dict(log.identity, event="attempt", schema=events.SCHEMA)
    log.path.write_bytes(b"\n".join([
        json.dumps(minimal).encode(),
        b"{}",
        b"\xff",
        b'{"invalid":NaN}',
        json.dumps(dict(minimal, start_ns=10, end_ns=2)).encode(),
        json.dumps(dict(minimal, cache="assumed")).encode(),
        json.dumps(dict(minimal, outcome="compile_failed")).encode(),
        b'{"event":',
    ]))
    with pytest.warns(UserWarning) as issues:
        first, failed = events.read_events(log.path)
    assert len(issues) == 6
    assert first["cache"] == "unknown" and first["pid"] is first["start_ns"] is None
    assert failed["outcome"] == "compile_failed"
    with pytest.raises(ValueError, match="jsonl:2:"):
        list(events.read_events(log.path, strict=True))


def _write_losses_csv(proj: Path, design_name: str, *, repeat_round_one: bool = False, fractional: bool = False) -> None:
    counts = {"screen": 50, "refine": 25, "anneal": 45, "harden": 5, "mutate": 15}
    d = proj / "1_Trajectories" / design_name
    d.mkdir(parents=True, exist_ok=True)
    lines = ["loss,phase,round"]
    for phase, n in counts.items():
        for r in range(1, n + 1):
            rnd = f"{r}.5" if fractional else str(1 if repeat_round_one else r)
            lines.append(f"0.5,{phase},{rnd}")
    (d / "losses.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_real_stage_table_parsing_empty_rejection_and_out_of_order_workers(tmp_path):
    empty_res = parse_campaign_outputs(
        proj_path=tmp_path / "empty_proj",
        process_wall_s=10.0,
        returncode=0,
        timed_out=False,
        traj_header_ts={},
        mpnn_start_ts=[],
        campaign_done_ts=9.5,
        workers_per_gpu=1,
        expected_n_trajs=2,
        expected_seq_candidates=2,
        expected_lengths=(64, 64),
    )
    assert empty_res["ok"] is False
    assert verify_campaign_pairing({"ok": True}, {"ok": True})["paired"] is False
    assert verify_campaign_pairing(empty_res, empty_res)["paired"] is False

    proj = tmp_path / "real_proj"
    (proj / "1_Trajectories").mkdir(parents=True)
    (proj / "2_Refolded").mkdir(parents=True)
    (proj / "campaign_metadata.json").write_text(json.dumps({"version": "1.3.0", "runtime": {"cuda": 13}}), encoding="utf-8")
    (proj / "1_Trajectories" / "!_Trajectories.csv").write_text(
        "design,trajectory,length,hash,terminated,Timing\n"
        "pdl1_l64_h1,1,64,aaaa1111,,worker=0;start=1000.0;design=60.0;compiled=1\n"
        "pdl1_l64_h2,2,64,bbbb2222,,worker=0;start=1075.0;design=28.0;compiled=0\n",
        encoding="utf-8",
    )
    (proj / "2_Refolded" / "!_Refolded.csv").write_text(
        "design,outcome\n"
        "pdl1_l64_h1_candidate1,passed\npdl1_l64_h1_candidate2,passed\n"
        "pdl1_l64_h2_candidate1,passed\npdl1_l64_h2_candidate2,passed\n",
        encoding="utf-8",
    )
    common = dict(
        proj_path=proj, process_wall_s=120.0, returncode=0, timed_out=False,
        traj_header_ts={1: 4.0, 2: 79.0}, mpnn_start_ts=[64.0, 107.0],
        campaign_done_ts=116.0, workers_per_gpu=1,
        expected_n_trajs=2, expected_seq_candidates=2, expected_lengths=(64, 64),
    )
    assert any("losses trace mismatch" in e for e in parse_campaign_outputs(**common)["integrity_errors"])

    _write_losses_csv(proj, "pdl1_l64_h1", repeat_round_one=True)
    _write_losses_csv(proj, "pdl1_l64_h2", repeat_round_one=True)
    assert parse_campaign_outputs(**common)["ok"] is False

    _write_losses_csv(proj, "pdl1_l64_h1", fractional=True)
    assert parse_campaign_outputs(**common)["ok"] is False

    _write_losses_csv(proj, "pdl1_l64_h1")
    _write_losses_csv(proj, "pdl1_l64_h2")
    no_markers = parse_campaign_outputs(**{**common, "traj_header_ts": {1: 4.0}, "mpnn_start_ts": []})
    assert no_markers["ok"] is False and any("timing marker" in e for e in no_markers["integrity_errors"])

    parsed = parse_campaign_outputs(**common)
    assert parsed["ok"] is True, parsed["integrity_errors"]
    assert (parsed["completed_trajs"], parsed["refolded_count"]) == (2, 4)
    assert (parsed["teardown_s"], parsed["ttfd_s"], parsed["t_warm_s"]) == (4.0, 79.0, 37.0)
    assert parsed["losses_rows_per_traj"] == [140, 140]
    assert verify_campaign_pairing(parsed, parsed)["paired"] is True

    missing_flag = json.loads(json.dumps(parsed))
    for r in missing_flag["per_trajectory"]:
        r.pop("stage_rounds_valid", None)
    assert verify_campaign_pairing(missing_flag, missing_flag)["paired"] is False

    proj_mw = tmp_path / "mw_proj"
    (proj_mw / "1_Trajectories").mkdir(parents=True)
    (proj_mw / "2_Refolded").mkdir(parents=True)
    (proj_mw / "1_Trajectories" / "!_Trajectories.csv").write_text(
        "design,trajectory,length,hash,terminated,Timing\n"
        "pdl1_l64_h2,2,64,bbbb2222,,worker=1;start=1005.0;design=30.0;compiled=1\n"
        "pdl1_l64_h1,1,64,aaaa1111,,worker=0;start=1000.0;design=45.0;compiled=1\n",
        encoding="utf-8",
    )
    (proj_mw / "2_Refolded" / "!_Refolded.csv").write_text(
        "design,outcome\npdl1_l64_h2_candidate1,passed\npdl1_l64_h1_candidate1,passed\n",
        encoding="utf-8",
    )
    _write_losses_csv(proj_mw, "pdl1_l64_h1")
    _write_losses_csv(proj_mw, "pdl1_l64_h2")
    mw = parse_campaign_outputs(
        proj_path=proj_mw, process_wall_s=60.0, returncode=0, timed_out=False,
        traj_header_ts={}, mpnn_start_ts=[], campaign_done_ts=58.0,
        workers_per_gpu="auto", expected_n_trajs=2, expected_seq_candidates=1, expected_lengths=(64, 64),
    )
    assert mw["ok"] is True and mw["is_concurrent"] is True and mw["effective_workers"] == 2
    assert mw["t_warm_s"] is None and mw["concurrent_throughput_traj_hr"] == 120.0
    assert mw["design_hashes"] == ["aaaa1111", "bbbb2222"]


def test_canary_completeness_and_capacity_failure_classification(tmp_path):
    full_ref = {
        "small_179_grad_gpu_ms": 220.0,
        "small_179_grad_compile_s": 50.0,
        "small_179_val_gpu_ms": 200.0,
        "small_179_val_compile_s": 55.0,
        "medium_457_grad_gpu_ms": 1800.0,
        "medium_457_grad_compile_s": 70.0,
    }
    incomplete = dict(full_ref)
    del incomplete["medium_457_grad_compile_s"]
    assert evaluate_canary_gate(incomplete, full_ref)["status"] == "failed"
    assert check_canary_against_ledger(incomplete, tmp_path, CUDA13_EPOCH_ID, "v1.0.0", "l40s_48gb_350w")["status"] == "failed"
    assert check_canary_against_ledger(full_ref, tmp_path, CUDA13_EPOCH_ID, "v1.0.0", "l40s_48gb_350w")["status"] == "uncalibrated"
    assert evaluate_canary_gate(full_ref, full_ref)["status"] == "green"
    assert evaluate_canary_gate({**full_ref, "small_179_grad_gpu_ms": 208.0}, full_ref)["status"] == "amber"
    assert evaluate_canary_gate({**full_ref, "small_179_grad_gpu_ms": 250.0}, full_ref)["status"] == "red"

    assert _classify_capacity_failure("RESOURCE_EXHAUSTED", -9, True) == ("timeout", None)
    assert _classify_capacity_failure("earlier RESOURCE_EXHAUSTED ... refusing silent fallback to chunked", 1, False) == ("guard_refusal", None)
    assert _classify_capacity_failure("RESOURCE_EXHAUSTED: Out of memory while trying to allocate 32.54GiB", 1, False) == ("device_oom", 32.54)
    assert _classify_capacity_failure("GPU memory: 48 GiB\nRESOURCE_EXHAUSTED: pthread_create failed", 1, False) == ("error", None)
    assert _classify_capacity_failure("Cannot allocate memory", -9, False) == ("host_oom", None)
    assert _classify_capacity_failure("killed", -9, False) == ("killed_sigkill", None)


def test_ledger_sparse_unequal_oom_and_zero_wall_svg_safety(tmp_path):
    ledger_dir = tmp_path / "ledger"
    out_dir = tmp_path / "assets"

    def _rec(ver: str, sha: str, sku: str, epoch: str, scale_warm: float, scale_cold: float, oom_at: int | None):
        rungs = []
        for n, base_g in ((179, 1.6), (457, 9.6), (617, 18.2), (768, 32.5), (1024, 29.6)):
            if oom_at is not None and n == oom_at:
                rungs.append({"total_len": n, "status": "device_oom", "failed_alloc_gib": base_g})
                break
            rungs.append({"total_len": n, "status": "ok", "jax_peak_vram_gib": round(base_g / scale_warm, 2)})
        return {
            "schema_version": LEDGER_SCHEMA_VERSION,
            "epoch_id": epoch,
            "version": ver,
            "git_sha": sha,
            "hardware_sku": sku,
            "timestamp_utc": "2026-12-10T00:00:00+00:00",
            "telemetry": {"backend": "metal" if "apple" in sku else "cuda", "hardware_sku": sku, "gpu_memory_total_mib": 46068 if "l40s" in sku else 97887},
            "tiers": {
                "micro": {
                    "small_179": {
                        "grad": {"ok": True, "warm_median_ms": 340.0 / scale_warm, "net_compile_s": 55.0 / scale_cold, "jax_peak_vram_gib": 1.6 / scale_warm},
                        "val": {"ok": True, "warm_median_ms": 300.0 / scale_warm, "net_compile_s": 60.0 / scale_cold, "jax_peak_vram_gib": 1.2 / scale_warm},
                        "combined_jax_peak_vram_gib": round(1.6 / scale_warm, 3),
                    },
                    "medium_457": {
                        "grad": {"ok": True, "warm_median_ms": 3300.0 / scale_warm, "net_compile_s": 70.0 / scale_cold, "jax_peak_vram_gib": 9.6 / scale_warm},
                        "val": {"ok": True, "warm_median_ms": 2100.0 / scale_warm, "net_compile_s": 75.0 / scale_cold, "jax_peak_vram_gib": 6.4 / scale_warm},
                        "combined_jax_peak_vram_gib": round(9.6 / scale_warm, 3),
                    },
                    "large_617": {
                        "grad": {"ok": True, "warm_median_ms": 6500.0 / scale_warm, "net_compile_s": 85.0 / scale_cold, "jax_peak_vram_gib": 18.2 / scale_warm},
                        "val": {"ok": True, "warm_median_ms": 4800.0 / scale_warm, "net_compile_s": 90.0 / scale_cold, "jax_peak_vram_gib": 11.0 / scale_warm},
                        "combined_jax_peak_vram_gib": round(18.2 / scale_warm, 3),
                    },
                },
                "campaign": {
                    "pdl1_fixed": {
                        "ok": True, "completed_trajs": 3, "process_wall_s": 320.0 / scale_cold,
                        "launch_to_t1_start_s": 5.0, "teardown_s": 2.0, "ttfd_s": 200.0 / scale_cold,
                        "t_warm_s": 55.0 / scale_warm, "warm_throughput_traj_hr": 3600.0 / (55.0 / scale_warm),
                        "nvml_peak_vram_gib": round(9.0 / scale_warm, 2),
                        "per_trajectory": [{"trajectory": 1, "design_s": 115.0 / scale_cold, "post_design_s": 80.0 / scale_cold}],
                    },
                    "pdl1_varlen": {"ok": True, "process_wall_s": 520.0 / scale_cold, "t_warm_s": 52.0 / scale_warm, "nvml_peak_vram_gib": 5.0},
                    "il2r_medium": {
                        "ok": True, "process_wall_s": 780.0 / scale_cold, "ttfd_s": 420.0 / scale_cold,
                        "t_warm_s": 360.0 / scale_warm, "warm_throughput_traj_hr": 3600.0 / (360.0 / scale_warm),
                        "nvml_peak_vram_gib": round(21.0 / scale_warm, 2),
                    },
                },
                "capacity": {"max_unchunked_tested_ok": 617 if oom_at == 768 else 1024, "rungs": rungs},
            },
        }

    write_ledger_record(ledger_dir, _rec(UPSTREAM_PARENT_VERSION, "b" * 40, "l40s_48gb_350w", CUDA13_EPOCH_ID, 1.0, 1.0, 768))
    write_ledger_record(ledger_dir, _rec("v1.0.0", CANARY_ANCHOR_SHA, "l40s_48gb_350w", CUDA13_EPOCH_ID, 1.7, 1.3, 1024))
    write_ledger_record(ledger_dir, _rec("v1.0.1", "c" * 40, "l40s_48gb_350w", CUDA13_EPOCH_ID, 1.75, 2.1, None))
    write_ledger_record(ledger_dir, _rec(UPSTREAM_PARENT_VERSION, "b" * 40, "rtx_pro_6000_blackwell_96gb_600w", CUDA13_EPOCH_ID, 1.0, 1.0, None))
    write_ledger_record(ledger_dir, _rec("v1.0.1", "c" * 40, "rtx_pro_6000_blackwell_96gb_600w", CUDA13_EPOCH_ID, 1.85, 2.2, None))
    write_ledger_record(ledger_dir, _rec("v1.0.1_metal_fk_off", "c" * 40, "apple_m5_max_128gb", METAL_EPOCH_ID, 1.0, 1.0, None))
    write_ledger_record(ledger_dir, _rec("v1.0.1", "c" * 40, "apple_m5_max_128gb", METAL_EPOCH_ID, 4.5, 4.5, None))

    r_micro = _rec("v1.0.2", "d" * 40, "l40s_48gb_350w", CUDA13_EPOCH_ID, 1.8, 2.2, None)
    r_micro["timestamp_utc"] = "2026-12-10T00:30:00+00:00"
    r_micro["tiers"] = {"micro": r_micro["tiers"]["micro"]}
    write_ledger_record(ledger_dir, r_micro)
    r_camp = _rec("v1.0.2", "d" * 40, "l40s_48gb_350w", CUDA13_EPOCH_ID, 1.8, 2.2, None)
    r_camp["timestamp_utc"] = "2026-12-10T01:00:00+00:00"
    r_camp["tiers"] = {"campaign": {"pdl1_fixed": r_camp["tiers"]["campaign"]["pdl1_fixed"], "il2r_medium": r_camp["tiers"]["campaign"]["il2r_medium"]}}
    write_ledger_record(ledger_dir, r_camp)
    merged_prov = load_epoch_ledger(ledger_dir, CUDA13_EPOCH_ID)["v1.0.2"]["l40s_48gb_350w"]["case_provenance"]
    assert merged_prov["campaign"]["pdl1_fixed"]["timestamp_utc"] == "2026-12-10T01:00:00+00:00"

    v100_loaded = load_epoch_ledger(ledger_dir, CUDA13_EPOCH_ID)["v1.0.0"]["l40s_48gb_350w"]
    assert extract_canary_metrics(v100_loaded) == {}
    cand = extract_canary_metrics(v100_loaded, allow_micro_fallback=True)
    assert check_canary_against_ledger(cand, ledger_dir, CUDA13_EPOCH_ID, "v1.0.0", "l40s_48gb_350w")["status"] == "uncalibrated"
    v100_seeded = _rec("v1.0.0", CANARY_ANCHOR_SHA, "l40s_48gb_350w", CUDA13_EPOCH_ID, 1.7, 1.3, 1024)
    v100_seeded["tiers"]["canary"] = v100_seeded["tiers"]["micro"]
    write_ledger_record(ledger_dir, v100_seeded)
    assert check_canary_against_ledger(cand, ledger_dir, CUDA13_EPOCH_ID, "v1.0.0", "l40s_48gb_350w")["status"] == "green"

    written = generate_all_plots(ledger_dir=ledger_dir, out_dir=out_dir)
    assert len(written) == 12
    for name, path in written.items():
        text = path.read_text(encoding="utf-8")
        assert "NaN" not in text and "Infinity" not in text, f"Non-finite value in {name}"
        ET.fromstring(text)

    bad_data = {"v1.0.1": {"rtx_pro_6000_blackwell_96gb_600w": {"tiers": {"campaign": {"pdl1_fixed": {"ok": True, "process_wall_s": 0.0}}}}}}
    ET.fromstring(render_cold_breakdown_svg(bad_data, "light"))
    md = emit_markdown_summary(load_epoch_ledger(ledger_dir, CUDA13_EPOCH_ID), load_epoch_ledger(ledger_dir, METAL_EPOCH_ID))
    assert "RTX PRO 6000" in md and "L40S 48GB" in md


def test_real_repo_ledger_generates_24_valid_svgs(tmp_path):
    """Verify the promoted v1.3.0 repository ledger renders all 24 light/dark SVGs cleanly."""
    repo_ledger = Path(__file__).resolve().parent.parent / "benchmarks" / "ledger"
    written = generate_all_plots(ledger_dir=repo_ledger, out_dir=tmp_path / "assets")
    assert len(written) == 24
    expected_prefixes = (
        "turbocraft2_hero",
        "turbocraft2_hardware_overview",
        "turbocraft2_tpu",
        "turbocraft2_cold_warm_pareto",
        "turbocraft2_cold_breakdown",
        "turbocraft2_cuda_scaling",
        "turbocraft2_capacity",
        "turbocraft2_apple_silicon",
        "turbocraft2_antibody",
        "turbocraft2_consumer_gpus",
        "turbocraft2_early_exit_funnel",
        "turbocraft2_early_exit_gates",
    )
    for pref in expected_prefixes:
        for theme in ("light", "dark"):
            fname = f"{pref}_{theme}.svg"
            assert fname in written, f"Missing {fname}"
            text = written[fname].read_text(encoding="utf-8")
            assert "NaN" not in text and "Infinity" not in text, f"Non-finite token in {fname}"
            ET.fromstring(text)


def test_v200_fleet_csv_generates_10_valid_svgs_and_docs_links(tmp_path):
    """Verify v200_fleet.csv renders all 10 v2.0.0 SVGs and zero docs SVG links are broken."""
    import re
    from benchmarks.plot_v200 import generate_v200_plots

    repo = Path(__file__).resolve().parent.parent
    csv_path = repo / "benchmarks" / "ledger" / "v200_fleet.csv"
    assert csv_path.is_file(), f"Missing {csv_path}"
    written = generate_v200_plots(csv_path, tmp_path / "assets")
    assert len(written) == 10
    for pref in (
        "turbocraft2_hero",
        "turbocraft2_step_scaling",
        "turbocraft2_fleet_throughput",
        "turbocraft2_v20_ariax_speedup",
        "turbocraft2_vs_upstream_speedup",
    ):
        for theme in ("light", "dark"):
            fname = f"{pref}_{theme}.svg"
            assert fname in written, f"Missing {fname}"
            text = written[fname].read_text(encoding="utf-8")
            assert "NaN" not in text and "Infinity" not in text, f"Non-finite token in {fname}"
            ET.fromstring(text)

    # Every .svg referenced in README.md and docs/source/*.md must exist on disk
    svg_pat = re.compile(r"""(?:srcset=|src=|\()(["']?)([^"')\s]+\.svg)\1""")
    for md in [repo / "README.md", *sorted((repo / "docs" / "source").glob("*.md"))]:
        text = md.read_text(encoding="utf-8")
        for _, rel in svg_pat.findall(text):
            if rel.startswith(("http://", "https://")):
                continue
            target = (md.parent / rel).resolve()
            assert target.is_file(), f"Broken SVG reference in {md.relative_to(repo)}: {rel}"
