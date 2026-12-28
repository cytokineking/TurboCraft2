# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Append-only Epoch-Ledger storage, validation, canary evaluation, and pairing checks."""
from __future__ import annotations

import fcntl
import json
import os
import re
import statistics
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmarks import LEDGER_SCHEMA_VERSION
from benchmarks.spec import (
    CANARY_ANCHOR_SHA,
    CANARY_PROBE_NAMES,
    CANARY_REQUIRED_KEYS,
    EXPECTED_DEFAULT_STAGE_ROUNDS,
    evaluate_canary_gate,
)

_RAW_GPU_UUID_RE = re.compile(r"GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
_PRIVATE_BLOCK_KEY_RE = re.compile(r"^teardown.*cost$")
_TMP_SCRATCH_RE = re.compile(
    r"/tmp/[A-Za-z0-9_.-]+(?:/tmp/tc2_bench_w(?:ork|t)_[^/\s\"',}]+)?"
    r"(?=/(?:af2_params|tmp/|jax_cache|triton_cache|cuda_compute_cache|xdg_cache|bindcraft|examples|settings|benchmarks|camp_|proj_))"
    r"|/tmp/tc2_bench_w(?:ork|t)_[^/\s\"',}]+"
)


def sanitize_ledger_record(record: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a ledger record safe for public export.

    Drops rental/cost teardown blocks, anonymizes raw hostnames and NVIDIA GPU
    UUIDs deterministically from `hardware_sku`, and normalizes local
    scratch/home path prefixes in both dictionary keys and string values.
    """
    sku = str(record.get("hardware_sku") or "unknown").strip().lower()
    host_tag = re.sub(r"[^a-z0-9]+", "-", sku).strip("-") or "host"
    anon_host = f"{host_tag}-host"
    uuid_map: dict[str, str] = {}

    def _anon_uuid(match: re.Match[str]) -> str:
        raw = match.group(0)
        if raw not in uuid_map:
            idx = len(uuid_map) + 1
            uuid_map[raw] = f"GPU-{host_tag}-{idx}"
        return uuid_map[raw]

    def _clean_str(value: str) -> str:
        out = _RAW_GPU_UUID_RE.sub(_anon_uuid, value)
        # Preserve already-sanitized benchmark placeholders and repo-relative paths.
        out = re.sub(r"/ephemeral/[^/\s\"',}]+(?:/[^/\s\"',}]+)?", "<BENCH_WORK_DIR>", out)
        out = re.sub(r"/mnt/[^/\s\"',}]+(?:/tmp/tc2_bench_w(?:ork|t)_[^/\s\"',}]+)?", "<BENCH_WORK_DIR>", out)
        out = _TMP_SCRATCH_RE.sub("<BENCH_WORK_DIR>", out)
        out = re.sub(r"/(?:home|Users)/[^/\s\"',}]+", "<HOME>", out)
        out = re.sub(r"/(?:root|scratch)/[^/\s\"',}]+", "<BENCH_WORK_DIR>", out)
        out = re.sub(r"<BENCH_WORK_DIR>/tmp/tc2_bench_w(?:ork|t)_[^/\s\"',}]+", "<BENCH_WORK_DIR>", out)
        return out

    def _walk(obj: Any, *, key_name: str = "") -> Any:
        if isinstance(obj, str):
            if key_name == "hostname":
                # Keep already-anonymized host tags (`*-host*`), redact raw pod/node names.
                if re.fullmatch(r"[a-z0-9-]+-host(?:-[a-z0-9]+)?", obj):
                    return obj
                return anon_host
            return _clean_str(obj)
        if isinstance(obj, list):
            return [_walk(item) for item in obj]
        if isinstance(obj, dict):
            cleaned: dict[str, Any] = {}
            for k, v in obj.items():
                if _PRIVATE_BLOCK_KEY_RE.match(k):
                    continue
                nk = _clean_str(k)
                if nk in cleaned and nk != k:
                    raise ValueError(f"Sanitized ledger key collision: {k!r} -> {nk!r}")
                cleaned[nk] = _walk(v, key_name=k)
            return cleaned
        return obj

    return _walk(record)


def atomic_write_json(path: str | Path, data: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f"{p.suffix}.tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, sort_keys=False)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, p)


def validate_ledger_record(rec: dict[str, Any]) -> list[str]:
    """Return a list of schema/integrity violations (empty list means valid)."""
    errors: list[str] = []
    if rec.get("schema_version") != LEDGER_SCHEMA_VERSION:
        errors.append(f"unexpected schema_version: {rec.get('schema_version')!r}")
    for key in ("epoch_id", "version", "git_sha", "hardware_sku", "timestamp_utc", "telemetry"):
        if not rec.get(key):
            errors.append(f"missing required top-level field: {key}")
    tiers = rec.get("tiers")
    if not isinstance(tiers, dict):
        errors.append("missing or invalid 'tiers' dict")
    return errors


def extract_canary_metrics(rec: dict[str, Any], *, allow_micro_fallback: bool = False) -> dict[str, float]:
    """Extract canonical Canary reference timings strictly from `tiers.canary` (never silently from `tiers.micro`)."""
    tiers = rec.get("tiers") or {}
    source = tiers.get("canary")
    if source is None and allow_micro_fallback:
        source = tiers.get("micro")
    source = source or {}
    out: dict[str, float] = {}
    for case_name, kind in CANARY_PROBE_NAMES:
        case_data = source.get(case_name)
        if not isinstance(case_data, dict):
            continue
        sub = case_data.get(kind)
        if not isinstance(sub, dict) or not sub.get("ok"):
            continue
        warm_ms = sub.get("warm_median_ms")
        net_comp_s = sub.get("net_compile_s")
        if warm_ms is not None and float(warm_ms) > 0:
            out[f"{case_name}_{kind}_gpu_ms"] = float(warm_ms)
        if net_comp_s is not None and float(net_comp_s) > 0:
            out[f"{case_name}_{kind}_compile_s"] = float(net_comp_s)
    return out


def write_ledger_record(
    ledger_dir: str | Path,
    record: dict[str, Any],
    *,
    write_canonical: bool = True,
    preserve_canary_anchor: bool = True,
    sanitize_public: bool = True,
) -> tuple[Path, Path | None]:
    """Write an immutable append-only replicate record and (optionally) update canonical summary.

    Canonical updates are file-locked (`fcntl.flock`), preserve per-tier provenance, raise
    loudly if an existing canonical JSON is malformed, and never silently overwrite an
    already-calibrated immutable `tiers.canary` block when `preserve_canary_anchor=True`.
    When `sanitize_public=True` (default), canonical summaries are run through
    `sanitize_ledger_record()` before writing.
    """
    errs = validate_ledger_record(record)
    if errs:
        raise ValueError(f"Invalid ledger record: {'; '.join(errs)}")

    root = Path(ledger_dir) / "epochs" / str(record["epoch_id"]) / str(record["version"])
    sku = str(record["hardware_sku"])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    uid = uuid.uuid4().hex[:8]
    rep_path = root / "replicates" / f"{sku}_{stamp}_{os.getpid()}_{uid}.json"
    atomic_write_json(rep_path, record)

    canon_path: Path | None = None
    if write_canonical:
        canon_rec = sanitize_ledger_record(record) if sanitize_public else record
        canon_path = root / f"{sku}.json"
        lock_path = root / f".{sku}.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with open(lock_path, "a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                tier_prov_entry = {
                    "timestamp_utc": canon_rec.get("timestamp_utc"),
                    "git_sha": canon_rec.get("git_sha"),
                    "hardware_sku": sku,
                    "replicate_file": rep_path.name,
                    "canary_status": (canon_rec.get("canary_gate") or {}).get("status"),
                }
                merged = dict(canon_rec)
                case_prov: dict[str, dict[str, Any]] = {}
                if canon_path.is_file():
                    prev = json.loads(canon_path.read_text(encoding="utf-8"))
                    if prev.get("git_sha") == canon_rec.get("git_sha") and prev.get("hardware_sku") == sku:
                        prev_tiers = dict(prev.get("tiers") or {})
                        case_prov = {k: dict(v) for k, v in (prev.get("case_provenance") or {}).items() if isinstance(v, dict)}
                        for tname, tdata in (canon_rec.get("tiers") or {}).items():
                            if tname == "canary" and preserve_canary_anchor and "canary" in prev_tiers:
                                continue
                            if isinstance(tdata, dict):
                                if isinstance(prev_tiers.get(tname), dict):
                                    merged_tier = dict(prev_tiers[tname])
                                    merged_tier.update(tdata)
                                    prev_tiers[tname] = merged_tier
                                else:
                                    prev_tiers[tname] = dict(tdata)
                                tp = case_prov.setdefault(tname, {})
                                for cname in tdata:
                                    tp[cname] = tier_prov_entry
                            else:
                                prev_tiers[tname] = tdata
                                case_prov[tname] = {"_tier": tier_prov_entry}
                        merged["tiers"] = prev_tiers
                        prev_reps = list(prev.get("replicate_files") or [])
                        prev_reps.append(rep_path.name)
                        merged["replicate_files"] = prev_reps
                    else:
                        for tname, tdata in (canon_rec.get("tiers") or {}).items():
                            if isinstance(tdata, dict):
                                case_prov[tname] = {cname: tier_prov_entry for cname in tdata}
                            else:
                                case_prov[tname] = {"_tier": tier_prov_entry}
                        merged["replicate_files"] = [rep_path.name]
                else:
                    for tname, tdata in (canon_rec.get("tiers") or {}).items():
                        if isinstance(tdata, dict):
                            case_prov[tname] = {cname: tier_prov_entry for cname in tdata}
                        else:
                            case_prov[tname] = {"_tier": tier_prov_entry}
                    merged["replicate_files"] = [rep_path.name]
                merged["case_provenance"] = case_prov
                atomic_write_json(canon_path, merged)
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    return rep_path, canon_path


def load_epoch_ledger(ledger_dir: str | Path, epoch_id: str) -> dict[str, dict[str, dict[str, Any]]]:
    """Load canonical records as `data[version][hardware_sku] = record`."""
    epoch_root = Path(ledger_dir) / "epochs" / epoch_id
    out: dict[str, dict[str, dict[str, Any]]] = {}
    if not epoch_root.is_dir():
        return out
    for ver_dir in sorted(p for p in epoch_root.iterdir() if p.is_dir()):
        version = ver_dir.name
        for json_path in sorted(ver_dir.glob("*.json")):
            rec = json.loads(json_path.read_text(encoding="utf-8"))
            if rec.get("schema_version") != LEDGER_SCHEMA_VERSION:
                continue
            sku = str(rec.get("hardware_sku") or json_path.stem)
            out.setdefault(version, {})[sku] = rec
    return out


def _ordered_trajectory_signature(case: dict[str, Any]) -> tuple[list[int], list[str], list[int], list[int], list[dict[str, int]], list[bool]]:
    """Return trajectory-ID-sorted (ids, hashes, lengths, refolds_per_traj, stage_counts_per_traj, rounds_valid)."""
    per_t = case.get("per_trajectory")
    if isinstance(per_t, list) and per_t:
        ordered = sorted(per_t, key=lambda r: int(r.get("trajectory", 0)))
        ids = [int(r.get("trajectory", 0)) for r in ordered]
        hashes = [str(r.get("hash") or "").strip() for r in ordered]
        lengths = [int(r.get("length", 0)) for r in ordered]
        refolds = [int(r.get("refolded_count", 0)) for r in ordered]
        stages = [dict(r.get("stage_counts") or {}) for r in ordered]
        rounds_ok = [bool(r.get("stage_rounds_valid", False)) for r in ordered]
        return ids, hashes, lengths, refolds, stages, rounds_ok
    return (
        list(range(1, int(case.get("completed_trajs") or 0) + 1)),
        [str(h or "").strip() for h in (case.get("design_hashes") or [])],
        [int(x) for x in (case.get("realized_lengths") or [])],
        [],
        [],
        [],
    )


def verify_campaign_pairing(
    parent_case: dict[str, Any],
    candidate_case: dict[str, Any],
) -> dict[str, Any]:
    """Strictly verify two campaign runs executed identical, non-empty, 140-round work paired by trajectory ID."""
    issues: list[str] = []
    if not parent_case.get("ok") or not candidate_case.get("ok"):
        issues.append(f"non-ok arm: parent_ok={parent_case.get('ok')} candidate_ok={candidate_case.get('ok')}")

    p_n = int(parent_case.get("completed_trajs") or 0)
    c_n = int(candidate_case.get("completed_trajs") or 0)
    if p_n <= 0 or c_n <= 0:
        issues.append(f"empty campaign trajectories: parent={p_n} candidate={c_n}")
    elif p_n != c_n:
        issues.append(f"completed_trajs mismatch: parent={p_n} vs candidate={c_n}")

    p_ref = int(parent_case.get("refolded_count") or 0)
    c_ref = int(candidate_case.get("refolded_count") or 0)
    if p_ref <= 0 or c_ref <= 0:
        issues.append(f"empty refolded candidates: parent={p_ref} candidate={c_ref}")
    elif p_ref != c_ref:
        issues.append(f"refolded_count mismatch: parent={p_ref} vs candidate={c_ref}")

    p_ids, p_hashes, p_lens, p_tref, p_stages, p_rounds_ok = _ordered_trajectory_signature(parent_case)
    c_ids, c_hashes, c_lens, c_tref, c_stages, c_rounds_ok = _ordered_trajectory_signature(candidate_case)

    if len(p_hashes) != p_n or any(not h for h in p_hashes):
        issues.append(f"parent missing/empty design_hashes: {p_hashes!r}")
    if len(c_hashes) != c_n or any(not h for h in c_hashes):
        issues.append(f"candidate missing/empty design_hashes: {c_hashes!r}")

    if p_ids != c_ids:
        issues.append(f"trajectory_ids mismatch: parent={p_ids!r} vs candidate={c_ids!r}")
    if p_hashes != c_hashes:
        issues.append(f"design_hashes mismatch: parent={p_hashes!r} vs candidate={c_hashes!r}")
    if p_lens != c_lens:
        issues.append(f"realized_lengths mismatch: parent={p_lens!r} vs candidate={c_lens!r}")
    if not p_tref or not c_tref or p_tref != c_tref:
        issues.append(f"per_traj_refolds missing/mismatch: parent={p_tref!r} vs candidate={c_tref!r}")
    if len(p_stages) != p_n or any(sc != EXPECTED_DEFAULT_STAGE_ROUNDS for sc in p_stages) or not all(p_rounds_ok):
        issues.append(f"parent stage_counts/rounds invalid: stages={p_stages!r} rounds_ok={p_rounds_ok!r}")
    if len(c_stages) != c_n or any(sc != EXPECTED_DEFAULT_STAGE_ROUNDS for sc in c_stages) or not all(c_rounds_ok):
        issues.append(f"candidate stage_counts/rounds invalid: stages={c_stages!r} rounds_ok={c_rounds_ok!r}")
    if p_stages and c_stages and p_stages != c_stages:
        issues.append(f"stage_counts mismatch: parent={p_stages!r} vs candidate={c_stages!r}")

    return {"paired": len(issues) == 0, "issues": issues}


def check_canary_against_ledger(
    current_canary_metrics: dict[str, float],
    ledger_dir: str | Path,
    epoch_id: str,
    anchor_version: str,
    hardware_sku: str,
    *,
    expected_anchor_sha: str | None = CANARY_ANCHOR_SHA,
) -> dict[str, Any]:
    """Compare a host's live canary run against the stored epoch anchor JSON.

    Distinguishes:
      - 'failed': live canary missed required metrics OR stored anchor SHA mismatched.
      - 'uncalibrated': live canary succeeded completely, and no stored anchor exists yet.
      - 'green' / 'amber' / 'red': full 6-metric symmetric log-ratio comparison.
    """
    missing_live = [
        k for k in CANARY_REQUIRED_KEYS
        if current_canary_metrics.get(k) is None or float(current_canary_metrics[k]) <= 0
    ]
    ref_path = Path(ledger_dir) / "epochs" / epoch_id / anchor_version / f"{hardware_sku}.json"
    if missing_live:
        return {
            "status": "failed",
            "reference_path": str(ref_path),
            "missing_current": missing_live,
            "note": f"Live canary probe incomplete; missing required metrics: {missing_live}",
            "components": {},
        }
    if not ref_path.is_file():
        return {
            "status": "uncalibrated",
            "reference_path": str(ref_path),
            "missing_current": [],
            "note": "Live canary complete (6/6 metrics); no stored anchor record for this SKU yet.",
            "components": {},
        }
    ref_rec = json.loads(ref_path.read_text(encoding="utf-8"))
    ref_sha = str(ref_rec.get("git_sha") or "")
    if expected_anchor_sha and ref_sha and not ref_sha.startswith(expected_anchor_sha[:12]):
        return {
            "status": "failed",
            "reference_path": str(ref_path),
            "reference_git_sha": ref_sha,
            "expected_anchor_sha": expected_anchor_sha,
            "note": f"Stored anchor SHA {ref_sha} != expected {expected_anchor_sha}",
            "components": {},
        }
    if not (ref_rec.get("tiers") or {}).get("canary"):
        return {
            "status": "uncalibrated",
            "reference_path": str(ref_path),
            "reference_git_sha": ref_sha,
            "missing_current": [],
            "note": "Stored anchor record has no explicit tiers.canary calibration yet (pass --seed-canary).",
            "components": {},
        }
    ref_metrics = extract_canary_metrics(ref_rec)
    gate = evaluate_canary_gate(current_canary_metrics, ref_metrics, required_keys=CANARY_REQUIRED_KEYS)
    gate["reference_path"] = str(ref_path)
    gate["reference_git_sha"] = ref_sha
    return gate


def summarize_replicates(values: list[float]) -> dict[str, float | int | None]:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return {"n": 0, "median": None, "mean": None, "min": None, "max": None, "iqr": None}
    s = sorted(clean)
    n = len(s)
    med = statistics.median(s)
    if n >= 4:
        q = statistics.quantiles(s, n=4)
        iqr = q[2] - q[0]
    else:
        iqr = s[-1] - s[0]
    return {
        "n": n,
        "median": round(med, 4),
        "mean": round(statistics.fmean(s), 4),
        "min": round(s[0], 4),
        "max": round(s[-1], 4),
        "iqr": round(iqr, 4),
    }
