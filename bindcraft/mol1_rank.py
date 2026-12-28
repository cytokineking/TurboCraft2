# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
# Governed by the Ariax Bio Source-Available License 1.1 (see LICENSE).

"""Standalone JAX-free Mol-1 co-folding validation and ranking CLI (`turbocraft2 mol1-rank`)."""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import queue
import subprocess
import sys
import threading

from bindcraft._gpu_env import (
    query_nvidia_smi_rows as _query_nvidia_smi_rows,
    visible_cuda_device_tokens as _visible_cuda_device_tokens,
)
from bindcraft._mol1 import (
    DEFAULT_MOL1_MAX_RMSD,
    DEFAULT_MOL1_RECYCLES,
    DEFAULT_MOL1_SAMPLES,
    DEFAULT_MOL1_SEED,
    DEFAULT_MOL1_STEPS,
    DEFAULT_MOL1_TIMEOUT_SECONDS,
    Mol1StateResult,
    aggregate_design_mol1_results,
    is_tpu_mol1_target,
    load_cached_mol1_job,
    preflight_mol1,
    resolve_mol1_config,
    resolve_mol1_weights_dir,
    run_mol1_batch_tpu,
    run_mol1_job,
)
from bindcraft.design_workers import selected_design_gpus, visible_design_gpus
from bindcraft._mol1_inputs import (
    DEFAULT_COLABFOLD_MSA_SERVER,
    DEFAULT_MSA_TIMEOUT_SECONDS,
    _msa_cache_path,
    build_mol1_job_spec,
    campaign_target_entries,
    fetch_colabfold_target_msas,
    find_design_state_cifs,
    is_sweep_arm_folder,
    load_campaign_settings,
    resolve_job_sequences,
    resolve_mol1_msa_server,
    target_entry_for_state,
)
from bindcraft.campaign_output import (
    RANKING_METRIC,
    RANK_STAGE,
    REFOLD_STAGE,
    TARGET_NAME_COLUMN,
    TARGET_VALUE_SEPARATOR,
    TARGET_WEIGHT_COLUMN,
    _rank_rows_with_mol1,
    accepted_table,
    campaign_folders,
    locked_campaign_folder,
    numeric_value,
    ordered_csv_columns,
    ranking_value,
    read_metric_rows,
    stage_folder,
    stage_table,
    write_csv_rows,
)

__all__ = (
    "main",
    "score_campaign_mol1",
    "score_designs_mol1",
)

_STATUS_KEYS = ("ok", "unverified_pose", "pose_mismatch", "clash", "deferred", "failed")


def _empty_counts() -> dict[str, int]:
    return {k: 0 for k in _STATUS_KEYS}


def _count_row_statuses(rows: list[dict]) -> dict[str, int]:
    counts = _empty_counts()
    for row in rows:
        st = str(row.get("Mol1_Status") or "").strip().lower()
        if st in counts:
            counts[st] += 1
    return counts


def _parse_gpu_devices(gpus_arg: str = "") -> list[str | None]:
    raw = (gpus_arg or "").strip()
    if is_tpu_mol1_target():
        from bindcraft._engine import tpu as tpu_platform

        parent_chips = [tok.strip() for tok in os.environ.get("BINDCRAFT_TPU_PARENT_CHIPS", "").split(",") if tok.strip()]
        chips = parent_chips or tpu_platform.discover_tpu_chips()
        if not chips:
            return [None]
        selector = raw or os.environ.get("BINDCRAFT_TPU_IDS", os.environ.get("BINDCRAFT_GPU_IDS", ""))
        selected, missing = tpu_platform.resolve_tpu_chip_selection(chips, selector)
        if missing:
            raise ValueError(f"requested TPU chips {missing} are not visible to this process")
        return list(selected) or [None]
    cvd_tokens = _visible_cuda_device_tokens()
    if cvd_tokens is not None and not cvd_tokens:
        if raw:
            raise ValueError(
                f"requested GPUs {raw!r} are not visible because CUDA_VISIBLE_DEVICES disables CUDA"
            )
        return [None]
    visible = visible_design_gpus()
    if raw:
        if visible:
            return list(selected_design_gpus(raw)) or [None]
        if cvd_tokens:
            # Logical ordinals (0..N-1) take precedence over raw physical tokens when CUDA_VISIBLE_DEVICES reorders GPUs.
            aliases = {dev: dev for dev in cvd_tokens} | {str(idx): dev for idx, dev in enumerate(cvd_tokens)}
            requested = [tok.strip() for tok in raw.split(",") if tok.strip()]
            missing = [tok for tok in requested if tok not in aliases]
            if missing:
                raise ValueError(
                    f"requested GPUs {missing} are not visible under CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '')!r}"
                )
            return list(dict.fromkeys(aliases[tok] for tok in requested)) or [None]
        devices = list(dict.fromkeys(tok.strip() for tok in raw.split(",") if tok.strip()))
        return devices or [None]
    if sys.platform == "darwin":
        return [None]
    if visible:
        return list(dict.fromkeys(visible))
    if cvd_tokens:
        return list(cvd_tokens)
    uuids = list(dict.fromkeys(row[0] for row in _query_nvidia_smi_rows("uuid", timeout=5.0) if row and row[0]))
    return uuids or [None]


def _ordered_targets_for_row(row: dict, target_entries: list[dict]) -> tuple[list[str], dict[str, dict], set[str]]:
    by_name = {entry["name"]: entry for entry in target_entries}
    detargets = {entry["name"] for entry in target_entries if entry.get("objective") == "detarget"}

    row_targets = [t.strip() for t in str(row.get(TARGET_NAME_COLUMN) or "").split(TARGET_VALUE_SEPARATOR) if t.strip()]
    row_weights = [numeric_value(w) for w in str(row.get(TARGET_WEIGHT_COLUMN) or "").split(TARGET_VALUE_SEPARATOR)]
    if row_targets:
        if len(row_weights) == len(row_targets):
            for tname, w in zip(row_targets, row_weights):
                if w is not None and w < 0:
                    detargets.add(tname)
        return row_targets, by_name, detargets

    if target_entries:
        sorted_entries = sorted(target_entries, key=lambda e: (-float(e.get("weight", 1.0)), e["name"]))
        return [e["name"] for e in sorted_entries], by_name, detargets

    return [""], {}, set()


def _shared_campaign_msa_dir(project_folder: str, fallback_mol1_dir: str) -> str:
    """Share one cached target MSA directory across accepted (`3_Ranked`), candidates (`2_Refolded`), and sweep arms."""
    if project_folder and os.path.isdir(project_folder):
        if is_sweep_arm_folder(project_folder):
            return os.path.join(os.path.dirname(os.path.abspath(project_folder)), "mol1_msas")
        return os.path.join(stage_folder(project_folder, RANK_STAGE), "mol1", "msas")
    return os.path.join(fallback_mol1_dir, "msas")


def score_designs_mol1(
    project_folder: str,
    rows: list[dict],
    settings: dict,
    *,
    stage_dir: str,
    table: str = "accepted",
    binary: str = "",
    weights_dir: str = "",
    recycles: int | None = None,
    samples: int | None = None,
    steps: int | None = None,
    seed: int | None = None,
    pose_gate: bool | None = None,
    max_rmsd: float | None = None,
    use_msa: bool | None = None,
    msa_server: str = "",
    no_target_template: bool | None = None,
    no_binder_template: bool | None = None,
    no_fp8: bool | None = None,
    score_detargets: bool | None = None,
    rescore: bool = False,
    timeout_seconds: int = DEFAULT_MOL1_TIMEOUT_SECONDS,
    msa_timeout_seconds: float = DEFAULT_MSA_TIMEOUT_SECONDS,
    gpu_devices: list[str | None] | None = None,
    memory_gb: int | None = None,
    quiet: bool = False,
    cache_only_rows: list[dict] | None = None,
) -> tuple[dict[str, dict[str, str]], dict[str, int]]:
    """Run Mol-1 co-folding (with cached target MSAs and structural templates) for the given design rows."""
    cfg = resolve_mol1_config(
        settings,
        binary=binary,
        weights_dir=weights_dir,
        recycles=recycles,
        samples=samples,
        steps=steps,
        seed=seed,
        pose_gate=pose_gate,
        max_rmsd=max_rmsd,
        use_msa=use_msa,
        msa_server=msa_server,
        no_target_template=no_target_template,
        no_binder_template=no_binder_template,
        no_fp8=no_fp8,
        score_detargets=score_detargets,
    )
    effective_settings = {
        **settings,
        "mol1_binary": cfg.binary,
        "mol1_weights_dir": cfg.weights_dir,
        "mol1_recycles": cfg.recycles,
        "mol1_samples": cfg.samples,
        "mol1_steps": cfg.steps,
        "mol1_seed": cfg.seed,
        "mol1_pose_gate": cfg.pose_gate,
        "mol1_max_rmsd": cfg.max_rmsd,
        "mol1_msa": cfg.use_msa,
        "mol1_msa_server": cfg.msa_server,
        "mol1_no_target_template": cfg.no_target_template,
        "mol1_no_binder_template": cfg.no_binder_template,
        "mol1_no_fp8": cfg.no_fp8,
        "mol1_score_detargets": cfg.score_detargets,
    }
    resolved_weights = resolve_mol1_weights_dir(cfg.weights_dir)
    mol1_dir = os.path.join(stage_dir, "mol1")
    templates_dir = os.path.join(mol1_dir, "templates")
    msa_dir = _shared_campaign_msa_dir(project_folder, mol1_dir)
    target_entries = campaign_target_entries(settings)

    has_any_cached_json = os.path.isdir(mol1_dir) and any(
        entry.name.endswith("_mol1_result.json") and entry.is_file() for entry in os.scandir(mol1_dir)
    )
    resolved_bin: str | None = None
    if rescore or not has_any_cached_json:
        # Fail fast before any MSA network fetch when no cached outputs exist.
        resolved_bin = preflight_mol1(effective_settings)

    # 1a. Resolve sequences for every (design, state) once upfront.
    design_meta: dict[str, tuple[list[str], set[str]]] = {}
    state_results_by_design: dict[str, dict[str, Mol1StateResult]] = {}
    prepared_states: list[tuple[str, str, bool, str, str, dict | None, tuple[str, ...], tuple[str, ...]]] = []

    for row in rows:
        design = str(row.get("design") or "").strip()
        if not design:
            continue
        ordered_names, by_name, detargets = _ordered_targets_for_row(row, target_entries)
        design_meta[design] = (ordered_names, detargets)
        state_results_by_design[design] = {}
        cifs_by_state = find_design_state_cifs(
            stage_dir, design, [n for n in ordered_names if n], table=table
        )
        binder_seq_fallback = str(row.get("Binder_Sequence") or "")

        for state_name in ordered_names:
            is_detarget = state_name in detargets
            if is_detarget and not cfg.score_detargets:
                continue
            ref_cif = cifs_by_state.get(state_name) or (
                next(iter(cifs_by_state.values())) if len(ordered_names) == 1 and cifs_by_state else ""
            )
            t_entry = target_entry_for_state(state_name, by_name, target_entries)
            try:
                t_seqs, b_seqs = resolve_job_sequences(
                    design=design,
                    reference_cif=ref_cif,
                    binder_sequence_fallback=binder_seq_fallback,
                    target_entry=t_entry,
                    project_folder=project_folder,
                )
            except Exception as exc:
                label = f"{design}:{state_name}" if state_name and len(ordered_names) > 1 else design
                if not quiet:
                    print(f"  mol1: error preparing {label}: {exc}", flush=True)
                state_results_by_design[design][state_name] = Mol1StateResult(
                    design=design,
                    state_name=state_name,
                    status="failed",
                    job_digest="",
                    error=str(exc),
                )
                continue
            prepared_states.append(
                (design, state_name, is_detarget, ref_cif, binder_seq_fallback, t_entry, t_seqs, b_seqs)
            )

    # 1b. Fetch and cache target-only MSAs ONCE per campaign.
    target_msa_by_seq: dict[str, str] = {}
    resolved_server = resolve_mol1_msa_server(cfg.msa_server, settings) if cfg.use_msa else ""
    if cfg.use_msa and prepared_states:
        unique_target_seqs = list(dict.fromkeys(seq for item in prepared_states for seq in item[6]))
        if unique_target_seqs:
            target_msa_by_seq, _msa_warnings = fetch_colabfold_target_msas(
                unique_target_seqs,
                msa_dir,
                server_url=resolved_server,
                timeout_seconds=msa_timeout_seconds,
                quiet=quiet,
            )

    # 2. Build specs, reuse valid cached results (re-evaluated under current pose gate),
    #    and run uncached jobs across GPU device(s) — 1 concurrent cf-af3 per GPU.
    devices = list(dict.fromkeys(gpu_devices)) if gpu_devices else [None]
    total_jobs = len(prepared_states)
    progress_lock = threading.Lock()
    done_counter = [0]
    seen_warnings: set[str] = set()
    uncached_jobs: list[tuple[str, str, str, object]] = []

    def _log_result(label: str, res: Mol1StateResult, device: str | None = None, *, cached: bool = False) -> None:
        if quiet:
            return
        iptm_s = f"{res.i_ptm:.3f}" if res.i_ptm is not None else "n/a"
        rmsd_s = f"{res.pose_rmsd:.2f}A" if res.pose_rmsd is not None else "n/a"
        iface_s = ""
        if res.ib_rmsd is not None and res.fnat is not None:
            re_s = f"{res.epitope_rmsd:.2f}A" if res.epitope_rmsd is not None else "n/a"
            iface_s = f" iB_RMSD={res.ib_rmsd:.2f}A R_E={re_s} Fnat={res.fnat:.2f}"
        tag = " [cached]" if cached else (f" [gpu={device}]" if len(devices) > 1 and device is not None else "")
        extra = f" ({res.error})" if res.error and res.status in ("deferred", "failed") else ""
        with progress_lock:
            done_counter[0] += 1
            print(
                f"  mol1 [{done_counter[0]}/{total_jobs}]{tag} {label}: "
                f"status={res.status} i_pTM={iptm_s}{iface_s} pose_RMSD={rmsd_s}{extra}",
                flush=True,
            )

    for item in prepared_states:
        design, state_name, is_detarget, ref_cif, binder_seq_fallback, t_entry, t_seqs, b_seqs = item
        ordered_names = design_meta[design][0]
        label = f"{design}:{state_name}" if state_name and len(ordered_names) > 1 else design
        spec_state_name = "" if len(ordered_names) <= 1 else state_name

        try:
            spec = build_mol1_job_spec(
                design=design,
                state_name=spec_state_name,
                is_detarget=is_detarget,
                reference_cif=ref_cif,
                binder_sequence_fallback=binder_seq_fallback,
                target_entry=t_entry,
                settings=settings,
                templates_dir=templates_dir,
                project_folder=project_folder,
                recycles=cfg.recycles,
                samples=cfg.samples,
                steps=cfg.steps,
                seed=cfg.seed,
                no_target_template=cfg.no_target_template,
                no_binder_template=cfg.no_binder_template,
                no_fp8=cfg.no_fp8,
                target_msa_by_seq=target_msa_by_seq if cfg.use_msa else None,
                msa_dir=msa_dir,
                precomputed_sequences=(t_seqs, b_seqs),
            )
        except Exception as exc:
            res = Mol1StateResult(
                design=design,
                state_name=state_name,
                status="failed",
                job_digest="",
                error=str(exc),
            )
            state_results_by_design[design][state_name] = res
            _log_result(label, res)
            continue

        if not quiet and spec.warnings:
            for w in spec.warnings:
                if w not in seen_warnings:
                    seen_warnings.add(w)
                    print(f"  mol1: note: {w}", flush=True)

        if not rescore:
            cached_res = load_cached_mol1_job(
                spec,
                mol1_dir,
                cfg.max_rmsd,
                pose_gate=cfg.pose_gate,
                min_samples=cfg.samples,
                seed=cfg.seed,
            )
            if cached_res is not None:
                state_results_by_design[design][state_name] = cached_res
                _log_result(label, cached_res, cached=True)
                continue

        uncached_jobs.append((design, state_name, label, spec))

    if uncached_jobs:
        if resolved_bin is None:
            resolved_bin = preflight_mol1(effective_settings)

        def _run_spec(job: tuple[str, str, str, object], device: str | None) -> tuple[str, str, Mol1StateResult]:
            design, state_name, label, spec = job
            res = run_mol1_job(
                spec,
                mol1_dir,
                binary=str(resolved_bin),
                recycles=cfg.recycles,
                samples=cfg.samples,
                steps=cfg.steps,
                seed=cfg.seed,
                max_rmsd=cfg.max_rmsd,
                pose_gate=cfg.pose_gate,
                no_fp8=cfg.no_fp8,
                weights_dir=resolved_weights,
                rescore=rescore,
                timeout_seconds=timeout_seconds,
                gpu_device=device,
                memory_gb=memory_gb,
            )
            _log_result(label, res, device=device)
            return design, state_name, res

        is_tpu_mol1 = is_tpu_mol1_target()
        if is_tpu_mol1 and len(uncached_jobs) > 1:
            # Sort by total sequence length so each chip's persistent --batch runner maximizes XLA shape reuse.
            ordered_jobs = sorted(uncached_jobs, key=lambda job: sum(len(s) for s in job[3].all_sequences))
            weights_file = os.path.join(resolved_weights, "mol1.int8.bin.zst") if resolved_weights else ""
            weights_ready = bool(weights_file and os.path.isfile(weights_file))
            if len(devices) > 1 and not weights_ready:
                first_design, first_state, first_res = _run_spec(ordered_jobs[0], devices[0])
                state_results_by_design[first_design][first_state] = first_res
                ordered_jobs = ordered_jobs[1:]

            def _run_tpu_batch(chunk: list[tuple[str, str, str, object]], chip: str | None) -> list[tuple[str, str, Mol1StateResult]]:
                if not chunk:
                    return []
                batch_results = run_mol1_batch_tpu(
                    [job[3] for job in chunk],
                    mol1_dir,
                    binary=str(resolved_bin),
                    recycles=cfg.recycles,
                    samples=cfg.samples,
                    steps=cfg.steps,
                    seed=cfg.seed,
                    max_rmsd=cfg.max_rmsd,
                    pose_gate=cfg.pose_gate,
                    no_fp8=cfg.no_fp8,
                    weights_dir=resolved_weights,
                    rescore=rescore,
                    timeout_seconds=timeout_seconds,
                    tpu_chip=chip,
                    memory_gb=memory_gb,
                )
                out: list[tuple[str, str, Mol1StateResult]] = []
                for (design, state_name, label, _spec), res in zip(chunk, batch_results):
                    _log_result(label, res, device=chip)
                    out.append((design, state_name, res))
                return out

            if len(devices) <= 1 or len(ordered_jobs) <= 1:
                for design, state_name, res in _run_tpu_batch(ordered_jobs, devices[0]):
                    state_results_by_design[design][state_name] = res
            else:
                n_devs = len(devices)
                # Contiguous length-sorted slices keep identical-length jobs on the same chip.
                chunk_size = (len(ordered_jobs) + n_devs - 1) // n_devs
                shards = [ordered_jobs[i * chunk_size : (i + 1) * chunk_size] for i in range(n_devs)]
                with concurrent.futures.ThreadPoolExecutor(max_workers=n_devs) as pool:
                    for fut in [pool.submit(_run_tpu_batch, shard, dev) for dev, shard in zip(devices, shards) if shard]:
                        for design, state_name, res in fut.result():
                            state_results_by_design[design][state_name] = res
        elif len(devices) <= 1 or len(uncached_jobs) <= 1:
            device = devices[0]
            for job in uncached_jobs:
                design, state_name, res = _run_spec(job, device)
                state_results_by_design[design][state_name] = res
        else:
            # Single-flight first uncached job on GPU 0 so parallel workers never race weight downloads.
            first_design, first_state, first_res = _run_spec(uncached_jobs[0], devices[0])
            state_results_by_design[first_design][first_state] = first_res

            remaining_jobs = uncached_jobs[1:]
            if remaining_jobs:
                work_q: queue.Queue = queue.Queue()
                for job in remaining_jobs:
                    work_q.put(job)

                def _gpu_worker(dev: str | None) -> list[tuple[str, str, Mol1StateResult]]:
                    local_out: list[tuple[str, str, Mol1StateResult]] = []
                    while True:
                        try:
                            job = work_q.get_nowait()
                        except queue.Empty:
                            break
                        local_out.append(_run_spec(job, dev))
                    return local_out

                with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as pool:
                    for fut in [pool.submit(_gpu_worker, dev) for dev in devices]:
                        for design, state_name, res in fut.result():
                            state_results_by_design[design][state_name] = res

    # 3. Aggregate per-design CSV updates & status counts.
    updates_by_design: dict[str, dict[str, str]] = {}
    counts = _empty_counts()
    for design, (ordered_names, detargets) in design_meta.items():
        cols = aggregate_design_mol1_results(
            state_results_by_design[design], ordered_names, detargets
        )
        updates_by_design[design] = cols
        status = cols["Mol1_Status"]
        counts[status] = counts.get(status, 0) + 1

    # 4. Re-gate any unselected already-scored rows from compatible caches so partial runs (e.g. `--top N`)
    #    never leave stale statuses from a different pose-gate policy mixed into the ranked table.
    if cache_only_rows and os.path.isdir(mol1_dir):
        disk_msa_by_seq = dict(target_msa_by_seq)
        for row in cache_only_rows:
            design = str(row.get("design") or "").strip()
            if not design or design in updates_by_design:
                continue
            ordered_names, by_name, detargets = _ordered_targets_for_row(row, target_entries)
            positive_names = [n for n in ordered_names if n not in detargets] or list(ordered_names)
            cifs_by_state = find_design_state_cifs(
                stage_dir, design, [n for n in ordered_names if n], table=table
            )
            binder_seq_fallback = str(row.get("Binder_Sequence") or "")
            cached_states: dict[str, Mol1StateResult] = {}
            all_pos_cached = True
            for state_name in ordered_names:
                is_detarget = state_name in detargets
                if is_detarget and not cfg.score_detargets:
                    continue
                ref_cif = cifs_by_state.get(state_name) or (
                    next(iter(cifs_by_state.values())) if len(ordered_names) == 1 and cifs_by_state else ""
                )
                t_entry = target_entry_for_state(state_name, by_name, target_entries)
                try:
                    t_seqs, b_seqs = resolve_job_sequences(
                        design=design,
                        reference_cif=ref_cif,
                        binder_sequence_fallback=binder_seq_fallback,
                        target_entry=t_entry,
                        project_folder=project_folder,
                    )
                except Exception:
                    if not is_detarget:
                        all_pos_cached = False
                        break
                    continue
                if cfg.use_msa:
                    for t_seq in t_seqs:
                        norm_seq = t_seq.strip().upper()
                        if norm_seq and norm_seq not in disk_msa_by_seq:
                            cpath = _msa_cache_path(norm_seq, resolved_server, msa_dir)
                            if os.path.isfile(cpath):
                                disk_msa_by_seq[norm_seq] = cpath
                spec_state_name = "" if len(ordered_names) <= 1 else state_name
                try:
                    spec = build_mol1_job_spec(
                        design=design,
                        state_name=spec_state_name,
                        is_detarget=is_detarget,
                        reference_cif=ref_cif,
                        binder_sequence_fallback=binder_seq_fallback,
                        target_entry=t_entry,
                        settings=settings,
                        templates_dir=templates_dir,
                        project_folder=project_folder,
                        recycles=cfg.recycles,
                        samples=cfg.samples,
                        steps=cfg.steps,
                        seed=cfg.seed,
                        no_target_template=cfg.no_target_template,
                        no_binder_template=cfg.no_binder_template,
                        no_fp8=cfg.no_fp8,
                        target_msa_by_seq=disk_msa_by_seq if cfg.use_msa else None,
                        msa_dir=msa_dir,
                        precomputed_sequences=(t_seqs, b_seqs),
                    )
                except Exception:
                    if not is_detarget:
                        all_pos_cached = False
                        break
                    continue
                cached_res = load_cached_mol1_job(
                    spec,
                    mol1_dir,
                    cfg.max_rmsd,
                    pose_gate=cfg.pose_gate,
                    min_samples=cfg.samples,
                    seed=cfg.seed,
                )
                if cached_res is not None:
                    cached_states[state_name] = cached_res
                elif not is_detarget:
                    all_pos_cached = False
                    break
            if all_pos_cached and all(name in cached_states for name in positive_names):
                updates_by_design[design] = aggregate_design_mol1_results(
                    cached_states, ordered_names, detargets
                )

    return updates_by_design, counts


def score_campaign_mol1(
    project_folder: str,
    *,
    table: str = "accepted",
    top_n: int | None = None,
    only_designs: set[str] | None = None,
    only_deferred: bool = False,
    settings_override: dict | None = None,
    binary: str = "",
    weights_dir: str = "",
    recycles: int | None = None,
    samples: int | None = None,
    steps: int | None = None,
    seed: int | None = None,
    pose_gate: bool | None = None,
    max_rmsd: float | None = None,
    use_msa: bool | None = None,
    msa_server: str = "",
    no_target_template: bool | None = None,
    no_binder_template: bool | None = None,
    no_fp8: bool | None = None,
    score_detargets: bool | None = None,
    rescore: bool = False,
    msa_timeout_seconds: float = DEFAULT_MSA_TIMEOUT_SECONDS,
    gpus: str = "",
    gpu_devices: list[str | None] | None = None,
    memory_gb: int | None = None,
    quiet: bool = False,
) -> tuple[str | None, list[dict], dict[str, int]]:
    """Score a campaign's accepted (`3_Ranked/!_Ranked.csv`) or candidate (`2_Refolded/!_Refolded.csv`) designs."""
    if top_n is not None and top_n <= 0:
        raise ValueError(f"--top must be a positive integer; got {top_n}")
    settings = {**load_campaign_settings(project_folder), **(settings_override or {})}
    stage = RANK_STAGE if table == "accepted" else REFOLD_STAGE
    stage_dir = stage_folder(project_folder, stage)
    read_path = accepted_table(project_folder) if table == "accepted" else stage_table(project_folder, REFOLD_STAGE)
    write_path = stage_table(project_folder, stage)
    from bindcraft.campaign_output import _merge_legacy_mol1_enrichments
    rows = _merge_legacy_mol1_enrichments(project_folder, read_metric_rows(read_path)) if table == "accepted" else read_metric_rows(read_path)
    if not rows:
        return None, [], _empty_counts()

    selected = list(rows)
    if only_designs is not None:
        selected = [r for r in selected if str(r.get("design") or "") in only_designs]
    if only_deferred:
        selected = [
            r for r in selected
            if str(r.get("Mol1_Status") or "").strip().lower() in ("", "deferred")
        ]
    if top_n is not None:
        selected = sorted(
            selected,
            key=lambda r: (-ranking_value(r, RANKING_METRIC), str(r.get("design") or "")),
        )[:top_n]

    if not selected:
        return write_path, rows, _count_row_statuses(rows)

    cache_only_rows: list[dict] = []
    if only_designs is None and not only_deferred:
        selected_names = {str(r.get("design") or "") for r in selected}
        cache_only_rows = [
            r for r in rows
            if str(r.get("design") or "") not in selected_names
            and str(r.get("Mol1_Status") or "").strip().lower() in ("ok", "unverified_pose", "pose_mismatch", "clash")
        ]

    devices = gpu_devices if gpu_devices is not None else _parse_gpu_devices(gpus)
    updates_by_design, scored_counts = score_designs_mol1(
        project_folder,
        selected,
        settings,
        stage_dir=stage_dir,
        table=table,
        binary=binary,
        weights_dir=weights_dir,
        recycles=recycles,
        samples=samples,
        steps=steps,
        seed=seed,
        pose_gate=pose_gate,
        max_rmsd=max_rmsd,
        use_msa=use_msa,
        msa_server=msa_server,
        no_target_template=no_target_template,
        no_binder_template=no_binder_template,
        no_fp8=no_fp8,
        score_detargets=score_detargets,
        rescore=rescore,
        msa_timeout_seconds=msa_timeout_seconds,
        gpu_devices=devices,
        memory_gb=memory_gb,
        quiet=quiet,
        cache_only_rows=cache_only_rows,
    )

    all_failed = (
        only_designs is None
        and scored_counts.get("failed", 0) > 0
        and sum(scored_counts.get(k, 0) for k in ("ok", "unverified_pose", "pose_mismatch", "clash", "deferred")) == 0
    )
    if all_failed:
        if not quiet:
            print(
                f"mol1: all {scored_counts['failed']} attempted design(s) failed; leaving {write_path} unchanged.",
                file=sys.stderr,
                flush=True,
            )
        normalized_rows = [{k: str(v) for k, v in row.items()} for row in rows]
        return write_path, normalized_rows, scored_counts

    with locked_campaign_folder(write_path):
        latest_rows = _merge_legacy_mol1_enrichments(project_folder, read_metric_rows(read_path)) if table == "accepted" else read_metric_rows(read_path)
        merged = [
            {**r, **updates_by_design[str(r.get("design") or "")]}
            if str(r.get("design") or "") in updates_by_design
            else r
            for r in latest_rows
        ]
        if table == "accepted":
            # Directly rank `3_Ranked/!_Ranked.csv` (or legacy `ranked.csv`) in place with `BC2_Rank` preserved.
            ranked = _rank_rows_with_mol1(merged, bc2_metric=RANKING_METRIC)
            cols = ordered_csv_columns(k for row in ranked for k in row)
            out_path = write_csv_rows(ranked, write_path, cols)
        else:
            # Never pollute `3_Ranked/!_Ranked.csv` with rejected candidates!
            # Enrich `2_Refolded/!_Refolded.csv` in place and write a sorted candidate ranking view beside it.
            all_cols = ordered_csv_columns(k for row in merged for k in row)
            write_csv_rows(merged, write_path, all_cols)
            ranked = _rank_rows_with_mol1(merged, bc2_metric=RANKING_METRIC)
            ranked_cols = ordered_csv_columns(k for row in ranked for k in row)
            out_path = write_csv_rows(ranked, os.path.join(stage_dir, "ranked_by_Mol1_i_pTM.csv"), ranked_cols)

    normalized_rows = [{k: str(v) for k, v in row.items()} for row in ranked]
    return out_path, normalized_rows, _count_row_statuses(normalized_rows)


def _print_ranked_summary(out_path: str, ranked_rows: list[dict], counts: dict[str, int], top: int = 20) -> None:
    total = len(ranked_rows)
    unv = f" unverified_pose={counts['unverified_pose']}" if counts.get("unverified_pose") else ""
    print(
        f"Mol-1 summary ({total} design(s)): "
        f"ok={counts.get('ok', 0)}{unv} pose_mismatch={counts.get('pose_mismatch', 0)} "
        f"clash={counts.get('clash', 0)} deferred={counts.get('deferred', 0)} failed={counts.get('failed', 0)}",
        flush=True,
    )
    if total > 0 and counts.get("ok", 0) == 0 and any(
        counts.get(k, 0) > 0 for k in ("pose_mismatch", "clash", "unverified_pose", "failed")
    ):
        print(
            f"Warning: 0/{total} design(s) passed the Mol-1 Tier-0 pose/clash gate (ok=0).",
            flush=True,
        )
    for row in ranked_rows[:top]:
        design = str(row.get("design") or "")
        rank = str(row.get("rank") or "")
        bc2_rank = str(row.get("BC2_Rank") or "")
        status = str(row.get("Mol1_Status") or "unscored")
        iptm = str(row.get("Mol1_i_pTM") or "-")
        ib_rmsd = str(row.get("Mol1_iB_RMSD") or "")
        fnat = str(row.get("Mol1_Fnat") or "")
        rmsd = str(row.get("Mol1_Pose_RMSD") or "-")
        ipdae = str(row.get(RANKING_METRIC) or "-")
        iface_part = f" iB_RMSD={ib_rmsd:<6} Fnat={fnat:<5}" if (ib_rmsd or fnat) else ""
        print(
            f"{rank:>4} (BC2 #{bc2_rank:>3})  {design:<34} status={status:<15} "
            f"Mol1_i_pTM={iptm:<7}{iface_part} Pose_RMSD={rmsd:<6} i_pDAE={ipdae}",
            flush=True,
        )
    print(out_path, flush=True)


def main(arguments: list[str] | None = None) -> None:
    arguments = list(sys.argv[1:] if arguments is None else arguments)
    parser = argparse.ArgumentParser(
        prog="turbocraft2 mol1-rank",
        description=(
            "Validate and rank TurboCraft2/BindCraft2 designs with native cf-af3 Mol-1 co-folding "
            "(cached target-only MSA + structural templates, mean-of-samples interface ipTM + epitope-aligned interface pose gate)"
        ),
    )
    parser.add_argument(
        "target",
        nargs="?",
        default=".",
        help="campaign folder or parameter-sweep root (default: current folder)",
    )
    parser.add_argument(
        "--table",
        choices=("accepted", "candidates"),
        default="accepted",
        help="which campaign table to validate: accepted (updates 3_Ranked/!_Ranked.csv) or candidates (2_Refolded, writes ranked_by_Mol1_i_pTM.csv)",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=None,
        help="cap Mol-1 scoring to the top N designs by pre-Mol-1 i_pDAE (especially useful with --table candidates)",
    )
    parser.add_argument(
        "--recycles",
        type=int,
        default=None,
        help=f"trunk recycles passed to cf-af3 (N+1 passes; default: {DEFAULT_MOL1_RECYCLES} = 20 passes)",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help=f"diffusion samples per target state, mean-aggregated (default: {DEFAULT_MOL1_SAMPLES})",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help=f"diffusion steps (default: {DEFAULT_MOL1_STEPS})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=f"random seed (default: {DEFAULT_MOL1_SEED})",
    )
    parser.add_argument(
        "--max-rmsd",
        type=float,
        default=None,
        help=f"maximum epitope-aligned binder interface backbone RMSD in Angstrom (<=0 disables pose gate; default: {DEFAULT_MOL1_MAX_RMSD})",
    )
    parser.add_argument(
        "--no-pose-gate",
        dest="pose_gate",
        action="store_false",
        default=None,
        help="disable the Mol-1 interface pose gate (retains steric clash veto)",
    )
    parser.add_argument(
        "--no-msa",
        dest="use_msa",
        action="store_false",
        default=None,
        help="disable target MSA fetch and run offline zero-MSA + structural template mode",
    )
    parser.add_argument(
        "--msa",
        dest="use_msa",
        action="store_true",
        default=None,
        help="enable cached target-only MSA fetch (default; overrides mol1_msa=false in campaign metadata)",
    )
    parser.add_argument(
        "--msa-server",
        default="",
        help=f"custom ColabFold/MMseqs2 MSA server URL (default: COLABFOLD_MSA_SERVER or {DEFAULT_COLABFOLD_MSA_SERVER})",
    )
    parser.add_argument("--no-target-template", action="store_true", default=None, help="fold target without structural template")
    parser.add_argument("--no-binder-template", action="store_true", default=None, help="fold scaffolded binder without framework template")
    parser.add_argument("--no-fp8", action="store_true", default=None, help="forward --no-fp8 to cf-af3")
    parser.add_argument("--score-detargets", action="store_true", default=None, help="also run Mol-1 against detarget states")
    parser.add_argument("--rescore", "--force", dest="rescore", action="store_true", help="recompute cached Mol-1 outputs")
    parser.add_argument("--bin", dest="binary", default="", help="path to cf-af3 executable (or set CF_AF3_BIN)")
    parser.add_argument("--weights-dir", default="", help="override cf-af3 weights directory (or set LOCALFOLD_WEIGHTS_DIR)")
    parser.add_argument("--gpus", default="", help="comma-separated CUDA GPU indices/UUIDs for parallel scoring")
    parser.add_argument("--print-top", type=int, default=20, help="how many ranked rows to print (default: 20)")
    parsed = parser.parse_args(arguments)

    try:
        if parsed.top is not None and parsed.top <= 0:
            raise ValueError(f"--top must be a positive integer; got {parsed.top}")
        folders = campaign_folders(parsed.target)
        if not folders:
            raise ValueError(f"no campaign folder found at {parsed.target!r}")

        # Validate merged campaign settings + CLI overrides eagerly.
        for folder in folders:
            resolve_mol1_config(
                load_campaign_settings(folder),
                binary=parsed.binary,
                weights_dir=parsed.weights_dir,
                recycles=parsed.recycles,
                samples=parsed.samples,
                steps=parsed.steps,
                seed=parsed.seed,
                pose_gate=parsed.pose_gate,
                max_rmsd=parsed.max_rmsd,
                use_msa=parsed.use_msa,
                msa_server=parsed.msa_server,
                no_target_template=parsed.no_target_template,
                no_binder_template=parsed.no_binder_template,
                no_fp8=parsed.no_fp8,
                score_detargets=parsed.score_detargets,
            )

        scored_any = False
        total_failed = 0
        for folder in folders:
            out_path, ranked, counts = score_campaign_mol1(
                folder,
                table=parsed.table,
                top_n=parsed.top,
                binary=parsed.binary,
                weights_dir=parsed.weights_dir,
                recycles=parsed.recycles,
                samples=parsed.samples,
                steps=parsed.steps,
                seed=parsed.seed,
                pose_gate=parsed.pose_gate,
                max_rmsd=parsed.max_rmsd,
                use_msa=parsed.use_msa,
                msa_server=parsed.msa_server,
                no_target_template=parsed.no_target_template,
                no_binder_template=parsed.no_binder_template,
                no_fp8=parsed.no_fp8,
                score_detargets=parsed.score_detargets,
                rescore=parsed.rescore,
                gpus=parsed.gpus,
            )
            if out_path is None:
                continue
            scored_any = True
            total_failed += counts.get("failed", 0)
            _print_ranked_summary(out_path, ranked, counts, top=parsed.print_top)
        if not scored_any:
            raise ValueError(f"no {parsed.table} designs found to score under {parsed.target!r}")
        if total_failed > 0:
            raise SystemExit(1)
    except (ValueError, OSError) as exc:
        print(f"mol1-rank refused:\n{exc}", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
