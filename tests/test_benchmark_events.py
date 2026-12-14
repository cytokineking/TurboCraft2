# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
"""Synthetic benchmark diagnostics. Neither GPU hardware nor model data is required."""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks import events, suite
from benchmarks.ledger import load_epoch_ledger
from benchmarks.telemetry import GpuTelemetryMonitor


@pytest.fixture
def log(tmp_path):
    return events.EventLog(tmp_path / "events.jsonl", run_id="r", arm="A", build_id="b",
                           host="h", stage="synthetic")


def test_reader_keeps_partial_evidence_and_reports_bad_lines(log):
    minimal = dict(log.identity, event="attempt", schema=events.SCHEMA)
    log.path.write_bytes(b"\n".join([
        json.dumps(minimal).encode(), b"{}", b"\xff", b'{"invalid":NaN}',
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


def test_concurrent_appends_preserve_attempts(log):
    with ThreadPoolExecutor(8) as workers:
        list(workers.map(lambda i: log.emit("attempt", attempt=i), range(200)))
    rows = list(events.read_events(log.path, strict=True))
    assert sorted(row["attempt"] for row in rows) == list(range(200))
    assert all(row["start_ns"] == row["end_ns"] for row in rows)


def test_converter_preserves_legacy_fields_without_guessing_hits():
    root = Path(__file__).resolve().parents[1] / "benchmarks" / "ledger" / "epochs"
    path = next(root.glob("cuda*/v1.0.2/l40_*.json"))
    data = json.loads(path.read_text())
    original = json.dumps(data)
    converted = list(events.ledger_events(data))
    assert json.dumps(data) == original
    assert all(row["cache"] == "unknown" and row["pid"] is None for row in converted)
    probes = [r for r in converted if r["event"] == "probe_summary"]
    assert probes[0]["net_compile_s"] == data["tiers"]["micro"]["small_179"]["grad"]["net_compile_s"]
    assert {r["compiled_flag"] for r in converted if r["event"] == "trajectory"} == {0, 1}
    reload = next(r for r in converted if r["event"] == "campaign_summary" and r["stage"].endswith("/prewarmed"))
    assert reload["jax_cache_hits"] > 0 and reload["cache"] == "unknown"
    assert any(r["event"] == "trajectory" and r["stage"].endswith("/after_warmup") for r in converted)
    assert not list(events.ledger_events({"schema_version": "tc2_bench_v1"}))
    with pytest.raises(ValueError):
        list(events.ledger_events({"schema_version": "future"}))


def test_missing_telemetry_does_not_use_process_peak():
    mon = GpuTelemetryMonitor()
    mon.peak_pid_mib, mon.pid_samples_seen = 99.0, 1
    before = mon.summary()
    assert mon.board_event()["reason"] == "board_telemetry_unavailable"
    assert mon.board_event()["board_peak_bytes"] is None
    assert mon.summary() == before
    mon.peak_board_mib, mon.interval_s = 20, 0.1
    assert mon.board_event()["board_peak_bytes"] == 20 * 2**20
    assert mon.board_event()["sample_interval_s"] == 0.1


def test_jax_hook_fallback_and_exception_transparency(log, monkeypatch):
    from jax._src import compilation_cache as cc, stages

    def read(key):
        if key == "error":
            raise OSError("private path")
        return (None, None) if key == "absent" else (object(), 1)

    def compile_attempt(key):
        cc.get_executable_and_time(key)
        raise RuntimeError("private diagnostic")

    monkeypatch.setattr(cc, "get_executable_and_time", read)
    monkeypatch.setattr(cc, "_cache", None)
    monkeypatch.setattr(stages.Lowered, "compile", compile_attempt)
    with events.trace_jax(log):
        assert cc.get_executable_and_time("absent") == (None, None)
        monkeypatch.setattr(cc, "_cache", object())
        with pytest.raises(RuntimeError, match="private diagnostic"):
            stages.Lowered.compile("absent")
        assert cc.get_executable_and_time("present")[1] == 1
        with pytest.raises(OSError, match="private path"):
            cc.get_executable_and_time("error")
    assert cc.get_executable_and_time is read and stages.Lowered.compile is compile_attempt
    monkeypatch.setattr(cc, "get_executable_and_time", None)
    with events.trace_jax(log):
        assert cc.get_executable_and_time is None
    rows = list(events.read_events(log.path, strict=True))
    assert [r["cache"] for r in rows if r["event"] == "cache_read"] == ["unknown", "miss", "hit", "unknown"]
    assert rows[1]["attempt"] == rows[2]["attempt"] and rows[2]["outcome"] == "compile_failed"
    assert rows[-1]["reason"] == "jax_hooks_unavailable"
    assert "private" not in log.path.read_text() and "absent" not in log.path.read_text()


def test_background_accepted_skipped_failed_and_restored(log):
    class Scheduler:
        def submit_once(self, task_key, fn):
            if task_key != ("duplicate",):
                return self._executor.submit(fn)

    campaign = SimpleNamespace(_CampaignBackgroundCompiler=Scheduler, _background_compile_allowed=lambda: False)
    original = ThreadPoolExecutor.submit
    scheduler = Scheduler()
    with events.trace_background(log, campaign):
        assert not campaign._background_compile_allowed()
        with ThreadPoolExecutor(1) as scheduler._executor:
            assert scheduler.submit_once(("a",), lambda: True).result()
            assert scheduler.submit_once(("b",), lambda: False).result() is False
            assert scheduler.submit_once(("duplicate",), lambda: pytest.fail()) is None
            with pytest.raises(ZeroDivisionError):
                scheduler.submit_once(("c",), lambda: 1 / 0).result()
        with pytest.raises(RuntimeError):
            scheduler.submit_once(("closed",), lambda: True)
    assert ThreadPoolExecutor.submit is original
    rows = list(events.read_events(log.path, strict=True))
    assert {r["reason"] for r in rows if r["event"] == "background_skipped"} == {
        "not_ready", "background_guard", "not_submitted", "executor_refused",
    }
    for task in ("a", "b", "c"):
        group = [r for r in rows if r["signature"] == events.digest((task,))]
        queued, started, finished = sorted([r for r in group if r["event"] != "background_skipped"],
                                           key=lambda r: (r["start_ns"], r["end_ns"]))
        assert queued["event"] == "background_queued" and started["event"] == "background_start"
        assert finished["event"] == "background_finish"
    assert finished["outcome"] == "compile_failed"


def _synthetic_probe(tmp_path, *, rc=0):
    script = """
import sys, time
from types import SimpleNamespace
_event_log = globals().get("_event_log")
model = SimpleNamespace(last_subbatch_size=64)
cfg, real_len = {"mode":"grad"}, 30
if _event_log and _detailed:
    sys.modules["bindcraft"] = SimpleNamespace(af2=SimpleNamespace(executable_fits=lambda x: x))
""" + suite._PROBE_EVENTS + """
print("32 padded residues ran out of memory executing at subbatch size 128; retrying with narrower subbatch size 64")
if _event_log:
    if _detailed:
        assert not sys.modules["bindcraft"].af2.executable_fits(False)
        assert sys.modules["bindcraft"].af2.executable_fits(True)
    record_sample("first_call", _sample_start)
    record_sample("warm_sample", time.monotonic_ns(), 1)
else:
    assert "benchmarks.events" not in sys.modules and "_event_module" not in globals()
print('TC2_BENCH_JSON:{"real_len":30,"padded_len":32,"jax_peak_vram_gib":0.25}')
sys.exit(int(sys.argv[1]))
"""
    return suite._run_monitored_subprocess(
        cmd=[sys.executable, "-c", script, str(rc)], cwd=str(tmp_path),
        env=dict(os.environ), timeout_s=10, event_stage="micro/synthetic/grad",
    )


def test_untraced_and_failed_child_have_matching_output(log, monkeypatch, tmp_path):
    monkeypatch.setattr(GpuTelemetryMonitor, "_init_backend", lambda self: False)
    untraced = _synthetic_probe(tmp_path, rc=7)
    assert log.path.read_bytes() == b""
    token = suite._EVENT_SETTINGS.set((log.path, False, "host", "arm", "sha"))
    try:
        traced = _synthetic_probe(tmp_path, rc=7)
    finally:
        suite._EVENT_SETTINGS.reset(token)
    assert untraced["stdout"] == traced["stdout"]
    assert traced["returncode"] == untraced["returncode"] == 7
    rows = list(events.read_events(log.path, strict=True))
    assert {r["event"] for r in rows} == {
        "scheduled", "first_call", "warm_sample", "execution_retry", "board_memory", "process",
    }
    assert rows[-1]["outcome"] == "execution_failed"
    assert rows[-1]["allocator_peak_bytes"] == 2**28
    assert next(r["selected_plan"] for r in rows if r["event"] == "first_call") == "64"
    assert {r["cache"] for r in rows} == {"unknown"}


@pytest.mark.parametrize("detailed", [True, False])
def test_diagnostic_suite_never_overwrites_ledger_or_event_file(tmp_path, monkeypatch, detailed):
    path = tmp_path / "diagnostic.jsonl"
    monkeypatch.setattr(GpuTelemetryMonitor, "_init_backend", lambda self: False)
    monkeypatch.setattr(suite, "collect_host_telemetry", lambda *a, **kw: {"hardware_sku": "synthetic"})
    monkeypatch.setattr(suite, "check_host_preflight", lambda *a, **kw: {"ok": True})
    monkeypatch.setattr(suite, "_git_is_dirty", lambda repo: False)
    monkeypatch.setattr(suite, "_create_worktrees", lambda *a: [("candidate", "742d454", str(tmp_path))])
    monkeypatch.setattr(suite, "_remove_worktrees", lambda repo, trees, root: Path(root).rmdir())

    def fake_tier(**kwargs):
        assert _synthetic_probe(tmp_path)["returncode"] == 0
        return {"synthetic": {"grad": {"ok": True}}}

    monkeypatch.setattr(suite, "run_tier1_micros", fake_tier)
    root = tmp_path / "epochs" / "e" / "candidate"
    root.mkdir(parents=True)
    canonical = root / "synthetic.json"
    previous_ledger = {"schema_version": "tc2_bench_v1", "hardware_sku": "synthetic", "prior": True}
    canonical.write_text(json.dumps(previous_ledger))
    args = ["--arms", "candidate=742d454", "--epoch-id", "e", "--params-dir", str(tmp_path),
            "--ledger-dir", str(tmp_path), "--tiers", "micro", "--events-jsonl", str(path)]
    if detailed:
        args.append("--detailed-events")
    assert suite.main(args) == 0
    assert load_epoch_ledger(tmp_path, "e") == {"candidate": {"synthetic": previous_ledger}}
    assert not (root / "replicates").exists()
    replicate, = (tmp_path / "diagnostics" / "epochs" / "e" / "candidate" / "replicates").glob("*.json")
    record = json.loads(replicate.read_text())
    rows = list(events.read_events(path, strict=True))
    assert record["diagnostic"] == {
        "mode": "detailed" if detailed else "light", "event_schema": events.SCHEMA,
        "performance_eligible": False, "host": rows[0]["host"],
    }
    assert rows[-1]["outcome"] == "recovered"
    assert [r["outcome"] for r in rows if r["event"] == "policy"] == (
        ["policy_rejected", "success"] if detailed else []
    )
    assert suite._EVENT_SETTINGS.get() is None
    previous = path.read_bytes()
    with pytest.raises(SystemExit):
        suite.main(args)
    assert path.read_bytes() == previous


def test_predicting_subbatch_retry_line_emits_execution_retry(log, monkeypatch, tmp_path):
    """Gate 2 P2-3: suite.py retry parser captures both executing and predicting subbatch fallback lines."""
    monkeypatch.setattr(GpuTelemetryMonitor, "_init_backend", lambda self: False)
    token = suite._EVENT_SETTINGS.set((log.path, False, "host", "arm", "sha"))
    try:
        res = suite._run_monitored_subprocess(
            cmd=[
                sys.executable,
                "-c",
                'print("512 padded residues ran out of memory predicting at subbatch size None; retrying with narrower subbatch size 256")',
            ],
            cwd=str(tmp_path),
            env=dict(os.environ),
            timeout_s=10,
            event_stage="micro/synthetic/val",
        )
    finally:
        suite._EVENT_SETTINGS.reset(token)
    assert res["returncode"] == 0
    retries = [r for r in events.read_events(log.path, strict=True) if r["event"] == "execution_retry"]
    assert len(retries) == 1
    assert retries[0]["padded_size"] == 512
    assert retries[0]["failed_plan"] == "full"
    assert retries[0]["next_plan"] == "256"


def test_val_mode_subbatch_telemetry_prefers_last_subbatch_and_is_inference():
    """Gate 2 R4 P1-D: val microbenchmark telemetry prefers model.last_subbatch_size and passes is_inference=True."""
    assert 'if "is_inference" in sig_rs:' in suite.MICRO_CHILD_SCRIPT
    assert 'rk["is_inference"] = True' in suite.MICRO_CHILD_SCRIPT
    assert 'last_sb = getattr(model, "last_subbatch_size", "auto")' in suite.MICRO_CHILD_SCRIPT
    assert 'plan = getattr(model, "last_subbatch_size", "auto")' in suite._PROBE_EVENTS

    # Execute the exact val-mode resolution logic against both v1.0.3 (last_subbatch_size=None)
    # and v1.0.2-style (last_subbatch_size="auto" -> resolve_subbatch_size(..., is_inference=True)).
    seen_kwargs = {}

    def fake_resolve(length, subbatch_size="auto", *, fast_kernels=True, attention_backend="auto", is_inference=False):
        seen_kwargs["is_inference"] = is_inference
        return None if is_inference else 256

    import inspect
    for last_sb, expected in ((None, None), (128, 128), ("auto", None)):
        seen_kwargs.clear()
        model = SimpleNamespace(last_subbatch_size=last_sb, subbatch_size="auto", fast_kernels=True, attention_backend="cudnn")
        if model.last_subbatch_size != "auto":
            got = model.last_subbatch_size
        else:
            sig_rs = inspect.signature(fake_resolve).parameters
            rk = {"fast_kernels": model.fast_kernels, "attention_backend": model.attention_backend}
            if "is_inference" in sig_rs:
                rk["is_inference"] = True
            got = fake_resolve(640, model.subbatch_size, **rk)
        assert got == expected
        if last_sb == "auto":
            assert seen_kwargs.get("is_inference") is True


def test_hermetic_env_strips_allocator_and_mem_fraction(monkeypatch, tmp_path):
    """Gate 2 R5/R6: make_hermetic_env strips parent-shell XLA_PYTHON_CLIENT_ALLOCATOR & XLA_CLIENT_MEM_FRACTION."""
    from benchmarks.telemetry import POLLUTED_ENV_KEYS, make_hermetic_env

    assert "XLA_PYTHON_CLIENT_ALLOCATOR" in POLLUTED_ENV_KEYS
    assert "XLA_CLIENT_MEM_FRACTION" in POLLUTED_ENV_KEYS
    monkeypatch.setenv("XLA_PYTHON_CLIENT_ALLOCATOR", "default")
    monkeypatch.setenv("XLA_CLIENT_MEM_FRACTION", "0.5")
    env, _cache_dirs = make_hermetic_env(repo_dir=tmp_path, params_dir=tmp_path, isolation_root=tmp_path)
    assert isinstance(env, dict)
    assert "XLA_PYTHON_CLIENT_ALLOCATOR" not in env
    assert "XLA_CLIENT_MEM_FRACTION" not in env
    # Also verify explicit extra_env override is honored
    env_override, _ = make_hermetic_env(
        repo_dir=tmp_path,
        params_dir=tmp_path,
        isolation_root=tmp_path,
        extra_env={"XLA_PYTHON_CLIENT_ALLOCATOR": "default"},
    )
    assert env_override["XLA_PYTHON_CLIENT_ALLOCATOR"] == "default"
    assert '"effective_allocator": os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR") or "default"' in suite.MICRO_CHILD_SCRIPT
    assert '"effective_allocator": os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR") or "default"' in suite.CAPACITY_CHILD_SCRIPT
    assert 'results["effective_allocator"] = os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR") or "default"' in suite.CUDA_QUALIFY_CHILD_SCRIPT
    assert 'TC2_EFFECTIVE_ALLOCATOR:' in suite.CLI_IMPORT_SHIM

    # Gate 2 R8 P1-2: Behavioral checks on _derive_arm_allocator_policy across nested qual_result["probe"], campaign-only, mixed, and empty
    assert suite._derive_arm_allocator_policy({}, {"ok": True, "probe": {"effective_allocator": "cuda_async"}}) == "cuda_async"
    assert suite._derive_arm_allocator_policy({"campaign": {"pdl1_fixed": {"cold": {"effective_allocator": "cuda_async"}}}}, None) == "cuda_async"
    assert suite._derive_arm_allocator_policy({"campaign": {"pdl1_fixed": {"effective_allocator": "default"}}}, None) == "default"
    assert suite._derive_arm_allocator_policy(
        {"micro": {"small_179": {"grad": {"effective_allocator": "cuda_async"}}}},
        {"probe": {"effective_allocator": "default"}},
    ) == ["cuda_async", "default"]
    assert suite._derive_arm_allocator_policy({}, None) == "unknown"
    # Gate 2 R9 P1-2: 2-level explicit_warmup & explicit_warmup.after_warmup_1traj nesting
    assert suite._derive_arm_allocator_policy(
        {
            "campaign": {
                "pdl1_fixed": {
                    "effective_allocator": "cuda_async",
                    "explicit_warmup": {
                        "effective_allocator": "cuda_async",
                        "after_warmup_1traj": {"effective_allocator": "default"},
                    },
                }
            }
        },
        None,
    ) == ["cuda_async", "default"]
    assert suite._derive_arm_allocator_policy(
        {
            "campaign": {
                "pdl1_fixed": {
                    "explicit_warmup": {
                        "after_warmup_1traj": {"effective_allocator": "cuda_async"},
                    },
                }
            }
        },
        None,
    ) == "cuda_async"
