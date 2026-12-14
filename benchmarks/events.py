# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
"""Optional append-only benchmark diagnostics. No JAX dependency for reading.

One JSON object per line. Identities are opaque labels or digests. Times are
monotonic nanoseconds on one host. Nested intervals (cache_read inside
compile_or_load inside first_call) are *not* additive. Missing values are null.
cache=hit/miss requires a persistent-cache observation, reuse requires direct
evidence of using a live executable, and unknown is the default. A successful
cache read event describes the lookup itself, including a clean miss.

The original tc2_bench_v1 net_compile_s estimates first-call overhead above
the warm median. compiled_flag denotes a first visit. Neither proves a miss.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import warnings
import weakref
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

SCHEMA = "tc2_event_v1"
_DEFAULTS = dict(
    raw_size=None, padded_size=None, signature=None, requested_plan=None,
    selected_plan=None, cache_key=None, cache="unknown", source="unknown",
    outcome="unknown", reason=None, start_ns=None, end_ns=None, pid=None,
)
_REQUIRED = ("run_id", "host", "arm", "build_id", "stage", "event")


def digest(value):
    """Hash a key or signature before it leaves the source process."""
    return hashlib.sha256(str(value).encode()).hexdigest()


def _checked(row):
    if not isinstance(row, dict) or row.get("schema") != SCHEMA:
        raise ValueError("unsupported event schema")
    for field in _REQUIRED:
        if not isinstance(row.get(field), str) or not row[field]:
            raise ValueError(f"missing or invalid {field}")
    if row.get("cache", "unknown") not in ("unknown", "miss", "hit", "reuse"):
        raise ValueError("invalid cache observation")
    start, end = row.get("start_ns"), row.get("end_ns")
    if (start, end) != (None, None) and not (
        type(start) is type(end) is int and 0 <= start <= end
    ):
        raise ValueError("invalid monotonic interval")
    return _DEFAULTS | row


def _invalid_number(value):
    raise ValueError(f"invalid JSON number {value}")


def read_events(path, *, strict=False):
    """Warn and skip corrupt/interrupted records. Strict mode fails with line numbers."""
    with open(path, "rb") as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                yield _checked(json.loads(line, parse_constant=_invalid_number))
            except ValueError as exc:
                message = f"{path}:{line_no}: {exc}"
                if strict:
                    raise ValueError(message) from exc
                warnings.warn(message, stacklevel=2)


class EventLog:
    """One descriptor per writer, one unbuffered O_APPEND write per record.

    Local regular files only. A process exit loses no userspace buffer. There
    is no per-record fsync or guarantee of persistence across a machine crash.
    """

    def __init__(self, path, **identity):
        self.path = Path(path)
        self.identity = identity
        self._fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        weakref.finalize(self, os.close, self._fd)
        self._encode = json.JSONEncoder(separators=(",", ":"), allow_nan=False).encode

    def emit(self, event, *, start_ns=None, end_ns=None, **fields):
        if end_ns is None:
            end_ns = time.monotonic_ns()
        if start_ns is None:
            start_ns = end_ns
        row = _checked(dict(
            schema=SCHEMA, event=event, start_ns=start_ns, end_ns=end_ns,
            **({"pid": os.getpid()} | self.identity | fields),
        ))
        line = (self._encode(row) + "\n").encode()
        if os.write(self._fd, line) != len(line):
            raise OSError("short benchmark event write")


@contextmanager
def trace_jax(log):
    """Process-local observer for isolated benchmark children. Never synchronizes.

    Observe the actual lookup result before JAX can turn a read error into a
    fallback compilation. A disabled cache can also return (None, None).
    """
    try:
        from jax._src import compilation_cache as cc, stages
        read = cc.get_executable_and_time
        compile_lowered = stages.Lowered.compile
    except (ImportError, AttributeError):
        read = compile_lowered = None
    if not callable(read) or not callable(compile_lowered):
        log.emit("instrumentation", reason="jax_hooks_unavailable")
        yield
        return

    active = threading.local()

    def observed_read(*args, **kwargs):
        attempt = getattr(active, "attempt", None)
        key = kwargs.get("cache_key", args[0] if args else None)
        key_hash = digest(key) if key is not None else None
        start = time.monotonic_ns()
        try:
            result = read(*args, **kwargs)
        except Exception as exc:
            log.emit("cache_read", start_ns=start, attempt=attempt, cache_key=key_hash,
                     source="jax_persistent", reason=type(exc).__name__)
            raise
        state = "unknown"
        if isinstance(result, tuple) and len(result) == 2:
            if result[0] is not None:
                state = "hit"
            elif getattr(cc, "_cache", None) is not None:
                state = "miss"
        log.emit("cache_read", start_ns=start, attempt=attempt, cache=state, source="jax_persistent",
                 cache_key=key_hash, outcome="success" if state != "unknown" else "unknown",
                 reason="cache_or_result_unavailable" if state == "unknown" else None)
        return result

    def observed_compile(*args, **kwargs):
        start = time.monotonic_ns()
        previous = getattr(active, "attempt", None)
        active.attempt = start
        try:
            executable = compile_lowered(*args, **kwargs)
        except Exception as exc:
            log.emit("compile_or_load", start_ns=start, attempt=start, outcome="compile_failed",
                     reason=type(exc).__name__, source="Lowered.compile")
            raise
        finally:
            active.attempt = previous
        log.emit("compile_or_load", start_ns=start, attempt=start, outcome="success", source="Lowered.compile")
        return executable

    with ExitStack() as stack:
        stack.enter_context(patch.object(cc, "get_executable_and_time", observed_read))
        stack.enter_context(patch.object(stages.Lowered, "compile", observed_compile))
        yield


@contextmanager
def trace_background(log, campaign):
    """Record actual executor submissions, including cancellations and refusals.

    Correlate only submit() calls inside this scheduler's submit_once(). A
    submitted function is allowed to start before its Future is returned.
    """
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import ContextVar

    cls = getattr(campaign, "_CampaignBackgroundCompiler", None)
    once = getattr(cls, "submit_once", None)
    allowed = getattr(campaign, "_background_compile_allowed", None)
    if not callable(once) or not callable(allowed):
        log.emit("instrumentation", reason="background_hooks_unavailable")
        yield
        return
    pending = ContextVar("pending", default=None)
    submit = ThreadPoolExecutor.submit

    def guard(*args, **kwargs):
        ok = allowed(*args, **kwargs)
        if not ok:
            log.emit("background_skipped", outcome="skipped", reason="background_guard")
        return ok

    def enqueue(executor, *args, **kwargs):
        state = pending.get()
        if state is None or state["executor"] is not executor:
            return submit(executor, *args, **kwargs)
        state["attempted"] = True
        start = time.monotonic_ns()
        fields = state["fields"]
        try:
            future = submit(executor, *args, **kwargs)
        except RuntimeError:
            log.emit("background_skipped", outcome="skipped", reason="executor_refused", **fields)
            raise
        log.emit("background_queued", start_ns=start, end_ns=start, outcome="success", **fields)
        future.add_done_callback(lambda f: log.emit(
            "background_skipped", outcome="skipped", reason="cancelled", **fields
        ) if f.cancelled() else None)
        return future

    def submit_once(self, task_key, fn):
        fields = dict(signature=digest(task_key), source="submit_once", task_id=time.monotonic_ns())

        def observed():
            start = time.monotonic_ns()
            log.emit("background_start", start_ns=start, end_ns=start, outcome="success", **fields)
            try:
                result = fn()
            except Exception as exc:
                log.emit("background_finish", start_ns=start, outcome="compile_failed",
                         reason=type(exc).__name__, **fields)
                raise
            if result is False:
                log.emit("background_skipped", outcome="skipped", reason="not_ready", **fields)
            log.emit("background_finish", start_ns=start,
                     outcome="skipped" if result is False else "success", **fields)
            return result

        state = {"executor": getattr(self, "_executor", None), "fields": fields, "attempted": False}
        token = pending.set(state)
        try:
            return once(self, task_key, observed)
        finally:
            pending.reset(token)
            if not state["attempted"]:
                log.emit("background_skipped", outcome="skipped", reason="not_submitted", **fields)

    with patch.object(campaign, "_background_compile_allowed", guard), \
            patch.object(cls, "submit_once", submit_once), \
            patch.object(ThreadPoolExecutor, "submit", enqueue):
        yield


def install_observers(log, *, background=False):
    """Detailed tracing lasts for this disposable benchmark child only."""
    import atexit
    from bindcraft import af2

    stack = ExitStack()
    atexit.register(stack.close)
    stack.enter_context(trace_jax(log))
    fits = getattr(af2, "executable_fits", None)
    if callable(fits):
        def check(*args, **kwargs):
            start = time.monotonic_ns()
            accepted = fits(*args, **kwargs)
            log.emit("policy", start_ns=start, source="executable_fits",
                     outcome="success" if accepted else "policy_rejected",
                     reason=None if accepted else "worker_budget")
            return accepted
        stack.enter_context(patch.object(af2, "executable_fits", check))
    else:
        log.emit("instrumentation", reason="policy_hook_unavailable")
    if background:
        from bindcraft import campaign
        stack.enter_context(trace_background(log, campaign))


def ledger_events(record):
    """Extract historical fields without inventing intervals, PIDs, or cache events."""
    if record.get("schema_version") != "tc2_bench_v1":
        raise ValueError("expected tc2_bench_v1 ledger")
    identity = dict(schema=SCHEMA, run_id=digest((record.get("timestamp_utc"), record.get("git_sha"),
                                               record.get("hardware_sku"), record.get("version"))),
                    host=record.get("hardware_sku") or "unknown", arm=record.get("version") or "unknown",
                    build_id=record.get("git_sha") or "unknown", source="tc2_bench_v1",
                    reason="no_per_call_cache_observation")
    if record.get("diagnostic"):
        identity["diagnostic_mode"] = record["diagnostic"].get("mode", "unknown")
    tiers = record.get("tiers") or {}
    for tier in ("canary", "micro"):
        for name, case in (tiers.get(tier) or {}).items():
            for mode in ("grad", "val"):
                if mode in case:
                    row = case[mode]
                    yield _checked(dict(identity, event="probe_summary", stage=f"{tier}/{name}/{mode}",
                                        raw_size=row.get("real_len"), padded_size=row.get("padded_len"),
                                        net_compile_s=row.get("net_compile_s"), cold_total_s=row.get("cold_total_s"),
                                        warm_median_ms=row.get("warm_median_ms"),
                                        ok=row.get("ok"), outcome="success" if row.get("ok") else "unknown"))
    for name, case in (tiers.get("campaign") or {}).items():
        warmup = case.get("explicit_warmup") or {}
        for suffix, run in (("", case), ("/prewarmed", case.get("prewarmed_after_design")),
                            ("/after_warmup", warmup.get("after_warmup_1traj"))):
            if not run:
                continue
            stage = f"campaign/{name}{suffix}"
            # These are process-wide counts. Never assign them to an individual shape.
            yield _checked(dict(identity, event="campaign_summary", stage=stage, ok=run.get("ok"),
                                process_wall_s=run.get("process_wall_s"), jax_cache_hits=run.get("jax_cache_hits"),
                                jax_cache_misses=run.get("jax_cache_misses")))
            for row in run.get("per_trajectory") or ():
                yield _checked(dict(identity, event="trajectory", stage=stage,
                                    trajectory=row.get("trajectory"), raw_size=row.get("length"),
                                    compiled_flag=row.get("compiled_flag"), design_s=row.get("design_s")))
    for row in (tiers.get("capacity") or {}).get("rungs") or ():
        yield _checked(dict(identity, event="capacity", stage="capacity",
                            raw_size=row.get("real_len", row.get("total_len")),
                            padded_size=row.get("grad_padded_len"), status=row.get("status"),
                            cold_total_s=row.get("cold_total_s")))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Convert legacy ledger observations to JSON Lines on stdout.")
    parser.add_argument("ledgers", type=Path, nargs="+")
    for path in parser.parse_args().ledgers:
        for row in ledger_events(json.loads(path.read_text(encoding="utf-8"))):
            print(json.dumps(row, allow_nan=False))
