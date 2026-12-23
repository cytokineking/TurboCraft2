# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
# Governed by the Ariax Bio Source-Available License 1.0 (see LICENSE).

"""Minimal pre-JAX Apple Silicon Metal platform & memory-governor startup.

Importing this module never imports or initializes JAX.
"""
from __future__ import annotations

import importlib.util
import os
import platform
import sys
import warnings

from . import _metal_memory_policy as _policy

_JAX_SELECTORS = ("jax_xla_backend", "jax_platform_name", "jax_platforms")

_configured = False
_requested = False
_budget_bytes: int | None = None
_system_ceiling_bytes: int | None = None
_global_system_ceiling_bytes: int | None = None
_worker_count: int = 1
_cbuf_env: dict[str, str] = {}
_summary = ""


def _native_apple() -> bool:
    return platform.system() == "Darwin" and platform.machine().lower() == "arm64"


def _plugin_installed() -> bool:
    try:
        return importlib.util.find_spec("metaljax") is not None
    except (ImportError, ValueError):
        return False


def _jax_choice() -> str:
    jax = sys.modules.get("jax")
    config = getattr(jax, "config", None)
    values = getattr(config, "values", {}) if config is not None else {}
    for choices in (values, {name: os.environ.get(name.upper(), "") for name in _JAX_SELECTORS}):
        for name in _JAX_SELECTORS:
            value = choices.get(name)
            if value and str(value).strip():
                return str(value).split(",")[0].strip().lower()
    return ""


def _configure_governor_decision() -> tuple[dict[str, str], _policy.MemoryBudgetDecision, str]:
    decision = _policy.compute_memory_budget(include_cbuf_env=False)
    env = dict(decision.env)
    try:
        cbuf_updates = _policy.resolve_cbuf_env(env=os.environ)
    except ValueError as exc:
        warnings.warn(
            f"{exc} Falling back to TC2_METAL_CBUF_PROFILE={_policy.DEFAULT_CBUF_PROFILE!r}.",
            RuntimeWarning,
        )
        cbuf_updates = _policy.resolve_cbuf_env(env=os.environ, profile=_policy.DEFAULT_CBUF_PROFILE)
    env.update(cbuf_updates)
    if cbuf_updates:
        env[_policy.AUTO_MLX_CBUF_ENV] = "1"
        env[_policy.AUTO_MLX_CBUF_KEYS_ENV] = ",".join(sorted(cbuf_updates))
    eff_ops = env.get("MLX_MAX_OPS_PER_BUFFER") or os.environ.get("MLX_MAX_OPS_PER_BUFFER", "?")
    eff_mb = env.get("MLX_MAX_MB_PER_BUFFER") or os.environ.get("MLX_MAX_MB_PER_BUFFER", "?")
    summary = f"{decision.summary[:-1]}; cbuf {eff_ops}ops/{eff_mb}MiB."
    return env, decision, summary


def _configure_governor() -> tuple[dict[str, str], int, int, str]:
    env, decision, summary = _configure_governor_decision()
    return env, decision.budget_bytes, decision.effective_ceiling_bytes, summary


def configure_before_jax() -> None:
    """Select Metal and configure its memory governor and command-buffer cadence before JAX initializes.

    Note: Automatic selection sets JAX_PLATFORMS='metal,cpu' so JAX retains a
    local CPU device for host callbacks (e.g. jax.debug.callback). If you set
    JAX_PLATFORMS explicitly, include ',cpu' (e.g. JAX_PLATFORMS='metal,cpu').
    """
    global _configured, _requested, _budget_bytes, _system_ceiling_bytes, _global_system_ceiling_bytes, _worker_count, _cbuf_env, _summary
    if _configured:
        return
    choice = _jax_choice()
    automatic = not choice and _native_apple() and _plugin_installed()
    requested = choice == "metal" or automatic
    if not requested:
        _configured = True
        return
    if not _native_apple() or not _plugin_installed():
        _configured = True
        return
    try:
        env, decision, summary = _configure_governor_decision()
        budget = decision.budget_bytes
        ceiling = decision.effective_ceiling_bytes
        global_ceiling = decision.system_ceiling_bytes
    except Exception as exc:
        warnings.warn(
            f"Metal memory governor configuration failed ({exc}); using metaljax defaults.",
            RuntimeWarning,
        )
        env, budget, ceiling, global_ceiling, summary = {}, None, None, None, ""
    if automatic:
        env["JAX_PLATFORMS"] = "metal,cpu"
        jax = sys.modules.get("jax")
        if jax is not None:
            jax.config.update("jax_platforms", "metal,cpu")
    os.environ.update(env)
    _requested, _budget_bytes, _system_ceiling_bytes, _global_system_ceiling_bytes, _summary = (
        True,
        budget,
        ceiling,
        global_ceiling,
        summary,
    )
    try:
        raw_wc = os.environ.get("TC2_METAL_WORKER_COUNT", "").strip()
        _worker_count = max(1, int(raw_wc)) if raw_wc else 1
    except ValueError:
        _worker_count = 1
    _cbuf_env = {
        k: os.environ[k]
        for k in ("MLX_MAX_OPS_PER_BUFFER", "MLX_MAX_MB_PER_BUFFER")
        if k in os.environ
    }
    _configured = True


def metal_requested() -> bool:
    """Return True if Metal was selected/requested (never initializes JAX)."""
    choice = _jax_choice()
    return choice == "metal" if choice else _requested


def is_metal_backend() -> bool:
    """Return True when JAX's active default backend is Metal."""
    try:
        import jax
        return jax.default_backend().lower() == "metal"
    except Exception:
        return False


def verify_metal_backend() -> None:
    """Run a tiny compiled Metal op to confirm the active PJRT backend works."""
    import jax
    import jax.numpy as jnp

    if not is_metal_backend():
        raise RuntimeError(f"JAX selected {jax.default_backend()!r} instead of Metal.")
    result = jax.jit(lambda x: x + 1)(jnp.asarray(1, dtype=jnp.int32))
    result.block_until_ready()
    if int(result) != 2:
        raise RuntimeError("Metal verification computation returned an unexpected value.")


def memory_budget_bytes() -> int | None:
    return _budget_bytes


def system_memory_ceiling_bytes() -> int | None:
    """Deterministic per-worker unified-memory ceiling (working-set cap / reserve / worker share, or explicit budget) for chunking policy."""
    return _system_ceiling_bytes if _system_ceiling_bytes is not None else _budget_bytes


def global_system_memory_ceiling_bytes() -> int | None:
    """Machine-wide unified-memory ceiling (never worker-partitioned) for comparing against system claimed bytes."""
    return _global_system_ceiling_bytes


def memory_policy_summary() -> str:
    return _summary


def metal_worker_count() -> int:
    return _worker_count


def metal_cbuf_env() -> dict[str, str]:
    return dict(_cbuf_env)


def clear_metal_cache() -> bool:
    """Release unreferenced MLX buffer pool entries if Metal is already loaded."""
    return _policy.clear_metal_cache()


def maybe_clear_metal_cache(
    force: bool = False,
    pressure_threshold: float = _policy.DEFAULT_CACHE_PRESSURE_THRESHOLD,
    *,
    max_cache_bytes: int | None = None,
) -> bool:
    """Pressure-gated MLX cache clear using this process's active governor budget."""
    return _policy.maybe_clear_metal_cache(
        force=force,
        pressure_threshold=pressure_threshold,
        max_cache_bytes=max_cache_bytes,
        budget_bytes=memory_budget_bytes(),
        system_ceiling_bytes=global_system_memory_ceiling_bytes(),
    )
