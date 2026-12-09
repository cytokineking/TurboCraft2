# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
# Governed by the Ariax Bio Source-Available License 1.0 (see LICENSE).

"""Minimal pre-JAX Apple Silicon Metal platform & memory-governor startup.

Importing this module never imports or initializes JAX.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_CEILING
import importlib.util
import os
import platform
import re
import sys
import warnings

_MIB = 1 << 20
_GIB = 1 << 30
_JAX_SELECTORS = ("jax_xla_backend", "jax_platform_name", "jax_platforms")

_configured = False
_requested = False
_budget_bytes: int | None = None
_system_ceiling_bytes: int | None = None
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


def _env_integer(name: str) -> int | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    if not re.fullmatch(r"[+-]?[0-9]+", raw):
        raise ValueError(f"{name} must be an integer (MiB for memory limits); got {raw!r}.")
    return int(raw)


def _configure_governor() -> tuple[dict[str, str], int, str]:
    import psutil

    vm = psutil.virtual_memory()
    total = int(vm.total)
    available = min(int(vm.available), total)
    raw = os.environ.get("BINDCRAFT_METAL_RESERVE_GIB", "16" if total >= 64 * _GIB else "8")
    try:
        reserve_gib = Decimal(raw)
    except InvalidOperation as exc:
        raise ValueError("BINDCRAFT_METAL_RESERVE_GIB must be finite and nonnegative.") from exc
    if not reserve_gib.is_finite() or reserve_gib < 0:
        raise ValueError("BINDCRAFT_METAL_RESERVE_GIB must be finite and nonnegative.")
    reserve = int((reserve_gib * _GIB).to_integral_value(rounding=ROUND_CEILING))
    automatic_mb = max(256, (available - reserve) // _MIB)
    system_mb = max(automatic_mb, (total - reserve) // _MIB)
    free_mb = max(0, (reserve + _MIB - 1) // _MIB)

    explicit_sys = _env_integer("METALJAX_MEM_SYS_MB")
    if explicit_sys is not None and explicit_sys > 0:
        system_mb = min(system_mb, explicit_sys)
    explicit_budget = _env_integer("METALJAX_MEM_BUDGET_MB")
    if explicit_budget is not None and explicit_budget > 0:
        budget_mb = min(system_mb, explicit_budget)
        effective_ceiling_mb = budget_mb
    else:
        budget_mb = min(automatic_mb, system_mb)
        effective_ceiling_mb = system_mb
    explicit_floor = _env_integer("METALJAX_MEM_FREE_FLOOR_MB")
    if explicit_floor is not None:
        free_mb = max(free_mb, explicit_floor)

    env = {
        "METALJAX_MEM_GOVERNOR": os.environ.get("METALJAX_MEM_GOVERNOR", "1"),
        "METALJAX_MEM_BUDGET_MB": str(budget_mb),
        "METALJAX_MEM_SYS_MB": str(system_mb),
        "METALJAX_MEM_FREE_FLOOR_MB": str(free_mb),
    }
    summary = (
        f"Metal memory: reserve {reserve / _GIB:g} GiB; budget {budget_mb / 1024:.2f} GiB "
        f"(available {available / _GIB:.2f} / {total / _GIB:.1f} GiB); "
        f"system ceiling {system_mb / 1024:.2f} GiB; free floor {free_mb / 1024:.2f} GiB."
    )
    return env, budget_mb * _MIB, effective_ceiling_mb * _MIB, summary


def configure_before_jax() -> None:
    """Select Metal and configure its memory governor before JAX initializes.

    Note: Automatic selection sets JAX_PLATFORMS='metal,cpu' so JAX retains a
    local CPU device for host callbacks (e.g. jax.debug.callback). If you set
    JAX_PLATFORMS explicitly, include ',cpu' (e.g. JAX_PLATFORMS='metal,cpu').
    """
    global _configured, _requested, _budget_bytes, _system_ceiling_bytes, _summary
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
        env, budget, ceiling, summary = _configure_governor()
    except Exception as exc:
        warnings.warn(
            f"Metal memory governor configuration failed ({exc}); using metaljax defaults.",
            RuntimeWarning,
        )
        env, budget, ceiling, summary = {}, None, None, ""
    if automatic:
        env["JAX_PLATFORMS"] = "metal,cpu"
        jax = sys.modules.get("jax")
        if jax is not None:
            jax.config.update("jax_platforms", "metal,cpu")
    os.environ.update(env)
    _requested, _budget_bytes, _system_ceiling_bytes, _summary = True, budget, ceiling, summary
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
    """Deterministic unified-memory ceiling (total - reserve, or explicit budget) for chunking policy."""
    return _system_ceiling_bytes if _system_ceiling_bytes is not None else _budget_bytes


def memory_policy_summary() -> str:
    return _summary
