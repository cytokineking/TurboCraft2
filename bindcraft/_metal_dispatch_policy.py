# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0

"""Centralized, shape-dependent Metal kernel dispatch policy and telemetry.

Pure standard-library module (no JAX or Metal imports) so dispatch routing,
env overrides, capability decoding, and active-kernel counters remain cheap,
testable on CPU, and safe to import before PJRT initialization.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib
import os
import threading
from typing import Any

# FBC MetalJAX capability bitmask flags (from `metaljax_fbc_kernels_abi`).
CAP_PORTABLE = 0x01
CAP_NAX_BIT = 0x02
CAP_R2_PORTABLE = 0x04
CAP_R2_QKVG_BIT = 0x08
CAP_FLASH_BASE_BIT = 0x10
CAP_SIMDGROUP_BIT = 0x20
CAP_O2_DBIAS_BIT = 0x40
CAP_NATIVE_BATCHED_FFI_BIT = 0x80
CAP_SUPER_KERNELS_BIT = 0x100
CAP_WAVE5_KERNELS_BIT = 0x200

CAP_NAX_FLASH = CAP_FLASH_BASE_BIT | CAP_NAX_BIT  # 0x12
CAP_R2_NAX = CAP_FLASH_BASE_BIT | CAP_R2_QKVG_BIT | CAP_NAX_BIT  # 0x1a
CAP_SIMDGROUP_FLASH = CAP_FLASH_BASE_BIT | CAP_SIMDGROUP_BIT  # 0x30
CAP_R2_SIMDGROUP_FLASH = (
    CAP_FLASH_BASE_BIT | CAP_SIMDGROUP_BIT | CAP_R2_QKVG_BIT
)  # 0x38

_TRUE_VALUES = frozenset({"1", "true", "t", "yes", "y", "on"})
_FALSE_VALUES = frozenset({"0", "false", "f", "no", "n", "off"})

# Env var names and legacy BC2_* fallbacks (TC2_* always takes precedence).
ENV_FLASH = "TC2_METAL_FLASH"
ENV_QKVG = "TC2_METAL_QKVG"
ENV_FLASH_D16 = "TC2_METAL_FLASH_D16"
ENV_MSA_ROW_FLASH = "TC2_METAL_MSA_ROW_FLASH"
ENV_PG4 = "TC2_METAL_PG4"
ENV_LN = "TC2_METAL_LN"
ENV_SIMDGROUP_FLASH = "TC2_METAL_SIMDGROUP_FLASH"
ENV_NATIVE_BATCHED_FFI = "TC2_METAL_NATIVE_BATCHED_FFI"
ENV_TRIMUL_FUSED_LN = "TC2_METAL_TRIMUL_FUSED_LN"
ENV_PAIR_TRANS_NAX = "TC2_METAL_PAIR_TRANS_NAX"
ENV_EVO_POST_OP = "TC2_METAL_EVO_POST_OP"

LEGACY_FLASH = "BC2_METAL_FLASH_ATTN"
LEGACY_QKVG = "BC2_METAL_FLASH_QKVG"
LEGACY_PG4 = "BC2_METAL_TRI_MUL_PG4"
LEGACY_LN = "BC2_METAL_HAIKU_LN"
LEGACY_TRI_MUL = "BC2_METAL_TRI_MUL"
LEGACY_FAST_KERNELS = "BC2_FAST_KERNELS"

_TELEMETRY_LOCK = threading.Lock()
_KERNEL_COUNTS: dict[str, int] = {}
_KERNEL_FALLBACKS: dict[str, int] = {}
_KERNEL_ROLES: set[str] = set()


def _legacy_disabled(name: str | None) -> bool:
    if not name:
        return False
    raw = os.environ.get(name, "").strip().lower()
    return bool(raw) and raw in _FALSE_VALUES


def parse_mode_env(
    name: str,
    *,
    legacy_disable_env: str | None = None,
    default: str = "auto",
) -> str:
    """Parse a tri-state kernel override env var returning 'auto', '1', or '0'."""
    raw = os.environ.get(name, "").strip().lower()
    if raw:
        if raw == "auto":
            return "auto"
        if raw in _TRUE_VALUES:
            return "1"
        if raw in _FALSE_VALUES:
            return "0"
        raise ValueError(f"Invalid {name}={raw!r}; expected 'auto', '1', or '0'.")
    if _legacy_disabled(legacy_disable_env):
        return "0"
    return default


def caps_has_portable(caps: int) -> bool:
    return bool(caps & CAP_PORTABLE)


def caps_has_r2_portable(caps: int) -> bool:
    return bool(caps & CAP_R2_PORTABLE)


def caps_has_nax(caps: int) -> bool:
    return (caps & CAP_NAX_FLASH) == CAP_NAX_FLASH


def caps_has_r2_nax(caps: int) -> bool:
    return (caps & CAP_R2_NAX) == CAP_R2_NAX


def caps_has_simdgroup_flash(caps: int) -> bool:
    """Return True when an fbc5+ plugin advertises M1-M4 simdgroup Flash (caps & 0x30 == 0x30)."""
    return (caps & CAP_SIMDGROUP_FLASH) == CAP_SIMDGROUP_FLASH


def caps_has_r2_simdgroup_flash(caps: int) -> bool:
    return (caps & CAP_R2_SIMDGROUP_FLASH) == CAP_R2_SIMDGROUP_FLASH


def caps_has_o2_dbias(caps: int) -> bool:
    """Return True when an fbc6+ plugin advertises O(N^2) dBias and fbc6 kernels (caps & 0x40)."""
    return bool(caps & CAP_O2_DBIAS_BIT)


def caps_has_native_batched_ffi(caps: int) -> bool:
    """Return True when an fbc7+ plugin advertises native T-batched FFI lowering (caps & 0x80)."""
    return bool(caps & CAP_NATIVE_BATCHED_FFI_BIT)


def caps_has_super_kernels(caps: int) -> bool:
    """Return True when an fbc7+ plugin advertises super-kernels (caps & 0x100)."""
    return bool(caps & CAP_SUPER_KERNELS_BIT)


def caps_has_wave5_kernels(caps: int) -> bool:
    """Return True when the plugin advertises Wave 5.1 BF16 EvoPostOp and PairTransition mask hint (caps & 0x200)."""
    return bool(caps & CAP_WAVE5_KERNELS_BIT)


def _select_flash_family(caps: int, *, simdgroup_mode: str) -> str | None:
    """Choose Flash attention backend family without disturbing M5+ NAX defaults."""
    # Always prefer NAX on M5+ (e.g. fbc4 caps=0x1f or fbc5 caps=0x3f).
    if caps_has_nax(caps):
        return "nax"
    # Optional fbc5 M1-M4 simdgroup Flash path when NAX is absent.
    if caps_has_simdgroup_flash(caps) and simdgroup_mode != "0":
        return "simdgroup"
    return None


def _family_supports_qkvg(caps: int, family: str | None) -> bool:
    if family == "nax":
        return caps_has_r2_nax(caps)
    if family == "simdgroup":
        return caps_has_r2_simdgroup_flash(caps)
    return False


def should_use_msa_row_flash(
    *,
    batch_size: int,
    seq_len: int,
    num_head: int,
    head_dim: int,
    mode: str | None = None,
    role: str | None = None,
) -> bool:
    """Shape-dependent gate for MSARowAttentionWithPairBias vs triangle attention."""
    del seq_len, num_head, head_dim
    is_msa_row = (role == "msa_row") if role is not None else (batch_size == 1)
    if not is_msa_row:
        return True
    eff = parse_mode_env(ENV_MSA_ROW_FLASH) if mode is None else mode
    if eff == "0":
        return False
    # `auto` currently enables MSARow Flash (preserving baseline) until M5 Max
    # Wave 0/H1 ablations define a shape-specific crossover threshold.
    return True


def should_use_flash_d16(
    *,
    caps: int,
    family: str | None,
    batch_size: int,
    seq_len: int,
    mode: str | None = None,
) -> bool:
    """Independent gate for D=16 Flash attention (decoupled from QKVG)."""
    del caps, batch_size, seq_len
    if family is None:
        return False
    eff = parse_mode_env(ENV_FLASH_D16) if mode is None else mode
    if eff == "0":
        return False
    # Both "auto" and "1" allow D=16 independently of QKVG; runtime self-test
    # verifies each (family, d_head, use_qkvg) tuple before activation.
    return True


@dataclass(frozen=True)
class FlashAttentionDecision:
    enabled: bool
    family: str | None  # "nax" | "simdgroup" | None
    use_qkvg: bool
    reason: str


@dataclass(frozen=True)
class TriMulDecision:
    impl: str  # "metal_pg4_ln" | "metal_pg4" | "metal_v1" | "stock"
    reason: str


@dataclass(frozen=True)
class LayerNormDecision:
    enabled: bool
    reason: str


@dataclass(frozen=True)
class TransitionDecision:
    enabled: bool
    reason: str


def select_flash_attention_policy(
    *,
    caps: int,
    batch_size: int,
    seq_len: int,
    num_head: int,
    head_dim: int,
    gating: bool,
    self_attn: bool,
    fast_kernels: bool = True,
    role: str | None = None,
) -> FlashAttentionDecision:
    """Return the exact Metal Flash attention routing decision for an Attention call."""
    if not fast_kernels or _legacy_disabled(LEGACY_FAST_KERNELS):
        return FlashAttentionDecision(False, None, False, "fast_kernels_disabled")

    flash_mode = parse_mode_env(ENV_FLASH, legacy_disable_env=LEGACY_FLASH)
    if flash_mode == "0":
        return FlashAttentionDecision(False, None, False, "flash_disabled")

    simdgroup_mode = parse_mode_env(ENV_SIMDGROUP_FLASH)
    family = _select_flash_family(caps, simdgroup_mode=simdgroup_mode)
    if family is None:
        if caps_has_simdgroup_flash(caps) and simdgroup_mode == "0":
            return FlashAttentionDecision(False, None, False, "simdgroup_flash_disabled")
        return FlashAttentionDecision(False, None, False, "no_flash_cap")

    if head_dim not in (16, 32):
        return FlashAttentionDecision(False, family, False, f"unsupported_head_dim_{head_dim}")

    if head_dim == 16:
        d16_mode = parse_mode_env(ENV_FLASH_D16)
        if not should_use_flash_d16(
            caps=caps,
            family=family,
            batch_size=batch_size,
            seq_len=seq_len,
            mode=d16_mode,
        ):
            return FlashAttentionDecision(False, family, False, "d16_disabled")

    is_msa_row = (role == "msa_row") if role is not None else (batch_size == 1)
    if is_msa_row:
        msa_row_mode = parse_mode_env(ENV_MSA_ROW_FLASH)
        if not should_use_msa_row_flash(
            batch_size=batch_size,
            seq_len=seq_len,
            num_head=num_head,
            head_dim=head_dim,
            mode=msa_row_mode,
            role=role,
        ):
            return FlashAttentionDecision(False, family, False, "msa_row_disabled")

    qkvg_mode = parse_mode_env(ENV_QKVG, legacy_disable_env=LEGACY_QKVG)
    can_qkvg = _family_supports_qkvg(caps, family) and bool(gating) and bool(self_attn)
    use_qkvg = (qkvg_mode != "0") and can_qkvg

    route = f"{family}_{'qkvg' if use_qkvg else 'base'}_d{head_dim}"
    return FlashAttentionDecision(True, family, use_qkvg, route)


def select_tri_mul_policy(
    *,
    caps: int,
    seq_len: int = 0,
    c_in: int = 0,
    c_mid: int = 0,
    fuse_projection_weights: bool = True,
    fast_kernels: bool = True,
    dtype_is_bf16: bool = True,
) -> TriMulDecision:
    """Return the Metal TriangleMultiplication routing decision."""
    del seq_len, c_in, fuse_projection_weights
    if not fast_kernels or _legacy_disabled(LEGACY_FAST_KERNELS):
        return TriMulDecision("stock", "fast_kernels_disabled")
    if _legacy_disabled(LEGACY_TRI_MUL):
        return TriMulDecision("stock", "tri_mul_disabled")
    if not caps_has_portable(caps):
        return TriMulDecision("stock", "no_portable_cap")
    pg4_mode = parse_mode_env(ENV_PG4, legacy_disable_env=LEGACY_PG4)
    if pg4_mode != "0" and caps_has_r2_portable(caps):
        fused_ln_mode = parse_mode_env(ENV_TRIMUL_FUSED_LN, default="auto")
        if (
            fused_ln_mode != "0"
            and caps_has_super_kernels(caps)
            and dtype_is_bf16
            and (c_mid == 128)
        ):
            return TriMulDecision("metal_pg4_ln", "metal_pg4_ln")
        return TriMulDecision("metal_pg4", "metal_pg4")
    return TriMulDecision("metal_v1", "metal_v1" if pg4_mode == "0" else "no_r2_portable_cap")


def select_pair_transition_policy(
    *,
    caps: int,
    fast_kernels: bool = True,
    c_in: int = 0,
    c_hidden: int = 0,
    num_rows: int = 16,
    dtype_is_bf16: bool = True,
    subbatch_size: int | None = None,
) -> TransitionDecision:
    """Return the Metal fbc7 NAX PairTransition FFI routing decision."""
    if not fast_kernels or _legacy_disabled(LEGACY_FAST_KERNELS):
        return TransitionDecision(False, "fast_kernels_disabled")
    mode = parse_mode_env(ENV_PAIR_TRANS_NAX, default="auto")
    if mode == "0":
        return TransitionDecision(False, "pair_trans_nax_disabled")
    if not caps_has_super_kernels(caps):
        return TransitionDecision(False, "no_super_kernels_cap")
    if subbatch_size is not None:
        return TransitionDecision(False, "subbatched")
    if not dtype_is_bf16:
        return TransitionDecision(False, "unsupported_dtype")
    if c_in < 64 or c_hidden < 64 or (c_in % 64) != 0 or (c_hidden % 64) != 0:
        return TransitionDecision(False, "unaligned_dims")
    if num_rows < 16:
        return TransitionDecision(False, "too_few_rows")
    return TransitionDecision(True, "pair_transition_nax")


def select_layernorm_policy(
    *,
    caps: int,
    fast_kernels: bool = True,
) -> LayerNormDecision:
    """Return the Metal Haiku LayerNorm FFI routing decision."""
    if not fast_kernels or _legacy_disabled(LEGACY_FAST_KERNELS):
        return LayerNormDecision(False, "fast_kernels_disabled")
    ln_mode = parse_mode_env(ENV_LN, legacy_disable_env=LEGACY_LN)
    if ln_mode == "0":
        return LayerNormDecision(False, "ln_disabled")
    if not caps_has_portable(caps):
        return LayerNormDecision(False, "no_portable_cap")
    return LayerNormDecision(True, "haiku_ln")


def current_dispatch_policy(*, caps: int = 0, fast_kernels: bool = True) -> dict[str, Any]:
    """Return parsed env overrides and resolved capability flags for telemetry."""
    fk = bool(fast_kernels) and not _legacy_disabled(LEGACY_FAST_KERNELS)
    simdgroup_mode = parse_mode_env(ENV_SIMDGROUP_FLASH)
    family = _select_flash_family(caps, simdgroup_mode=simdgroup_mode) if fk else None
    return {
        "fast_kernels": fk,
        "caps": hex(caps),
        "flash_mode": parse_mode_env(ENV_FLASH, legacy_disable_env=LEGACY_FLASH),
        "qkvg_mode": parse_mode_env(ENV_QKVG, legacy_disable_env=LEGACY_QKVG),
        "flash_d16_mode": parse_mode_env(ENV_FLASH_D16),
        "msa_row_flash_mode": parse_mode_env(ENV_MSA_ROW_FLASH),
        "pg4_mode": parse_mode_env(ENV_PG4, legacy_disable_env=LEGACY_PG4),
        "ln_mode": parse_mode_env(ENV_LN, legacy_disable_env=LEGACY_LN),
        "simdgroup_flash_mode": simdgroup_mode,
        "native_batched_ffi_mode": parse_mode_env(ENV_NATIVE_BATCHED_FFI, default="auto"),
        "trimul_fused_ln_mode": parse_mode_env(ENV_TRIMUL_FUSED_LN, default="auto"),
        "pair_trans_nax_mode": parse_mode_env(ENV_PAIR_TRANS_NAX, default="auto"),
        "evo_post_op_mode": parse_mode_env(ENV_EVO_POST_OP, default="auto"),
        "selected_flash_family": family,
        "has_nax": caps_has_nax(caps),
        "has_r2_nax": caps_has_r2_nax(caps),
        "has_simdgroup_flash": caps_has_simdgroup_flash(caps),
        "has_r2_simdgroup_flash": caps_has_r2_simdgroup_flash(caps),
        "has_o2_dbias": caps_has_o2_dbias(caps),
        "has_native_batched_ffi": caps_has_native_batched_ffi(caps),
        "has_super_kernels": caps_has_super_kernels(caps),
        "has_wave5_kernels": caps_has_wave5_kernels(caps),
        "has_portable": caps_has_portable(caps),
        "has_r2_portable": caps_has_r2_portable(caps),
    }


def record_kernel_dispatch(route: str, *, role: str | None = None) -> None:
    """Record a dispatched kernel route (called at trace/lowering time)."""
    with _TELEMETRY_LOCK:
        _KERNEL_COUNTS[route] = _KERNEL_COUNTS.get(route, 0) + 1
        if role:
            _KERNEL_ROLES.add(role)


def record_kernel_fallback(reason: str) -> None:
    """Record a policy/capability/selftest fallback reason for zero-silent-fallback checks."""
    with _TELEMETRY_LOCK:
        _KERNEL_FALLBACKS[reason] = _KERNEL_FALLBACKS.get(reason, 0) + 1


def reset_active_metal_kernels() -> None:
    """Clear recorded kernel dispatch and fallback counters."""
    with _TELEMETRY_LOCK:
        _KERNEL_COUNTS.clear()
        _KERNEL_FALLBACKS.clear()
        _KERNEL_ROLES.clear()


def active_metal_kernels() -> dict[str, Any]:
    """Return a snapshot of Metal kernel routes and fallbacks actually dispatched."""
    with _TELEMETRY_LOCK:
        counts = dict(_KERNEL_COUNTS)
        fallbacks = dict(_KERNEL_FALLBACKS)
        roles = set(_KERNEL_ROLES)

    flash_routes = sorted(
        k for k in counts if k.startswith(("nax_", "simdgroup_"))
    )
    tri_mul: str | None
    if "tri_mul_pg4_ln" in counts:
        tri_mul = "metal_pg4_ln"
    elif "tri_mul_pg4" in counts:
        tri_mul = "metal_pg4"
    elif "tri_mul_v1" in counts:
        tri_mul = "metal_v1"
    elif any(k in fallbacks for k in ("tri_mul_disabled", "no_portable_cap", "fast_kernels_disabled")):
        tri_mul = "stock"
    else:
        tri_mul = None

    return {
        "flash_attn": flash_routes,
        "flash_msa_row": "msa_row" in roles,
        "flash_tri_attn": "tri_attn" in roles,
        "flash_d16": any(k.endswith("_d16") for k in flash_routes),
        "flash_qkvg": any("_qkvg_" in k for k in flash_routes),
        "simdgroup_flash": any(k.startswith("simdgroup_") for k in flash_routes),
        "tri_mul": tri_mul,
        "tri_mul_fused_ln": counts.get("tri_mul_pg4_ln", 0) > 0,
        "pair_transition_nax": counts.get("pair_transition_nax", 0) > 0,
        "haiku_ln": counts.get("haiku_ln", 0) > 0,
        "msacol_nseq1_collapse": counts.get("msacol_nseq1_collapse", 0) > 0,
        "msacol_global_nseq1_collapse": counts.get("msacol_global_nseq1_collapse", 0) > 0,
        "align_impl": os.environ.get("TC2_METAL_ALIGN_IMPL", "eigh").strip().lower() or "eigh",
        "counts": counts,
        "fallbacks": fallbacks,
    }


def load_cached_selftest(cache_key: Any) -> bool | None:
    """Load a persisted self-test result from `_metal_memory_policy` if available."""
    try:
        mem_policy = importlib.import_module("bindcraft._metal_memory_policy")
    except Exception:
        return None
    fn = (
        getattr(mem_policy, "load_cached_metal_selftest", None)
        or getattr(mem_policy, "load_selftest_result", None)
        or getattr(mem_policy, "get_cached_selftest", None)
    )
    if not callable(fn):
        return None
    try:
        val = fn(cache_key)
    except Exception:
        return None
    return val if isinstance(val, bool) else None


def store_cached_selftest(cache_key: Any, passed: bool) -> None:
    """Persist a self-test result via `_metal_memory_policy` if available."""
    try:
        mem_policy = importlib.import_module("bindcraft._metal_memory_policy")
    except Exception:
        return
    fn = (
        getattr(mem_policy, "save_cached_metal_selftest", None)
        or getattr(mem_policy, "store_selftest_result", None)
        or getattr(mem_policy, "set_cached_selftest", None)
    )
    if not callable(fn):
        return
    try:
        fn(cache_key, bool(passed))
    except Exception:
        return
