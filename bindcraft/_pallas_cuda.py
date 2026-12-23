# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
# Governed by the Ariax Bio Source-Available License 1.0 (see LICENSE).

"""Fused Pallas Triton CUDA kernels (BF16 LayerNorm fwd + split-dx custom_vjp).

Numerical contract:
    ``pallas_layernorm_bf16`` intentionally computes single-pass **centered**
    variance ``sum((x - mean)^2) / C`` in FP32 even when AF2 callers request
    Haiku's ``use_fast_variance=True``. Centered variance avoids catastrophic
    cancellation on near-constant high-magnitude BF16 rows (e.g., ``1024`` with
    small perturbations) while preserving full BF16 checkpoint parity.
"""
from __future__ import annotations

import functools
import math
import os
import warnings
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as pltriton

# Exact power-of-2 channel widths covering 100% of Evoformer pair (128),
# MSA (256), extra MSA / template pair (64), and 512-wide projections.
# Non-power-of-2 widths (e.g. structure module single 384) fall back cleanly.
SUPPORTED_LN_WIDTHS: tuple[int, ...] = (64, 128, 256, 512)

# Signed int32 element ceiling for Triton pointer/row-offset arithmetic.
MAX_I32_LN_ELEMS: int = (1 << 31) - 1

# Optional test hook to force interpret=True or interpret=False explicitly.
_PALLAS_INTERPRET_OVERRIDE: bool | None = None

_VALID_BLOCK_M_OVERRIDES: frozenset[int] = frozenset({1, 2, 4, 8, 16, 32, 64, 128})
_VALID_NUM_WARPS_OVERRIDES: frozenset[int] = frozenset({1, 2, 4, 8, 16})
_VALID_LN_BWD_IMPLS: frozenset[str] = frozenset({"pallas", "jax"})
_TRUTHY_ENV: frozenset[str] = frozenset({"1", "true", "yes", "on"})
_FALSY_ENV: frozenset[str] = frozenset({"0", "false", "no", "off"})
_MAX_LN_NUM_STAGES: int = 8
# Calibrated from live multi-arch sweeps:
#   - RTX PRO 6000 (cc=(12, 0)): (BM=32, W=8, S=1, bwd=jax) fixed a 3.73x LN cliff
#     and won -1.2% to -1.9% across N=192/480/640.
#   - H100 (cc=(9, 0)): jax bwd gave only +0.48% to +0.63% while costing +2.52 to
#     +4.46 GiB VRAM (8.12 vs 5.60 GiB @ 480, 14.27 vs 9.82 GiB @ 640).
# Gate auto strictly to Blackwell (cc[0] >= 12), >=36 GiB effective VRAM, and
# m <= BC2_CUDA_LN_JAX_BWD_MAX_M (default 768^2).
_AUTO_LN_JAX_BWD_MIN_CC_MAJOR: int = 12
_AUTO_LN_JAX_BWD_MIN_VRAM_GIB: float = 36.0
_AUTO_LN_JAX_BWD_MAX_M: int = 768 * 768
_AUTO_LN_JAX_BWD_BLOCK_M: int = 32
_AUTO_LN_JAX_BWD_NUM_WARPS: int = 8


class LnTuning(NamedTuple):
    """Resolved Pallas Triton LayerNorm kernel tuning knobs."""

    block_m: int      # 0 = auto (_select_block_m), else explicit power-of-2 override
    num_warps: int    # 0 = auto (_select_num_warps), else explicit power-of-2 override
    num_stages: int   # default 1 (matching v1.2.0)
    bwd_impl: str     # "pallas" (default) or "jax"


def _parse_int_knob(name: str, default: int, *, valid: frozenset[int] | None = None, lo: int = 0, hi: int = 128) -> int:
    raw = os.environ.get(name, "").strip().lower()
    if not raw or raw == "auto":
        return default
    try:
        val = int(raw)
    except ValueError:
        warnings.warn(f"Invalid {name}={raw!r}; falling back to {default}.", RuntimeWarning)
        return default
    if val == 0 and default == 0:
        return 0
    if valid is not None:
        if val not in valid:
            warnings.warn(
                f"Unsupported {name}={val} (valid: {sorted(valid)}); falling back to {default}.",
                RuntimeWarning,
            )
            return default
        return val
    if not (lo <= val <= hi):
        warnings.warn(
            f"Out-of-range {name}={val} (valid: [{lo}, {hi}]); falling back to {default}.",
            RuntimeWarning,
        )
        return default
    return val


def _parse_bool_knob(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in _TRUTHY_ENV:
        return True
    if raw in _FALSY_ENV:
        return False
    warnings.warn(f"Invalid {name}={raw!r}; falling back to {default}.", RuntimeWarning)
    return default


def resolve_ln_opt_remat() -> bool:
    """Resolve ``BC2_CUDA_LN_OPT_REMAT`` (default False; ``1`` sets ``defvjp(..., optimize_remat=True)``)."""
    return _parse_bool_knob("BC2_CUDA_LN_OPT_REMAT", False)


def _parse_ln_jax_bwd_max_m() -> tuple[int, bool]:
    """Parse ``BC2_CUDA_LN_JAX_BWD_MAX_M`` returning ``(max_m, is_explicit)``."""
    raw = os.environ.get("BC2_CUDA_LN_JAX_BWD_MAX_M", "").strip().lower()
    if not raw or raw == "auto":
        return _AUTO_LN_JAX_BWD_MAX_M, False
    try:
        val = int(raw)
    except ValueError:
        warnings.warn(
            f"Invalid BC2_CUDA_LN_JAX_BWD_MAX_M={raw!r}; falling back to {_AUTO_LN_JAX_BWD_MAX_M}.",
            RuntimeWarning,
        )
        return _AUTO_LN_JAX_BWD_MAX_M, False
    if not (0 <= val <= MAX_I32_LN_ELEMS):
        warnings.warn(
            f"Out-of-range BC2_CUDA_LN_JAX_BWD_MAX_M={val} (valid: [0, {MAX_I32_LN_ELEMS}]); "
            f"falling back to {_AUTO_LN_JAX_BWD_MAX_M}.",
            RuntimeWarning,
        )
        return _AUTO_LN_JAX_BWD_MAX_M, False
    return val, True


def resolve_ln_jax_bwd_max_m() -> int:
    """Resolve ``BC2_CUDA_LN_JAX_BWD_MAX_M`` row-count ceiling for JAX LN backward (default ``768*768``)."""
    val, _ = _parse_ln_jax_bwd_max_m()
    return val


def _auto_ln_use_jax_bwd(
    m: int | None = None,
    *,
    is_cuda: bool | None = None,
    vram_gib: float | None = None,
    cc: tuple[int, int] | None = None,
    jax_bwd_max_m: int | None = None,
) -> bool:
    """Return True when auto LN tuning should pick ``bwd_impl='jax'`` (Blackwell SM120+, high-VRAM CUDA, ``m <= max_m``).

    Multi-worker shared cards remain on ``pallas`` whenever
    ``_accel_cuda.effective_cuda_vram_gib()`` (which accounts for
    ``XLA_PYTHON_CLIENT_MEM_FRACTION`` / ``bytes_limit`` and co-tenant usage)
    drops below ``_AUTO_LN_JAX_BWD_MIN_VRAM_GIB`` (36.0 GiB).
    """
    max_m = resolve_ln_jax_bwd_max_m() if jax_bwd_max_m is None else int(jax_bwd_max_m)
    if max_m <= 0:
        return False
    if m is not None and int(m) > max_m:
        return False
    try:
        from bindcraft import _accel_cuda
        on_cuda = _accel_cuda.is_cuda_backend() if is_cuda is None else bool(is_cuda)
        if not on_cuda:
            return False
        cap = _accel_cuda.cuda_compute_capability() if cc is None else cc
        if int(cap[0]) < _AUTO_LN_JAX_BWD_MIN_CC_MAJOR:
            return False
        eff_gib = (
            float(_accel_cuda.effective_cuda_vram_gib())
            if vram_gib is None
            else float(vram_gib)
        )
        return eff_gib >= _AUTO_LN_JAX_BWD_MIN_VRAM_GIB
    except Exception:
        return False


def _resolve_ln_tuning_with_max_m(
    m: int | None,
    resolved_max_m: int,
    max_m_explicit: bool,
    *,
    is_cuda: bool | None = None,
    vram_gib: float | None = None,
    cc: tuple[int, int] | None = None,
) -> LnTuning:
    block_m = _parse_int_knob("BC2_CUDA_LN_BLOCK_M", 0, valid=_VALID_BLOCK_M_OVERRIDES)
    num_warps = _parse_int_knob("BC2_CUDA_LN_NUM_WARPS", 0, valid=_VALID_NUM_WARPS_OVERRIDES)
    num_stages = _parse_int_knob("BC2_CUDA_LN_NUM_STAGES", 1, lo=1, hi=_MAX_LN_NUM_STAGES)
    raw_bwd = os.environ.get("BC2_CUDA_LN_BWD_IMPL", "").strip().lower()
    if not raw_bwd or raw_bwd == "auto":
        if _auto_ln_use_jax_bwd(
            m,
            is_cuda=is_cuda,
            vram_gib=vram_gib,
            cc=cc,
            jax_bwd_max_m=resolved_max_m,
        ):
            bwd_impl = "jax"
            if block_m == 0:
                block_m = _AUTO_LN_JAX_BWD_BLOCK_M
            if num_warps == 0:
                num_warps = _AUTO_LN_JAX_BWD_NUM_WARPS
        else:
            bwd_impl = "pallas"
    elif raw_bwd in _VALID_LN_BWD_IMPLS:
        bwd_impl = raw_bwd
        # Honor an explicit BC2_CUDA_LN_JAX_BWD_MAX_M cap even when BC2_CUDA_LN_BWD_IMPL=jax;
        # leave bare BC2_CUDA_LN_BWD_IMPL=jax uncapped for full-override benchmarking.
        if bwd_impl == "jax" and max_m_explicit:
            if resolved_max_m <= 0 or (m is not None and int(m) > resolved_max_m):
                bwd_impl = "pallas"
    else:
        warnings.warn(
            f"Unknown BC2_CUDA_LN_BWD_IMPL={raw_bwd!r}; falling back to 'pallas'.",
            RuntimeWarning,
        )
        bwd_impl = "pallas"
    return LnTuning(block_m=block_m, num_warps=num_warps, num_stages=num_stages, bwd_impl=bwd_impl)


def resolve_ln_tuning(
    m: int | None = None,
    *,
    is_cuda: bool | None = None,
    vram_gib: float | None = None,
    cc: tuple[int, int] | None = None,
    jax_bwd_max_m: int | None = None,
) -> LnTuning:
    """Resolve BC2_CUDA_LN_{BLOCK_M,NUM_WARPS,NUM_STAGES,BWD_IMPL,JAX_BWD_MAX_M} tuning knobs.

    When ``BC2_CUDA_LN_BWD_IMPL`` is unset or ``'auto'``:
      - Blackwell (``cc[0] >= 12``), high-VRAM CUDA (``effective_cuda_vram_gib() >= 36.0``)
        with ``m <= BC2_CUDA_LN_JAX_BWD_MAX_M`` (default ``768*768``): ``bwd_impl='jax'``
        with auto defaults ``block_m=32, num_warps=8, num_stages=1``.
      - Hopper (``sm_90``), Ada (``sm_89``), Ampere (``sm_80``), lower/shared per-worker VRAM
        (``< 36 GiB``), large tensors (``m > max_m``), or non-CUDA: ``bwd_impl='pallas'``
        with ``block_m=0, num_warps=0, num_stages=1`` (zero extra VRAM).

    Explicit ``BC2_CUDA_LN_BWD_IMPL=pallas|jax`` and ``BC2_CUDA_LN_{BLOCK_M,NUM_WARPS,NUM_STAGES}``
    override the auto defaults. Setting ``BC2_CUDA_LN_JAX_BWD_MAX_M`` explicitly also caps
    ``BC2_CUDA_LN_BWD_IMPL=jax`` per tensor so large pair-channel LN backward routes through Pallas.
    ``BC2_CUDA_LN_OPT_REMAT=1`` (default ``0``) enables ``custom_vjp.defvjp(..., optimize_remat=True)``.
    """
    if jax_bwd_max_m is None:
        resolved_max_m, max_m_explicit = _parse_ln_jax_bwd_max_m()
    else:
        resolved_max_m, max_m_explicit = int(jax_bwd_max_m), True
    return _resolve_ln_tuning_with_max_m(
        m,
        resolved_max_m,
        max_m_explicit,
        is_cuda=is_cuda,
        vram_gib=vram_gib,
        cc=cc,
    )


_resolve_ln_tuning = resolve_ln_tuning


def resolve_interpret_mode(interpret: bool | None = None) -> bool:
    """Resolve whether pl.pallas_call should run in CPU interpret mode.

    Fails closed (returns True / interpret mode) unless an explicit override is
    passed or ``_accel_cuda.is_cuda_backend()`` positively identifies NVIDIA CUDA.
    """
    if interpret is not None:
        return bool(interpret)
    if _PALLAS_INTERPRET_OVERRIDE is not None:
        return bool(_PALLAS_INTERPRET_OVERRIDE)
    try:
        if jax.default_backend().lower() not in ("gpu", "cuda"):
            return True
        from bindcraft import _accel_cuda
        return not _accel_cuda.is_cuda_backend()
    except Exception:
        return True


def _select_block_m(m: int, c: int, override_block_m: int = 0) -> tuple[int, bool]:
    """Select power-of-2 row tile BLOCK_M and whether row tail masking is needed.

    Targets <= 2048 elements per CTA (4 KB BF16 / 8 KB FP32) for high occupancy
    and 128-bit coalesced vector loads without register spilling on backward:
      C=64  -> target BLOCK_M=16 (1024 elems)
      C=128 -> target BLOCK_M=16 (2048 elems)
      C=256 -> target BLOCK_M=8  (2048 elems)
      C=512 -> target BLOCK_M=4  (2048 elems)
    When ``override_block_m`` is a positive power of 2, honors it directly with
    tail masking whenever ``m % override_block_m != 0``.
    """
    if override_block_m > 0:
        return override_block_m, (m % override_block_m != 0)
    target = min(16, max(1, 2048 // c))
    if m % target == 0:
        return target, False
    if m < target:
        if (m & (m - 1)) == 0:
            return m, False
        return 1 << (m - 1).bit_length(), True
    if target >= 16 and m % 8 == 0:
        return 8, False
    return target, True


def _select_num_warps(block_m: int, c: int, override_warps: int = 0) -> int:
    """Choose warp count matching tile size (or explicit power-of-2 override)."""
    if override_warps > 0:
        return override_warps
    return 2 if (block_m * c) <= 256 else 4


def _pallas_ln_fwd_impl(
    x2d: jax.Array,
    scale: jax.Array | None,
    offset: jax.Array | None,
    *,
    eps: float,
    has_scale: bool,
    has_offset: bool,
    save_stats: bool,
    interpret: bool,
    override_block_m: int = 0,
    override_warps: int = 0,
    num_stages: int = 1,
):
    """Single-pass Pallas Triton BF16 LayerNorm forward kernel."""
    m, c = int(x2d.shape[0]), int(x2d.shape[1])
    bm, masked = _select_block_m(m, c, override_block_m=override_block_m)
    num_warps = _select_num_warps(bm, c, override_warps=override_warps)
    inv_c = np.float32(1.0 / c)
    eps32 = np.float32(eps)

    def kernel(*refs):
        idx = 0
        x_ref = refs[idx]
        idx += 1
        s_ref = None
        if has_scale:
            s_ref = refs[idx]
            idx += 1
        o_ref = None
        if has_offset:
            o_ref = refs[idx]
            idx += 1
        y_ref = refs[idx]
        idx += 1
        mean_ref = None
        rstd_ref = None
        if save_stats:
            mean_ref = refs[idx]
            rstd_ref = refs[idx + 1]

        if masked:
            pid = pl.program_id(0)
            row_start = pid * bm
            rows = row_start + jnp.arange(bm, dtype=jnp.int32)
            row_mask = rows < m
            mask2d = row_mask[:, None]
            xv = pltriton.load(
                x_ref.at[pl.ds(row_start, bm), :],
                mask=mask2d,
                other=0.0,
            ).astype(jnp.float32)
        else:
            xv = x_ref[...].astype(jnp.float32)

        # Single-pass centered variance avoids catastrophic cancellation on
        # constant or near-constant high-magnitude rows (e.g. 1e4 + 1e-3*rand).
        # VJP audit (cf. TPU 8f3d20a negative-raw-variance clamp bug): because
        # diff*diff >= +0.0 unconditionally in IEEE 754 FP32 (even with FTZ/DAZ),
        # centered variance is never negative and no maximum(raw_var, 0.0) clamp
        # exists, so backward never needs a (raw_var > 0) mask on the c2 term.
        mean = jnp.sum(xv, axis=1) * inv_c
        diff = xv - mean[:, None]
        var = jnp.sum(diff * diff, axis=1) * inv_c
        rstd = jax.lax.rsqrt(var + eps32)
        y = diff * rstd[:, None]
        if has_scale:
            y = y * s_ref[...][None, :]
        if has_offset:
            y = y + o_ref[...][None, :]

        y_bf16 = y.astype(jnp.bfloat16)
        if masked:
            pltriton.store(y_ref.at[pl.ds(row_start, bm), :], y_bf16, mask=mask2d)
            if save_stats:
                pltriton.store(mean_ref.at[pl.ds(row_start, bm)], mean, mask=row_mask)
                pltriton.store(rstd_ref.at[pl.ds(row_start, bm)], rstd, mask=row_mask)
        else:
            y_ref[...] = y_bf16
            if save_stats:
                mean_ref[...] = mean
                rstd_ref[...] = rstd

    args: list[jax.Array] = [x2d]
    in_specs: list[pl.BlockSpec] = [
        pl.BlockSpec((m, c), lambda i: (0, 0))
        if masked
        else pl.BlockSpec((bm, c), lambda i: (i, 0))
    ]
    if has_scale:
        assert scale is not None
        args.append(scale)
        in_specs.append(pl.BlockSpec((c,), lambda i: (0,)))
    if has_offset:
        assert offset is not None
        args.append(offset)
        in_specs.append(pl.BlockSpec((c,), lambda i: (0,)))

    if save_stats:
        out_shape = (
            jax.ShapeDtypeStruct((m, c), jnp.bfloat16),
            jax.ShapeDtypeStruct((m,), jnp.float32),
            jax.ShapeDtypeStruct((m,), jnp.float32),
        )
        out_specs = (
            (
                pl.BlockSpec((m, c), lambda i: (0, 0)),
                pl.BlockSpec((m,), lambda i: (0,)),
                pl.BlockSpec((m,), lambda i: (0,)),
            )
            if masked
            else (
                pl.BlockSpec((bm, c), lambda i: (i, 0)),
                pl.BlockSpec((bm,), lambda i: (i,)),
                pl.BlockSpec((bm,), lambda i: (i,)),
            )
        )
        kname = f"tc2_ln_fwd_stats_c{c}_bm{bm}"
    else:
        out_shape = jax.ShapeDtypeStruct((m, c), jnp.bfloat16)
        out_specs = (
            pl.BlockSpec((m, c), lambda i: (0, 0))
            if masked
            else pl.BlockSpec((bm, c), lambda i: (i, 0))
        )
        kname = f"tc2_ln_fwd_c{c}_bm{bm}"

    return pl.pallas_call(
        kernel,
        out_shape=out_shape,
        grid=(pl.cdiv(m, bm),),
        in_specs=in_specs,
        out_specs=out_specs,
        compiler_params=pltriton.CompilerParams(num_warps=num_warps, num_stages=num_stages),
        interpret=interpret,
        name=kname,
    )(*args)


def _jax_ln_bwd_dx_impl(
    dy2d: jax.Array,
    x2d: jax.Array,
    scale: jax.Array | None,
    mean: jax.Array,
    rstd: jax.Array,
    *,
    has_scale: bool,
) -> jax.Array:
    """Pure-JAX BF16 LayerNorm backward dx reusing saved (mean, rstd) for XLA fusion.

    Keeps the BF16-to-FP32 cast inline (no separate FP32 ``x`` buffer live alongside
    ``x_hat`` and ``dy_s``) and intentionally retains FP32 ``x_hat`` without an extra
    remat layer for exact numerical parity with ``_pallas_ln_bwd_dx_impl``.
    """
    c = int(x2d.shape[1])
    inv_c = np.float32(1.0 / c)
    x_hat = (x2d.astype(jnp.float32) - mean[:, None]) * rstd[:, None]
    dy_s = dy2d.astype(jnp.float32)
    if has_scale and scale is not None:
        dy_s = dy_s * scale[None, :]
    c1 = jnp.sum(dy_s, axis=1, keepdims=True) * inv_c
    c2 = jnp.sum(dy_s * x_hat, axis=1, keepdims=True) * inv_c
    dx = rstd[:, None] * (dy_s - c1 - x_hat * c2)
    return dx.astype(jnp.bfloat16)


def _pallas_ln_bwd_dx_impl(
    dy2d: jax.Array,
    x2d: jax.Array,
    scale: jax.Array | None,
    mean: jax.Array,
    rstd: jax.Array,
    *,
    has_scale: bool,
    interpret: bool,
    override_block_m: int = 0,
    override_warps: int = 0,
    num_stages: int = 1,
) -> jax.Array:
    """Single-pass Pallas Triton BF16 LayerNorm backward dx-only kernel."""
    m, c = int(x2d.shape[0]), int(x2d.shape[1])
    bm, masked = _select_block_m(m, c, override_block_m=override_block_m)
    num_warps = _select_num_warps(bm, c, override_warps=override_warps)
    inv_c = np.float32(1.0 / c)

    def kernel(*refs):
        idx = 0
        dy_ref = refs[idx]
        idx += 1
        x_ref = refs[idx]
        idx += 1
        s_ref = None
        if has_scale:
            s_ref = refs[idx]
            idx += 1
        mean_ref = refs[idx]
        rstd_ref = refs[idx + 1]
        dx_ref = refs[idx + 2]

        if masked:
            pid = pl.program_id(0)
            row_start = pid * bm
            rows = row_start + jnp.arange(bm, dtype=jnp.int32)
            row_mask = rows < m
            mask2d = row_mask[:, None]
            dyv = pltriton.load(
                dy_ref.at[pl.ds(row_start, bm), :],
                mask=mask2d,
                other=0.0,
            ).astype(jnp.float32)
            xv = pltriton.load(
                x_ref.at[pl.ds(row_start, bm), :],
                mask=mask2d,
                other=0.0,
            ).astype(jnp.float32)
            mv = pltriton.load(
                mean_ref.at[pl.ds(row_start, bm)],
                mask=row_mask,
                other=0.0,
            )
            rv = pltriton.load(
                rstd_ref.at[pl.ds(row_start, bm)],
                mask=row_mask,
                other=0.0,
            )
        else:
            dyv = dy_ref[...].astype(jnp.float32)
            xv = x_ref[...].astype(jnp.float32)
            mv = mean_ref[...]
            rv = rstd_ref[...]

        x_hat = (xv - mv[:, None]) * rv[:, None]
        dy_s = dyv * s_ref[...][None, :] if has_scale else dyv
        c1 = jnp.sum(dy_s, axis=1) * inv_c
        c2 = jnp.sum(dy_s * x_hat, axis=1) * inv_c
        dx = rv[:, None] * (dy_s - c1[:, None] - x_hat * c2[:, None])
        dx_bf16 = dx.astype(jnp.bfloat16)

        if masked:
            pltriton.store(dx_ref.at[pl.ds(row_start, bm), :], dx_bf16, mask=mask2d)
        else:
            dx_ref[...] = dx_bf16

    args: list[jax.Array] = [dy2d, x2d]
    in_specs: list[pl.BlockSpec] = (
        [
            pl.BlockSpec((m, c), lambda i: (0, 0)),
            pl.BlockSpec((m, c), lambda i: (0, 0)),
        ]
        if masked
        else [
            pl.BlockSpec((bm, c), lambda i: (i, 0)),
            pl.BlockSpec((bm, c), lambda i: (i, 0)),
        ]
    )
    if has_scale:
        assert scale is not None
        args.append(scale)
        in_specs.append(pl.BlockSpec((c,), lambda i: (0,)))
    args.extend([mean, rstd])
    in_specs.extend(
        [
            pl.BlockSpec((m,), lambda i: (0,)),
            pl.BlockSpec((m,), lambda i: (0,)),
        ]
        if masked
        else [
            pl.BlockSpec((bm,), lambda i: (i,)),
            pl.BlockSpec((bm,), lambda i: (i,)),
        ]
    )
    out_spec = (
        pl.BlockSpec((m, c), lambda i: (0, 0))
        if masked
        else pl.BlockSpec((bm, c), lambda i: (i, 0))
    )

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((m, c), jnp.bfloat16),
        grid=(pl.cdiv(m, bm),),
        in_specs=in_specs,
        out_specs=out_spec,
        compiler_params=pltriton.CompilerParams(num_warps=num_warps, num_stages=num_stages),
        interpret=interpret,
        name=f"tc2_ln_bwd_dx_c{c}_bm{bm}",
    )(*args)


@functools.lru_cache(maxsize=None)
def _get_pallas_ln_op(
    eps: float,
    has_scale: bool,
    has_offset: bool,
    scale_dtype: jnp.dtype | None,
    offset_dtype: jnp.dtype | None,
    interpret: bool,
    override_block_m: int = 0,
    override_warps: int = 0,
    num_stages: int = 1,
    bwd_impl: str = "pallas",
    opt_remat: bool = False,
    jax_bwd_max_m: int = _AUTO_LN_JAX_BWD_MAX_M,
):
    """Build and cache a custom_vjp Pallas LayerNorm op with split dx vs dscale/doffset."""
    use_opt_remat = bool(opt_remat)
    # jax_bwd_max_m is kept in the lru_cache key alongside opt_remat so policy changes
    # never alias cached custom_vjp ops.
    _ = int(jax_bwd_max_m)

    def _run_bwd_dx(dy2d, x2d, sf, mean, rstd, *, with_scale: bool):
        if bwd_impl == "jax":
            return _jax_ln_bwd_dx_impl(dy2d, x2d, sf, mean, rstd, has_scale=with_scale)
        return _pallas_ln_bwd_dx_impl(
            dy2d.astype(jnp.bfloat16),
            x2d,
            sf,
            mean,
            rstd,
            has_scale=with_scale,
            interpret=interpret,
            override_block_m=override_block_m,
            override_warps=override_warps,
            num_stages=num_stages,
        )

    if has_scale and has_offset:

        @jax.custom_vjp
        def _op(x2d, scale, offset):
            return _pallas_ln_fwd_impl(
                x2d,
                scale.astype(jnp.float32),
                offset.astype(jnp.float32),
                eps=eps,
                has_scale=True,
                has_offset=True,
                save_stats=False,
                interpret=interpret,
                override_block_m=override_block_m,
                override_warps=override_warps,
                num_stages=num_stages,
            )

        def _fwd(x2d, scale, offset):
            sf = scale.astype(jnp.float32)
            of = offset.astype(jnp.float32)
            y, mean, rstd = _pallas_ln_fwd_impl(
                x2d,
                sf,
                of,
                eps=eps,
                has_scale=True,
                has_offset=True,
                save_stats=True,
                interpret=interpret,
                override_block_m=override_block_m,
                override_warps=override_warps,
                num_stages=num_stages,
            )
            return y, (x2d, sf, mean, rstd)

        def _bwd(res, dy2d):
            x2d, sf, mean, rstd = res
            dx = _run_bwd_dx(dy2d, x2d, sf, mean, rstd, with_scale=True)
            # Split dscale & doffset as separate pure-JAX FP32 ops so XLA DCEs
            # them completely when differentiating inputs only (e.g. sequence_gradients).
            dy_f32 = dy2d.astype(jnp.float32)
            x_hat = (x2d.astype(jnp.float32) - mean[:, None]) * rstd[:, None]
            dscale = jnp.sum(dy_f32 * x_hat, axis=0).astype(scale_dtype)
            doffset = jnp.sum(dy_f32, axis=0).astype(offset_dtype)
            return dx, dscale, doffset

        _op.defvjp(_fwd, _bwd, optimize_remat=use_opt_remat)
        return _op

    if has_scale:

        @jax.custom_vjp
        def _op(x2d, scale):
            return _pallas_ln_fwd_impl(
                x2d,
                scale.astype(jnp.float32),
                None,
                eps=eps,
                has_scale=True,
                has_offset=False,
                save_stats=False,
                interpret=interpret,
                override_block_m=override_block_m,
                override_warps=override_warps,
                num_stages=num_stages,
            )

        def _fwd(x2d, scale):
            sf = scale.astype(jnp.float32)
            y, mean, rstd = _pallas_ln_fwd_impl(
                x2d,
                sf,
                None,
                eps=eps,
                has_scale=True,
                has_offset=False,
                save_stats=True,
                interpret=interpret,
                override_block_m=override_block_m,
                override_warps=override_warps,
                num_stages=num_stages,
            )
            return y, (x2d, sf, mean, rstd)

        def _bwd(res, dy2d):
            x2d, sf, mean, rstd = res
            dx = _run_bwd_dx(dy2d, x2d, sf, mean, rstd, with_scale=True)
            dy_f32 = dy2d.astype(jnp.float32)
            x_hat = (x2d.astype(jnp.float32) - mean[:, None]) * rstd[:, None]
            dscale = jnp.sum(dy_f32 * x_hat, axis=0).astype(scale_dtype)
            return dx, dscale

        _op.defvjp(_fwd, _bwd, optimize_remat=use_opt_remat)
        return _op

    if has_offset:

        @jax.custom_vjp
        def _op(x2d, offset):
            return _pallas_ln_fwd_impl(
                x2d,
                None,
                offset.astype(jnp.float32),
                eps=eps,
                has_scale=False,
                has_offset=True,
                save_stats=False,
                interpret=interpret,
                override_block_m=override_block_m,
                override_warps=override_warps,
                num_stages=num_stages,
            )

        def _fwd(x2d, offset):
            of = offset.astype(jnp.float32)
            y, mean, rstd = _pallas_ln_fwd_impl(
                x2d,
                None,
                of,
                eps=eps,
                has_scale=False,
                has_offset=True,
                save_stats=True,
                interpret=interpret,
                override_block_m=override_block_m,
                override_warps=override_warps,
                num_stages=num_stages,
            )
            return y, (x2d, mean, rstd)

        def _bwd(res, dy2d):
            x2d, mean, rstd = res
            dx = _run_bwd_dx(dy2d, x2d, None, mean, rstd, with_scale=False)
            doffset = jnp.sum(dy2d.astype(jnp.float32), axis=0).astype(offset_dtype)
            return dx, doffset

        _op.defvjp(_fwd, _bwd, optimize_remat=use_opt_remat)
        return _op

    @jax.custom_vjp
    def _op(x2d):
        return _pallas_ln_fwd_impl(
            x2d,
            None,
            None,
            eps=eps,
            has_scale=False,
            has_offset=False,
            save_stats=False,
            interpret=interpret,
            override_block_m=override_block_m,
            override_warps=override_warps,
            num_stages=num_stages,
        )

    def _fwd(x2d):
        y, mean, rstd = _pallas_ln_fwd_impl(
            x2d,
            None,
            None,
            eps=eps,
            has_scale=False,
            has_offset=False,
            save_stats=True,
            interpret=interpret,
            override_block_m=override_block_m,
            override_warps=override_warps,
            num_stages=num_stages,
        )
        return y, (x2d, mean, rstd)

    def _bwd(res, dy2d):
        x2d, mean, rstd = res
        dx = _run_bwd_dx(dy2d, x2d, None, mean, rstd, with_scale=False)
        return (dx,)

    _op.defvjp(_fwd, _bwd, optimize_remat=use_opt_remat)
    return _op


def pallas_layernorm_bf16(
    x: jax.Array,
    scale: jax.Array | None = None,
    offset: jax.Array | None = None,
    *,
    eps: float = 1e-5,
    interpret: bool | None = None,
) -> jax.Array:
    """Apply fused single-pass Pallas Triton BF16 LayerNorm along the last axis."""
    x = jnp.asarray(x)
    orig_shape = x.shape
    c = int(orig_shape[-1])
    m = math.prod(int(d) for d in orig_shape[:-1])
    x2d = x.reshape((m, c))
    use_interpret = resolve_interpret_mode(interpret)
    has_scale = scale is not None
    has_offset = offset is not None
    resolved_max_m, max_m_explicit = _parse_ln_jax_bwd_max_m()
    opt_remat = resolve_ln_opt_remat()
    tuning = _resolve_ln_tuning_with_max_m(m, resolved_max_m, max_m_explicit)
    op = _get_pallas_ln_op(
        float(eps),
        has_scale,
        has_offset,
        jnp.dtype(scale.dtype) if has_scale else None,
        jnp.dtype(offset.dtype) if has_offset else None,
        use_interpret,
        tuning.block_m,
        tuning.num_warps,
        tuning.num_stages,
        tuning.bwd_impl,
        opt_remat,
        resolved_max_m,
    )
    if has_scale and has_offset:
        y2d = op(x2d, scale, offset)
    elif has_scale:
        y2d = op(x2d, scale)
    elif has_offset:
        y2d = op(x2d, offset)
    else:
        y2d = op(x2d)
    return y2d.reshape(orig_shape)
