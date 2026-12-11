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


def _select_block_m(m: int, c: int) -> tuple[int, bool]:
    """Select power-of-2 row tile BLOCK_M and whether row tail masking is needed.

    Targets <= 2048 elements per CTA (4 KB BF16 / 8 KB FP32) for high occupancy
    and 128-bit coalesced vector loads without register spilling on backward:
      C=64  -> target BLOCK_M=16 (1024 elems)
      C=128 -> target BLOCK_M=16 (2048 elems)
      C=256 -> target BLOCK_M=8  (2048 elems)
      C=512 -> target BLOCK_M=4  (2048 elems)
    """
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


def _select_num_warps(block_m: int, c: int) -> int:
    """Choose warp count matching tile size (2 warps for tiny tiles, 4 otherwise)."""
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
):
    """Single-pass Pallas Triton BF16 LayerNorm forward kernel."""
    m, c = int(x2d.shape[0]), int(x2d.shape[1])
    bm, masked = _select_block_m(m, c)
    num_warps = _select_num_warps(bm, c)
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
        compiler_params=pltriton.CompilerParams(num_warps=num_warps, num_stages=1),
        interpret=interpret,
        name=kname,
    )(*args)


def _pallas_ln_bwd_dx_impl(
    dy2d: jax.Array,
    x2d: jax.Array,
    scale: jax.Array | None,
    mean: jax.Array,
    rstd: jax.Array,
    *,
    has_scale: bool,
    interpret: bool,
) -> jax.Array:
    """Single-pass Pallas Triton BF16 LayerNorm backward dx-only kernel."""
    m, c = int(x2d.shape[0]), int(x2d.shape[1])
    bm, masked = _select_block_m(m, c)
    num_warps = _select_num_warps(bm, c)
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
        compiler_params=pltriton.CompilerParams(num_warps=num_warps, num_stages=1),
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
):
    """Build and cache a custom_vjp Pallas LayerNorm op with split dx vs dscale/doffset."""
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
            )
            return y, (x2d, sf, mean, rstd)

        def _bwd(res, dy2d):
            x2d, sf, mean, rstd = res
            dx = _pallas_ln_bwd_dx_impl(
                dy2d.astype(jnp.bfloat16),
                x2d,
                sf,
                mean,
                rstd,
                has_scale=True,
                interpret=interpret,
            )
            # Split dscale & doffset as separate pure-JAX FP32 ops so XLA DCEs
            # them completely when differentiating inputs only (e.g. sequence_gradients).
            dy_f32 = dy2d.astype(jnp.float32)
            x_hat = (x2d.astype(jnp.float32) - mean[:, None]) * rstd[:, None]
            dscale = jnp.sum(dy_f32 * x_hat, axis=0).astype(scale_dtype)
            doffset = jnp.sum(dy_f32, axis=0).astype(offset_dtype)
            return dx, dscale, doffset

        _op.defvjp(_fwd, _bwd)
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
            )
            return y, (x2d, sf, mean, rstd)

        def _bwd(res, dy2d):
            x2d, sf, mean, rstd = res
            dx = _pallas_ln_bwd_dx_impl(
                dy2d.astype(jnp.bfloat16),
                x2d,
                sf,
                mean,
                rstd,
                has_scale=True,
                interpret=interpret,
            )
            dy_f32 = dy2d.astype(jnp.float32)
            x_hat = (x2d.astype(jnp.float32) - mean[:, None]) * rstd[:, None]
            dscale = jnp.sum(dy_f32 * x_hat, axis=0).astype(scale_dtype)
            return dx, dscale

        _op.defvjp(_fwd, _bwd)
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
            )
            return y, (x2d, mean, rstd)

        def _bwd(res, dy2d):
            x2d, mean, rstd = res
            dx = _pallas_ln_bwd_dx_impl(
                dy2d.astype(jnp.bfloat16),
                x2d,
                None,
                mean,
                rstd,
                has_scale=False,
                interpret=interpret,
            )
            doffset = jnp.sum(dy2d.astype(jnp.float32), axis=0).astype(offset_dtype)
            return dx, doffset

        _op.defvjp(_fwd, _bwd)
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
        )
        return y, (x2d, mean, rstd)

    def _bwd(res, dy2d):
        x2d, mean, rstd = res
        dx = _pallas_ln_bwd_dx_impl(
            dy2d.astype(jnp.bfloat16),
            x2d,
            None,
            mean,
            rstd,
            has_scale=False,
            interpret=interpret,
        )
        return (dx,)

    _op.defvjp(_fwd, _bwd)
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
    op = _get_pallas_ln_op(
        float(eps),
        has_scale,
        has_offset,
        jnp.dtype(scale.dtype) if has_scale else None,
        jnp.dtype(offset.dtype) if has_offset else None,
        use_interpret,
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
