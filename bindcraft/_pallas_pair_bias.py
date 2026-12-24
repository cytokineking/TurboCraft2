# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
# Governed by the Ariax Bio Source-Available License 1.0 (see LICENSE).

"""Fused Pallas Triton LayerNorm + linear projection + head-major transpose for MSARow pair bias.

Replaces the 4-pass sequence in ``MSARowAttentionWithPairBias``:
    LayerNorm(pair_act [N, N, C]) -> [N, N, C] @ W [C, H] -> transpose [H, N, N]
with the exact algebraic identity:
    LN(x) @ W = rstd(x) * ((x - mean(x)) @ (gamma[:, None] * W)) + (beta @ W)
evaluated in a single read of ``x [M, C]`` writing only ``[H_pad, M]`` (sliced
zero-copy to ``[H, M]`` outside Pallas), and a single-pass backward ``dx`` kernel
that never materializes or reloads the ``[N, N, C]`` normalized pair tensor.
"""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as pltriton

SUPPORTED_WIDTHS: tuple[int, ...] = (64, 128, 256)
SUPPORTED_HEADS: tuple[int, ...] = (4, 8, 16)
MAX_I32_ELEMS: int = (1 << 31) - 1


def _pad_heads(h: int) -> int:
    # Triton tl.dot requires tile dims >= 16 and powers of 2.
    return 16 if h <= 16 else 1 << (h - 1).bit_length()


def _select_block_m(m: int, c: int) -> tuple[int, bool]:
    # Minimum BM=16 for tl.dot compatibility on GPU Triton.
    target = 32 if c <= 128 else 16
    if m % target == 0:
        return target, False
    if m >= 16 and target == 32 and m % 16 == 0:
        return 16, False
    if m < 16:
        return 16, True
    return target, True


def _resolve_interpret(interpret: bool | None) -> bool:
    if interpret is not None:
        return bool(interpret)
    try:
        if jax.default_backend().lower() not in ("gpu", "cuda"):
            return True
        from bindcraft import _accel_cuda
        return not _accel_cuda.is_cuda_backend()
    except Exception:
        return True


def _fwd_kernel_impl(
    x2d: jax.Array,
    w_eff_cp: jax.Array,
    b_eff_p: jax.Array,
    *,
    eps: float,
    interpret: bool,
):
    """Single-pass fused LN + W_eff projection writing head-major [H_pad, M] BF16."""
    m, c = int(x2d.shape[0]), int(x2d.shape[1])
    h_pad = int(w_eff_cp.shape[1])
    bm, masked = _select_block_m(m, c)
    num_warps = 4
    inv_c = np.float32(1.0 / c)
    eps32 = np.float32(eps)
    out_dtype = x2d.dtype

    def kernel(x_ref, w_ref, b_ref, out_ref, mean_ref, rstd_ref):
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

        # Single-pass centered variance avoids catastrophic cancellation.
        mean = jnp.sum(xv, axis=1) * inv_c
        diff = xv - mean[:, None]
        var = jnp.sum(diff * diff, axis=1) * inv_c
        rstd = jax.lax.rsqrt(var + eps32)
        x_hat = diff * rstd[:, None]

        # [BM, C] @ [C, H_pad] -> [BM, H_pad] -> transpose [H_pad, BM]
        # Compute in FP32/TF32 via tl.dot (zero slice, zero loops, zero [BM, C, H] temp).
        w_tile = w_ref[...].astype(jnp.float32)
        b_tile = b_ref[...].astype(jnp.float32)
        y_mh = jnp.dot(x_hat, w_tile) + b_tile[None, :]
        y_hm = jnp.swapaxes(y_mh, 0, 1).astype(out_dtype)

        if masked:
            pltriton.store(out_ref.at[:, pl.ds(row_start, bm)], y_hm, mask=row_mask[None, :])
            pltriton.store(mean_ref.at[pl.ds(row_start, bm)], mean, mask=row_mask)
            pltriton.store(rstd_ref.at[pl.ds(row_start, bm)], rstd, mask=row_mask)
        else:
            out_ref[...] = y_hm
            mean_ref[...] = mean
            rstd_ref[...] = rstd

    in_specs = (
        pl.BlockSpec((m, c), lambda i: (0, 0)) if masked else pl.BlockSpec((bm, c), lambda i: (i, 0)),
        pl.BlockSpec((c, h_pad), lambda i: (0, 0)),
        pl.BlockSpec((h_pad,), lambda i: (0,)),
    )
    out_specs = (
        (
            pl.BlockSpec((h_pad, m), lambda i: (0, 0)),
            pl.BlockSpec((m,), lambda i: (0,)),
            pl.BlockSpec((m,), lambda i: (0,)),
        )
        if masked
        else (
            pl.BlockSpec((h_pad, bm), lambda i: (0, i)),
            pl.BlockSpec((bm,), lambda i: (i,)),
            pl.BlockSpec((bm,), lambda i: (i,)),
        )
    )
    return pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((h_pad, m), out_dtype),
            jax.ShapeDtypeStruct((m,), jnp.float32),
            jax.ShapeDtypeStruct((m,), jnp.float32),
        ),
        grid=(pl.cdiv(m, bm),),
        in_specs=in_specs,
        out_specs=out_specs,
        compiler_params=pltriton.CompilerParams(num_warps=num_warps, num_stages=1),
        interpret=interpret,
        name=f"tc2_pair_ln_proj_fwd_c{c}_hp{h_pad}_bm{bm}",
    )(x2d, w_eff_cp, b_eff_p)


def _bwd_dx_kernel_impl(
    dy_pm: jax.Array,
    x2d: jax.Array,
    w_eff_pc: jax.Array,
    mean: jax.Array,
    rstd: jax.Array,
    *,
    interpret: bool,
) -> jax.Array:
    """Single-pass backward dx kernel reading x [M, C] and dy [H_pad, M] only."""
    m, c = int(x2d.shape[0]), int(x2d.shape[1])
    h_pad = int(w_eff_pc.shape[0])
    bm, masked = _select_block_m(m, c)
    num_warps = 4
    inv_c = np.float32(1.0 / c)
    out_dtype = x2d.dtype

    def kernel(dy_ref, x_ref, w_ref, mean_ref, rstd_ref, dx_ref):
        if masked:
            pid = pl.program_id(0)
            row_start = pid * bm
            rows = row_start + jnp.arange(bm, dtype=jnp.int32)
            row_mask = rows < m
            mask2d = row_mask[:, None]
            dy_tile = pltriton.load(
                dy_ref.at[:, pl.ds(row_start, bm)],
                mask=row_mask[None, :],
                other=0.0,
            ).astype(jnp.float32)  # [H_pad, BM]
            xv = pltriton.load(
                x_ref.at[pl.ds(row_start, bm), :],
                mask=mask2d,
                other=0.0,
            ).astype(jnp.float32)
            mv = pltriton.load(mean_ref.at[pl.ds(row_start, bm)], mask=row_mask, other=0.0)
            rv = pltriton.load(rstd_ref.at[pl.ds(row_start, bm)], mask=row_mask, other=0.0)
        else:
            dy_tile = dy_ref[...].astype(jnp.float32)  # [H_pad, BM]
            xv = x_ref[...].astype(jnp.float32)
            mv = mean_ref[...]
            rv = rstd_ref[...]

        # dx_hat = dy_tile^T @ w_eff_pc  ([BM, H_pad] @ [H_pad, C] -> [BM, C])
        w_tile = w_ref[...].astype(jnp.float32)
        dx_hat = jnp.dot(jnp.swapaxes(dy_tile, 0, 1), w_tile)

        x_hat = (xv - mv[:, None]) * rv[:, None]
        c1 = jnp.sum(dx_hat, axis=1) * inv_c
        c2 = jnp.sum(dx_hat * x_hat, axis=1) * inv_c
        dx = (rv[:, None] * (dx_hat - c1[:, None] - x_hat * c2[:, None])).astype(out_dtype)

        if masked:
            pltriton.store(dx_ref.at[pl.ds(row_start, bm), :], dx, mask=mask2d)
        else:
            dx_ref[...] = dx

    in_specs = (
        (
            pl.BlockSpec((h_pad, m), lambda i: (0, 0)),
            pl.BlockSpec((m, c), lambda i: (0, 0)),
            pl.BlockSpec((h_pad, c), lambda i: (0, 0)),
            pl.BlockSpec((m,), lambda i: (0,)),
            pl.BlockSpec((m,), lambda i: (0,)),
        )
        if masked
        else (
            pl.BlockSpec((h_pad, bm), lambda i: (0, i)),
            pl.BlockSpec((bm, c), lambda i: (i, 0)),
            pl.BlockSpec((h_pad, c), lambda i: (0, 0)),
            pl.BlockSpec((bm,), lambda i: (i,)),
            pl.BlockSpec((bm,), lambda i: (i,)),
        )
    )
    out_spec = (
        pl.BlockSpec((m, c), lambda i: (0, 0))
        if masked
        else pl.BlockSpec((bm, c), lambda i: (i, 0))
    )
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((m, c), out_dtype),
        grid=(pl.cdiv(m, bm),),
        in_specs=in_specs,
        out_specs=out_spec,
        compiler_params=pltriton.CompilerParams(num_warps=num_warps, num_stages=1),
        interpret=interpret,
        name=f"tc2_pair_ln_proj_bwd_dx_c{c}_hp{h_pad}_bm{bm}",
    )(dy_pm, x2d, w_eff_pc, mean, rstd)


def _reference_pair_ln_proj_bhs(
    x2d: jax.Array,
    scale: jax.Array,
    offset: jax.Array,
    w_ch: jax.Array,
    *,
    eps: float,
) -> jax.Array:
    """Exact FP32 reference for ``LN(x) @ W`` transposed to ``[H, M]``."""
    xf = x2d.astype(jnp.float32)
    mean = jnp.mean(xf, axis=1, keepdims=True)
    diff = xf - mean
    rstd = jax.lax.rsqrt(jnp.mean(diff * diff, axis=1, keepdims=True) + np.float32(eps))
    xn = diff * rstd * scale.astype(jnp.float32)[None, :] + offset.astype(jnp.float32)[None, :]
    out = jnp.matmul(xn, w_ch.astype(jnp.float32))
    return jnp.swapaxes(out, 0, 1).astype(x2d.dtype)


@functools.lru_cache(maxsize=16)
def _make_fused_pair_ln_proj_op(eps: float, interpret: bool, h_orig: int):
    h_pad = _pad_heads(h_orig)
    pad_h = h_pad - h_orig

    def _pack_wb(scale, offset, w_ch):
        w_eff = scale.astype(jnp.float32)[:, None] * w_ch.astype(jnp.float32)  # [C, H]
        b_eff = jnp.sum(offset.astype(jnp.float32)[:, None] * w_ch.astype(jnp.float32), axis=0)  # [H]
        if pad_h > 0:
            w_eff_p = jnp.pad(w_eff, ((0, 0), (0, pad_h)))
            b_eff_p = jnp.pad(b_eff, ((0, pad_h),))
        else:
            w_eff_p, b_eff_p = w_eff, b_eff
        return w_eff_p, b_eff_p

    @jax.custom_vjp
    def _op(x2d: jax.Array, scale: jax.Array, offset: jax.Array, w_ch: jax.Array) -> jax.Array:
        w_eff_p, b_eff_p = _pack_wb(scale, offset, w_ch)
        out_pm, _, _ = _fwd_kernel_impl(x2d, w_eff_p, b_eff_p, eps=eps, interpret=interpret)
        return out_pm[:h_orig] if pad_h > 0 else out_pm

    def _fwd(x2d: jax.Array, scale: jax.Array, offset: jax.Array, w_ch: jax.Array):
        w_eff_p, b_eff_p = _pack_wb(scale, offset, w_ch)
        out_pm, mean, rstd = _fwd_kernel_impl(x2d, w_eff_p, b_eff_p, eps=eps, interpret=interpret)
        out_hm = out_pm[:h_orig] if pad_h > 0 else out_pm
        return out_hm, (x2d, scale, offset, w_ch, w_eff_p, mean, rstd)

    def _bwd(res, dy_hm: jax.Array):
        x2d, scale, offset, w_ch, w_eff_p, mean, rstd = res
        dy_pm = jnp.pad(dy_hm, ((0, pad_h), (0, 0))) if pad_h > 0 else dy_hm
        dx = _bwd_dx_kernel_impl(dy_pm, x2d, w_eff_p.T, mean, rstd, interpret=interpret)

        # Pure-JAX parameter grads: XLA DCEs these completely during frozen-weight
        # BindCraft2 sequence optimization (zero extra FLOPs/HBM when unused).
        dy_mh = jnp.swapaxes(dy_hm.astype(jnp.float32), 0, 1)  # [M, H]
        x_hat = (x2d.astype(jnp.float32) - mean[:, None]) * rstd[:, None]  # [M, C]
        dw_eff = jnp.matmul(x_hat.T, dy_mh)  # [C, H]
        db_eff = jnp.sum(dy_mh, axis=0)  # [H]
        wf = w_ch.astype(jnp.float32)
        sf = scale.astype(jnp.float32)
        of = offset.astype(jnp.float32)
        dscale = jnp.sum(dw_eff * wf, axis=1).astype(scale.dtype)
        doffset = jnp.matmul(wf, db_eff).astype(offset.dtype)
        dw = (dw_eff * sf[:, None] + of[:, None] * db_eff[None, :]).astype(w_ch.dtype)
        return (dx, dscale, doffset, dw)

    _op.defvjp(_fwd, _bwd)
    return _op


def supports_pair_ln_proj_bhs(pair_act: jax.Array, num_heads: int) -> bool:
    """Check eligibility before the caller reserves the LayerNorm parameter scope."""
    if pair_act.ndim != 3 or pair_act.dtype != jnp.bfloat16:
        return False
    n1, n2, c = pair_act.shape
    return c in SUPPORTED_WIDTHS and num_heads in SUPPORTED_HEADS and 0 < n1 * n2 * c <= MAX_I32_ELEMS


def pallas_fused_pair_ln_proj_bhs(
    pair_act: jax.Array,
    scale: jax.Array,
    offset: jax.Array,
    weights_ch: jax.Array,
    *,
    eps: float = 1e-5,
    interpret: bool | None = None,
) -> jax.Array | None:
    """Compute ``einsum('qkc,ch->hqk', LayerNorm(pair_act), weights_ch)`` in 1 pass.

    Returns ``None`` if shape/dtype is unsupported so callers can fall back cleanly.
    """
    if weights_ch.ndim != 2 or not supports_pair_ln_proj_bhs(pair_act, weights_ch.shape[1]):
        return None
    n1, n2, c = pair_act.shape
    if weights_ch.shape[0] != c:
        return None
    h = weights_ch.shape[1]
    m = n1 * n2
    eff_interp = _resolve_interpret(interpret)
    op = _make_fused_pair_ln_proj_op(float(eps), eff_interp, h)
    out_hm = op(pair_act.reshape((m, c)), scale, offset, weights_ch)
    return out_hm.reshape((h, n1, n2))
