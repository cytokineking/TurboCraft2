# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
# Governed by the Ariax Bio Source-Available License 1.0 (see LICENSE).

"""Zero-dependency Pallas Triton fused TriangleMultiplication prologue & backward.

Fuses the PG4 TriMul prologue:
    ab_t = (p + b_p) * sigmoid(g + b_g) * mask
and its backward pass:
    d_p = d_ab_t * mask * sigmoid(g + b_g)
    d_g = d_p * (p + b_p) * (1 - sigmoid(g + b_g))
into single-pass Pallas Triton kernels operating on contiguous ``[2, 2*C, N*N]``
buffers produced by an unbiased transposed PG4 GEMM, eliminating XLA's separate
``loop_multiply_fusion`` and ``input_concatenate_fusion`` transpose/gate passes.

Bias gradients (``d_bp``, ``d_bg``) and ``d_mask`` are split out as separate
pure-JAX FP32 ops outside the Pallas backward kernel so XLA DCE eliminates them
completely when differentiating activations only (sequence-only design gradients),
while remaining exact when parameters or mask are differentiated or under ``vmap``.

Opt-in via ``BC2_CUDA_PALLAS_TRIMUL_PROLOGUE=1`` (default ``0`` pending live
Wave 2 SM90/SM120 A/B benchmarking).
"""
from __future__ import annotations

import concurrent.futures
import math
import os
import warnings

import jax
import jax.experimental.pallas as pl
from jax.experimental.pallas import triton as pltriton
import jax.numpy as jnp
import numpy as np

from bindcraft import _pallas_cuda

_TRUE_VALUES = frozenset({"1", "true", "t", "yes", "y", "on"})
_MAX_CUDA_GRID_Y = 65535
_MAX_I32_ELEMS = (1 << 31) - 1

# Minimum sequence length where the Pallas Triton TriMul prologue kernel is enabled.
MIN_TRIMUL_N: int = 128

_PALLAS_TRIMUL_SELFTEST_CACHE: dict[tuple[str, str, str], bool] = {}


def pallas_trimul_prologue_enabled() -> bool:
    """Return True when BC2_CUDA_PALLAS_TRIMUL_PROLOGUE explicitly enables fusion (default: 0)."""
    return os.environ.get("BC2_CUDA_PALLAS_TRIMUL_PROLOGUE", "0").strip().lower() in _TRUE_VALUES


def resolve_interpret_mode(interpret: bool | None = None) -> bool:
    """Fail-closed interpret resolution matching ``_pallas_cuda.resolve_interpret_mode``."""
    return _pallas_cuda.resolve_interpret_mode(interpret)


def _choose_tiles(c2: int, m: int) -> tuple[int, int]:
    """Select power-of-2 ``(block_c, block_m)`` tiles for ``[2, c2, m]`` BF16 tensors."""
    block_c = 4 if c2 % 4 == 0 else (2 if c2 % 2 == 0 else 1)
    if m >= 256:
        block_m = 256
    elif m >= 128:
        block_m = 128
    elif m >= 64:
        block_m = 64
    elif m >= 32:
        block_m = 32
    else:
        block_m = 16
    return block_c, block_m


def can_use_pallas_trimul(
    n: int,
    c_mid: int,
    dtype,
    *,
    min_n: int = MIN_TRIMUL_N,
) -> bool:
    """Return True when the Pallas Triton TriMul prologue kernel supports ``(n, c_mid, dtype)``.

    Guards:
      - BF16 only (``dtype == jnp.bfloat16``).
      - ``n >= min_n`` (default ``128``; 32-aligned and 16-aligned ``n`` hit the unmasked fast
        path, while non-divisible ``n`` take the bounds-masked tail path).
      - ``c_mid >= 1`` and signed int32 element ceiling (``4 * c_mid * n^2 <= INT32_MAX``).
      - CUDA grid limits (``n_c <= 65535`` and ``n_m <= 65535``).
    """
    if jnp.dtype(dtype) != jnp.bfloat16:
        return False
    if int(n) < int(min_n) or int(c_mid) < 1:
        return False
    c2 = 2 * int(c_mid)
    m = int(n) * int(n)
    if 2 * c2 * m > _MAX_I32_ELEMS:
        return False
    block_c, block_m = _choose_tiles(c2, m)
    n_c = c2 // block_c
    n_m = (m + block_m - 1) // block_m
    return n_c <= _MAX_CUDA_GRID_Y and n_m <= _MAX_CUDA_GRID_Y


def _validate_inputs(pg_t: jax.Array, b_p: jax.Array, b_g: jax.Array, mask: jax.Array) -> tuple[int, tuple[int, ...], int]:
    if pg_t.ndim < 2:
        raise ValueError(f"Expected pg_t.ndim >= 2, got shape {pg_t.shape}")
    if pg_t.dtype != jnp.bfloat16:
        raise ValueError(f"Expected pg_t.dtype == bfloat16, got {pg_t.dtype}")
    if b_p.ndim != 1 or b_g.ndim != 1:
        raise ValueError(f"Expected 1D b_p/b_g, got shapes {b_p.shape} and {b_g.shape}")
    c2 = int(b_p.shape[0])
    if c2 < 1 or pg_t.shape[0] != 2 * c2:
        raise ValueError(f"Expected pg_t.shape[0] == 2 * len(b_p) ({2 * c2}), got {pg_t.shape[0]}")
    if b_g.shape != (c2,):
        raise ValueError(f"Expected b_g.shape == ({c2},), got {b_g.shape}")
    spatial_shape = tuple(int(d) for d in pg_t.shape[1:])
    m = math.prod(spatial_shape)
    if m < 1:
        raise ValueError(f"Expected non-empty spatial dims, got shape {spatial_shape}")
    if math.prod(int(d) for d in mask.shape) != m:
        raise ValueError(f"Expected mask size == {m}, got shape {mask.shape}")
    if 2 * c2 * m > _MAX_I32_ELEMS:
        raise ValueError(f"TriMul tensor exceeds signed int32 element limit: 2*{c2}*{m} > {_MAX_I32_ELEMS}")
    return c2, spatial_shape, m


def _fwd_pallas(pg_t: jax.Array, b_p: jax.Array, b_g: jax.Array, mask: jax.Array, *, interpret: bool) -> jax.Array:
    c2, spatial_shape, m = _validate_inputs(pg_t, b_p, b_g, mask)
    pg_3d = pg_t.reshape((2, c2, m))
    mask_1d = mask.reshape((m,))
    block_c, block_m = _choose_tiles(c2, m)
    n_c = c2 // block_c
    n_m = (m + block_m - 1) // block_m
    compiler_params = pltriton.CompilerParams(num_warps=4, num_stages=2)

    if m % block_m == 0:
        def _fwd_kernel_div(pg_ref, bp_ref, bg_ref, mask_ref, ab_ref):
            p = pg_ref[0, :, :].astype(jnp.float32)
            g = pg_ref[1, :, :].astype(jnp.float32)
            bp = bp_ref[:].astype(jnp.float32)[:, None]
            bg = bg_ref[:].astype(jnp.float32)[:, None]
            mk = mask_ref[:].astype(jnp.float32)[None, :]
            ab = (p + bp) * jax.nn.sigmoid(g + bg) * mk
            ab_ref[:, :] = ab.astype(jnp.bfloat16)

        ab_2d = pl.pallas_call(
            _fwd_kernel_div,
            out_shape=jax.ShapeDtypeStruct((c2, m), jnp.bfloat16),
            in_specs=[
                pl.BlockSpec((2, block_c, block_m), lambda ic, im: (0, ic, im)),
                pl.BlockSpec((block_c,), lambda ic, im: (ic,)),
                pl.BlockSpec((block_c,), lambda ic, im: (ic,)),
                pl.BlockSpec((block_m,), lambda ic, im: (im,)),
            ],
            out_specs=pl.BlockSpec((block_c, block_m), lambda ic, im: (ic, im)),
            grid=(n_c, n_m),
            compiler_params=compiler_params,
            interpret=interpret,
            name="tc2_trimul_gate_mask_fwd",
        )(pg_3d, b_p, b_g, mask_1d)
    else:
        def _fwd_kernel_tail(pg_ref, bp_ref, bg_ref, mask_ref, ab_ref):
            ic = pl.program_id(0)
            im = pl.program_id(1)
            c_slice = pl.dslice(ic * block_c, block_c)
            m_slice = pl.dslice(im * block_m, block_m)
            m_valid = (im * np.int32(block_m) + jnp.arange(block_m, dtype=jnp.int32)) < np.int32(m)
            m_valid_2d = jnp.broadcast_to(m_valid[None, :], (block_c, block_m))
            p = pltriton.load(
                pg_ref.at[jnp.int32(0), c_slice, m_slice], mask=m_valid_2d, other=0.0
            ).astype(jnp.float32)
            g = pltriton.load(
                pg_ref.at[jnp.int32(1), c_slice, m_slice], mask=m_valid_2d, other=0.0
            ).astype(jnp.float32)
            bp = bp_ref[c_slice].astype(jnp.float32)[:, None]
            bg = bg_ref[c_slice].astype(jnp.float32)[:, None]
            mk = pltriton.load(
                mask_ref.at[m_slice], mask=m_valid, other=0.0
            ).astype(jnp.float32)[None, :]
            ab = (p + bp) * jax.nn.sigmoid(g + bg) * mk
            pltriton.store(ab_ref.at[c_slice, m_slice], ab.astype(jnp.bfloat16), mask=m_valid_2d)

        ab_2d = pl.pallas_call(
            _fwd_kernel_tail,
            out_shape=jax.ShapeDtypeStruct((c2, m), jnp.bfloat16),
            grid=(n_c, n_m),
            compiler_params=compiler_params,
            interpret=interpret,
            name="tc2_trimul_gate_mask_fwd_tail",
        )(pg_3d, b_p, b_g, mask_1d)

    return ab_2d.reshape((c2, *spatial_shape))


def _bwd_pallas(
    pg_t: jax.Array,
    b_p: jax.Array,
    b_g: jax.Array,
    mask: jax.Array,
    d_ab_t: jax.Array,
    *,
    interpret: bool,
) -> jax.Array:
    c2, _spatial_shape, m = _validate_inputs(pg_t, b_p, b_g, mask)
    pg_3d = pg_t.reshape((2, c2, m))
    d_ab_2d = d_ab_t.reshape((c2, m)).astype(jnp.bfloat16)
    mask_1d = mask.reshape((m,))
    block_c, block_m = _choose_tiles(c2, m)
    n_c = c2 // block_c
    n_m = (m + block_m - 1) // block_m
    compiler_params = pltriton.CompilerParams(num_warps=4, num_stages=2)

    if m % block_m == 0:
        def _bwd_kernel_div(pg_ref, bp_ref, bg_ref, mask_ref, dab_ref, dpg_ref):
            p = pg_ref[0, :, :].astype(jnp.float32)
            g = pg_ref[1, :, :].astype(jnp.float32)
            bp = bp_ref[:].astype(jnp.float32)[:, None]
            bg = bg_ref[:].astype(jnp.float32)[:, None]
            mk = mask_ref[:].astype(jnp.float32)[None, :]
            dab = dab_ref[:, :].astype(jnp.float32)
            p_val = p + bp
            s = jax.nn.sigmoid(g + bg)
            d_p = dab * mk * s
            d_g = d_p * p_val * (1.0 - s)
            dpg_ref[0, :, :] = d_p.astype(jnp.bfloat16)
            dpg_ref[1, :, :] = d_g.astype(jnp.bfloat16)

        d_pg_3d = pl.pallas_call(
            _bwd_kernel_div,
            out_shape=jax.ShapeDtypeStruct((2, c2, m), jnp.bfloat16),
            in_specs=[
                pl.BlockSpec((2, block_c, block_m), lambda ic, im: (0, ic, im)),
                pl.BlockSpec((block_c,), lambda ic, im: (ic,)),
                pl.BlockSpec((block_c,), lambda ic, im: (ic,)),
                pl.BlockSpec((block_m,), lambda ic, im: (im,)),
                pl.BlockSpec((block_c, block_m), lambda ic, im: (ic, im)),
            ],
            out_specs=pl.BlockSpec((2, block_c, block_m), lambda ic, im: (0, ic, im)),
            grid=(n_c, n_m),
            compiler_params=compiler_params,
            interpret=interpret,
            name="tc2_trimul_gate_mask_bwd",
        )(pg_3d, b_p, b_g, mask_1d, d_ab_2d)
    else:
        def _bwd_kernel_tail(pg_ref, bp_ref, bg_ref, mask_ref, dab_ref, dpg_ref):
            ic = pl.program_id(0)
            im = pl.program_id(1)
            c_slice = pl.dslice(ic * block_c, block_c)
            m_slice = pl.dslice(im * block_m, block_m)
            m_valid = (im * np.int32(block_m) + jnp.arange(block_m, dtype=jnp.int32)) < np.int32(m)
            m_valid_2d = jnp.broadcast_to(m_valid[None, :], (block_c, block_m))
            p = pltriton.load(
                pg_ref.at[jnp.int32(0), c_slice, m_slice], mask=m_valid_2d, other=0.0
            ).astype(jnp.float32)
            g = pltriton.load(
                pg_ref.at[jnp.int32(1), c_slice, m_slice], mask=m_valid_2d, other=0.0
            ).astype(jnp.float32)
            bp = bp_ref[c_slice].astype(jnp.float32)[:, None]
            bg = bg_ref[c_slice].astype(jnp.float32)[:, None]
            mk = pltriton.load(
                mask_ref.at[m_slice], mask=m_valid, other=0.0
            ).astype(jnp.float32)[None, :]
            dab = pltriton.load(
                dab_ref.at[c_slice, m_slice], mask=m_valid_2d, other=0.0
            ).astype(jnp.float32)
            p_val = p + bp
            s = jax.nn.sigmoid(g + bg)
            d_p = dab * mk * s
            d_g = d_p * p_val * (1.0 - s)
            pltriton.store(
                dpg_ref.at[jnp.int32(0), c_slice, m_slice], d_p.astype(jnp.bfloat16), mask=m_valid_2d
            )
            pltriton.store(
                dpg_ref.at[jnp.int32(1), c_slice, m_slice], d_g.astype(jnp.bfloat16), mask=m_valid_2d
            )

        d_pg_3d = pl.pallas_call(
            _bwd_kernel_tail,
            out_shape=jax.ShapeDtypeStruct((2, c2, m), jnp.bfloat16),
            grid=(n_c, n_m),
            compiler_params=compiler_params,
            interpret=interpret,
            name="tc2_trimul_gate_mask_bwd_tail",
        )(pg_3d, b_p, b_g, mask_1d, d_ab_2d)

    return d_pg_3d.reshape(pg_t.shape)


def _make_fused_trimul_gate_mask(*, interpret: bool):
    @jax.custom_vjp
    def _fused_op(pg_t: jax.Array, b_p: jax.Array, b_g: jax.Array, mask: jax.Array) -> jax.Array:
        return _fwd_pallas(pg_t, b_p, b_g, mask, interpret=interpret)

    def _fwd(pg_t: jax.Array, b_p: jax.Array, b_g: jax.Array, mask: jax.Array):
        ab_t = _fwd_pallas(pg_t, b_p, b_g, mask, interpret=interpret)
        return ab_t, (pg_t, b_p, b_g, mask)

    def _bwd(res, d_ab_t: jax.Array):
        pg_t, b_p, b_g, mask = res
        c2 = int(b_p.shape[0])
        d_pg_t = _bwd_pallas(pg_t, b_p, b_g, mask, d_ab_t, interpret=interpret)
        # Recompute bias and mask derivatives directly in FP32 outside Pallas so reductions
        # never consume BF16-rounded activation gradients, while XLA DCE still eliminates
        # them completely when differentiating activations only (design grad).
        p_2d, g_2d = jnp.unstack(pg_t.reshape((2, c2, -1)), axis=0)
        d_ab_f = d_ab_t.reshape((c2, -1)).astype(jnp.float32)
        p_f = p_2d.astype(jnp.float32) + b_p.astype(jnp.float32)[:, None]
        s_f = jax.nn.sigmoid(g_2d.astype(jnp.float32) + b_g.astype(jnp.float32)[:, None])
        mk_f = mask.reshape((1, -1)).astype(jnp.float32)
        d_p_f = d_ab_f * mk_f * s_f
        d_g_f = d_p_f * p_f * (np.float32(1.0) - s_f)
        d_bp = jnp.sum(d_p_f, axis=-1, dtype=jnp.float32).astype(b_p.dtype)
        d_bg = jnp.sum(d_g_f, axis=-1, dtype=jnp.float32).astype(b_g.dtype)

        if mask.dtype == jnp.bool_:
            d_mask = jnp.zeros(mask.shape, dtype=jax.dtypes.float0)
        else:
            d_mask = jnp.sum(d_ab_f * p_f * s_f, axis=0, dtype=jnp.float32).reshape(mask.shape).astype(mask.dtype)
        return d_pg_t, d_bp, d_bg, d_mask

    _fused_op.defvjp(_fwd, _bwd)
    return _fused_op


_fused_trimul_gate_mask_triton = _make_fused_trimul_gate_mask(interpret=False)
_fused_trimul_gate_mask_interpret = _make_fused_trimul_gate_mask(interpret=True)


def fused_trimul_gate_mask(
    pg_t: jax.Array,
    b_p: jax.Array,
    b_g: jax.Array,
    mask: jax.Array,
    *,
    interpret: bool | None = None,
) -> jax.Array:
    """Fused Pallas Triton TriMul prologue ``(p + b_p) * sigmoid(g + b_g) * mask`` + split-dx bwd.

    Args:
      pg_t: Unbiased transposed projection+gate tensor, ``bf16[4*C, N, N]`` (or ``bf16[4*C, N*N]``).
      b_p: Projection bias, ``bf16[2*C]``.
      b_g: Gate bias, ``bf16[2*C]``.
      mask: Pair mask, ``bf16[N, N]`` (or ``bf16[N*N]``).
      interpret: Optional override for Pallas interpret mode. Defaults to fail-closed
        ``_pallas_cuda.resolve_interpret_mode()``.
    """
    use_interpret = resolve_interpret_mode(interpret)
    if use_interpret:
        return _fused_trimul_gate_mask_interpret(pg_t, b_p, b_g, mask)
    return _fused_trimul_gate_mask_triton(pg_t, b_p, b_g, mask)


_fused_trimul_gate_mask = fused_trimul_gate_mask


def pg4_trimul_prologue_ab_t(
    norm_2d: jax.Array,
    w_pg: jax.Array,
    b_p: jax.Array,
    b_g: jax.Array,
    left_mask: jax.Array,
    *,
    n: int,
    c_mid: int,
    interpret: bool | None = None,
) -> jax.Array:
    """Drop-in PG4 TriMul prologue returning ``ab_t`` of shape ``[2*c_mid, n, n]``.

    When ``BC2_CUDA_PALLAS_TRIMUL_PROLOGUE=1``, ``can_use_pallas_trimul(n, c_mid, norm_2d.dtype)``
    is True, and (on live CUDA when ``interpret is None``) ``pallas_trimul_selftest_ok()`` passes,
    dispatches the unbiased transposed PG4 GEMM + fused Pallas Triton prologue kernel.
    Otherwise executes the exact ``v1.2.0`` pure-JAX PG4 prologue.
    """
    use_pallas = (
        pallas_trimul_prologue_enabled()
        and can_use_pallas_trimul(n, c_mid, norm_2d.dtype)
        and (interpret is not None or pallas_trimul_selftest_ok())
    )
    if use_pallas:
        pg_t = jnp.matmul(w_pg.T, norm_2d.T).reshape((4 * c_mid, n, n))
        return fused_trimul_gate_mask(
            pg_t,
            b_p,
            b_g,
            left_mask.astype(norm_2d.dtype),
            interpret=interpret,
        )

    pg = jnp.matmul(norm_2d, w_pg).reshape((n, n, 4 * c_mid))
    pg_t = jnp.transpose(pg, (2, 0, 1))
    p_t, g_t = jnp.split(pg_t, 2, axis=0)
    return (
        (p_t + b_p[:, None, None])
        * jax.nn.sigmoid(g_t + b_g[:, None, None])
        * left_mask[None, :, :].astype(norm_2d.dtype)
    )


def _cos_sim_np(a, b) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    if denom == 0.0:
        return 1.0 if np.allclose(af, bf) else 0.0
    return float(np.dot(af, bf) / denom)


def _run_pallas_trimul_selftest(*, interpret: bool = False) -> tuple[bool, str]:
    """Qualify both divisible (N=128) and tail-masked (N=131) paths with partial/dead masks."""
    rng = np.random.default_rng(17)
    c_mid = 128
    c2 = 2 * c_mid

    def _ref(pg_t, bp, bg, mk):
        p, g = jnp.split(pg_t, 2, axis=0)
        return (
            (p.astype(jnp.float32) + bp.astype(jnp.float32)[:, None, None])
            * jax.nn.sigmoid(g.astype(jnp.float32) + bg.astype(jnp.float32)[:, None, None])
            * mk.astype(jnp.float32)[None, :, :]
        ).astype(jnp.bfloat16)

    for n in (128, 131):
        pg = jnp.asarray(rng.standard_normal((2 * c2, n, n)) * 0.3, dtype=jnp.bfloat16)
        bp = jnp.asarray(rng.standard_normal((c2,)) * 0.25, dtype=jnp.bfloat16)
        bg = jnp.asarray(rng.standard_normal((c2,)) * 0.25 + 0.5, dtype=jnp.bfloat16)
        mask_np = np.ones((n, n), dtype=np.float32)
        mask_np[n - 16 :, :] = 0.0  # all-masked rows
        mask_np[:, n - 12 :] = 0.0  # partial columns
        mask_np[1, 5] = 0.0         # asymmetric interior hole
        mk = jnp.asarray(mask_np, dtype=jnp.bfloat16)
        cot = jnp.asarray(rng.standard_normal((c2, n, n)) * 0.2, dtype=jnp.float32)

        def _loss(fn, a, b, g, m):
            y = fn(a, b, g, m)
            return jnp.sum(y.astype(jnp.float32) * cot), y

        op = lambda a, b, g, m: fused_trimul_gate_mask(a, b, g, m, interpret=interpret)
        (_, yp), gp = jax.jit(jax.value_and_grad(lambda a, b, g, m: _loss(op, a, b, g, m), argnums=(0, 1, 2, 3), has_aux=True))(
            pg, bp, bg, mk
        )
        (_, yr), gr = jax.jit(jax.value_and_grad(lambda a, b, g, m: _loss(_ref, a, b, g, m), argnums=(0, 1, 2, 3), has_aux=True))(
            pg, bp, bg, mk
        )
        yp_np = np.asarray(yp, dtype=np.float32)
        yr_np = np.asarray(yr, dtype=np.float32)
        if not np.all(np.isfinite(yp_np)):
            return False, f"n={n} non-finite forward output"
        dead_max = float(np.max(np.abs(yp_np[:, mask_np < 0.5])))
        if dead_max != 0.0:
            return False, f"n={n} dead mask output leak {dead_max:.4e}"
        if _cos_sim_np(yp_np, yr_np) <= 0.9999:
            return False, f"n={n} fwd cosine {_cos_sim_np(yp_np, yr_np):.6f}"
        for idx, (g_p, g_r) in enumerate(zip(gp, gr)):
            gp_np = np.asarray(g_p, dtype=np.float32)
            if not np.all(np.isfinite(gp_np)):
                return False, f"n={n} non-finite grad[{idx}]"
            cos = _cos_sim_np(gp_np, g_r)
            if cos <= 0.999:
                return False, f"n={n} grad[{idx}] cosine {cos:.6f}"
    return True, ""


def _run_outside_trace(fn):
    """Run ``fn`` at top-level JAX trace_ctx without ``ensure_compile_time_eval``."""
    try:
        from jax._src import core as jax_core
        if jax_core.trace_ctx.is_top_level():
            return fn()
    except Exception:
        pass
    from bindcraft import _accel_cuda

    default_dev = getattr(jax.config, "jax_default_device", None)
    target_dev = default_dev if default_dev is not None else _accel_cuda._target_cuda_device()

    def _invoke():
        if target_dev is not None:
            with jax.default_device(target_dev):
                return fn()
        return fn()

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(_invoke).result()


def pallas_trimul_selftest_ok() -> bool:
    """Return True if the Pallas Triton TriMul prologue passes cached CUDA fwd+bwd selftest."""
    if resolve_interpret_mode(None):
        return False
    from bindcraft import _accel_cuda

    _accel_cuda._ensure_writable_triton_cache_dir()
    dev_key = _accel_cuda._active_cuda_device_key()
    triton_ver = _accel_cuda._pkg_version("triton") or "unknown"
    jax_ver = str(getattr(jax, "__version__", "unknown"))
    cache_key = (dev_key, triton_ver, jax_ver)
    if cache_key in _PALLAS_TRIMUL_SELFTEST_CACHE:
        return _PALLAS_TRIMUL_SELFTEST_CACHE[cache_key]
    try:
        ok, diag = _run_outside_trace(lambda: _run_pallas_trimul_selftest(interpret=False))
        if not ok:
            warnings.warn(
                f"Pallas Triton TriMul prologue self-test failed ({diag}); falling back to pure-JAX PG4.",
                RuntimeWarning,
            )
        _PALLAS_TRIMUL_SELFTEST_CACHE[cache_key] = ok
        return ok
    except Exception as exc:
        warnings.warn(
            f"Pallas Triton TriMul prologue unavailable ({exc!r}); falling back to pure-JAX PG4.",
            RuntimeWarning,
        )
        _PALLAS_TRIMUL_SELFTEST_CACHE[cache_key] = False
        return False


def clear_selftest_cache() -> None:
    """Clear the cached CUDA TriMul prologue selftest state (intended for tests)."""
    _PALLAS_TRIMUL_SELFTEST_CACHE.clear()
