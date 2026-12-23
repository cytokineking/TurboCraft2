# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
# Governed by the Ariax Bio Source-Available License 1.0 (see LICENSE).

"""Opt-in Pallas Mosaic TPU BF16 LayerNorm kernel for TurboCraft2.

Empirically measured on TPU v5e-1 (v5litepod-1, 16 GiB HBM, 128 MiB VMEM, jax 0.11.2):
  - ``pallas_layernorm_bf16`` (3D ``(B, N, C)`` Mosaic TPU kernel with FP32 stats,
    BF16 I/O, recomputed stats in backward, and DCE-clean ``custom_vjp``):
    1.16x-1.73x faster fwd and 1.49x-2.31x faster bwd_x than stock centered XLA
    LayerNorm on pair tensors ``(N, N, 128)`` (0.0 MiB temp).
  - Opt-in via ``BC2_TPU_LN_IMPL=pallas`` (excluded at padded ``N=256``).
"""
from __future__ import annotations

import contextlib
import functools
import os
import threading
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from bindcraft._pallas_tpu import (
    _cos_sim_np,
    _device_identity,
    _in_non_eval_trace,
    _is_tpu,
    _pkg_version,
    _top_level_eval_ctx,
)

# Minimum leading batch dim where Mosaic TPU 3D LayerNorm beats launch-bound XLA
# (MSA [1, N, 256] and single [1, N, 384] are launch-bound at ~0.13-0.14 ms on v5e-1).
MIN_PALLAS_LN_BATCH: int = 16
# Conservative VMEM ceiling fraction for LayerNorm tile buffers (double-buffered I/O + FP32 stats).
_LN_VMEM_BUDGET_FRAC: float = 0.75
MAX_PALLAS_LN_CHANNELS: int = 4096

# Optional test hook to force interpret=True or interpret=False explicitly.
_PALLAS_INTERPRET_OVERRIDE: bool | None = None

_LN_SELFTEST_LOCK = threading.Lock()
_LN_SELFTEST_CACHE: dict[tuple, bool] = {}

# Preserved indirection so unit tests can monkeypatch backend checks locally.
_is_tpu_backend = _is_tpu


def _has_pltpu() -> bool:
    try:
        from jax.experimental.pallas import tpu as pltpu  # noqa: F401
        return True
    except Exception:
        return False


def resolve_interpret_mode(interpret: bool | None = None) -> bool:
    """Resolve whether ``pl.pallas_call`` should run in CPU interpret mode.

    Fails closed (returns True / interpret mode) unless an explicit override is
    passed or JAX's active default backend is TPU with Mosaic TPU available.
    """
    if interpret is not None:
        return bool(interpret)
    if _PALLAS_INTERPRET_OVERRIDE is not None:
        return bool(_PALLAS_INTERPRET_OVERRIDE)
    return not (_is_tpu_backend() and _has_pltpu())


def _select_ln_tiles(n: int, c: int, *, vmem_mib_available: float = 128.0) -> tuple[int, int, int]:
    """Select (bi, bj, vmem_limit_mib) Mosaic TPU tile shape for (B, N, C) pair LayerNorm.

    Empirically tuned on TPU v5e-1 (128 MiB VMEM, C=128):
      - N <= 320 (e.g. 179, 258): (32, 64)
      - 320 < N <= 384 (e.g. 384): (16, 384)
      - 384 < N <= 512 (e.g. 457): (16, 512)
      - N > 512 (e.g. 617+): (16, 256)
    Scales down gracefully when VMEM < 64 MiB or C > 128.
    """
    if vmem_mib_available < 64.0:
        return (16, 128 if c == 128 else 64, 16)
    if c > 128:
        bj = 128 if n > 320 else 64
        bi = max(8, min(16, 2048 // max(1, (bj * c) // 128)))
        return (bi, bj, 32)
    if n <= 320:
        return (32, 64, 32)
    if n <= 384:
        return (16, 384, 64)
    if n <= 512:
        return (16, 512, 64)
    return (16, 256, 64)


def _tpu_vmem_mib() -> float:
    if not _is_tpu_backend():
        return 128.0
    try:
        from bindcraft import _accel_tpu
        ti = _accel_tpu.tpu_info()
        vmem_b = getattr(ti, "vmem_capacity_bytes", None)
        if vmem_b and int(vmem_b) > 0:
            return float(vmem_b) / (1024.0 ** 2)
    except Exception:
        pass
    return 64.0


def _is_last_axis_spec(spec, ndim: int, *, allow_empty: bool = False) -> bool:
    if spec is None:
        return allow_empty
    if isinstance(spec, int):
        vals = (spec,)
    else:
        try:
            vals = tuple(spec)
        except TypeError:
            return False
    if not vals:
        return allow_empty
    if len(vals) != 1:
        return False
    ax = int(vals[0])
    return ax == -1 or ax == ndim - 1


def _ln_stats(xv: jax.Array, fast_var: bool):
    """Compute FP32 LayerNorm moments and optional fast-variance clamp mask."""
    mean = jnp.mean(xv, axis=-1, keepdims=True)
    diff = xv - mean
    if fast_var:
        raw_var = jnp.mean(xv * xv, axis=-1, keepdims=True) - mean * mean
        var = jnp.maximum(raw_var, 0.0)
        dv_mask = (raw_var > 0.0).astype(jnp.float32)
    else:
        var = jnp.mean(diff * diff, axis=-1, keepdims=True)
        dv_mask = None
    return diff, var, dv_mask


def _pallas_ln_fwd_3d(
    x: jax.Array,
    scale: jax.Array | None,
    offset: jax.Array | None,
    *,
    eps: float,
    bi: int,
    bj: int,
    vmem_mib: int,
    interpret: bool,
    use_fast_variance: bool = False,
) -> jax.Array:
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    b, n, c = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    has_s = scale is not None
    has_o = offset is not None
    eps32 = float(eps)
    fast_var = bool(use_fast_variance)

    def fwd_k(*refs):
        idx = 0
        x_ref = refs[idx]
        idx += 1
        s_ref = refs[idx] if has_s else None
        idx += 1 if has_s else 0
        o_ref = refs[idx] if has_o else None
        idx += 1 if has_o else 0
        y_ref = refs[idx]

        diff, var, _ = _ln_stats(x_ref[...].astype(jnp.float32), fast_var)
        y = diff * jax.lax.rsqrt(var + eps32)
        if has_s and s_ref is not None:
            y = y * s_ref[...][None, :, :]
        if has_o and o_ref is not None:
            y = y + o_ref[...][None, :, :]
        y_ref[...] = y.astype(jnp.bfloat16)

    args: list[jax.Array] = [x]
    in_specs: list[pl.BlockSpec] = [pl.BlockSpec((bi, bj, c), lambda ii, jj: (ii, jj, 0))]
    if has_s:
        args.append(scale.astype(jnp.float32)[None, :])
        in_specs.append(pl.BlockSpec((1, c), lambda ii, jj: (0, 0)))
    if has_o:
        args.append(offset.astype(jnp.float32)[None, :])
        in_specs.append(pl.BlockSpec((1, c), lambda ii, jj: (0, 0)))

    return pl.pallas_call(
        fwd_k,
        out_shape=jax.ShapeDtypeStruct((b, n, c), jnp.bfloat16),
        grid=((b + bi - 1) // bi, (n + bj - 1) // bj),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((bi, bj, c), lambda ii, jj: (ii, jj, 0)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=vmem_mib * 1024 * 1024,
        ),
        interpret=interpret,
    )(*args)


def _pallas_ln_bwd_dx_3d(
    x: jax.Array,
    dy: jax.Array,
    scale: jax.Array | None,
    *,
    eps: float,
    bi: int,
    bj: int,
    vmem_mib: int,
    interpret: bool,
    use_fast_variance: bool = False,
) -> jax.Array:
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    b, n, c = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    has_s = scale is not None
    eps32 = float(eps)
    fast_var = bool(use_fast_variance)

    def bwd_k(*refs):
        idx = 0
        x_ref = refs[idx]
        dy_ref = refs[idx + 1]
        idx += 2
        s_ref = refs[idx] if has_s else None
        idx += 1 if has_s else 0
        dx_ref = refs[idx]

        xv = x_ref[...].astype(jnp.float32)
        dyv = dy_ref[...].astype(jnp.float32)
        diff, var, dv_mask = _ln_stats(xv, fast_var)
        rstd = jax.lax.rsqrt(var + eps32)
        xhat = diff * rstd
        g = dyv * s_ref[...][None, :, :] if (has_s and s_ref is not None) else dyv
        c1 = jnp.mean(g, axis=-1, keepdims=True)
        c2 = jnp.mean(g * xhat, axis=-1, keepdims=True)
        if dv_mask is not None:
            # Zero the dvar/dx term whenever max(raw_var, 0) clamps; keep dmean/dx (c1) intact.
            c2 = c2 * dv_mask
        dx_ref[...] = ((g - c1 - xhat * c2) * rstd).astype(jnp.bfloat16)

    args: list[jax.Array] = [x, dy]
    in_specs: list[pl.BlockSpec] = [
        pl.BlockSpec((bi, bj, c), lambda ii, jj: (ii, jj, 0)),
        pl.BlockSpec((bi, bj, c), lambda ii, jj: (ii, jj, 0)),
    ]
    if has_s:
        args.append(scale.astype(jnp.float32)[None, :])
        in_specs.append(pl.BlockSpec((1, c), lambda ii, jj: (0, 0)))

    return pl.pallas_call(
        bwd_k,
        out_shape=jax.ShapeDtypeStruct((b, n, c), jnp.bfloat16),
        grid=((b + bi - 1) // bi, (n + bj - 1) // bj),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((bi, bj, c), lambda ii, jj: (ii, jj, 0)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=vmem_mib * 1024 * 1024,
        ),
        interpret=interpret,
    )(*args)


def pallas_layernorm_bf16(
    x: jax.Array,
    scale: jax.Array | None,
    offset: jax.Array | None,
    *,
    eps: float = 1e-5,
    interpret: bool | None = None,
    use_fast_variance: bool = False,
) -> jax.Array:
    """Single-pass Mosaic TPU BF16 LayerNorm (3D ``(B, N, C)``, FP32 stats).

    Defaults to centered variance (``use_fast_variance=False``); pass
    ``use_fast_variance=True`` to match Haiku's ``E[x^2] - E[x]^2`` formula.
    Recomputes mean/rstd in VMEM during backward (zero saved stat buffers in HBM)
    and computes ``dscale``/``doffset`` outside the ``dx`` Pallas call so JAX/XLA
    dead-code-eliminates parameter gradients completely when weights are frozen.
    """
    use_interp = resolve_interpret_mode(interpret)
    n, c = int(x.shape[1]), int(x.shape[2])
    bi, bj, vmem_mib = _select_ln_tiles(n, c, vmem_mib_available=_tpu_vmem_mib())
    if use_interp:
        bi = min(bi, max(1, int(x.shape[0])))
        bj = min(bj, max(1, n))
    has_s = scale is not None
    has_o = offset is not None
    fast_var = bool(use_fast_variance)

    @functools.partial(jax.custom_vjp, nondiff_argnums=())
    def _op(inp, sc, of):
        return _pallas_ln_fwd_3d(
            inp,
            sc if has_s else None,
            of if has_o else None,
            eps=eps,
            bi=bi,
            bj=bj,
            vmem_mib=vmem_mib,
            interpret=use_interp,
            use_fast_variance=fast_var,
        )

    def _fwd(inp, sc, of):
        return _op(inp, sc, of), (inp, sc, of)

    def _bwd(res, dy):
        inp, sc, of = res
        dy_bf16 = dy.astype(jnp.bfloat16)
        dx = _pallas_ln_bwd_dx_3d(
            inp,
            dy_bf16,
            sc if has_s else None,
            eps=eps,
            bi=bi,
            bj=bj,
            vmem_mib=vmem_mib,
            interpret=use_interp,
            use_fast_variance=fast_var,
        )
        # Separate param grads so JAX/XLA DCE drops them when weights are frozen.
        if has_s or has_o:
            xf = inp.astype(jnp.float32)
            dyf = dy_bf16.astype(jnp.float32)
            if has_s:
                diff, var, _ = _ln_stats(xf, fast_var)
                rstd = jax.lax.rsqrt(var + float(eps))
                dscale = jnp.sum(dyf * diff * rstd, axis=(0, 1)).astype(sc.dtype)
            else:
                dscale = jnp.zeros_like(sc)
            doffset = jnp.sum(dyf, axis=(0, 1)).astype(of.dtype) if has_o else jnp.zeros_like(of)
        else:
            dscale = jnp.zeros_like(sc)
            doffset = jnp.zeros_like(of)
        return dx, dscale, doffset

    _op.defvjp(_fwd, _bwd)
    sc_arg = scale if has_s else jnp.zeros((), dtype=jnp.float32)
    of_arg = offset if has_o else jnp.zeros((), dtype=jnp.float32)
    return _op(x, sc_arg, of_arg)


def _est_ln_tile_vmem_bytes(bi: int, bj: int, c: int) -> int:
    # Conservative bwd estimate: double-buffered BF16 (x, dy, dx) + FP32 working (xv, dyv).
    return int(bi) * int(bj) * int(c) * (2 * 2 * 3 + 4 * 2)


def _ln_device_cache_key(use_fast_variance: bool = False) -> tuple:
    return (
        bool(use_fast_variance),
        _device_identity(),
        str(getattr(jax, "__version__", "unknown")),
        _pkg_version("libtpu"),
    )


def _qualify_ln_mode(fast_var: bool, *, interpret: bool = False) -> bool:
    """Run forward + VJP parity checks for one LN variance mode across tile families."""
    def _ref(z, sc, of):
        diff, var, _ = _ln_stats(z.astype(jnp.float32), fast_var)
        return (diff * jax.lax.rsqrt(var + 1e-5) * sc + of).astype(jnp.bfloat16)

    def _run_vjp(fn, z, sc, of, ct):
        y, vjp = jax.vjp(fn, z, sc, of)
        return (y,) + vjp(ct)

    def _pallas_fn(zz, ss, oo):
        return pallas_layernorm_bf16(
            zz, ss, oo, eps=1e-5, interpret=interpret, use_fast_variance=fast_var
        )

    run_pl = jax.jit(lambda z, sc, of, ct: _run_vjp(_pallas_fn, z, sc, of, ct))
    run_rf = jax.jit(lambda z, sc, of, ct: _run_vjp(_ref, z, sc, of, ct))

    shapes = (
        (16, 32, 128),   # c==128, n<=320
        (16, 384, 128),  # c==128, 320<n<=384
        (16, 64, 384),   # c>128
    )
    for idx, (b, n, c) in enumerate(shapes):
        k1, k2 = jax.random.split(jax.random.PRNGKey(101 + idx), 2)
        x = jax.random.normal(k1, (b, n, c), jnp.float32).astype(jnp.bfloat16)
        s = jnp.ones((c,), jnp.float32) * 1.1
        o = jnp.zeros((c,), jnp.float32) - 0.1
        cot = jax.random.normal(k2, (b, n, c), jnp.float32).astype(jnp.bfloat16)
        y_pl, dx_pl, ds_pl, do_pl = run_pl(x, s, o, cot)
        y_rf, dx_rf, ds_rf, do_rf = run_rf(x, s, o, cot)
        y_pl_np = np.asarray(y_pl.astype(jnp.float32))
        y_rf_np = np.asarray(y_rf.astype(jnp.float32))
        if not (
            bool(np.all(np.isfinite(y_pl_np)))
            and float(np.max(np.abs(y_pl_np - y_rf_np))) <= 5e-2
            and _cos_sim_np(dx_pl.astype(jnp.float32), dx_rf.astype(jnp.float32)) > 0.999
            and _cos_sim_np(ds_pl.astype(jnp.float32), ds_rf.astype(jnp.float32)) > 0.999
            and _cos_sim_np(do_pl.astype(jnp.float32), do_rf.astype(jnp.float32)) > 0.999
        ):
            return False

    if fast_var:
        # Negative-raw-variance clamp case (counterexample + /16 variant).
        for scale_fac in (1.0, 1.0 / 16.0):
            row = np.full((16, 64, 384), 210.0 * scale_fac, dtype=np.float32)
            row[:, :, 0] = 209.0 * scale_fac
            x_c = jnp.asarray(row, dtype=jnp.bfloat16)
            s_c = jnp.ones((384,), jnp.float32)
            o_c = jnp.zeros((384,), jnp.float32)
            cot_np = np.zeros((16, 64, 384), dtype=np.float32)
            cot_np[:, :, 0] = 1.0
            cot_c = jnp.asarray(cot_np, dtype=jnp.bfloat16)
            y_pl, dx_pl, _, _ = run_pl(x_c, s_c, o_c, cot_c)
            y_rf, dx_rf, _, _ = run_rf(x_c, s_c, o_c, cot_c)
            y_pl_np = np.asarray(y_pl.astype(jnp.float32))
            y_rf_np = np.asarray(y_rf.astype(jnp.float32))
            dx_pl_np = np.asarray(dx_pl.astype(jnp.float32))
            dx_rf_np = np.asarray(dx_rf.astype(jnp.float32))
            if not (
                bool(np.all(np.isfinite(y_pl_np)))
                and bool(np.all(np.isfinite(dx_pl_np)))
                and np.allclose(y_pl_np, y_rf_np, rtol=2e-2, atol=2e-2)
                and np.allclose(dx_pl_np, dx_rf_np, rtol=2e-2, atol=2e-2)
            ):
                return False
    return True


def tpu_layernorm_selftest_ok(use_fast_variance: bool | None = None) -> bool:
    """Cached runtime parity self-test for Mosaic TPU BF16 LayerNorm.

    When ``use_fast_variance`` is ``None``, qualifies BOTH centered (``False``)
    and fast-variance (``True``, including negative-raw-variance clamp) modes.
    """
    if not _is_tpu_backend() or not _has_pltpu():
        return False
    modes = (False, True) if use_fast_variance is None else (bool(use_fast_variance),)
    with _LN_SELFTEST_LOCK:
        for fast_var in modes:
            key = _ln_device_cache_key(fast_var)
            if key in _LN_SELFTEST_CACHE:
                if not _LN_SELFTEST_CACHE[key]:
                    return False
                continue
            try:
                ctx = _top_level_eval_ctx() if _in_non_eval_trace() else contextlib.nullcontext()
                with ctx:
                    ok = _qualify_ln_mode(fast_var, interpret=False)
                _LN_SELFTEST_CACHE[key] = ok
                if not ok:
                    return False
            except Exception as exc:
                warnings.warn(
                    f"Pallas TPU LayerNorm self-test failed (fast_variance={fast_var}): {exc}",
                    RuntimeWarning,
                )
                _LN_SELFTEST_CACHE[key] = False
                return False
        return True


def resolve_ln_use_fast_variance(ln_module) -> bool:
    """Resolve whether Pallas LayerNorm should use fast variance (E[x^2] - E[x]^2)."""
    from bindcraft import _accel_tpu

    policy = _accel_tpu.active_tpu_runtime_policy()
    if policy is not None:
        mode = _accel_tpu._normalize_ln_fast_variance(policy.ln_fast_variance)
    else:
        mode = _accel_tpu._normalize_ln_fast_variance(os.environ.get("BC2_TPU_LN_FAST_VARIANCE", "centered"))
    if mode == "fast":
        return True
    if mode == "centered":
        return False
    return bool(getattr(ln_module, "use_fast_variance", False))


def tpu_layernorm_eligible(ln_module, x: jax.Array) -> bool:
    """Return True if ``ln_module(x)`` is eligible for Mosaic TPU BF16 LayerNorm."""
    if x.dtype != jnp.bfloat16 or x.ndim != 3:
        return False
    b, n, c = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    if b < MIN_PALLAS_LN_BATCH or n < 1 or c <= 0 or (c % 128) != 0 or c > MAX_PALLAS_LN_CHANNELS:
        return False
    # At padded N=256, Pallas LN regresses end-to-end vs stock XLA LN across chips.
    if n == 256:
        return False
    vmem_avail = _tpu_vmem_mib()
    bi, bj, vmem_mib = _select_ln_tiles(n, c, vmem_mib_available=vmem_avail)
    est_bytes = _est_ln_tile_vmem_bytes(bi, bj, c)
    max_bytes = int(min(float(vmem_mib), vmem_avail * _LN_VMEM_BUDGET_FRAC) * 1024 * 1024)
    if est_bytes > max_bytes:
        return False
    if not _is_last_axis_spec(getattr(ln_module, "axis", None), x.ndim):
        return False
    return _is_last_axis_spec(getattr(ln_module, "param_axis", None), x.ndim, allow_empty=True)


def tpu_layernorm_forward(ln_module, x: jax.Array):
    """Haiku-compatible Mosaic TPU BF16 LayerNorm forward (returns None if ineligible)."""
    if not tpu_layernorm_eligible(ln_module, x):
        return None
    if not _has_pltpu():
        return None
    use_fast_variance = resolve_ln_use_fast_variance(ln_module)
    if _is_tpu_backend() and not tpu_layernorm_selftest_ok(use_fast_variance=use_fast_variance):
        return None

    import haiku as hk

    c = int(x.shape[-1])
    scale = (
        hk.get_parameter("scale", (c,), jnp.float32, init=ln_module.scale_init)
        if bool(getattr(ln_module, "_temp_create_scale", False))
        else None
    )
    offset = (
        hk.get_parameter("offset", (c,), jnp.float32, init=ln_module.offset_init)
        if bool(getattr(ln_module, "_temp_create_offset", False))
        else None
    )
    eps = float(getattr(ln_module, "eps", 1e-5))
    return pallas_layernorm_bf16(x, scale, offset, eps=eps, use_fast_variance=use_fast_variance)
