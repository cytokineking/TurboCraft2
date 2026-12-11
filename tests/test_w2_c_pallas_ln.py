# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
# Governed by the Ariax Bio Source-Available License 1.0 (see LICENSE).
"""Unit tests for Wave 2 lane W2-C: Fused single-pass Pallas Triton BF16 LayerNorm.

Covers:
  1. Eligibility checks and env escape hatches (BC2_CUDA_FUSED_LN, BC2_CUDA_LN_IMPL,
     BC2_FAST_KERNELS, power-of-2 widths 64/128/256/512 vs fallback for 384/non-bf16/1D/multi-axis).
  2. Exact Haiku parameter tree compatibility ('scale', 'offset', shape (C,), dtype=float32,
     all 4 create_scale/create_offset combinations, checkpoint cross-loading).
  3. Forward and value_and_grad parity w.r.t. BOTH x AND (scale, offset) across C in
     (64, 128, 256, 512), divisible & odd/indivisible M, 2D/3D/4D ranks, and bf16 params.
  4. Numerical stability on constant and near-constant high-magnitude rows (1e4 + 1e-3 * rand).
  5. Full compatibility with jax.jit, jax.lax.scan, layer_stack.layer_stack, jax.checkpoint
     (hk.remat), and jax.vmap (batched/unbatched params, non-zero in_axes, nested vmap, grad).
  6. Output-only primal kernel (no mean/rstd outputs during inference/val) and exact HLO/jaxpr
     Dead-Code Elimination (DCE) of dscale and doffset when differentiating only x (argnums=0).
  7. Direct Pallas Triton MLIR lowering verification (zero constvars, valid Triton IR across
     all widths, odd/prime M=617, all flag combos, fwd-only, fwd+bwd, and vmap).
"""
from __future__ import annotations

import re

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src import sharding_impls
from jax._src.interpreters import mlir
from jax._src.interpreters import partial_eval as pe
from jax._src.pallas import pallas_call as pallas_call_lib
from jax._src.pallas.triton import lowering as triton_lowering

from bindcraft import _accel_cuda, _apple, _pallas_cuda
from bindcraft.af import accel
from bindcraft.af.alphafold.model import common_modules, layer_stack, modules


def _cos_sim(a, b) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    if denom == 0.0:
        return 1.0 if np.allclose(af, bf) else 0.0
    return float(np.dot(af, bf) / denom)


def _walk_pallas_eqns(jaxpr):
    for eqn in jaxpr.eqns:
        if eqn.primitive is pallas_call_lib.pallas_call_p:
            yield eqn
        for val in eqn.params.values():
            if hasattr(val, "jaxpr"):
                yield from _walk_pallas_eqns(val.jaxpr)
            elif hasattr(val, "eqns"):
                yield from _walk_pallas_eqns(val)


def _enable_mock_cuda(monkeypatch, *, impl: str = "pallas"):
    monkeypatch.setattr(_apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(_accel_cuda, "is_cuda_backend", lambda: True)
    monkeypatch.delenv("BC2_FAST_KERNELS", raising=False)
    monkeypatch.delenv("BC2_CUDA_FUSED_LN", raising=False)
    monkeypatch.setenv("BC2_CUDA_LN_IMPL", impl)


def _stock_ln_ref(x, scale, offset, eps: float = 1e-5):
    xf = x.astype(jnp.float32)
    mean = jnp.mean(xf, axis=-1, keepdims=True)
    var = jnp.var(xf, axis=-1, keepdims=True)
    y = (xf - mean) * jax.lax.rsqrt(var + np.float32(eps))
    bcast = (1,) * (x.ndim - 1) + (int(x.shape[-1]),)
    if scale is not None:
        y = y * scale.astype(jnp.float32).reshape(bcast)
    if offset is not None:
        y = y + offset.astype(jnp.float32).reshape(bcast)
    return y.astype(jnp.bfloat16)


def test_eligibility_and_escape_hatches(monkeypatch):
    """Verify env flags, backend gating, width whitelist, rank/dtype/axis checks, and summary."""
    _enable_mock_cuda(monkeypatch, impl="pallas")

    def _run_direct(x, *, axis=(-1,), param_axis=None, create_scale=True, create_offset=True):
        out_seen = []

        def _fn(inp):
            mod = common_modules.LayerNorm(
                axis=axis,
                create_scale=create_scale,
                create_offset=create_offset,
                param_axis=param_axis,
                name="ln",
            )
            res = _accel_cuda.cuda_layernorm_forward(mod, inp)
            out_seen.append(res is not None)
            return mod(inp) if res is None else res

        t = hk.without_apply_rng(hk.transform(_fn))
        params = t.init(jax.random.PRNGKey(0), x)
        out_seen.clear()
        _ = t.apply(params, x)
        return out_seen[0]

    # Power-of-2 widths 64, 128, 256, 512 are eligible
    for c in (64, 128, 256, 512):
        assert _run_direct(jnp.ones((4, c), jnp.bfloat16)) is True

    # Non-power-of-2 widths (including 384!) cleanly return None
    for c in (32, 96, 384, 768):
        assert _run_direct(jnp.ones((4, c), jnp.bfloat16)) is False

    # Dtype / rank / empty leading dim guards
    assert _run_direct(jnp.ones((4, 128), jnp.float32)) is False
    assert _run_direct(jnp.ones((4, 128), jnp.float16)) is False
    assert _run_direct(jnp.ones((128,), jnp.bfloat16)) is False
    assert _run_direct(jnp.ones((0, 128), jnp.bfloat16)) is False

    # Last-axis only (accepts -1, [-1], explicit positive ndim-1; rejects non-last or multi-axis)
    assert _run_direct(jnp.ones((2, 4, 128), jnp.bfloat16), axis=-1) is True
    assert _run_direct(jnp.ones((2, 4, 128), jnp.bfloat16), axis=[-1]) is True
    assert _run_direct(jnp.ones((2, 4, 128), jnp.bfloat16), axis=2, param_axis=2) is True
    assert _run_direct(jnp.ones((2, 4, 128), jnp.bfloat16), axis=1, param_axis=1) is False
    assert _run_direct(jnp.ones((2, 4, 128), jnp.bfloat16), axis=(-2, -1), param_axis=-1) is False
    assert _run_direct(jnp.ones((2, 4, 128), jnp.bfloat16), axis=-1, param_axis=1) is False

    # Escape hatches: BC2_CUDA_FUSED_LN=0 / false
    for off_val in ("0", "false", "FALSE", "off"):
        monkeypatch.setenv("BC2_CUDA_FUSED_LN", off_val)
        assert _run_direct(jnp.ones((4, 128), jnp.bfloat16)) is False
        assert _accel_cuda.active_cuda_layernorm_mode(True) == "stock"
    monkeypatch.delenv("BC2_CUDA_FUSED_LN", raising=False)

    # BC2_CUDA_LN_IMPL values & runtime summary
    monkeypatch.setenv("BC2_CUDA_LN_IMPL", "pallas")
    assert _accel_cuda.active_cuda_layernorm_mode(True) == "pallas"
    assert _run_direct(jnp.ones((4, 128), jnp.bfloat16)) is True

    monkeypatch.setenv("BC2_CUDA_LN_IMPL", "jax_fast")
    assert _accel_cuda.active_cuda_layernorm_mode(True) == "stock"
    assert _run_direct(jnp.ones((4, 128), jnp.bfloat16)) is False

    monkeypatch.setenv("BC2_CUDA_LN_IMPL", "stock")
    assert _accel_cuda.active_cuda_layernorm_mode(True) == "stock"
    assert _run_direct(jnp.ones((4, 128), jnp.bfloat16)) is False

    monkeypatch.setenv("BC2_CUDA_LN_IMPL", "pallas")
    assert _accel_cuda.active_cuda_layernorm_mode(False) == "stock"
    monkeypatch.setattr(_accel_cuda, "cueq_tri_attn_available", lambda: False)
    summary = _accel_cuda.cuda_runtime_summary(fast_kernels=True)
    assert summary["fused_layernorm"] == "pallas"

    # Non-CUDA backend returns None unless interpret=True is explicitly requested
    monkeypatch.setattr(_accel_cuda, "is_cuda_backend", lambda: False)
    assert _run_direct(jnp.ones((4, 128), jnp.bfloat16)) is False
    assert _accel_cuda.active_cuda_layernorm_mode(True) == "stock"

    # fast_kernels_context(False) disables dispatch via accel.fast_layernorm_forward
    _enable_mock_cuda(monkeypatch, impl="pallas")
    dispatched = []
    orig_cuda_ln = _accel_cuda.cuda_layernorm_forward

    def _spy(mod, inp, **kw):
        out = orig_cuda_ln(mod, inp, **kw)
        dispatched.append(out is not None)
        return out

    monkeypatch.setattr(_accel_cuda, "cuda_layernorm_forward", _spy)
    t = hk.without_apply_rng(
        hk.transform(lambda a: common_modules.LayerNorm([-1], True, True, name="ln")(a))
    )
    x = jnp.ones((4, 128), jnp.bfloat16)
    with accel.fast_kernels_context(False):
        p = t.init(jax.random.PRNGKey(0), x)
        _ = t.apply(p, x)
    assert dispatched == []
    with accel.fast_kernels_context(True):
        _ = t.apply(p, x)
    assert dispatched == [True]


@pytest.mark.parametrize("width", [64, 128, 256, 512])
@pytest.mark.parametrize("create_scale", [True, False])
@pytest.mark.parametrize("create_offset", [True, False])
def test_haiku_param_tree_and_create_flags(monkeypatch, width, create_scale, create_offset):
    """Haiku param keys, shapes, float32 dtypes, and init values match stock LayerNorm bit-for-bit."""
    _enable_mock_cuda(monkeypatch, impl="pallas")

    def _fn(inp):
        return common_modules.LayerNorm(
            axis=[-1],
            create_scale=create_scale,
            create_offset=create_offset,
            name="test_ln",
        )(inp)

    t = hk.without_apply_rng(hk.transform(_fn))
    x = jnp.ones((5, width), jnp.bfloat16)

    with accel.fast_kernels_context(False):
        params_stock = t.init(jax.random.PRNGKey(0), x)
    with accel.fast_kernels_context(True):
        params_fused = t.init(jax.random.PRNGKey(0), x)

    assert jax.tree_util.tree_structure(params_fused) == jax.tree_util.tree_structure(params_stock)
    expected_keys = set()
    if create_scale:
        expected_keys.add("scale")
    if create_offset:
        expected_keys.add("offset")
    if expected_keys:
        assert set(params_fused.keys()) == {"test_ln"}
        assert set(params_fused["test_ln"].keys()) == expected_keys
        for k in expected_keys:
            pf = params_fused["test_ln"][k]
            ps = params_stock["test_ln"][k]
            assert pf.shape == (width,)
            assert pf.dtype == jnp.float32
            assert ps.dtype == jnp.float32
            np.testing.assert_array_equal(np.asarray(pf), np.asarray(ps))
    else:
        assert params_fused == {}


@pytest.mark.parametrize("shape", [(32, 64), (17, 128), (3, 7, 256), (2, 3, 5, 512), (1, 128)])
@pytest.mark.parametrize("create_scale,create_offset", [(True, True), (True, False), (False, True), (False, False)])
def test_fwd_and_bwd_parity_widths_and_flags(monkeypatch, shape, create_scale, create_offset):
    """Forward and value_and_grad w.r.t. BOTH x and (scale, offset) match stock FP32 reference."""
    _enable_mock_cuda(monkeypatch, impl="pallas")
    dispatched = []
    orig_cuda_ln = _accel_cuda.cuda_layernorm_forward

    def _spy(mod, inp, **kw):
        out = orig_cuda_ln(mod, inp, **kw)
        assert out is not None
        dispatched.append(True)
        return out

    monkeypatch.setattr(_accel_cuda, "cuda_layernorm_forward", _spy)

    c = shape[-1]
    rng = np.random.default_rng(1000 + c + len(shape) * 13 + int(create_scale) * 2 + int(create_offset))
    x_j = jnp.asarray(rng.standard_normal(shape) * 1.5 + 0.3, dtype=jnp.bfloat16)
    cot_j = jnp.asarray(rng.standard_normal(shape) * 0.5, dtype=jnp.float32)

    def _fn(inp):
        return common_modules.LayerNorm(
            axis=[-1],
            create_scale=create_scale,
            create_offset=create_offset,
            eps=1e-5,
            name="ln",
        )(inp)

    t = hk.without_apply_rng(hk.transform(_fn))
    with accel.fast_kernels_context(False):
        params = t.init(jax.random.PRNGKey(0), x_j)

    # Populate non-trivial scale and offset weights (matching real AF2 checkpoints)
    if create_scale:
        params["ln"]["scale"] = jnp.asarray(rng.standard_normal((c,)) * 0.7 + 1.0, dtype=jnp.float32)
    if create_offset:
        params["ln"]["offset"] = jnp.asarray(rng.standard_normal((c,)) * 0.4, dtype=jnp.float32)

    def _loss_stock(inp, p):
        with accel.fast_kernels_context(False):
            y = t.apply(p, inp)
        return jnp.sum(y.astype(jnp.float32) * cot_j), y

    def _loss_fused(inp, p):
        with accel.fast_kernels_context(True):
            y = t.apply(p, inp)
        return jnp.sum(y.astype(jnp.float32) * cot_j), y

    (v_ref, y_ref), (gx_ref, gp_ref) = jax.jit(
        jax.value_and_grad(_loss_stock, argnums=(0, 1), has_aux=True)
    )(x_j, params)
    (v_fast, y_fast), (gx_fast, gp_fast) = jax.jit(
        jax.value_and_grad(_loss_fused, argnums=(0, 1), has_aux=True)
    )(x_j, params)

    assert dispatched, "cuda_layernorm_forward was not dispatched!"
    assert y_fast.shape == shape and y_fast.dtype == jnp.bfloat16
    assert gx_fast.shape == shape and gx_fast.dtype == jnp.bfloat16
    assert bool(jnp.all(jnp.isfinite(y_fast)))
    assert bool(jnp.all(jnp.isfinite(gx_fast)))

    y_diff = float(np.max(np.abs(np.asarray(y_fast, np.float32) - np.asarray(y_ref, np.float32))))
    gx_diff = float(np.max(np.abs(np.asarray(gx_fast, np.float32) - np.asarray(gx_ref, np.float32))))
    assert y_diff <= 2e-2, f"fwd max_abs={y_diff:.4e} for shape={shape}"
    assert _cos_sim(y_fast, y_ref) > 0.9999
    assert gx_diff <= 5e-2, f"dx max_abs={gx_diff:.4e} for shape={shape}"
    assert _cos_sim(gx_fast, gx_ref) > 0.9999
    assert abs(float(v_fast) - float(v_ref)) <= max(2e-2, 1e-3 * abs(float(v_ref)))

    if create_scale:
        gs_fast = gp_fast["ln"]["scale"]
        gs_ref = gp_ref["ln"]["scale"]
        assert gs_fast.dtype == jnp.float32
        assert _cos_sim(gs_fast, gs_ref) > 0.99999
        assert float(np.max(np.abs(np.asarray(gs_fast) - np.asarray(gs_ref)))) <= 2e-4
    if create_offset:
        go_fast = gp_fast["ln"]["offset"]
        go_ref = gp_ref["ln"]["offset"]
        assert go_fast.dtype == jnp.float32
        assert _cos_sim(go_fast, go_ref) > 0.99999
        assert float(np.max(np.abs(np.asarray(go_fast) - np.asarray(go_ref)))) <= 2e-4


def test_bf16_checkpoint_params(monkeypatch):
    """Pallas LayerNorm handles bf16 checkpoint scale/offset params without pointer-type error."""
    _enable_mock_cuda(monkeypatch, impl="pallas")
    rng = np.random.default_rng(77)
    x_j = jnp.asarray(rng.standard_normal((16, 128)), dtype=jnp.bfloat16)
    cot_j = jnp.asarray(rng.standard_normal((16, 128)) * 0.4, dtype=jnp.float32)

    t = hk.without_apply_rng(hk.transform(lambda inp: modules._layer_norm(axis=-1, name="ln")(inp)))
    with accel.fast_kernels_context(False):
        params = t.init(jax.random.PRNGKey(0), x_j)
    params["ln"]["scale"] = jnp.asarray(rng.standard_normal((128,)) * 0.5 + 1.0, dtype=jnp.float32)
    params["ln"]["offset"] = jnp.asarray(rng.standard_normal((128,)) * 0.3, dtype=jnp.float32)

    def _loss(inp, p, fk: bool):
        with accel.fast_kernels_context(fk):
            y = t.apply(p, inp)
        return jnp.sum(y.astype(jnp.float32) * cot_j), y

    (_, y_ref), (gx_ref, gp_ref) = jax.jit(
        jax.value_and_grad(lambda a, p: _loss(a, p, False), argnums=(0, 1), has_aux=True)
    )(x_j, params)

    params_bf16 = {
        "ln": {
            "scale": params["ln"]["scale"].astype(jnp.bfloat16),
            "offset": params["ln"]["offset"].astype(jnp.bfloat16),
        }
    }
    (_, y_bf), (gx_bf, gp_bf) = jax.jit(
        jax.value_and_grad(lambda a, p: _loss(a, p, True), argnums=(0, 1), has_aux=True)
    )(x_j, params_bf16)
    assert gp_bf["ln"]["scale"].dtype == jnp.bfloat16
    assert gp_bf["ln"]["offset"].dtype == jnp.bfloat16
    assert _cos_sim(y_bf, y_ref) > 0.999
    assert _cos_sim(gx_bf, gx_ref) > 0.999
    assert _cos_sim(gp_bf["ln"]["scale"], gp_ref["ln"]["scale"]) > 0.999
    assert _cos_sim(gp_bf["ln"]["offset"], gp_ref["ln"]["offset"]) > 0.999


@pytest.mark.parametrize("width", [64, 128, 256])
def test_constant_and_near_constant_rows(monkeypatch, width):
    """Exact centered variance handles constant & near-constant high-magnitude rows (1e4 + 1e-3*rand)."""
    _enable_mock_cuda(monkeypatch, impl="pallas")
    rng = np.random.default_rng(314 + width)

    rows = [
        np.full((4, width), 1e4, dtype=np.float32) + 1e-3 * rng.standard_normal((4, width)).astype(np.float32),
        np.full((4, width), 1e4, dtype=np.float32) + 64.0 * rng.standard_normal((4, width)).astype(np.float32),
        np.full((4, width), 1e2, dtype=np.float32) + 0.5 * rng.standard_normal((4, width)).astype(np.float32),
        np.zeros((3, width), dtype=np.float32),
        np.full((2, width), -1e4, dtype=np.float32),
    ]
    x_np = np.concatenate(rows, axis=0)  # M=17 (also exercises masked tail!)
    x_j = jnp.asarray(x_np, dtype=jnp.bfloat16)
    scale_j = jnp.asarray(rng.standard_normal((width,)) * 0.5 + 1.0, dtype=jnp.float32)
    offset_j = jnp.asarray(rng.standard_normal((width,)) * 0.3, dtype=jnp.float32)
    cot_j = jnp.asarray(rng.standard_normal(x_j.shape) * 0.2, dtype=jnp.float32)

    def _loss_pallas(a, s, o):
        y = _pallas_cuda.pallas_layernorm_bf16(a, s, o, eps=1e-5, interpret=True)
        return jnp.sum(y.astype(jnp.float32) * cot_j), y

    def _loss_ref(a, s, o):
        y = _stock_ln_ref(a, s, o, eps=1e-5)
        return jnp.sum(y.astype(jnp.float32) * cot_j), y

    (_, yp), (gxp, gsp, gop) = jax.jit(
        jax.value_and_grad(_loss_pallas, argnums=(0, 1, 2), has_aux=True)
    )(x_j, scale_j, offset_j)
    (_, yr), (gxr, gsr, gor) = jax.jit(
        jax.value_and_grad(_loss_ref, argnums=(0, 1, 2), has_aux=True)
    )(x_j, scale_j, offset_j)

    assert bool(jnp.all(jnp.isfinite(yp)))
    assert bool(jnp.all(jnp.isfinite(gxp)))
    assert bool(jnp.all(jnp.isfinite(gsp)))
    assert bool(jnp.all(jnp.isfinite(gop)))

    # Constant rows (all-zero and all -1e4) must normalize to exact offset
    np.testing.assert_allclose(
        np.asarray(yp[-5:], np.float32),
        np.broadcast_to(np.asarray(offset_j.astype(jnp.bfloat16), np.float32), (5, width)),
        atol=1e-2,
    )
    assert float(np.max(np.abs(np.asarray(yp, np.float32) - np.asarray(yr, np.float32)))) <= 2e-2
    assert _cos_sim(yp, yr) > 0.9999
    assert _cos_sim(gxp, gxr) > 0.9999
    assert _cos_sim(gsp, gsr) > 0.9999
    assert _cos_sim(gop, gor) > 0.99999


def test_jit_scan_layer_stack_remat_and_vmap(monkeypatch):
    """Verify full compatibility under jax.jit, jax.lax.scan, layer_stack + hk.remat, and jax.vmap."""
    _enable_mock_cuda(monkeypatch, impl="pallas")
    rng = np.random.default_rng(2026)

    # 1. layer_stack.layer_stack + hk.remat (exact AF2 Evoformer pattern)
    num_layers = 4
    c = 128
    x_stack = jnp.asarray(rng.standard_normal((5, 7, c)) * 0.5, dtype=jnp.bfloat16)  # M=35 (odd)
    cot_stack = jnp.asarray(rng.standard_normal(x_stack.shape) * 0.3, dtype=jnp.float32)

    def _build_stacked():
        def _block(act):
            h = common_modules.LayerNorm(axis=[-1], create_scale=True, create_offset=True, name="ln1")(act)
            h = common_modules.Linear(c, initializer="linear", name="proj")(h)
            h = common_modules.LayerNorm(axis=[-1], create_scale=True, create_offset=True, name="ln2")(h)
            return act + h * jnp.bfloat16(0.1)

        def _fwd(act):
            remat_block = hk.remat(_block)
            return layer_stack.layer_stack(num_layers, name="evo_stack")(remat_block)(act)

        return hk.without_apply_rng(hk.transform(_fwd))

    t_stack = _build_stacked()
    with accel.fast_kernels_context(False):
        params_stock = t_stack.init(jax.random.PRNGKey(1), x_stack)
    with accel.fast_kernels_context(True):
        params_fused = t_stack.init(jax.random.PRNGKey(1), x_stack)

    assert jax.tree_util.tree_structure(params_fused) == jax.tree_util.tree_structure(params_stock)
    for pf, ps in zip(jax.tree_util.tree_leaves(params_fused), jax.tree_util.tree_leaves(params_stock)):
        assert pf.shape == ps.shape and pf.dtype == ps.dtype
        np.testing.assert_array_equal(np.asarray(pf), np.asarray(ps))

    def _stack_loss(inp, p, fk: bool):
        with accel.fast_kernels_context(fk):
            y = t_stack.apply(p, inp)
        return jnp.sum(y.astype(jnp.float32) * cot_stack), y

    (_, y_ref), (gx_ref, gp_ref) = jax.jit(
        jax.value_and_grad(lambda a, p: _stack_loss(a, p, False), argnums=(0, 1), has_aux=True)
    )(x_stack, params_stock)
    (_, y_fast), (gx_fast, gp_fast) = jax.jit(
        jax.value_and_grad(lambda a, p: _stack_loss(a, p, True), argnums=(0, 1), has_aux=True)
    )(x_stack, params_stock)

    assert _cos_sim(y_fast, y_ref) > 0.9999
    assert _cos_sim(gx_fast, gx_ref) > 0.9999
    for lf, lr in zip(jax.tree_util.tree_leaves(gp_fast), jax.tree_util.tree_leaves(gp_ref)):
        assert bool(jnp.all(jnp.isfinite(lf)))
        assert _cos_sim(lf, lr) > 0.9995

    # 2. Direct jax.lax.scan + jax.checkpoint
    scales = jnp.asarray(rng.standard_normal((3, 64)) * 0.4 + 1.0, dtype=jnp.float32)
    offsets = jnp.asarray(rng.standard_normal((3, 64)) * 0.2, dtype=jnp.float32)
    x_scan = jnp.asarray(rng.standard_normal((16, 64)), dtype=jnp.bfloat16)
    cot_scan = jnp.asarray(rng.standard_normal((16, 64)) * 0.5, dtype=jnp.float32)

    def _scan_loss(a, scs, ofs, use_pallas: bool):
        @jax.checkpoint
        def _step(carry, pair):
            s_i, o_i = pair
            if use_pallas:
                nxt = _pallas_cuda.pallas_layernorm_bf16(carry, s_i, o_i, interpret=True)
            else:
                nxt = _stock_ln_ref(carry, s_i, o_i)
            return carry + nxt * jnp.bfloat16(0.25), None

        out, _ = jax.lax.scan(_step, a, (scs, ofs))
        return jnp.sum(out.astype(jnp.float32) * cot_scan), out

    (_, ys_r), gs_r = jax.jit(
        jax.value_and_grad(lambda a, s, o: _scan_loss(a, s, o, False), argnums=(0, 1, 2), has_aux=True)
    )(x_scan, scales, offsets)
    (_, ys_p), gs_p = jax.jit(
        jax.value_and_grad(lambda a, s, o: _scan_loss(a, s, o, True), argnums=(0, 1, 2), has_aux=True)
    )(x_scan, scales, offsets)
    assert _cos_sim(ys_p, ys_r) > 0.9999
    for gp, gr in zip(gs_p, gs_r):
        assert _cos_sim(gp, gr) > 0.9999

    # 3. jax.vmap (divisible M=32 & odd M=17, shared & batched params, non-zero in_axes, nested vmap, grad)
    for m_len in (32, 17):
        bsz = 4
        xv = jnp.asarray(rng.standard_normal((bsz, m_len, c)), dtype=jnp.bfloat16)
        s1 = jnp.asarray(rng.standard_normal((c,)) * 0.5 + 1.0, dtype=jnp.float32)
        o1 = jnp.asarray(rng.standard_normal((c,)) * 0.3, dtype=jnp.float32)
        sb = jnp.asarray(rng.standard_normal((bsz, c)) * 0.5 + 1.0, dtype=jnp.float32)
        ob = jnp.asarray(rng.standard_normal((bsz, c)) * 0.3, dtype=jnp.float32)
        cot_v = jnp.asarray(rng.standard_normal((bsz, m_len, c)) * 0.4, dtype=jnp.float32)

        # grad through vmap with shared scale/offset
        def _vmap_loss(a, s, o, use_pallas: bool):
            fn = (
                (lambda t: _pallas_cuda.pallas_layernorm_bf16(t, s, o, interpret=True))
                if use_pallas
                else (lambda t: _stock_ln_ref(t, s, o))
            )
            out = jax.vmap(fn)(a)
            return jnp.sum(out.astype(jnp.float32) * cot_v), out

        (_, yv_r), gv_r = jax.jit(
            jax.value_and_grad(lambda a, s, o: _vmap_loss(a, s, o, False), argnums=(0, 1, 2), has_aux=True)
        )(xv, s1, o1)
        (_, yv_p), gv_p = jax.jit(
            jax.value_and_grad(lambda a, s, o: _vmap_loss(a, s, o, True), argnums=(0, 1, 2), has_aux=True)
        )(xv, s1, o1)
        assert _cos_sim(yv_p, yv_r) > 0.9999
        for gp, gr in zip(gv_p, gv_r):
            assert _cos_sim(gp, gr) > 0.9999

        # vmap(grad) with per-batch scale/offset
        def _single_loss(a, s, o, w, use_pallas: bool):
            out = _pallas_cuda.pallas_layernorm_bf16(a, s, o, interpret=True) if use_pallas else _stock_ln_ref(a, s, o)
            return jnp.sum(out.astype(jnp.float32) * w)

        vg_p = jax.jit(jax.vmap(jax.grad(lambda a, s, o, w: _single_loss(a, s, o, w, True), argnums=(0, 1, 2))))(
            xv, sb, ob, cot_v
        )
        vg_r = jax.jit(jax.vmap(jax.grad(lambda a, s, o, w: _single_loss(a, s, o, w, False), argnums=(0, 1, 2))))(
            xv, sb, ob, cot_v
        )
        for gp, gr in zip(vg_p, vg_r):
            assert _cos_sim(gp, gr) > 0.9999

        # Non-zero batch axis in_axes=1 and nested vmap(vmap)
        xv1 = jnp.swapaxes(xv, 0, 1)
        y1_p = jax.jit(
            jax.vmap(lambda t: _pallas_cuda.pallas_layernorm_bf16(t, s1, o1, interpret=True), in_axes=1, out_axes=1)
        )(xv1)
        y1_r = jax.vmap(lambda t: _stock_ln_ref(t, s1, o1), in_axes=1, out_axes=1)(xv1)
        assert _cos_sim(y1_p, y1_r) > 0.9999

        xvv = jnp.asarray(rng.standard_normal((2, 3, m_len, c)), dtype=jnp.bfloat16)
        yvv_p = jax.jit(jax.vmap(jax.vmap(lambda t: _pallas_cuda.pallas_layernorm_bf16(t, s1, o1, interpret=True))))(xvv)
        yvv_r = jax.vmap(jax.vmap(lambda t: _stock_ln_ref(t, s1, o1)))(xvv)
        assert _cos_sim(yvv_p, yvv_r) > 0.9999

        # jax.vmap over Haiku LayerNorm.apply (dispatched through accel.fast_layernorm_forward)
        t_ln = hk.without_apply_rng(
            hk.transform(lambda inp: common_modules.LayerNorm([-1], True, True, name="ln")(inp))
        )
        p_ln = {"ln": {"scale": s1, "offset": o1}}
        with accel.fast_kernels_context(True):
            y_hk_vmap = jax.jit(jax.vmap(t_ln.apply, in_axes=(None, 0)))(p_ln, xv)
        with accel.fast_kernels_context(False):
            y_hk_ref = jax.jit(jax.vmap(t_ln.apply, in_axes=(None, 0)))(p_ln, xv)
        assert _cos_sim(y_hk_vmap, y_hk_ref) > 0.9999


def test_output_only_primal_and_dscale_doffset_dce_in_hlo():
    """Primal val path writes ONLY y_bf16; differentiating only x (argnums=0) DCEs dscale/doffset."""
    rng = np.random.default_rng(55)
    x = jnp.asarray(rng.standard_normal((32, 128)), dtype=jnp.bfloat16)
    s = jnp.asarray(rng.standard_normal((128,)) + 1.0, dtype=jnp.float32)
    o = jnp.asarray(rng.standard_normal((128,)), dtype=jnp.float32)
    cot = jnp.asarray(rng.standard_normal((32, 128)), dtype=jnp.float32)

    # 1. Output-only primal kernel has 1 output (y_bf16 ONLY — zero mean/rstd outputs!)
    fwd_only_jaxpr = jax.make_jaxpr(
        lambda a, sc, of: _pallas_cuda.pallas_layernorm_bf16(a, sc, of, interpret=False)
    )(x, s, o)
    fwd_pallas = list(_walk_pallas_eqns(fwd_only_jaxpr.jaxpr))
    assert len(fwd_pallas) == 1
    assert len(fwd_pallas[0].outvars) == 1
    assert fwd_pallas[0].outvars[0].aval.shape == (32, 128)
    assert fwd_pallas[0].outvars[0].aval.dtype == jnp.bfloat16

    # 2. Differentiable value_and_grad uses 3-output fwd (y, mean, rstd) + 1-output bwd (dx)
    vg_x_jaxpr = jax.make_jaxpr(
        jax.value_and_grad(
            lambda a: jnp.sum(_pallas_cuda.pallas_layernorm_bf16(a, s, o, interpret=False).astype(jnp.float32) * cot),
            argnums=0,
        )
    )(x)
    vg_x_dce, _ = pe.dce_jaxpr(vg_x_jaxpr.jaxpr, [True] * len(vg_x_jaxpr.jaxpr.outvars))
    vg_pallas = list(_walk_pallas_eqns(vg_x_dce))
    assert len(vg_pallas) == 2
    assert len(vg_pallas[0].outvars) == 3  # (y_bf16, mean_f32, rstd_f32)
    assert len(vg_pallas[1].outvars) == 1  # (dx_bf16,)

    # 3. DCE verification on interpret=False jaxpr: argnums=0 has ZERO axes=(0,) reduce_sum!
    top_reduces_x = [e.params["axes"] for e in vg_x_dce.eqns if e.primitive.name == "reduce_sum"]
    assert (0,) not in top_reduces_x, f"dscale/doffset were NOT DCE'd in argnums=0 jaxpr: {top_reduces_x}"

    vg_all_jaxpr = jax.make_jaxpr(
        jax.value_and_grad(
            lambda a, sc, of: jnp.sum(
                _pallas_cuda.pallas_layernorm_bf16(a, sc, of, interpret=False).astype(jnp.float32) * cot
            ),
            argnums=(0, 1, 2),
        )
    )(x, s, o)
    vg_all_dce, _ = pe.dce_jaxpr(vg_all_jaxpr.jaxpr, [True] * len(vg_all_jaxpr.jaxpr.outvars))
    top_reduces_all = [e.params["axes"] for e in vg_all_dce.eqns if e.primitive.name == "reduce_sum"]
    assert top_reduces_all.count((0,)) == 2, f"Expected 2 M-axis reduces for (dscale, doffset), got {top_reduces_all}"

    # 4. Lowered HLO verification (interpret=True): ZERO reduce(..., dimensions={0}) for argnums=0!
    reduce_m_pat = re.compile(r"\breduce\([^)]*\),\s*dimensions=\{0\}")
    hlo_x_only = jax.jit(
        jax.value_and_grad(
            lambda a: jnp.sum(_pallas_cuda.pallas_layernorm_bf16(a, s, o, interpret=True).astype(jnp.float32) * cot),
            argnums=0,
        )
    ).lower(x).as_text("hlo")
    hlo_all = jax.jit(
        jax.value_and_grad(
            lambda a, sc, of: jnp.sum(
                _pallas_cuda.pallas_layernorm_bf16(a, sc, of, interpret=True).astype(jnp.float32) * cot
            ),
            argnums=(0, 1, 2),
        )
    ).lower(x, s, o).as_text("hlo")

    assert len(reduce_m_pat.findall(hlo_x_only)) == 0, (
        f"Expected 0 M-axis reduce( ops when differentiating only x (argnums=0):\n{hlo_x_only}"
    )
    assert len(reduce_m_pat.findall(hlo_all)) == 2, (
        f"Expected 2 M-axis reduce( ops for (dscale, doffset) when differentiating (x, scale, offset):\n{hlo_all}"
    )


@pytest.mark.parametrize("m,c", [(32, 64), (32, 128), (32, 256), (32, 512), (17, 128), (617, 128), (1, 256)])
def test_triton_mlir_lowering_all_variants(m, c):
    """Verify real Pallas Triton MLIR lowering succeeds with 0 constvars across widths, prime M=617, and vmap."""
    x = jnp.ones((m, c), dtype=jnp.bfloat16)
    s = jnp.ones((c,), dtype=jnp.float32)
    o = jnp.zeros((c,), dtype=jnp.float32)

    def _lower_and_check(fn, *args, expected_kernels: int, expected_stores_per_kernel: list[int]):
        closed = jax.make_jaxpr(fn)(*args)
        eqns = list(_walk_pallas_eqns(closed.jaxpr))
        assert len(eqns) == expected_kernels
        for eqn, exp_stores in zip(eqns, expected_stores_per_kernel):
            assert len(eqn.params["jaxpr"].constvars) == 0
            ctx = mlir.ModuleContext(
                backend=None,
                platforms=("cuda",),
                axis_context=sharding_impls.ShardingContext(0),
                keepalives=[],
                channel_iterator=iter(range(1000)),
                host_callbacks=[],
                lowering_parameters=mlir.LoweringParameters(),
            )
            res = triton_lowering.lower_jaxpr_to_triton_module(
                eqn.params["jaxpr"], eqn.params["grid_mapping"], "cuda", 90, mlir_ctx=ctx
            )
            asm = res.module.operation.get_asm()
            assert asm.count("tt.store") == exp_stores
            assert asm.count("tt.reduce") >= 2

    # Output-only forward (1 tt.store -> y_bf16 only)
    _lower_and_check(
        lambda a, sc, of: _pallas_cuda.pallas_layernorm_bf16(a, sc, of, interpret=False),
        x,
        s,
        o,
        expected_kernels=1,
        expected_stores_per_kernel=[1],
    )
    # Differentiable fwd (3 tt.store -> y, mean, rstd) + bwd dx (1 tt.store -> dx)
    _lower_and_check(
        jax.value_and_grad(
            lambda a, sc, of: jnp.sum(_pallas_cuda.pallas_layernorm_bf16(a, sc, of, interpret=False).astype(jnp.float32)),
            argnums=(0, 1, 2),
        ),
        x,
        s,
        o,
        expected_kernels=2,
        expected_stores_per_kernel=[3, 1],
    )

    # Also verify vmap + value_and_grad Triton lowering on representative odd & divisible shapes
    if c == 128 and m in (32, 17):
        xv = jnp.ones((4, m, c), dtype=jnp.bfloat16)
        _lower_and_check(
            jax.value_and_grad(
                lambda a, sc, of: jnp.sum(
                    jax.vmap(lambda t: _pallas_cuda.pallas_layernorm_bf16(t, sc, of, interpret=False))(a).astype(
                        jnp.float32
                    )
                ),
                argnums=(0, 1, 2),
            ),
            xv,
            s,
            o,
            expected_kernels=2,
            expected_stores_per_kernel=[3, 1],
        )


def test_triton_mlir_lowering_large_shapes_and_all_flag_combos():
    """Verify Triton MLIR lowering on large_617/N=1024 shapes (grid>65535) and all flag combos."""
    for shape in ((640, 640, 128), (617, 617, 128), (128, 640, 256), (1024, 640, 64), (1024, 1024, 128)):
        c = shape[-1]
        x_av = jax.ShapeDtypeStruct(shape, jnp.bfloat16)
        s_av = jax.ShapeDtypeStruct((c,), jnp.float32)
        o_av = jax.ShapeDtypeStruct((c,), jnp.float32)
        out_sh = jax.eval_shape(
            lambda a, s, o: _pallas_cuda.pallas_layernorm_bf16(a, s, o, interpret=False), x_av, s_av, o_av
        )
        assert out_sh.shape == shape and out_sh.dtype == jnp.bfloat16
        closed = jax.make_jaxpr(
            jax.value_and_grad(
                lambda a, s, o: jnp.sum(_pallas_cuda.pallas_layernorm_bf16(a, s, o, interpret=False).astype(jnp.float32)),
                argnums=0,
            )
        )(x_av, s_av, o_av)
        eqns = list(_walk_pallas_eqns(closed.jaxpr))
        assert len(eqns) == 2
        for eqn in eqns:
            assert len(eqn.params["jaxpr"].constvars) == 0
            ctx = mlir.ModuleContext(
                backend=None,
                platforms=("cuda",),
                axis_context=sharding_impls.ShardingContext(0),
                keepalives=[],
                channel_iterator=iter(range(1000)),
                host_callbacks=[],
                lowering_parameters=mlir.LoweringParameters(),
            )
            res = triton_lowering.lower_jaxpr_to_triton_module(
                eqn.params["jaxpr"], eqn.params["grid_mapping"], "cuda", 90, mlir_ctx=ctx
            )
            assert res.grid[0] > 0

    for has_s, has_o in ((True, True), (True, False), (False, True), (False, False)):
        x_av = jax.ShapeDtypeStruct((17, 128), jnp.bfloat16)
        s_av = jax.ShapeDtypeStruct((128,), jnp.float32) if has_s else None
        o_av = jax.ShapeDtypeStruct((128,), jnp.float32) if has_o else None
        closed = jax.make_jaxpr(
            jax.value_and_grad(
                lambda a, s, o: jnp.sum(_pallas_cuda.pallas_layernorm_bf16(a, s, o, interpret=False).astype(jnp.float32)),
                argnums=0,
            )
        )(x_av, s_av, o_av)
        eqns = list(_walk_pallas_eqns(closed.jaxpr))
        assert len(eqns) == 2
        for eqn in eqns:
            assert len(eqn.params["jaxpr"].constvars) == 0
            ctx = mlir.ModuleContext(
                backend=None,
                platforms=("cuda",),
                axis_context=sharding_impls.ShardingContext(0),
                keepalives=[],
                channel_iterator=iter(range(1000)),
                host_callbacks=[],
                lowering_parameters=mlir.LoweringParameters(),
            )
            _ = triton_lowering.lower_jaxpr_to_triton_module(
                eqn.params["jaxpr"], eqn.params["grid_mapping"], "cuda", 90, mlir_ctx=ctx
            )


def test_af2_fast_variance_caller_adverse_row_centered_contract(monkeypatch):
    """AF2 modules._layer_norm (use_fast_variance=True) gets accurate centered variance under Pallas."""
    _enable_mock_cuda(monkeypatch, impl="pallas")
    row = np.full((1, 512), 1024.0, dtype=np.float32)
    row[0, 0] = 1020.0
    x_j = jnp.asarray(row, dtype=jnp.bfloat16)

    t = hk.without_apply_rng(hk.transform(lambda inp: modules._layer_norm(axis=-1, name="ln")(inp)))
    with accel.fast_kernels_context(False):
        params = t.init(jax.random.PRNGKey(0), x_j)
        y_stock_fast_var = t.apply(params, x_j)
    with accel.fast_kernels_context(True):
        y_pallas_centered = t.apply(params, x_j)

    # Exact centered variance for 511 x 1024 + 1 x 1020 yields -(511/sqrt(511)) ~= -22.605 (bf16 -22.625),
    # whereas stock fast variance suffers catastrophic cancellation (~ -1264).
    assert abs(float(y_pallas_centered[0, 0]) - (-22.625)) < 0.25
    assert abs(float(y_stock_fast_var[0, 0])) > 100.0
    assert bool(jnp.all(jnp.isfinite(y_pallas_centered)))


def test_is_cuda_backend_fails_closed_on_unknown_gpu(monkeypatch):
    """is_cuda_backend() fails closed on empty/unknown generic GPUs and non-NVIDIA backends."""
    from types import SimpleNamespace

    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")

    # Empty device_kind on generic 'gpu' platform without compute_capability -> fail closed
    monkeypatch.setattr(jax, "devices", lambda: [SimpleNamespace(platform="gpu", device_kind="")])
    assert _accel_cuda.is_cuda_backend() is False

    # AMD / Metal -> False
    monkeypatch.setattr(jax, "devices", lambda: [SimpleNamespace(platform="gpu", device_kind="AMD Instinct MI300X")])
    assert _accel_cuda.is_cuda_backend() is False
    monkeypatch.setattr(jax, "devices", lambda: [SimpleNamespace(platform="gpu", device_kind="Apple M4 Max Metal")])
    assert _accel_cuda.is_cuda_backend() is False

    # Positive NVIDIA CUDA markers -> True
    monkeypatch.setattr(
        jax,
        "devices",
        lambda: [SimpleNamespace(platform="gpu", device_kind="NVIDIA RTX PRO 6000 Blackwell Server Edition")],
    )
    assert _accel_cuda.is_cuda_backend() is True
    monkeypatch.setattr(jax, "devices", lambda: [SimpleNamespace(platform="cuda", device_kind="")])
    assert _accel_cuda.is_cuda_backend() is True


def test_disk_cache_shape_marker_tracks_layernorm_mode(monkeypatch, tmp_path):
    """Disk cache shape marker separates Pallas LayerNorm vs stock (BC2_CUDA_FUSED_LN=0) for predict and grad."""
    from bindcraft import af2

    monkeypatch.setattr(_apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(_accel_cuda, "is_cuda_backend", lambda: True)
    monkeypatch.setenv("JAX_COMPILATION_CACHE_DIR", str(tmp_path))

    monkeypatch.delenv("BC2_CUDA_FUSED_LN", raising=False)
    monkeypatch.delenv("BC2_CUDA_LN_IMPL", raising=False)
    m_pred_pallas = af2._disk_cache_shape_marker_path(("predict", 192))
    m_grad_pallas = af2._disk_cache_shape_marker_path(("grad", 192))

    monkeypatch.setenv("BC2_CUDA_FUSED_LN", "0")
    m_pred_stock = af2._disk_cache_shape_marker_path(("predict", 192))
    m_grad_stock = af2._disk_cache_shape_marker_path(("grad", 192))

    monkeypatch.delenv("BC2_CUDA_FUSED_LN", raising=False)
    m_pred_pallas2 = af2._disk_cache_shape_marker_path(("predict", 192))

    assert m_pred_pallas is not None and m_grad_pallas is not None
    assert m_pred_pallas != m_pred_stock
    assert m_grad_pallas != m_grad_stock
    assert m_pred_pallas == m_pred_pallas2


def test_cuda_layernorm_i32_element_guard(monkeypatch):
    """Shapes exceeding signed int32 element ceiling fall back cleanly to stock (None)."""
    from types import SimpleNamespace

    _enable_mock_cuda(monkeypatch, impl="pallas")
    dummy_ln = SimpleNamespace(
        axis=[-1], _temp_create_scale=True, _temp_create_offset=True, param_axis=(-1,), eps=1e-5
    )
    huge = jax.ShapeDtypeStruct((4096, 4096, 512), jnp.bfloat16)  # 8.59e9 > 2^31-1
    assert _accel_cuda.cuda_layernorm_forward(dummy_ln, huge, interpret=True) is None
