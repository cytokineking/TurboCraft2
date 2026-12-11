# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
# Governed by the Ariax Bio Source-Available License 1.0 (see LICENSE).
"""Unit tests for Wave 1 lane W1-D1: Backward slice-to-pad VJP elimination & TriMul/layout cleanup.

Covers:
  1. cuda_tri_mul_forward backward lowered HLO has 0 `pad(` ops (fused & unfused, outgoing & incoming)
     and matches stock TriangleMultiplication forward & backward.
  2. cuda_attention_forward backward lowered HLO has 0 `pad(` ops on both the cuEq layout path
     and the else (accel.attend) path, matching stock Attention forward & backward.
  3. _attend_fused backward lowered HLO at even N=32 has 0 `pad(` ops, matches FP64 NumPy
     reference forward & backward, zeroes dead all-masked rows, and leaks 0.0 gradient into
     d(nonbatched_bias) even with nonzero cotangents on dead rows; cuDNN even shapes avoid
     2-column padding while odd shapes keep minimal +1 padding.
  4. cueq_tri_mul_selftest_ok(require_bwd=...) separate cache key/fingerprint, broken-backward
     rejection, val_cueq forward-only acceptance, and cueq fallback to PG4.
"""
from __future__ import annotations

import inspect
import sys
import types
from types import SimpleNamespace

import haiku as hk
import jax
import jax.numpy as jnp
import ml_collections
import numpy as np
import pytest

from bindcraft import _accel_cuda, _apple
from bindcraft.af import accel
from bindcraft.af.alphafold.model import modules


def _cos_sim(a, b) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    if denom == 0.0:
        return 1.0 if np.allclose(af, bf) else 0.0
    return float(np.dot(af, bf) / denom)


def _numpy_attend_fp64_ref(q_np, k_np, v_np, bias_np, nb_np, cot_np):
    """Exact FP64 NumPy forward + analytic backward oracle for masked dot-product attention.

    Shapes:
      q_np, cot_np: [B, Q, H, D]
      k_np, v_np:   [B, K, H, D]
      bias_np:      broadcastable to [B, H, Q, K] (mask encoded via -1e9 vs 0)
      nb_np:        [H, Q, K] or None
    """
    qf = np.asarray(q_np, dtype=np.float64)
    kf = np.asarray(k_np, dtype=np.float64)
    vf = np.asarray(v_np, dtype=np.float64)
    bf = np.asarray(bias_np, dtype=np.float64)
    gf = np.asarray(cot_np, dtype=np.float64)
    cb = bf if nb_np is None else bf + np.asarray(nb_np, dtype=np.float64)[None]

    has_valid = np.any(bf > -1e4, axis=-1, keepdims=True)  # [b_b, b_h, b_q, 1]
    has_valid_out = np.swapaxes(has_valid, 1, 2)           # [b_b, b_q, b_h, 1]

    logits = np.einsum("bqhd,bkhd->bhqk", qf, kf) + cb
    # Replace dead rows with finite col-0 softmax before exp to avoid 0/0
    fallback = np.full((1, 1, 1, kf.shape[1]), -accel.LOGIT_CLIP, dtype=np.float64)
    fallback[..., 0] = 0.0
    safe_logits = np.where(has_valid, logits, fallback)
    m = np.max(safe_logits, axis=-1, keepdims=True)
    e = np.exp(safe_logits - m)
    p = e / np.sum(e, axis=-1, keepdims=True)

    raw_out = np.einsum("bhqk,bkhd->bqhd", p, vf)
    out = np.where(has_valid_out, raw_out, 0.0)

    dout = np.where(has_valid_out, gf, 0.0)
    dv = np.einsum("bhqk,bqhd->bkhd", p, dout)
    dp = np.einsum("bqhd,bkhd->bhqk", dout, vf)
    ds = p * (dp - np.sum(p * dp, axis=-1, keepdims=True))
    ds = np.where(has_valid, ds, 0.0)
    dq = np.einsum("bhqk,bkhd->bqhd", ds, kf)
    dk = np.einsum("bhqk,bqhd->bkhd", ds, qf)
    dnb = np.sum(ds, axis=0) if nb_np is not None else None
    return out, (dq, dk, dv, dnb)


@pytest.mark.parametrize("fuse_projection_weights", [True, False])
@pytest.mark.parametrize("equation", ["ikc,jkc->ijc", "kjc,kic->ijc"])
def test_cuda_tri_mul_forward_zero_pad_hlo_and_parity(monkeypatch, fuse_projection_weights, equation):
    """cuda_tri_mul_forward backward HLO has 0 pad( ops and matches stock TriangleMultiplication."""
    monkeypatch.setattr(_apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(_accel_cuda, "is_cuda_backend", lambda: True)
    monkeypatch.setenv("BC2_CUDA_TRI_MUL_IMPL", "pg4")
    monkeypatch.delenv("BC2_CUDA_TRI_MUL", raising=False)

    called = []
    orig_cuda_tm = _accel_cuda.cuda_tri_mul_forward

    def _spy_cuda_tm(tm_module, left_act, left_mask):
        out = orig_cuda_tm(tm_module, left_act, left_mask)
        assert out is not None
        called.append(True)
        return out

    monkeypatch.setattr(_accel_cuda, "cuda_tri_mul_forward", _spy_cuda_tm)

    rng = np.random.default_rng(17 if equation.startswith("ikc") else 29)
    n, c_in, c_mid = 16, 32, 32
    x_np = rng.standard_normal((n, n, c_in)).astype(np.float32) * 0.25
    mask_np = np.ones((n, n), dtype=np.float32)
    mask_np[-3:, :] = 0.0
    mask_np[:, -3:] = 0.0
    cot_np = rng.standard_normal((n, n, c_in)).astype(np.float32) * 0.3

    cfg = ml_collections.ConfigDict({
        "equation": equation,
        "fuse_projection_weights": fuse_projection_weights,
        "num_intermediate_channel": c_mid,
    })

    def _build_fn(fast_kernels: bool):
        gc = ml_collections.ConfigDict({
            "zero_init": False,
            "fast_kernels": fast_kernels,
            "use_cueq": False,
            "validation_mode": False,
        })

        def fwd(act, mask):
            return modules.TriangleMultiplication(cfg, gc)(act, mask)

        return hk.without_apply_rng(hk.transform(fwd))

    t_ref = _build_fn(False)
    t_fast = _build_fn(True)

    x_j = jnp.asarray(x_np, dtype=jnp.bfloat16)
    m_j = jnp.asarray(mask_np, dtype=jnp.float32)
    cot_j = jnp.asarray(cot_np, dtype=jnp.float32)

    with accel.fast_kernels_context(False):
        params = t_ref.init(jax.random.PRNGKey(0), x_j, m_j)

    def _loss_ref(a, p):
        with accel.fast_kernels_context(False):
            y = t_ref.apply(p, a, m_j)
        return jnp.sum(y.astype(jnp.float32) * cot_j), y

    def _loss_fast(a, p):
        with accel.fast_kernels_context(True):
            y = t_fast.apply(p, a, m_j)
        return jnp.sum(y.astype(jnp.float32) * cot_j), y

    grad_fast_jit = jax.jit(jax.value_and_grad(_loss_fast, argnums=(0, 1), has_aux=True))
    hlo_text = grad_fast_jit.lower(x_j, params).as_text("hlo")
    assert called, "cuda_tri_mul_forward was not dispatched!"
    assert hlo_text.count("pad(") == 0, f"Unexpected pad( in TriMul bwd HLO:\n{hlo_text}"

    (_, out_ref), (gx_ref, gp_ref) = jax.jit(
        jax.value_and_grad(_loss_ref, argnums=(0, 1), has_aux=True)
    )(x_j, params)
    (_, out_fast), (gx_fast, gp_fast) = grad_fast_jit(x_j, params)

    assert bool(jnp.all(jnp.isfinite(out_fast)))
    assert bool(jnp.all(jnp.isfinite(gx_fast)))
    max_diff = float(np.max(np.abs(np.asarray(out_fast, np.float32) - np.asarray(out_ref, np.float32))))
    assert max_diff < 2e-2, f"TriMul fwd max diff {max_diff:.4e}"
    assert _cos_sim(gx_fast, gx_ref) > 0.999

    ref_leaves = jax.tree_util.tree_leaves(gp_ref)
    fast_leaves = jax.tree_util.tree_leaves(gp_fast)
    assert len(ref_leaves) == len(fast_leaves)
    for rl, fl in zip(ref_leaves, fast_leaves):
        assert bool(jnp.all(jnp.isfinite(fl)))
        assert _cos_sim(fl, rl) > 0.998


@pytest.mark.parametrize("route", ["else_xla", "cueq_layout"])
def test_cuda_attention_forward_zero_pad_hlo_and_parity(monkeypatch, route):
    """cuda_attention_forward backward HLO has 0 pad( ops on both cueq and else paths, matching stock."""
    monkeypatch.setattr(_apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(_accel_cuda, "is_cuda_backend", lambda: True)

    called = []
    orig_cuda_attn = _accel_cuda.cuda_attention_forward

    def _spy_cuda_attn(attn_module, q_data, m_data, bias, nonbatched_bias=None):
        out = orig_cuda_attn(attn_module, q_data, m_data, bias, nonbatched_bias)
        assert out is not None
        called.append(True)
        return out

    monkeypatch.setattr(_accel_cuda, "cuda_attention_forward", _spy_cuda_attn)

    if route == "cueq_layout":
        fake_cuex = types.ModuleType("cuequivariance_jax")

        def _fake_triangle_attention(q, k, v, tri_bias, tri_mask, scale=1.0):
            # Pure-JAX differentiable triangle attention matching cuex signature/contract
            logits = (
                jnp.einsum("zbhqd,zbhkd->zbhqk", q.astype(jnp.float32) * scale, k.astype(jnp.float32))
                + tri_bias.astype(jnp.float32)
            )
            logits = jnp.where(tri_mask, logits, -1e9)
            weights = jax.nn.softmax(logits, axis=-1)
            out = jnp.einsum("zbhqk,zbhkd->zbhqd", weights, v.astype(jnp.float32)).astype(q.dtype)
            return out, None, None

        fake_cuex.triangle_attention = _fake_triangle_attention
        monkeypatch.setitem(sys.modules, "cuequivariance_jax", fake_cuex)
        monkeypatch.setattr(_accel_cuda, "cueq_tri_attn_available", lambda: True)
        monkeypatch.setitem(_accel_cuda._CUEQ_ACTIVE_PAD_KV8, _accel_cuda._active_cuda_device_key(), False)
    else:
        monkeypatch.setattr(_accel_cuda, "cueq_tri_attn_available", lambda: False)

    rng = np.random.default_rng(101 if route == "else_xla" else 202)
    bsz, seq_len, num_head, d_head = 32, 32, 4, 16
    c_in = num_head * d_head

    x_np = rng.standard_normal((bsz, seq_len, c_in)).astype(np.float32) * 0.25
    nb_np = rng.standard_normal((num_head, seq_len, seq_len)).astype(np.float32) * 0.1
    mask_np = np.ones((bsz, 1, 1, seq_len), dtype=np.float32)
    mask_np[1, :, :, seq_len - 5 :] = 0.0   # partially masked row
    mask_np[bsz - 4 :, :, :, :] = 0.0       # fully dead all-masked rows
    bias_np = 1e9 * (mask_np - 1.0)
    cot_np = rng.standard_normal((bsz, seq_len, c_in)).astype(np.float32) * 0.3

    cfg = ml_collections.ConfigDict({"num_head": num_head, "gating": True})

    def _build_fn(fast_kernels: bool):
        gc = ml_collections.ConfigDict({
            "zero_init": False,
            "attention_backend": "xla" if fast_kernels else "stock",
            "attention_chunk_size": 256,
            "fast_kernels": fast_kernels,
        })

        def fwd(x, b, nb):
            return modules.Attention(cfg, gc, output_dim=c_in)(x, x, b, nonbatched_bias=nb)

        return hk.without_apply_rng(hk.transform(fwd))

    t_ref = _build_fn(False)
    t_fast = _build_fn(True)

    x_j = jnp.asarray(x_np, dtype=jnp.bfloat16)
    b_j = jnp.asarray(bias_np, dtype=jnp.float32)
    nb_j = jnp.asarray(nb_np, dtype=jnp.bfloat16)
    cot_j = jnp.asarray(cot_np, dtype=jnp.float32)
    cot_live_j = cot_j.at[bsz - 4 :].set(0.0)

    with accel.fast_kernels_context(False):
        params = t_ref.init(jax.random.PRNGKey(3), x_j, b_j, nb_j)

    def _loss_fast(x, nb, p, cot):
        with accel.fast_kernels_context(True):
            y = t_fast.apply(p, x, b_j, nb)
        return jnp.sum(y.astype(jnp.float32) * cot), y

    def _loss_ref(x, nb, p, cot):
        with accel.fast_kernels_context(False):
            y = t_ref.apply(p, x, b_j, nb)
        return jnp.sum(y.astype(jnp.float32) * cot), y

    grad_fast_jit = jax.jit(
        jax.value_and_grad(lambda x, nb, p: _loss_fast(x, nb, p, cot_j), argnums=(0, 1, 2), has_aux=True)
    )
    hlo_text = grad_fast_jit.lower(x_j, nb_j, params).as_text("hlo")
    assert called, f"cuda_attention_forward was not dispatched on route={route}!"
    assert hlo_text.count("pad(") == 0, f"Unexpected pad( in Attention ({route}) bwd HLO:\n{hlo_text}"

    (_, out_fast), (gx_fast, gnb_fast, gp_fast) = grad_fast_jit(x_j, nb_j, params)
    (_, _), (gx_fast_live, gnb_fast_live, gp_fast_live) = jax.jit(
        jax.value_and_grad(lambda x, nb, p: _loss_fast(x, nb, p, cot_live_j), argnums=(0, 1, 2), has_aux=True)
    )(x_j, nb_j, params)
    (_, out_ref), (gx_ref_live, gnb_ref_live, gp_ref_live) = jax.jit(
        jax.value_and_grad(lambda x, nb, p: _loss_ref(x, nb, p, cot_live_j), argnums=(0, 1, 2), has_aux=True)
    )(x_j, nb_j, params)

    assert bool(jnp.all(jnp.isfinite(out_fast)))
    assert bool(jnp.all(jnp.isfinite(gx_fast)))
    assert bool(jnp.all(jnp.isfinite(gnb_fast)))
    for leaf in jax.tree_util.tree_leaves(gp_fast):
        assert bool(jnp.all(jnp.isfinite(leaf)))

    # Live rows match stock Attention forward & backward
    live = slice(0, bsz - 4)
    out_diff = float(np.max(np.abs(np.asarray(out_fast[live], np.float32) - np.asarray(out_ref[live], np.float32))))
    assert out_diff < 5e-2, f"Live output max diff {out_diff:.4e} on route={route}"
    assert _cos_sim(gx_fast[live], gx_ref_live[live]) > 0.995
    assert _cos_sim(gx_fast_live[live], gx_ref_live[live]) > 0.995
    assert _cos_sim(gnb_fast_live, gnb_ref_live) > 0.995
    # Dead rows must leak ZERO gradient into shared nonbatched_bias even with nonzero dead cotangent!
    gnb_leak = float(np.max(np.abs(np.asarray(gnb_fast, np.float32) - np.asarray(gnb_fast_live, np.float32))))
    assert gnb_leak == 0.0, f"Dead-row d(nonbatched_bias) leakage={gnb_leak:.4e} on route={route}"
    for rl, fl in zip(jax.tree_util.tree_leaves(gp_ref_live), jax.tree_util.tree_leaves(gp_fast_live)):
        assert bool(jnp.all(jnp.isfinite(fl)))
        assert _cos_sim(fl, rl) > 0.995


@pytest.mark.parametrize("seq_len", [32, 31])
@pytest.mark.parametrize("per_query_bias", [False, True])
def test_attend_fused_zero_pad_hlo_and_fp64_parity_dead_rows(seq_len, per_query_bias):
    """_attend_fused at even N=32 emits 0 pad( ops, matches FP64 oracle, and isolates dead rows."""
    rng = np.random.default_rng(700 + seq_len + int(per_query_bias))
    bsz, heads, dim = 6, 4, 16
    n_live = 4

    q_np = rng.standard_normal((bsz, seq_len, heads, dim)).astype(np.float32) * 0.25
    k_np = rng.standard_normal((bsz, seq_len, heads, dim)).astype(np.float32) * 0.25
    v_np = rng.standard_normal((bsz, seq_len, heads, dim)).astype(np.float32) * 0.25
    nb_np = rng.standard_normal((heads, seq_len, seq_len)).astype(np.float32) * 0.1
    cot_np = rng.standard_normal((bsz, seq_len, heads, dim)).astype(np.float32) * 0.5

    if per_query_bias:
        mask_np = np.ones((bsz, 1, seq_len, seq_len), dtype=np.float32)
        mask_np[1, :, :, seq_len - 5 :] = 0.0
        mask_np[2, :, seq_len - 4 :, :] = 0.0    # per-query dead rows inside a live batch item
        mask_np[n_live:, :, :, :] = 0.0          # fully dead batch items
    else:
        mask_np = np.ones((bsz, 1, 1, seq_len), dtype=np.float32)
        mask_np[1, :, :, seq_len - 5 :] = 0.0    # partially masked row
        mask_np[n_live:, :, :, :] = 0.0          # fully dead all-masked rows
    bias_np = 1e9 * (mask_np - 1.0)

    q_j = jnp.asarray(q_np, dtype=jnp.bfloat16)
    k_j = jnp.asarray(k_np, dtype=jnp.bfloat16)
    v_j = jnp.asarray(v_np, dtype=jnp.bfloat16)
    b_j = jnp.asarray(bias_np, dtype=jnp.float32)
    nb_j = jnp.asarray(nb_np, dtype=jnp.bfloat16)
    cot_j = jnp.asarray(cot_np, dtype=jnp.float32)

    def _loss(q, k, v, nb, cot):
        out = accel._attend_fused(q, k, v, b_j, nb, "xla")
        return jnp.sum(out.astype(jnp.float32) * cot), out

    grad_jit = jax.jit(
        jax.value_and_grad(lambda q, k, v, nb: _loss(q, k, v, nb, cot_j), argnums=(0, 1, 2, 3), has_aux=True)
    )
    if seq_len % 2 == 0:
        hlo_text = grad_jit.lower(q_j, k_j, v_j, nb_j).as_text("hlo")
        assert hlo_text.count("pad(") == 0, f"Unexpected pad( in _attend_fused even N={seq_len} HLO:\n{hlo_text}"

    (_, out), (dq, dk, dv, dnb) = grad_jit(q_j, k_j, v_j, nb_j)

    # Zero out dead cotangent and verify d(nonbatched_bias) is bit-identical (0.0 leakage!)
    has_valid_out_np = np.swapaxes(np.any(bias_np > -1e4, axis=-1, keepdims=True), 1, 2)
    cot_live_j = jnp.asarray(np.where(has_valid_out_np, cot_np, 0.0), dtype=jnp.float32)
    (_, _), (_, _, _, dnb_live_only) = jax.jit(
        jax.value_and_grad(lambda q, k, v, nb: _loss(q, k, v, nb, cot_live_j), argnums=(0, 1, 2, 3), has_aux=True)
    )(q_j, k_j, v_j, nb_j)

    # Exact FP64 NumPy reference on the quantized BF16 inputs
    ref_out, (ref_dq, ref_dk, ref_dv, ref_dnb) = _numpy_attend_fp64_ref(
        np.asarray(q_j, np.float32),
        np.asarray(k_j, np.float32),
        np.asarray(v_j, np.float32),
        bias_np,
        np.asarray(nb_j, np.float32),
        cot_np,
    )

    out_np = np.asarray(out, np.float32)
    assert np.all(np.isfinite(out_np))
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in (dq, dk, dv, dnb))

    # Dead rows must produce exact 0.0 output and 0.0 gradients, with 0.0 leakage into d(nonbatched_bias)
    dead_mask = ~np.broadcast_to(has_valid_out_np, out_np.shape)
    assert float(np.max(np.abs(out_np[dead_mask]))) == 0.0
    assert float(np.max(np.abs(np.asarray(dq, np.float32)[n_live:]))) == 0.0
    assert float(np.max(np.abs(np.asarray(dk, np.float32)[n_live:]))) == 0.0
    assert float(np.max(np.abs(np.asarray(dv, np.float32)[n_live:]))) == 0.0
    dnb_leak = float(np.max(np.abs(np.asarray(dnb, np.float32) - np.asarray(dnb_live_only, np.float32))))
    assert dnb_leak == 0.0, f"Dead-row gradient leaked into d(nonbatched_bias): {dnb_leak:.4e}"

    # Parity vs FP64 reference
    assert float(np.max(np.abs(out_np - ref_out))) < 2e-2
    assert _cos_sim(dq, ref_dq) > 0.999
    assert _cos_sim(dk, ref_dk) > 0.999
    assert _cos_sim(dv, ref_dv) > 0.999
    assert _cos_sim(dnb, ref_dnb) > 0.999


def test_attend_fused_cudnn_even_has_no_padding_and_odd_pads_by_one(monkeypatch):
    """cuDNN path never pads even Q/K and only pads odd Q/K by 1 while guarding dead rows."""
    seen = []

    def _spy_dpa(q, k, v, bias=None, scale=1.0, implementation=None, **kwargs):
        seen.append({
            "q_shape": q.shape,
            "k_shape": k.shape,
            "v_shape": v.shape,
            "bias_shape": bias.shape,
            "bias_dead_col0": float(bias[-1, 0, 0, 0]),
            "bias_dead_col1": float(bias[-1, 0, 0, 1]),
            "implementation": implementation,
        })
        return jnp.ones_like(q)

    monkeypatch.setattr(jax.nn, "dot_product_attention", _spy_dpa)

    for q_len, k_len, exp_q, exp_k in [(32, 32, 32, 32), (31, 31, 32, 32), (31, 32, 32, 32), (32, 31, 32, 32)]:
        seen.clear()
        q = jnp.zeros((4, q_len, 2, 8), dtype=jnp.bfloat16)
        k = jnp.zeros((4, k_len, 2, 8), dtype=jnp.bfloat16)
        v = jnp.zeros((4, k_len, 2, 8), dtype=jnp.bfloat16)
        bias = jnp.zeros((4, 1, 1, k_len), dtype=jnp.float32).at[3].set(-1e9)
        nb = jnp.zeros((2, q_len, k_len), dtype=jnp.bfloat16)
        out = accel._attend_fused(q, k, v, bias, nb, "cudnn")
        assert out.shape == (4, q_len, 2, 8)
        assert float(jnp.max(jnp.abs(out[3]))) == 0.0
        assert float(jnp.min(out[:3])) == 1.0
        assert len(seen) == 1
        rec = seen[0]
        assert rec["q_shape"] == (4, exp_q, 2, 8)
        assert rec["k_shape"] == (4, exp_k, 2, 8)
        assert rec["v_shape"] == (4, exp_k, 2, 8)
        assert rec["bias_shape"] == (4, 2, exp_q, exp_k)
        assert rec["bias_dead_col0"] == 0.0
        assert rec["bias_dead_col1"] < -1e7
        assert rec["implementation"] == "cudnn"


def test_cueq_tri_mul_selftest_require_bwd_and_fallback(monkeypatch, tmp_path):
    """Verify require_bwd parameter, separate cache/fingerprint, broken-bwd rejection, and PG4 fallback."""
    # Check signatures explicitly
    sig_st = inspect.signature(_accel_cuda.cueq_tri_mul_selftest_ok)
    assert "require_bwd" in sig_st.parameters and sig_st.parameters["require_bwd"].default is False
    sig_run = inspect.signature(_accel_cuda._run_cueq_tri_mul_selftest)
    assert "require_bwd" in sig_run.parameters and sig_run.parameters["require_bwd"].default is False
    sig_avail = inspect.signature(accel.cueq_tri_mul_available)
    assert "require_bwd" in sig_avail.parameters and sig_avail.parameters["require_bwd"].default is False

    # Isolate disk cache and in-memory cache
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.delenv("BC2_CUDA_SELFTEST_CACHE", raising=False)
    monkeypatch.delenv("BC2_CUDA_TRI_MUL", raising=False)
    monkeypatch.delenv("BC2_FAST_KERNELS", raising=False)
    monkeypatch.setattr(_accel_cuda, "is_cuda_backend", lambda: True)
    monkeypatch.setattr(_accel_cuda, "_preload_nvidia_pip_libs", lambda: 0)
    monkeypatch.setattr(_accel_cuda, "_ensure_writable_triton_cache_dir", lambda: None)
    monkeypatch.setattr(_accel_cuda, "_CUEQ_TRIMUL_SELFTEST_CACHE", {})
    monkeypatch.setattr(accel, "cuequivariance_available", lambda: True)
    import importlib.util
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "triton" else None)

    # Case 1: Good forward + good backward (exact pure-JAX reference)
    good_cuex = types.ModuleType("cuequivariance_jax")

    def _good_tri_mul(a, **kwargs):
        return _accel_cuda._pure_jax_tri_mul_ref(a, **kwargs).astype(a.dtype)

    good_cuex.triangle_multiplicative_update = _good_tri_mul
    monkeypatch.setitem(sys.modules, "cuequivariance_jax", good_cuex)

    assert _accel_cuda.cueq_tri_mul_selftest_ok(require_bwd=False) is True
    assert _accel_cuda.cueq_tri_mul_selftest_ok(require_bwd=True) is True
    monkeypatch.setenv("BC2_CUDA_TRI_MUL_IMPL", "val_cueq")
    assert _accel_cuda.active_tri_mul_mode(True) == "pg4+val_cueq"
    monkeypatch.setenv("BC2_CUDA_TRI_MUL_IMPL", "cueq")
    assert _accel_cuda.active_tri_mul_mode(True) == "cueq"

    # Case 2: Good forward + BROKEN backward (negated gradient -> cosine -1.0)
    # Clear disk & memory cache first; pass require_bwd=False BEFORE require_bwd=True
    # to prove separate cache keys and fingerprints do not allow fwd-only to satisfy bwd!
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "broken_bwd"))
    monkeypatch.setattr(_accel_cuda, "_CUEQ_TRIMUL_SELFTEST_CACHE", {})
    bad_bwd_cuex = types.ModuleType("cuequivariance_jax")

    def _bad_tri_mul(a, *, direction, **kwargs):
        @jax.custom_vjp
        def _core(inp):
            return _accel_cuda._pure_jax_tri_mul_ref(inp, direction=direction, **kwargs).astype(inp.dtype)

        def _fwd(inp):
            return _core(inp), ()

        def _bwd(_res, g):
            # Deliberately wrong (negated) gradient on `a`
            return (-g.astype(a.dtype),)

        _core.defvjp(_fwd, _bwd)
        return _core(a)

    bad_bwd_cuex.triangle_multiplicative_update = _bad_tri_mul
    monkeypatch.setitem(sys.modules, "cuequivariance_jax", bad_bwd_cuex)

    # Forward-only self-test passes (val_cueq stays enabled!)
    assert _accel_cuda.cueq_tri_mul_selftest_ok(require_bwd=False) is True
    # Backward self-test MUST fail despite cached fwd-only pass!
    with pytest.warns(RuntimeWarning, match="TriMul self-test failed"):
        assert _accel_cuda.cueq_tri_mul_selftest_ok(require_bwd=True) is False

    # Verify active_tri_mul_mode distinguishes val_cueq (fwd-only) vs cueq (requires bwd -> falls back to pg4)
    monkeypatch.setenv("BC2_CUDA_TRI_MUL_IMPL", "val_cueq")
    assert _accel_cuda.active_tri_mul_mode(True) == "pg4+val_cueq"
    monkeypatch.setenv("BC2_CUDA_TRI_MUL_IMPL", "cueq")
    assert _accel_cuda.active_tri_mul_mode(True) == "pg4"

    # Verify cuda_tri_mul_forward routes val_cueq -> cuEq (validation_mode=True, N>=128)
    # and falls back to PG4 under impl="cueq" when backward self-test fails!
    cueq_calls = []

    class _FakeTM:
        def __init__(self, validation_mode: bool):
            self.config = SimpleNamespace(
                equation="ikc,jkc->ijc",
                fuse_projection_weights=True,
                num_intermediate_channel=128,
            )
            self.global_config = SimpleNamespace(
                get=lambda k, d=None: {
                    "fast_kernels": True,
                    "validation_mode": validation_mode,
                    "use_cueq": False,
                }.get(k, d)
            )

        def _cueq_triangle_multiplication(self, act, mask):
            cueq_calls.append(act.shape[0])
            return "CUEQ_CALLED"

    act128 = jnp.zeros((128, 128, 128), dtype=jnp.bfloat16)
    mask128 = jnp.ones((128, 128), dtype=jnp.float32)

    monkeypatch.setenv("BC2_CUDA_TRI_MUL_IMPL", "val_cueq")
    assert _accel_cuda.cuda_tri_mul_forward(_FakeTM(validation_mode=True), act128, mask128) == "CUEQ_CALLED"
    assert cueq_calls == [128]

    monkeypatch.setenv("BC2_CUDA_TRI_MUL_IMPL", "cueq")
    # Falling back to PG4 exits before _cueq_triangle_multiplication and attempts Haiku module call (no hk.transform)
    with pytest.raises(Exception):
        _accel_cuda.cuda_tri_mul_forward(_FakeTM(validation_mode=False), act128, mask128)
    assert cueq_calls == [128]

    # Case 3: Good forward + NaN backward -> rejected when require_bwd=True, accepted when require_bwd=False
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "nan_bwd"))
    monkeypatch.setattr(_accel_cuda, "_CUEQ_TRIMUL_SELFTEST_CACHE", {})
    nan_bwd_cuex = types.ModuleType("cuequivariance_jax")

    def _nan_tri_mul(a, *, direction, **kwargs):
        @jax.custom_vjp
        def _core(inp):
            return _accel_cuda._pure_jax_tri_mul_ref(inp, direction=direction, **kwargs).astype(inp.dtype)

        def _fwd(inp):
            return _core(inp), ()

        def _bwd(_res, g):
            return (jnp.full_like(a, jnp.nan),)

        _core.defvjp(_fwd, _bwd)
        return _core(a)

    nan_bwd_cuex.triangle_multiplicative_update = _nan_tri_mul
    monkeypatch.setitem(sys.modules, "cuequivariance_jax", nan_bwd_cuex)
    assert _accel_cuda.cueq_tri_mul_selftest_ok(require_bwd=False) is True
    with pytest.warns(RuntimeWarning, match="TriMul self-test failed"):
        assert _accel_cuda.cueq_tri_mul_selftest_ok(require_bwd=True) is False


def test_attend_fused_accepts_3d_bias_without_swapaxes_mismatch():
    """Regression: 3D bias must normalize to 4D before swapaxes on has_valid."""
    q = jnp.ones((2, 8, 4, 8), dtype=jnp.float32)
    k = jnp.ones((2, 8, 4, 8), dtype=jnp.float32)
    v = jnp.ones((2, 8, 4, 8), dtype=jnp.float32)
    bias_3d = jnp.zeros((1, 8, 8), dtype=jnp.float32).at[:, -1, :].set(-1e9)
    out = accel._attend_fused(q, k, v, bias_3d, None, implementation="xla")
    assert out.shape == (2, 8, 4, 8)
    assert bool(jnp.all(jnp.isfinite(out)))
    assert float(jnp.max(jnp.abs(out[:, -1]))) == 0.0


def test_fused_triangle_multiplication_requires_bwd_on_differentiable_path(monkeypatch):
    """Regression: modules.py use_cueq=True must pass require_bwd=True when not validation."""
    from bindcraft.af.alphafold.model import modules as af_modules

    seen_flags: list[bool] = []
    monkeypatch.setattr(
        accel,
        "cueq_tri_mul_available",
        lambda require_bwd=False: (seen_flags.append(bool(require_bwd)), True)[1],
    )

    class _FakeSelf:
        config = types.SimpleNamespace(num_intermediate_channel=128, equation="ikc,jkc->ijc")

        def __init__(self, is_val: bool):
            self.global_config = {"use_cueq": True, "validation_mode": is_val}

        def _cueq_triangle_multiplication(self, act, mask):
            return "CUEQ_OK"

    act = jnp.zeros((128, 128, 128), dtype=jnp.bfloat16)
    mask = jnp.ones((128, 128), dtype=jnp.float32)
    assert af_modules.TriangleMultiplication._fused_triangle_multiplication(_FakeSelf(False), act, mask) == "CUEQ_OK"
    assert af_modules.TriangleMultiplication._fused_triangle_multiplication(_FakeSelf(True), act, mask) == "CUEQ_OK"
    assert seen_flags == [True, False]


def test_cueq_tri_mul_selftest_exercises_triton_threshold_and_schema():
    """Selftest invariant: must run at N>=128, C=128 with partial mask and bumped schema tc2_v3."""
    assert _accel_cuda._SELFTEST_SCHEMA_VERSION == "tc2_v3"
    seen: list[tuple[tuple[int, ...], str, float, float]] = []

    class _SpyCuex:
        @staticmethod
        def triangle_multiplicative_update(a, *, direction, mask, **kwargs):
            m_np = np.asarray(mask, dtype=np.float32)
            seen.append((tuple(a.shape), direction, float(m_np.min()), float(m_np.max())))
            return _accel_cuda._pure_jax_tri_mul_ref(a, direction=direction, mask=mask, **kwargs).astype(a.dtype)

    ok, diag = _accel_cuda._run_cueq_tri_mul_selftest(_SpyCuex(), require_bwd=False)
    assert ok, diag
    assert len(seen) == 2
    for shape, _dir, mmin, mmax in seen:
        assert shape[0] >= 128 and shape[1] >= 128 and shape[2] == 128
        assert mmin == 0.0 and mmax == 1.0
