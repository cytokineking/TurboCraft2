# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
"""CPU-only unit tests for sharded_apply / inference_subbatch slice deduplication.

Verifies that aliased self-attention inputs (e.g., TriangleAttention passing
batched_args=[pair_act, pair_act, bias]) preserve `q_data is m_data` inside
`mapping.sharded_apply` (for eval_shape, full hk.scan shards, and remainder
shards) while distinct cross-attention tensors keep `q_data is not m_data`.
"""
from __future__ import annotations

import haiku as hk
import jax
import jax.numpy as jnp
import ml_collections
import numpy as np
import pytest

from bindcraft import _accel_cuda as cuda
from bindcraft.af import accel
from bindcraft.af.alphafold.model import mapping, modules


def test_sharded_apply_preserves_identity_for_self_attention_and_remainder():
    """Aliased args sliced on the same axis share one tracer across scan and remainder."""
    seen_identity: list[tuple[int, bool]] = []

    def fn(q, m, bias):
        seen_identity.append((int(q.shape[0]), q is m))
        return (q + m) * 0.5 + bias[:, 0, :, :1]

    @hk.transform
    def run(x, bias):
        return mapping.inference_subbatch(
            fn,
            subbatch_size=8,
            batched_args=[x, x, bias],
            nonbatched_args=[],
            low_memory=True,
        )

    rng = jax.random.PRNGKey(0)
    # 20 = 2 full shards of 8 + 1 remainder shard of 4
    x = jax.random.normal(rng, (20, 6, 4), dtype=jnp.float32)
    bias = jnp.zeros((20, 1, 1, 6), dtype=jnp.float32)
    params = run.init(rng, x, bias)
    out = jax.jit(run.apply)(params, rng, x, bias)

    assert len(seen_identity) >= 3  # eval_shape + scan shard + remainder shard
    assert all(is_same for _, is_same in seen_identity), f"Broken q is m: {seen_identity}"
    assert any(sz == 8 for sz, _ in seen_identity)
    assert any(sz == 4 for sz, _ in seen_identity)
    np.testing.assert_allclose(np.asarray(out), np.asarray(x), atol=1e-6)


def test_sharded_apply_preserves_distinctness_for_cross_attention():
    """Distinct tensors with identical shape and values must NOT alias (`q is not m`)."""
    seen_identity: list[bool] = []

    def fn(q, m):
        seen_identity.append(q is m)
        return q + m

    @hk.transform
    def run(q, m):
        return mapping.inference_subbatch(
            fn,
            subbatch_size=4,
            batched_args=[q, m],
            nonbatched_args=[],
            low_memory=True,
        )

    rng = jax.random.PRNGKey(1)
    q = jnp.ones((10, 4), dtype=jnp.float32)
    m = jnp.ones((10, 4), dtype=jnp.float32)
    assert q is not m
    params = run.init(rng, q, m)
    out = jax.jit(run.apply)(params, rng, q, m)

    assert seen_identity and not any(seen_identity)
    np.testing.assert_allclose(np.asarray(out), 2.0, atol=1e-6)


def test_sharded_apply_deduplicates_dynamic_slice_and_handles_negative_axis(monkeypatch):
    """Same array sliced via equivalent axes (0 and -2 on 2D) calls dynamic_slice once per shard."""
    slice_calls = 0
    real_slice = jax.lax.dynamic_slice_in_dim

    def counting_slice(operand, start_index, slice_size, axis=0):
        nonlocal slice_calls
        slice_calls += 1
        return real_slice(operand, start_index, slice_size, axis=axis)

    monkeypatch.setattr(jax.lax, "dynamic_slice_in_dim", counting_slice)
    seen = []

    def fn(a, b, c):
        seen.append((a is b, a is c))
        return a + b + c

    @hk.transform
    def run(x, y):
        return mapping.sharded_apply(fn, shard_size=4, in_axes=(np.int64(0), np.int32(-2), 0), out_axes=0)(x, x, y)

    rng = jax.random.PRNGKey(2)
    x = jnp.arange(32, dtype=jnp.float32).reshape(8, 4)
    y = jnp.ones((8, 4), dtype=jnp.float32)
    params = run.init(rng, x, y)

    slice_calls = 0
    seen.clear()
    out = jax.jit(run.apply)(params, rng, x, y)

    # eval_shape (remainder) + eval_shape (regular) + scan iteration = 3 invocations of apply_fun_to_slice,
    # each slicing x ONCE (deduped across 0 and -2) + y ONCE = 2 slices/call = 6 total (instead of 9).
    assert slice_calls == 6, f"Expected 6 deduplicated slices, got {slice_calls}"
    assert seen and all(ab and not ac for ab, ac in seen)
    np.testing.assert_allclose(np.asarray(out), np.asarray(2 * x + y), atol=1e-6)


def test_sharded_apply_gradient_parity_exact_and_remainder():
    """Deduplicating aliased slices preserves exact forward + gradient math."""

    def fn(q, m, w):
        return jnp.sum(q * w, axis=-1, keepdims=True) + 0.3 * m

    @hk.transform
    def run_sharded(x, w):
        return mapping.inference_subbatch(
            fn, subbatch_size=8, batched_args=[x, x], nonbatched_args=[w], low_memory=True
        )

    @hk.transform
    def run_full(x, w):
        return mapping.inference_subbatch(
            fn, subbatch_size=8, batched_args=[x, x], nonbatched_args=[w], low_memory=False
        )

    rng = jax.random.PRNGKey(3)
    for n in (16, 20):  # exact multiple and remainder case
        x = jax.random.normal(rng, (n, 5), dtype=jnp.float32)
        w = jax.random.normal(jax.random.PRNGKey(4), (1, 5), dtype=jnp.float32)
        p_s = run_sharded.init(rng, x, w)
        p_f = run_full.init(rng, x, w)

        loss_s, grad_s = jax.jit(jax.value_and_grad(lambda xx: jnp.sum(run_sharded.apply(p_s, rng, xx, w) ** 2)))(x)
        loss_f, grad_f = jax.jit(jax.value_and_grad(lambda xx: jnp.sum(run_full.apply(p_f, rng, xx, w) ** 2)))(x)

        np.testing.assert_allclose(float(loss_s), float(loss_f), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.asarray(grad_s), np.asarray(grad_f), rtol=1e-5, atol=1e-5)


def test_triangle_attention_subbatched_dispatches_to_cuda_fast_attention(monkeypatch):
    """TriangleAttention under subbatching hits cuda_attention_forward with q_data is m_data."""
    calls: list[dict] = []

    def spy_cuda_attention_forward(attn_module, q_data, m_data, bias, nonbatched_bias=None):
        calls.append({
            "q_is_m": q_data is m_data,
            "q_shape": tuple(q_data.shape),
            "gating": bool(attn_module.config.gating),
            "has_nonbatched_bias": nonbatched_bias is not None,
        })
        # Return valid shaped output to confirm fast path short-circuits stock Attention
        return jnp.zeros((q_data.shape[0], q_data.shape[1], attn_module.output_dim), dtype=q_data.dtype)

    monkeypatch.setattr(accel._apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(cuda, "is_cuda_backend", lambda: True)
    monkeypatch.setattr(cuda, "cuda_attention_forward", spy_cuda_attention_forward)
    monkeypatch.setattr(cuda, "cuda_layernorm_forward", lambda ln_mod, x: None)

    c = ml_collections.ConfigDict({
        "num_head": 4,
        "orientation": "per_row",
        "gating": True,
        "key_dim": 128,
        "value_dim": 128,
    })
    gc = ml_collections.ConfigDict({
        "subbatch_size": 32,
        "zero_init": True,
        "deterministic": True,
        "fast_kernels": True,
        "attention_backend": "cudnn",
        "use_remat": False,
        "bfloat16": True,
    })

    @hk.transform
    def run(pair_act, pair_mask):
        return modules.TriangleAttention(c, gc)(pair_act, pair_mask)

    rng = jax.random.PRNGKey(5)
    # 96 = 3 * 32, and test 80 = 2 * 32 + 16 remainder
    for n_res in (96, 80):
        calls.clear()
        pair_act = jnp.ones((n_res, n_res, 128), dtype=jnp.bfloat16)
        pair_mask = jnp.ones((n_res, n_res), dtype=jnp.bfloat16)
        with accel.fast_kernels_context(True):
            params = run.init(rng, pair_act, pair_mask)
            out = jax.jit(run.apply)(params, rng, pair_act, pair_mask)
        assert out.shape == (n_res, n_res, 128)
        assert calls, f"cuda_attention_forward was not called for n_res={n_res}"
        assert all(entry["q_is_m"] for entry in calls), f"q_data is not m_data under subbatching: {calls}"
        assert all(entry["has_nonbatched_bias"] for entry in calls)
        if n_res == 80:
            batch_sizes = {entry["q_shape"][0] for entry in calls}
            assert {32, 16}.issubset(batch_sizes), f"Expected full + remainder batch sizes, got {batch_sizes}"


def test_msa_row_and_column_attention_subbatched_preserve_q_is_m(monkeypatch):
    """MSARowAttentionWithPairBias and MSAColumnAttention also preserve q_data is m_data under subbatching."""
    calls: list[tuple[str, bool, tuple[int, ...]]] = []

    def spy_cuda_attention_forward(attn_module, q_data, m_data, bias, nonbatched_bias=None):
        calls.append((attn_module.name, q_data is m_data, tuple(q_data.shape)))
        return jnp.zeros((q_data.shape[0], q_data.shape[1], attn_module.output_dim), dtype=q_data.dtype)

    monkeypatch.setattr(accel._apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(cuda, "is_cuda_backend", lambda: True)
    monkeypatch.setattr(cuda, "cuda_attention_forward", spy_cuda_attention_forward)
    monkeypatch.setattr(cuda, "cuda_layernorm_forward", lambda ln_mod, x: None)

    gc = ml_collections.ConfigDict({
        "subbatch_size": 4,
        "zero_init": True,
        "deterministic": True,
        "fast_kernels": True,
        "attention_backend": "cudnn",
        "use_remat": False,
        "bfloat16": True,
    })
    c_row = ml_collections.ConfigDict({"num_head": 4, "orientation": "per_row", "gating": True, "key_dim": 64, "value_dim": 64})
    c_col = ml_collections.ConfigDict({"num_head": 4, "orientation": "per_column", "gating": True, "key_dim": 64, "value_dim": 64})

    @hk.transform
    def run_row(msa_act, msa_mask, pair_act):
        return modules.MSARowAttentionWithPairBias(c_row, gc)(msa_act, msa_mask, pair_act)

    @hk.transform
    def run_col(msa_act, msa_mask):
        return modules.MSAColumnAttention(c_col, gc)(msa_act, msa_mask)

    rng = jax.random.PRNGKey(6)
    msa_act = jnp.ones((6, 10, 64), dtype=jnp.bfloat16)
    msa_mask = jnp.ones((6, 10), dtype=jnp.bfloat16)
    pair_act = jnp.ones((10, 10, 32), dtype=jnp.bfloat16)

    with accel.fast_kernels_context(True):
        p_row = run_row.init(rng, msa_act, msa_mask, pair_act)
        calls.clear()
        out_row = jax.jit(run_row.apply)(p_row, rng, msa_act, msa_mask, pair_act)
        assert out_row.shape == (6, 10, 64)
        assert calls and all(q_is_m for _, q_is_m, _ in calls), f"MSARow broke q is m: {calls}"

        p_col = run_col.init(rng, msa_act, msa_mask)
        calls.clear()
        out_col = jax.jit(run_col.apply)(p_col, rng, msa_act, msa_mask)
        assert out_col.shape == (6, 10, 64)
        assert calls and all(q_is_m for _, q_is_m, _ in calls), f"MSACol broke q is m: {calls}"


def test_cross_attention_subbatched_falls_through_cuda_attention_forward(monkeypatch):
    """Cross-attention (flat_query vs flat_templates) keeps q_data is not m_data and returns None from cuda_attention_forward."""
    seen_q_is_m: list[bool] = []
    orig_forward = cuda.cuda_attention_forward

    def spy_forward(attn_module, q_data, m_data, bias, nonbatched_bias=None):
        seen_q_is_m.append(q_data is m_data)
        res = orig_forward(attn_module, q_data, m_data, bias, nonbatched_bias)
        assert res is None, "Cross-attention must fall through to stock Attention"
        return res

    monkeypatch.setattr(accel._apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(cuda, "is_cuda_backend", lambda: True)
    monkeypatch.setattr(cuda, "cuda_attention_forward", spy_forward)

    c = ml_collections.ConfigDict({"num_head": 4, "gating": True, "key_dim": 32, "value_dim": 32})
    gc = ml_collections.ConfigDict({
        "subbatch_size": 4,
        "zero_init": True,
        "deterministic": True,
        "fast_kernels": True,
        "attention_backend": "stock",
        "use_remat": False,
        "bfloat16": True,
    })

    @hk.transform
    def run_cross(flat_q, flat_t, bias):
        mod = modules.Attention(c, gc, output_dim=32)
        return mapping.inference_subbatch(
            mod, subbatch_size=4, batched_args=[flat_q, flat_t], nonbatched_args=[bias], low_memory=True
        )

    rng = jax.random.PRNGKey(7)
    flat_q = jnp.ones((10, 1, 32), dtype=jnp.bfloat16)
    flat_t = jnp.ones((10, 2, 32), dtype=jnp.bfloat16)
    bias = jnp.zeros((1, 1, 1, 2), dtype=jnp.bfloat16)
    with accel.fast_kernels_context(True):
        params = run_cross.init(rng, flat_q, flat_t, bias)
        seen_q_is_m.clear()
        out = jax.jit(run_cross.apply)(params, rng, flat_q, flat_t, bias)
    assert out.shape == (10, 1, 32)
    assert seen_q_is_m and not any(seen_q_is_m), f"Cross-attention unexpectedly aliased: {seen_q_is_m}"


@pytest.mark.parametrize("backend", ["stock", "chunked"])
def test_triangle_attention_real_cuda_forward_remainder_shard_parity(monkeypatch, backend):
    """Real (non-spy) cuda_attention_forward matches unchunked output & gradients on remainder shards (bsz < 32)."""
    monkeypatch.setattr(accel._apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(cuda, "is_cuda_backend", lambda: True)
    monkeypatch.setattr(cuda, "cueq_tri_attn_available", lambda: False)
    monkeypatch.setattr(cuda, "cuda_layernorm_forward", lambda ln_mod, x: None)

    c = ml_collections.ConfigDict({
        "num_head": 4,
        "orientation": "per_row",
        "gating": True,
        "key_dim": 64,
        "value_dim": 64,
    })

    def _build(subbatch_size):
        gc = ml_collections.ConfigDict({
            "subbatch_size": subbatch_size,
            "zero_init": False,
            "deterministic": True,
            "fast_kernels": True,
            "attention_backend": backend,
            "attention_chunk_size": 16,
            "use_remat": False,
            "bfloat16": True,
        })

        @hk.transform
        def mod(pair_act, pair_mask):
            return modules.TriangleAttention(c, gc)(pair_act, pair_mask)

        return mod

    # 48 = 1 full shard of 32 + 1 remainder shard of 16 (< 32)
    n_res = 48
    rng = jax.random.PRNGKey(11)
    pair_act = jax.random.normal(rng, (n_res, n_res, 64), dtype=jnp.bfloat16) * 0.25
    pair_mask = jnp.zeros((n_res, n_res), dtype=jnp.bfloat16).at[:40, :40].set(1.0)
    w_out = jax.random.normal(jax.random.PRNGKey(12), (n_res, n_res, 64), dtype=jnp.float32) * 0.05

    mod_full = _build(None)
    mod_sub = _build(32)
    with accel.fast_kernels_context(True):
        params = mod_full.init(rng, pair_act, pair_mask)

        def loss_full(x):
            y = mod_full.apply(params, rng, x, pair_mask)
            return jnp.sum(y.astype(jnp.float32) * w_out), y

        def loss_sub(x):
            y = mod_sub.apply(params, rng, x, pair_mask)
            return jnp.sum(y.astype(jnp.float32) * w_out), y

        (lf, yf), gf = jax.jit(jax.value_and_grad(loss_full, has_aux=True))(pair_act)
        (ls, ys), gs = jax.jit(jax.value_and_grad(loss_sub, has_aux=True))(pair_act)

    assert np.isfinite(float(ls))
    np.testing.assert_allclose(float(ls), float(lf), rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(np.asarray(ys, dtype=np.float32), np.asarray(yf, dtype=np.float32), rtol=2e-2, atol=2e-2)
    gf_np = np.asarray(gf, dtype=np.float64).ravel()
    gs_np = np.asarray(gs, dtype=np.float64).ravel()
    cos = float(np.dot(gf_np, gs_np) / (np.linalg.norm(gf_np) * np.linalg.norm(gs_np) + 1e-12))
    assert cos > 0.999, f"Remainder-shard gradient cosine diverged under {backend}: {cos}"


def test_triangle_attention_metal_route_untouched_by_sharded_dedup(monkeypatch):
    """Metal path under subbatching executes cleanly with exact parity to unchunked stock attention."""
    monkeypatch.setattr(accel._apple, "is_metal_backend", lambda: True)
    from bindcraft import _accel_metal

    monkeypatch.setattr(_accel_metal, "metal_attention_forward", lambda *a, **kw: None)
    monkeypatch.setattr(_accel_metal, "metal_layernorm_forward", lambda *a, **kw: None)

    c = ml_collections.ConfigDict({"num_head": 4, "orientation": "per_row", "gating": True, "key_dim": 32, "value_dim": 32})
    gc_sub = ml_collections.ConfigDict({
        "subbatch_size": 8, "zero_init": False, "deterministic": True,
        "fast_kernels": True, "attention_backend": "stock", "use_remat": False, "bfloat16": False,
    })
    gc_full = ml_collections.ConfigDict({**gc_sub, "subbatch_size": None})

    @hk.transform
    def run_sub(pair_act, pair_mask):
        return modules.TriangleAttention(c, gc_sub)(pair_act, pair_mask)

    @hk.transform
    def run_full(pair_act, pair_mask):
        return modules.TriangleAttention(c, gc_full)(pair_act, pair_mask)

    rng = jax.random.PRNGKey(13)
    pair_act = jax.random.normal(rng, (12, 12, 32), dtype=jnp.float32) * 0.2
    pair_mask = jnp.ones((12, 12), dtype=jnp.float32)
    with accel.fast_kernels_context(True), jax.default_matmul_precision("highest"):
        params = run_full.init(rng, pair_act, pair_mask)
        y_full = jax.jit(run_full.apply)(params, rng, pair_act, pair_mask)
        y_sub = jax.jit(run_sub.apply)(params, rng, pair_act, pair_mask)
    np.testing.assert_allclose(np.asarray(y_sub), np.asarray(y_full), rtol=1e-5, atol=1e-5)


def test_triangle_attention_real_metal_fused_qkvg_subbatch_parity():
    """On real Apple Silicon Metal, unstubbed fused-QKVG TriangleAttention matches unchunked under sharded_apply."""
    if not accel._apple.is_metal_backend():
        pytest.skip("requires Apple Silicon Metal backend")
    c = ml_collections.ConfigDict({"num_head": 4, "orientation": "per_row", "gating": True, "key_dim": 64, "value_dim": 64})
    gc_sub = ml_collections.ConfigDict({
        "subbatch_size": 16, "zero_init": False, "deterministic": True,
        "fast_kernels": True, "attention_backend": "chunked", "use_remat": False, "bfloat16": True,
    })
    gc_full = ml_collections.ConfigDict({**gc_sub, "subbatch_size": None})

    @hk.transform
    def run_sub(pair_act, pair_mask):
        return modules.TriangleAttention(c, gc_sub)(pair_act, pair_mask)

    @hk.transform
    def run_full(pair_act, pair_mask):
        return modules.TriangleAttention(c, gc_full)(pair_act, pair_mask)

    rng = jax.random.PRNGKey(29)
    pair_act = (jax.random.normal(rng, (24, 24, 64), dtype=jnp.float32) * 0.2).astype(jnp.bfloat16)
    pair_mask = jnp.ones((24, 24), dtype=jnp.bfloat16)
    with accel.fast_kernels_context(True):
        params = run_full.init(rng, pair_act, pair_mask)
        y_full = jax.jit(run_full.apply)(params, rng, pair_act, pair_mask)
        y_sub = jax.jit(run_sub.apply)(params, rng, pair_act, pair_mask)
    np.testing.assert_allclose(
        np.asarray(y_sub, dtype=np.float32),
        np.asarray(y_full, dtype=np.float32),
        rtol=2e-2,
        atol=2e-2,
    )
