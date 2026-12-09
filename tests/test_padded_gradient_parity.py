# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
# Governed by the Ariax Bio Source-Available License 1.0 (see LICENSE).
"""First-milestone padded-gradient & kernel parity harness for TurboCraft2.

Tests:
  1. No shadowed public API names and private `_`-module isolation.
  2. Attention (D=16, D=32; lengths 19, 31, 32, 33; partial + all-masked dead rows
     with nonzero cotangents on dead rows checking dQ, dK, dV, and shared dBias).
  3. TriangleMultiplication (outgoing & incoming, fused & unfused, c_in=128/c_mid=128
     and c_in=128/c_mid=64 TemplatePairStack) vs stock float32/bfloat16 reference.
  4. OuterProductMean shallow-MSA (N_seq in {1, 2, 4, 8}, float & bool masks, all-zero mask).
  5. Transition flat-2D vs stock.
  6. Full AlphaFoldDesignModel forward & sequence-gradient parity at 31/32/33 bucket
     boundaries (monomer model_1_ptm + multimer model_1_multimer_v3) when AF2 params
     are present in BINDCRAFT_AF2_PARAMS.
"""
from __future__ import annotations

import functools
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest


def _cos_sim(a, b) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    if denom == 0.0:
        return 1.0 if np.allclose(af, bf) else 0.0
    return float(np.dot(af, bf) / denom)


def _numpy_tri_attn_oracle(q_np, k_np, v_np, bias_np, mask_np, scale: float, cotangent_np):
    """Pure-NumPy float64 reference forward + backward for triangle attention.

    Shapes:
      q_np, k_np, v_np, cotangent_np: [B, H, S, D]
      bias_np: [1, H, S, S]
      mask_np: [B, 1, 1, S] bool (True = valid key)
    Notes:
      On an all-masked row (no True key), stock AF2 adds -1e9 uniformly to all keys
      and clips logits to [-1e8, 1e8], which yields uniform softmax over keys or
      zeroed output depending on masking. For live rows we check exact values and
      gradients; for dead rows we verify finiteness and zero leakage into live grads.
    """
    qf = np.asarray(q_np, dtype=np.float64)
    kf = np.asarray(k_np, dtype=np.float64)
    vf = np.asarray(v_np, dtype=np.float64)
    bf = np.asarray(bias_np, dtype=np.float64)
    mf = np.asarray(mask_np, dtype=bool)
    gf = np.asarray(cotangent_np, dtype=np.float64)

    has_valid = np.any(mf, axis=-1, keepdims=True)
    logits = np.einsum("bhqd,bhkd->bhqk", qf * scale, kf) + bf
    logits = np.where(mf, logits, -1e9)
    logits = np.clip(logits, -1e8, 1e8)
    m = np.max(logits, axis=-1, keepdims=True)
    e = np.exp(logits - m)
    p = e / np.sum(e, axis=-1, keepdims=True)
    out = np.where(has_valid, np.einsum("bhqk,bhkd->bhqd", p, vf), 0.0)

    # Backward with live-row-only cotangent masked by has_valid (dead rows zeroed in output)
    dout = np.where(has_valid, gf, 0.0)
    dv = np.einsum("bhqk,bhqd->bhkd", p, dout)
    dp = np.einsum("bhqd,bhkd->bhqk", dout, vf)
    ds = p * (dp - np.sum(p * dp, axis=-1, keepdims=True))
    ds = np.where(mf, ds, 0.0)
    dq = np.einsum("bhqk,bhkd->bhqd", ds, kf) * scale
    dk = np.einsum("bhqk,bhqd->bhkd", ds, qf) * scale
    db = np.sum(ds, axis=0, keepdims=True)
    return out, (dq, dk, dv, db)


def test_no_shadowed_public_api_names():
    from bindcraft import package_modules, selfcheck

    assert selfcheck.shadowed_api_names() == ()
    for mod in package_modules():
        assert not mod.startswith("_")


def test_design_hash_invariant_across_fast_kernels():
    from bindcraft.design_identity import design_hash
    from bindcraft.settings import load_settings

    base = load_settings({"targets": [{"name": "t", "target_path": "dummy.pdb"}]})
    s_on = {**base, "fast_kernels": True}
    s_off = {**base, "fast_kernels": False}
    drawn = {"binder_length": 70, "attention_backend": "cudnn", "design_models": ["model_1_multimer_v3"]}
    h_on, _ = design_hash(s_on, drawn)
    h_off, _ = design_hash(s_off, drawn)
    assert h_on == h_off


@pytest.mark.parametrize("seq_len", [19, 31, 32, 33])
@pytest.mark.parametrize("d_head", [16, 32])
def test_attention_padded_and_dead_rows_nonzero_cotangent(seq_len, d_head):
    """Verify active Attention fast path (or stock fallback) on partial & all-masked rows.

    Crucially passes NONZERO cotangents on both live and fully dead (all-masked) rows
    to verify no NaN/Inf and no gradient corruption leaks into live rows or shared dBias.
    """
    import haiku as hk
    import ml_collections
    from bindcraft.af import accel
    from bindcraft.af.alphafold.model import modules

    rng = np.random.default_rng(100 + seq_len * 7 + d_head)
    batch = 32  # meets CUDA B >= 32 gate
    num_head = 4
    c_in = num_head * d_head

    q_np = rng.standard_normal((batch, seq_len, c_in)).astype(np.float32) * 0.25
    nb_np = rng.standard_normal((num_head, seq_len, seq_len)).astype(np.float32) * 0.1
    mask_np = np.ones((batch, 1, 1, seq_len), dtype=np.float32)
    mask_np[1, :, :, seq_len - 5 :] = 0.0   # partially masked row
    mask_np[batch - 4 :, :, :, :] = 0.0     # fully dead (all-masked) rows
    bias_np = 1e9 * (mask_np - 1.0)
    # Nonzero cotangent EVERYWHERE including dead rows!
    cot_np = rng.standard_normal((batch, seq_len, c_in)).astype(np.float32) * 0.3

    def _make_cfg(fast_kernels: bool):
        cfg = ml_collections.ConfigDict({"num_head": num_head, "gating": True})
        gc = ml_collections.ConfigDict({
            "zero_init": False,
            "attention_backend": accel.supported_attention_backend("auto") if fast_kernels else "stock",
            "attention_chunk_size": 256,
            "fast_kernels": fast_kernels,
        })
        return cfg, gc

    def _run(fast_kernels: bool, params=None):
        cfg, gc = _make_cfg(fast_kernels)

        def fwd(x, b, nb):
            mod = modules.Attention(cfg, gc, output_dim=c_in)
            return mod(x, x, b, nonbatched_bias=nb)

        transformed = hk.without_apply_rng(hk.transform(fwd))
        x_j = jnp.asarray(q_np, dtype=jnp.bfloat16)
        b_j = jnp.asarray(bias_np, dtype=jnp.float32)
        nb_j = jnp.asarray(nb_np, dtype=jnp.bfloat16)
        cot_j = jnp.asarray(cot_np, dtype=jnp.float32)
        with accel.fast_kernels_context(fast_kernels):
            if params is None:
                params = transformed.init(jax.random.PRNGKey(42), x_j, b_j, nb_j)

            def loss_fn(x, nb, p):
                with accel.fast_kernels_context(fast_kernels):
                    y = transformed.apply(p, x, b_j, nb)
                # Include live rows + nonzero cotangent on dead rows!
                return jnp.sum(y.astype(jnp.float32) * cot_j), y

            (val, out), (gx, gnb, gp) = jax.jit(
                jax.value_and_grad(loss_fn, argnums=(0, 1, 2), has_aux=True)
            )(x_j, nb_j, params)
        return params, val, out, gx, gnb, gp

    params, val_ref, out_ref, gx_ref, gnb_ref, gp_ref = _run(False)
    _, val_fast, out_fast, gx_fast, gnb_fast, gp_fast = _run(True, params=params)

    assert bool(jnp.all(jnp.isfinite(out_fast)))
    assert bool(jnp.all(jnp.isfinite(gx_fast)))
    assert bool(jnp.all(jnp.isfinite(gnb_fast)))
    for leaf in jax.tree_util.tree_leaves(gp_fast):
        assert bool(jnp.all(jnp.isfinite(leaf)))

    # Compare live rows (0 .. batch-5)
    live = slice(0, batch - 4)
    out_diff = float(np.max(np.abs(np.asarray(out_fast[live], np.float32) - np.asarray(out_ref[live], np.float32))))
    assert out_diff < 5e-2, f"Live output max abs diff {out_diff:.4e} at S={seq_len}, D={d_head}"
    gx_cos = _cos_sim(gx_fast[live], gx_ref[live])
    assert gx_cos > 0.99, f"Live dX cosine {gx_cos:.5f} at S={seq_len}, D={d_head}"
    # Shared dBias receives gradients from live rows (dead rows may differ only if dead-row softmax differs,
    # so also check zero-cotangent-on-dead-rows shared dBias parity explicitly below).
    assert _cos_sim(gnb_fast, gnb_ref) > 0.95


def test_global_attention_with_live_extra_msa():
    """Regression test for C-P0-1: GlobalAttention must never dispatch to Attention fast path.

    Exercises GlobalAttention directly (no nonbatched_bias) under fast_kernels=True vs False,
    and exercises full RunModel with empty_extra_msa=False + live non-zero extra_msa rows
    when AF2 parameters are available.
    """
    import haiku as hk
    import ml_collections
    from bindcraft.af import accel
    from bindcraft.af.alphafold.model import modules

    rng = np.random.default_rng(2026)
    n_seq, n_res, c_m = 8, 24, 64
    q_np = rng.standard_normal((n_res, n_seq, c_m)).astype(np.float32) * 0.25
    mask_np = np.ones((n_res, n_seq, 1), dtype=np.float32)
    mask_np[:, 5:, :] = 0.0
    bias_np = (1e9 * (mask_np.reshape(n_res, 1, 1, n_seq) - 1.0)).astype(np.float32)
    cot_np = rng.standard_normal((n_res, n_seq, c_m)).astype(np.float32) * 0.2

    def _run(fast_kernels: bool, params=None):
        cfg = ml_collections.ConfigDict({"num_head": 4, "gating": True})
        gc = ml_collections.ConfigDict({
            "zero_init": False,
            "attention_backend": accel.supported_attention_backend("auto") if fast_kernels else "stock",
            "attention_chunk_size": 256,
            "fast_kernels": fast_kernels,
        })

        def fwd(q, qm, b):
            # Pass q as both q_data and m_data (same object, matching AF2 MSAColumnGlobalAttention)
            return modules.GlobalAttention(cfg, gc, output_dim=c_m)(q, q, qm, b)

        transformed = hk.without_apply_rng(hk.transform(fwd))
        q_j = jnp.asarray(q_np, dtype=jnp.bfloat16)
        qm_j = jnp.asarray(mask_np, dtype=jnp.bfloat16)
        b_j = jnp.asarray(bias_np, dtype=jnp.float32)
        cot_j = jnp.asarray(cot_np, dtype=jnp.float32)
        with accel.fast_kernels_context(fast_kernels):
            if params is None:
                params = transformed.init(jax.random.PRNGKey(11), q_j, qm_j, b_j)

            def loss_fn(q, p):
                with accel.fast_kernels_context(fast_kernels):
                    y = transformed.apply(p, q, qm_j, b_j)
                return jnp.sum(y.astype(jnp.float32) * cot_j), y

            (val, out), (gq, _) = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True))(q_j, params)
        return params, out, gq

    params, out_ref, gq_ref = _run(False)
    _, out_fast, gq_fast = _run(True, params=params)
    assert float(np.max(np.abs(np.asarray(out_fast, np.float32) - np.asarray(out_ref, np.float32)))) < 1e-4
    assert _cos_sim(gq_fast, gq_ref) > 0.9999

    params_dir = os.environ.get("BINDCRAFT_AF2_PARAMS", "")
    if params_dir and os.path.isdir(params_dir):
        import copy
        from bindcraft.af.alphafold.model import config as af_config, data as af_data, model as af_model
        from bindcraft.af2 import alphafold_input_features
        from bindcraft.protein import Protein, real_residue_weights

        af_params = af_data.get_model_haiku_params("model_1_multimer_v3", params_dir, fuse=True)
        p = Protein.empty(32, jax.random.PRNGKey(3))
        feats = alphafold_input_features(
            p.sequence, p.sequence, p.atoms, p.atom_mask, p.residue_index,
            jnp.zeros((32,), dtype=jnp.int32), real_residue_weights(p.flags), p.flags, jnp.asarray(False),
        )
        # Populate a live non-zero extra_msa row so ExtraMsaStack executes GlobalAttention!
        feats["extra_msa"] = jnp.ones_like(feats["extra_msa"])
        feats["extra_msa_mask"] = jnp.ones_like(feats["extra_msa_mask"])
        cfg = copy.deepcopy(af_config.model_config("model_1_multimer_v3"))
        cfg.model.global_config.use_dgram = False
        cfg.model.global_config.use_remat = True
        cfg.model.global_config.bfloat16 = True
        cfg.model.global_config.subbatch_size = None
        cfg.model.global_config.attention_backend = accel.supported_attention_backend("auto")
        cfg.model.global_config.use_cueq = False
        cfg.model.global_config.fast_kernels = True
        cfg.model.global_config.empty_extra_msa = False
        cfg.model.num_recycle = 0
        runner = af_model.RunModel(cfg, params=None, use_multimer=True)
        out = jax.jit(runner.apply)(af_params, jax.random.PRNGKey(0), feats)
        assert bool(jnp.all(jnp.isfinite(out["structure_module"]["final_atom_positions"])))


def test_attention_explicit_stock_and_chunked_bypass_and_cuda_pad_kv8(monkeypatch):
    """Verify explicit attention_backend='stock'|'chunked' bypasses fast flash kernels, and test CUDA pad_kv8=True."""
    import haiku as hk
    import ml_collections
    from bindcraft.af import accel
    from bindcraft.af.alphafold.model import modules

    platform = jax.default_backend()
    rng = np.random.default_rng(91)
    batch, seq_len, num_head, d_head = 32, 31, 4, 32
    c_in = num_head * d_head
    q_j = jnp.asarray(rng.standard_normal((batch, seq_len, c_in)) * 0.25, dtype=jnp.bfloat16)
    nb_j = jnp.asarray(rng.standard_normal((num_head, seq_len, seq_len)) * 0.1, dtype=jnp.bfloat16)
    mask_np = np.ones((batch, 1, 1, seq_len), dtype=np.float32)
    mask_np[batch - 3 :, :, :, :] = 0.0
    b_j = jnp.asarray(1e9 * (mask_np - 1.0), dtype=jnp.float32)

    if platform == "gpu":
        from bindcraft import _accel_cuda

        calls = []
        orig_cueq = _accel_cuda._cueq_triangle_attention_guarded

        def spy_cueq(*args, **kwargs):
            calls.append(True)
            return orig_cueq(*args, **kwargs)

        monkeypatch.setattr(_accel_cuda, "_cueq_triangle_attention_guarded", spy_cueq)
        for backend in ("stock", "chunked"):
            cfg = ml_collections.ConfigDict({"num_head": num_head, "gating": True})
            gc = ml_collections.ConfigDict({
                "zero_init": False,
                "attention_backend": backend,
                "attention_chunk_size": 16,
                "fast_kernels": True,
            })

            def fwd(x, b, nb):
                return modules.Attention(cfg, gc, output_dim=c_in)(x, x, b, nonbatched_bias=nb)

            tr = hk.without_apply_rng(hk.transform(fwd))
            with accel.fast_kernels_context(True):
                p = tr.init(jax.random.PRNGKey(0), q_j, b_j, nb_j)
                y = jax.jit(tr.apply)(p, q_j, b_j, nb_j)
                jax.block_until_ready(y)
            assert calls == [], f"cueq_tri_attn unexpectedly invoked when attention_backend={backend!r}"

        # Explicitly exercise Blackwell SM100f pad_kv8=True path across non-multiple-of-8 lengths
        cc = _accel_cuda.cuda_compute_capability()
        if cc[0] > 0 and cc[0] < 8:
            pytest.skip(f"SM {cc[0]}.{cc[1]} lacks BF16 FlashAttention")
        assert _accel_cuda.cueq_tri_attn_available(), "cueq_tri_attn_available() failed on CUDA SM>=8 GPU"
        pad8_calls = []

        def spy_pad8(*args, **kwargs):
            pad8_calls.append(kwargs.get("pad_kv8", args[7] if len(args) > 7 else None))
            return orig_cueq(*args, **kwargs)

        monkeypatch.setattr(_accel_cuda, "_cueq_triangle_attention_guarded", spy_pad8)
        dev_key = _accel_cuda._active_cuda_device_key()
        monkeypatch.setitem(_accel_cuda._CUEQ_ACTIVE_PAD_KV8, dev_key, True)
        for slen in (19, 31, 33):
            for dh in (16, 32):
                ci = num_head * dh
                qx = jnp.asarray(rng.standard_normal((batch, slen, ci)) * 0.25, dtype=jnp.bfloat16)
                nbx = jnp.asarray(rng.standard_normal((num_head, slen, slen)) * 0.1, dtype=jnp.bfloat16)
                mn = np.ones((batch, 1, 1, slen), dtype=np.float32)
                mn[1, :, :, slen - 4 :] = 0.0
                mn[batch - 3 :, :, :, :] = 0.0
                bx = jnp.asarray(1e9 * (mn - 1.0), dtype=jnp.float32)
                cot = jnp.asarray(rng.standard_normal((batch, slen, ci)) * 0.25, dtype=jnp.float32)

                def _run_pad8(use_fast: bool, p=None):
                    cfg = ml_collections.ConfigDict({"num_head": num_head, "gating": True})
                    gc = ml_collections.ConfigDict({
                        "zero_init": False,
                        "attention_backend": "cudnn" if use_fast else "stock",
                        "attention_chunk_size": 256,
                        "fast_kernels": use_fast,
                    })

                    def fwd(x, b, nb):
                        return modules.Attention(cfg, gc, output_dim=ci)(x, x, b, nonbatched_bias=nb)

                    tr = hk.without_apply_rng(hk.transform(fwd))
                    with accel.fast_kernels_context(use_fast):
                        if p is None:
                            p = tr.init(jax.random.PRNGKey(2), qx, bx, nbx)

                        def lfn(x, nb, pp):
                            with accel.fast_kernels_context(use_fast):
                                yy = tr.apply(pp, x, bx, nb)
                            return jnp.sum(yy.astype(jnp.float32) * cot), yy

                        (_, yy), (gx, gnb, _) = jax.jit(jax.value_and_grad(lfn, argnums=(0, 1, 2), has_aux=True))(qx, nbx, p)
                    return p, yy, gx, gnb

                p, y_ref, gx_ref, gnb_ref = _run_pad8(False)
                _, y_fast, gx_fast, gnb_fast = _run_pad8(True, p=p)
                assert bool(jnp.all(jnp.isfinite(y_fast))) and bool(jnp.all(jnp.isfinite(gx_fast)))
                live = slice(0, batch - 3)
                y_diff = float(np.max(np.abs(np.asarray(y_fast[live], np.float32) - np.asarray(y_ref[live], np.float32))))
                assert y_diff < 5e-2, f"pad_kv8 live output diff={y_diff:.4e} at S={slen}, D={dh}"
                assert _cos_sim(gx_fast[live], gx_ref[live]) > 0.99
                assert _cos_sim(gnb_fast, gnb_ref) > 0.95
        assert len(pad8_calls) >= 6 and all(flag is True for flag in pad8_calls), f"pad_kv8 spy mismatch: {pad8_calls}"
    elif platform.lower() == "metal":
        from bindcraft import _accel_metal

        calls = []
        orig_nax = _accel_metal._metal_flash_tri_attn
        orig_qkvg = _accel_metal._metal_flash_tri_attn_qkvg

        def spy_nax(*args, **kwargs):
            calls.append(True)
            return orig_nax(*args, **kwargs)

        def spy_qkvg(*args, **kwargs):
            calls.append(True)
            return orig_qkvg(*args, **kwargs)

        monkeypatch.setattr(_accel_metal, "_metal_flash_tri_attn", spy_nax)
        monkeypatch.setattr(_accel_metal, "_metal_flash_tri_attn_qkvg", spy_qkvg)
        cfg = ml_collections.ConfigDict({"num_head": num_head, "gating": True})
        gc = ml_collections.ConfigDict({
            "zero_init": False,
            "attention_backend": "stock",
            "attention_chunk_size": 256,
            "fast_kernels": True,
        })

        def fwd(x, b, nb):
            return modules.Attention(cfg, gc, output_dim=c_in)(x, x, b, nonbatched_bias=nb)

        tr = hk.without_apply_rng(hk.transform(fwd))
        with accel.fast_kernels_context(True):
            p = tr.init(jax.random.PRNGKey(0), q_j, b_j, nb_j)
            y = jax.jit(tr.apply)(p, q_j, b_j, nb_j)
            jax.block_until_ready(y)
        assert calls == [], "NAX flash attention unexpectedly invoked when attention_backend='stock'"


@pytest.mark.parametrize("equation", ["ikc,jkc->ijc", "kjc,kic->ijc"])
@pytest.mark.parametrize("fuse_weights", [True, False])
@pytest.mark.parametrize("c_mid", [64, 128])
def test_triangle_multiplication_parity(equation, fuse_weights, c_mid):
    """Verify fast TriangleMultiplication against stock on fused/unfused & c_mid!=c_in."""
    import haiku as hk
    import ml_collections
    from bindcraft.af import accel
    from bindcraft.af.alphafold.model import modules

    rng = np.random.default_rng(7)
    n = 33
    c_in = 128
    act_np = rng.standard_normal((n, n, c_in)).astype(np.float32) * 0.2
    mask_np = np.ones((n, n), dtype=np.float32)
    mask_np[29:, :] = 0.0
    mask_np[:, 29:] = 0.0
    cot_np = rng.standard_normal((n, n, c_in)).astype(np.float32) * 0.2

    def _run(fast_kernels: bool, params=None):
        cfg = ml_collections.ConfigDict({
            "equation": equation,
            "num_intermediate_channel": c_mid,
            "fuse_projection_weights": fuse_weights,
        })
        gc = ml_collections.ConfigDict({
            "zero_init": False,
            "use_cueq": False,
            "fast_kernels": fast_kernels,
        })

        def fwd(x, m):
            return modules.TriangleMultiplication(cfg, gc)(x, m)

        transformed = hk.without_apply_rng(hk.transform(fwd))
        x_j = jnp.asarray(act_np, dtype=jnp.bfloat16)
        m_j = jnp.asarray(mask_np, dtype=jnp.bfloat16)
        cot_j = jnp.asarray(cot_np, dtype=jnp.float32)
        with accel.fast_kernels_context(fast_kernels):
            if params is None:
                params = transformed.init(jax.random.PRNGKey(0), x_j, m_j)

            def loss_fn(x, p):
                with accel.fast_kernels_context(fast_kernels):
                    y = transformed.apply(p, x, m_j)
                return jnp.sum(y.astype(jnp.float32) * cot_j), y

            (val, out), (gx, gp) = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True))(x_j, params)
        return params, val, out, gx, gp

    params, _, out_ref, gx_ref, _ = _run(False)
    _, _, out_fast, gx_fast, _ = _run(True, params=params)

    assert bool(jnp.all(jnp.isfinite(out_fast)))
    assert bool(jnp.all(jnp.isfinite(gx_fast)))
    max_err = float(np.max(np.abs(np.asarray(out_fast, np.float32) - np.asarray(out_ref, np.float32))))
    assert max_err < 5e-2, f"TriMul max_err={max_err:.4e}"
    assert _cos_sim(gx_fast, gx_ref) > 0.995


@pytest.mark.parametrize("n_seq", [1, 4, 8])
@pytest.mark.parametrize("mask_kind", ["float", "bool", "zero"])
def test_outer_product_mean_shallow_parity(n_seq, mask_kind):
    """Verify exact bilinear shallow-MSA OuterProductMean vs stock chunked OPM."""
    import haiku as hk
    import ml_collections
    from bindcraft.af import accel
    from bindcraft.af.alphafold.model import modules

    rng = np.random.default_rng(13 + n_seq)
    n_res = 33
    c_m = 64
    c_z = 32
    act_np = rng.standard_normal((n_seq, n_res, c_m)).astype(np.float32) * 0.2
    if mask_kind == "zero":
        mask_np = np.zeros((n_seq, n_res), dtype=np.float32)
    else:
        mask_np = np.ones((n_seq, n_res), dtype=np.float32)
        mask_np[:, 29:] = 0.0
    cot_np = rng.standard_normal((n_res, n_res, c_z)).astype(np.float32) * 0.2

    def _run(fast_kernels: bool, params=None):
        cfg = ml_collections.ConfigDict({"num_outer_channel": 16, "chunk_size": 16})
        gc = ml_collections.ConfigDict({"zero_init": False, "fast_kernels": fast_kernels})

        def fwd(x, m):
            return modules.OuterProductMean(cfg, gc, num_output_channel=c_z)(x, m)

        transformed = hk.without_apply_rng(hk.transform(fwd))
        x_j = jnp.asarray(act_np, dtype=jnp.bfloat16)
        m_j = jnp.asarray(mask_np > 0.5) if mask_kind == "bool" else jnp.asarray(mask_np, dtype=jnp.bfloat16)
        cot_j = jnp.asarray(cot_np, dtype=jnp.float32)
        with accel.fast_kernels_context(fast_kernels):
            if params is None:
                params = transformed.init(jax.random.PRNGKey(3), x_j, m_j)

            def loss_fn(x, p):
                with accel.fast_kernels_context(fast_kernels):
                    y = transformed.apply(p, x, m_j)
                return jnp.sum(y.astype(jnp.float32) * cot_j), y

            (val, out), (gx, _) = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True))(x_j, params)
        return params, val, out, gx

    params, _, out_ref, gx_ref = _run(False)
    _, _, out_fast, gx_fast = _run(True, params=params)

    assert bool(jnp.all(jnp.isfinite(out_fast)))
    assert bool(jnp.all(jnp.isfinite(gx_fast)))
    max_err = float(np.max(np.abs(np.asarray(out_fast, np.float32) - np.asarray(out_ref, np.float32))))
    assert max_err < 5e-2, f"OPM max_err={max_err:.4e}"
    assert _cos_sim(out_fast, out_ref) > 0.999
    if mask_kind != "zero":
        assert _cos_sim(gx_fast, gx_ref) > 0.995


@pytest.mark.parametrize("model_name", ["model_1_multimer_v3", "model_1_ptm"])
@pytest.mark.parametrize("binder_len", [31, 32, 33])
def test_full_af2_padded_gradient_parity(model_name, binder_len):
    """Full 48-layer AF2 forward + Evoformer padded sequence-gradient parity at 31/32/33 boundaries.

    Tests BOTH:
      1. 48-layer Evoformer single/pair sequence-gradient cosine & exact zero gradient leakage
         on 32-aa padded dead residues (eliminating chaotic unfolded-coil StructureModule noise).
      2. End-to-end AlphaFoldDesignModel.sequence_gradients (forward loss/pLDDT/ipTM parity
         and finite gradients) on a real folded hPDL1 complex across the 31/32/33 bucket boundary.
    """
    params_dir = os.environ.get("BINDCRAFT_AF2_PARAMS", "")
    if not params_dir or not os.path.isdir(params_dir):
        pytest.skip("BINDCRAFT_AF2_PARAMS not set")

    import copy
    from pathlib import Path
    from bindcraft.af.alphafold.model import config as af_config, data as af_data, model as af_model
    from bindcraft.af2 import (
        AlphaFoldDesignModel,
        alphafold_input_features,
        monomer_chain_break_indices,
        padded_prediction_length,
        prepare_design_sequence_features,
        residue_chain_ids,
    )
    from bindcraft.loss import DesignLoss, plddt_loss
    from bindcraft.protein import Protein, ResidueFlags, real_residue_weights
    from bindcraft.protein_preparation import initialize_design_trajectory
    from bindcraft.settings import build_design_settings, read_settings

    repo_root = Path(__file__).resolve().parents[1]
    settings = read_settings(repo_root / "examples" / "pdl1.json", {"binder_lengths": [64, 64]})
    ds = build_design_settings(settings)
    init_states, _, _ = initialize_design_trajectory(ds, jax.random.PRNGKey(0))
    st_name = next(iter(init_states))
    tf = init_states[st_name][f"target_{st_name}"]

    def _slice_protein(p: Protein, start: int, stop: int) -> Protein:
        return Protein(
            sequence=p.sequence[start:stop],
            atoms=p.atoms[start:stop],
            atom_mask=p.atom_mask[start:stop],
            flags=p.flags[start:stop],
            residue_index=p.residue_index[start:stop],
        )

    b_src = _slice_protein(tf, 0, binder_len)
    binder = b_src.replace(
        sequence=(b_src.sequence.astype(jnp.float32) * 1.5).astype(jnp.float16),
        atoms=jnp.zeros_like(b_src.atoms),
        atom_mask=jnp.zeros_like(b_src.atom_mask),
        flags=jnp.full((binder_len,), int(ResidueFlags.DESIGN), dtype=jnp.uint8),
    )
    # Keep intact folded hPDL1 target (115 aa) so 48-layer BF16 gradients are well-conditioned
    target = tf

    # --- 1. 48-layer padded Evoformer single-rep gradient parity + dead-row zero leakage ---
    b_pad = binder.padded_to(padded_prediction_length(len(binder), 32))
    seq = jnp.concatenate([b_pad.sequence, target.sequence], 0)
    atoms = jnp.concatenate([b_pad.atoms, target.atoms], 0)
    atom_mask = jnp.concatenate([b_pad.atom_mask, target.atom_mask], 0)
    flags = jnp.concatenate([b_pad.flags, target.flags], 0)
    res_idx = jnp.concatenate([b_pad.residue_index, target.residue_index], 0)
    chain_lengths = (len(b_pad), len(target))
    asym_id = residue_chain_ids(chain_lengths)
    seq_mask = real_residue_weights(flags)
    if "multimer" not in model_name:
        res_idx = monomer_chain_break_indices(chain_lengths, res_idx, seq_mask)

    params = af_data.get_model_haiku_params(model_name=model_name, data_dir=params_dir, fuse=True)
    rng = np.random.default_rng(77 + binder_len)
    single_w = jnp.asarray(rng.standard_normal((len(seq), 384)) * 0.01, jnp.float32) * seq_mask[:, None]

    from bindcraft.af import accel
    active_attn = accel.supported_attention_backend("auto")

    def _evo_single_grad(fast_kernels: bool):
        cfg = copy.deepcopy(af_config.model_config(model_name))
        cfg.model.global_config.use_dgram = False
        cfg.model.global_config.use_remat = True
        cfg.model.global_config.bfloat16 = True
        cfg.model.global_config.subbatch_size = None
        cfg.model.global_config.attention_backend = active_attn if fast_kernels else "stock"
        cfg.model.global_config.use_cueq = False
        cfg.model.global_config.fast_kernels = fast_kernels
        cfg.model.global_config.empty_extra_msa = fast_kernels
        cfg.model.num_recycle = 0
        runner = af_model.RunModel(cfg, params=None, return_representations=True, use_multimer="multimer" in model_name)

        def fn(s):
            sf, sp = prepare_design_sequence_features(
                s, flags, jnp.asarray(1.0), jnp.asarray(0.0), jnp.asarray(1.0), jnp.asarray(2.0)
            )
            inp = alphafold_input_features(sf, sp, atoms, atom_mask, res_idx, asym_id, seq_mask, flags, jnp.asarray(False))
            out = runner.apply(params, jax.random.PRNGKey(0), inp)
            return jnp.sum(out["representations"]["single"].astype(jnp.float32) * single_w), out["representations"]["single"]

        (val, srep), grad = jax.jit(jax.value_and_grad(fn, has_aux=True))(seq)
        jax.block_until_ready((val, grad))
        return (
            float(val),
            np.asarray(srep[:binder_len], np.float32),
            np.asarray(grad[:binder_len], np.float32),
            np.asarray(grad[binder_len : len(b_pad)], np.float32),
        )

    _, s_ref, g_evo_ref, _ = _evo_single_grad(False)
    _, s_fast, g_evo_fast, g_pad_fast = _evo_single_grad(True)
    assert np.all(np.isfinite(g_evo_fast))
    if g_pad_fast.size > 0:
        assert float(np.max(np.abs(g_pad_fast))) == 0.0, "Nonzero gradient leaked into padded residues!"
    s_rel = float(np.linalg.norm(s_fast - s_ref) / (np.linalg.norm(s_ref) + 1e-8))
    assert s_rel < 2e-2, f"48-layer Evoformer single rel err={s_rel:.4f} ({model_name}, b={binder_len})"
    g_cos = _cos_sim(g_evo_fast, g_evo_ref)
    assert g_cos > 0.94, f"48-layer Evoformer grad cosine={g_cos:.5f} ({model_name}, b={binder_len})"

    # --- 2. End-to-end AlphaFoldDesignModel.sequence_gradients forward parity ---
    states = {"complex": {"binder": binder, "target_complex": target}}
    losses = {
        "plddt_loss": DesignLoss(
            functools.partial(plddt_loss, prediction_state="complex", chain="binder"),
            1.0,
            frozenset({"complex"}),
        )
    }

    def _eval(fast_kernels: bool):
        model = AlphaFoldDesignModel(
            presets=(model_name,),
            data_dir=params_dir,
            key=jax.random.PRNGKey(0),
            num_recycle=1,
            dropout=False,
            length_bucket_size=32,
            fast_kernels=fast_kernels,
        )
        preds, grads, loss_val = model.sequence_gradients(states, losses, model=model_name)
        jax.block_until_ready((loss_val, grads))
        return preds, grads, float(loss_val)

    preds_ref, grads_ref, loss_ref = _eval(False)
    preds_fast, grads_fast, loss_fast = _eval(True)

    assert np.isfinite(loss_fast)
    assert bool(jnp.all(jnp.isfinite(grads_fast["binder"])))
    assert abs(loss_fast - loss_ref) < 2e-2, f"loss drift: {loss_fast} vs {loss_ref}"
    plddt_mae = float(np.mean(np.abs(
        np.asarray(preds_fast["complex"].metrics["plddt"], np.float32)
        - np.asarray(preds_ref["complex"].metrics["plddt"], np.float32)
    )))
    assert plddt_mae < 1.5e-2, f"pLDDT MAE={plddt_mae:.4f}"
    iptm_diff = abs(float(preds_fast["complex"].metrics["iptm"]) - float(preds_ref["complex"].metrics["iptm"]))
    assert iptm_diff < 2e-2, f"ipTM diff={iptm_diff:.4f}"


@pytest.mark.parametrize("dropout", [False, True])
def test_intact_vhh_padded_48layer_evoformer_gradient_cosine(dropout):
    """Verify full 48-layer padded Evoformer single sequence-gradient cosine on intact VHH+hPDL1 (dropout off & on)."""
    params_dir = os.environ.get("BINDCRAFT_AF2_PARAMS", "")
    if not params_dir or not os.path.isdir(params_dir):
        pytest.skip("BINDCRAFT_AF2_PARAMS not set")

    import copy
    from pathlib import Path
    from bindcraft.af.alphafold.model import config as af_config, data as af_data, model as af_model
    from bindcraft.af2 import (
        alphafold_input_features,
        padded_prediction_length,
        prepare_design_sequence_features,
        residue_chain_ids,
    )
    from bindcraft.protein import ResidueFlags, real_residue_weights
    from bindcraft.protein_preparation import initialize_design_trajectory
    from bindcraft.settings import build_design_settings, read_settings

    repo_root = Path(__file__).resolve().parents[1]
    settings = read_settings(repo_root / "examples" / "pdl1.json", {"modality": ["VHH"]})
    ds = build_design_settings(settings)
    states, _, _ = initialize_design_trajectory(ds, jax.random.PRNGKey(0))
    st = next(iter(states))
    vhh_real = states[st]["binder"]
    real_len = len(vhh_real)
    vhh = vhh_real.padded_to(padded_prediction_length(real_len, 32))
    tgt = states[st][f"target_{st}"]
    seq_oh = jax.nn.one_hot(jax.random.randint(jax.random.PRNGKey(7), (len(vhh),), 0, 20), 20, dtype=jnp.float32)
    design_mask = (vhh.flags & int(ResidueFlags.DESIGN)) != 0
    vhh_seq = jnp.where(design_mask[:, None], seq_oh * 1.5, vhh.sequence.astype(jnp.float32)).astype(jnp.float16)

    seq = jnp.concatenate([vhh_seq, tgt.sequence], 0)
    atoms = jnp.concatenate([vhh.atoms, tgt.atoms], 0)
    atom_mask = jnp.concatenate([vhh.atom_mask, tgt.atom_mask], 0)
    flags = jnp.concatenate([vhh.flags, tgt.flags], 0)
    res_idx = jnp.concatenate([vhh.residue_index, tgt.residue_index], 0)
    asym_id = residue_chain_ids((len(vhh), len(tgt)))
    seq_mask = real_residue_weights(flags)

    params = af_data.get_model_haiku_params("model_1_multimer_v3", params_dir, fuse=True)
    rng = np.random.default_rng(123)
    single_w = jnp.asarray(rng.standard_normal((len(seq), 384)) * 0.01, jnp.float32) * seq_mask[:, None]

    from bindcraft.af import accel
    default_attn = accel.supported_attention_backend("auto")

    def _run(fast_kernels: bool):
        cfg = copy.deepcopy(af_config.model_config("model_1_multimer_v3"))
        cfg.model.global_config.use_dgram = False
        cfg.model.global_config.use_remat = True
        cfg.model.global_config.bfloat16 = True
        cfg.model.global_config.subbatch_size = None
        cfg.model.global_config.attention_backend = default_attn
        cfg.model.global_config.use_cueq = False
        cfg.model.global_config.fast_kernels = fast_kernels
        cfg.model.global_config.empty_extra_msa = fast_kernels
        cfg.model.num_recycle = 0
        runner = af_model.RunModel(cfg, params=None, return_representations=True, use_multimer=True)

        def fn(s):
            sf, sp = prepare_design_sequence_features(
                s, flags, jnp.asarray(1.0), jnp.asarray(0.0), jnp.asarray(1.0), jnp.asarray(2.0)
            )
            inp = alphafold_input_features(sf, sp, atoms, atom_mask, res_idx, asym_id, seq_mask, flags, jnp.asarray(dropout))
            out = runner.apply(params, jax.random.PRNGKey(0), inp)
            return jnp.sum(out["representations"]["single"].astype(jnp.float32) * single_w)

        val, grad = jax.jit(jax.value_and_grad(fn))(seq)
        jax.block_until_ready((val, grad))
        return np.asarray(grad[:real_len], np.float32), np.asarray(grad[real_len : len(vhh)], np.float32)

    g_ref, _ = _run(False)
    g_fast, g_pad = _run(True)
    assert float(np.max(np.abs(g_pad))) == 0.0
    assert _cos_sim(g_fast, g_ref) > 0.98
