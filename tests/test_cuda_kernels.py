# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""CUDA kernel numerical parity, BF16 weight residency, selective remat, SM90 TriAttn, and kv_perm tests."""
from __future__ import annotations

import copy
import functools

import haiku as hk
import jax
import jax.numpy as jnp
import ml_collections
import numpy as np
import pytest

from bindcraft import _gpu_memory
from bindcraft.af import cuda_fallback, accel
from bindcraft._engine import cuda as cuda_engine, metal as metal_engine
from bindcraft.af.alphafold.model import config as af_config, data as af_data, modules, prng, remat_policy, utils as af_utils
from bindcraft.model_weights import alphafold_parameter_file, alphafold_parameters
from tests.conftest import assert_zero_cross_lane_leakage, cos_sim

EXPECTED_PER_MODEL_SAVED_BYTES = 180_774_912


def _mock_cuda(monkeypatch, *, cc=(9, 0), vram_gib=70.19):
    monkeypatch.setattr(metal_engine, "is_metal_backend", lambda: False)
    monkeypatch.setattr(cuda_engine, "is_cuda_backend", lambda: True)
    monkeypatch.setattr(cuda_engine, "cuda_compute_capability", lambda: cc)
    monkeypatch.setattr(_gpu_memory, "effective_cuda_vram_gib", lambda: vram_gib)


def test_evoformer_forward_bit_exact_with_bf16_resident_weights():
    cfg = ml_collections.ConfigDict({
        "msa_row_attention_with_pair_bias": {"dropout_rate": 0.0, "gating": True, "num_head": 2, "orientation": "per_row", "shared_dropout": True},
        "msa_column_attention": {"dropout_rate": 0.0, "gating": True, "num_head": 2, "orientation": "per_column", "shared_dropout": True},
        "msa_transition": {"dropout_rate": 0.0, "num_intermediate_factor": 2, "orientation": "per_row", "shared_dropout": True},
        "outer_product_mean": {"first": True, "chunk_size": 16, "dropout_rate": 0.0, "num_outer_channel": 4, "orientation": "per_row", "shared_dropout": True},
        "triangle_attention_starting_node": {"dropout_rate": 0.0, "gating": True, "num_head": 2, "orientation": "per_row", "shared_dropout": True},
        "triangle_attention_ending_node": {"dropout_rate": 0.0, "gating": True, "num_head": 2, "orientation": "per_column", "shared_dropout": True},
        "triangle_multiplication_outgoing": {"dropout_rate": 0.0, "equation": "ikc,jkc->ijc", "num_intermediate_channel": 8, "orientation": "per_row", "shared_dropout": True, "fuse_projection_weights": True},
        "triangle_multiplication_incoming": {"dropout_rate": 0.0, "equation": "kjc,kic->ijc", "num_intermediate_channel": 8, "orientation": "per_row", "shared_dropout": True, "fuse_projection_weights": True},
        "pair_transition": {"dropout_rate": 0.0, "num_intermediate_factor": 2, "orientation": "per_row", "shared_dropout": True},
    })
    gc = ml_collections.ConfigDict({"bfloat16": True, "bfloat16_output": False, "subbatch_size": None, "use_remat": False, "zero_init": False, "fast_kernels": False})

    def _run_evo(activations, masks):
        with hk.experimental.name_scope("alphafold/alphafold_iteration/evoformer"):
            with af_utils.bfloat16_context():
                return modules.EvoformerIteration(cfg, gc, is_extra_msa=False, name="evoformer_iteration")(activations, masks, use_dropout=jnp.array(False))

    tr = hk.transform(_run_evo)
    rng = np.random.default_rng(7)
    acts = {"msa": jnp.asarray(rng.standard_normal((3, 5, 8)) * 0.2, jnp.bfloat16), "pair": jnp.asarray(rng.standard_normal((5, 5, 8)) * 0.2, jnp.bfloat16)}
    masks = {"msa": jnp.ones((3, 5), jnp.bfloat16), "pair": jnp.ones((5, 5), jnp.bfloat16)}
    fp32_params = tr.init(jax.random.PRNGKey(0), acts, masks)
    bf16_params = {
        s: {
            n: (v.astype(jnp.bfloat16) if af_utils.is_bf16_resident_param(s, n, v) else v)
            for n, v in m.items()
        }
        for s, m in fp32_params.items()
    }
    saved = sum(
        int(fp32_params[s][n].nbytes) - int(bf16_params[s][n].nbytes)
        for s in fp32_params for n in fp32_params[s]
        if af_utils.is_bf16_resident_param(s, n, fp32_params[s][n])
    )
    assert saved > 0
    out_fp32, out_bf16 = tr.apply(fp32_params, jax.random.PRNGKey(1), acts, masks), tr.apply(bf16_params, jax.random.PRNGKey(1), acts, masks)
    for k in ("msa", "pair"):
        assert np.array_equal(np.asarray(out_fp32[k].view(jnp.uint16)), np.asarray(out_bf16[k].view(jnp.uint16)))


def test_real_cached_af2_weights_if_present():
    params_dir = alphafold_parameters(download=False)
    if not params_dir or alphafold_parameter_file(params_dir, "model_1_multimer_v3") is None:
        pytest.skip("model_1_multimer_v3 not present in local AF2 cache")
    fp32 = af_data.get_model_haiku_params("model_1_multimer_v3", params_dir, fuse=True, bf16_residency=False)
    bf16 = af_data.get_model_haiku_params("model_1_multimer_v3", params_dir, fuse=True, bf16_residency=True)
    saved = 0
    for s in fp32:
        for n in fp32[s]:
            if af_utils.is_bf16_resident_param(s, n, fp32[s][n]):
                assert bf16[s][n].dtype == jnp.bfloat16
                saved += int(fp32[s][n].nbytes) - int(bf16[s][n].nbytes)
            else:
                assert bf16[s][n].dtype == fp32[s][n].dtype
    assert saved == EXPECTED_PER_MODEL_SAVED_BYTES


@pytest.mark.parametrize("d_head", [32, 16])
def test_guarded_sm90_fwd_bwd_parity_and_dead_row_isolation(d_head):
    rng = np.random.default_rng(100 + d_head)
    bsz, s_len, n_heads, n_valid = 6, 24, 4, 4
    scale = float(d_head) ** (-0.5)
    q = jnp.asarray(rng.standard_normal((bsz, s_len, n_heads, d_head)) * 0.25, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((bsz, s_len, n_heads, d_head)) * 0.25, jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((bsz, s_len, n_heads, d_head)) * 0.25, jnp.bfloat16)
    b = jnp.asarray(rng.standard_normal((1, n_heads, s_len, s_len)) * 0.15, jnp.bfloat16)
    mask_np = np.zeros((bsz, s_len), bool)
    mask_np[0, :], mask_np[1, : s_len - 5], mask_np[2, : s_len - 9], mask_np[3, :1] = True, True, True, True
    mask_j = jnp.asarray(mask_np)
    w_np = rng.standard_normal((bsz, s_len, n_heads, d_head)).astype(np.float32) * 0.5
    w_live = jnp.asarray(np.where(np.arange(bsz)[:, None, None, None] < n_valid, w_np, 0.0), jnp.float32)

    def _loss(qq, kk, vv, bb, cot):
        out = cuda_fallback._cudnn_sm90_triangle_attention_guarded(qq, kk, vv, bb, mask_j, scale=scale, implementation="xla")
        return jnp.sum(out.astype(jnp.float32) * cot), out

    (lv, out), (dq, dk, dv, db) = jax.jit(jax.value_and_grad(_loss, argnums=(0, 1, 2, 3), has_aux=True))(q, k, v, b, jnp.asarray(w_np))
    (_, _), (dql, dkl, dvl, dbl) = jax.jit(jax.value_and_grad(_loss, argnums=(0, 1, 2, 3), has_aux=True))(q, k, v, b, w_live)
    assert all(float(np.max(np.abs(np.asarray(x[n_valid:], np.float32)))) == 0.0 for x in (out, dq, dk, dv))
    assert all(float(np.max(np.abs(np.asarray(a - c, np.float32)))) == 0.0 for a, c in ((db, dbl), (dq, dql), (dk, dkl), (dv, dvl)))
    ref_y, ref_o, (rq, rk, rv, rb) = cuda_fallback._numpy_tri_attn_ref(
        np.transpose(np.asarray(q, np.float32), (0, 2, 1, 3)),
        np.transpose(np.asarray(k, np.float32), (0, 2, 1, 3)),
        np.transpose(np.asarray(v, np.float32), (0, 2, 1, 3)),
        np.asarray(b, np.float32), mask_np[:, None, None, :], scale=scale, w_loss=np.transpose(w_np, (0, 2, 1, 3)),
    )
    assert abs(float(lv) - ref_y) <= max(2e-2, 5e-2 * abs(ref_y))
    assert cos_sim(np.transpose(np.asarray(out, np.float32), (0, 2, 1, 3)), ref_o) > 0.999
    assert cos_sim(np.transpose(np.asarray(dq, np.float32), (0, 2, 1, 3)), rq) > 0.998
    assert cos_sim(np.asarray(db, np.float32), rb) > 0.998


def test_kv_perm_3part_vmap_zero_leak_isolation(monkeypatch):
    _mock_cuda(monkeypatch, cc=(9, 0), vram_gib=70.19)
    monkeypatch.setenv("BC2_CUDA_SM90_CUDNN_TRI_ATTN", "1")
    cuda_fallback._make_sm90_cudnn_tri_attn_op.cache_clear()
    t_lanes, bsz, s_len, n_heads, d_head = 3, 4, 16, 4, 16
    scale = float(d_head) ** (-0.5)
    rng = np.random.default_rng(2027)
    q = jnp.asarray(rng.standard_normal((t_lanes, bsz, s_len, n_heads, d_head)) * 0.25, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((t_lanes, bsz, s_len, n_heads, d_head)) * 0.25, jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((t_lanes, bsz, s_len, n_heads, d_head)) * 0.25, jnp.bfloat16)
    b = jnp.asarray(rng.standard_normal((t_lanes, 1, n_heads, s_len, s_len)) * 0.15, jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((t_lanes, bsz, s_len, n_heads, d_head)) * 0.4, jnp.float32)
    m_lanes = np.zeros((t_lanes, s_len), bool)
    m_lanes[0] = np.array([1] * 4 + [0] * 3 + [1] * 7 + [0] * 2, bool)
    m_lanes[1] = np.array([0] * 2 + [1] * 6 + [0] * 4 + [1] * 4, bool)
    perms = jnp.asarray(np.stack([cuda_fallback.analyze_prefix_or_kv_perm(m_lanes[0])[2], cuda_fallback.analyze_prefix_or_kv_perm(m_lanes[1])[2], np.arange(s_len, dtype=np.int32)]), jnp.int32)
    masks = jnp.asarray((m_lanes[:, :, None] & m_lanes[:, None, :])[:, :bsz, :])

    def _lane(qi, ki, vi, bi, mi, pi):
        return cuda_fallback._cudnn_sm90_triangle_attention_guarded(
            qi, jnp.take(ki, pi, axis=1, unique_indices=True), jnp.take(vi, pi, axis=1, unique_indices=True),
            jnp.take(bi, pi, axis=-1, unique_indices=True), jnp.take(mi, pi, axis=1), scale=scale, implementation="xla",
        )

    def _bfwd(inp):
        return jax.vmap(_lane)(*inp[:6])

    def _bgrad(inp):
        out = _bfwd(inp)
        qq, kk, vv, bb, mm, pp, ww = inp
        gs = jax.grad(lambda q_, k_, v_, b_: jnp.sum(_bfwd((q_, k_, v_, b_, mm, pp, ww)).astype(jnp.float32) * ww), argnums=(0, 1, 2, 3))(qq, kk, vv, bb)
        return out, (*gs, jnp.zeros_like(mm, jnp.float32), jnp.zeros_like(pp, jnp.float32), jnp.zeros_like(ww))

    res = assert_zero_cross_lane_leakage(_bgrad, (q, k, v, b, masks, perms, w), batched_fwd_fn=_bfwd)
    assert res["other_lane_ct"] == 0.0
    out, (dq, dk, dv, db, _, _, _) = _bgrad((q, k, v, b, masks, perms, w))
    assert all(float(np.max(np.abs(np.asarray(x[2], np.float32)))) == 0.0 for x in (out, dq, dk, dv, db))
    # Verify lane-0 kv_perm compacted output & gradients match uncompacted FP64 reference on gapped mask.
    _, ref_o0, (rq0, _, _, rb0) = cuda_fallback._numpy_tri_attn_ref(
        np.transpose(np.asarray(q[0], np.float32), (0, 2, 1, 3)),
        np.transpose(np.asarray(k[0], np.float32), (0, 2, 1, 3)),
        np.transpose(np.asarray(v[0], np.float32), (0, 2, 1, 3)),
        np.asarray(b[0], np.float32), np.asarray(masks[0], bool)[:, None, None, :], scale=scale,
        w_loss=np.transpose(np.asarray(w[0], np.float32), (0, 2, 1, 3)),
    )
    assert cos_sim(np.transpose(np.asarray(out[0], np.float32), (0, 2, 1, 3)), ref_o0) > 0.999
    assert cos_sim(np.transpose(np.asarray(dq[0], np.float32), (0, 2, 1, 3)), rq0) > 0.998
    assert cos_sim(np.asarray(db[0], np.float32), rb0) > 0.998


@pytest.mark.slow
@pytest.mark.parametrize("multimer", [False, True])
@pytest.mark.usefixtures("simulated_acceleration")
def test_selective_remat_forward_and_gradient_parity_all_modes(multimer):
    cfg = copy.deepcopy(af_config.model_config("model_1_multimer_v3" if multimer else "model_1_ptm"))
    gc = cfg.model.global_config
    gc.use_remat, gc.fast_kernels, gc.bfloat16, gc.bfloat16_output, gc.subbatch_size, gc.zero_init, gc.use_dgram, gc.validation_mode = True, True, False, False, None, False, False, False
    ec = cfg.model.embeddings_and_evoformer
    ec.evoformer_num_block, ec.extra_msa_stack_num_block, ec.msa_channel, ec.pair_channel, ec.seq_channel, ec.extra_msa_channel = 6, 2, 16, 16, 16, 12
    ec.template.enabled = ec.recycle_features = False
    evo = ec.evoformer
    evo.msa_row_attention_with_pair_bias.num_head = evo.msa_column_attention.num_head = evo.triangle_attention_starting_node.num_head = evo.triangle_attention_ending_node.num_head = 2
    evo.msa_transition.num_intermediate_factor = evo.pair_transition.num_intermediate_factor = 2
    evo.outer_product_mean.num_outer_channel = 8
    evo.triangle_multiplication_outgoing.num_intermediate_channel = evo.triangle_multiplication_incoming.num_intermediate_channel = 16

    def _build(mode, tail=None):
        def _fwd(msa, pair, mm, pm, use_dropout=False):
            it = modules.EvoformerIteration(ec.evoformer, gc, is_extra_msa=False, name="evoformer_iteration")
            sk = prng.SafeKey(jax.random.PRNGKey(123))

            def _step(x):
                act, s = x
                s, sub = s.split()
                return (it(activations=act, masks={"msa": mm, "pair": pm}, safe_key=sub, use_dropout=use_dropout), s)

            # CPU has no CUDA budget. Give this tiny parity fixture enough
            # space so split/submod are exercised instead of falling back.
            mo, zo, _ = remat_policy.run_evoformer_stack(
                _step, ec.evoformer_num_block, msa, pair, sk, global_config=gc,
                mode_override=mode, tail_blocks_override=tail, vram_gib=24.0,
            )
            return mo, zo
        return hk.transform(_fwd)

    rng = np.random.default_rng(19 if not multimer else 23)
    msa, pair = jnp.asarray(rng.standard_normal((3, 8, 16)), jnp.float32), jnp.asarray(rng.standard_normal((8, 8, 16)), jnp.float32)
    mm, pm = jnp.ones((3, 8), jnp.float32), jnp.ones((8, 8), jnp.float32)
    wm, wp = jnp.asarray(rng.standard_normal(msa.shape), jnp.float32), jnp.asarray(rng.standard_normal(pair.shape), jnp.float32)
    ref = _build("full")
    params = ref.init(jax.random.PRNGKey(0), msa, pair, mm, pm)
    key = jax.random.PRNGKey(99)

    def _loss(r, p, m, z):
        mo, zo = r.apply(p, key, m, z, mm, pm, use_dropout=True)
        return jnp.mean(mo * wm) + jnp.mean(zo * wp), (mo, zo)

    (_, (mr, zr)), (gpr, gmr, gzr) = jax.value_and_grad(functools.partial(_loss, ref), argnums=(0, 1, 2), has_aux=True)(params, msa, pair)
    tol = 2.5e-4 if jax.devices()[0].platform == "gpu" else 1e-5
    for mode, tail in (("save_cueq_attn", 6), ("split", 3), ("submod", 3), ("nested_submod", None)):
        (_, (mo, zo)), (gp, gm, gz) = jax.value_and_grad(functools.partial(_loss, _build(mode, tail)), argnums=(0, 1, 2), has_aux=True)(params, msa, pair)
        assert float(jnp.max(jnp.abs(mo - mr))) < tol and float(jnp.max(jnp.abs(zo - zr))) < tol
        assert float(jnp.max(jnp.abs(gm - gmr))) < tol and float(jnp.max(jnp.abs(gz - gzr))) < tol
        for a, b in zip(jax.tree_util.tree_leaves(gp), jax.tree_util.tree_leaves(gpr)):
            assert float(jnp.max(jnp.abs(a - b))) < tol

    # Verify selective remat modes + stride2 + save_pair_only + prevent_cse=False.
    def _build_opts(mode, tail=None, prevent_cse=True):
        def _fwd(msa, pair, mm, pm, use_dropout=False):
            it = modules.EvoformerIteration(ec.evoformer, gc, is_extra_msa=False, name="evoformer_iteration")
            sk = prng.SafeKey(jax.random.PRNGKey(123))

            def _step(x):
                act, s = x
                s, sub = s.split()
                return (it(activations=act, masks={"msa": mm, "pair": pm}, safe_key=sub, use_dropout=use_dropout), s)

            mo, zo, _ = remat_policy.run_evoformer_stack(
                _step, ec.evoformer_num_block, msa, pair, sk,
                global_config=gc, mode_override=mode, tail_blocks_override=tail,
                prevent_cse_override=prevent_cse, vram_safe_override=False,
            )
            return mo, zo
        return hk.transform(_fwd)

    new_modes = (
        ("layer_stride2", None, False),
        ("save_pair_only", None, False),
        ("full", None, False),
        ("save_cueq_attn", 6, False),
        ("submod", 3, False),
    )
    for mode, tail, cse in new_modes:
        (_, (mo, zo)), (gp, gm, gz) = jax.value_and_grad(functools.partial(_loss, _build_opts(mode, tail, cse)), argnums=(0, 1, 2), has_aux=True)(params, msa, pair)
        assert float(jnp.max(jnp.abs(mo - mr))) < tol and float(jnp.max(jnp.abs(zo - zr))) < tol
        assert float(jnp.max(jnp.abs(gm - gmr))) < tol and float(jnp.max(jnp.abs(gz - gzr))) < tol
        for a, b in zip(jax.tree_util.tree_leaves(gp), jax.tree_util.tree_leaves(gpr)):
            assert float(jnp.max(jnp.abs(a - b))) < tol


def test_alternating_layer_stack_matches_stock_even_and_odd():
    from bindcraft.af.alphafold.model import layer_stack

    for count in (4, 5):
        def _build(use_alt):
            def _fwd(x):
                def _step(z, sk):
                    sk, sub = sk.split()
                    w = hk.get_parameter("w", (8, 8), jnp.float32, init=hk.initializers.RandomNormal(0.2))
                    b = hk.get_parameter("b", (8,), jnp.float32, init=hk.initializers.Constant(0.0))
                    keep = jax.random.bernoulli(sub.get(), 0.7, z.shape).astype(z.dtype)
                    return (jnp.tanh(z @ w + b) * keep, sk)
                sk0 = prng.SafeKey(jax.random.PRNGKey(7))
                if use_alt:
                    fn = layer_stack.alternating_layer_stack(
                        count,
                        even_wrapper=functools.partial(hk.remat, prevent_cse=False),
                        odd_wrapper=functools.partial(hk.remat, prevent_cse=True),
                        name="alt_test",
                    )(_step)
                else:
                    fn = layer_stack.layer_stack(count, name="alt_test")(_step)
                out, _ = fn(x, sk0)
                return out
            return hk.transform(_fwd)

        x0 = jnp.linspace(-0.5, 0.5, 8, dtype=jnp.float32)
        stock = _build(False)
        alt = _build(True)
        params = stock.init(jax.random.PRNGKey(11), x0)
        alt_params = alt.init(jax.random.PRNGKey(11), x0)
        assert jax.tree_util.tree_structure(params) == jax.tree_util.tree_structure(alt_params)
        for p1, p2 in zip(jax.tree_util.tree_leaves(params), jax.tree_util.tree_leaves(alt_params)):
            assert p1.shape == p2.shape and np.allclose(np.asarray(p1), np.asarray(p2), atol=1e-6)

        key = jax.random.PRNGKey(42)
        def _loss(mod, p, x):
            return jnp.sum(mod.apply(p, key, x) ** 2)

        v_s, (gp_s, gx_s) = jax.value_and_grad(functools.partial(_loss, stock), argnums=(0, 1))(params, x0)
        v_a, (gp_a, gx_a) = jax.value_and_grad(functools.partial(_loss, alt), argnums=(0, 1))(params, x0)
        assert float(jnp.abs(v_s - v_a)) < 1e-6
        assert float(jnp.max(jnp.abs(gx_s - gx_a))) < 1e-6
        for g1, g2 in zip(jax.tree_util.tree_leaves(gp_s), jax.tree_util.tree_leaves(gp_a)):
            assert float(jnp.max(jnp.abs(g1 - g2))) < 1e-6


@pytest.mark.usefixtures("simulated_acceleration")
def test_remat_env_mode_and_cache_identity(monkeypatch):
    from bindcraft import af2

    for k in (
        "BC2_CUDA_REMAT_MODE",
        "BC2_CUDA_REMAT_TAIL_BLOCKS",
        "BC2_CUDA_REMAT_PREVENT_CSE",
        "BC2_CUDA_REMAT_VRAM_SAFE",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(cuda_engine, "is_cuda_backend", lambda: True)

    assert remat_policy.read_remat_mode_env() == ("", None)
    d0 = remat_policy.describe_remat_policy(n_res=256)
    assert d0["mode"] == "full" and d0["env_source"] == "default" and d0["prevent_cse"] is False

    monkeypatch.setenv("BC2_CUDA_REMAT_MODE", "save_cueq_attn")
    monkeypatch.setenv("BC2_CUDA_REMAT_TAIL_BLOCKS", "24")
    assert remat_policy.read_remat_mode_env() == ("save_cueq_attn", "BC2_CUDA_REMAT_MODE")
    da = remat_policy.describe_remat_policy(n_res=256)
    assert da["mode"] == "save_cueq_attn" and da["tail_blocks"] == 24 and da["rematted_blocks"] == 24 and da["env_source"] == "BC2_CUDA_REMAT_MODE"

    stub = object.__new__(af2.AlphaFoldDesignModel)
    stub.use_remat = True
    stub._cuda_kernel_env_identity = lambda: ()
    id_mode = stub._grad_remat_identity()

    monkeypatch.setenv("BC2_CUDA_REMAT_TAIL_BLOCKS", "48")
    id_t48 = stub._grad_remat_identity()
    monkeypatch.setenv("BC2_CUDA_REMAT_PREVENT_CSE", "1")
    id_cse = stub._grad_remat_identity()
    monkeypatch.setenv("BC2_CUDA_REMAT_VRAM_SAFE", "0")
    id_novs = stub._grad_remat_identity()
    assert id_mode != id_t48 and id_t48 != id_cse and id_cse != id_novs
    d_nc = remat_policy.describe_remat_policy(n_res=256)
    assert d_nc["prevent_cse"] is True and d_nc["tail_blocks"] == 48 and d_nc["rematted_blocks"] == 0 and d_nc["vram_safe"] is False


@pytest.mark.parametrize("cc,bucket", [((8, 0), 32), ((8, 6), 32), ((8, 9), 32),
                                        ((9, 0), 8), ((12, 0), 16), ((12, 1), 16)])
@pytest.mark.usefixtures("simulated_acceleration")
def test_cuda_campaign_defaults_and_explicit_overrides(monkeypatch, cc, bucket):
    from bindcraft import af2, trajectory

    _mock_cuda(monkeypatch, cc=cc)
    for name in ("BC2_CUDA_AF2_LENGTH_BUCKET", "BC2_CUDA_ASYNC_STEP", "BC2_CUDA_REMAT_MODE",
                 "BC2_CUDA_FOLDJET_CMDBUF"):
        monkeypatch.delenv(name, raising=False)
    assert af2.af2_length_bucket({}) == bucket
    expected_varlen = 32 if cc == (9, 0) else bucket
    assert af2.af2_length_bucket({"binder_lengths": [60, 90]}) == expected_varlen
    assert af2.af2_length_bucket({"mutate_positions": "A52-57(5-7),A100-114(3-25)"}) == expected_varlen
    assert af2.af2_length_bucket({"length_bucket_size": 32}) == af2.campaign_length_bucket({}) == 32
    assert trajectory.cuda_async_step_enabled()
    assert remat_policy.resolve_remat_mode(use_remat=True, n_res=256) == "full"
    assert remat_policy.resolve_remat_mode(use_remat=True, n_res=464) == ("layer_stride2" if cc == (9, 0) else "full")

    monkeypatch.setenv("BC2_CUDA_AF2_LENGTH_BUCKET", "8")
    assert af2.af2_length_bucket({}) == 8
    assert af2.af2_length_bucket({"binder_lengths": [60, 90]}) == 8
    monkeypatch.setenv("BC2_CUDA_ASYNC_STEP", "0")
    assert not trajectory.cuda_async_step_enabled()


@pytest.mark.usefixtures("simulated_acceleration")
def test_hopper_remat_boundaries_and_headroom(monkeypatch):
    _mock_cuda(monkeypatch)
    for n, expected in [(200, "full"), (208, "full"), (320, "full"), (321, "layer_stride2"),
                        (599, "layer_stride2"), (600, "full")]:
        policy = remat_policy.describe_remat_policy(n)
        assert policy["effective_mode"] == expected
        assert remat_policy.resolve_remat_mode(use_remat=True, n_res=n, vram_gib=5) == "full"
    monkeypatch.setenv("BC2_CUDA_REMAT_MODE", "full")
    assert remat_policy.resolve_remat_mode(use_remat=True, n_res=464) == "full"


@pytest.mark.usefixtures("simulated_acceleration")
def test_blackwell_model_switches(monkeypatch):
    _mock_cuda(monkeypatch, cc=(12, 0))
    assert not accel.opm_fast_enabled()
    assert accel.fast_ipa_ijh_mode() == "einsum"
    for key, enabled in [("MSACOL2_OPT", accel.msacol2_opt_enabled),
                         ("FAST_IPA", accel.fast_ipa_enabled),
                         ("REC0_BB_ONLY", accel.rec0_bb_only_enabled)]:
        assert enabled()
        monkeypatch.setenv("BC2_CUDA_" + key, "0")
        assert not enabled()
