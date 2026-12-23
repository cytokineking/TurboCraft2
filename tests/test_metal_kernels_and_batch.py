# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
"""Apple Silicon Metal kernel math, memory governor, T-batched Adam, and batched validation parity tests."""
from __future__ import annotations

import haiku as hk
import jax
import jax.numpy as jnp
import ml_collections
import numpy as np
import optax
import pytest

from bindcraft import (
    _accel_metal,
    _apple,
    _metal_alignment as align,
    _metal_batched_design as mbd,
    _metal_batched_val as mbv,
    _metal_dispatch_policy as policy,
    _metal_memory_policy as mem_policy,
)
from bindcraft.af import accel
from bindcraft.af.alphafold.model import modules
from bindcraft.protein import ATOM_INDEX, Protein, ResidueFlags

_GIB = 1 << 30
_MIB = 1 << 20


def _clear_metal_env(monkeypatch):
    for name in (
        "BC2_FAST_KERNELS",
        _accel_metal.ENV_EVO_POST_OP,
        "TC2_METAL_ALIGN_IMPL",
    ):
        monkeypatch.delenv(name, raising=False)


def _mock_metal(monkeypatch, caps: int = 0x3FF):
    monkeypatch.setattr(_apple, "is_metal_backend", lambda: True)
    monkeypatch.setattr(_accel_metal, "is_metal_backend", lambda: True)
    monkeypatch.setattr(_accel_metal, "metal_plugin_capabilities", lambda: caps)
    monkeypatch.setattr(_accel_metal, "nax_flash_attn_available", lambda: True)
    monkeypatch.setattr(_accel_metal, "memory_budget_bytes", lambda: 64 * _GIB)
    monkeypatch.setattr(_accel_metal, "system_memory_ceiling_bytes", lambda: 96 * _GIB)


def _jaxpr_ffi_calls(jaxpr):
    calls = []
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "ffi_call":
            target = str(eqn.params.get("target_name", ""))
            attrs = dict(eqn.params.get("attributes", ()) or ())
            if eqn.params.get("legacy_backend_config"):
                attrs["_legacy_backend_config"] = str(eqn.params["legacy_backend_config"])
                attrs["_api_version"] = int(eqn.params.get("custom_call_api_version", 4))
            calls.append((target, attrs))
        for val in eqn.params.values():
            if hasattr(val, "eqns"):
                calls.extend(_jaxpr_ffi_calls(val))
            elif hasattr(val, "jaxpr"):
                calls.extend(_jaxpr_ffi_calls(val.jaxpr))
    return calls


@pytest.mark.parametrize("gating", [True, False])
def test_msa_column_attention_nseq1_exact_fwd_and_grad_parity(gating, monkeypatch):
    _clear_metal_env(monkeypatch)
    policy.reset_active_metal_kernels()
    c = ml_collections.ConfigDict({"num_head": 4, "orientation": "per_column", "gating": gating, "key_dim": 32, "value_dim": 32})
    gc_stock = ml_collections.ConfigDict({"subbatch_size": None, "zero_init": False, "deterministic": True, "fast_kernels": False, "attention_backend": "stock", "use_remat": False, "bfloat16": False})
    gc_fast = ml_collections.ConfigDict({**gc_stock, "fast_kernels": True})
    ms = hk.transform(lambda a, m: modules.MSAColumnAttention(c, gc_stock)(a, m))
    mf = hk.transform(lambda a, m: modules.MSAColumnAttention(c, gc_fast)(a, m))
    rng = jax.random.PRNGKey(101)
    x = jax.random.normal(rng, (1, 13, 32), jnp.float32) * 0.3
    mask = jnp.ones((1, 13), jnp.float32).at[0, 9:].set(0.0)
    cot = jax.random.normal(jax.random.PRNGKey(202), (1, 13, 32), jnp.float32) * 0.2
    with jax.default_matmul_precision("highest"):
        params = mf.init(rng, x, mask)
        assert {"query_w", "key_w"} <= set(params["msa_column_attention/attention"])
        (_, ys), (gps, gxs) = jax.jit(jax.value_and_grad(lambda p, inp: (jnp.sum(ms.apply(p, rng, inp, mask) * cot), ms.apply(p, rng, inp, mask)), argnums=(0, 1), has_aux=True))(params, x)
        policy.reset_active_metal_kernels()
        with accel.fast_kernels_context(True):
            (_, yf), (gpf, gxf) = jax.jit(jax.value_and_grad(lambda p, inp: (jnp.sum(mf.apply(p, rng, inp, mask) * cot), mf.apply(p, rng, inp, mask)), argnums=(0, 1), has_aux=True))(params, x)
    assert policy.active_metal_kernels()["msacol_nseq1_collapse"] is True
    assert float(jnp.max(jnp.abs(yf - ys))) < 1e-6 and float(jnp.max(jnp.abs(gxf - gxs))) < 1e-6
    assert float(jnp.max(jnp.abs(gpf["msa_column_attention/attention"]["query_w"]))) == 0.0
    assert float(jnp.max(jnp.abs(gpf["msa_column_attention/attention"]["key_w"]))) == 0.0


def test_msa_column_global_nseq1_and_zero_templates(monkeypatch):
    _clear_metal_env(monkeypatch)
    c = ml_collections.ConfigDict({"num_head": 4, "orientation": "per_column", "gating": True, "key_dim": 32, "value_dim": 32})
    gc_s = ml_collections.ConfigDict({"subbatch_size": None, "zero_init": False, "deterministic": True, "fast_kernels": False, "attention_backend": "stock", "use_remat": False, "bfloat16": False})
    gc_f = ml_collections.ConfigDict({**gc_s, "fast_kernels": True})
    ms = hk.transform(lambda a, m: modules.MSAColumnGlobalAttention(c, gc_s)(a, m))
    mf = hk.transform(lambda a, m: modules.MSAColumnGlobalAttention(c, gc_f)(a, m))
    rng = jax.random.PRNGKey(21)
    x = jax.random.normal(rng, (1, 11, 32), jnp.float32) * 0.25
    m = jnp.ones((1, 11), jnp.float32).at[0, 8:].set(0.0)
    cot = jax.random.normal(jax.random.PRNGKey(22), (1, 11, 32), jnp.float32) * 0.2
    with jax.default_matmul_precision("highest"):
        params = mf.init(rng, x, m)
        (_, ys), (_, gxs) = jax.jit(jax.value_and_grad(lambda p, inp: (jnp.sum(ms.apply(p, rng, inp, m) * cot), ms.apply(p, rng, inp, m)), argnums=(0, 1), has_aux=True))(params, x)
        policy.reset_active_metal_kernels()
        with accel.fast_kernels_context(True):
            (_, yf), (_, gxf) = jax.jit(jax.value_and_grad(lambda p, inp: (jnp.sum(mf.apply(p, rng, inp, m) * cot), mf.apply(p, rng, inp, m)), argnums=(0, 1), has_aux=True))(params, x)
    assert policy.active_metal_kernels()["msacol_global_nseq1_collapse"] is True
    assert float(jnp.max(jnp.abs(yf - ys))) < 1e-6 and float(jnp.max(jnp.abs(gxf - gxs))) < 1e-6

    tc = ml_collections.ConfigDict({
        "enabled": True, "subbatch_size": 128, "backprop_dgram": False, "use_template_unit_vector": False,
        "dgram_features": {"min_bin": 3.25, "max_bin": 50.75, "num_bins": 39},
        "attention": {"num_head": 4, "gating": False, "key_dim": 16, "value_dim": 16},
        "template_pair_stack": {"num_block": 0, "triangle_attention_ending_node": {"value_dim": 16}},
    })
    gc_t = ml_collections.ConfigDict({"zero_init": True, "use_remat": False, "bfloat16": False})
    rt = hk.transform(lambda q_emb, tb, m2, mc: modules.TemplateEmbedding(tc, gc_t)(q_emb, tb, m2, mc, use_dropout=False))
    q_emb, m2 = jax.random.normal(rng, (6, 6, 16)), jnp.ones((6, 6))
    tb1 = {"template_mask": jnp.ones((1,)), "template_aatype": jnp.zeros((1, 6), jnp.int32), "template_pseudo_beta": jnp.zeros((1, 6, 3)), "template_pseudo_beta_mask": jnp.ones((1, 6)), "template_all_atom_mask": jnp.ones((1, 6, 37))}
    pt = rt.init(rng, q_emb, tb1, m2, m2)
    val, grad = jax.jit(jax.value_and_grad(lambda inp: jnp.sum(rt.apply(pt, rng, inp, jax.tree_util.tree_map(lambda a: a[:0], tb1), m2, m2))))(q_emb)
    assert float(val) == 0.0 and float(jnp.max(jnp.abs(grad))) == 0.0


def test_stock_eigh_vjp_nans_on_identity_while_metal_alignment_is_finite(monkeypatch):
    _clear_metal_env(monkeypatch)

    def _rot_from_quat(q):
        w, x, y, z = (q[..., i] for i in range(4))
        return jnp.stack([
            jnp.stack((w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)), -1),
            jnp.stack((2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)), -1),
            jnp.stack((2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z), -1),
        ], -2)

    stock_grad = jax.grad(lambda r: jnp.sum(_rot_from_quat(jnp.linalg.eigh(align.quaternion_matrix(r) / 3.0)[1][..., -1])))(jnp.eye(3))
    assert not bool(jnp.all(jnp.isfinite(stock_grad)))
    target = jnp.array([[1.0, 0.2, -0.3], [-0.2, 0.9, 0.1], [0.3, -0.1, 0.8]])

    def _safe_loss(r):
        return jnp.sum(jnp.square(_rot_from_quat(align.largest_eigenvector(align.quaternion_matrix(r) / 3.0)) - target))

    monkeypatch.setenv("TC2_METAL_ALIGN_IMPL", "eigh")
    ve, ge = jax.jit(jax.value_and_grad(_safe_loss))(jnp.eye(3))
    monkeypatch.setenv("TC2_METAL_ALIGN_IMPL", "jacobi")
    vj, gj = jax.jit(jax.value_and_grad(_safe_loss))(jnp.eye(3))
    assert bool(jnp.isfinite(ve)) and bool(jnp.all(jnp.isfinite(ge)))
    np.testing.assert_allclose(np.asarray(ve), np.asarray(vj), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(ge), np.asarray(gj), rtol=1e-4, atol=1e-4)

    # Degenerate (zero/collinear/planar) and near-degenerate clouds stay finite with det(R)=+1.
    monkeypatch.setenv("TC2_METAL_ALIGN_IMPL", "eigh")
    probe = jax.random.normal(jax.random.PRNGKey(41), (3, 3), dtype=jnp.float32)

    def _kabsch(coords):
        cc = coords - jnp.mean(coords, axis=0, keepdims=True)
        rot = align.rotation_from_covariance(cc.T @ cc)
        return jnp.sum(rot * probe), rot

    t = jnp.linspace(-2.0, 2.0, 10, dtype=jnp.float32)
    clouds = (
        jnp.zeros((8, 3), jnp.float32),
        jnp.stack([t, jnp.zeros_like(t), jnp.zeros_like(t)], axis=-1),
        jnp.concatenate([jax.random.normal(jax.random.PRNGKey(42), (12, 2), jnp.float32), jnp.zeros((12, 1), jnp.float32)], axis=-1),
    )
    for cloud in clouds:
        (vc, rc), gc = jax.jit(jax.value_and_grad(_kabsch, has_aux=True))(cloud)
        assert bool(jnp.isfinite(vc)) and bool(jnp.all(jnp.isfinite(gc)))
        np.testing.assert_allclose(float(jnp.linalg.det(rc)), 1.0, atol=1e-5)

    near_deg = jnp.diag(jnp.array([1.0, 1.0 - 2e-7, -1.0, -1.0], dtype=jnp.float32))
    g_nd = jax.grad(lambda m: jnp.sum(align.largest_eigenvector(m)))(near_deg)
    assert bool(jnp.all(jnp.isfinite(g_nd))) and float(jnp.max(jnp.abs(g_nd[:2, :]))) == 0.0
    np.testing.assert_allclose(np.asarray(g_nd[2:, 0]), np.array([0.5, 0.5]), atol=1e-6)


def test_dispatch_policy_caps_and_m5_nax_precedence(monkeypatch):
    _clear_metal_env(monkeypatch)
    monkeypatch.delenv(policy.ENV_SIMDGROUP_FLASH, raising=False)
    assert policy.select_flash_attention_policy(caps=0x1F, batch_size=64, seq_len=64, num_head=4, head_dim=32, gating=True, self_attn=True) == policy.FlashAttentionDecision(True, "nax", True, "nax_qkvg_d32")
    for sg_mode in ("auto", "1", "0"):
        monkeypatch.setenv(policy.ENV_SIMDGROUP_FLASH, sg_mode)
        d = policy.select_flash_attention_policy(caps=0x3F, batch_size=64, seq_len=64, num_head=4, head_dim=32, gating=True, self_attn=True)
        assert d.family == "nax" and d.use_qkvg is True
    monkeypatch.delenv(policy.ENV_SIMDGROUP_FLASH, raising=False)
    assert policy.select_flash_attention_policy(caps=0x35, batch_size=64, seq_len=64, num_head=4, head_dim=32, gating=True, self_attn=True) == policy.FlashAttentionDecision(True, "simdgroup", False, "simdgroup_base_d32")
    assert policy.select_flash_attention_policy(caps=0x3D, batch_size=64, seq_len=64, num_head=4, head_dim=32, gating=True, self_attn=True) == policy.FlashAttentionDecision(True, "simdgroup", True, "simdgroup_qkvg_d32")
    monkeypatch.setenv(policy.ENV_SIMDGROUP_FLASH, "0")
    d_off = policy.select_flash_attention_policy(caps=0x3D, batch_size=64, seq_len=64, num_head=4, head_dim=32, gating=True, self_attn=True)
    assert d_off.enabled is False and d_off.reason == "simdgroup_flash_disabled"


def test_evo_post_op_custom_vjp_and_pair_transition_hint_bf16(monkeypatch):
    _clear_metal_env(monkeypatch)
    _mock_metal(monkeypatch, caps=0x3FF)

    def _drop_fwd(residual, x, bias, rng_key, drop_rate, bcast_mode, has_bias):
        return residual + (x + (bias if has_bias else 0.0)) / jnp.where(drop_rate > 0, 0.5, 1.0)

    def _drop_bwd(dy, rng_key, drop_rate, bcast_mode, has_bias):
        return dy / jnp.where(drop_rate > 0, 0.5, 1.0)

    op_drop = _accel_metal.make_fused_drop_res_add_op(fwd_fn=_drop_fwd, bwd_fn=_drop_bwd)
    r = jnp.ones((3, 4, 8), jnp.float32)
    x = jnp.linspace(-0.5, 0.5, 96, dtype=jnp.float32).reshape(3, 4, 8)
    b = jnp.linspace(-0.1, 0.1, 8, dtype=jnp.float32)
    cot = jnp.linspace(0.1, 1.0, 96, dtype=jnp.float32).reshape(3, 4, 8)
    dr_g, dx_g, db_g = jax.grad(lambda rr, xx, bb: jnp.sum(op_drop(rr, xx, bb, jnp.array([1, 2], jnp.uint32), jnp.array([0.5]), 2, 1) * cot), argnums=(0, 1, 2))(r, x, b)
    np.testing.assert_allclose(np.asarray(dr_g), np.asarray(cot), atol=1e-6)
    np.testing.assert_allclose(np.asarray(dx_g), np.asarray(cot / 0.5), atol=1e-6)
    np.testing.assert_allclose(np.asarray(db_g), np.zeros_like(b), atol=0.0)

    xb = jnp.zeros((4, 4, 128), jnp.bfloat16)
    w1, b1 = jnp.zeros((128, 512), jnp.bfloat16), jnp.zeros((512,), jnp.bfloat16)
    w2, b2 = jnp.zeros((512, 128), jnp.bfloat16), jnp.zeros((128,), jnp.bfloat16)
    fwd_calls = _jaxpr_ffi_calls(jax.make_jaxpr(_accel_metal.metal_pair_transition_nax)(xb, w1, b1, w2, b2).jaxpr)
    assert fwd_calls[0][0] == "metaljax_pair_transition_fwd" and fwd_calls[0][1].get("_legacy_backend_config") == "need_mask=0"
    fb_calls = _jaxpr_ffi_calls(jax.make_jaxpr(jax.value_and_grad(lambda xx: jnp.sum(_accel_metal.metal_pair_transition_nax(xx, w1, b1, w2, b2).astype(jnp.float32))))(xb).jaxpr)
    assert [c[0] for c in fb_calls] == ["metaljax_pair_transition_fwd", "metaljax_pair_transition_bwd"]
    assert fb_calls[0][1].get("_legacy_backend_config") == "need_mask=1"


def test_memory_governor_reclaimable_and_vm_stat_parsing():
    snap = mem_policy.UnifiedMemorySnapshot(
        total_bytes=128 * _GIB, free_bytes=10 * _GIB, speculative_bytes=0, active_bytes=24 * _GIB,
        inactive_bytes=56 * _GIB, wired_bytes=6 * _GIB, purgeable_bytes=24 * _GIB,
        file_backed_bytes=32 * _GIB, anonymous_bytes=28 * _GIB, compressor_bytes=2 * _GIB,
        claimed_bytes=12 * _GIB, reclaimable_bytes=56 * _GIB, pressure_level=1, source="synthetic",
    )
    decision = mem_policy.compute_memory_budget(snap, env={}, self_footprint_bytes=0)
    ws_cap_mb = int(128.0 * 0.85 * 1024)
    assert decision.budget_bytes == (ws_cap_mb - 12 * 1024) * _MIB
    assert decision.snapshot.reclaimable_bytes == 56 * _GIB

    sample = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free: 1000000.\nPages active: 1500000.\nPages inactive: 1600000.\n"
        "Pages speculative: 10000.\nPages wired down: 400000.\nPages purgeable: 50000.\n"
        "File-backed pages: 1500000.\nAnonymous pages: 1600000.\nPages occupied by compressor: 300000.\n"
    )
    parsed = mem_policy._parse_vm_stat_output(sample, total_bytes=128 * _GIB, pressure_level=1)
    assert parsed is not None and parsed.free_bytes == 990000 * 16384 and parsed.reclaimable_bytes == 1550000 * 16384


def test_batched_optimizer_adam_parity_and_nan_isolation():
    b_opt = mbd.BatchedSequenceOptimizer(optax.adam(0.05), ("binder",), (9,), (jnp.float32,))
    k0, k1, g0, g1 = jax.random.split(jax.random.PRNGKey(5), 4)
    seq0, seq1 = jax.random.normal(k0, (9, 20)) * 0.1, jax.random.normal(k1, (9, 20)) * 0.1
    grad0_nan = jax.random.normal(g0, (9, 20)).at[2, 3].set(jnp.nan)
    grad1 = jax.random.normal(g1, (9, 20))
    dmask = {"binder": jnp.ones((9,), bool)}
    b_seqs = {"binder": jnp.stack([seq0, seq1], axis=0)}
    b_state = b_opt.init_state(b_seqs)
    out_seqs, out_state, valid_mask, grad_finite = b_opt.update(
        b_seqs, {"binder": jnp.stack([grad0_nan, grad1], axis=0)}, dmask, b_state,
        jnp.asarray([0.5, 0.7]), jnp.asarray([True, True]), 0.4, 1.0,
    )
    assert list(np.asarray(valid_mask)) == [False, True] and list(np.asarray(grad_finite)) == [False, True]
    np.testing.assert_array_equal(np.asarray(out_seqs["binder"][0]), np.asarray(seq0))
    for la, lb in zip(jax.tree_util.tree_leaves(out_state), jax.tree_util.tree_leaves(b_state)):
        np.testing.assert_array_equal(np.asarray(la[0]), np.asarray(lb[0]))

    s1_opt = mbd.BatchedSequenceOptimizer(optax.adam(0.05), ("binder",), (9,), (jnp.float32,))
    s1_out, s1_state, _, _ = s1_opt.update({"binder": seq1[None]}, {"binder": grad1[None]}, dmask, s1_opt.init_state({"binder": seq1[None]}), jnp.asarray([0.7]), jnp.asarray([True]), 0.4, 1.0)
    np.testing.assert_allclose(np.asarray(out_seqs["binder"][1]), np.asarray(s1_out["binder"][0]), atol=1e-6)
    for lb, l1 in zip(jax.tree_util.tree_leaves(out_state), jax.tree_util.tree_leaves(s1_state)):
        np.testing.assert_allclose(np.asarray(lb[1]), np.asarray(l1[0]), atol=1e-6)


def _make_metal_protein(seq_idx, *, flags: int, atoms_seed: int = 0, center=(0.0, 0.0, 0.0)) -> Protein:
    n = len(seq_idx)
    rng = np.random.default_rng(atoms_seed)
    atoms = np.zeros((n, len(ATOM_INDEX), 3), dtype=np.float32)
    mask = np.zeros((n, len(ATOM_INDEX)), dtype=bool)
    cx, cy, cz = center
    for i in range(n):
        base = np.array([cx + i * 1.5, cy + np.sin(i * 0.6) * 2.0, cz + np.cos(i * 0.6) * 2.0], np.float32)
        for nm, off in (("N", rng.normal(0, 0.05, 3)), ("CA", [1.2, 0.4, 0.2]), ("C", [2.4, -0.2, 0.1]), ("O", [2.7, -1.2, 0.4]), ("CB", [1.3, 1.5, -0.5])):
            atoms[i, ATOM_INDEX[nm]] = base + np.asarray(off, np.float32)
            mask[i, ATOM_INDEX[nm]] = True
    return Protein(jax.nn.one_hot(jnp.asarray(seq_idx, jnp.int32), 20, dtype=jnp.float16), jnp.asarray(atoms, jnp.float16), jnp.asarray(mask), jnp.full((n,), flags, jnp.uint8), jnp.arange(1, n + 1, dtype=jnp.int32))


def _make_batchable_model(*, dropout=False):
    params = {"model_1_ptm": {"scale": jnp.asarray(1.0), "bias": jnp.asarray(0.15)}, "model_2_ptm": {"scale": jnp.asarray(1.25), "bias": jnp.asarray(-0.08)}}

    class _M:
        def __init__(self):
            self.model_parameters = params
            self.model_families = {m: ("monomer", m) for m in params}
            self.length_bucket_size, self.target_pad_length, self.multi_chain_binders = 32, 0, ()
            self.num_recycle, self.target_flexibility, self.large_complex_initialization = 1, 0.0, False
            self.dropout, self.fast_kernels, self.is_validation, self.subbatch_size, self.attention_backend = dropout, True, True, None, "stock"
            self._key = jax.random.PRNGKey(42)
            self._param_tree_sigs = {m: ("sig", m) for m in params}
            self._compiled = {}

        def _device_call_key(self, compile_only):
            return jax.random.PRNGKey(0) if compile_only else self._key

        def _compiled_complex_prediction(self, m_name, pad_n, **kw):
            if (m_name, pad_n) not in self._compiled:
                def _fn(mp, k, seq, atoms, am, ri, ai, ei, ias, sm, fl, dr, sw, ohw, tmp, ls):
                    sc = jnp.sum(seq.astype(jnp.float32) * (jnp.arange(20, dtype=jnp.float32) / 20.0)[None, :], axis=-1) * mp["scale"] + mp["bias"]
                    eff = jnp.where(dr, sc + jax.random.normal(k, (pad_n,)) * 0.05, sc)
                    plddt = jax.nn.sigmoid(eff * 2.0) * sm
                    pos = (atoms.astype(jnp.float32) + jnp.broadcast_to(eff[:, None, None], (pad_n, 37, 3)) * 0.2 * am[:, :, None]).astype(jnp.float16)
                    ptm = jnp.sum(plddt * sm) / jnp.maximum(sm.sum(), 1.0)
                    return pos, am.astype(bool), {"plddt": plddt, "ptm": ptm, "iptm": jnp.clip(ptm * 0.92, 0.0, 1.0)}
                self._compiled[(m_name, pad_n)] = jax.jit(_fn)
            return self._compiled[(m_name, pad_n)]

        def _predict_complex(self, comp, m_name, sw=1.0, ohw=1.0, tmp=0.01, ls=2.0, dropout=None):
            cnames, clens, tlens, rc, pad_n, arrs = mbv._prepare_padded_prediction_inputs(self, comp, m_name)
            pos, mask, metrics = self._compiled_complex_prediction(m_name, pad_n)(
                self.model_parameters[m_name], self._device_call_key(False),
                arrs["sequence"], arrs["atoms"], arrs["atom_mask"], arrs["residue_index"], arrs["asym_id"],
                arrs["entity_id"], arrs["interface_asym_id"], arrs["seq_mask"], arrs["flags"],
                jnp.asarray(self.dropout if dropout is None else bool(dropout)), jnp.asarray(sw), jnp.asarray(ohw), jnp.asarray(tmp), jnp.asarray(ls),
            )
            return mbv._slice_batched_prediction_output(comp, cnames, clens, tlens, rc, pos, mask, metrics, fast_kernels=True, atoms=arrs["atoms"], atom_mask=arrs["atom_mask"], flags=arrs["flags"])

    return _M()


def test_batched_predict_parity_independent_keys_and_template_grouping():
    target_a = _make_metal_protein(np.arange(14) % 20, flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), atoms_seed=10, center=(5, 0, 0))
    target_b = _make_metal_protein(np.arange(14) % 20, flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), atoms_seed=11, center=(9, 1, 0))
    base_b = _make_metal_protein(np.arange(10) % 20, flags=int(ResidueFlags.DESIGN), atoms_seed=12)
    cpx = [{"binder": base_b.replace(sequence=jax.nn.one_hot(jnp.asarray((np.arange(10) + i * 2) % 20), 20, dtype=jnp.float16)), "target_complex": target_a} for i in range(4)]
    keys = [jax.random.PRNGKey(100 + i * 17) for i in range(4)]
    model = _make_batchable_model(dropout=True)
    refs = []
    for c, k in zip(cpx, keys):
        model._key = k
        refs.append(model._predict_complex(c, "model_1_ptm"))
    got = mbv.batched_predict_candidates(model, cpx, "model_1_ptm", batch_size=4, keys=keys)
    for r, g in zip(refs, got):
        np.testing.assert_allclose(np.asarray(g.metrics["plddt"], np.float32), np.asarray(r.metrics["plddt"], np.float32), atol=1e-5)

    pert_cpx = list(cpx)
    pert_cpx[2] = {"binder": base_b.replace(sequence=jax.nn.one_hot(jnp.asarray((np.arange(10) + 19) % 20), 20, dtype=jnp.float16)), "target_complex": target_a}
    pert_keys = list(keys); pert_keys[2] = jax.random.PRNGKey(9999)
    pert_got = mbv.batched_predict_candidates(model, pert_cpx, "model_1_ptm", batch_size=4, keys=pert_keys)
    for idx in (0, 1, 3):
        np.testing.assert_array_equal(np.asarray(pert_got[idx].metrics["plddt"]), np.asarray(got[idx].metrics["plddt"]))

    mixed = [cpx[0], {**cpx[1], "target_complex": target_b}, cpx[2]]
    mgot = mbv.batched_predict_candidates(_make_batchable_model(dropout=False), mixed, "model_1_ptm", batch_size=4)
    mref = [_make_batchable_model(dropout=False)._predict_complex(c, "model_1_ptm") for c in mixed]
    for r, g in zip(mref, mgot):
        np.testing.assert_allclose(np.asarray(g.metrics["plddt"], np.float32), np.asarray(r.metrics["plddt"], np.float32), atol=1e-5)
