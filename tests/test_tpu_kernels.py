# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Cloud TPU model rematerialization parity across forward, gradient and batched calls."""
from __future__ import annotations

import copy

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bindcraft.af.alphafold.model import config as af_config, modules, prng


@pytest.mark.slow
def test_tpu_remat_policies_fwd_bwd_parity_and_vmap():
    def _build(model_name, policy_name, num_layers=2):
        # Multimer configs are shared. Each transform needs its own remat policy.
        cfg = copy.deepcopy(af_config.model_config(model_name))
        gc = cfg.model.global_config
        gc.use_remat = gc.bfloat16 = gc.fast_kernels = gc.deterministic = True
        gc.subbatch_size, gc.attention_backend, gc.tpu_remat_policy = None, "pallas", policy_name
        evo_cfg = cfg.model.embeddings_and_evoformer.evoformer

        def _fn(msa, pair, mm, pm):
            it = modules.EvoformerIteration(evo_cfg, gc, is_extra_msa=False, name="evoformer_iteration")
            def _step(x):
                act, s = x
                s, sub = s.split()
                return (it(act, {"msa": mm, "pair": pm}, safe_key=sub, use_dropout=False), s)

            out, _ = modules._run_evoformer_layer_stack(num_layers, _step, ({"msa": msa, "pair": pair}, prng.SafeKey(jax.random.PRNGKey(0))), gc)
            return jnp.sum(out["pair"].astype(jnp.float32)) + jnp.sum(out["msa"].astype(jnp.float32))

        return hk.without_apply_rng(hk.transform(_fn))

    rng = np.random.default_rng(42)
    msa = jnp.asarray(rng.standard_normal((2, 16, 256)), jnp.bfloat16)
    pair = jnp.asarray(rng.standard_normal((16, 16, 128)), jnp.bfloat16)
    mm, pm = jnp.ones((2, 16), jnp.bfloat16), jnp.ones((16, 16), jnp.bfloat16)
    tr_ref = _build("model_1_multimer_v3", "block", 2)
    params = tr_ref.init(jax.random.PRNGKey(1), msa, pair, mm, pm)
    vr, (gmr, gpr) = jax.value_and_grad(lambda m, p: tr_ref.apply(params, m, p, mm, pm), argnums=(0, 1))(msa, pair)
    tr_sp = _build("model_1_multimer_v3", "save_pallas", 2)
    vs, (gms, gps) = jax.value_and_grad(lambda m, p: tr_sp.apply(params, m, p, mm, pm), argnums=(0, 1))(msa, pair)
    assert abs(float(vs) - float(vr)) < 1e-4
    np.testing.assert_allclose(np.asarray(gms, np.float32), np.asarray(gmr, np.float32), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(gps, np.float32), np.asarray(gpr, np.float32), atol=1e-5, rtol=1e-5)

    # Also verify batched vmap parity for save_pallas vs block remat
    msa_b = jnp.stack([msa, msa * jnp.bfloat16(0.5)], axis=0)
    pair_b = jnp.stack([pair, pair * jnp.bfloat16(0.5)], axis=0)
    v_vr, (g_vmr, g_vpr) = jax.value_and_grad(lambda mb, pb: jnp.sum(jax.vmap(lambda m, p: tr_ref.apply(params, m, p, mm, pm))(mb, pb)), argnums=(0, 1))(msa_b, pair_b)
    v_vs, (g_vms, g_vps) = jax.value_and_grad(lambda mb, pb: jnp.sum(jax.vmap(lambda m, p: tr_sp.apply(params, m, p, mm, pm))(mb, pb)), argnums=(0, 1))(msa_b, pair_b)
    assert abs(float(v_vs) - float(v_vr)) < 1e-4
    np.testing.assert_allclose(np.asarray(g_vms, np.float32), np.asarray(g_vmr, np.float32), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(g_vps, np.float32), np.asarray(g_vpr, np.float32), atol=1e-5, rtol=1e-5)
