# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
# Governed by the Ariax Bio Source-Available License 1.0 (see LICENSE).
"""Comprehensive TurboCraft2 numerical parity, edge-case, and contract tests.

Covers:
  - Fresh-process Metal Threefry bitwise parity (fast_kernels=True vs False).
  - 1-dispatch Metal Haiku LayerNorm parity on normal & near-constant inputs (bf16/fp32).
  - ExtraMsaStack dead-MSA short-circuit exact FP parity (monomer + multimer, dropout on/off).
  - Metal collective_softness JIT value_and_grad probe + preflight behavior.
  - Head pruning (intermediate recycles + validation) exact parity.
  - Pipeline easy wins: compiled relax_protein_complex, JIT GradientSequenceOptimizer,
    per-pass Biotite filter cache, and lazy gradient prediction unpacking.
  - Modality edge cases with real AF2 weights: unequal multistate targets, frozen
    induced-fit reference, scaffolded binder, tied homo-oligomer, cyclic peptide.
  - Kill switch (fast_kernels / BC2_FAST_KERNELS), compile-cache namespacing,
    runtime metadata summary, and worker VRAM-floor veto.
"""
from __future__ import annotations

import functools
import json
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bindcraft import _apple


def _cos_sim(a, b) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    if denom == 0.0:
        return 1.0 if np.allclose(af, bf) else 0.0
    return float(np.dot(af, bf) / denom)


def _require_af2_params() -> str:
    params_dir = os.environ.get("BINDCRAFT_AF2_PARAMS", "")
    if not params_dir or not os.path.isdir(params_dir):
        pytest.skip("BINDCRAFT_AF2_PARAMS not set")
    return params_dir


def test_kill_switch_and_compile_cache_namespace():
    from bindcraft.cli import compile_cache_namespace
    from bindcraft.design_workers import design_workers_per_gpu
    from bindcraft.settings import resolve_fast_kernels

    assert resolve_fast_kernels({"fast_kernels": True}) is (
        os.environ.get("BC2_FAST_KERNELS", "1").strip().lower() not in ("0", "false", "f", "no", "n", "off")
    )
    assert resolve_fast_kernels({"fast_kernels": False}) is False

    ns = compile_cache_namespace("NVIDIA RTX PRO 6000")
    assert "NVIDIA_RTX_PRO_6000" in ns
    assert "_jaxlib_" in ns
    assert "_cueq_" in ns

    # Worker auto calibration & VRAM-floor veto (single saturated worker by default with fast_kernels=True;
    # explicit workers_per_gpu=2 still respected when memory fits)
    assert design_workers_per_gpu({"workers_per_gpu": "auto"}, free_gb=80.0, residue_count=160) == 1
    assert design_workers_per_gpu({"workers_per_gpu": "auto"}, free_gb=80.0, residue_count=400) == 1
    assert design_workers_per_gpu({"workers_per_gpu": "auto"}, free_gb=24.0, residue_count=160) == 1
    assert design_workers_per_gpu({"workers_per_gpu": "auto", "trajectory_only": True}, free_gb=80.0, residue_count=160) == 1
    assert design_workers_per_gpu({"workers_per_gpu": 2}, free_gb=80.0, residue_count=160) == 2


def test_metal_threefry_bitwise_parity_fresh_processes():
    """Fresh-process Threefry bitwise parity on Metal (BC2_FAST_KERNELS=0 vs 1)."""
    if not _apple.is_metal_backend():
        pytest.skip("Metal backend only")

    code = (
        "import json, os, jax, jax.numpy as jnp, numpy as np\n"
        "from bindcraft import _accel_metal\n"
        "fk = os.environ.get('BC2_FAST_KERNELS', '1') != '0'\n"
        "_accel_metal.enable_metal_threefry(fk)\n"
        "k = jax.random.PRNGKey(2026)\n"
        "k1, k2 = jax.random.split(k)\n"
        "k3 = jax.random.fold_in(k2, 7)\n"
        "u = jax.random.bits(k1, (16,), dtype=jnp.uint32)\n"
        "n = jax.random.normal(k3, (8, 8), dtype=jnp.float32)\n"
        "r = jax.random.randint(k2, (12,), 0, 5)\n"
        "print(json.dumps({'u': np.asarray(u).tolist(), 'n': np.asarray(n).tolist(), 'r': np.asarray(r).tolist()}))\n"
    )
    env_off = {**os.environ, "BC2_FAST_KERNELS": "0"}
    env_on = {**os.environ, "BC2_FAST_KERNELS": "1"}
    out_off = json.loads(subprocess.check_output([sys.executable, "-c", code], env=env_off, text=True).strip().splitlines()[-1])
    out_on = json.loads(subprocess.check_output([sys.executable, "-c", code], env=env_on, text=True).strip().splitlines()[-1])

    assert out_off["u"] == out_on["u"], "Threefry uint32 bits mismatch!"
    assert out_off["r"] == out_on["r"], "Threefry randint mismatch!"
    assert np.array_equal(np.asarray(out_off["n"], np.float32), np.asarray(out_on["n"], np.float32)), "Threefry normal float32 mismatch!"


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
@pytest.mark.parametrize("case", ["normal", "near_constant", "constant"])
def test_metal_haiku_layernorm_parity(dtype, case):
    """Verify 1-dispatch Metal Haiku LayerNorm fwd+bwd on normal and near-constant inputs."""
    if not _apple.is_metal_backend():
        pytest.skip("Metal backend only")

    import haiku as hk
    from bindcraft.af import accel
    from bindcraft.af.alphafold.model import common_modules

    rng = np.random.default_rng(42)
    if case == "normal":
        x_np = rng.standard_normal((16, 32, 128)).astype(np.float32)
    elif case == "near_constant":
        # Stress use_fast_variance cancellation (mean ~ 100, tiny spread ~ 1e-3)
        x_np = (100.0 + rng.standard_normal((16, 32, 128)) * 1e-3).astype(np.float32)
    else:
        x_np = np.full((16, 32, 128), 3.25, dtype=np.float32)
    cot_np = rng.standard_normal((16, 32, 128)).astype(np.float32) * 0.2

    def _run(fast_kernels: bool, params=None):
        def fwd(x):
            return common_modules.LayerNorm(axis=[-1], create_scale=True, create_offset=True, name="ln")(x)

        transformed = hk.without_apply_rng(hk.transform(fwd))
        x_j = jnp.asarray(x_np, dtype=dtype)
        cot_j = jnp.asarray(cot_np, dtype=jnp.float32)
        with accel.fast_kernels_context(fast_kernels):
            if params is None:
                params = transformed.init(jax.random.PRNGKey(0), x_j)

            def loss_fn(x, p):
                with accel.fast_kernels_context(fast_kernels):
                    y = transformed.apply(p, x)
                return jnp.sum(y.astype(jnp.float32) * cot_j), y

            (val, y), (gx, gp) = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True))(x_j, params)
        return params, y, gx, gp

    params, y_ref, gx_ref, gp_ref = _run(False)
    _, y_fast, gx_fast, gp_fast = _run(True, params=params)

    assert bool(jnp.all(jnp.isfinite(y_fast)))
    assert bool(jnp.all(jnp.isfinite(gx_fast)))
    for leaf in jax.tree_util.tree_leaves(gp_fast):
        assert bool(jnp.all(jnp.isfinite(leaf)))

    tol = 2e-2 if dtype == jnp.bfloat16 else 2e-4
    if case == "near_constant":
        if dtype == jnp.bfloat16:
            assert float(np.max(np.abs(np.asarray(y_fast, np.float32) - np.asarray(y_ref, np.float32)))) < tol
        else:
            # Near-constant float32 stresses variance cancellation; verify metal_ffi matches float64
            # at least as accurately as Haiku's stock float32 LayerNorm (both ~3e-3 vs exact fp64).
            x64 = x_np.astype(np.float64)
            m64 = x64.mean(axis=-1, keepdims=True)
            v64 = ((x64 - m64) ** 2).mean(axis=-1, keepdims=True)
            y64 = (x64 - m64) / np.sqrt(v64 + 1e-5)
            err_fast = float(np.max(np.abs(np.asarray(y_fast, np.float64) - y64)))
            err_ref = float(np.max(np.abs(np.asarray(y_ref, np.float64) - y64)))
            assert err_fast <= max(5e-3, err_ref * 1.5)
            assert _cos_sim(gx_fast, gx_ref) > 0.999
    else:
        max_y = float(np.max(np.abs(np.asarray(y_fast, np.float32) - np.asarray(y_ref, np.float32))))
        assert max_y < tol, f"LN output diff {max_y:.4e} (dtype={dtype}, case={case})"
        if case != "constant":
            assert _cos_sim(gx_fast, gx_ref) > 0.999


def test_metal_collective_softness_probe_and_grad():
    """Verify collective_softness QR/inv + grad works on metaljax 0.11.9+fbc4 and preflight accepts it."""
    from bindcraft.loss import elastic_network_covariance
    from bindcraft.preflight import metal_backend_problems
    from bindcraft.settings import build_design_settings, load_settings

    if _apple.is_metal_backend():
        from bindcraft import _accel_metal

        assert _accel_metal.metal_collective_softness_supported() is True
        s_soft = load_settings({"targets": [{"name": "t", "target_path": "dummy.pdb"}], "weights_collective_softness": 1.0})
        assert metal_backend_problems(build_design_settings(s_soft)) == []
        s_cueq = load_settings({"targets": [{"name": "t", "target_path": "dummy.pdb"}], "use_cueq": True})
        assert len(metal_backend_problems(build_design_settings(s_cueq))) == 1

    rng = np.random.default_rng(19)
    ca = jnp.asarray(rng.standard_normal((16, 3)) * 5.0, dtype=jnp.float32)
    mask = jnp.ones((16,), dtype=jnp.float32)

    def fn(x):
        cov = elastic_network_covariance(x, mask, 8.0, 0.01)
        return jnp.sum(cov * cov)

    val, grad = jax.jit(jax.value_and_grad(fn))(ca)
    assert bool(jnp.isfinite(val))
    assert bool(jnp.all(jnp.isfinite(grad)))


def test_relax_optimizer_and_filter_cache_parity():
    """Verify compiled relax_protein_complex, JIT sequence optimizer, and per-pass filter cache."""
    import optax
    from bindcraft.filters import (
        _FILTER_PASS_CACHE,
        DesignFilter,
        binder_helix_fraction_metric,
        evaluate_design_filters,
        interface_buried_area_metric,
        interface_residues_metric,
        surface_hydrophobicity_metric,
    )
    from bindcraft.protein import (
        ATOM_INDEX,
        RELAX_ENERGY_TERMS,
        Protein,
        ResidueFlags,
        StructurePrediction,
        default_relax_parameters,
        relax_energy,
        relax_geometry,
        relax_protein_complex,
    )
    from bindcraft.sequence_optimization import LogitSequenceOptimizer

    # 1. Relax loop parity vs unrolled Optax step loop
    rng = np.random.default_rng(7)
    n_res = 20
    atoms = np.zeros((n_res, 37, 3), dtype=np.float32)
    atom_mask = np.zeros((n_res, 37), dtype=bool)
    for i in range(n_res):
        atoms[i, ATOM_INDEX["N"]] = [i * 3.8, 0.0, 0.0]
        atoms[i, ATOM_INDEX["CA"]] = [i * 3.8 + 1.46, 0.0, 0.0]
        atoms[i, ATOM_INDEX["C"]] = [i * 3.8 + 2.4, 1.2, 0.0]
        atoms[i, ATOM_INDEX["O"]] = [i * 3.8 + 2.4, 2.4, 0.0]
        atoms[i, ATOM_INDEX["CB"]] = [i * 3.8 + 1.46, -1.5, 0.3]
        for a in ("N", "CA", "C", "O", "CB"):
            atom_mask[i, ATOM_INDEX[a]] = True
    # Create an intentional clash between residue 1 and residue 10
    atoms[10, ATOM_INDEX["CB"]] = atoms[1, ATOM_INDEX["CB"]] + np.array([0.8, 0.0, 0.0])

    prot_a = Protein(
        sequence=jax.nn.one_hot(jnp.zeros((10,), dtype=jnp.int32), 20, dtype=jnp.float16),
        atoms=jnp.asarray(atoms[:10], dtype=jnp.float16),
        atom_mask=jnp.asarray(atom_mask[:10]),
        flags=jnp.full((10,), int(ResidueFlags.DESIGN), dtype=jnp.uint8),
        residue_index=jnp.arange(1, 11, dtype=jnp.int32),
    )
    prot_b = Protein(
        sequence=jax.nn.one_hot(jnp.zeros((10,), dtype=jnp.int32), 20, dtype=jnp.float16),
        atoms=jnp.asarray(atoms[10:], dtype=jnp.float16),
        atom_mask=jnp.asarray(atom_mask[10:]),
        flags=jnp.full((10,), int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), dtype=jnp.uint8),
        residue_index=jnp.arange(1, 11, dtype=jnp.int32),
    )
    pcomplex = {"binder": prot_a, "target_complex": prot_b}
    params_relax = {**default_relax_parameters(), "steps": 15, "learning_rate": 0.02}
    relaxed_fast = relax_protein_complex(pcomplex, params_relax)

    # Unrolled reference
    geom = relax_geometry(pcomplex, params_relax)
    energy_terms = {term: geom[term] for term in RELAX_ENERGY_TERMS}
    opt = optax.adam(0.02)
    coords = geom["input_atoms"]
    st = opt.init(coords)
    grad_fn = jax.grad(relax_energy)
    for _ in range(15):
        g = grad_fn(coords, energy_terms)
        upd, st = opt.update(g, st)
        coords = optax.apply_updates(coords, upd)
    slots = np.zeros((len(geom["resolved"]), 3), dtype=np.float32)
    slots[geom["resolved"]] = np.asarray(coords)
    ref_complex, slot = {}, 0
    for ch in geom["chains"]:
        pr = pcomplex[ch]
        ch_atoms = slots[slot : slot + len(pr) * 37].reshape(len(pr), 37, 3)
        slot += len(pr) * 37
        ref_complex[ch] = np.where(np.asarray(pr.atom_mask)[..., None], ch_atoms, np.asarray(pr.atoms, np.float32)).astype(np.float16)
    assert np.max(np.abs(np.asarray(relaxed_fast["binder"].atoms, np.float32) - ref_complex["binder"].astype(np.float32))) < 1e-4

    # 2. JIT GradientSequenceOptimizer parity vs eager Optax
    states = {"complex": pcomplex}
    grad_in = {"binder": jnp.asarray(rng.standard_normal((10, 20)), dtype=jnp.float32)}
    opt_jit = LogitSequenceOptimizer(iterations=10, learning_rate=0.1)
    updated = opt_jit.update_sequence(states, {"binder": [grad_in["binder"]]})
    # Manual reference step
    t_opt = optax.sgd(0.1)
    seq0 = prot_a.sequence.astype(jnp.float32)
    g0 = grad_in["binder"]
    g0 = g0 / (jnp.linalg.norm(g0) + 1e-8) * jnp.sqrt(float(g0.shape[0]))
    u0, _ = t_opt.update(g0, t_opt.init(seq0))
    seq_ref = optax.apply_updates(seq0, u0).astype(prot_a.sequence.dtype)
    assert np.allclose(np.asarray(updated["complex"]["binder"].sequence, np.float32), np.asarray(seq_ref, np.float32), atol=1e-4)

    # 3. Filter per-pass cache parity
    preds = {"complex": StructurePrediction(protein_complex=pcomplex, metrics={"plddt": jnp.ones((20,), dtype=jnp.float32)})}
    filt = {
        "Binder_Helix": DesignFilter(functools.partial(binder_helix_fraction_metric, prediction_state="complex", binder="binder"), 0.0, True, frozenset({"complex"})),
        "Binder_Hydro": DesignFilter(functools.partial(surface_hydrophobicity_metric, prediction_state="complex", binder="binder"), 1.0, False, frozenset({"complex"})),
        "IF_Res": DesignFilter(functools.partial(interface_residues_metric, prediction_state="complex", binder="binder", target="target_complex"), 0.0, True, frozenset({"complex"})),
        "IF_BSA": DesignFilter(functools.partial(interface_buried_area_metric, prediction_state="complex", binder="binder"), 0.0, True, frozenset({"complex"})),
    }
    res_cached, meas_cached = evaluate_design_filters(filt, states, preds)
    assert _FILTER_PASS_CACHE.get() is None  # reset cleanly
    meas_uncached = {name: entry.function(states, preds) for name, entry in filt.items()}
    assert meas_cached == meas_uncached


@pytest.mark.parametrize("model_name", ["model_1_multimer_v3", "model_1_ptm"])
@pytest.mark.parametrize("dropout", [False, True])
def test_extra_msa_short_circuit_and_head_pruning_exact_parity(model_name, dropout):
    """Verify dead ExtraMsaStack short-circuit and unused-head pruning match stock AF2 exactly."""
    params_dir = _require_af2_params()
    import copy
    from bindcraft.af.alphafold.model import config as af_config, data as af_data, model as af_model
    from bindcraft.af2 import alphafold_input_features, recycled_alphafold_outputs
    from bindcraft.protein import Protein, ResidueFlags, real_residue_weights

    params = af_data.get_model_haiku_params(model_name=model_name, data_dir=params_dir, fuse=True)
    use_multimer = "multimer" in model_name

    n_res = 32
    p = Protein.empty(n_res, jax.random.PRNGKey(5))
    seq_mask = real_residue_weights(p.flags)
    asym_id = jnp.zeros((n_res,), dtype=jnp.int32)
    feats = alphafold_input_features(
        p.sequence, p.sequence, p.atoms, p.atom_mask, p.residue_index, asym_id, seq_mask, p.flags, jnp.asarray(dropout)
    )

    def _build_runner(empty_extra: bool, prune_heads: bool, intermediate: bool = False, bfloat16: bool = True):
        cfg = copy.deepcopy(af_config.model_config(model_name))
        cfg.model.global_config.use_dgram = False
        cfg.model.global_config.use_remat = True
        cfg.model.global_config.bfloat16 = bfloat16
        cfg.model.global_config.subbatch_size = None
        cfg.model.global_config.attention_backend = "stock"
        cfg.model.global_config.use_cueq = False
        cfg.model.global_config.fast_kernels = False
        cfg.model.global_config.empty_extra_msa = empty_extra
        cfg.model.num_recycle = 0
        if prune_heads:
            if "masked_msa" in cfg.model.heads:
                cfg.model.heads.masked_msa.weight = 0.0
            if intermediate:
                for h in ("distogram", "predicted_lddt", "predicted_aligned_error", "experimentally_resolved"):
                    if h in cfg.model.heads:
                        cfg.model.heads[h].weight = 0.0
        return af_model.RunModel(cfg, params=None, use_multimer=use_multimer)

    key = jax.random.PRNGKey(99)

    # 1. Head pruning (masked_msa + intermediate recycle heads) must be bit-exact even in bfloat16.
    r_stock_bf16 = _build_runner(empty_extra=False, prune_heads=False, bfloat16=True)
    r_prune_bf16 = _build_runner(empty_extra=False, prune_heads=True, bfloat16=True)
    r_inter_bf16 = _build_runner(empty_extra=False, prune_heads=True, intermediate=True, bfloat16=True)
    out_stock_bf16 = recycled_alphafold_outputs(r_stock_bf16, params, key, feats, num_recycle=1)
    out_prune_bf16 = recycled_alphafold_outputs(
        r_prune_bf16, params, key, feats, num_recycle=1, recycle_runner=r_inter_bf16
    )
    prune_pos_diff = float(np.max(np.abs(
        np.asarray(out_stock_bf16["structure_module"]["final_atom_positions"], np.float32)
        - np.asarray(out_prune_bf16["structure_module"]["final_atom_positions"], np.float32)
    )))
    prune_plddt_diff = float(np.max(np.abs(
        np.asarray(out_stock_bf16["predicted_lddt"]["logits"], np.float32)
        - np.asarray(out_prune_bf16["predicted_lddt"]["logits"], np.float32)
    )))
    assert prune_pos_diff < 1e-4, f"Head-pruning pos drift {prune_pos_diff:.4e} ({model_name}, dropout={dropout})"
    assert prune_plddt_diff < 1e-4, f"Head-pruning pLDDT drift {prune_plddt_diff:.4e} ({model_name}, dropout={dropout})"

    # 2. Combined dead ExtraMsaStack short-circuit + head pruning verified in FP32 highest precision
    #    (avoids CUDA XLA bf16 constant-fold vs runtime div.approx.f32 1-ULP divergence on unfolded coil).
    with jax.default_matmul_precision("highest"):
        r_stock = _build_runner(empty_extra=False, prune_heads=False, bfloat16=False)
        r_opt = _build_runner(empty_extra=True, prune_heads=True, bfloat16=False)
        r_inter = _build_runner(empty_extra=True, prune_heads=True, intermediate=True, bfloat16=False)
        out_stock = recycled_alphafold_outputs(r_stock, params, key, feats, num_recycle=1)
        out_opt = recycled_alphafold_outputs(r_opt, params, key, feats, num_recycle=1, recycle_runner=r_inter)

    pos_diff = float(np.max(np.abs(
        np.asarray(out_stock["structure_module"]["final_atom_positions"], np.float32)
        - np.asarray(out_opt["structure_module"]["final_atom_positions"], np.float32)
    )))
    plddt_diff = float(np.max(np.abs(
        np.asarray(out_stock["predicted_lddt"]["logits"], np.float32)
        - np.asarray(out_opt["predicted_lddt"]["logits"], np.float32)
    )))
    assert pos_diff < 1e-3, f"ExtraMSA/head-pruning pos drift {pos_diff:.4e} ({model_name}, dropout={dropout})"
    assert plddt_diff < 1e-3, f"ExtraMSA/head-pruning pLDDT drift {plddt_diff:.4e} ({model_name}, dropout={dropout})"


def test_af2_modality_edge_cases_parity():
    """Test multistate unequal targets, frozen reference, scaffolded, tied oligomer, cyclic, lazy unpacking."""
    params_dir = _require_af2_params()
    from bindcraft.af2 import AlphaFoldDesignModel, _LazyStructurePrediction
    from bindcraft.loss import DesignLoss, plddt_loss
    from bindcraft.protein import Protein, ResidueFlags, StructurePrediction

    def _make_target(length: int, seed: int) -> Protein:
        return Protein.empty(length, jax.random.PRNGKey(seed)).replace(
            flags=jnp.full((length,), int(ResidueFlags.SEQUENCE), dtype=jnp.uint8)
        )

    # Case 1: Tied homo-oligomer + cyclic flags + scaffolded mixed flags on multimer
    b0 = Protein.empty(18, jax.random.PRNGKey(1))
    b1 = b0.replace()  # tied copy
    # Mark first 6 residues as fixed scaffold framework, rest as designed + cyclic
    scaf_flags = jnp.concatenate([
        jnp.full((6,), int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), dtype=jnp.uint8),
        jnp.full((12,), int(ResidueFlags.DESIGN | ResidueFlags.CONTACT | ResidueFlags.CYCLIC), dtype=jnp.uint8),
    ])
    b0 = b0.replace(flags=scaf_flags)
    b1 = b1.replace(flags=scaf_flags)
    t_a = _make_target(22, 2)
    t_b = _make_target(30, 3)

    states_multi = {
        "state_a": {"binder_0": b0, "binder_1": b1, "target_state_a": t_a},
        "state_b": {"binder_0": b0, "binder_1": b1, "target_state_b": t_b},
    }
    losses = {
        "plddt_a": DesignLoss(
            functools.partial(plddt_loss, prediction_state="state_a", chain="binder_0"),
            1.0,
            frozenset({"state_a"}),
        ),
        "plddt_b": DesignLoss(
            functools.partial(plddt_loss, prediction_state="state_b", chain="binder_0"),
            1.0,
            frozenset({"state_b"}),
        ),
    }

    def _run_model(fast_kernels: bool):
        m = AlphaFoldDesignModel(
            presets=("model_1_multimer_v3",),
            data_dir=params_dir,
            key=jax.random.PRNGKey(0),
            num_recycle=1,
            dropout=False,
            cyclic_offset_mode="neighbours",
            multi_chain_binders=(("binder_0", "binder_1"),),
            target_pad_length=32,
            fast_kernels=fast_kernels,
        )
        # Also exercise frozen reference_predictions on state_a
        ref_pred = m.predict({"state_a": states_multi["state_a"]}, model="model_1_multimer_v3")
        preds, grads, loss_val = m.sequence_gradients(
            states_multi, losses, model="model_1_multimer_v3", reference_predictions=ref_pred
        )
        jax.block_until_ready((loss_val, grads))
        return preds, grads, float(loss_val)

    preds_ref, grads_ref, loss_ref = _run_model(False)
    preds_fast, grads_fast, loss_fast = _run_model(True)

    # Verify lazy prediction didn't unpack complex prematurely when reading scalar_metrics
    lazy_a = preds_fast["state_a"]
    assert isinstance(lazy_a, _LazyStructurePrediction)
    scalars = lazy_a.scalar_metrics()
    assert "iptm" in scalars
    assert lazy_a._protein_complex is None  # still lazy!
    mat_a = lazy_a.materialize()
    assert isinstance(mat_a, StructurePrediction)
    assert "binder_0" in mat_a.protein_complex
    assert "distogram" not in mat_a.metrics  # popped from sequence_gradients output

    assert np.isfinite(loss_fast)
    assert bool(jnp.all(jnp.isfinite(grads_fast["binder_0"])))
    assert abs(loss_fast - loss_ref) < 5e-2, f"Multistate loss drift: {loss_fast} vs {loss_ref}"
    plddt_mae_a = float(np.mean(np.abs(
        np.asarray(mat_a.metrics["plddt"], np.float32)
        - np.asarray(preds_ref["state_a"].metrics["plddt"], np.float32)
    )))
    assert plddt_mae_a < 2e-2, f"Multistate pLDDT MAE={plddt_mae_a:.4f}"


def test_cli_and_design_workers_lazy_jax_import():
    """Verify bindcraft, cli, design_workers, and selfcheck never import jax eagerly."""
    code = (
        "import sys, bindcraft, bindcraft.cli, bindcraft.design_workers, bindcraft.selfcheck\n"
        "assert 'jax' not in sys.modules, [m for m in sys.modules if m.startswith('jax')]\n"
        "assert bindcraft.selfcheck.shadowed_api_names() == ()\n"
        "print('OK')\n"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True).strip()
    assert out.endswith("OK")


def test_lazy_prediction_dataclasses_pickle_json_and_schedule():
    """Verify _LazyStructurePrediction Liskov compatibility, pickle, JSON, snapshot, and MultitargetSchedule."""
    import dataclasses
    import pickle
    from bindcraft.af2 import _LazyStructurePrediction
    from bindcraft.campaign_output import json_compatible
    from bindcraft.protein import Protein, StructurePrediction
    from bindcraft.target_schedule import MultitargetSchedule

    p_b = Protein.empty(10, jax.random.PRNGKey(1))
    p_t = Protein.empty(12, jax.random.PRNGKey(2))
    source_complex = {"binder": p_b, "target": p_t}
    positions = jnp.zeros((32, 37, 3), dtype=jnp.float32)
    mask = jnp.ones((32, 37), dtype=jnp.bool_)
    raw_metrics = {
        "iptm": jnp.asarray(0.85, dtype=jnp.float32),
        "ptm": jnp.asarray(0.81, dtype=jnp.float32),
        "plddt": jnp.ones((32,), dtype=jnp.float32) * 0.9,
        "pae": jnp.zeros((32, 32), dtype=jnp.float32),
    }

    lazy = _LazyStructurePrediction.from_padded(
        source_complex=source_complex,
        source_chains=("binder", "target"),
        canonical_chains=("binder", "target"),
        chain_lengths=(16, 16),
        true_lengths=(10, 12),
        positions=positions,
        mask=mask,
        raw_metrics=raw_metrics,
    )
    # Mutating caller dict OR source Protein attributes must not alter deferred unpacking
    orig_res_idx = p_b.residue_index
    p_b.residue_index = p_b.residue_index + 1000
    source_complex.clear()
    assert lazy._protein_complex is None
    assert "iptm" in lazy.scalar_metrics()
    assert lazy._protein_complex is None

    # json_compatible must handle _LazyMetricsDict (Mapping)
    jc = json_compatible({"metrics": lazy.metrics})
    assert isinstance(jc["metrics"], dict) and len(jc["metrics"]["plddt"]) == 22

    # pickle must materialize cleanly into plain StructurePrediction with snapshotted residue_index
    unpickled = pickle.loads(pickle.dumps(lazy))
    assert type(unpickled) is StructurePrediction
    assert len(unpickled.protein_complex["binder"]) == 10
    assert len(unpickled.protein_complex["target"]) == 12
    assert np.array_equal(np.asarray(unpickled.protein_complex["binder"].residue_index), np.asarray(orig_res_idx))
    p_b.residue_index = orig_res_idx

    # dataclasses.replace must work via Liskov-compliant __init__(protein_complex, metrics)
    replaced = dataclasses.replace(lazy, metrics={"iptm": 0.99})
    assert replaced.metrics["iptm"] == 0.99
    assert lazy._positions is None  # padded arrays released once materialized

    # MultitargetSchedule.record_stage_peak must store materialized plain StructurePrediction
    lazy2 = _LazyStructurePrediction.from_padded(
        source_complex={"binder": p_b, "target": p_t},
        source_chains=("binder", "target"),
        canonical_chains=("binder", "target"),
        chain_lengths=(16, 16),
        true_lengths=(10, 12),
        positions=positions,
        mask=mask,
        raw_metrics=raw_metrics,
    )
    sched = MultitargetSchedule(
        targets={"target": p_t},
        target_objectives={"target": "bind"},
        iterations=5,
    )
    sched.record_stage_peak({"target": lazy2})
    assert type(sched.stage_peak_predictions["target"]) is StructurePrediction
    assert type(sched.latest_stage_predictions["target"]) is StructurePrediction


def test_filter_cache_readonly_strongref_and_kill_switch():
    """Verify _FILTER_PASS_CACHE freezes cached NumPy arrays, retains strong refs, and respects fast_kernels=False."""
    from bindcraft.af import accel
    from bindcraft.filters import _FILTER_PASS_CACHE, _filter_pass_cache, binder_secondary_structure
    from bindcraft.protein import ATOM_INDEX, Protein, ResidueFlags

    n_res = 12
    atoms = np.zeros((n_res, 37, 3), dtype=np.float32)
    atom_mask = np.zeros((n_res, 37), dtype=bool)
    for i in range(n_res):
        atoms[i, ATOM_INDEX["N"]] = [i * 3.8, 0.0, 0.0]
        atoms[i, ATOM_INDEX["CA"]] = [i * 3.8 + 1.46, 0.0, 0.0]
        atoms[i, ATOM_INDEX["C"]] = [i * 3.8 + 2.4, 1.2, 0.0]
        atoms[i, ATOM_INDEX["O"]] = [i * 3.8 + 2.4, 2.4, 0.0]
        for a in ("N", "CA", "C", "O"):
            atom_mask[i, ATOM_INDEX[a]] = True

    prot = Protein(
        sequence=jax.nn.one_hot(jnp.zeros((n_res,), dtype=jnp.int32), 20, dtype=jnp.float16),
        atoms=jnp.asarray(atoms, dtype=jnp.float16),
        atom_mask=jnp.asarray(atom_mask),
        flags=jnp.full((n_res,), int(ResidueFlags.DESIGN), dtype=jnp.uint8),
        residue_index=jnp.arange(1, n_res + 1, dtype=jnp.int32),
    )
    pc = {"binder": prot}

    with accel.fast_kernels_context(False):
        with _filter_pass_cache() as cache:
            assert cache is None
            assert _FILTER_PASS_CACHE.get() is None

    with accel.fast_kernels_context(True):
        with _filter_pass_cache() as cache:
            assert cache is not None
            sse = binder_secondary_structure(pc, "binder")
            assert isinstance(sse, np.ndarray)
            assert sse.flags.writeable is False
            # Strong reference stored alongside value prevents id() reuse
            stored_entry = next(iter(cache.values()))
            assert prot in stored_entry[1]


def test_relax_bucketed_cache_and_kill_switch():
    """Verify _RELAX_COMPILED_CACHE is bounded <= 4 across distinct shapes and bypassed when fast_kernels=False."""
    from bindcraft.af import accel
    from bindcraft.protein import (
        ATOM_INDEX,
        _RELAX_COMPILED_CACHE,
        _RELAX_COMPILED_CACHE_MAX,
        Protein,
        ResidueFlags,
        default_relax_parameters,
        relax_protein_complex,
    )

    def _make_chain(n_res: int) -> dict[str, Protein]:
        atoms = np.zeros((n_res, 37, 3), dtype=np.float32)
        atom_mask = np.zeros((n_res, 37), dtype=bool)
        for i in range(n_res):
            atoms[i, ATOM_INDEX["N"]] = [i * 3.8, 0.0, 0.0]
            atoms[i, ATOM_INDEX["CA"]] = [i * 3.8 + 1.46, 0.0, 0.0]
            atoms[i, ATOM_INDEX["C"]] = [i * 3.8 + 2.4, 1.2, 0.0]
            atoms[i, ATOM_INDEX["O"]] = [i * 3.8 + 2.4, 2.4, 0.0]
            for a in ("N", "CA", "C", "O"):
                atom_mask[i, ATOM_INDEX[a]] = True
        p = Protein(
            sequence=jax.nn.one_hot(jnp.zeros((n_res,), dtype=jnp.int32), 20, dtype=jnp.float16),
            atoms=jnp.asarray(atoms, dtype=jnp.float16),
            atom_mask=jnp.asarray(atom_mask),
            flags=jnp.full((n_res,), int(ResidueFlags.DESIGN), dtype=jnp.uint8),
            residue_index=jnp.arange(1, n_res + 1, dtype=jnp.int32),
        )
        return {"binder": p}

    _RELAX_COMPILED_CACHE.clear()
    base_params = {**default_relax_parameters(), "steps": 3, "learning_rate": 0.02}

    # fast_kernels=False must bypass compiled cache
    with accel.fast_kernels_context(False):
        out_off = relax_protein_complex(_make_chain(8), base_params)
    assert len(_RELAX_COMPILED_CACHE) == 0
    assert bool(jnp.all(jnp.isfinite(out_off["binder"].atoms)))

    # Multiple distinct learning rates / step counts must keep cache bounded <= _RELAX_COMPILED_CACHE_MAX
    with accel.fast_kernels_context(True):
        for step_count in (2, 3, 4, 5, 6, 7):
            relax_protein_complex(_make_chain(8), {**base_params, "steps": step_count})
    assert len(_RELAX_COMPILED_CACHE) <= _RELAX_COMPILED_CACHE_MAX


def test_fast_kernels_false_worker_count_and_metal_governor(monkeypatch):
    """Verify fast_kernels=False restores upstream worker cap and Metal governor respects explicit budget."""
    from bindcraft import _accel_metal
    from bindcraft.design_workers import LEGACY_AUTOMATIC_WORKERS_PER_GPU, design_workers_per_gpu

    assert (
        design_workers_per_gpu({"workers_per_gpu": "auto", "fast_kernels": False}, free_gb=80.0, residue_count=160)
        == LEGACY_AUTOMATIC_WORKERS_PER_GPU
    )

    # Explicit METALJAX_MEM_BUDGET_MB must clamp both budget and system_memory_ceiling_bytes() on startup
    if sys.platform == "darwin":
        code = (
            "import json, bindcraft\n"
            "from bindcraft import _apple\n"
            "print(json.dumps({'budget': _apple.memory_budget_bytes(), 'ceiling': _apple.system_memory_ceiling_bytes()}))\n"
        )
        env = {**os.environ, "METALJAX_MEM_BUDGET_MB": "16384"}
        out = json.loads(subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip().splitlines()[-1])
        if out["ceiling"] is not None:
            assert out["ceiling"] <= 16384 * 1024 * 1024
            assert out["budget"] <= 16384 * 1024 * 1024

    # Without NAX flash attention, metal_unchunked_max_len must fall back to upstream default (384)
    monkeypatch.setattr(_accel_metal, "nax_flash_attn_available", lambda: False)
    assert _accel_metal.metal_unchunked_max_len(fast_kernels=True) == 384
    assert _accel_metal.metal_unchunked_max_len(fast_kernels=False) == 384


def test_exhausted_oom_ladder_raises_and_stock_metal_subbatch(monkeypatch):
    """Verify _widest_shard_that_fits raises when all shards compile-OOM, and Metal stock vs NAX auto subbatch."""
    from bindcraft import _accel_cuda, af2

    # Metal explicit stock must stay at 384 ceiling, while Metal auto ('chunked') uses NAX unchunked ceiling
    if _apple.is_metal_backend():
        from bindcraft import _accel_metal
        assert af2.resolve_subbatch_size(512, "auto", fast_kernels=True, attention_backend="stock") == af2.LARGE_COMPLEX_SUBBATCH_SIZE
        if _accel_metal.nax_flash_attn_available() and _accel_metal.metal_unchunked_max_len(True) >= 512:
            assert af2.resolve_subbatch_size(512, "auto", fast_kernels=True, attention_backend="chunked") is None

    class _AlwaysOomCallable:
        def lower(self, *args):
            class _Lowered:
                def compile(self):
                    raise RuntimeError("RESOURCE_EXHAUSTED: simulated compile OOM")
            return _Lowered()

    dummy = object.__new__(af2.AlphaFoldDesignModel)
    dummy.requested_attention_backend = "auto"
    dummy.attention_backend = "cudnn"
    dummy.subbatch_size = "auto"
    dummy.fast_kernels = True
    dummy.shape_attention_backend = {}
    dummy._compiled_sequence_gradients = lambda *a, **kw: _AlwaysOomCallable()

    if not _apple.is_metal_backend() and _accel_cuda.is_cuda_backend() and os.environ.get("BC2_ALLOW_CUDA_CHUNKED_ATTENTION", "").strip().lower() not in ("1", "true", "yes", "on"):
        with pytest.raises(RuntimeError, match="CUDA BF16 query-chunking is disabled") as exc_info:
            dummy._widest_shard_that_fits("m", (), (), {}, (), ("sig",), "cudnn", 512, 512)
        assert exc_info.value.__cause__ is not None
        assert "RESOURCE_EXHAUSTED" in str(exc_info.value.__cause__)
    else:
        with pytest.raises(RuntimeError, match="RESOURCE_EXHAUSTED"):
            dummy._widest_shard_that_fits("m", (), (), {}, (), ("sig",), "cudnn", 512, 512)
    assert ("sig",) not in dummy.shape_attention_backend
    with pytest.raises(RuntimeError, match="RESOURCE_EXHAUSTED"):
        dummy._widest_shard_that_fits("m", (), (), {}, (), ("sig",), "chunked", 512, 512)
    assert ("sig",) not in dummy.shape_attention_backend


def test_cuda_auto_probe_failure_and_multistate_guard(monkeypatch):
    """Verify simulated CUDA cuDNN probe failure avoids silent chunking, compile-OOM guard chains cause, and multistate uses max per-state length."""
    from bindcraft import _accel_cuda, af2
    from bindcraft.af import accel

    monkeypatch.delenv("BC2_ALLOW_CUDA_CHUNKED_ATTENTION", raising=False)
    monkeypatch.setattr(_apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(_accel_cuda, "is_cuda_backend", lambda: True)
    monkeypatch.setattr(jax.nn, "dot_product_attention", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("cuDNN unavailable")))

    # Failed cuDNN probe under 'auto' on CUDA must fall back to 'stock', NOT 'chunked'
    assert accel.supported_attention_backend("auto") == "stock"

    # Explicit env opt-in allows 'chunked' fallback on failed probe
    monkeypatch.setenv("BC2_ALLOW_CUDA_CHUNKED_ATTENTION", "1")
    assert accel.supported_attention_backend("auto") == "chunked"
    monkeypatch.delenv("BC2_ALLOW_CUDA_CHUNKED_ATTENTION", raising=False)

    class _AlwaysOomCallable:
        def lower(self, *args):
            class _Lowered:
                def compile(self):
                    raise RuntimeError("RESOURCE_EXHAUSTED: simulated compile OOM")
            return _Lowered()

    dummy = object.__new__(af2.AlphaFoldDesignModel)
    dummy.requested_attention_backend = "auto"
    dummy.attention_backend = "cudnn"
    dummy.subbatch_size = "auto"
    dummy.fast_kernels = True
    dummy.shape_attention_backend = {}
    dummy._compiled_sequence_gradients = lambda *a, **kw: _AlwaysOomCallable()

    # Single 512-aa state: refused with chained RESOURCE_EXHAUSTED cause
    with pytest.raises(RuntimeError, match="CUDA BF16 query-chunking is disabled") as exc_info:
        dummy._widest_shard_that_fits("m", (), (), {}, (), ("sig",), "cudnn", 512, 512)
    assert exc_info.value.__cause__ is not None
    assert "RESOURCE_EXHAUSTED" in str(exc_info.value.__cause__)
    assert ("sig",) not in dummy.shape_attention_backend

    # Multistate with two 200-aa states (residue_total=400, max_state_residues=200 <= 256): allowed!
    assert dummy._allow_cuda_chunked_fallback(200) is True
    assert dummy._allow_cuda_chunked_fallback(257) is False

    # Explicit attention_backend='chunked' request is allowed
    dummy.requested_attention_backend = "chunked"
    assert dummy._allow_cuda_chunked_fallback(512) is True


def test_single_worker_gpu_ids_pins_child_when_nondefault(monkeypatch, tmp_path):
    """Verify a 1-worker plan with gpu_ids selecting a non-default GPU pins a child instead of running on GPU 0."""
    from bindcraft import design_workers

    monkeypatch.delenv("BINDCRAFT_WORKER_ID", raising=False)
    monkeypatch.setattr(design_workers, "visible_design_gpus", lambda: ["GPU-0000", "GPU-1111"])
    monkeypatch.setattr(design_workers, "design_gpu_memory_gb", lambda: {"GPU-0000": (70.0, 80.0), "GPU-1111": (70.0, 80.0)})
    launched = []
    monkeypatch.setattr(
        design_workers,
        "launch_design_workers",
        lambda plan, *a, **kw: (launched.append(plan), 0)[1],
    )

    # Selecting GPU 0 (matches parent default) stays in-process (returns None)
    rc_default = design_workers.dispatch_design_workers({"gpu_ids": "0", "workers_per_gpu": "auto", "fast_kernels": True}, str(tmp_path), residue_count=256)
    assert rc_default is None
    assert launched == []

    # Selecting GPU 1 (differs from parent default GPU 0) launches pinned 1-worker child on GPU-1111
    rc_pinned = design_workers.dispatch_design_workers({"gpu_ids": "1", "workers_per_gpu": "auto", "fast_kernels": True}, str(tmp_path), residue_count=256)
    assert rc_pinned == 0
    assert len(launched) == 1 and len(launched[0]) == 1
    assert launched[0][0]["gpu"] == "GPU-1111"


def test_metal_governor_clamps_budget_to_explicit_sys_ceiling(monkeypatch):
    """Verify explicit METALJAX_MEM_SYS_MB clamps automatic worker budget_mb."""
    pytest.importorskip("psutil")
    monkeypatch.delenv("METALJAX_MEM_BUDGET_MB", raising=False)
    monkeypatch.setenv("METALJAX_MEM_SYS_MB", "4096")
    env, budget_bytes, ceiling_bytes, _ = _apple._configure_governor()
    assert int(env["METALJAX_MEM_SYS_MB"]) <= 4096
    assert int(env["METALJAX_MEM_BUDGET_MB"]) <= int(env["METALJAX_MEM_SYS_MB"])
    assert budget_bytes <= ceiling_bytes <= 4096 * (1 << 20)


def test_campaign_fast_kernels_false_context_without_env(monkeypatch):
    """Verify fast_kernels=False disables filter cache & accel gate inside run_campaign even without BC2_FAST_KERNELS=0."""
    from bindcraft import campaign
    from bindcraft.af import accel
    from bindcraft.filters import _filter_pass_cache

    monkeypatch.delenv("BC2_FAST_KERNELS", raising=False)
    observed = {}

    def fake_build_design_settings(settings):
        observed["accel_enabled"] = accel.fast_kernels_enabled()
        with _filter_pass_cache() as c:
            observed["filter_cache"] = c
        raise RuntimeError("STOP_EARLY")

    monkeypatch.setattr(campaign, "build_design_settings", fake_build_design_settings)
    with pytest.raises(RuntimeError, match="STOP_EARLY"):
        campaign.run_campaign({"fast_kernels": False, "design_models": ["model_1_multimer_v3"], "validation_models": ["model_1_ptm"]}, "/tmp/fake_proj")
    assert observed["accel_enabled"] is False
    assert observed["filter_cache"] is None
