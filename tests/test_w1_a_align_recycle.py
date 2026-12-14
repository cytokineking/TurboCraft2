# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
# Governed by the Ariax Bio Source-Available License 1.0 (see LICENSE).
"""Unit tests for Wave 1 lane W1-A:
  1. Complex-aligned design padding (single-state, multi-state, symmetric multi-chain, varlen buckets).
  2. Pre-apply stop_gradient on intermediate recycles & use_remat=False on intermediate_recycle runner.
  3. L40/4090 capacity-cliff subbatch ladder (256->128->64->32) & narrow CUDA-graph launch diagnostics.
"""
from __future__ import annotations

import functools
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bindcraft import af2
from bindcraft.loss import DesignLoss, fold_switching_loss, induced_fit_interface_loss, plddt_loss
from bindcraft.protein import ATOM_INDEX, BINDER_ALONE, Protein, ResidueFlags, StructurePrediction


def _make_protein(length: int, *, design: bool, seed: int = 0) -> Protein:
    key = jax.random.PRNGKey(seed)
    flag = int(ResidueFlags.DESIGN) if design else int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE)
    atoms = jax.random.normal(key, (length, len(ATOM_INDEX), 3), dtype=jnp.float32).astype(jnp.float16)
    atom_mask = jnp.ones((length, len(ATOM_INDEX)), dtype=bool)
    seq = jax.random.normal(jax.random.fold_in(key, 1), (length, 20), dtype=jnp.float32).astype(jnp.float16) * 0.05
    return Protein(
        sequence=seq,
        atoms=atoms,
        atom_mask=atom_mask,
        flags=jnp.full((length,), flag, dtype=jnp.uint8),
        residue_index=jnp.arange(1, length + 1, dtype=jnp.int32),
    )


def _mock_runner_factory(captured_lengths: list[int] | None = None):
    def runner(config, **kwargs):
        def apply(params, key, inputs):
            length = int(inputs["aatype"].shape[0])
            if captured_lengths is not None:
                captured_lengths.append(length)
            logits = inputs["target_feat"][:, :1] * jnp.linspace(-2.0, 2.0, 50)
            coords = jnp.broadcast_to(inputs["target_feat"][:, :3][:, None, :], (length, len(ATOM_INDEX), 3))
            coords = coords + inputs["all_atom_positions"] * 0.01
            return {
                "structure_module": {
                    "final_atom_positions": coords.astype(jnp.float32),
                    "final_atom_mask": jnp.ones((length, len(ATOM_INDEX)), dtype=jnp.float32),
                },
                "predicted_lddt": {"logits": logits},
                "prev": {
                    "prev_msa_first_row": jnp.zeros((length, 256), dtype=jnp.float32),
                    "prev_pair": jnp.zeros((length, length, 128), dtype=jnp.float32),
                    "prev_pos": coords.astype(jnp.float32),
                },
            }

        return SimpleNamespace(config=config, apply=apply)

    return runner


# ---------------------------------------------------------------------------
# Fix 1: Complex-aligned design padding
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "target_len,binder_len,expected_total,expected_binder",
    [
        (115, 64, 192, 77),   # 115 + 64 = 179 -> 192
        (387, 70, 480, 93),   # 387 + 70 = 457 -> 480
        (547, 70, 640, 93),   # 547 + 70 = 617 -> 640
        (387, 509, 896, 509), # 387 + 509 = 896 -> 896 (exact multiple)
    ],
)
def test_complex_aligned_padding_single_designed_chain(target_len, binder_len, expected_total, expected_binder):
    comp = {
        "binder": _make_protein(binder_len, design=True, seed=1),
        "target_complex": _make_protein(target_len, design=False, seed=2),
    }
    padded = af2.padded_prediction_complex(comp, bucket_size=32, target_pad_length=0)
    total = sum(len(p) for p in padded.values())
    assert total == expected_total
    assert total % 32 == 0
    assert len(padded["binder"]) == expected_binder
    assert len(padded["target_complex"]) == target_len


def test_complex_aligned_padding_binder_alone():
    comp = {"binder": _make_protein(70, design=True, seed=1)}
    padded = af2.padded_prediction_complex(comp, bucket_size=32, target_pad_length=0)
    assert len(padded["binder"]) == 96
    assert sum(len(p) for p in padded.values()) == 96


def test_pdl1_varlen_unique_bucket_count_not_increased():
    target_len = 115
    bucket = 32
    tgt = _make_protein(target_len, design=False, seed=2)

    legacy_totals = {target_len + af2.padded_prediction_length(b, bucket) for b in range(50, 101)}
    new_totals = set()
    new_shapes = set()
    for b in range(50, 101):
        padded = af2.padded_prediction_complex(
            {"binder": _make_protein(b, design=True, seed=1), "target_complex": tgt},
            bucket_size=bucket,
            target_pad_length=0,
        )
        total = sum(len(p) for p in padded.values())
        assert total % bucket == 0
        new_totals.add(total)
        new_shapes.add((len(padded["binder"]), len(padded["target_complex"])))

    assert len(legacy_totals) == 3  # {179, 211, 243}
    assert len(new_totals) <= len(legacy_totals)
    assert len(new_shapes) <= len(legacy_totals)
    assert new_totals == {192, 224}


def test_symmetric_multichain_binder_equal_lengths_and_aligned():
    comp = {
        "binder_0": _make_protein(70, design=True, seed=1),
        "binder_1": _make_protein(70, design=True, seed=2),
        "target_complex": _make_protein(115, design=False, seed=3),
    }
    padded = af2.padded_prediction_complex(comp, bucket_size=32, target_pad_length=0)
    assert len(padded["binder_0"]) == len(padded["binder_1"]) == 96
    total = sum(len(p) for p in padded.values())
    assert total % 32 == 0
    assert total == 320  # 96 + 96 + 128

    # Homodimer without target
    homodimer_alone = {
        "binder_0": _make_protein(70, design=True, seed=1),
        "binder_1": _make_protein(70, design=True, seed=2),
    }
    padded_alone = af2.padded_prediction_complex(homodimer_alone, bucket_size=32, target_pad_length=0)
    assert len(padded_alone["binder_0"]) == len(padded_alone["binder_1"]) == 96
    assert sum(len(p) for p in padded_alone.values()) == 192


@pytest.mark.parametrize("binder_len,expected_binder,expected_complex_total", [(60, 64, 192), (70, 96, 224)])
def test_multistate_complex_and_binder_alone_shared_length_and_alignment(
    binder_len, expected_binder, expected_complex_total
):
    binder = _make_protein(binder_len, design=True, seed=1)
    states = {
        "state_0": {"binder": binder, "target_state_0": _make_protein(115, design=False, seed=2)},
        BINDER_ALONE: {"binder": binder},
    }
    padded = af2.pad_design_chains(states, bucket_size=32, target_pad_length=0)
    assert len(padded["state_0"]["binder"]) == len(padded[BINDER_ALONE]["binder"]) == expected_binder
    assert sum(len(p) for p in padded["state_0"].values()) == expected_complex_total
    assert sum(len(p) for p in padded[BINDER_ALONE].values()) == expected_binder
    assert sum(len(p) for p in padded["state_0"].values()) % 32 == 0
    assert sum(len(p) for p in padded[BINDER_ALONE].values()) % 32 == 0


def test_multistate_two_targets_shared_binder_and_alignment():
    binder = _make_protein(70, design=True, seed=1)
    states = {
        "state_0": {"binder": binder, "target_state_0": _make_protein(115, design=False, seed=2)},
        "state_1": {"binder": binder, "target_state_1": _make_protein(140, design=False, seed=3)},
    }
    # Without shared_target_pad_length
    padded_zero = af2.pad_design_chains(states, bucket_size=32, target_pad_length=0)
    assert len(padded_zero["state_0"]["binder"]) == len(padded_zero["state_1"]["binder"]) == 96
    assert sum(len(p) for p in padded_zero["state_0"].values()) % 32 == 0
    assert sum(len(p) for p in padded_zero["state_1"].values()) % 32 == 0

    # With shared_target_pad_length
    shared_tgt_pad = af2.shared_target_pad_length(states, target_chain="target", bucket_size=32)
    assert shared_tgt_pad == 160
    padded_shared = af2.pad_design_chains(states, bucket_size=32, target_pad_length=shared_tgt_pad)
    assert len(padded_shared["state_0"]["binder"]) == len(padded_shared["state_1"]["binder"]) == 96
    assert sum(len(p) for p in padded_shared["state_0"].values()) == 256
    assert sum(len(p) for p in padded_shared["state_1"].values()) == 256


def test_sequence_gradients_end_to_end_multistate_and_symmetric_binder(monkeypatch):
    captured: list[int] = []
    monkeypatch.setattr(af2.af_model, "RunModel", _mock_runner_factory(captured))
    monkeypatch.setattr(af2.af_data, "get_model_haiku_params", lambda **kwargs: {})

    # 1. Single-state 115 + 64 = 179 -> 192
    model = af2.AlphaFoldDesignModel(
        "model_1_multimer_v3",
        data_dir="fixture-only",
        num_recycle=0,
        dropout=False,
        length_bucket_size=32,
        attention_backend="chunked",
        subbatch_size=None,
    )
    binder64 = _make_protein(64, design=True, seed=10)
    target115 = _make_protein(115, design=False, seed=11)
    states1 = {"complex": {"binder": binder64, "target_complex": target115}}
    losses1 = {
        "plddt_probe": DesignLoss(functools.partial(plddt_loss, prediction_state="complex", chain="binder"), 1.0, frozenset({"complex"}))
    }
    preds1, grads1, loss1 = model.sequence_gradients(states1, losses1, model="model_1_multimer_v3")
    assert captured[-1] == 192
    assert grads1["binder"].shape == (64, 20)
    assert len(preds1["complex"].protein_complex["binder"]) == 64
    assert len(preds1["complex"].protein_complex["target_complex"]) == 115
    assert preds1["complex"].metrics["plddt"].shape == (64 + 115,)
    assert np.isfinite(float(loss1))

    # 2. Multi-state {complex, binder_alone} with cross-state losses (fold_switching + induced_fit_interface)
    captured.clear()
    binder70 = _make_protein(70, design=True, seed=12)
    states_ms = {
        "complex": {"binder": binder70, "target_complex": target115},
        BINDER_ALONE: {"binder": binder70},
    }
    losses_ms = {
        "plddt_c": DesignLoss(functools.partial(plddt_loss, prediction_state="complex", chain="binder"), 1.0, frozenset({"complex"})),
        "plddt_a": DesignLoss(functools.partial(plddt_loss, prediction_state=BINDER_ALONE, chain="binder"), 1.0, frozenset({BINDER_ALONE})),
        "fold_sw": DesignLoss(
            functools.partial(fold_switching_loss, prediction_state="complex", reference_state=BINDER_ALONE, chain="binder"),
            1.0,
            frozenset({"complex", BINDER_ALONE}),
        ),
        "ind_fit": DesignLoss(
            functools.partial(induced_fit_interface_loss, prediction_state="complex", reference_state=BINDER_ALONE, chain="binder"),
            1.0,
            frozenset({"complex", BINDER_ALONE}),
        ),
    }
    preds_ms, grads_ms, loss_ms = model.sequence_gradients(states_ms, losses_ms, model="model_1_multimer_v3")
    assert sorted(captured) == [96, 224]
    assert grads_ms["binder"].shape == (70, 20)
    assert len(preds_ms["complex"].protein_complex["binder"]) == 70
    assert len(preds_ms["complex"].protein_complex["target_complex"]) == 115
    assert preds_ms["complex"].metrics["plddt"].shape == (70 + 115,)
    assert len(preds_ms[BINDER_ALONE].protein_complex["binder"]) == 70
    assert preds_ms[BINDER_ALONE].metrics["plddt"].shape == (70,)
    assert np.isfinite(float(loss_ms))

    # 3. Symmetric multi-chain binder (homodimer + target)
    captured.clear()
    model_sym = af2.AlphaFoldDesignModel(
        "model_1_multimer_v3",
        data_dir="fixture-only",
        num_recycle=0,
        dropout=False,
        length_bucket_size=32,
        multi_chain_binders=(("binder_0", "binder_1"),),
        attention_backend="chunked",
        subbatch_size=None,
    )
    b0 = _make_protein(70, design=True, seed=20)
    b1 = _make_protein(70, design=True, seed=21)
    states_sym = {"complex": {"binder_0": b0, "binder_1": b1, "target_complex": target115}}
    losses_sym = {
        "plddt_b0": DesignLoss(functools.partial(plddt_loss, prediction_state="complex", chain="binder_0"), 1.0, frozenset({"complex"})),
        "plddt_b1": DesignLoss(functools.partial(plddt_loss, prediction_state="complex", chain="binder_1"), 1.0, frozenset({"complex"})),
    }
    preds_sym, grads_sym, loss_sym = model_sym.sequence_gradients(states_sym, losses_sym, model="model_1_multimer_v3")
    assert captured[-1] == 320
    assert grads_sym["binder_0"].shape == (70, 20)
    assert grads_sym["binder_1"].shape == (70, 20)
    assert preds_sym["complex"].metrics["plddt"].shape == (70 + 70 + 115,)
    assert np.isfinite(float(loss_sym))


# ---------------------------------------------------------------------------
# Fix 2: Pre-apply stop_gradient on recycle-0 & use_remat=False on intermediate_recycle
# ---------------------------------------------------------------------------


def _ad_tracer_types() -> tuple[type, ...]:
    types: list[type] = [jax.interpreters.ad.JVPTracer]
    lin_cls = getattr(jax.interpreters.ad, "LinearizeTracer", None)
    if lin_cls is None:
        try:
            from jax._src.interpreters import ad as _src_ad
            lin_cls = getattr(_src_ad, "LinearizeTracer", None)
        except Exception:
            lin_cls = None
    if lin_cls is not None:
        types.append(lin_cls)
    return tuple(types)


def _count_ad_tracers(tree) -> int:
    ad_types = _ad_tracer_types()
    count = 0
    for leaf in jax.tree_util.tree_leaves(tree):
        if isinstance(leaf, ad_types) or "JVPTracer" in type(leaf).__name__ or "LinearizeTracer" in type(leaf).__name__:
            count += 1
    return count


@pytest.mark.parametrize("num_recycle", [1, 2])
@pytest.mark.parametrize("with_initial_pos", [False, True])
def test_recycled_alphafold_outputs_zero_jvp_tracers_in_intermediate_and_grad_parity(
    num_recycle: int, with_initial_pos: bool
):
    length = 8
    cfg = SimpleNamespace(
        model=SimpleNamespace(global_config=SimpleNamespace(bfloat16=False, bfloat16_output=False, use_dgram=False))
    )
    inter_ad_counts: list[int] = []
    final_ad_counts: list[int] = []
    ref_inter_ad_counts: list[int] = []

    def make_runner(tag_scale: float, tracker: list[int] | None):
        def apply(params, key, batch):
            if tracker is not None:
                tracker.append(_count_ad_tracers((params, batch)))
            noise = jax.random.normal(key, (length, 4), dtype=jnp.float32) * 0.05
            x = batch["target_feat"].astype(jnp.float32)
            prev_msa = batch["prev"]["prev_msa_first_row"].astype(jnp.float32)
            prev_pair = batch["prev"]["prev_pair"].astype(jnp.float32)
            prev_pos = batch["prev"]["prev_pos"].astype(jnp.float32)
            init_term = batch["initial_atom_pos"].astype(jnp.float32) * 0.15 if "initial_atom_pos" in batch else 0.0
            new_msa = prev_msa * 0.7 + x * params["w"] + noise
            new_pair = prev_pair * 0.5 + new_msa[:, None, :] * 0.2
            new_pos = prev_pos * 0.6 + init_term + tag_scale * (new_msa[:, None, :3] + x[:, None, :3] * 0.3)
            return {
                "prev": {
                    "prev_msa_first_row": new_msa,
                    "prev_pair": new_pair,
                    "prev_pos": new_pos,
                },
                "structure_module": {
                    "final_atom_positions": new_pos,
                    "final_atom_mask": jnp.ones((length, 2), dtype=jnp.float32),
                },
            }

        return SimpleNamespace(config=cfg, apply=apply)

    r_inter = make_runner(0.5, inter_ad_counts)
    r_final = make_runner(1.0, final_ad_counts)
    r_inter_ref = make_runner(0.5, ref_inter_ad_counts)
    r_final_ref = make_runner(1.0, None)

    params = {"w": jnp.linspace(0.5, 1.5, length * 4, dtype=jnp.float32).reshape(length, 4)}
    target_feat = jnp.linspace(-0.4, 0.6, length * 4, dtype=jnp.float32).reshape(length, 4)
    init_pos = jnp.ones((length, 2, 3), dtype=jnp.float32) * 0.25
    key = jax.random.PRNGKey(7)

    def make_inputs(tf, ip):
        d = {
            "target_feat": tf,
            "prev": {
                "prev_msa_first_row": jnp.zeros((length, 4), dtype=jnp.float32),
                "prev_pair": jnp.zeros((length, length, 4), dtype=jnp.float32),
                "prev_pos": jnp.zeros((length, 2, 3), dtype=jnp.float32),
            },
        }
        if with_initial_pos:
            d["initial_atom_pos"] = ip
        return d

    def loss_new(tf, ip, p):
        out = af2.recycled_alphafold_outputs(
            r_final, p, key, make_inputs(tf, ip), num_recycle=num_recycle, recycle_runner=r_inter, scan_recycles=False
        )
        return jnp.sum(out["structure_module"]["final_atom_positions"] ** 2)

    def loss_output_only_sg(tf, ip, p):
        recycle_keys = jax.random.split(key, num_recycle + 1)
        inp = make_inputs(tf, ip)
        prev = inp["prev"]
        for rk in recycle_keys[:-1]:
            prev = jax.lax.stop_gradient(r_inter_ref.apply(p, rk, {**inp, "prev": prev})["prev"])
            if "initial_atom_pos" in inp:
                inp = {**inp, "initial_atom_pos": prev["prev_pos"]}
        out = r_final_ref.apply(p, recycle_keys[-1], {**inp, "prev": prev})
        return jnp.sum(out["structure_module"]["final_atom_positions"] ** 2)

    val_new, grads_new = jax.jit(jax.value_and_grad(loss_new, argnums=(0, 1, 2)))(target_feat, init_pos, params)
    val_ref, grads_ref = jax.jit(jax.value_and_grad(loss_output_only_sg, argnums=(0, 1, 2)))(target_feat, init_pos, params)

    # Positive control: output-only stop_gradient leaks AD tracers into intermediate_runner.apply
    assert len(ref_inter_ad_counts) == num_recycle
    assert all(c > 0 for c in ref_inter_ad_counts), f"Positive control expected >0 AD tracers, got {ref_inter_ad_counts}"

    # Zero AD/JVP tracers must enter intermediate_runner.apply on every intermediate recycle!
    assert len(inter_ad_counts) == num_recycle
    assert all(c == 0 for c in inter_ad_counts), f"Expected 0 AD tracers in intermediate recycle, got {inter_ad_counts}"
    # Final apply must receive live AD tracers!
    assert len(final_ad_counts) == 1 and final_ad_counts[0] > 0

    # Also verify under explicit jax.jvp (true JVPTracer)
    inter_ad_counts.clear()
    final_ad_counts.clear()
    ones_like = (jnp.ones_like(target_feat), jnp.ones_like(init_pos), jax.tree_util.tree_map(jnp.ones_like, params))
    jax.jvp(loss_new, (target_feat, init_pos, params), ones_like)
    assert len(inter_ad_counts) == num_recycle and all(c == 0 for c in inter_ad_counts)
    assert len(final_ad_counts) == 1 and final_ad_counts[0] > 0

    # Exact value & gradient parity wrt target_feat, initial_atom_pos, and params
    np.testing.assert_allclose(float(val_new), float(val_ref), rtol=1e-6, atol=1e-6)
    for gn, gr in zip(jax.tree_util.tree_leaves(grads_new), jax.tree_util.tree_leaves(grads_ref)):
        np.testing.assert_allclose(np.asarray(gn), np.asarray(gr), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("model_name", ["model_1_ptm", "model_1_multimer_v3"])
@pytest.mark.parametrize("use_remat", [True, False])
def test_alphafold_runner_disables_remat_on_intermediate_recycle(monkeypatch, model_name, use_remat):
    monkeypatch.setattr(af2.af_model, "RunModel", lambda config, **kw: SimpleNamespace(config=config))
    monkeypatch.setattr(af2.af_data, "get_model_haiku_params", lambda **kwargs: {})

    model = af2.AlphaFoldDesignModel(
        model_name,
        data_dir="fixture-only",
        use_remat=use_remat,
        attention_backend="chunked",
        subbatch_size=None,
    )
    fam = model.model_families[model_name]
    r_final = model._alphafold_runner(fam, None, intermediate_recycle=False)
    r_inter = model._alphafold_runner(fam, None, intermediate_recycle=True)

    assert bool(r_inter.config.model.global_config.use_remat) is False
    assert bool(r_final.config.model.global_config.use_remat) is use_remat


# ---------------------------------------------------------------------------
# Fix 3: Capacity-cliff subbatch ladder & narrow CUDA-graph error diagnostic
# ---------------------------------------------------------------------------


def test_subbatch_ladder_preserves_flash_32_step(monkeypatch):
    monkeypatch.setattr(af2._apple, "is_metal_backend", lambda: False)
    monkeypatch.setenv("BC2_CUDA_MAX_UNCHUNKED_LEN", "384")
    assert af2.SUBBATCH_LADDER == (None, 256, 128, 64, 32)
    dummy = object.__new__(af2.AlphaFoldDesignModel)
    dummy.subbatch_size = "auto"
    dummy.fast_kernels = True
    dummy.attention_backend = "cudnn"

    assert dummy.subbatch_ladder() == (None, 256, 128, 64, 32)
    assert dummy.subbatch_ladder(512, "cudnn") == (256, 128, 64, 32)
    assert af2._narrower_subbatches(af2.SUBBATCH_LADDER, None) == (256, 128, 64, 32)
    assert af2._narrower_subbatches((256, 128, 64, 32), 256) == (128, 64, 32)
    assert af2._narrower_subbatches((256, 128, 64, 32), 64) == (32,)
    assert af2._narrower_subbatches((256, 128, 64, 32), 32) == ()


def test_cuda_error_classification_never_misclassifies_generic_cuda_error_unknown():
    generic_unknown = RuntimeError("XlaRuntimeError: UNKNOWN: CUDA_ERROR_UNKNOWN")
    generic_kernel = RuntimeError("INTERNAL: CUDA_ERROR_UNKNOWN: kernel execution failed")
    unrelated = ValueError("shape mismatch in tensor")
    oom_xla = RuntimeError("RESOURCE_EXHAUSTED: Out of memory while trying to allocate 4.00GiB")
    oom_cuda = RuntimeError("CUDA_ERROR_OUT_OF_MEMORY")
    graph_launch = RuntimeError("INTERNAL: Failed to launch CUDA graph: CUDA_ERROR_UNKNOWN")
    graph_cu = RuntimeError("XlaRuntimeError: cuGraphLaunch failed with status 999")
    cmd_buf_bare = RuntimeError("INTERNAL: command_buffer_thunk unrelated assertion failed")
    cmd_buf_exec = RuntimeError("INTERNAL: failed to execute command buffer: CUDA_ERROR_UNKNOWN")

    assert af2.is_out_of_memory(generic_unknown) is False
    assert af2.is_out_of_memory(generic_kernel) is False
    assert af2.is_out_of_memory(unrelated) is False
    assert af2.is_out_of_memory(graph_launch) is False
    assert af2.is_out_of_memory(oom_xla) is True
    assert af2.is_out_of_memory(oom_cuda) is True

    assert af2.is_cuda_graph_launch_error(generic_unknown) is False
    assert af2.is_cuda_graph_launch_error(generic_kernel) is False
    assert af2.is_cuda_graph_launch_error(unrelated) is False
    assert af2.is_cuda_graph_launch_error(oom_xla) is False
    assert af2.is_cuda_graph_launch_error(cmd_buf_bare) is False
    assert af2.is_cuda_graph_launch_error(graph_launch) is True
    assert af2.is_cuda_graph_launch_error(graph_cu) is True
    assert af2.is_cuda_graph_launch_error(cmd_buf_exec) is True


def test_runtime_oom_steps_down_flash_subbatch_ladder_before_chunked(monkeypatch):
    monkeypatch.setattr(af2._apple, "is_metal_backend", lambda: False)
    monkeypatch.setenv("BC2_CUDA_MAX_UNCHUNKED_LEN", "384")
    monkeypatch.setattr(af2.af_model, "RunModel", _mock_runner_factory())
    monkeypatch.setattr(af2.af_data, "get_model_haiku_params", lambda **kwargs: {})
    monkeypatch.setattr(af2, "executable_fits", lambda _exe: True)

    model = af2.AlphaFoldDesignModel(
        "model_1_multimer_v3",
        data_dir="fixture-only",
        num_recycle=0,
        dropout=False,
        length_bucket_size=32,
        attention_backend="chunked",
        subbatch_size="auto",
    )
    # Simulate a Flash/cuDNN backend where subbatch=256 and 128 OOM at runtime, but 64 succeeds!
    model.attention_backend = "cudnn"
    model.requested_attention_backend = "auto"

    orig_compiled = model._compiled_sequence_gradients
    attempted: list[tuple[str | None, int | None | str]] = []

    def wrapped_compiled(m, complex_shapes, reference_shapes, losses, attention_backend=None, subbatch_size="auto", **kw):
        real_fn = orig_compiled(m, complex_shapes, reference_shapes, losses, "chunked", None, **kw)

        class _SimulatedRuntimeOom:
            def lower(self, *args):
                return SimpleNamespace(compile=lambda: SimpleNamespace())

            def __call__(self, *args):
                attempted.append((attention_backend, subbatch_size))
                if subbatch_size in (None, 256, 128):
                    raise RuntimeError("RESOURCE_EXHAUSTED: Out of memory on L40/4090 capacity cliff")
                return real_fn(*args)

        return _SimulatedRuntimeOom()

    monkeypatch.setattr(model, "_compiled_sequence_gradients", wrapped_compiled)

    states = {"complex": {"binder": _make_protein(70, design=True, seed=1), "target_complex": _make_protein(387, design=False, seed=2)}}
    losses = {
        "plddt_probe": DesignLoss(functools.partial(plddt_loss, prediction_state="complex", chain="binder"), 1.0, frozenset({"complex"}))
    }
    preds, grads, loss = model.sequence_gradients(states, losses, model="model_1_multimer_v3")
    assert np.isfinite(float(loss))
    assert grads["binder"].shape == (70, 20)
    # Must have stepped 256 -> 128 -> 64 WITHOUT ever dropping to 'chunked'!
    assert attempted == [("cudnn", 256), ("cudnn", 128), ("cudnn", 64)]
    assert model.last_attention_backend == "cudnn"
    assert model.last_subbatch_size == 64


def test_cuda_graph_launch_error_surfaces_diagnostic_and_generic_unknown_reraises(monkeypatch):
    monkeypatch.setattr(af2.af_model, "RunModel", _mock_runner_factory())
    monkeypatch.setattr(af2.af_data, "get_model_haiku_params", lambda **kwargs: {})
    monkeypatch.setattr(af2, "executable_fits", lambda _exe: True)

    model = af2.AlphaFoldDesignModel(
        "model_1_multimer_v3",
        data_dir="fixture-only",
        num_recycle=0,
        dropout=False,
        length_bucket_size=32,
        attention_backend="chunked",
        subbatch_size="auto",
    )
    states = {"complex": {"binder": _make_protein(32, design=True, seed=1)}}
    losses = {
        "plddt_probe": DesignLoss(functools.partial(plddt_loss, prediction_state="complex", chain="binder"), 1.0, frozenset({"complex"}))
    }

    def _fail_with(exc_factory):
        calls = []

        class _FailFn:
            def lower(self, *args):
                return SimpleNamespace(compile=lambda: SimpleNamespace())

            def __call__(self, *args):
                calls.append(1)
                raise exc_factory()

        return _FailFn(), calls

    # 1. Narrow CUDA-graph launch error surfaces actionable diagnostic and preserves __cause__
    fail_graph, graph_calls = _fail_with(lambda: RuntimeError("INTERNAL: Failed to launch CUDA graph: CUDA_ERROR_UNKNOWN"))
    monkeypatch.setattr(model, "_compiled_sequence_gradients", lambda *a, **kw: fail_graph)
    with pytest.raises(RuntimeError) as exc_info:
        model.sequence_gradients(states, losses, model="model_1_multimer_v3")
    msg = str(exc_info.value)
    assert "--xla_gpu_enable_command_buffer=" in msg
    assert "XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async" in msg
    assert exc_info.value.__cause__ is not None
    assert "Failed to launch CUDA graph" in str(exc_info.value.__cause__)
    assert len(graph_calls) == 1  # No bogus OOM retry

    # 2. Generic CUDA_ERROR_UNKNOWN (no graph marker) is re-raised directly, never misclassified as OOM or graph fault
    fail_unknown, unknown_calls = _fail_with(lambda: RuntimeError("XlaRuntimeError: UNKNOWN: CUDA_ERROR_UNKNOWN"))
    monkeypatch.setattr(model, "_compiled_sequence_gradients", lambda *a, **kw: fail_unknown)
    with pytest.raises(RuntimeError, match="CUDA_ERROR_UNKNOWN") as exc_info2:
        model.sequence_gradients(states, losses, model="model_1_multimer_v3")
    assert "--xla_gpu_enable_command_buffer=" not in str(exc_info2.value)
    assert exc_info2.value.__cause__ is None
    assert len(unknown_calls) == 1

    # 3. predict() also surfaces CUDA-graph launch diagnostic without swallowing
    fail_pred_graph, _ = _fail_with(lambda: RuntimeError("XlaRuntimeError: cuGraphLaunch failed"))
    monkeypatch.setattr(model, "_compiled_complex_prediction", lambda *a, **kw: fail_pred_graph)
    with pytest.raises(RuntimeError) as exc_info3:
        model.predict(states, model="model_1_multimer_v3")
    msg3 = str(exc_info3.value)
    assert "--xla_gpu_enable_command_buffer=" in msg3
    assert "XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async" in msg3
    assert exc_info3.value.__cause__ is not None


def test_pad_design_chains_overlapping_three_state_shared_chain_invariant():
    """Shared-chain invariant: 3 overlapping states must never leave shared chain x with mismatched lengths."""
    x = _make_protein(50, design=True, seed=1)
    y = _make_protein(50, design=True, seed=2)
    z = _make_protein(50, design=True, seed=3)
    t = _make_protein(23, design=False, seed=4)
    u = _make_protein(23, design=False, seed=5)
    states = {
        "s1": {"x": x, "t": t},
        "s2": {"x": x, "u": u},
        "s3": {"y": y, "z": z, "t": t},
    }
    padded = af2.pad_design_chains(states, bucket_size=32, target_pad_length=0)
    # Shared chains x and t must have identical padded length across every state they appear in
    assert len(padded["s1"]["x"]) == len(padded["s2"]["x"]) == 64
    assert len(padded["s1"]["t"]) == len(padded["s3"]["t"]) == 32
    # Every state total must stay aligned to multiple of 32
    for sname, comp in padded.items():
        assert sum(len(p) for p in comp.values()) % 32 == 0, f"{sname} not aligned: { {k: len(v) for k, v in comp.items()} }"


def test_campaign_grad_bucket_key_distinguishes_pdl1_varlen_192_vs_224():
    """Complex-aligned bucket key: T1..T3 (74,63,70 -> 192) vs T4 (94 -> 224) must have distinct grad bucket keys."""
    from bindcraft import campaign

    targets = {"target": _make_protein(115, design=False, seed=9)}
    k_74 = campaign._grad_length_bucket_key(74, targets, bucket_size=32, target_pad_length=0)
    k_63 = campaign._grad_length_bucket_key(63, targets, bucket_size=32, target_pad_length=0)
    k_70 = campaign._grad_length_bucket_key(70, targets, bucket_size=32, target_pad_length=0)
    k_94 = campaign._grad_length_bucket_key(94, targets, bucket_size=32, target_pad_length=0)
    assert k_74 == k_63 == k_70
    assert k_94 != k_74
    # Warmup _padded_state_shape_key also distinguishes binder=65 (77+115=192) vs binder=94 (109+115=224)
    p65 = af2.pad_design_chains({"c": {"binder": _make_protein(65, design=True), "target": targets["target"]}}, 32)
    p94 = af2.pad_design_chains({"c": {"binder": _make_protein(94, design=True), "target": targets["target"]}}, 32)
    assert campaign._padded_state_shape_key(p65) != campaign._padded_state_shape_key(p94)
