# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
"""CPU unit tests for Wave 2d T15 easy wins (fused dropout, pipelined cf-af2 parse, parallel nvcc)."""
from __future__ import annotations

import concurrent.futures
import os
import re
import signal
import subprocess
import sys
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import haiku as hk
import jax
import jax.numpy as jnp
import ml_collections
import numpy as np
import pytest

from bindcraft import _accel_cuda, _cfaf2_validator as cfv, _cuda_batched_val
from bindcraft.af.alphafold.model import modules
from bindcraft.af2 import AlphaFoldDesignModel
from bindcraft.cuda_foldjet import build as fj_build, foldjet_ops
from bindcraft.protein import Protein, ResidueFlags, StructurePrediction
from tests.conftest import make_chain


# ---------------------------------------------------------------------------
# Win #1: Fused FoldJet production dropout (flags, cache key, RNG/axis parity)
# ---------------------------------------------------------------------------

def test_fused_dropout_env_flag_and_cache_identity(monkeypatch):
    monkeypatch.delenv("BC2_CUDA_FOLDJET_FUSED_DROPOUT", raising=False)
    assert not foldjet_ops.foldjet_fused_dropout_enabled()
    base_id = AlphaFoldDesignModel._cuda_kernel_env_identity()
    monkeypatch.setenv("BC2_CUDA_FOLDJET_FUSED_DROPOUT", "1")
    assert foldjet_ops.foldjet_fused_dropout_enabled()
    assert AlphaFoldDesignModel._cuda_kernel_env_identity() != base_id


@pytest.mark.parametrize("rate", [0.0, 0.25, 0.5])
def test_bf16_dropout_exact_rounding_exhaustive(rate):
    u16 = jnp.arange(65536, dtype=jnp.uint16)
    x_bf = jax.lax.bitcast_convert_type(u16, jnp.bfloat16)
    x_f32 = x_bf.astype(jnp.float32)
    fin = np.isfinite(np.asarray(x_f32))
    kr = 1.0 - jnp.where(True, rate, 0)  # Same weak denominator as apply_dropout.
    inv_kr = jnp.float32(1.0) / jnp.float32(kr)
    ref = np.asarray(jax.lax.bitcast_convert_type((x_bf / kr).astype(jnp.bfloat16), jnp.uint16))
    got = np.asarray(jax.lax.bitcast_convert_type((x_f32 * inv_kr).astype(jnp.bfloat16), jnp.uint16))
    assert np.array_equal(ref[fin], got[fin])


@pytest.mark.parametrize("knob,value", [("F1_MT1", "0"), ("F3_NW4", "1")])
def test_triattn_tile_override_invalidates_compile_cache(monkeypatch, knob, value):
    name = "BC2_CUDA_FOLDJET_TRIATTN_" + knob
    monkeypatch.delenv(name, raising=False)
    original = AlphaFoldDesignModel._cuda_kernel_env_identity()
    monkeypatch.setenv(name, value)
    assert AlphaFoldDesignModel._cuda_kernel_env_identity() != original


@pytest.mark.parametrize("cc,ending,overrides,expected", [
    pytest.param((12, 0), False, {"FUSE_F1": "1", "FUSE_F3": "0"},
                 {"USE_F1", "F1_MT1"}, id="partial-fusion"),
    pytest.param((12, 0), False, {}, {"USE_F1", "F1_MT1", "USE_F3"}, id="sm120-default"),
    pytest.param((12, 0), True, {"F1_MT1": "0"}, {"USE_F1", "USE_F3"}, id="sm120-mt2"),
    pytest.param((12, 0), True, {"F3_NW4": "1"},
                 {"USE_F1", "F1_MT1", "USE_F3", "F3_NW4"}, id="sm120-force-nw4"),
    pytest.param((12, 0), True, {"SPLIT": "1"}, {"USE_SPLIT", "USE_F3"}, id="split-qkv"),
    pytest.param((9, 0), True, {"F1_MT1": "1", "F3_NW4": "1"}, None, id="hopper"),
])
def test_triattn_capture_workspace_and_dispatch(monkeypatch, cc, ending, overrides, expected):
    """Lower the real VJP to check both call ABIs without loading a CUDA library."""
    monkeypatch.setenv("BC2_CUDA_FOLDJET_CMDBUF", "1")
    monkeypatch.setenv("BC2_CUDA_FOLDJET_CUBLASLT", "0")
    prefix = "BC2_CUDA_FOLDJET_TRIATTN_"
    for knob in ("FUSE_F1", "FUSE_F3", "F1_MT1", "F3_NW4", "SPLIT", "FUSE_B3", "FUSE_B1"):
        monkeypatch.delenv(prefix + knob, raising=False)
    for knob, value in overrides.items():
        monkeypatch.setenv(prefix + knob, value)
    hopper = cc == (9, 0)
    monkeypatch.setattr(_accel_cuda, "cuda_compute_capability", lambda: cc)
    lib = SimpleNamespace(
        tc2_fj_triattn_fwd_scratch_bytes=lambda *_: 1024,
        tc2_fj_triattn_bwd_drop_scratch_bytes=lambda *_: 2048,
        tc2_fj_triattn_slab_count_ns=lambda *_: 1,
    )
    monkeypatch.setattr(foldjet_ops, "_LIBS", {"triattn": lib})
    monkeypatch.setattr(foldjet_ops, "_META", {"triattn_sm90" if hopper else "triattn_sm120": 1})
    monkeypatch.setattr(foldjet_ops, "_CAPTURE_READY", {"triattn"})
    length = 464 if ending else 72

    def objective(x):
        w = jnp.ones((128, 128), x.dtype)
        v = jnp.ones((128,), x.dtype)
        return foldjet_ops.foldjet_triattn_residual(
            x, jnp.ones((length,), jnp.uint8), ending=ending,
            wq=w, wk=w, wv=w, wg=w, wb=w[:4], gb=v, wo=w, bo=v, gamma=v, beta=v,
            drop_keep=None if hopper else jnp.ones((length, 128), jnp.uint8),
            drop_kr=None if hopper else jnp.array([0.75]),
        ).sum()

    spec = jax.ShapeDtypeStruct((length, length, 128), jnp.bfloat16)
    try:
        ir = jax.jit(jax.grad(objective)).lower(spec).as_text()
    finally:
        foldjet_ops._make_triattn_op_sm80.cache_clear()  # Release the synthetic library.
    for direction in ("fwd", "bwd_dx"):
        suffix = "_cmd" if hopper else "_arena_drop_cmd"
        target = f"tc2_fj_triattn_{direction}{suffix}"
        call, = (line for line in ir.splitlines() if target in line)
        assert f"transposed = {int(ending)} :" in call
        if hopper:
            assert "add_res = 1 :" in call and "flags =" not in call
            continue
        assert "tensor<33554432xui8>" in call
        flags = int(re.search(r"flags = (\d+) :", call).group(1))
        options = ("USE_F1", "F1_MT1", "USE_F3", "F3_NW4", "USE_SPLIT")
        assert {name for name in options if flags & getattr(foldjet_ops, "TA_FLAG_" + name)} == expected


@pytest.mark.parametrize("use_dropout", [True, jnp.array(True), jnp.array(False)])
def test_evoformer_fused_dropout_rng_and_broadcast_axis_parity(monkeypatch, use_dropout):
    from bindcraft import _apple

    monkeypatch.setattr(_apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(_accel_cuda, "foldjet_trimul_enabled", lambda: True)
    monkeypatch.setattr(_accel_cuda, "foldjet_triattn_enabled", lambda: True)
    monkeypatch.setenv("BC2_CUDA_FOLDJET_FUSED_DROPOUT", "1")
    monkeypatch.setattr(foldjet_ops, "_can_use_foldjet_trimul", lambda *a, **k: True)
    monkeypatch.setattr(foldjet_ops, "_can_use_foldjet_triattn", lambda *a, **k: True)
    monkeypatch.setattr(foldjet_ops, "_is_sm90_target", lambda kind: False)

    calls: list[dict] = []

    def _fake_tm(tm_cfg, inp, msk, pseq, *, add_residual=True, drop_keep=None, drop_kr=None):
        calls.append({"op": "trimul", "add_res": add_residual, "keep": drop_keep, "kr": drop_kr})
        return inp + 0.25 if add_residual else jnp.full_like(inp, 0.25)

    def _fake_ta(ta_cfg, inp, msk, pseq, global_config=None, *, add_residual=True, drop_keep=None, drop_kr=None):
        calls.append({"op": "triattn", "add_res": add_residual, "keep": drop_keep, "kr": drop_kr})
        return inp + 0.5 if add_residual else jnp.full_like(inp, 0.5)

    monkeypatch.setattr(_accel_cuda, "maybe_foldjet_trimul_residual", _fake_tm)
    monkeypatch.setattr(_accel_cuda, "maybe_foldjet_triattn_residual", _fake_ta)

    cfg = ml_collections.ConfigDict({
        "msa_row_attention_with_pair_bias": {"dropout_rate": 0.0, "gating": True, "num_head": 2, "orientation": "per_row", "shared_dropout": True},
        "msa_column_attention": {"dropout_rate": 0.0, "gating": True, "num_head": 2, "orientation": "per_column", "shared_dropout": True},
        "msa_transition": {"dropout_rate": 0.0, "num_intermediate_factor": 2, "orientation": "per_row", "shared_dropout": True},
        "outer_product_mean": {"first": True, "chunk_size": 16, "dropout_rate": 0.0, "num_outer_channel": 4, "orientation": "per_row", "shared_dropout": True},
        "triangle_attention_starting_node": {"dropout_rate": 0.25, "gating": True, "num_head": 2, "orientation": "per_row", "shared_dropout": True},
        "triangle_attention_ending_node": {"dropout_rate": 0.25, "gating": True, "num_head": 2, "orientation": "per_column", "shared_dropout": True},
        "triangle_multiplication_outgoing": {"dropout_rate": 0.25, "equation": "ikc,jkc->ijc", "num_intermediate_channel": 8, "orientation": "per_row", "shared_dropout": True, "fuse_projection_weights": True},
        "triangle_multiplication_incoming": {"dropout_rate": 0.25, "equation": "kjc,kic->ijc", "num_intermediate_channel": 8, "orientation": "per_row", "shared_dropout": True, "fuse_projection_weights": True},
        "pair_transition": {"dropout_rate": 0.0, "num_intermediate_factor": 2, "orientation": "per_row", "shared_dropout": True},
    })
    gc = ml_collections.ConfigDict({"bfloat16": True, "bfloat16_output": False, "subbatch_size": None, "use_remat": False, "zero_init": False, "fast_kernels": True, "deterministic": False})

    def _run(acts, masks):
        return modules.EvoformerIteration(cfg, gc, is_extra_msa=False, name="evo")(acts, masks, use_dropout=use_dropout)

    tr = hk.transform(_run)
    acts = {"msa": jnp.zeros((2, 8, 8), jnp.bfloat16), "pair": jnp.zeros((8, 8, 8), jnp.bfloat16)}
    masks = {"msa": jnp.ones((2, 8), jnp.bfloat16), "pair": jnp.ones((8, 8), jnp.bfloat16), "pair_seq": jnp.ones((8,), jnp.bfloat16)}
    rng = jax.random.PRNGKey(17)
    params = tr.init(jax.random.PRNGKey(0), acts, masks)
    calls.clear()
    monkeypatch.setenv("BC2_CUDA_FOLDJET_FUSED_DROPOUT", "1")
    tr.apply(params, rng, acts, masks)

    assert [c["op"] for c in calls] == ["trimul", "trimul", "triattn", "triattn"]
    assert all(c["add_res"] is True for c in calls)
    assert all(c["keep"].shape == (8, 8) and c["keep"].dtype == jnp.uint8 for c in calls)
    assert all(c["kr"].shape == (1,) and c["kr"].dtype == jnp.float32 for c in calls)

    # Compare against real unfused modules.dropout_wrapper + apply_dropout on identical RNG & delta!
    fused_calls = list(calls)
    calls.clear()
    monkeypatch.setenv("BC2_CUDA_FOLDJET_FUSED_DROPOUT", "0")

    def _fake_tm_exact(tm_cfg, inp, msk, pseq, *, add_residual=True, drop_keep=None, drop_kr=None):
        delta = jnp.broadcast_to(jnp.arange(8, dtype=jnp.bfloat16) * jnp.bfloat16(0.125), inp.shape)
        if drop_keep is not None:
            inv_kr = jnp.float32(1.0) / drop_kr.reshape(())
            scaled = jnp.where(drop_keep[None, :, :] != 0, delta.astype(jnp.float32) * inv_kr, jnp.float32(0.0)).astype(jnp.bfloat16)
            return inp + scaled
        return inp + delta if add_residual else delta

    def _fake_ta_exact(ta_cfg, inp, msk, pseq, global_config=None, *, add_residual=True, drop_keep=None, drop_kr=None):
        delta = jnp.broadcast_to(jnp.arange(8, dtype=jnp.bfloat16) * jnp.bfloat16(0.25), inp.shape)
        bdim = 0 if str(ta_cfg.orientation) == "per_row" else 1
        if drop_keep is not None:
            inv_kr = jnp.float32(1.0) / drop_kr.reshape(())
            k_exp = jnp.expand_dims(drop_keep, axis=bdim)
            scaled = jnp.where(k_exp != 0, delta.astype(jnp.float32) * inv_kr, jnp.float32(0.0)).astype(jnp.bfloat16)
            return inp + scaled
        return inp + delta if add_residual else delta

    monkeypatch.setattr(_accel_cuda, "maybe_foldjet_trimul_residual", _fake_tm_exact)
    monkeypatch.setattr(_accel_cuda, "maybe_foldjet_triattn_residual", _fake_ta_exact)
    out_unfused = tr.apply(params, rng, acts, masks)
    monkeypatch.setenv("BC2_CUDA_FOLDJET_FUSED_DROPOUT", "1")
    out_fused_exact = tr.apply(params, rng, acts, masks)
    # Bitwise equality proves exact RNG key draw, exact broadcast axis (per_row vs per_column), and exact rounding!
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(out_fused_exact["pair"], jnp.uint16)),
        np.asarray(jax.lax.bitcast_convert_type(out_unfused["pair"], jnp.uint16)),
    )
    expected_kr = 1.0 - float(jnp.where(use_dropout, 0.25, 0))
    for c in fused_calls:
        np.testing.assert_allclose(np.asarray(c["kr"]), np.asarray([expected_kr], np.float32), rtol=0, atol=0)


def test_evoformer_fused_dropout_falls_back_on_sm90_or_unshared(monkeypatch):
    from bindcraft import _apple

    monkeypatch.setattr(_apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(_accel_cuda, "foldjet_trimul_enabled", lambda: True)
    monkeypatch.setattr(_accel_cuda, "foldjet_triattn_enabled", lambda: True)
    monkeypatch.setenv("BC2_CUDA_FOLDJET_FUSED_DROPOUT", "1")
    monkeypatch.setattr(foldjet_ops, "_can_use_foldjet_trimul", lambda *a, **k: True)
    monkeypatch.setattr(foldjet_ops, "_can_use_foldjet_triattn", lambda *a, **k: True)
    monkeypatch.setattr(foldjet_ops, "_is_sm90_target", lambda kind: kind == "trimul")

    seen: list[tuple[str, bool, bool]] = []

    def _fake_tm(tm_cfg, inp, msk, pseq, *, add_residual=True, drop_keep=None, drop_kr=None):
        seen.append(("trimul", add_residual, drop_keep is not None))
        return inp

    def _fake_ta(ta_cfg, inp, msk, pseq, global_config=None, *, add_residual=True, drop_keep=None, drop_kr=None):
        seen.append(("triattn", add_residual, drop_keep is not None))
        return inp

    monkeypatch.setattr(_accel_cuda, "maybe_foldjet_trimul_residual", _fake_tm)
    monkeypatch.setattr(_accel_cuda, "maybe_foldjet_triattn_residual", _fake_ta)

    cfg = ml_collections.ConfigDict({
        "msa_row_attention_with_pair_bias": {"dropout_rate": 0.0, "gating": True, "num_head": 2, "orientation": "per_row", "shared_dropout": True},
        "msa_column_attention": {"dropout_rate": 0.0, "gating": True, "num_head": 2, "orientation": "per_column", "shared_dropout": True},
        "msa_transition": {"dropout_rate": 0.0, "num_intermediate_factor": 2, "orientation": "per_row", "shared_dropout": True},
        "outer_product_mean": {"first": True, "chunk_size": 16, "dropout_rate": 0.0, "num_outer_channel": 4, "orientation": "per_row", "shared_dropout": True},
        "triangle_attention_starting_node": {"dropout_rate": 0.25, "gating": True, "num_head": 2, "orientation": "per_row", "shared_dropout": False},
        "triangle_attention_ending_node": {"dropout_rate": 0.25, "gating": True, "num_head": 2, "orientation": "per_column", "shared_dropout": True},
        "triangle_multiplication_outgoing": {"dropout_rate": 0.25, "equation": "ikc,jkc->ijc", "num_intermediate_channel": 8, "orientation": "per_row", "shared_dropout": True, "fuse_projection_weights": True},
        "triangle_multiplication_incoming": {"dropout_rate": 0.25, "equation": "kjc,kic->ijc", "num_intermediate_channel": 8, "orientation": "per_row", "shared_dropout": True, "fuse_projection_weights": True},
        "pair_transition": {"dropout_rate": 0.0, "num_intermediate_factor": 2, "orientation": "per_row", "shared_dropout": True},
    })
    gc = ml_collections.ConfigDict({"bfloat16": True, "bfloat16_output": False, "subbatch_size": None, "use_remat": False, "zero_init": False, "fast_kernels": True, "deterministic": False})
    tr = hk.transform(lambda a, m: modules.EvoformerIteration(cfg, gc, is_extra_msa=False, name="evo")(a, m, use_dropout=True))
    acts = {"msa": jnp.zeros((2, 8, 8), jnp.bfloat16), "pair": jnp.zeros((8, 8, 8), jnp.bfloat16)}
    masks = {"msa": jnp.ones((2, 8), jnp.bfloat16), "pair": jnp.ones((8, 8), jnp.bfloat16), "pair_seq": jnp.ones((8,), jnp.bfloat16)}
    params = tr.init(jax.random.PRNGKey(0), acts, masks)
    seen.clear()
    tr.apply(params, jax.random.PRNGKey(1), acts, masks)
    assert seen == [
        ("trimul", False, False),   # sm_90a -> unfused delta
        ("trimul", False, False),   # sm_90a -> unfused delta
        ("triattn", False, False),  # shared_dropout=False -> unfused delta
        ("triattn", True, True),    # sm_120/80 + shared_dropout=True -> fused!
    ]

    # Weak JAX denominators round differently for these three rates. Only 0.5 may fuse.
    monkeypatch.setattr(foldjet_ops, "_is_sm90_target", lambda kind: False)
    cfg.triangle_multiplication_outgoing.dropout_rate = 0.1
    cfg.triangle_multiplication_incoming.dropout_rate = 0.15
    cfg.triangle_attention_starting_node.shared_dropout = True
    cfg.triangle_attention_starting_node.dropout_rate = 0.3
    cfg.triangle_attention_ending_node.dropout_rate = 0.5
    seen.clear()
    tr.apply(params, jax.random.PRNGKey(1), acts, masks)
    assert [fused for _, _, fused in seen] == [False, False, False, True]


# ---------------------------------------------------------------------------
# Win #3: Pipelined cf-af2 result parsing (overlap, ordering, fallback safety)
# ---------------------------------------------------------------------------

def _mk_complex(tag_val: float, n_b: int = 64, n_t: int = 115) -> dict[str, Protein]:
    b = make_chain(n_b, (tag_val, 0.0, 0.0), flags=int(ResidueFlags.DESIGN), aa_idx=0)
    t = make_chain(n_t, (10.0, 0.0, 0.0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), aa_idx=2)
    return {"binder": b, "target_p": t}


def _fake_sp(iptm: float) -> StructurePrediction:
    return StructurePrediction(protein_complex={}, metrics={"iptm": np.float32(iptm), "ptm": np.float32(iptm)})


def test_cfaf2_pipeline_overlaps_parse_and_preserves_order(monkeypatch, tmp_path):
    monkeypatch.setenv("BC2_CUDA_CFAF2_VAL", "1")
    monkeypatch.setenv("BC2_CUDA_CFAF2_PIPELINE", "1")
    work_root = tmp_path / "work"
    work_root.mkdir()
    events: list[tuple[str, int, float]] = []
    ev_lock = threading.Lock()
    dropped: list[bool] = []
    closed: list[bool] = []

    class _FakeServer:
        def __init__(self):
            self.work_root = work_root
            self.call_idx = 0

        def run_job(self, in_dir, out_pdb, *, recycles=3, raw_confidences=False):
            idx = self.call_idx
            self.call_idx += 1
            with ev_lock:
                events.append(("fold_start", idx, time.perf_counter()))
            time.sleep(0.06)
            out_pdb.write_text(f"JOB:{idx}", encoding="utf-8")
            with ev_lock:
                events.append(("fold_end", idx, time.perf_counter()))
            return 60.0, 58.0, ""

    srv = _FakeServer()
    fake_pool = SimpleNamespace(
        get=lambda *a, **k: srv,
        close_one=lambda s: closed.append(True),
        drop=lambda s: dropped.append(True),
    )
    monkeypatch.setattr(cfv, "_POOL", fake_pool)
    monkeypatch.setattr(cfv, "find_cfaf2_binary", lambda: "/fake/cf-af2")
    monkeypatch.setattr(cfv, "find_cfaf2_weights", lambda name: tmp_path)
    monkeypatch.setattr(
        cfv, "write_cfaf2_input",
        lambda in_dir, comp, **k: (in_dir.mkdir(parents=True, exist_ok=True), (179, {"binder": slice(0, 64), "target_p": slice(64, 179)}, ("binder", "target_p"), (64, 115)))[1],
    )

    def _fake_parse_pdb(out_pdb: Path, length: int):
        idx = int(out_pdb.read_text().split(":")[1])
        with ev_lock:
            events.append(("parse_start", idx, time.perf_counter()))
        time.sleep(0.03)
        with ev_lock:
            events.append(("parse_end", idx, time.perf_counter()))
        return np.zeros((length, 37, 3), np.float32), np.ones((length, 37), bool)

    monkeypatch.setattr(cfv, "parse_cfaf2_pdb_atom37", _fake_parse_pdb)
    monkeypatch.setattr(
        cfv, "parse_cfaf2_confidences",
        lambda out_pdb, length, **k: (
            np.ones((length,), np.float32),
            np.zeros((length, length), np.float32),
            float(out_pdb.read_text().split(":")[1]) / 10.0,
            float(out_pdb.read_text().split(":")[1]) / 10.0,
        ),
    )
    monkeypatch.setattr(
        cfv, "_prediction_from_cfaf2_outputs",
        lambda comp, cnames, slices, atoms, mask, plddt, pae, ptm, iptm, **k: _fake_sp(iptm),
    )

    model = SimpleNamespace(is_validation=True, dropout=False, num_recycle=3, target_flexibility=0.0, large_complex_initialization=False, multi_chain_binders=(), fast_kernels=True)
    # Put an ineligible monomer at slot 2 to test mixed-order preservation.
    comps = [_mk_complex(0.0), _mk_complex(1.0), {"binder": make_chain(64, (0.0, 0.0, 0.0), flags=int(ResidueFlags.DESIGN))}, _mk_complex(3.0)]
    out = cfv.predict_complexes_cfaf2_pipelined(model, comps, "model_1_ptm", pipeline=True)

    assert len(out) == 4
    assert float(out[0].metrics["iptm"]) == pytest.approx(0.0)
    assert float(out[1].metrics["iptm"]) == pytest.approx(0.1)
    assert out[2] is None
    assert float(out[3].metrics["iptm"]) == pytest.approx(0.2)
    assert closed == [True] and dropped == []
    assert list(work_root.iterdir()) == []  # zero leaked job dirs

    # Confirm genuine overlap: parse_start of job 0 occurs BEFORE fold_end of job 1.
    ts = {(kind, idx): t for kind, idx, t in events}
    assert ts[("parse_start", 0)] < ts[("fold_end", 1)]
    assert ts[("parse_start", 1)] < ts[("fold_end", 2)]


@pytest.mark.parametrize("pipeline,parse_error", [("1", False), ("0", False), ("1", True)])
def test_cfaf2_job_failure_isolated_to_one_candidate(monkeypatch, tmp_path, pipeline, parse_error):
    monkeypatch.setenv(cfv.ENV_ENABLE, "1")
    monkeypatch.setenv(cfv.ENV_PIPELINE_PARSE, pipeline)
    monkeypatch.setenv(cfv.ENV_MAX_RESIDENT, "0")
    monkeypatch.setattr(cfv, "_POOL", cfv._CfAf2ServerPool())
    monkeypatch.setattr(cfv, "find_cfaf2_binary", lambda: "/fake/cf-af2")
    monkeypatch.setattr(cfv, "find_cfaf2_weights", lambda name: tmp_path)
    servers = []

    class Server:
        def __init__(self, *args, **kwargs):
            self.work_root = tmp_path / str(len(servers))
            self.work_root.mkdir()
            self.jobs = 0
            servers.append(self)

        def run_job(self, in_dir, out_pdb, **kwargs):
            self.jobs += 1
            if self.jobs == 2:
                raise RuntimeError("recoverable job error")
            out_pdb.write_text(self.work_root.name)

        def close(self):
            self.work_root.rmdir()  # Must be empty, including any pending parse.

    def parse(out_pdb, length):
        if parse_error and out_pdb.read_text() == "0":
            raise ValueError("corrupt first result")
        return np.zeros((length, 37, 3), np.float32), np.ones((length, 37), bool)

    monkeypatch.setattr(cfv, "CfAf2Server", Server)
    monkeypatch.setattr(cfv, "parse_cfaf2_pdb_atom37", parse)
    monkeypatch.setattr(cfv, "parse_cfaf2_confidences", lambda *a, **k: (None, None, 0.8, 0.8))
    monkeypatch.setattr(cfv, "_prediction_from_cfaf2_outputs", lambda *a, **k: _fake_sp(0.8))
    comps = [_mk_complex(float(i)) for i in range(3)]
    keys = jax.random.split(jax.random.PRNGKey(42), len(comps))
    fallback = []

    def predict(comp, *args, key):
        idx = next(i for i, candidate in enumerate(comps) if candidate is comp)
        np.testing.assert_array_equal(key, keys[idx])
        fallback.append(idx)
        return _fake_sp(0.1)

    model = SimpleNamespace(is_validation=True, _predict_complex=predict)
    out = _cuda_batched_val._predict_serial_complexes(
        model, comps, "model_1_ptm", 1.0, 1.0, 1.0, 1.0, keys=keys,
    )
    assert [float(x.metrics["iptm"]) for x in out] == pytest.approx([0.1 if parse_error else 0.8, 0.1, 0.8])
    assert fallback == ([0, 1] if parse_error else [1])
    assert [s.jobs for s in servers] == [2, 1]
    assert not list(tmp_path.iterdir())


def _run_signal_pipeline(root):
    """Child process with real job IPC. Keep the first parse in flight during job two."""
    cfv._default_work_root = lambda: str(root)

    def parse(out_pdb, length):
        (root / "parsing").touch()
        while not (root / "release").exists():
            time.sleep(0.005)
        if out_pdb.is_file():
            (root / "drained").touch()
        raise ValueError("synthetic result")

    cfv.parse_cfaf2_pdb_atom37 = parse
    cfv.predict_complexes_cfaf2_pipelined(
        SimpleNamespace(is_validation=True), [_mk_complex(0.0), _mk_complex(1.0)],
        "model_1_ptm", pipeline=True,
    )


def test_sigterm_drains_transient_pipeline(monkeypatch, tmp_path):
    daemon = tmp_path / "mock-daemon"
    daemon.write_text("""#!/usr/bin/env python3
import os, sys, time
from pathlib import Path
serve = Path(next(s.split('=', 1)[1] for s in sys.argv if s.startswith('--serve=')))
root = Path(__file__).parent
(root / 'pid').write_text(str(os.getpid()))
job = serve / '000001.job'
deadline = time.monotonic() + 15
while not job.exists():
    if time.monotonic() >= deadline:
        sys.exit(1)
    time.sleep(0.005)
Path(job.read_text().splitlines()[1].split('=', 1)[1]).touch()
job.with_suffix('.tmp').write_text('0')
job.with_suffix('.tmp').rename(job.with_suffix('.done'))
time.sleep(15)
""")
    daemon.chmod(0o755)
    weights = tmp_path / "af3am-model_1_ptm"
    weights.mkdir()
    (weights / "w").write_bytes(b"fixture")
    monkeypatch.setenv(cfv.ENV_ENABLE, "1")
    monkeypatch.setenv(cfv.ENV_MAX_RESIDENT, "0")
    monkeypatch.setenv(cfv.ENV_BIN, str(daemon))
    monkeypatch.setenv(cfv.ENV_WEIGHTS, str(weights))
    child = """import sys
from pathlib import Path
from tests.test_t15_easywins import _run_signal_pipeline
_run_signal_pipeline(Path(sys.argv[1]))
"""
    worker = subprocess.Popen([sys.executable, "-c", child, str(tmp_path)])
    try:
        deadline = time.monotonic() + 15
        while not ((tmp_path / "parsing").exists() and list(tmp_path.rglob("000002.job"))):
            assert worker.poll() is None and time.monotonic() < deadline
            time.sleep(0.02)
        assert len(list(tmp_path.rglob("tc2_cfjob_*"))) == 2
        worker.send_signal(signal.SIGTERM)
        (tmp_path / "release").touch()
        assert worker.wait(timeout=5) == -signal.SIGTERM
        assert (tmp_path / "drained").exists()
        assert not list(tmp_path.glob("tc2_cfaf2_*"))
        with pytest.raises(ProcessLookupError):
            os.kill(int((tmp_path / "pid").read_text()), 0)
    finally:
        if worker.poll() is None:
            worker.kill()
            worker.wait(timeout=3)


# ---------------------------------------------------------------------------
# Win #4: Parallel TU compilation in bindcraft.cuda_foldjet.build
# ---------------------------------------------------------------------------

def test_cold_dual_build_shares_nvcc_budget_and_cache(monkeypatch, tmp_path):
    """Two simultaneous prebuilds contend for the same two cold destinations."""
    monkeypatch.setattr(fj_build, "_find_nvcc", lambda: "/fake/nvcc")
    monkeypatch.setattr(fj_build, "_cache_dir", lambda: tmp_path)
    monkeypatch.setenv("BC2_CUDA_FOLDJET_NVCC_JOBS", "2")
    lock = threading.Lock()
    start = threading.Barrier(2)
    busy = peak = links = 0

    def run(cmd, **kwargs):
        nonlocal busy, peak, links
        with lock:
            busy += 1
            peak = max(peak, busy)
            links += int("-shared" in cmd)
        time.sleep(0.03)
        Path(cmd[cmd.index("-o") + 1]).write_bytes(b"compiled")
        with lock:
            busy -= 1
        return subprocess.CompletedProcess(cmd, 0)

    def prebuild():
        start.wait(timeout=5)
        return fj_build.prebuild_extensions(cc=(9, 0), with_ffi=False)

    monkeypatch.setattr(fj_build, "subprocess", SimpleNamespace(run=run))
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(prebuild) for _ in range(2)]
        first, second = [future.result() for future in futures]
    assert first == second
    assert set(first) == {"trimul", "triattn"}
    assert all(path.read_bytes() == b"compiled" for path in first.values())
    assert (peak, links) == (2, 2)


def test_build_extension_compiles_tus_in_parallel_and_links_in_order(monkeypatch, tmp_path):
    monkeypatch.setattr(fj_build, "_find_nvcc", lambda: "/fake/nvcc")
    monkeypatch.setattr(fj_build, "_cache_dir", lambda: tmp_path)
    monkeypatch.setattr(fj_build, "_cuda_include_dirs", lambda: [])
    monkeypatch.setattr(fj_build, "_cuda_lib_link_args", lambda with_lt=False: ["-lcublas"])
    monkeypatch.setenv("BC2_CUDA_FOLDJET_NVCC_JOBS", "4")

    active = 0
    max_active = 0
    lock = threading.Lock()
    link_cmd_seen: list[list[str]] = []

    def _fake_run(cmd, capture_output=True, text=True):
        nonlocal active, max_active
        if "-c" in cmd:
            with lock:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.12)
            out_idx = cmd.index("-o") + 1
            Path(cmd[out_idx]).write_bytes(b"obj")
            with lock:
                active -= 1
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        link_cmd_seen.append(list(cmd))
        out_idx = cmd.index("-o") + 1
        Path(cmd[out_idx]).write_bytes(b"so")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(fj_build.subprocess, "run", _fake_run)
    so = fj_build.build_extension("trimul", cc=(9, 0), with_ffi=False, force=True)
    assert so.is_file()
    assert max_active >= 2, f"expected parallel nvcc compiles, got max_active={max_active}"
    assert len(link_cmd_seen) == 1
    obj_names = [Path(tok).name for tok in link_cmd_seen[0] if tok.endswith(".o")]
    assert obj_names == [
        "foldjet_trimul_sm90_ffi.o",
        "trimul_sm90_k1k3_tu.o",
        "trimul_sm90_b1_tu.o",
        "trimul_sm90_b7_tu.o",
    ]


def test_build_extension_aggregates_parallel_tu_errors(monkeypatch, tmp_path):
    monkeypatch.setattr(fj_build, "_find_nvcc", lambda: "/fake/nvcc")
    monkeypatch.setattr(fj_build, "_cache_dir", lambda: tmp_path)
    monkeypatch.setattr(fj_build, "_cuda_include_dirs", lambda: [])
    monkeypatch.setattr(fj_build, "_cuda_lib_link_args", lambda with_lt=False: ["-lcublas"])
    monkeypatch.setenv("BC2_CUDA_FOLDJET_NVCC_JOBS", "4")

    def _fake_run(cmd, capture_output=True, text=True):
        if "-c" in cmd:
            cu_name = next(Path(t).name for t in cmd if t.endswith(".cu"))
            if "b1_tu" in cu_name or "b7_tu" in cu_name:
                return SimpleNamespace(returncode=1, stdout="", stderr=f"syntax err in {cu_name}")
            out_idx = cmd.index("-o") + 1
            Path(cmd[out_idx]).write_bytes(b"obj")
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        raise AssertionError("link must not run when compilation fails")

    monkeypatch.setattr(fj_build.subprocess, "run", _fake_run)
    with pytest.raises(RuntimeError) as exc_info:
        fj_build.build_extension("trimul", cc=(9, 0), with_ffi=False, force=True)
    msg = str(exc_info.value)
    assert "trimul_sm90_b1_tu.cu" in msg
    assert "trimul_sm90_b7_tu.cu" in msg
    assert msg.index("b1_tu") < msg.index("b7_tu")
