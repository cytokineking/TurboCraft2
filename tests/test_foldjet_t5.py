# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
"""CPU unit tests for Wave 2b T5 FoldJet TriAttn generalization & audit fixes."""
from __future__ import annotations

import tomllib
from pathlib import Path

import haiku as hk
import jax
import jax.ffi
import jax.numpy as jnp
import ml_collections
import numpy as np
import pytest

from bindcraft import _accel_cuda
from bindcraft.af.alphafold.model import modules
from bindcraft.cuda_foldjet import build as fj_build, foldjet_ops


def test_triattn_flags_and_env_identity(monkeypatch):
    monkeypatch.setenv("BC2_CUDA_FOLDJET_TRIMUL", "0")
    monkeypatch.setenv("BC2_CUDA_FOLDJET_TRIATTN", "1")
    monkeypatch.setenv("BC2_CUDA_FOLDJET_TRIATTN_PAD", "0")
    monkeypatch.setenv("BC2_CUDA_FOLDJET_TRIATTN_SPLIT", "0")
    monkeypatch.setenv("BC2_CUDA_FOLDJET_TRIMUL_DXN_MODE", "0")
    monkeypatch.setenv("BC2_CUDA_FOLDJET_TRIATTN_FUSE_F1", "1")
    monkeypatch.setenv("BC2_CUDA_FOLDJET_TRIATTN_FUSE_F3", "1")
    monkeypatch.setenv("BC2_CUDA_FOLDJET_TRIATTN_DB_ATOMIC", "1")
    monkeypatch.setenv("BC2_CUDA_FOLDJET_TRIATTN_FUSE_B3", "1")
    monkeypatch.setenv("BC2_CUDA_FOLDJET_TRIATTN_FUSE_B1", "1")
    monkeypatch.setenv("BC2_CUDA_FOLDJET_TRIATTN_NO_DY_COPY", "1")
    monkeypatch.setenv("BC2_CUDA_FOLDJET_TRIATTN_BM", "64")
    monkeypatch.setenv("BC2_CUDA_FOLDJET_TRIATTN_SCRATCH_POOL", "1")

    f = foldjet_ops.triattn_flags(add_residual=False)
    assert (f & foldjet_ops.TA_FLAG_FUSE_RESIDUAL) == 0
    assert (f & foldjet_ops.TA_FLAG_USE_F1) != 0
    assert (f & foldjet_ops.TA_FLAG_USE_F3) != 0
    assert (f & foldjet_ops.TA_FLAG_DB_ATOMIC) != 0
    assert (f & foldjet_ops.TA_FLAG_USE_B3) != 0
    assert (f & foldjet_ops.TA_FLAG_USE_B1) != 0
    assert (f & foldjet_ops.TA_FLAG_NO_DY_COPY) != 0
    assert (f & foldjet_ops.TA_FLAG_FORCE_BM64) != 0
    assert (f & foldjet_ops.TA_FLAG_FORCE_BM128) == 0
    assert (f & foldjet_ops.TA_FLAG_USE_SPLIT) == 0

    f_res = foldjet_ops.triattn_flags(add_residual=True)
    assert (f_res & foldjet_ops.TA_FLAG_FUSE_RESIDUAL) != 0

    from bindcraft.af2 import AlphaFoldDesignModel

    base_id = AlphaFoldDesignModel._cuda_kernel_env_identity()
    for var, alt in [
        ("BC2_CUDA_FOLDJET_TRIMUL", "1"),
        ("BC2_CUDA_FOLDJET_TRIATTN", "0"),
        ("BC2_CUDA_FOLDJET_TRIATTN_PAD", "1"),
        ("BC2_CUDA_FOLDJET_TRIATTN_SPLIT", "1"),
        ("BC2_CUDA_FOLDJET_TRIMUL_DXN_MODE", "1"),
        ("BC2_CUDA_FOLDJET_TRIATTN_FUSE_F1", "0"),
        ("BC2_CUDA_FOLDJET_TRIATTN_FUSE_F3", "0"),
        ("BC2_CUDA_FOLDJET_TRIATTN_DB_ATOMIC", "0"),
        ("BC2_CUDA_FOLDJET_TRIATTN_FUSE_B3", "0"),
        ("BC2_CUDA_FOLDJET_TRIATTN_FUSE_B1", "0"),
        ("BC2_CUDA_FOLDJET_TRIATTN_NO_DY_COPY", "0"),
        ("BC2_CUDA_FOLDJET_TRIATTN_BM", "128"),
        ("BC2_CUDA_FOLDJET_TRIATTN_SCRATCH_POOL", "0"),
    ]:
        monkeypatch.setenv(var, alt)
        assert AlphaFoldDesignModel._cuda_kernel_env_identity() != base_id, f"{var} missing from compile-cache key"
        monkeypatch.setenv(var, {
            "BC2_CUDA_FOLDJET_TRIMUL": "0",
            "BC2_CUDA_FOLDJET_TRIATTN": "1",
            "BC2_CUDA_FOLDJET_TRIATTN_PAD": "0",
            "BC2_CUDA_FOLDJET_TRIATTN_SPLIT": "0",
            "BC2_CUDA_FOLDJET_TRIMUL_DXN_MODE": "0",
            "BC2_CUDA_FOLDJET_TRIATTN_FUSE_F1": "1",
            "BC2_CUDA_FOLDJET_TRIATTN_FUSE_F3": "1",
            "BC2_CUDA_FOLDJET_TRIATTN_DB_ATOMIC": "1",
            "BC2_CUDA_FOLDJET_TRIATTN_FUSE_B3": "1",
            "BC2_CUDA_FOLDJET_TRIATTN_FUSE_B1": "1",
            "BC2_CUDA_FOLDJET_TRIATTN_NO_DY_COPY": "1",
            "BC2_CUDA_FOLDJET_TRIATTN_BM": "64",
            "BC2_CUDA_FOLDJET_TRIATTN_SCRATCH_POOL": "1",
        }[var])


@pytest.mark.parametrize("length", [64, 128, 192, 200, 208, 256, 480, 640])
def test_can_use_foldjet_triattn_accepts_mult8_without_pad(monkeypatch, length):
    monkeypatch.setenv("BC2_CUDA_FOLDJET_TRIATTN", "1")
    monkeypatch.setenv("BC2_CUDA_FOLDJET_TRIATTN_PAD", "0")
    monkeypatch.setattr(foldjet_ops, "ensure_registered", lambda kind: kind == "triattn")
    ta_cfg = ml_collections.ConfigDict({"orientation": "per_row", "gating": True, "num_head": 4, "key_dim": 128, "value_dim": 128})
    gc = ml_collections.ConfigDict({"subbatch_size": None})
    x = jnp.zeros((length, length, 128), jnp.bfloat16)
    pm = jnp.ones((length, length), jnp.bfloat16)
    ps = jnp.ones((length,), jnp.bfloat16)
    assert foldjet_ops._can_use_foldjet_triattn(ta_cfg, x, pm, ps, global_config=gc)


def test_can_use_foldjet_triattn_rejects_unaligned_when_pad_off(monkeypatch):
    monkeypatch.setenv("BC2_CUDA_FOLDJET_TRIATTN", "1")
    monkeypatch.setenv("BC2_CUDA_FOLDJET_TRIATTN_PAD", "0")
    monkeypatch.setattr(foldjet_ops, "ensure_registered", lambda kind: True)
    ta_cfg = ml_collections.ConfigDict({"orientation": "per_row", "gating": True, "num_head": 4, "key_dim": 128, "value_dim": 128})
    gc = ml_collections.ConfigDict({"subbatch_size": None})
    for length in (56, 195, 244):
        x = jnp.zeros((length, length, 128), jnp.bfloat16)
        pm = jnp.ones((length, length), jnp.bfloat16)
        ps = jnp.ones((length,), jnp.bfloat16)
        assert not foldjet_ops._can_use_foldjet_triattn(ta_cfg, x, pm, ps, global_config=gc)
    monkeypatch.setenv("BC2_CUDA_FOLDJET_TRIATTN_PAD", "1")
    assert foldjet_ops._can_use_foldjet_triattn(
        ta_cfg, jnp.zeros((195, 195, 128), jnp.bfloat16), jnp.ones((195, 195), jnp.bfloat16), jnp.ones((195,), jnp.bfloat16), global_config=gc
    )


@pytest.mark.parametrize("use_dropout,expected_fuse", [(False, True), (True, False), (jnp.array(False), False)])
def test_evoformer_dispatches_foldjet_with_and_without_dropout(monkeypatch, use_dropout, expected_fuse):
    seen: list[tuple[str, bool]] = []

    from bindcraft import _apple
    monkeypatch.setattr(_apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(_accel_cuda, "foldjet_trimul_enabled", lambda: True)
    monkeypatch.setattr(_accel_cuda, "foldjet_triattn_enabled", lambda: True)
    monkeypatch.setattr(foldjet_ops, "_can_use_foldjet_trimul", lambda *a, **k: True)
    monkeypatch.setattr(foldjet_ops, "_can_use_foldjet_triattn", lambda *a, **k: True)

    def _fake_tm(tm_cfg, inp, msk, pseq, *, add_residual=True):
        seen.append(("trimul", add_residual))
        return (inp + jnp.ones_like(inp) * 0.25) if add_residual else (jnp.ones_like(inp) * 0.25)

    def _fake_ta(ta_cfg, inp, msk, pseq, global_config=None, *, add_residual=True):
        seen.append(("triattn", add_residual))
        return (inp + jnp.ones_like(inp) * 0.5) if add_residual else (jnp.ones_like(inp) * 0.5)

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
    params = tr.init(jax.random.PRNGKey(0), acts, masks)
    seen.clear()
    out = tr.apply(params, jax.random.PRNGKey(1), acts, masks)
    assert out["pair"].shape == (8, 8, 8)
    assert seen == [
        ("trimul", expected_fuse),
        ("trimul", expected_fuse),
        ("triattn", expected_fuse),
        ("triattn", expected_fuse),
    ]


def test_source_digest_tracks_local_cuh_and_package_data():
    cu_dir = Path(fj_build.__file__).resolve().parent
    sources, vendor = fj_build._extension_sources("triattn", (12, 0))
    d1 = fj_build._source_digest(sources, vendor)
    assert len(d1) == 16
    assert (cu_dir / "scratch_pool.cuh").is_file()
    assert (cu_dir / "triattn_gen_sm80.cuh").is_file()
    pyproject = tomllib.loads((cu_dir.parents[1] / "pyproject.toml").read_text())
    patterns = pyproject["tool"]["setuptools"]["package-data"]["bindcraft.cuda_foldjet"]
    shipped = {p for pattern in patterns for p in cu_dir.glob(pattern)}
    required = {p for p in cu_dir.rglob("*") if p.suffix in {".cu", ".cuh", ".inc", ".md", ".txt"}}
    assert not required - shipped
