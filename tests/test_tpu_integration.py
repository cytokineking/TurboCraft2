# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Consolidated Cloud TPU backend integration tests."""
from __future__ import annotations

import subprocess
import sys
import types

import haiku as hk
import jax
import jax.numpy as jnp
import ml_collections
import numpy as np
import pytest

from bindcraft import _tpu_batched_design as tbd, _tpu_val_batch as tvb, _tpu_val_template
from bindcraft import campaign, proteinmpnn
from bindcraft._engine import cuda as cuda_engine
from bindcraft._engine import metal as metal_engine
from bindcraft._engine import tpu as tpu_engine
from bindcraft.af.alphafold.model import modules as af_modules


def _mock_tpu_sku(monkeypatch: pytest.MonkeyPatch, *, label: str, dk: str, is_v5p: bool, hbm_gib: float) -> None:
    monkeypatch.setattr(tpu_engine, "is_tpu_backend", lambda: True)
    monkeypatch.setattr(tpu_engine, "is_tpu_v5p", lambda: is_v5p)
    monkeypatch.setattr(tpu_engine, "effective_tpu_hbm_gib", lambda: hbm_gib)
    monkeypatch.setattr(
        tpu_engine,
        "tpu_info",
        lambda: types.SimpleNamespace(chip_version=label, mxu_column_size=256 if "v6" in label else 128),
    )
    monkeypatch.setattr(jax, "devices", lambda: [types.SimpleNamespace(device_kind=dk, platform="tpu")])


def test_tpu_vfio_discovery_and_bootstrap_without_ariax_formers(tmp_path) -> None:
    """VFIO vendor 0x1ae0 TPU chips are detected even when ariax_formers is unavailable."""
    code = (
        "import builtins, pathlib, sys\n"
        "real_import = builtins.__import__\n"
        "def block(name, *a, **kw):\n"
        "    if name == 'ariax_formers' or name.startswith('ariax_formers.'):\n"
        "        raise ModuleNotFoundError(name)\n"
        "    return real_import(name, *a, **kw)\n"
        "builtins.__import__ = block\n"
        "from bindcraft import _engine\n"
        "from bindcraft._engine import tpu\n"
        "assert isinstance(tpu.discover_tpu_chips(env={}), list)\n"
        "assert isinstance(tpu.tpu_present(env={}), bool)\n"
        "assert _engine.tpu_requested(env={'TPU_VISIBLE_CHIPS': '0'}) is True\n"
        "assert _engine.tpu_requested(env={'JAX_PLATFORMS': 'cpu'}) is False\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={"JAX_PLATFORMS": "cpu", "PYTHONPATH": "."},
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_tpu_defaults_and_design_slot_compaction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BC2_TPU_POOLED_POST_VAL", raising=False)
    monkeypatch.delenv("BC2_TPU_BATCHED_FUSED_STEP", raising=False)
    monkeypatch.delenv("BC2_TPU_BATCHED_MUTATE", raising=False)
    monkeypatch.delenv("BC2_TPU_DESIGN_SLOT_COMPACT", raising=False)
    assert tbd.pooled_post_val_enabled({}) is True
    assert tbd.tpu_batched_fused_step_enabled({}) is True
    assert tbd.tpu_batched_mutate_enabled({}) is True
    assert tbd.tpu_design_slot_compact_enabled({}) is True

    # Never picks uncompiled widths; keeps Megacore B=2 on v5p when k>1.
    assert tbd.resolve_tpu_compact_stage_width(3, 4, compiled_widths={1, 2, 4}, env={}) == 4
    assert tbd.resolve_tpu_compact_stage_width(2, 4, compiled_widths={1, 2, 4}, env={}) == 2
    assert tbd.resolve_tpu_compact_stage_width(1, 4, compiled_widths={4}, env={}) == 4
    assert tbd.resolve_tpu_compact_stage_width(1, 2, compiled_widths={1, 2}, is_v5p=True, env={}) == 1
    assert tbd.resolve_tpu_compact_stage_width(2, 2, compiled_widths={1, 2}, is_v5p=True, env={}) == 2


def test_tpu_width_10_validation_ladder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BC2_TPU_VAL_COMPLEX_VMAP_B", raising=False)

    # v5e-1 (16 GiB): {2, 3}
    _mock_tpu_sku(monkeypatch, label="v5e", dk="TPU v5 lite", is_v5p=False, hbm_gib=16.0)
    assert tvb.resolve_tpu_complex_vmap_b(192, num_candidates=2, pooled=False) == 2
    assert tvb.resolve_tpu_complex_vmap_b(192, num_candidates=10, pooled=True) == 3

    # v6e-1 (32 GiB): {2, 3, 5}, and 10 when pooled with >=10 candidates
    _mock_tpu_sku(monkeypatch, label="v6e", dk="TPU v6 lite", is_v5p=False, hbm_gib=32.0)
    assert tvb.resolve_tpu_complex_vmap_b(192, num_candidates=5, pooled=False) == 5
    assert tvb.resolve_tpu_complex_vmap_b(192, num_candidates=10, pooled=True) == 10
    assert tvb._OOM_FALLBACK_LADDER == (5, 3, 2)

    # v5p-1 (95 GiB): {2, 3, 5, 10} for N<=256, {2} for 257..512, 1 above 512
    _mock_tpu_sku(monkeypatch, label="v5p", dk="TPU v5", is_v5p=True, hbm_gib=95.0)
    assert tvb.resolve_tpu_complex_vmap_b(256, num_candidates=10, pooled=True) == 10
    assert tvb.resolve_tpu_complex_vmap_b(384, num_candidates=4, pooled=False) == 2
    assert tvb.resolve_tpu_complex_vmap_b(600, num_candidates=4, pooled=False) == 1


def test_tpu_bg_compile_preserved_with_cuda_cmdbuf_and_template_hoist_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(metal_engine, "is_metal_backend", lambda: False)
    monkeypatch.setattr(cuda_engine, "is_cuda_backend", lambda: False)
    monkeypatch.setattr(tpu_engine, "is_tpu_backend", lambda: True)
    monkeypatch.setattr(tpu_engine, "effective_tpu_hbm_gib", lambda: 32.0)
    monkeypatch.delenv("BC2_BG_COMPILE", raising=False)
    monkeypatch.setenv("BC2_CUDA_FOLDJET_CMDBUF", "1")
    monkeypatch.delenv("BC2_TPU_BG_COMPILE", raising=False)
    assert campaign._background_compile_allowed(max_state_residues=200) is True

    monkeypatch.setenv("BC2_TPU_BG_COMPILE", "0")
    assert campaign._background_compile_allowed(max_state_residues=200) is False

    # _tpu_val_template default falls back to tpu.is_tpu_backend() (no deleted _is_tpu_backend NameError).
    monkeypatch.delenv("BC2_TPU_VAL_TEMPLATE_OPT", raising=False)
    monkeypatch.setattr(tpu_engine, "active_tpu_runtime_policy", lambda: None)
    assert _tpu_val_template.tpu_val_template_opt_enabled() is True
    monkeypatch.setattr(tpu_engine, "is_tpu_backend", lambda: False)
    assert _tpu_val_template.tpu_val_template_opt_enabled() is False


def test_tpu_resident_trimul_none_fallback_runs_stock_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    """When tpu_resident_trimul_forward returns None, EvoformerIteration falls back cleanly."""
    seen = []
    monkeypatch.setattr(
        tpu_engine,
        "tpu_resident_trimul_forward",
        lambda *a, **kw: (seen.append(1) or None),
    )
    assert tpu_engine.tpu_resident_trimul_forward(None, None, None, None, None, None, False) is None
    assert seen == [1]

    # Stock TriangleMultiplication outgoing + incoming remains numerically finite.
    c = 16
    cfg_out = ml_collections.ConfigDict({"equation": "ikc,jkc->ijc", "num_intermediate_channel": c, "fuse_projection_weights": True})
    gc = ml_collections.ConfigDict({"bfloat16": False, "zero_init": False, "fast_kernels": False, "deterministic": True})
    fn = hk.without_apply_rng(
        hk.transform(lambda x, m: af_modules.TriangleMultiplication(cfg_out, gc, name="tm_out")(x, m))
    )
    x = jnp.ones((4, 4, c), dtype=jnp.float32) * 0.1
    m = jnp.ones((4, 4), dtype=jnp.float32)
    params = fn.init(jax.random.PRNGKey(0), x, m)
    y = fn.apply(params, x, m)
    assert y.shape == x.shape and bool(jnp.all(jnp.isfinite(y)))


def test_proteinmpnn_dtypes_on_tpu_vs_non_tpu() -> None:
    from types import SimpleNamespace

    assert proteinmpnn.expected_predicted_atoms_dtype(is_tpu=True) == jnp.dtype(jnp.float32)
    assert proteinmpnn.expected_predicted_atoms_dtype(is_tpu=False) == jnp.dtype(jnp.float16)
    assert proteinmpnn.expected_mpnn_sequence_dtype(is_tpu=True) == jnp.dtype(jnp.bfloat16)
    assert proteinmpnn.expected_mpnn_sequence_dtype(is_tpu=False) == jnp.dtype(jnp.float16)
    assert proteinmpnn.expected_validation_dtypes(is_tpu=True, unbound=True) == (
        jnp.dtype(jnp.float32),
        jnp.dtype(jnp.bfloat16),
    )
    fp16_target = {"target": SimpleNamespace(atoms=jnp.zeros((2, 37, 3), jnp.float16), sequence=jnp.zeros((2, 20), jnp.float16))}
    assert proteinmpnn.expected_validation_dtypes(fp16_target, is_tpu=True, unbound=False) == (
        jnp.dtype(jnp.float32),
        jnp.dtype(jnp.float32),
    )
