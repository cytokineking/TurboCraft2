# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Consolidated Apple Silicon Metal backend integration tests."""
from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bindcraft import _engine, _metal_alignment, _metal_batched_design as mbd, _metal_batched_val as mbv
from bindcraft import design_identity, trajectory
from bindcraft._engine import cuda as cuda_engine
from bindcraft._engine import metal as metal_engine
from bindcraft.af.alphafold.model import modules as af_modules


def test_metal_bootstrap_and_design_width_without_ariax_formers() -> None:
    """Metal bootstrap and width resolution work with ariax_formers blocked."""
    code = (
        "import builtins, importlib.util, platform, sys\n"
        "real_import = builtins.__import__\n"
        "def block(name, *a, **kw):\n"
        "    if name == 'ariax_formers' or name.startswith('ariax_formers.'):\n"
        "        raise ModuleNotFoundError(name)\n"
        "    return real_import(name, *a, **kw)\n"
        "builtins.__import__ = block\n"
        "from bindcraft import _engine, _metal_batched_design as mbd\n"
        "from bindcraft._engine import metal as me\n"
        "me.is_metal_backend = lambda: True\n"
        "me.metal_native_available = lambda: False\n"
        "assert mbd.resolve_metal_design_batch_size(256, env={}, system_ram_gib=64.0, available_ram_gib=48.0) == 1\n"
        "orig_find = importlib.util.find_spec\n"
        "importlib.util.find_spec = lambda n, *a, **kw: (object() if n == 'metaljax' else orig_find(n, *a, **kw))\n"
        "import os\n"
        "os.environ.pop('JAX_PLATFORMS', None)\n"
        "os.environ.pop('JAX_PLATFORM_NAME', None)\n"
        "sys_plat = sys.platform\n"
        "orig_mach = platform.machine\n"
        "platform.machine = lambda: 'arm64'\n"
        "if sys_plat == 'darwin':\n"
        "    assert _engine.metal_requested() is True\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={"JAX_PLATFORMS": "cpu", "PYTHONPATH": "."},
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_metal_alignment_eigh_and_jacobi_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(7)
    a = rng.standard_normal((3, 3)).astype(np.float32)
    b = rng.standard_normal((3, 3)).astype(np.float32)
    cov = jnp.asarray(a @ b.T)

    monkeypatch.setenv("TC2_METAL_ALIGN_IMPL", "eigh")
    r_eigh = np.asarray(_metal_alignment.rotation_from_covariance(cov))
    monkeypatch.setenv("TC2_METAL_ALIGN_IMPL", "jacobi")
    r_jac = np.asarray(_metal_alignment.rotation_from_covariance(cov))

    np.testing.assert_allclose(r_eigh @ r_eigh.T, np.eye(3), atol=1e-5)
    np.testing.assert_allclose(np.linalg.det(r_eigh), 1.0, atol=1e-5)
    np.testing.assert_allclose(r_jac, r_eigh, atol=1e-4)

    monkeypatch.setenv("TC2_METAL_ALIGN_IMPL", "invalid_solver")
    with pytest.raises(ValueError, match="Unsupported TC2_METAL_ALIGN_IMPL"):
        _metal_alignment.rotation_from_covariance(cov)


def test_afm_metal_alias_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TC2_METAL_T1_ZERO_SYNC", "0")
    monkeypatch.setenv("AFM_METAL_T1_ZERO_SYNC", "1")
    assert _engine.kernel_env("TC2_METAL_T1_ZERO_SYNC") == "1"

    monkeypatch.setenv("TC2_METAL_T1_ZERO_SYNC", "1")
    monkeypatch.setenv("AFM_METAL_T1_ZERO_SYNC", "0")
    assert _engine.kernel_env("TC2_METAL_T1_ZERO_SYNC") == "0"

    monkeypatch.delenv("AFM_METAL_T1_ZERO_SYNC", raising=False)
    monkeypatch.setenv("TC2_METAL_T1_ZERO_SYNC", "1")
    assert _engine.kernel_env("TC2_METAL_T1_ZERO_SYNC") == "1"


def test_static_monomer_relpos_is_metal_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TC2_CUDA_MONOMER_TEMPLATE_HOIST", raising=False)
    monkeypatch.delenv("TC2_METAL_MONOMER_TEMPLATE_HOIST", raising=False)
    monkeypatch.delenv("AFM_METAL_MONOMER_TEMPLATE_HOIST", raising=False)
    monkeypatch.setattr(cuda_engine, "is_cuda_backend", lambda: True)
    monkeypatch.setattr(metal_engine, "is_metal_backend", lambda: False)
    assert af_modules.static_monomer_relpos_enabled() is False

    monkeypatch.setattr(cuda_engine, "is_cuda_backend", lambda: False)
    monkeypatch.setattr(metal_engine, "is_metal_backend", lambda: True)
    assert af_modules.static_monomer_relpos_enabled() is True

    monkeypatch.setenv("TC2_METAL_MONOMER_TEMPLATE_HOIST", "0")
    assert af_modules.static_monomer_relpos_enabled() is False


def test_metal_t1_zero_sync_default_on_and_opt_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TC2_METAL_T1_ZERO_SYNC", raising=False)
    monkeypatch.delenv("AFM_METAL_T1_ZERO_SYNC", raising=False)
    monkeypatch.setattr(cuda_engine, "is_cuda_backend", lambda: False)
    monkeypatch.setattr(metal_engine, "is_metal_backend", lambda: True)
    assert trajectory._t1_zero_sync_enabled() is True

    monkeypatch.setenv("TC2_METAL_T1_ZERO_SYNC", "0")
    assert trajectory._t1_zero_sync_enabled() is False

    monkeypatch.setenv("TC2_METAL_T1_ZERO_SYNC", "1")
    assert trajectory._t1_zero_sync_enabled() is True

    monkeypatch.delenv("TC2_METAL_T1_ZERO_SYNC", raising=False)
    monkeypatch.setattr(metal_engine, "is_metal_backend", lambda: False)
    assert trajectory._t1_zero_sync_enabled() is False


def test_metal_batched_design_and_val_width_reconciliation(monkeypatch: pytest.MonkeyPatch) -> None:
    # Canonical compaction avoids surprise T=3 / T=6 compiles.
    assert mbd.canonical_compact_batch_size(4, 4) == 4
    assert mbd.canonical_compact_batch_size(3, 4) == 4
    assert mbd.canonical_compact_batch_size(2, 4) == 2
    assert mbd.canonical_compact_batch_size(1, 4) == 1
    assert mbd.canonical_compact_batch_size(5, 8) == 8

    # Unsafe force override is gone; low-RAM Macs stay at T=1 even if env is set.
    monkeypatch.setattr(metal_engine, "is_metal_backend", lambda: True)
    monkeypatch.setattr(metal_engine, "metal_native_available", lambda: True)
    low_env = {"TC2_METAL_DESIGN_BATCH_SIZE": "4", "TC2_METAL_FORCE_UNSAFE_WIDTH": "1"}
    with pytest.warns(RuntimeWarning, match="below safe batched floor"):
        assert mbd.resolve_metal_design_batch_size(256, caps=0x80, env=low_env, system_ram_gib=16.0, available_ram_gib=10.0) == 1
    high_env = {"TC2_METAL_DESIGN_BATCH_SIZE": "auto"}
    assert mbd.resolve_metal_design_batch_size(256, caps=0x80, env=high_env, system_ram_gib=64.0, available_ram_gib=72.0, native_trunk_grad_enabled=True, pressure_level=0) == 4
    assert mbd.resolve_metal_design_batch_size(256, caps=0x80, env=high_env, system_ram_gib=64.0, available_ram_gib=48.0, native_trunk_grad_enabled=True, pressure_level=0) == 2
    assert mbd.resolve_metal_design_batch_size(320, caps=0x80, env=high_env, system_ram_gib=64.0, available_ram_gib=72.0, native_trunk_grad_enabled=True, pressure_level=0) == 2

    # Validation width reconciles to safe widths on 16 GiB vs 64 GiB Macs and clamps under pressure.
    w_monomer_16 = mbv.metal_val_batch_size(
        10, padded_len=64, caps=0x80, is_metal=True, is_monomer=True, env={}, budget_gib=16.0, available_ram_gib=10.0, pressure_level=0
    )
    w_complex_64 = mbv.metal_val_batch_size(
        8, padded_len=192, caps=0x80, is_metal=True, is_monomer=False, env={}, budget_gib=64.0, available_ram_gib=48.0, pressure_level=0
    )
    with pytest.warns(RuntimeWarning, match="critical memory pressure"):
        w_crit = mbv.metal_val_batch_size(
            8, padded_len=192, caps=0x80, is_metal=True, is_monomer=False,
            env={"TC2_METAL_VAL_BATCH_SIZE": "8", "TC2_METAL_FORCE_UNSAFE_WIDTH": "1"},
            budget_gib=64.0, available_ram_gib=48.0, pressure_level=4,
        )
    assert w_monomer_16 == 10
    assert w_complex_64 == 8
    assert w_crit == 1


def test_metal_runtime_fingerprint_isolates_flags_and_excludes_dead_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(metal_engine, "is_metal_backend", lambda: False)
    _, basis = design_identity.runtime_fingerprint(
        {},
        backend="metal",
        env={
            "TC2_METAL_FORCE_UNSAFE_WIDTH": "1",
            "TC2_METAL_FAST_KERNELS": "0",
            "TC2_METAL_M6_FLUSH_UNLOCK": "1",
        },
    )
    assert "TC2_METAL_FORCE_UNSAFE_WIDTH" not in basis["env_bc2"]
    assert "TC2_METAL_FAST_KERNELS" not in basis["env_bc2"]
    assert basis["env_bc2"]["TC2_METAL_M6_FLUSH_UNLOCK"] == "1"
