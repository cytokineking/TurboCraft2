# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
"""CPU unit tests for FoldJet sm_90a multi-arch build, dispatch, cache key, and vmap safety."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import subprocess
from unittest import mock

import jax
import jax.numpy as jnp
import pytest

from bindcraft import _accel_cuda
from bindcraft.af2 import AlphaFoldDesignModel
from bindcraft.cuda_foldjet import build as fj_build
from bindcraft.cuda_foldjet import foldjet_ops


def test_arch_flags_multiarch():
    tag90, flags90 = fj_build._arch_flags((9, 0))
    assert tag90 == "sm90a"
    assert "-gencode=arch=compute_90a,code=sm_90a" in flags90
    assert "-DTC2_SM90_NO_TORCH=1" in flags90

    tag120, flags120 = fj_build._arch_flags((12, 0))
    assert tag120 == "sm120a"
    assert "-DMWE_SM120=1" in flags120

    tag86, _ = fj_build._arch_flags((8, 6))
    assert tag86 == "sm86"

    tag80, _ = fj_build._arch_flags((8, 0))
    assert tag80 == "sm80"

    with pytest.raises(RuntimeError):
        fj_build._arch_flags((7, 5))


def test_extension_sources_and_digest_include_headers():
    for kind in ("trimul", "triattn"):
        cus90, vdir90 = fj_build._extension_sources(kind, (9, 0))
        assert len(cus90) == 4
        assert all(p.is_file() for p in cus90), f"Missing SM90a sources for {kind}: {cus90}"
        assert vdir90.is_dir()
        d90 = fj_build._source_digest(cus90, vdir90)
        assert len(d90) == 16

        cus80, vdir80 = fj_build._extension_sources(kind, (8, 0))
        assert len(cus80) == 1
        assert cus80[0].is_file()
        assert vdir80.is_dir()


@pytest.mark.parametrize("cc", [(8, 0), (8, 6), (9, 0), (12, 0)], ids=["sm80", "sm86", "sm90a", "sm120a"])
def test_foldjet_runtime_isolation(monkeypatch, tmp_path, cc):
    """Check the compiler and loader boundaries that keep static CUDA runtimes separate."""
    commands = []
    loads = {}

    def run_nvcc(cmd, **kwargs):
        commands.append(cmd)
        Path(cmd[cmd.index("-o") + 1]).touch()
        return subprocess.CompletedProcess(cmd, 0)

    def load_library(path, mode):
        loads[path] = mode
        lib = mock.Mock()
        lib.tc2_fj_trimul_is_sm90.return_value = int(cc == (9, 0))
        lib.tc2_fj_triattn_is_sm90.return_value = int(cc == (9, 0))
        lib.tc2_fj_trimul_num_sms.return_value = 132
        lib.tc2_fj_trimul_max_b7_clusters.return_value = 16
        return lib

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("BC2_CUDA_FOLDJET_CMDBUF", "0")
    monkeypatch.setattr(_accel_cuda, "is_cuda_backend", lambda: True)
    monkeypatch.setattr(_accel_cuda, "cuda_compute_capability", lambda: cc)
    monkeypatch.setattr(_accel_cuda, "_preload_nvidia_pip_libs", lambda: 0)
    monkeypatch.setattr(fj_build, "_find_nvcc", lambda: "nvcc")
    monkeypatch.setattr(fj_build, "subprocess", mock.Mock(run=run_nvcc))
    monkeypatch.setattr(ctypes, "CDLL", load_library)
    monkeypatch.setattr(jax.ffi, "pycapsule", lambda handler: handler)
    monkeypatch.setattr(jax.ffi, "register_ffi_target", lambda *args, **kwargs: None)
    for cache in ("_REGISTERED", "_AVAILABLE_CACHE", "_LIBS", "_META"):
        monkeypatch.setattr(foldjet_ops, cache, {})

    for kind in ("trimul", "triattn"):
        assert foldjet_ops.ensure_registered(kind)

    # Hopper's final link consumes only .o files. Each .cu must already be isolated.
    compiles = [cmd for cmd in commands if any(arg.endswith(".cu") for arg in cmd)]
    assert len(compiles) == (8 if cc == (9, 0) else 2)
    for cmd in compiles:
        assert "-fno-gnu-unique" in cmd[cmd.index("-Xcompiler") + 1].split(",")
    assert len(loads) == 2
    assert set(loads.values()) == {ctypes.RTLD_LOCAL}


def test_sm90_vendor_has_no_cutlass_or_cute():
    root = Path(fj_build.__file__).resolve().parent / "vendor"
    for sub in ("triattn_sm90", "trimul_sm90"):
        for p in (root / sub).rglob("*"):
            if p.is_file():
                txt = p.read_text(encoding="utf-8", errors="ignore")
                assert "cutlass/" not in txt and "cute/" not in txt, f"Unexpected CUTLASS/CuTe in {p}"


def test_cuda_kernel_env_identity_tracks_all_foldjet_flags():
    base_keys = [
        "BC2_CUDA_FOLDJET_TRIMUL",
        "BC2_CUDA_FOLDJET_TRIATTN",
        "BC2_CUDA_FOLDJET_TRIATTN_PAD",
        "BC2_CUDA_FOLDJET_TRIATTN_SPLIT",
        "BC2_CUDA_FOLDJET_TRIMUL_DXN_MODE",
        "BC2_CUDA_FOLDJET_TRIMUL_PAD",
        "BC2_CUDA_FOLDJET_TRIMUL_MIN_L",
    ]
    with mock.patch.dict(os.environ, {k: "0" for k in base_keys}, clear=False):
        base = AlphaFoldDesignModel._cuda_kernel_env_identity()
        for k in base_keys:
            with mock.patch.dict(os.environ, {k: "1"}, clear=False):
                assert AlphaFoldDesignModel._cuda_kernel_env_identity() != base, f"{k} missing from cache key"


def test_in_vmap_disables_foldjet():
    class _Cfg:
        equation = "ikc,jkc->ijc"
        num_intermediate_channel = 128

    class _TaCfg:
        orientation = "per_row"
        gating = True
        num_head = 4
        key_dim = 128
        value_dim = 128

        @staticmethod
        def get(k, default=None):
            return {"key_dim": 128, "value_dim": 128}.get(k, default)

    x = jnp.zeros((2, 128, 128, 128), dtype=jnp.bfloat16)
    m2 = jnp.ones((2, 128, 128), dtype=jnp.float32)
    ms = jnp.ones((2, 128), dtype=jnp.float32)

    with mock.patch.dict(
        os.environ,
        {"BC2_CUDA_FOLDJET_TRIMUL": "1", "BC2_CUDA_FOLDJET_TRIATTN": "1"},
        clear=False,
    ), mock.patch.object(foldjet_ops, "ensure_registered", return_value=True):
        # Under vmap, BatchTracer must short-circuit to False before calling ensure_registered.
        seen = []

        def _tm_check(xi, mi, si):
            seen.append(foldjet_ops._can_use_foldjet_trimul(_Cfg(), xi, mi, si))
            return jnp.zeros(())

        def _ta_check(xi, mi, si):
            seen.append(foldjet_ops._can_use_foldjet_triattn(_TaCfg(), xi, mi, si, global_config={}))
            return jnp.zeros(())

        jax.vmap(_tm_check)(x, m2, ms)
        jax.vmap(_ta_check)(x, m2, ms)
        assert seen == [False, False]


def _pair_shapes(length):
    return (
        jax.ShapeDtypeStruct((length, length, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((length, length), jnp.float32),
        jax.ShapeDtypeStruct((length,), jnp.float32),
    )


def test_trimul_sm90_alignment_and_min_l_gating():
    class _Cfg:
        equation = "ikc,jkc->ijc"
        num_intermediate_channel = 128

    def eligible(length):
        return foldjet_ops._can_use_foldjet_trimul(_Cfg(), *_pair_shapes(length))

    env = {
        "BC2_CUDA_FOLDJET_TRIMUL": "1",
        "BC2_CUDA_FOLDJET_TRIMUL_PAD": "1",
        "BC2_CUDA_FOLDJET_TRIMUL_MIN_L": "",
    }
    with (
        mock.patch.object(foldjet_ops, "_trimul_is_sm90_target", return_value=True),
        mock.patch.object(foldjet_ops, "ensure_registered", return_value=True),
        mock.patch.dict(os.environ, env),
    ):
        # Apply the cutoff to the actual length, even if padding would reach 256.
        assert not eligible(192) and not eligible(200) and not eligible(239)
        assert eligible(240) and eligible(256)
        os.environ["BC2_CUDA_FOLDJET_TRIMUL_MIN_L"] = "0"
        assert eligible(200)
        os.environ["BC2_CUDA_FOLDJET_TRIMUL_PAD"] = "0"
        assert eligible(192) and not eligible(200)


def test_triattn_sm90_accepts_unpadded_lengths():
    class _TaCfg:
        orientation = "per_row"
        gating = True
        num_head = 4
        key_dim = 128
        value_dim = 128

        @staticmethod
        def get(k, default=None):
            return {"key_dim": 128, "value_dim": 128}.get(k, default)

    with (
        mock.patch.object(foldjet_ops, "_is_sm90_target", return_value=True),
        mock.patch.object(foldjet_ops, "ensure_registered", return_value=True),
        mock.patch.dict(os.environ, {"BC2_CUDA_FOLDJET_TRIATTN": "1", "BC2_CUDA_FOLDJET_TRIATTN_PAD": "0"}),
    ):
        for length in (63, 64, 65, 184, 192, 200, 248, 464, 624):
            eligible = foldjet_ops._can_use_foldjet_triattn(_TaCfg(), *_pair_shapes(length), global_config={})
            assert eligible == (length >= 64), length
