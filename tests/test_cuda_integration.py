# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Consolidated CUDA backend integration tests (dispatch, routing, safety, env keys)."""
from __future__ import annotations

import builtins
import ctypes
import subprocess
import sys
import threading
from types import SimpleNamespace

import jax.numpy as jnp
import pytest

from bindcraft import _cuda_batched_val as cbv
from bindcraft import _gpu_memory, af2, campaign
from bindcraft._engine import cuda as cuda_engine
from bindcraft._engine import metal as metal_engine
from bindcraft._engine import tpu as tpu_engine
from bindcraft.af import cuda_fallback
from bindcraft.af.alphafold.model import modules as af_modules
from tests.conftest import requires_engine


def _clear_cuda_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "BC2_CUDA_NATIVE_TRUNK",
        "BC2_CUDA_NATIVE_TRUNK_TAPE_TIER",
        "BC2_CUDA_NATIVE_AUX",
        "BC2_CUDA_NATIVE_EXTRA_TAPE_TIER",
        "BC2_CUDA_NATIVE_SM",
        "BC2_CUDA_NATIVE_SM_TF32",
        "BC2_CUDA_GPU_THREEFRY",
        "BC2_CUDA_FP8",
        "TC2_TRUNK_FP8_TM",
        "TC2_TRUNK_FP8_TM_BWD",
        "AFM_FP8_BWD_UNSAFE",
        "TC2_TRUNK_FP8_BWD_UNSAFE",
        "TC2_TRUNK_AUX_LOW_PRIO",
        "TC2_CUDA_MONOMER_NATIVE_TRUNK",
        "TC2_CUDA_MONOMER_NATIVE_TRUNK_MIN_L",
        "TC2_CUDA_MONOMER_SM_HOIST_BIAS",
        "TC2_CUDA_MONOMER_SM_FUSE_QKV",
        "BC2_CUDA_T1_ZERO_SYNC",
        "BC2_FAST_KERNELS",
        "BC2_BG_COMPILE",
        "BC2_CUDA_FOLDJET_CMDBUF",
    ):
        monkeypatch.delenv(key, raising=False)


def test_cuda_fallback_and_gpu_memory_work_without_ariax_formers() -> None:
    """cuEquivariance summary and _gpu_memory stay importable and typed without ariax-formers."""
    code = (
        "import builtins, ctypes, jax\n"
        "real_import = builtins.__import__\n"
        "def block(name, *a, **kw):\n"
        "    if name == 'ariax_formers' or name.startswith('ariax_formers.'):\n"
        "        raise ModuleNotFoundError(name)\n"
        "    return real_import(name, *a, **kw)\n"
        "builtins.__import__ = block\n"
        "from bindcraft import _gpu_memory\n"
        "from bindcraft.af import cuda_fallback\n"
        "assert cuda_fallback.active_tri_mul_mode() in {'stock', 'native', 'cueq', 'pg4', 'auto'}\n"
        "summary = cuda_fallback.cuda_runtime_summary()\n"
        "assert isinstance(summary, dict)\n"
        "assert callable(_gpu_memory.configure_cuda_async_mempool_release_threshold)\n"
        "class _FakeLib:\n"
        "    class _Fn:\n"
        "        argtypes = None\n"
        "        restype = None\n"
        "    cuMemPoolTrimTo = _Fn()\n"
        "    def cuDeviceGet(self, *a): return 0\n"
        "    def cuDeviceGetDefaultMemPool(self, *a): return 0\n"
        "lib = _FakeLib()\n"
        "assert lib.cuMemPoolTrimTo.argtypes is None\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={"JAX_PLATFORMS": "cpu", "PYTHONPATH": "."},
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_rocm_not_misdetected_as_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    import jax

    monkeypatch.setattr(cuda_engine, "ariax_formers_available", lambda: False)
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(
        jax,
        "devices",
        lambda *a, **kw: [SimpleNamespace(device_kind="AMD Instinct MI300X (gfx942)", platform="rocm")],
    )
    assert cuda_engine.is_cuda_backend() is False


def test_fast_kernels_false_skips_prepare_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(cuda_engine, "prepare_dispatch", lambda *a, **kw: calls.append((a, kw)))
    monkeypatch.setattr(cuda_engine, "is_cuda_backend", lambda: True)
    monkeypatch.setattr(metal_engine, "is_metal_backend", lambda: False)
    monkeypatch.setattr(tpu_engine, "is_tpu_backend", lambda: False)
    model = object.__new__(af2.AlphaFoldDesignModel)
    model.fast_kernels = False
    model.attention_backend = "stock"
    model.use_cueq = False
    model.model_families = {"m1": ("multimer", "v3")}
    assert model.fast_kernels is False
    with af2.accel.fast_kernels_context(False):
        assert cuda_engine.cuda_native_available() is False
    assert calls == []


def test_bg_compile_disabled_when_cuda_cmdbuf_active(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_cuda_env(monkeypatch)
    monkeypatch.setattr(metal_engine, "is_metal_backend", lambda: False)
    monkeypatch.setattr(tpu_engine, "is_tpu_backend", lambda: False)
    monkeypatch.setattr(cuda_engine, "is_cuda_backend", lambda: True)
    monkeypatch.setattr(_gpu_memory, "effective_cuda_vram_gib", lambda: 80.0)
    if cuda_engine.api is None:
        monkeypatch.setattr(cuda_engine, "cmdbuf_enabled", lambda: True)
    assert campaign._background_compile_allowed(max_state_residues=200) is False

    monkeypatch.setenv("BC2_CUDA_FOLDJET_CMDBUF", "0")
    if cuda_engine.api is None:
        monkeypatch.setattr(cuda_engine, "cmdbuf_enabled", lambda: False)
    assert campaign._background_compile_allowed(max_state_residues=200) is True

    monkeypatch.setenv("BC2_CUDA_FOLDJET_CMDBUF", "1")
    monkeypatch.setattr(tpu_engine, "is_tpu_backend", lambda: True)
    monkeypatch.setattr(tpu_engine, "effective_tpu_hbm_gib", lambda: 32.0)
    assert campaign._background_compile_allowed(max_state_residues=200) is True


def test_removed_cuda_experiments_stay_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """Removed parity-failing/slower CUDA knobs have no effect."""
    from bindcraft import trajectory

    _clear_cuda_env(monkeypatch)
    monkeypatch.setattr(metal_engine, "is_metal_backend", lambda: False)
    monkeypatch.setattr(cuda_engine, "is_cuda_backend", lambda: True)
    monkeypatch.setenv("BC2_CUDA_T1_ZERO_SYNC", "1")
    assert trajectory._t1_zero_sync_enabled() is False
    monkeypatch.setenv("TC2_CUDA_MONOMER_SM_HOIST_BIAS", "1")
    monkeypatch.setenv("TC2_CUDA_MONOMER_SM_FUSE_QKV", "1")
    assert not hasattr(af_modules, "monomer_sm_hoist_bias_enabled")
    assert not hasattr(af_modules, "monomer_sm_fuse_qkv_enabled")
    assert not hasattr(af2.AlphaFoldDesignModel, "prepare_chunked_gradient_step_session")


def test_survivor_bucket_and_free_vram_admission() -> None:
    assert cbv.select_binder_alone_bucket(1, vram_gib=80.0) == 1
    assert cbv.select_binder_alone_bucket(2, vram_gib=80.0) == 2
    assert cbv.select_binder_alone_bucket(4, vram_gib=80.0) == 5
    assert cbv.select_binder_alone_bucket(8, vram_gib=80.0) == 10
    assert cbv.select_binder_alone_bucket(8, vram_gib=24.0) == 5
    assert cbv.select_binder_alone_bucket(4, vram_gib=0.0) == 1
    assert cbv._admit_batch_width_for_free_vram(10, 128, free_vram_gib=None, is_monomer=True) == 1
    assert cbv._admit_batch_width_for_free_vram(10, 128, free_vram_gib=80.0, is_monomer=True) == 10


def test_fp8_and_bwd_unsafe_cache_key_invalidation(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_cuda_env(monkeypatch)
    keys = af2.AlphaFoldDesignModel._CUDA_KERNEL_ENV_KEYS
    for expected in (
        "BC2_CUDA_FP8",
        "TC2_TRUNK_FP8_TM",
        "AFM_FP8_BWD_UNSAFE",
        "TC2_TRUNK_FP8_BWD_UNSAFE",
        "TC2_TRUNK_AUX_LOW_PRIO",
        "TC2_CUDA_MONOMER_NATIVE_TRUNK",
        "TC2_CUDA_MONOMER_NATIVE_TRUNK_MIN_L",
    ):
        assert expected in keys

    base = af2.AlphaFoldDesignModel._cuda_kernel_env_identity()
    monkeypatch.setenv("AFM_FP8_BWD_UNSAFE", "1")
    assert af2.AlphaFoldDesignModel._cuda_kernel_env_identity() != base

    monkeypatch.delenv("AFM_FP8_BWD_UNSAFE", raising=False)
    monkeypatch.setenv("BC2_CUDA_FP8", "1")
    id_1 = af2.AlphaFoldDesignModel._cuda_kernel_env_identity()
    monkeypatch.setenv("BC2_CUDA_FP8", " 1 ")
    assert id_1 != af2.AlphaFoldDesignModel._cuda_kernel_env_identity()


def test_grad_cache_key_and_monomer_t0_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_cuda_env(monkeypatch)
    fake_self = SimpleNamespace(
        multi_chain_binders=(),
        fast_kernels=True,
        use_cueq=False,
        tpu_kernel_config=(),
        _grad_loss_signature=lambda _l: (),
        _grad_state_subbatch_sizes=lambda _cs, _be, _sb: (None,),
        _static_no_dropout=lambda is_validation=False: False,
        _grad_remat_config=lambda _mf, _cs: ("none", False),
        _effective_tpu_remat_policy=lambda override: override or "block",
    )
    kw = dict(
        num_recycle=1,
        target_flexibility=0.0,
        large_complex_initialization=False,
        static_no_dropout=False,
        remat_config=("none", False),
    )
    k_on = af2.AlphaFoldDesignModel._grad_compile_cache_key(
        fake_self, ("multimer", "v3"), (("s", ("A",), (195,)),), (), {}, "stock", None,
        use_native_trunk=True, **kw,
    )
    k_off = af2.AlphaFoldDesignModel._grad_compile_cache_key(
        fake_self, ("multimer", "v3"), (("s", ("A",), (195,)),), (), {}, "stock", None,
        use_native_trunk=False, **kw,
    )
    assert k_on != k_off

    # Monomer native T0 eligibility falls back cleanly when backend API rejects or is absent.
    model = object.__new__(af2.AlphaFoldDesignModel)
    model.model_families = {"model_1_ptm": ("monomer", "ptm")}
    cfg = af2.af_config.model_config("model_1_ptm")
    cfg.model.global_config.bfloat16 = True
    cfg.model.global_config.use_cueq = False
    model.model_configs = {"model_1_ptm": cfg}
    monkeypatch.setattr(cuda_engine, "is_cuda_backend", lambda: False)
    ok, _ = model._native_trunk_model_eligible(
        "model_1_ptm", require_bwd=False, complex_shapes=(("binder_alone", ("A",), (128,)),)
    )[:2]
    assert ok is False


@requires_engine
def test_multimer_prepack_rejects_inference_only_tape_and_oversized(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_cuda_env(monkeypatch)
    name = "model_1_multimer_v3"
    model = object.__new__(af2.AlphaFoldDesignModel)
    model.model_families = {name: ("multimer", "v3")}
    cfg = af2.af_config.model_config(name)
    cfg.model.global_config.bfloat16 = True
    cfg.model.global_config.use_cueq = False
    model.model_configs = {name: cfg}
    model._state_lock = threading.RLock()
    model._param_gen = 1
    model._param_tree_sigs = {name: ("sig1",)}
    model.model_parameters = {name: {"evo": {"w": jnp.zeros((2,), dtype=jnp.float32)}}}

    def eligible(length: int, *, backward: bool = True):
        return model._native_trunk_model_eligible(
            name, require_bwd=backward, complex_shapes=(("state", ("A",), (length,)),)
        )

    monkeypatch.setattr(af2.jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(cuda_engine.cuda_env, "is_cuda_backend", lambda: True)
    monkeypatch.setattr(cuda_engine.cuda_env, "cuda_compute_capability", lambda: (9, 0))
    monkeypatch.setenv("BC2_CUDA_NATIVE_TRUNK", "0")
    assert not eligible(192)[0]
    monkeypatch.setenv("BC2_CUDA_NATIVE_TRUNK", "1")
    monkeypatch.setenv("BC2_CUDA_NATIVE_TRUNK_TAPE_TIER", "0")
    assert eligible(192, backward=False)[:2] == (True, 48)
    assert eligible(192)[:2] == (False, 48)
    monkeypatch.setenv("BC2_CUDA_NATIVE_TRUNK_TAPE_TIER", "1")
    assert eligible(192)[:2] == (True, 48)
    assert not eligible(2049)[0]

    # Cache invalidates when FP8 env changes.
    pack_calls = []
    monkeypatch.setattr(cuda_engine, "native_aux_enabled", lambda: False)
    monkeypatch.setattr(cuda_engine, "native_sm_enabled", lambda: False)
    monkeypatch.setattr(
        cuda_engine,
        "pack_multimer",
        lambda params, **kw: {"evo": (pack_calls.append(1) or jnp.zeros((16,), jnp.uint8))},
    )
    monkeypatch.setattr(model, "_native_trunk_model_eligible", lambda *a, **kw: (True, 48, "ok"))
    monkeypatch.setattr(af2.AlphaFoldDesignModel, "_native_trunk_model_config", staticmethod(lambda owner, m: None))
    s0 = model._get_native_trunk_slab(name, complex_shapes=(("s", ("A",), (192,)),))
    monkeypatch.setenv("BC2_CUDA_FP8", "1")
    s1 = model._get_native_trunk_slab(name, complex_shapes=(("s", ("A",), (192,)),))
    assert s1 is not s0 and len(pack_calls) == 2
