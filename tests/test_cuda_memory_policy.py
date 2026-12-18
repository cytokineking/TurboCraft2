# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
"""CPU-only regressions for CUDA worker budgets, allocator defaults, and automatic plan selection."""
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

import bindcraft
from bindcraft import _accel_cuda as cuda

GIB = 1 << 30


@pytest.fixture(autouse=True)
def clean_policy(monkeypatch):
    for name in (
        "BC2_CUDA_MAX_UNCHUNKED_LEN",
        "BC2_ALLOW_CUDA_CHUNKED_ATTENTION",
        "XLA_PYTHON_CLIENT_MEM_FRACTION",
        "XLA_CLIENT_MEM_FRACTION",
        "XLA_PYTHON_CLIENT_ALLOCATOR",
        "XLA_PYTHON_CLIENT_PREALLOCATE",
        "BC2_CUDA_ASYNC_RELEASE_THRESHOLD",
        "CUDA_VISIBLE_DEVICES",
        "JAX_PLATFORMS",
        "JAX_PLATFORM_NAME",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def allocator(monkeypatch):
    stats = {}
    device = SimpleNamespace(memory_stats=lambda: stats)
    monkeypatch.setattr(cuda, "is_cuda_backend", lambda: True)
    monkeypatch.setattr(cuda.jax, "devices", lambda: [device])
    return stats


@pytest.mark.parametrize(
    "cutoff,below,at",
    [
        (9.25, 384, 416),
        (10.25, 416, 448),
        (11.25, 448, 480),
        (12.25, 480, 512),
        (13.5, 512, 544),
        (14.5, 544, 576),
        (16.0, 576, 608),
        (17.0, 608, 640),
        (22.0, 640, 768),
        (32.0, 768, 896),
        (33.5, 896, 960),
        (42.0, 960, 1024),
        (64.0, 1024, 1280),
    ],
)
def test_shipped_cutoffs_are_inclusive(cutoff, below, at):
    boundary = int(cutoff * GIB)
    assert [
        cuda.recommended_cuda_unchunked_max_len((boundary + delta) / GIB)
        for delta in (-1, 0, 1)
    ] == [below, at, at]


@pytest.mark.parametrize(
    "cutoff,below,at",
    [
        (8.0, 384, 512),
        (10.5, 512, 640),
        (14.5, 640, 768),
        (22.0, 768, 1024),
        (64.0, 1024, 1280),
    ],
)
def test_inference_unchunked_cutoffs_are_vram_gated(cutoff, below, at):
    boundary = int(cutoff * GIB)
    assert [
        cuda.recommended_cuda_unchunked_max_len((boundary + delta) / GIB, is_inference=True)
        for delta in (-1, 0, 1)
    ] == [below, at, at]


@pytest.mark.parametrize("budget", [-1, 0, 0.5, 6.0, 7.99])
def test_unavailable_or_small_budget_keeps_floor(budget):
    assert cuda.recommended_cuda_unchunked_max_len(budget) == 384
    assert cuda.recommended_cuda_unchunked_max_len(budget, is_inference=True) == 384


def test_consumer_16gb_and_24gb_tiers_enable_unchunked():
    # Physical 16 GB card (~11.6-11.99 GiB budget) -> 480 grad, 640 inference
    assert cuda.recommended_cuda_unchunked_max_len(11.6) == 480
    assert cuda.recommended_cuda_unchunked_max_len(11.6, is_inference=True) == 640
    # Physical 24 GB card (~17.6-17.99 GiB budget) -> 640 grad, 768 inference
    assert cuda.recommended_cuda_unchunked_max_len(17.6) == 640
    assert cuda.recommended_cuda_unchunked_max_len(17.6, is_inference=True) == 768


@pytest.mark.parametrize("override,expected", [(" 480 ", 480), ("128", 384), ("0", 384)])
def test_override_precedes_hardware_detection(monkeypatch, override, expected):
    monkeypatch.setenv("BC2_CUDA_MAX_UNCHUNKED_LEN", override)
    monkeypatch.setattr(cuda, "effective_cuda_vram_gib", lambda: pytest.fail("unexpected probe"))
    assert cuda.recommended_cuda_unchunked_max_len() == expected
    assert cuda.recommended_cuda_unchunked_max_len(is_inference=True) == expected


def test_invalid_override_keeps_automatic_policy_for_grad_and_inference(monkeypatch):
    monkeypatch.setenv("BC2_CUDA_MAX_UNCHUNKED_LEN", "invalid")
    assert cuda.recommended_cuda_unchunked_max_len(24) == 768
    assert cuda.recommended_cuda_unchunked_max_len(11.6, is_inference=True) == 640
    assert cuda.recommended_cuda_unchunked_max_len(17.6, is_inference=True) == 768


def test_live_limit_is_per_worker_and_not_discounted_twice(monkeypatch, allocator):
    monkeypatch.setenv("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.25")
    monkeypatch.setattr(cuda.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected fallback"))
    for gib, cap in ((18, 640), (15.0, 576), (11.6, 480), (10.5, 448), (9.5, 416), (8.5, 384), (18, 640)):
        allocator["bytes_limit"] = int(gib * GIB)
        assert cuda.effective_cuda_vram_gib() == pytest.approx(gib, rel=1e-6)
        assert cuda.recommended_cuda_unchunked_max_len() == cap


@pytest.mark.parametrize("primary,secondary,expected", [
    ("", "", 18), ("", "0.5", 12), ("0.25", "0.5", 6), ("bad", "", 18), ("1.1", "", 18),
])
def test_board_estimate_uses_visible_device_and_fraction(monkeypatch, primary, secondary, expected):
    monkeypatch.setattr(cuda, "is_cuda_backend", lambda: False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,2")
    monkeypatch.setenv("XLA_PYTHON_CLIENT_MEM_FRACTION", primary)
    monkeypatch.setenv("XLA_CLIENT_MEM_FRACTION", secondary)
    commands = []

    def board_query(cmd, **kwargs):
        commands.append(cmd)
        return SimpleNamespace(stdout="24576\n", returncode=0)

    monkeypatch.setattr(cuda.subprocess, "run", board_query)
    assert cuda.effective_cuda_vram_gib() == expected
    assert commands[0][-2:] == ["-i", "3"]


def test_board_estimate_under_cuda_async_respects_cotenant_without_double_counting_self(monkeypatch, allocator):
    # Under cuda_async + PREALLOCATE=false, bytes_limit is 0 and bytes_in_use holds loaded model weights.
    allocator["bytes_limit"] = 0
    allocator["bytes_in_use"] = int(2.6 * GIB)

    # Dedicated 16 GB GPU: free=12.9 GiB (16.0 - 0.5 ctx - 2.6 weights) -> avail=15.5, avail-1.5=14.0 >= 12.0 -> 12.0 GiB
    monkeypatch.setattr(cuda.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="13210, 16384\n", returncode=0))
    assert cuda.effective_cuda_vram_gib() == pytest.approx(12.0, abs=0.05)

    # Shared 16 GB GPU with 6 GiB co-tenant: free=6.9 GiB -> avail=9.5 GiB -> avail-1.5=8.0 GiB (steps down tier!)
    monkeypatch.setattr(cuda.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="7066, 16384\n", returncode=0))
    assert cuda.effective_cuda_vram_gib() == pytest.approx(8.0, abs=0.05)


@pytest.mark.parametrize("cvd", ["", "   ", "-1", "none", "NoDevFiles"])
def test_effective_cuda_vram_disabled_visible_devices_skips_probe(monkeypatch, cvd):
    monkeypatch.setattr(cuda, "is_cuda_backend", lambda: False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", cvd)
    monkeypatch.setattr(cuda.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected nvidia-smi"))
    assert cuda.effective_cuda_vram_gib() == 0.0


def test_missing_allocator_and_board_stats(monkeypatch, allocator):
    def missing(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(cuda.subprocess, "run", missing)
    assert cuda.effective_cuda_vram_gib() == 0
    assert cuda.recommended_cuda_unchunked_max_len() == 384


def test_worker_memory_budget_does_not_double_count_self_held_bytes(monkeypatch, allocator):
    from bindcraft import af2, design_workers

    monkeypatch.setattr(af2._apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(af2.jax, "devices", lambda: [SimpleNamespace(memory_stats=lambda: allocator)])
    monkeypatch.setattr(design_workers, "visible_design_gpus", lambda: ["GPU-0"])
    # 16 GiB total, 6 GiB co-tenant, 2.6 GiB self resident, 0.5 GiB ctx -> free = 6.9 GiB
    allocator["bytes_limit"] = 0
    allocator["bytes_in_use"] = int(2.6 * GIB)
    monkeypatch.setattr(design_workers, "design_gpu_memory_gb", lambda: {"GPU-0": (6.9, 16.0)})
    budget_gib = af2.worker_memory_budget_bytes() / GIB
    assert budget_gib == pytest.approx(9.5, abs=0.05)


def test_fit_limit_includes_resident_bytes(monkeypatch):
    from bindcraft import af2

    monkeypatch.setattr(af2, "worker_memory_budget_bytes", lambda: 1000)
    monkeypatch.setattr(af2, "resident_design_bytes", lambda: 200)
    memory = SimpleNamespace(temp_size_in_bytes=560, argument_size_in_bytes=30, output_size_in_bytes=10)
    executable = SimpleNamespace(memory_analysis=lambda: memory)
    assert af2.executable_fits(executable)
    memory.temp_size_in_bytes += 1
    assert not af2.executable_fits(executable)


def test_resolve_subbatch_and_ladder_for_16gb_24gb_and_inference(monkeypatch, allocator):
    from bindcraft import af2

    monkeypatch.setattr(af2._apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(cuda, "cueq_tri_attn_available", lambda: True)

    # Tight / 8 GB card (6.0 GiB): floor 384 for BOTH grad and inference!
    allocator["bytes_limit"] = int(6.0 * GIB)
    assert af2.resolve_subbatch_size(416, "auto", fast_kernels=True, attention_backend="cudnn", is_inference=True) == 256

    # Physical 16 GB (~11.6 GiB): unchunked grad through 480, inference through 640
    allocator["bytes_limit"] = int(11.6 * GIB)
    assert af2.resolve_subbatch_size(480, "auto", fast_kernels=True, attention_backend="cudnn") is None
    assert af2.resolve_subbatch_size(512, "auto", fast_kernels=True, attention_backend="cudnn") == 256
    assert af2.resolve_subbatch_size(640, "auto", fast_kernels=True, attention_backend="cudnn", is_inference=True) is None
    assert af2.resolve_subbatch_size(672, "auto", fast_kernels=True, attention_backend="cudnn", is_inference=True) == 256

    # Physical 24 GB (~17.6 GiB): unchunked grad through 640, inference through 768
    allocator["bytes_limit"] = int(17.6 * GIB)
    for n in (544, 576, 608, 640):
        assert af2.resolve_subbatch_size(n, "auto", fast_kernels=True, attention_backend="cudnn") is None
    assert af2.resolve_subbatch_size(672, "auto", fast_kernels=True, attention_backend="cudnn") == 256
    assert af2.resolve_subbatch_size(768, "auto", fast_kernels=True, attention_backend="cudnn", is_inference=True) is None
    assert af2.resolve_subbatch_size(800, "auto", fast_kernels=True, attention_backend="cudnn", is_inference=True) == 256

    # Explicit valid override constrains inference; malformed override keeps automatic inference tiers
    monkeypatch.setenv("BC2_CUDA_MAX_UNCHUNKED_LEN", "480")
    assert af2.resolve_subbatch_size(512, "auto", fast_kernels=True, attention_backend="cudnn", is_inference=True) == 256
    monkeypatch.setenv("BC2_CUDA_MAX_UNCHUNKED_LEN", "not-an-int")
    assert af2.resolve_subbatch_size(768, "auto", fast_kernels=True, attention_backend="cudnn", is_inference=True) is None


def test_widest_shard_that_fits_selects_lowest_claimed_when_none_fit(monkeypatch):
    from bindcraft import af2

    monkeypatch.setattr(af2._apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(cuda, "is_cuda_backend", lambda: True)
    monkeypatch.setattr(af2, "executable_fits", lambda _exe: False)

    # Simulate unchunked/128 claiming LESS than sb=32 (as happens on real AF2 cuEq/cuDNN!)
    claimed_by_sb = {None: 7.15 * GIB, 256: 6.91 * GIB, 128: 6.78 * GIB, 64: 6.80 * GIB, 32: 6.84 * GIB}
    dummy = object.__new__(af2.AlphaFoldDesignModel)
    dummy.requested_attention_backend = "auto"
    dummy.attention_backend = "cudnn"
    dummy.subbatch_size = "auto"
    dummy.fast_kernels = True

    def fake_compiled(model, c_shapes, r_shapes, losses, attn_backend, sb, **kw):
        ma = SimpleNamespace(temp_size_in_bytes=claimed_by_sb[sb], argument_size_in_bytes=0, output_size_in_bytes=0)
        exe = SimpleNamespace(memory_analysis=lambda: ma)
        return SimpleNamespace(lower=lambda *a: SimpleNamespace(compile=lambda: exe))

    dummy._compiled_sequence_gradients = fake_compiled
    dummy.subbatch_ladder = lambda *_a, **_kw: (None, 256, 128, 64, 32)
    _, backend, chosen_sb = dummy._widest_shard_that_fits("m", (), (), {}, (), ("sig",), "cudnn", 512, 512)
    assert backend == "cudnn"
    assert chosen_sb == 128

    # Also verify None wins if subbatched claims MORE than None
    claimed_by_sb[None] = 6.50 * GIB
    _, _, chosen_sb2 = dummy._widest_shard_that_fits("m", (), (), {}, (), ("sig",), "cudnn", 512, 512)
    assert chosen_sb2 is None


def test_predict_oom_steps_down_subbatch_ladder_and_remembers(monkeypatch):
    from bindcraft import af2
    from bindcraft.protein import Protein, ResidueFlags

    monkeypatch.setattr(af2._apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(cuda, "is_cuda_backend", lambda: True)
    monkeypatch.setattr(cuda, "cueq_tri_attn_available", lambda: True)
    monkeypatch.setattr(cuda, "recommended_cuda_unchunked_max_len", lambda *a, **kw: 768)
    monkeypatch.setattr(af2.af_data, "get_model_haiku_params", lambda **kw: {"p": jnp.zeros((1,))})
    monkeypatch.setattr(af2.af_model, "RunModel", lambda cfg, params=None, use_multimer=False: SimpleNamespace(config=cfg))

    model = af2.AlphaFoldDesignModel(
        "model_1_multimer_v3",
        data_dir="fixture-only",
        num_recycle=0,
        dropout=False,
        length_bucket_size=32,
        attention_backend="cudnn",
        subbatch_size="auto",
        is_validation=True,
    )

    attempted = []

    def fake_compiled_pred(m, padded_len, *, subbatch_size="auto", **kw):
        def run(*args):
            attempted.append(subbatch_size)
            if subbatch_size in (None, 256):
                raise RuntimeError("RESOURCE_EXHAUSTED: simulated predict OOM")
            n = int(args[2].shape[0])
            pos = jnp.zeros((n, 37, 3), dtype=jnp.float16)
            mask = jnp.ones((n, 37), dtype=bool)
            metrics = {"plddt": jnp.full((n,), 0.9, dtype=jnp.float32)}
            return pos, mask, metrics

        return SimpleNamespace(lower=lambda *a: SimpleNamespace(compile=lambda: run), __call__=lambda self, *a: run(*a))

    monkeypatch.setattr(model, "_compiled_complex_prediction", fake_compiled_pred)

    n_res = 32
    prot = Protein(
        sequence=jnp.eye(20, dtype=jnp.float32)[np.zeros(n_res, dtype=int)],
        atoms=jnp.zeros((n_res, 37, 3), dtype=jnp.float32),
        atom_mask=jnp.ones((n_res, 37), dtype=bool),
        flags=jnp.full((n_res,), int(ResidueFlags.DESIGN), dtype=jnp.int32),
        residue_index=jnp.arange(n_res, dtype=jnp.int32),
    )
    out1 = model.predict({"complex": {"B": prot}}, model="model_1_multimer_v3")
    assert attempted == [None, 256, 128]
    assert model.last_subbatch_size == 128
    assert float(jnp.mean(out1["complex"].metrics["plddt"])) == pytest.approx(0.9)

    # Second call immediately reuses learned subbatch=128 without retrying None/256!
    attempted.clear()
    model.predict({"complex": {"B": prot}}, model="model_1_multimer_v3")
    assert attempted == [128]


def test_cuda_allocator_env_resolution_matrix():
    # macOS / Metal keeps PREALLOCATE=false and never sets cuda_async
    assert bindcraft.resolve_cuda_allocator_env({}, is_metal=True, platform="darwin") == {
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
    }
    assert bindcraft.resolve_cuda_allocator_env({}, is_metal=False, platform="darwin") == {
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
    }
    # CPU-only Linux or disabled JAX_PLATFORMS / JAX_PLATFORM_NAME
    for env in (
        {"JAX_PLATFORMS": "cpu"},
        {"JAX_PLATFORMS": "cpu,tpu"},
        {"JAX_PLATFORM_NAME": "cpu"},
        {"JAX_PLATFORM_NAME": "metal"},
    ):
        assert bindcraft.resolve_cuda_allocator_env(
            env, is_metal=False, platform="linux", has_wsl_cuda=False, has_nvidia_dev=True
        ) == {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}

    # Disabled CUDA_VISIBLE_DEVICES (including empty string "" and "NoDevFiles"!)
    for cvd in ("", "   ", "-1", "none", "NoDevFiles", "-1, none"):
        assert bindcraft.resolve_cuda_allocator_env(
            {"CUDA_VISIBLE_DEVICES": cvd},
            is_metal=False, platform="linux", has_wsl_cuda=False, has_nvidia_dev=True,
        ) == {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}

    # Linux without NVIDIA devices or WSL
    assert bindcraft.resolve_cuda_allocator_env(
        {}, is_metal=False, platform="linux", has_wsl_cuda=False, has_nvidia_dev=False
    ) == {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}

    # Native Linux NVIDIA GPU and WSL2: cuda_async + PREALLOCATE=false, NEVER MEM_FRACTION or PREALLOCATE=true!
    for env_in, wsl, nv in (
        ({}, False, True),
        ({"CUDA_VISIBLE_DEVICES": "0"}, False, True),
        ({"JAX_PLATFORMS": "cuda,cpu"}, False, True),
        ({"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.35"}, False, True),
        ({}, True, False),
    ):
        res = bindcraft.resolve_cuda_allocator_env(
            env_in, is_metal=False, platform="linux", has_wsl_cuda=wsl, has_nvidia_dev=nv
        )
        assert res == {
            "XLA_PYTHON_CLIENT_ALLOCATOR": "cuda_async",
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        }
        assert "XLA_PYTHON_CLIENT_MEM_FRACTION" not in res

    # Explicit user overrides are NEVER clobbered
    assert bindcraft.resolve_cuda_allocator_env(
        {"XLA_PYTHON_CLIENT_ALLOCATOR": "default", "XLA_PYTHON_CLIENT_PREALLOCATE": "true"},
        is_metal=False, platform="linux", has_wsl_cuda=False, has_nvidia_dev=True,
    ) == {}


def test_cuda_async_mempool_release_threshold_helper(monkeypatch, allocator):
    import ctypes

    calls = []
    state = {"cur": 0, "supported": 1}

    def cuInit(flags):
        return 0

    def cuDeviceGet(dev_ptr, ordinal):
        dev_ptr._obj.value = ordinal
        return 0

    def cuDeviceGetAttribute(val_ptr, attr, dev):
        val_ptr._obj.value = state["supported"] if attr == 115 else 0
        return 0

    def cuDeviceGetDefaultMemPool(pool_ptr, dev):
        pool_ptr._obj.value = 0x1234
        return 0

    def cuMemPoolGetAttribute(pool, attr, val_ptr):
        val_ptr._obj.value = state["cur"]
        return 0

    def cuMemPoolSetAttribute(pool, attr, val_ptr):
        calls.append((pool.value, attr, val_ptr._obj.value))
        state["cur"] = val_ptr._obj.value
        return 0

    fake_lib = SimpleNamespace(
        cuInit=cuInit,
        cuDeviceGet=cuDeviceGet,
        cuDeviceGetAttribute=cuDeviceGetAttribute,
        cuDeviceGetDefaultMemPool=cuDeviceGetDefaultMemPool,
        cuMemPoolGetAttribute=cuMemPoolGetAttribute,
        cuMemPoolSetAttribute=cuMemPoolSetAttribute,
    )
    monkeypatch.setattr(cuda.ctypes, "CDLL", lambda name: fake_lib)
    monkeypatch.setattr(cuda, "effective_cuda_vram_gib", lambda: 12.0)

    # Not cuda_async -> no-op
    assert cuda.configure_cuda_async_mempool_release_threshold() is False
    assert calls == []

    # Under cuda_async with cur == 0 -> sets release threshold once
    monkeypatch.setenv("XLA_PYTHON_CLIENT_ALLOCATOR", "cuda_async")
    assert cuda.configure_cuda_async_mempool_release_threshold() is True
    assert len(calls) == 1
    assert calls[0][1] == 4
    assert calls[0][2] == int(12.0 * GIB)

    # Already non-zero -> does NOT overwrite
    assert cuda.configure_cuda_async_mempool_release_threshold(int(8.0 * GIB)) is False
    assert len(calls) == 1

    # Explicitly disabled via env -> no-op
    state["cur"] = 0
    monkeypatch.setenv("BC2_CUDA_ASYNC_RELEASE_THRESHOLD", "0")
    assert cuda.configure_cuda_async_mempool_release_threshold() is False
    assert len(calls) == 1

    # Device lacking CUDA memory pool support (CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED == 0) -> False
    state["cur"] = 0
    state["supported"] = 0
    monkeypatch.delenv("BC2_CUDA_ASYNC_RELEASE_THRESHOLD")
    assert cuda.configure_cuda_async_mempool_release_threshold() is False
    assert len(calls) == 1
    state["supported"] = 1

    # Graceful False if libcuda.so.1 missing
    monkeypatch.setattr(cuda.ctypes, "CDLL", lambda name: (_ for _ in ()).throw(OSError("no libcuda")))
    assert cuda.configure_cuda_async_mempool_release_threshold() is False


def test_budget_invariant_to_cached_cuda_async_mempool_reserved_bytes(monkeypatch, allocator):
    from bindcraft import af2, design_workers

    monkeypatch.setattr(af2._apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(af2.jax, "devices", lambda: [SimpleNamespace(memory_stats=lambda: allocator)])
    monkeypatch.setattr(design_workers, "visible_design_gpus", lambda: ["GPU-0"])

    # Simulate after cold XLA autotune on 16 GiB card: bytes_in_use=2.4 GiB, default mempool holds 9.0 GiB reserved,
    # so nvidia-smi reports only 6.5 GiB free (16.0 - 0.5 ctx - 9.0 reserved).
    allocator["bytes_limit"] = 0
    allocator["bytes_in_use"] = int(2.4 * GIB)
    monkeypatch.setattr(cuda, "cuda_default_mempool_reserved_bytes", lambda: int(9.0 * GIB))
    monkeypatch.setattr(cuda.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="6656, 16384\n", returncode=0))
    monkeypatch.setattr(design_workers, "design_gpu_memory_gb", lambda: {"GPU-0": (6.5, 16.0)})

    # Both helpers must stay invariant at 12.0 GiB (NOT collapse to 6.5 + 2.4 = 8.9 GiB!).
    assert cuda.effective_cuda_vram_gib() == pytest.approx(12.0, abs=0.05)
    assert af2.worker_memory_budget_bytes() / GIB == pytest.approx(12.0, abs=0.05)

    # With a 6 GiB co-tenant + 5 GiB own cached async pool -> free = 4.5 GiB -> avail = 4.5 + 5.0 = 9.5 GiB!
    monkeypatch.setattr(cuda, "cuda_default_mempool_reserved_bytes", lambda: int(5.0 * GIB))
    monkeypatch.setattr(cuda.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="4608, 16384\n", returncode=0))
    monkeypatch.setattr(design_workers, "design_gpu_memory_gb", lambda: {"GPU-0": (4.5, 16.0)})
    assert cuda.effective_cuda_vram_gib() == pytest.approx(8.0, abs=0.05)
    assert af2.worker_memory_budget_bytes() / GIB == pytest.approx(9.5, abs=0.05)


def test_integration_polish_budget_and_visibility_edge_cases(monkeypatch, allocator):
    from bindcraft import af2, design_workers

    # CUDA_VISIBLE_DEVICES="-1,0" disables all CUDA devices (CUDA stops at first invalid/-1 token).
    assert bindcraft.resolve_cuda_allocator_env(
        {"CUDA_VISIBLE_DEVICES": "-1,0"}, is_metal=False, platform="linux", has_wsl_cuda=False, has_nvidia_dev=True
    ) == {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    monkeypatch.setattr(cuda, "is_cuda_backend", lambda: False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1,0")
    assert cuda.effective_cuda_vram_gib() == 0.0

    # Exhausted GPU (free_gb == 0.0, self_held == 0) must NOT jump to 0.75 * total_gb or pass executable_fits!
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(af2._apple, "is_metal_backend", lambda: False)
    allocator["bytes_limit"] = 0
    allocator["bytes_in_use"] = 0
    monkeypatch.setattr(af2.jax, "devices", lambda: [SimpleNamespace(memory_stats=lambda: allocator)])
    monkeypatch.setattr(cuda, "cuda_default_mempool_reserved_bytes", lambda: 0)
    monkeypatch.setattr(design_workers, "visible_design_gpus", lambda: ["GPU-0", "GPU-1"])
    monkeypatch.setattr(design_workers, "design_gpu_memory_gb", lambda: {"GPU-0": (12.0, 16.0), "GPU-1": (0.0, 16.0)})
    assert af2.worker_memory_budget_bytes() == 1.0
    fake_exe = SimpleNamespace(
        memory_analysis=lambda: SimpleNamespace(temp_size_in_bytes=1024, argument_size_in_bytes=0, output_size_in_bytes=0)
    )
    assert af2.executable_fits(fake_exe) is False

    # Multi-GPU: device-0 self_held_gb must NOT be credited to GPU-1.
    allocator["bytes_in_use"] = int(4.0 * GIB)
    monkeypatch.setattr(design_workers, "design_gpu_memory_gb", lambda: {"GPU-0": (10.0, 16.0), "GPU-1": (5.0, 16.0)})
    assert af2.worker_memory_budget_bytes() / GIB == pytest.approx(5.0, abs=0.05)

    # When bytes_limit > 0 (from_jax_limit=True), effective_cuda_vram_gib skips cuda_default_mempool_reserved_bytes.
    monkeypatch.setattr(cuda, "is_cuda_backend", lambda: True)
    allocator["bytes_limit"] = int(16.0 * GIB)
    monkeypatch.setattr(cuda, "cuda_default_mempool_reserved_bytes", lambda: pytest.fail("unexpected mempool query"))
    assert cuda.effective_cuda_vram_gib() == pytest.approx(16.0, rel=1e-6)


def test_predict_oom_eviction_lru_refence_and_base_shape_concurrency(monkeypatch):
    """Unified _CompiledPredictionEntry LRU + per-base-shape locking handles OOM step-down, LRU re-fence, zero hit probes, and FG/BG races."""
    import threading
    from bindcraft import af2
    from bindcraft.protein import Protein, ResidueFlags

    monkeypatch.setattr(af2._apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(cuda, "is_cuda_backend", lambda: True)
    monkeypatch.setattr(cuda, "cueq_tri_attn_available", lambda: True)
    monkeypatch.setattr(cuda, "recommended_cuda_unchunked_max_len", lambda *a, **kw: 768)
    monkeypatch.setattr(af2.af_data, "get_model_haiku_params", lambda **kw: {"p": jnp.zeros((1,))})
    monkeypatch.setattr(af2.af_model, "RunModel", lambda cfg, params=None, use_multimer=False: SimpleNamespace(config=cfg))

    def _mk_prot(n):
        return Protein(
            sequence=jnp.eye(20, dtype=jnp.float32)[np.zeros(n, dtype=int)],
            atoms=jnp.zeros((n, 37, 3), dtype=jnp.float32),
            atom_mask=jnp.ones((n, 37), dtype=bool),
            flags=jnp.full((n,), int(ResidueFlags.DESIGN), dtype=jnp.int32),
            residue_index=jnp.arange(n, dtype=jnp.int32),
        )

    def _ok_result(*args):
        n = int(args[2].shape[0])
        return (
            jnp.zeros((n, 37, 3), dtype=jnp.float16),
            jnp.ones((n, 37), dtype=bool),
            {"plddt": jnp.full((n,), 0.9, dtype=jnp.float32)},
        )

    fence_calls = []
    orig_block = af2.jax.block_until_ready

    def spy_block(x):
        fence_calls.append(True)
        return orig_block(x)

    monkeypatch.setattr(af2.jax, "block_until_ready", spy_block)

    # 1. OOM eviction clears entry (and fenced flag) -> step-down fences; rebuilding None re-fences; zero probe on hit!
    model = af2.AlphaFoldDesignModel(
        "model_1_multimer_v3",
        data_dir="fixture-only",
        num_recycle=0,
        dropout=False,
        length_bucket_size=32,
        attention_backend="cudnn",
        subbatch_size="auto",
        is_validation=True,
    )
    state = {"fail_none_once": False}

    def fake_compiled_pred(m, padded_len, *, subbatch_size="auto", **kw):
        def run(*args):
            if subbatch_size is None and state["fail_none_once"]:
                state["fail_none_once"] = False
                raise RuntimeError("RESOURCE_EXHAUSTED: transient OOM after prior success")
            return _ok_result(*args)

        return SimpleNamespace(lower=lambda *a: SimpleNamespace(compile=lambda: run), __call__=lambda self, *a: run(*a))

    monkeypatch.setattr(model, "_compiled_complex_prediction", fake_compiled_pred)
    p32, p64, p96 = _mk_prot(32), _mk_prot(64), _mk_prot(96)

    model.predict({"complex": {"B": p32}}, model="model_1_multimer_v3")
    assert len(fence_calls) == 1
    entry_none = next(iter(model.prediction_executables.compiled_functions.values()))
    assert entry_none.subbatch is None and entry_none.fenced is True

    # Cache hit and has_in_memory_prediction_shape MUST NOT call resolve_subbatch_size / nvidia-smi!
    real_resolve = af2.resolve_subbatch_size
    monkeypatch.setattr(af2, "resolve_subbatch_size", lambda *a, **kw: pytest.fail("unexpected resolve_subbatch_size on cache hit"))
    assert model.has_in_memory_prediction_shape("model_1_multimer_v3", 32) is True
    model.predict({"complex": {"B": p32}}, model="model_1_multimer_v3")
    assert len(fence_calls) == 1  # already fenced!
    monkeypatch.setattr(af2, "resolve_subbatch_size", real_resolve)

    # Transient OOM on cached None evicts it, steps down to 256, fences, and learns 256.
    state["fail_none_once"] = True
    model.predict({"complex": {"B": p32}}, model="model_1_multimer_v3")
    entry_256 = next(iter(model.prediction_executables.compiled_functions.values()))
    assert entry_256.subbatch == 256 and entry_256.fenced is True
    assert len(fence_calls) == 2

    # Clearing cache + learned subbatch rebuilds None and re-fences!
    model.prediction_executables.compiled_functions.clear()
    model.prediction_shape_subbatch.clear()
    model.predict({"complex": {"B": p32}}, model="model_1_multimer_v3")
    entry_rebuilt = next(iter(model.prediction_executables.compiled_functions.values()))
    assert entry_rebuilt.subbatch is None and entry_rebuilt.fenced is True
    assert len(fence_calls) == 3

    # 2. Natural LRU eviction + recency ordering (32, 64, 32, 96, 64 -> 64 evicted & re-fences!)
    model_lru = af2.AlphaFoldDesignModel(
        "model_1_multimer_v3",
        data_dir="fixture-only",
        num_recycle=0,
        dropout=False,
        length_bucket_size=32,
        max_cache_size=2,
        attention_backend="cudnn",
        subbatch_size="auto",
        is_validation=True,
    )
    monkeypatch.setattr(model_lru, "_compiled_complex_prediction", fake_compiled_pred)
    fence_calls.clear()
    model_lru.predict({"complex": {"B": p32}}, model="model_1_multimer_v3")  # fence 1
    model_lru.predict({"complex": {"B": p64}}, model="model_1_multimer_v3")  # fence 2
    model_lru.predict({"complex": {"B": p32}}, model="model_1_multimer_v3")  # hit -> promotes p32 to MRU!
    assert len(fence_calls) == 2
    model_lru.predict({"complex": {"B": p96}}, model="model_1_multimer_v3")  # evicts p64 -> fence 3
    assert len(fence_calls) == 3
    assert len(model_lru.prediction_executables.compiled_functions) == 2
    assert model_lru.has_in_memory_prediction_shape("model_1_multimer_v3", 64) is False
    model_lru.predict({"complex": {"B": p64}}, model="model_1_multimer_v3")  # evicted p64 MUST re-fence -> fence 4!
    assert len(fence_calls) == 4

    # 3. Real FG/BG barrier concurrency test at max_cache_size=1:
    #    - BG nonblocking compile yields busy immediately while FG holds per-base-shape lock
    #    - FG OOM on None steps down to 256 without poisoning cache, learns 256, and fences
    #    - Concurrent FG thread waiting on the same base shape reuses healthy 256 with ZERO extra compile
    #    - Eviction by p64 preserves learned 256 on p32 re-entry!
    model_conc = af2.AlphaFoldDesignModel(
        "model_1_multimer_v3",
        data_dir="fixture-only",
        num_recycle=0,
        dropout=False,
        length_bucket_size=32,
        max_cache_size=1,
        attention_backend="cudnn",
        subbatch_size="auto",
        is_validation=True,
    )
    in_compile = threading.Event()
    release_compile = threading.Event()
    compiled_subbatches: list[tuple[int, int | None]] = []

    def barrier_pred(m, padded_len, *, subbatch_size="auto", **kw):
        def _compile():
            compiled_subbatches.append((padded_len, subbatch_size))
            if padded_len == 32 and subbatch_size is None:
                in_compile.set()
                assert release_compile.wait(timeout=5.0)
                raise RuntimeError("RESOURCE_EXHAUSTED: simulated None OOM")
            return _ok_result

        return SimpleNamespace(lower=lambda *a: SimpleNamespace(compile=_compile), __call__=lambda self, *a: _ok_result(*a))

    monkeypatch.setattr(model_conc, "_compiled_complex_prediction", barrier_pred)
    fence_calls.clear()
    fg1_out: list = []
    fg2_out: list = []
    bg_ready: list = []

    def _fg1():
        fg1_out.append(model_conc.predict({"complex": {"B": p32}}, model="model_1_multimer_v3"))

    def _fg2():
        fg2_out.append(model_conc.predict({"complex": {"B": p32}}, model="model_1_multimer_v3"))

    def _bg():
        model_conc.predict({"complex": {"B": p32}}, model="model_1_multimer_v3", compile_only=True, compile_blocking=False)
        bg_ready.append(getattr(model_conc._tls, "predict_compile_ready", None))

    t_fg1 = threading.Thread(target=_fg1)
    t_fg1.start()
    assert in_compile.wait(timeout=5.0)

    # Nonblocking BG compile for the same base shape returns immediately with predict_compile_ready=False!
    t_bg = threading.Thread(target=_bg)
    t_bg.start()
    t_bg.join(timeout=2.0)
    assert not t_bg.is_alive()
    assert bg_ready == [False]

    # Concurrent FG2 blocks on the base-shape lock, then reuses FG1's healthy 256 entry!
    t_fg2 = threading.Thread(target=_fg2)
    t_fg2.start()
    release_compile.set()
    t_fg1.join(timeout=5.0)
    t_fg2.join(timeout=5.0)
    assert len(fg1_out) == 1 and len(fg2_out) == 1
    assert compiled_subbatches == [(32, None), (32, 256)]
    assert len(fence_calls) == 1
    assert model_conc.last_subbatch_size == 256

    # Evicting p32 with p64 at max_cache_size=1 and re-entering p32 starts directly at learned 256 (never re-OOMs None)!
    model_conc.predict({"complex": {"B": p64}}, model="model_1_multimer_v3")
    assert model_conc.has_in_memory_prediction_shape("model_1_multimer_v3", 32) is False
    model_conc.predict({"complex": {"B": p32}}, model="model_1_multimer_v3")
    assert compiled_subbatches == [(32, None), (32, 256), (64, None), (32, 256)]
    assert len(fence_calls) == 3

    # 4. BG compile_only installs unfenced entry; first FG run fences it (or evicts & downgrades on first-exec OOM)!
    model_bg = af2.AlphaFoldDesignModel(
        "model_1_multimer_v3",
        data_dir="fixture-only",
        num_recycle=0,
        dropout=False,
        length_bucket_size=32,
        max_cache_size=1,
        attention_backend="cudnn",
        subbatch_size="auto",
        is_validation=True,
    )
    bg_exec_attempts: list[int | None] = []

    def bg_first_exec_oom(m, padded_len, *, subbatch_size="auto", **kw):
        def run(*args):
            bg_exec_attempts.append(subbatch_size)
            if subbatch_size is None:
                raise RuntimeError("RESOURCE_EXHAUSTED: first-exec OOM on BG-compiled None")
            return _ok_result(*args)

        return SimpleNamespace(lower=lambda *a: SimpleNamespace(compile=lambda: run), __call__=lambda self, *a: run(*a))

    monkeypatch.setattr(model_bg, "_compiled_complex_prediction", bg_first_exec_oom)
    fence_calls.clear()
    model_bg.predict({"complex": {"B": p32}}, model="model_1_multimer_v3", compile_only=True, compile_blocking=False)
    assert getattr(model_bg._tls, "predict_compile_ready") is True
    assert next(iter(model_bg.prediction_executables.compiled_functions.values())).fenced is False
    assert len(fence_calls) == 0

    model_bg.predict({"complex": {"B": p32}}, model="model_1_multimer_v3")
    assert bg_exec_attempts == [None, 256]
    entry_after = next(iter(model_bg.prediction_executables.compiled_functions.values()))
    assert entry_after.subbatch == 256 and entry_after.fenced is True
    assert len(fence_calls) == 1

    # 5. Astra P1 #6: compile_only=False, compile_blocking=False when cross-process lock is busy MUST still run real inference!
    from contextlib import contextmanager
    model_nb = af2.AlphaFoldDesignModel(
        "model_1_multimer_v3",
        data_dir="fixture-only",
        num_recycle=0,
        dropout=False,
        length_bucket_size=32,
        attention_backend="cudnn",
        subbatch_size="auto",
        is_validation=True,
    )
    nb_executed = []

    def nb_pred(m, padded_len, *, subbatch_size="auto", **kw):
        def run(*args):
            nb_executed.append(subbatch_size)
            return _ok_result(*args)
        class _CallableJit:
            def lower(self, *a):
                return SimpleNamespace(compile=lambda: run)
            def __call__(self, *a):
                return run(*a)
        return _CallableJit()

    @contextmanager
    def _busy_lock(_key, blocking=True):
        yield False

    monkeypatch.setattr(model_nb, "_compiled_complex_prediction", nb_pred)
    monkeypatch.setattr(af2, "one_worker_compiles", _busy_lock)
    out_nb = model_nb.predict({"complex": {"B": p32}}, model="model_1_multimer_v3", compile_only=False, compile_blocking=False)
    assert nb_executed == [None]
    assert float(jnp.mean(out_nb["complex"].metrics["plddt"])) == pytest.approx(0.9)

    # 6. Astra P1 #7: Late OOM on stale cached None after narrower 128 was learned & LRU-evicted MUST NOT widen 128 -> 256!
    @contextmanager
    def _free_lock(_key, blocking=True):
        yield True

    monkeypatch.setattr(af2, "one_worker_compiles", _free_lock)
    model_mono = af2.AlphaFoldDesignModel(
        "model_1_multimer_v3",
        data_dir="fixture-only",
        num_recycle=0,
        dropout=False,
        length_bucket_size=32,
        max_cache_size=1,
        attention_backend="cudnn",
        subbatch_size="auto",
        is_validation=True,
    )
    a_entered = threading.Event()
    release_a = threading.Event()
    mono_compiled: list[tuple[int, int | None]] = []
    phase = {"step": "init"}

    def mono_pred(m, padded_len, *, subbatch_size="auto", **kw):
        def _compile():
            mono_compiled.append((padded_len, subbatch_size))
            def _run(*args):
                if padded_len == 32 and subbatch_size is None:
                    if phase["step"] == "init":
                        return _ok_result(*args)
                    if phase["step"] == "a_hold":
                        phase["step"] = "b_oom"
                        a_entered.set()
                        assert release_a.wait(timeout=5.0)
                        raise RuntimeError("RESOURCE_EXHAUSTED: A late OOM on None")
                    raise RuntimeError("RESOURCE_EXHAUSTED: B OOM on None")
                if padded_len == 32 and subbatch_size == 256 and phase["step"] == "b_oom":
                    raise RuntimeError("RESOURCE_EXHAUSTED: B OOM on 256")
                return _ok_result(*args)
            return _run
        return SimpleNamespace(lower=lambda *a: SimpleNamespace(compile=_compile), __call__=lambda *a: _ok_result(*a))

    monkeypatch.setattr(model_mono, "_compiled_complex_prediction", mono_pred)
    # Seed cached None entry
    model_mono.predict({"complex": {"B": p32}}, model="model_1_multimer_v3")
    phase["step"] = "a_hold"
    a_out: list = []
    t_a = threading.Thread(target=lambda: a_out.append(model_mono.predict({"complex": {"B": p32}}, model="model_1_multimer_v3")))
    t_a.start()
    assert a_entered.wait(timeout=5.0)
    # Thread B hits OOM on None and 256 -> learns 128!
    model_mono.predict({"complex": {"B": p32}}, model="model_1_multimer_v3")
    assert model_mono.last_subbatch_size == 128
    # Another shape (p64) evicts p32's 128 entry from the 1-slot LRU!
    phase["step"] = "after_evict"
    model_mono.predict({"complex": {"B": p64}}, model="model_1_multimer_v3")
    # Release A: A's late OOM on None MUST NOT try 256 or widen learned 128 -> 256!
    release_a.set()
    t_a.join(timeout=5.0)
    assert len(a_out) == 1
    assert model_mono.last_subbatch_size == 128
    assert list(model_mono.prediction_shape_subbatch.values()) == [128]

    # Astra re-check: Busy-lock nonblocking inference OOM step-down MUST ALSO record learned monotonic downgrade!
    model_busy_oom = af2.AlphaFoldDesignModel(
        presets=("model_1_multimer_v3",),
        data_dir="fixture-only",
        num_recycle=0,
        dropout=False,
        length_bucket_size=32,
        max_cache_size=4,
        attention_backend="cudnn",
        subbatch_size="auto",
        is_validation=True,
    )
    busy_attempts: list[int | None] = []

    class _BusyOomJit:
        def __init__(self, sb):
            self.sb = sb
        def lower(self, *a):
            raise AssertionError("compile lock busy; should not lower")
        def __call__(self, *args):
            busy_attempts.append(self.sb)
            if self.sb in (None, 256):
                raise RuntimeError("RESOURCE_EXHAUSTED: busy-lock OOM")
            return _ok_result(*args)

    from contextlib import nullcontext
    monkeypatch.setattr(af2, "one_worker_compiles", lambda shape, blocking=True: nullcontext(False))
    monkeypatch.setattr(model_busy_oom, "_compiled_complex_prediction", lambda m, n, *, subbatch_size="auto", **kw: _BusyOomJit(subbatch_size))
    model_busy_oom.predict({"complex": {"B": p32}}, model="model_1_multimer_v3", compile_only=False, compile_blocking=False)
    assert busy_attempts == [None, 256, 128]
    assert list(model_busy_oom.prediction_shape_subbatch.values()) == [128]
    busy_attempts.clear()
    model_busy_oom.predict({"complex": {"B": p32}}, model="model_1_multimer_v3", compile_only=False, compile_blocking=False)
    assert busy_attempts == [128]  # Second call starts directly at learned 128!
