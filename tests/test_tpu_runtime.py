# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
"""Cloud TPU topology discovery, double-remap protection, runtime policy freeze, and peak plausibility tests."""
from __future__ import annotations

import json
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest

from bindcraft import _accel_tpu as tpu, _pallas_tpu_ops, _tpu, _tpu_tuning as tuning, af2, cli, design_workers


@pytest.fixture
def clean_tpu_env(monkeypatch):
    for key in (
        "TPU_VISIBLE_CHIPS", "TPU_ACCELERATOR_TYPE", "TPU_CHIPS_PER_HOST_BOUNDS", "TPU_HOST_BOUNDS",
        "TPU_LIBRARY_PATH", "XRT_TPU_CONFIG", "JAX_PLATFORMS", "JAX_PLATFORM_NAME",
        "BINDCRAFT_TPU_IDS", "BINDCRAFT_TPU_PARENT_CHIPS", "BINDCRAFT_TPU_PARENT_RESOLVED",
        "BINDCRAFT_TPU_PARENT_ORIG_JAX_PLATFORMS", "BINDCRAFT_TPU_SINGLE_CHIP_RESOLVED",
        "BINDCRAFT_GPU_IDS", "BINDCRAFT_DESIGN_WORKERS",
    ):
        monkeypatch.delenv(key, raising=False)


def test_vfio_tpu_chip_indices_filters_google_tpu_devices(monkeypatch, tmp_path):
    devs = []
    for idx, (vendor, pci_class) in enumerate((
        ("0x1ae0", "0xff0000"), ("0x1ae0", "0xff0000"), ("0x1ae0", "0x120000"),
        ("0x1ae0", "0xff0000"), ("0x1ae0", "0x020000"), ("0x10de", "0x030200"),
    )):
        d = tmp_path / f"vfio{idx}"
        (d / "device").mkdir(parents=True)
        (d / "device" / "vendor").write_text(vendor + "\n", encoding="utf-8")
        (d / "device" / "class").write_text(pci_class + "\n", encoding="utf-8")
        devs.append(str(d))
    monkeypatch.setattr(_tpu.glob, "glob", lambda pattern: devs if "vfio-dev" in pattern else [])
    assert _tpu._vfio_tpu_chip_indices() == ["0", "1", "2", "3"]


def test_tpu_double_remap_gpu_before_tpu_and_sliced_detection(clean_tpu_env, monkeypatch, tmp_path):
    assert _tpu.tpu_requested({"TPU_VISIBLE_CHIPS": "1,2"}) is True
    assert _tpu.visible_tpu_chips({"TPU_VISIBLE_CHIPS": "1,2"}) == ["1", "2"]
    assert _tpu.visible_tpu_chips({"TPU_VISIBLE_CHIPS": "1,2", "JAX_PLATFORMS": "cpu"}) == []

    monkeypatch.setattr(_tpu, "_local_tpu_chip_indices", lambda: ["0", "1"])
    monkeypatch.setattr(_tpu, "_has_tpu_device_files", lambda: True)
    monkeypatch.setenv("TPU_ACCELERATOR_TYPE", "v5e-1")
    monkeypatch.setenv("TPU_CHIPS_PER_HOST_BOUNDS", "2,2,1")
    assert _tpu.visible_tpu_chips() == ["0"]
    monkeypatch.delenv("TPU_ACCELERATOR_TYPE", raising=False)
    monkeypatch.delenv("TPU_CHIPS_PER_HOST_BOUNDS", raising=False)

    monkeypatch.setattr(_tpu, "tpu_requested", lambda env=None: True)
    monkeypatch.setattr(_tpu, "visible_tpu_chips", lambda env=None: ["4", "5", "6", "7"])
    cfg_path = tmp_path / "offset.json"
    cfg_path.write_text(json.dumps({"target": "hPDL1", "binder_lengths": [64, 64]}), encoding="utf-8")
    fanout, single = cli._cli_tpu_chip_plan(str(cfg_path), ["gpu_ids=1,3"])
    assert fanout == ["5", "7"] and single is None
    monkeypatch.setenv("BINDCRAFT_TPU_PARENT_CHIPS", ",".join(fanout))
    monkeypatch.setenv("BINDCRAFT_TPU_PARENT_RESOLVED", "1")
    monkeypatch.setattr(design_workers, "selected_design_gpus", lambda *a, **kw: pytest.fail("must not call selected_design_gpus on TPU"))
    monkeypatch.setattr(design_workers, "campaign_length_buckets", lambda settings: ())
    monkeypatch.setattr(design_workers, "worker_cpu_slices", lambda n: [[] for _ in range(n)])
    monkeypatch.setattr(design_workers, "host_memory_worker_ceiling", lambda n: 8)
    assert [w["tpu"] for w in design_workers.plan_design_workers({"gpu_ids": "1,3"}, residue_count=192)] == ["5", "7"]
    assert _tpu.resolve_tpu_chip_selection(["1", "2", "3"], "0,2") == (["1", "3"], [])
    assert _tpu.resolve_tpu_chip_selection(["4", "5", "6", "7"], "5,7") == (["5", "7"], [])

    seen_envs = []

    class _FakeProc:
        def __init__(self, cmd, env, **kw):
            seen_envs.append(env)
            self.stdout, self.returncode = [], 0
        def wait(self): return 0
        def poll(self): return 0

    monkeypatch.setenv("BINDCRAFT_TPU_SINGLE_CHIP_RESOLVED", "1")
    monkeypatch.setattr(design_workers.subprocess, "Popen", _FakeProc)
    assert design_workers.launch_design_workers([{"tpu": "5", "card": 0, "memory_fraction": 0.0}], str(tmp_path / "l3"), ["true"], report_close=False) == 0
    assert all(k not in seen_envs[0] for k in ("BINDCRAFT_TPU_PARENT_RESOLVED", "BINDCRAFT_TPU_SINGLE_CHIP_RESOLVED", "BINDCRAFT_TPU_PARENT_CHIPS"))


def test_role_and_chip_aware_dispatch_and_policy_freeze(monkeypatch):
    assert tuning.recommended_tpu_attention_route(chip_kind="TPU v6 lite", mxu_column_size=256, role="val", seq_len=192, ln_mode="stock") == "stock"
    assert tuning.recommended_tpu_attention_route(chip_kind="TPU v6 lite", mxu_column_size=256, role="val", seq_len=256, ln_mode="pallas") == "stock"
    assert tuning.recommended_tpu_attention_route(chip_kind="TPU v6 lite", mxu_column_size=256, role="val", seq_len=192, ln_mode="pallas") is None
    assert tuning.recommended_tpu_attention_route(chip_kind="TPU v6 lite", mxu_column_size=256, role="grad", seq_len=192, ln_mode="stock") is None
    assert tuning.recommended_tpu_attention_route(chip_kind="TPU v5 lite", mxu_column_size=128, role="val", seq_len=192, ln_mode="stock") is None

    env_a = {
        "BC2_TPU_TRI_ATTN_IMPL": "bchunk", "BC2_TPU_TRI_ATTN_BLOCK_SIZE": "256",
        "BC2_TPU_TRI_ATTN_BCHUNK_BLOCK_B": "16", "BC2_TPU_TRI_ATTN_SMALL_THRESHOLD": "320",
        "BC2_TPU_LN_IMPL": "pallas", "BC2_TPU_LN_FAST_VARIANCE": "1",
        "BC2_TPU_ROLE_POLICY": "0", "BC2_TPU_FLASH_ATTN": "1",
    }
    pol = tpu.resolve_tpu_runtime_policy(fast_kernels=True, attention_backend="auto", role="val", env=env_a)
    assert (pol.tri_attn_impl, pol.ln_impl, pol.ln_fast_variance, pol.role_policy_enabled) == ("bchunk", "pallas", "fast", False)
    with pytest.raises(AttributeError):
        pol.tri_attn_impl = "stock"  # type: ignore[misc]
    monkeypatch.setattr(tpu, "is_tpu_backend", lambda: True)
    monkeypatch.setattr(_pallas_tpu_ops, "_is_tpu_backend", lambda: False)
    with tpu.tpu_runtime_policy_context(pol):
        monkeypatch.setenv("BC2_TPU_TRI_ATTN_IMPL", "stock")
        monkeypatch.setenv("BC2_TPU_LN_IMPL", "stock")
        assert tpu._tpu_tri_attn_impl_env() == "bchunk" and tpu.active_tpu_layernorm_mode(True) == "pallas"
        assert _pallas_tpu_ops.resolve_ln_use_fast_variance(SimpleNamespace(use_fast_variance=False)) is True


def test_tpu_peak_plausibility_rejects_synthetic_one_byte_peak(monkeypatch):
    exe = SimpleNamespace(memory_analysis=lambda: SimpleNamespace(
        temp_size_in_bytes=1024, argument_size_in_bytes=4096, output_size_in_bytes=2048,
        alias_size_in_bytes=0, peak_memory_in_bytes=1,
    ))
    decision = af2.evaluate_executable_admission(exe, on_tpu=True, budget_bytes=1024.0, resident_bytes=0.0, resident_arg_bytes=0.0)
    assert decision.peak_plausible is False and decision.status == "rejected_over_budget"
    assert decision.reason == "peak_implausible_below_io_floor" and decision.estimate_bytes == 7168
    monkeypatch.setattr(af2, "worker_memory_budget_bytes", lambda: 1024.0)
    monkeypatch.setattr(af2, "resident_design_bytes", lambda: 0.0)
    monkeypatch.setattr(af2.jax, "default_backend", lambda: "tpu")
    assert af2.executable_fits(exe) is False


@pytest.mark.tpu
@pytest.mark.skipif(not tpu.is_tpu_backend(), reason="requires live Cloud TPU backend")
def test_live_tpu_devices_and_runtime_summary():
    devs = jax.local_devices(backend="tpu")
    assert len(devs) >= 1 and tpu.is_tpu_backend() is True
    summary = tpu.tpu_runtime_summary(fast_kernels=True)
    assert summary["is_tpu"] is True and summary["device_kind"] and summary["libtpu_version"]
    assert tpu.effective_tpu_hbm_gib() > 10.0
    out = jax.jit(lambda a, b: a @ b)(jnp.ones((256, 256), jnp.bfloat16), jnp.ones((256, 256), jnp.bfloat16))
    assert float(out[0, 0]) == 256.0
