# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Cloud TPU topology discovery, double-remap protection, runtime policy freeze, and peak plausibility tests."""
from __future__ import annotations

import json
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest

from bindcraft._engine import tpu as tpu
tpu_platform = tpu
from bindcraft import af2, cli, design_workers
from bindcraft.af import accel
from tests.conftest import HAS_ENGINE, requires_engine

if HAS_ENGINE:
    from ariax_formers.tpu import _accel_tpu, _pallas_tpu_ops, _tpu_remat
    from ariax_formers.tpu import _tpu_tuning as tuning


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


@requires_engine
@pytest.mark.usefixtures("tpu_model_bindings")
def test_tpu_double_remap_gpu_before_tpu_and_sliced_detection(clean_tpu_env, monkeypatch, tmp_path):
    assert tpu_platform.tpu_requested({"TPU_VISIBLE_CHIPS": "1,2"}) is True
    assert tpu_platform.visible_tpu_chips({"TPU_VISIBLE_CHIPS": "1,2"}) == ["1", "2"]
    assert tpu_platform.visible_tpu_chips({"TPU_VISIBLE_CHIPS": "1,2", "JAX_PLATFORMS": "cpu"}) == []

    from ariax_formers.tpu import _tpu
    monkeypatch.setattr(_tpu, "_local_tpu_chip_indices", lambda: ["0", "1"])
    monkeypatch.setattr(_tpu, "_has_tpu_device_files", lambda: True)
    monkeypatch.setenv("TPU_ACCELERATOR_TYPE", "v5e-1")
    monkeypatch.setenv("TPU_CHIPS_PER_HOST_BOUNDS", "2,2,1")
    assert tpu_platform.visible_tpu_chips() == ["0"]
    monkeypatch.delenv("TPU_ACCELERATOR_TYPE", raising=False)
    monkeypatch.delenv("TPU_CHIPS_PER_HOST_BOUNDS", raising=False)

    monkeypatch.setattr(tpu_platform, "tpu_requested", lambda env=None: True)
    monkeypatch.setattr(tpu_platform, "visible_tpu_chips", lambda env=None: ["4", "5", "6", "7"])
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
    assert tpu_platform.resolve_tpu_chip_selection(["1", "2", "3"], "0,2") == (["1", "3"], [])
    assert tpu_platform.resolve_tpu_chip_selection(["4", "5", "6", "7"], "5,7") == (["5", "7"], [])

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


@requires_engine
@pytest.mark.usefixtures("tpu_model_bindings")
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
        "BC2_TPU_LN_PROJ_BIAS": "1",
        "BC2_TPU_ROLE_POLICY": "0", "BC2_TPU_FLASH_ATTN": "1",
        "BC2_TPU_REMAT_W3_TIERS": "0", "BC2_TPU_TRIMUL_RESIDENT_N192": "0",
        "BC2_TPU_VAL_TEMPLATE_OPT": "0", "BC2_TPU_VAL_COMPLEX_VMAP_B": "3",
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
        monkeypatch.setenv("BC2_TPU_LN_PROJ_BIAS", "0")
        assert tpu.tpu_tri_attn_impl_env() == "bchunk" and _accel_tpu.active_tpu_layernorm_mode(True) == "pallas"
        assert _pallas_tpu_ops.resolve_ln_use_fast_variance(SimpleNamespace(use_fast_variance=False)) is True
        summary = tpu.tpu_runtime_summary(attention_backend="stock")
        assert summary["tpu_ln_proj_bias"]
        assert not summary["tpu_remat_w3_tiers"] and not summary["tpu_trimul_resident_n192"]
        assert not summary["tpu_val_template_opt"] and summary["tpu_val_complex_vmap_b"] == 3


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


@requires_engine
@pytest.mark.usefixtures("tpu_model_bindings")
def test_tpu_pair_dispatch_and_stock_fallback(monkeypatch):
    import haiku as hk
    from ml_collections import ConfigDict

    monkeypatch.setattr(tpu, "is_tpu_backend", lambda: True)
    monkeypatch.setenv("BC2_FAST_KERNELS", "1")
    monkeypatch.delenv("BC2_TPU_TRIMUL_MODE", raising=False)
    monkeypatch.setenv("BC2_TPU_FLAT_PAIR_TRANS", "1")
    gc = ConfigDict(dict(fast_kernels=True, zero_init=False, subbatch_size=None))
    tm = SimpleNamespace(global_config=gc, config=SimpleNamespace(
        equation="ikc,jkc->ijc", num_intermediate_channel=16, fuse_projection_weights=True,
    ))
    trans = SimpleNamespace(global_config=gc, config=SimpleNamespace(num_intermediate_factor=2))
    act = jax.random.normal(jax.random.PRNGKey(0), (4, 4, 16), jnp.bfloat16)
    mask = jnp.ones(act.shape[:2], act.dtype)
    assert accel.fast_tri_mul_forward(tm, act, mask) is None
    monkeypatch.setenv("BC2_TPU_TRIMUL_MODE", "pg4_autodiff")

    def forward(x, m):
        return accel.fast_tri_mul_forward(tm, x, m), accel.fast_transition_forward(trans, x, m)

    pair = hk.without_apply_rng(hk.transform(forward))
    params = pair.init(jax.random.PRNGKey(1), act, mask)
    for output in pair.apply(params, act, mask):
        assert output.shape == act.shape and jnp.isfinite(output).all()
    with accel.fast_kernels_context(False):
        assert forward(act, mask) == (None, None)


@requires_engine
@pytest.mark.usefixtures("tpu_model_bindings")
@pytest.mark.parametrize("hbm,expected", [
    pytest.param(31.24, ("save_pallas", "save_pallas_stride2", "block"), id="v6e"),
    pytest.param(95.73, ("save_pallas", "save_pallas_stride2", "block"), id="v5p"),
    pytest.param(15.75, ("save_pallas_stride2", "block"), id="v5e"),
])
def test_af2_auto_remat_ladder(monkeypatch, hbm, expected):
    monkeypatch.setenv("BC2_TPU_REMAT_W3_TIERS", "0")
    monkeypatch.setattr(tpu, "is_tpu_backend", lambda: True)
    monkeypatch.setattr(tpu, "effective_tpu_hbm_gib", lambda: hbm)
    monkeypatch.delenv("BC2_TPU_V6E_SAVE_PALLAS_MAX_LEN", raising=False)
    monkeypatch.delenv("BC2_TPU_V5E_SAVE_PALLAS_MAX_LEN", raising=False)
    monkeypatch.delenv("BC2_TPU_V5E_SAVE_PALLAS_STRIDE2_MAX_LEN", raising=False)
    args = dict(initial_policy="auto", global_config={"tpu_remat_policy": "auto"},
                seq_len=480, stack_kind="evoformer")
    assert af2._tpu_remat_fallback_ladder(**args) == _tpu_remat.tpu_remat_fallback_ladder(**args) == expected
    monkeypatch.delenv("BC2_TPU_REMAT_W3_TIERS")
    policy = tpu.resolve_tpu_runtime_policy()
    monkeypatch.setenv("BC2_TPU_REMAT_W3_TIERS", "0")
    with tpu.tpu_runtime_policy_context(policy):
        selected = _tpu_remat.resolve_tpu_remat_policy(args["global_config"], seq_len=480)
    assert selected == {31.24: "save_tri_msa", 95.73: "save_tri_s123_msa", 15.75: "save_tri_msa"}[hbm]
    monkeypatch.setenv("BC2_TPU_V5E_SAVE_PALLAS_STRIDE2_MAX_LEN", "384")
    model = SimpleNamespace(tpu_runtime_policy=policy, fast_kernels=True, tpu_remat_policy="auto")
    retry = af2.AlphaFoldDesignModel._tpu_retry_ladder(model, "auto", 480)
    assert retry[0] == selected and retry[-1] == "block"
    if hbm == 31.24:
        # Execution retries begin with the concrete tier recorded by the compiler.
        retry_ladder = af2.AlphaFoldDesignModel._tpu_retry_ladder
        assert retry_ladder(model, "save_tri_msa", 192) == ("save_tri_msa", "block")
        assert retry_ladder(model, "save_tri_msa", 224) == ("save_tri_msa", "save_tri_stride2_msa", "block")


@requires_engine
@pytest.mark.usefixtures("tpu_model_bindings")
def test_batched_remat_uses_per_lane_budget(monkeypatch):
    monkeypatch.setattr(tpu, "is_tpu_backend", lambda: True)
    monkeypatch.setattr(tpu, "effective_tpu_hbm_gib", lambda: 95.73)
    policy = tpu.resolve_tpu_runtime_policy(env={})._replace(design_batch_size=2)
    with tpu.tpu_runtime_policy_context(policy):
        ladder = af2._tpu_remat_fallback_ladder("auto", seq_len=480)
        assert ladder == ("save_tri_msa", "save_tri_stride2_msa", "block")
        assert _tpu_remat.auto_select_tpu_remat_policy(None, 480) == ladder[0]
        assert _tpu_remat.tpu_remat_fallback_ladder(
            "auto", seq_len=480, effective_hbm_gib=95.73
        )[0] == "save_tri_s123_msa"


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


def test_tpu_prejax_modules_have_no_jax_imports_and_version_is_140():
    import subprocess
    import sys
    import tomllib
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    code = (
        "import sys; "
        "from bindcraft._engine import tpu as tpu_platform; "
        "assert 'jax' not in sys.modules, f'jax leaked: {list(sys.modules)}'; "
        "assert tpu_platform.tpu_requested({'JAX_PLATFORMS': 'tpu'}); "
        "assert 'jax' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(root), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr={proc.stderr} stdout={proc.stdout}"
    with (root / "pyproject.toml").open("rb") as fh:
        data = tomllib.load(fh)
    assert data["project"]["version"] == "2.0.0"


def test_tpu_hoisted_exec_cache_tuple_arity_agreement():
    """_tpu_val_batch.py must safely unpack the 4-tuple entries written by _tpu_val_template.py."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    batch_src = (root / "bindcraft" / "_tpu_val_batch.py").read_text(encoding="utf-8")
    assert "_compiled_exec, cached_fn, adm, _fits, cached_override = cached_entry" not in batch_src
    assert "_compiled_exec, cached_fn, adm, _fits = cached_entry[:4]" in batch_src
