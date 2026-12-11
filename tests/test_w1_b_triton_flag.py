# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
"""Unit tests for Wave 1 lane W1-B: gated BC2_TRITON_GEMM XLA flag wiring."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import bindcraft

REPO_ROOT = Path(__file__).resolve().parents[1]


def _probe_import_env(extra_env: dict[str, str]) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("XLA_FLAGS", "BC2_TRITON_GEMM", "BC2_FAST_KERNELS", "BC2_XLA_EXTRA", "TRITON_CACHE_DIR", "JAX_PLATFORMS")
    }
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["JAX_PLATFORMS"] = "cpu"
    env.update(extra_env)
    code = (
        "import json, os, bindcraft; "
        "print(json.dumps({'XLA_FLAGS': os.environ.get('XLA_FLAGS', ''), "
        "'TRITON_CACHE_DIR': os.environ.get('TRITON_CACHE_DIR', '')}))"
    )
    out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True)
    import json
    return json.loads(out.strip().splitlines()[-1])


def test_resolve_triton_gemm_enabled_matrix():
    assert bindcraft.resolve_triton_gemm_enabled({}) is False
    assert bindcraft.resolve_triton_gemm_enabled({"BC2_TRITON_GEMM": "auto"}) is False
    assert bindcraft.resolve_triton_gemm_enabled({"BC2_TRITON_GEMM": "0"}) is False
    assert bindcraft.resolve_triton_gemm_enabled({"BC2_TRITON_GEMM": "1"}) is True
    assert bindcraft.resolve_triton_gemm_enabled({"BC2_TRITON_GEMM": "true"}) is True
    # BC2_FAST_KERNELS=0 must override BC2_TRITON_GEMM=1
    assert bindcraft.resolve_triton_gemm_enabled({"BC2_TRITON_GEMM": "1", "BC2_FAST_KERNELS": "0"}) is False
    assert bindcraft.resolve_triton_gemm_enabled({"BC2_TRITON_GEMM": "1", "BC2_FAST_KERNELS": "false"}) is False


def test_import_time_xla_flag_respects_bc2_triton_gemm_and_operator_override(tmp_path):
    # Default -> false
    res_default = _probe_import_env({})
    assert "--xla_gpu_enable_triton_gemm=false" in res_default["XLA_FLAGS"]

    # Explicit opt-in -> true
    res_on = _probe_import_env({"BC2_TRITON_GEMM": "1"})
    assert "--xla_gpu_enable_triton_gemm=true" in res_on["XLA_FLAGS"]
    assert "--xla_gpu_enable_triton_gemm=false" not in res_on["XLA_FLAGS"]

    # BC2_FAST_KERNELS=0 overrides BC2_TRITON_GEMM=1 -> false
    res_fast_off = _probe_import_env({"BC2_TRITON_GEMM": "1", "BC2_FAST_KERNELS": "0"})
    assert "--xla_gpu_enable_triton_gemm=false" in res_fast_off["XLA_FLAGS"]

    # Explicit operator XLA_FLAGS is never clobbered
    res_op = _probe_import_env({"BC2_TRITON_GEMM": "1", "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false"})
    assert res_op["XLA_FLAGS"].strip() == "--xla_gpu_enable_triton_gemm=false"

    # Unwritable HOME falls back to private writable TRITON_CACHE_DIR when Triton GEMM is enabled
    missing_home = str(tmp_path / "nonexistent_home")
    res_home = _probe_import_env({"BC2_TRITON_GEMM": "1", "HOME": missing_home})
    assert res_home["TRITON_CACHE_DIR"]
    assert os.path.isdir(res_home["TRITON_CACHE_DIR"])
    assert os.access(res_home["TRITON_CACHE_DIR"], os.W_OK)
