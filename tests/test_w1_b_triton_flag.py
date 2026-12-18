# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
"""Unit tests for import-time XLA Triton GEMM flag default and operator override preservation."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _probe_import_env(extra_env: dict[str, str]) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("XLA_FLAGS", "BC2_FAST_KERNELS", "BC2_XLA_EXTRA", "TRITON_CACHE_DIR", "JAX_PLATFORMS")
    }
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["JAX_PLATFORMS"] = "cpu"
    env.update(extra_env)
    code = (
        "import json, os, bindcraft; "
        "print(json.dumps({'XLA_FLAGS': os.environ.get('XLA_FLAGS', '')}))"
    )
    out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True)
    return json.loads(out.strip().splitlines()[-1])


def test_import_time_xla_flag_defaults_false_and_respects_operator_override():
    res_default = _probe_import_env({})
    assert "--xla_gpu_enable_triton_gemm=false" in res_default["XLA_FLAGS"]

    res_op = _probe_import_env({"XLA_FLAGS": "--xla_gpu_enable_triton_gemm=true"})
    assert res_op["XLA_FLAGS"].strip() == "--xla_gpu_enable_triton_gemm=true"
