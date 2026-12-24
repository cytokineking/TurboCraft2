"""CPU unit tests for T7 SM120 cuBLASLt / FoldJet BF16 wiring."""
from __future__ import annotations

import os
from unittest import mock

from bindcraft import af2
from bindcraft.cuda_foldjet import foldjet_ops


def test_cuda_kernel_env_identity_includes_foldjet():
    base = af2.AlphaFoldDesignModel._cuda_kernel_env_identity()
    keys = (
        "BC2_CUDA_FOLDJET_TRIMUL",
        "BC2_CUDA_FOLDJET_TRIATTN",
        "BC2_CUDA_FOLDJET_TRIATTN_PAD",
        "BC2_CUDA_FOLDJET_TRIATTN_SPLIT",
        "BC2_CUDA_FOLDJET_TRIMUL_DXN_MODE",
        "BC2_CUDA_FOLDJET_CUBLASLT",
    )
    for k in keys:
        with mock.patch.dict(os.environ, {k: "1"}, clear=False):
            changed = af2.AlphaFoldDesignModel._cuda_kernel_env_identity()
        assert changed != base, f"Env key {k} missing from _cuda_kernel_env_identity()"


def test_t7_env_defaults_are_opt_in():
    clean = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("BC2_CUDA_FOLDJET_", "BC2_CUDA_REC0_"))
    }
    with mock.patch.dict(os.environ, clean, clear=True):
        assert foldjet_ops.foldjet_trimul_enabled() is False
        assert foldjet_ops.foldjet_triattn_enabled() is False
        assert foldjet_ops.foldjet_cublaslt_mode() == 0


def test_t7_env_parsing():
    with mock.patch.dict(
        os.environ,
        {
            "BC2_CUDA_FOLDJET_CUBLASLT": "2",
        },
        clear=False,
    ):
        assert foldjet_ops.foldjet_cublaslt_mode() == 2
