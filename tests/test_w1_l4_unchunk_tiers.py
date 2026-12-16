# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
"""CPU-only unit tests for Wave 1 Lane L4 higher auto-unchunked VRAM tiers (48 GB & 96 GB GPUs)."""
from types import SimpleNamespace

import pytest

from bindcraft import _accel_cuda as cuda
from bindcraft import af2

GIB = 1 << 30


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in (
        "BC2_CUDA_MAX_UNCHUNKED_LEN",
        "XLA_PYTHON_CLIENT_MEM_FRACTION",
        "XLA_CLIENT_MEM_FRACTION",
        "CUDA_VISIBLE_DEVICES",
    ):
        monkeypatch.delenv(key, raising=False)


def test_tier_tables_are_strictly_monotonic():
    for table in (cuda.CUDA_UNCHUNKED_TIERS_GIB, cuda.CUDA_INFERENCE_UNCHUNKED_TIERS_GIB):
        gibs = [g for g, _ in table]
        lens = [n for _, n in table]
        assert gibs == sorted(set(gibs))
        assert lens == sorted(set(lens))


@pytest.mark.parametrize(
    "vram_gib,expected_grad,expected_inf",
    [
        (23.88, 768, 1024),   # 32 GB card (e.g. RTX 5090 @ 0.75x) stays at 768 grad
        (30.00, 768, 1024),   # 40 GB card stays at 768 grad
        (32.00, 896, 1024),   # Shared/tight 48 GB edge -> 896 grad
        (32.50, 896, 1024),   # Shared 48 GB -> 896 grad
        (33.50, 960, 1024),   # 48 GB dedicated edge -> 960 grad
        (33.74, 960, 1024),   # Measured L40/L40S (46068 MiB * 0.75) -> 960 grad
        (36.00, 960, 1024),   # Full 48 GiB (A40/RTX 6000 Ada) -> 960 grad
        (59.74, 1024, 1024),  # Unqualified 80 GB card stays at 1024
        (64.00, 1280, 1280),  # 96 GB+ lower edge -> 1280 grad & inference
        (71.69, 1280, 1280),  # Measured RTX PRO 6000 96 GB (97887 MiB * 0.75) -> 1280
    ],
)
def test_gpu_sku_unchunked_tier_mapping(vram_gib, expected_grad, expected_inf):
    assert cuda.recommended_cuda_unchunked_max_len(vram_gib) == expected_grad
    assert cuda.recommended_cuda_unchunked_max_len(vram_gib, is_inference=True) == expected_inf


def test_resolve_subbatch_size_48gb_and_96gb_auto(monkeypatch):
    stats = {}
    device = SimpleNamespace(memory_stats=lambda: stats)
    monkeypatch.setattr(af2._apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(cuda, "is_cuda_backend", lambda: True)
    monkeypatch.setattr(cuda, "cueq_tri_attn_available", lambda: True)
    monkeypatch.setattr(cuda.jax, "devices", lambda: [device])

    # Shared 48 GB (32.5 GiB): unchunked grad through 896, subbatch=256 at 928; inference through 1024
    stats["bytes_limit"] = int(32.5 * GIB)
    assert af2.resolve_subbatch_size(896, "auto", fast_kernels=True, attention_backend="cudnn") is None
    assert af2.resolve_subbatch_size(928, "auto", fast_kernels=True, attention_backend="cudnn") == 256
    assert af2.resolve_subbatch_size(1024, "auto", fast_kernels=True, attention_backend="cudnn", is_inference=True) is None

    # Dedicated L40S 48 GB (33.74 GiB): unchunked grad through 960, subbatch=256 at 992
    stats["bytes_limit"] = int(33.74 * GIB)
    assert af2.resolve_subbatch_size(896, "auto", fast_kernels=True, attention_backend="cudnn") is None
    assert af2.resolve_subbatch_size(960, "auto", fast_kernels=True, attention_backend="cudnn") is None
    assert af2.resolve_subbatch_size(992, "auto", fast_kernels=True, attention_backend="cudnn") == 256
    assert af2.resolve_subbatch_size(1024, "auto", fast_kernels=True, attention_backend="cudnn", is_inference=True) is None
    assert af2.resolve_subbatch_size(1056, "auto", fast_kernels=True, attention_backend="cudnn", is_inference=True) == 256

    # Dedicated RTX PRO 6000 96 GB (71.69 GiB): unchunked grad & inference through 1280, subbatch=256 at 1312
    stats["bytes_limit"] = int(71.69 * GIB)
    assert af2.resolve_subbatch_size(1152, "auto", fast_kernels=True, attention_backend="cudnn") is None
    assert af2.resolve_subbatch_size(1280, "auto", fast_kernels=True, attention_backend="cudnn") is None
    assert af2.resolve_subbatch_size(1312, "auto", fast_kernels=True, attention_backend="cudnn") == 256
    assert af2.resolve_subbatch_size(1280, "auto", fast_kernels=True, attention_backend="cudnn", is_inference=True) is None
    assert af2.resolve_subbatch_size(1312, "auto", fast_kernels=True, attention_backend="cudnn", is_inference=True) == 256


@pytest.mark.parametrize(
    "tier_min_gib,measured_claimed_gib,measured_resident_gib",
    [
        (32.0, 21.0291, 2.4378),  # N=896 on L40S
        (33.5, 24.0932, 2.4378),  # N=960 on L40S
        (64.0, 42.5589, 2.4380),  # N=1280 on RTX PRO 6000
    ],
)
def test_promoted_tier_lower_edges_satisfy_executable_fits_invariant(
    monkeypatch, tier_min_gib, measured_claimed_gib, measured_resident_gib
):
    monkeypatch.setattr(af2, "worker_memory_budget_bytes", lambda: tier_min_gib * GIB)
    monkeypatch.setattr(af2, "resident_design_bytes", lambda: measured_resident_gib * GIB)
    fake_exe = SimpleNamespace(
        memory_analysis=lambda: SimpleNamespace(
            temp_size_in_bytes=measured_claimed_gib * GIB,
            argument_size_in_bytes=0,
            output_size_in_bytes=0,
        )
    )
    assert af2.executable_fits(fake_exe) is True
