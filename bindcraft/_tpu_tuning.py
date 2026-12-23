# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
# Governed by the Ariax Bio Source-Available License 1.0 (see LICENSE).

"""Empirically calibrated Cloud TPU HBM-tier and attention-routing policies.

Calibrated on GCP TPU v6e-1 (Trillium: 32 GiB HBM / 31.24 GiB usable bytes_limit,
128 MiB VMEM, 256x256 MXU, 1.64 TB/s HBM BW, 920 TFLOPs BF16, jax 0.11.2,
libtpu 0.0.48.1) and v5e-1 (15.75 GiB usable, 128x128 MXU).
"""
from __future__ import annotations

import os

# Conservative HBM-tiered unchunked ceilings (grad, attention_backend='xla', use_remat=True).
# Empirical v6e-1 (31.24 GiB usable) total_est_gib (args + out + temp - alias):
#   N=179:  2.22 GiB | N=192:  2.40 GiB | N=256:  3.85 GiB | N=288:  5.44 GiB
#   N=320:  6.61 GiB | N=384:  8.91 GiB | N=457: 14.79 GiB | N=480: 15.41 GiB
#   N=512: 17.24 GiB | N=617: 30.90 GiB (98.9% -> unsafe without headroom) | N=768: OOM (35.12 GiB temp)
TPU_UNCHUNKED_TIERS_GIB: tuple[tuple[float, int], ...] = (
    (12.0, 384),
    (18.0, 448),
    (22.0, 512),
    (36.0, 640),
    (44.0, 768),
    (64.0, 896),
    (90.0, 1024),
)

# Conservative HBM-tiered unchunked ceilings (inference/val, attention_backend='xla').
# Empirical v6e-1 temp_gib:
#   N=179: 0.46 GiB | N=192: 0.39 GiB | N=256: 0.58 GiB | N=288: 0.94 GiB
#   N=320: 1.28 GiB | N=384: 1.46 GiB | N=480: 7.89 GiB (non-256-aligned XLA cliff).
# Tiers >= 640 are conservative extrapolations pending unchunked val measurements for N >= 512.
TPU_INFERENCE_UNCHUNKED_TIERS_GIB: tuple[tuple[float, int], ...] = (
    (12.0, 512),
    (20.0, 640),
    (28.0, 768),
    (48.0, 1024),
    (64.0, 1280),
)

# Conservative Pallas Mosaic Flash Triangle Attention unchunked ceilings pending
# executable-correlated HBM & routing verification (v5e inference kept at 640).
TPU_FLASH_UNCHUNKED_TIERS_GIB: tuple[tuple[float, int], ...] = (
    (12.0, 512),
    (14.5, 640),
    (24.0, 896),
    (28.0, 1024),
    (64.0, 1280),
)

TPU_FLASH_INFERENCE_UNCHUNKED_TIERS_GIB: tuple[tuple[float, int], ...] = (
    (12.0, 640),
    (24.0, 1024),
    (64.0, 1280),
)


def recommended_tpu_unchunked_max_len(
    effective_hbm_gib: float | None = None,
    *,
    is_inference: bool = False,
    flash_attn: bool = False,
) -> int:
    """Choose unchunked length ceiling for TPU triangle attention by usable HBM budget."""
    override = os.environ.get("BC2_TPU_MAX_UNCHUNKED_LEN", "").strip()
    if override:
        try:
            return max(384, int(override))
        except ValueError:
            pass
    if effective_hbm_gib is None:
        from bindcraft import _accel_tpu
        gib = _accel_tpu.effective_tpu_hbm_gib()
    else:
        gib = float(effective_hbm_gib)
    if gib <= 0.0:
        return 384
    if flash_attn:
        tiers = (
            TPU_FLASH_INFERENCE_UNCHUNKED_TIERS_GIB
            if is_inference
            else TPU_FLASH_UNCHUNKED_TIERS_GIB
        )
    else:
        tiers = (
            TPU_INFERENCE_UNCHUNKED_TIERS_GIB
            if is_inference
            else TPU_UNCHUNKED_TIERS_GIB
        )
    cap = 384
    for min_gib, max_len in tiers:
        if gib >= min_gib:
            cap = max_len
    return cap


def is_v6e_or_newer(
    chip_version: str | None = None,
    mxu_column_size: int | None = None,
) -> bool:
    """Return True when running on Cloud TPU v6e+ (MXU column size >= 256).

    When called with no arguments, inspects the active device via ``_accel_tpu``.
    """
    if chip_version is None and mxu_column_size is None:
        from bindcraft import _accel_tpu
        if not _accel_tpu.is_tpu_backend():
            return False
        try:
            info = _accel_tpu.tpu_device_info() or {}
        except Exception:
            return False
        chip_version = str(info.get("chip_version") or info.get("device_kind") or "").strip().lower() or None
        mxu_column_size = info.get("mxu_column_size")
    if mxu_column_size is not None and int(mxu_column_size) >= 256:
        return True
    if not chip_version:
        return False
    cv = str(chip_version).strip().lower()
    if cv.startswith("tpu "):
        cv = cv[4:].strip()
    if cv.startswith("v") and len(cv) >= 2 and cv[1].isdigit():
        return int(cv[1]) >= 6
    return False


_is_v6e_or_newer = is_v6e_or_newer

# Empirically measured forward-only validation crossover:
#   - v6e-1:
#       * N=192 stock_ln: bchunk 226.9 ms (-8.5%), chunked/stock 234.4 ms (-5.5%),
#         pallas 248.1 ms; pallas+pallas_ln 213.3 ms (-14.0%).
#       * N=256 stock_ln: chunked/stock 311.9 ms wins vs pallas 321.4 ms (+3.0%)
#         and bchunk 378.5 ms (+21.4% blowup from bitcast_dynamic-update-slice_fusion).
#       * Route v6e val N<=256 (except N=192 with pallas_ln) to "stock".
#   - v5e-1:
#       * N=320 grad/val: all_h_1pass (1553.7/1159.4 ms) beats bchunk (2300.1/1734.8 ms).
TPU_V6E_VAL_SMALL_STOCK_MAX_LEN: int = 256


def recommended_tpu_attention_route(
    *,
    chip_kind: str | None = None,
    mxu_column_size: int | None = None,
    role: str = "grad",
    seq_len: int,
    heads: int | None = None,
    head_dim: int | None = None,
    ln_mode: str = "stock",
) -> str | None:
    """Return chip- and role-aware attention override, or ``None`` for default planner.

    Only fires for unqualified/default ``auto`` dispatch (never overrides explicit
    user/env backend selections).
    """
    _ = (heads, head_dim)
    if chip_kind is None and mxu_column_size is None:
        return None
    eff_role = str(role or "grad").strip().lower()
    s = int(seq_len)
    if eff_role in ("val", "eval", "predict", "inference"):
        if is_v6e_or_newer(chip_version=chip_kind, mxu_column_size=mxu_column_size):
            # At N=256 Pallas LN is excluded (s == 256), so stock/chunked always wins
            # even when the caller requested BC2_TPU_LN_IMPL=pallas.
            if s <= TPU_V6E_VAL_SMALL_STOCK_MAX_LEN and (
                s == 256 or str(ln_mode or "stock").lower() != "pallas"
            ):
                return "stock"
    return None
