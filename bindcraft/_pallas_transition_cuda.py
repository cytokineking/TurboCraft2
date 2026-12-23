# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
# Governed by the Ariax Bio Source-Available License 1.0 (see LICENSE).

"""Mode-A fused Pallas Triton CUDA PairTransition (BF16 LN -> Linear -> ReLU -> Linear).

Stores only a 1-bit LSB-first ``uint32`` packed ReLU mask (16x smaller than BF16
hidden activations, 1-block lifetime inside ``hk.remat``) during differentiated
forward calls (``save_mask=True``), and writes zero mask or LayerNorm-stat bytes
during forward-only / validation / ``stop_gradient`` recycle calls (``save_mask=False``).

Backward uses a split VJP:
  - A fused Pallas Triton ``bwd_dx`` kernel computes only ``dx`` in SRAM,
    recomputing centered-variance FP32 LayerNorm stats from ``x`` in registers
    and unpacking the 1-bit ReLU mask on the fly (HBM traffic: ``3x + m1``
    instead of unfused ``5x + 5h``).
  - Parameter grads (``dscale, doffset, dw1, db1, dw2, db2``) are pure-JAX
    expressions using ``unpack_relu_mask_lsb``, so XLA 100% dead-code eliminates
    them when AF2 weights are frozen during design while preserving exact
    gradients under general ``jax.grad`` and ``jax.vmap``.

Numerical contract:
  - Single-pass **centered** variance in FP32 for LayerNorm.
  - Pre-activation rounds ``dot(x_norm_bf16, w1_bf16)`` to ``bfloat16`` **before**
    adding ``b1_bf16`` (mirroring stock BF16 ``flat_transition_forward``), and
    computes ``mask = h_pre_bf16 > 0`` and ReLU gating in ``bfloat16``; likewise
    ``dot(h_act_bf16, w2_bf16)`` is rounded to ``bfloat16`` before adding
    ``b2_bf16`` and ``dxn`` is rounded through ``bfloat16`` before LayerNorm
    backward.
"""
from __future__ import annotations

import concurrent.futures
import dataclasses
import functools
import math
import os
import warnings

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as pltriton

SUPPORTED_TRANSITION_CHANNELS: tuple[int, ...] = (64, 128)
VALID_BLOCK_M: tuple[int, ...] = (32, 64, 128)
VALID_BLOCK_H: tuple[int, ...] = (64, 128)
VALID_NUM_WARPS: tuple[int, ...] = (1, 2, 4, 8, 16)
VALID_NUM_STAGES: tuple[int, ...] = (1, 2, 3, 4)

DEFAULT_MIN_N: int = 128
MAX_NUM_STAGES_HIGH_BH: int = 2
MAX_I32_ELEMS: int = (1 << 31) - 1
_PT_SELFTEST_SCHEMA: str = "tc2_pt_v1"

_FALSE_VALUES = frozenset({"0", "false", "f", "no", "n", "off"})
_TRUE_VALUES = frozenset({"1", "true", "t", "yes", "y", "on"})

# Optional test hook to force interpret=True or interpret=False explicitly.
_PALLAS_INTERPRET_OVERRIDE: bool | None = None

# In-process selftest cache keyed by (device_key, triton_ver, block_m, block_h, num_warps, num_stages).
_PT_SELFTEST_CACHE: dict[tuple[object, ...], bool] = {}


@dataclasses.dataclass(frozen=True)
class TransitionKernelConfig:
    """Resolved Triton launch parameters for fused Mode-A PairTransition."""

    block_m: int
    block_h: int
    num_warps: int
    num_stages: int
    masked: bool


def _parse_int_env(name: str, valid: tuple[int, ...]) -> int | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        val = int(raw)
    except ValueError:
        return None
    return val if val in valid else None


def resolve_min_n() -> int:
    """Resolve ``BC2_CUDA_FUSED_TRANSITION_MIN_N`` (default 128)."""
    raw = os.environ.get("BC2_CUDA_FUSED_TRANSITION_MIN_N", "").strip()
    if not raw:
        return DEFAULT_MIN_N
    try:
        val = int(raw)
    except ValueError:
        return DEFAULT_MIN_N
    return max(1, val)


def _resolve_toggle() -> str:
    """Normalize ``BC2_CUDA_FUSED_TRANSITION`` into ``'0'``, ``'1'``, or ``'auto'`` (default ``'auto'``)."""
    raw = os.environ.get("BC2_CUDA_FUSED_TRANSITION", "auto").strip().lower()
    if not raw or raw == "auto":
        return "auto"
    if raw in _FALSE_VALUES:
        return "0"
    if raw in _TRUE_VALUES:
        return "1"
    return "0"


def resolve_interpret_mode(interpret: bool | None = None) -> bool:
    """Resolve whether ``pl.pallas_call`` should run in CPU interpret mode.

    Fails closed (returns True / interpret mode) unless an explicit override is
    passed or ``_accel_cuda.is_cuda_backend()`` positively identifies NVIDIA CUDA.
    """
    if interpret is not None:
        return bool(interpret)
    if _PALLAS_INTERPRET_OVERRIDE is not None:
        return bool(_PALLAS_INTERPRET_OVERRIDE)
    try:
        if jax.default_backend().lower() not in ("gpu", "cuda"):
            return True
        from bindcraft import _accel_cuda
        return not _accel_cuda.is_cuda_backend()
    except Exception:
        return True


def _is_power_of_2(val: int) -> bool:
    return val > 0 and (val & (val - 1)) == 0


def _supports_shape(m: int, c: int, h: int) -> bool:
    if m <= 0 or c not in SUPPORTED_TRANSITION_CHANNELS:
        return False
    if h < 32 or (h % 32) != 0 or not _is_power_of_2(h):
        return False
    if m * c > MAX_I32_ELEMS or m * (h // 32) > MAX_I32_ELEMS or c * h > MAX_I32_ELEMS:
        return False
    return True


def _cap_num_stages_for_smem(block_h: int, num_stages: int, *, warn_on_cap: bool = False) -> int:
    """Cap Triton pipeline stages to <= 2 when ``block_h >= 128`` to stay under SM120's 101 KB SMEM limit."""
    if block_h >= 128 and num_stages > MAX_NUM_STAGES_HIGH_BH:
        if warn_on_cap:
            warnings.warn(
                f"Capping PairTransition num_stages from {num_stages} to {MAX_NUM_STAGES_HIGH_BH} "
                f"for block_h={block_h} to stay within the 101 KB SM120 shared-memory limit.",
                RuntimeWarning,
            )
        return MAX_NUM_STAGES_HIGH_BH
    return num_stages


def resolve_transition_config(m: int, c: int, h: int) -> TransitionKernelConfig:
    """Select Triton tile/warp/stage parameters honoring ``BC2_CUDA_PT_*`` env knobs."""
    del c
    env_bm = _parse_int_env("BC2_CUDA_PT_BLOCK_M", VALID_BLOCK_M)
    if env_bm is not None:
        bm = env_bm
    elif m <= 16:
        # pltriton.dot requires M >= 16; small test shapes use BM=16 with row masking.
        bm = 16
    elif m <= 32:
        bm = 32
    elif m >= 128:
        bm = 128
    elif (m % 64) == 0:
        bm = 64
    elif (m % 32) == 0:
        bm = 32
    else:
        bm = 64

    env_bh = _parse_int_env("BC2_CUDA_PT_BLOCK_H", VALID_BLOCK_H)
    if env_bh is not None and env_bh <= h and (h % env_bh) == 0:
        bh = env_bh
    elif h >= 64 and (h % 64) == 0:
        bh = 64
    else:
        bh = 32

    env_warps = _parse_int_env("BC2_CUDA_PT_NUM_WARPS", VALID_NUM_WARPS)
    if env_warps is not None:
        num_warps = env_warps
    elif bm >= 128:
        num_warps = 8
    else:
        num_warps = 4

    env_stages = _parse_int_env("BC2_CUDA_PT_NUM_STAGES", VALID_NUM_STAGES)
    if env_stages is not None:
        num_stages = _cap_num_stages_for_smem(bh, env_stages, warn_on_cap=True)
    else:
        num_stages = MAX_NUM_STAGES_HIGH_BH if bh >= 128 else 3

    masked = (m % bm) != 0
    return TransitionKernelConfig(
        block_m=bm,
        block_h=bh,
        num_warps=num_warps,
        num_stages=num_stages,
        masked=masked,
    )


def pack_relu_mask_lsb(mask_bool: jax.Array) -> jax.Array:
    """Pack bool tensor ``[..., H]`` into LSB-first ``uint32`` ``[..., ceil(H/32)]``."""
    mask_b = jnp.asarray(mask_bool, dtype=jnp.bool_)
    h = int(mask_b.shape[-1])
    n_words = (h + 31) // 32
    pad = n_words * 32 - h
    if pad:
        mask_b = jnp.pad(mask_b, ((0, 0),) * (mask_b.ndim - 1) + ((0, pad),), constant_values=False)
    grouped = mask_b.reshape(mask_b.shape[:-1] + (n_words, 32)).astype(jnp.uint32)
    shifts = jnp.arange(32, dtype=jnp.uint32)
    # Disjoint single-bit values: uint32 sum is bit-exact with bitwise OR (including bit 31).
    return jnp.sum(grouped << shifts, axis=-1, dtype=jnp.uint32)


def unpack_relu_mask_lsb(relu_mask: jax.Array, hidden_dim: int) -> jax.Array:
    """Unpack LSB-first ``uint32`` bitmask ``[..., ceil(H/32)]`` to bool ``[..., H]``."""
    shifts = jnp.arange(32, dtype=jnp.uint32)
    bits = ((relu_mask[..., None] >> shifts) & jnp.uint32(1)).astype(jnp.bool_)
    return bits.reshape(relu_mask.shape[:-1] + (relu_mask.shape[-1] * 32,))[..., :hidden_dim]


def reference_pair_transition_bf16(
    x: jax.Array,
    scale: jax.Array,
    offset: jax.Array,
    w1: jax.Array,
    b1: jax.Array,
    w2: jax.Array,
    b2: jax.Array,
    *,
    eps: float = 1e-5,
) -> tuple[jax.Array, jax.Array]:
    """Pure-JAX BF16 PairTransition reference returning ``(y_bf16, relu_mask_u32)``.

    Matches the kernel's exact centered-variance FP32 LayerNorm and BF16-rounded
    ReLU zero-boundary mask contract.
    """
    orig_shape = x.shape
    c = int(orig_shape[-1])
    h = int(w1.shape[1])
    x2d = x.reshape((-1, c))
    xf = x2d.astype(jnp.float32)
    mean = jnp.mean(xf, axis=1, keepdims=True)
    diff = xf - mean
    var = jnp.mean(diff * diff, axis=1, keepdims=True)
    rstd = jax.lax.rsqrt(var + np.float32(eps))
    xn_bf16 = (
        diff * rstd * scale.astype(jnp.float32)[None, :] + offset.astype(jnp.float32)[None, :]
    ).astype(jnp.bfloat16)

    dot1_bf16 = jnp.matmul(
        xn_bf16, w1.astype(jnp.bfloat16), preferred_element_type=jnp.float32
    ).astype(jnp.bfloat16)
    h_pre_bf16 = dot1_bf16 + b1.astype(jnp.bfloat16)[None, :]
    mask_bool = h_pre_bf16 > jnp.bfloat16(0.0)
    h_act_bf16 = jnp.where(mask_bool, h_pre_bf16, jnp.bfloat16(0.0))

    dot2_bf16 = jnp.matmul(
        h_act_bf16, w2.astype(jnp.bfloat16), preferred_element_type=jnp.float32
    ).astype(jnp.bfloat16)
    y_bf16 = (dot2_bf16 + b2.astype(jnp.bfloat16)[None, :]).reshape(orig_shape)
    mask_u32 = pack_relu_mask_lsb(mask_bool).reshape(orig_shape[:-1] + (h // 32,))
    return y_bf16, mask_u32


def _pallas_transition_fwd_impl(
    x2d: jax.Array,
    scale_f32: jax.Array,
    offset_f32: jax.Array,
    w1_bf16: jax.Array,
    b1_bf16: jax.Array,
    w2_bf16: jax.Array,
    b2_bf16: jax.Array,
    *,
    eps: float,
    save_mask: bool,
    cfg: TransitionKernelConfig,
    interpret: bool,
):
    """Fused Pallas Triton forward kernel (LN -> Linear1 -> BF16 ReLU [-> 1-bit mask] -> Linear2)."""
    m, c = int(x2d.shape[0]), int(x2d.shape[1])
    h = int(w1_bf16.shape[1])
    bm, bh = cfg.block_m, cfg.block_h
    masked = cfg.masked
    n_words_total = h // 32
    n_words_tile = bh // 32
    n_h_steps = h // bh
    inv_c = np.float32(1.0 / c)
    eps32 = np.float32(eps)

    def kernel(*refs):
        x_ref, s_ref, o_ref, w1_ref, b1_ref, w2_ref, b2_ref, y_ref = refs[:8]
        mask_ref = refs[8] if save_mask else None

        if masked:
            pid = pl.program_id(0)
            row_start = pid * np.int32(bm)
            rows = row_start + jnp.arange(bm, dtype=jnp.int32)
            row_mask = rows < m
            mask2d = row_mask[:, None]
            xv = pltriton.load(
                x_ref.at[pl.ds(row_start, bm), pl.ds(np.int32(0), c)],
                mask=mask2d,
                other=0.0,
            ).astype(jnp.float32)
        else:
            row_start = None
            mask2d = None
            xv = pltriton.load(x_ref).astype(jnp.float32)

        # Single-pass centered variance in FP32 avoids cancellation on near-constant high-magnitude rows.
        mean = jnp.sum(xv, axis=1) * inv_c
        diff = xv - mean[:, None]
        var = jnp.sum(diff * diff, axis=1) * inv_c
        rstd = jax.lax.rsqrt(var + eps32)
        xn_bf16 = (
            diff * rstd[:, None] * pltriton.load(s_ref)[None, :]
            + pltriton.load(o_ref)[None, :]
        ).astype(jnp.bfloat16)

        acc_y = jnp.zeros((bm, c), dtype=jnp.float32)
        shifts = jnp.arange(32, dtype=jnp.uint32)[None, None, :] if save_mask else None

        def _body(k, cur_acc):
            h0 = k * np.int32(bh)
            w1_tile = pltriton.load(w1_ref.at[pl.ds(np.int32(0), c), pl.ds(h0, bh)])
            b1_tile = pltriton.load(b1_ref.at[pl.ds(h0, bh)]).astype(jnp.float32)
            # Round GEMM output to BF16 BEFORE adding b1 to mirror stock BF16 ReLU boundary.
            dot1_bf16 = pltriton.dot(xn_bf16, w1_tile).astype(jnp.bfloat16)
            h_pre_bf16 = (dot1_bf16.astype(jnp.float32) + b1_tile[None, :]).astype(jnp.bfloat16)
            m_bool = h_pre_bf16 > jnp.bfloat16(0.0)
            h_act_bf16 = jnp.where(m_bool, h_pre_bf16, jnp.bfloat16(0.0))

            if save_mask:
                m_u32 = m_bool.astype(jnp.uint32).reshape((bm, n_words_tile, 32))
                packed = jnp.sum(m_u32 << shifts, axis=2, dtype=jnp.uint32)
                w0 = k * np.int32(n_words_tile)
                if masked:
                    pltriton.store(
                        mask_ref.at[pl.ds(row_start, bm), pl.ds(w0, n_words_tile)],
                        packed,
                        mask=mask2d,
                    )
                else:
                    pltriton.store(mask_ref.at[pl.ds(np.int32(0), bm), pl.ds(w0, n_words_tile)], packed)

            w2_tile = pltriton.load(w2_ref.at[pl.ds(h0, bh), pl.ds(np.int32(0), c)])
            return cur_acc + pltriton.dot(h_act_bf16, w2_tile)

        acc_y = jax.lax.fori_loop(np.int32(0), np.int32(n_h_steps), _body, acc_y)
        acc_y_bf16 = acc_y.astype(jnp.bfloat16)
        b2_f32 = pltriton.load(b2_ref).astype(jnp.float32)[None, :]
        y_bf16 = (acc_y_bf16.astype(jnp.float32) + b2_f32).astype(jnp.bfloat16)

        if masked:
            pltriton.store(y_ref.at[pl.ds(row_start, bm), pl.ds(np.int32(0), c)], y_bf16, mask=mask2d)
        else:
            pltriton.store(y_ref, y_bf16)

    in_specs = [
        pl.BlockSpec((m, c), lambda i: (0, 0))
        if masked
        else pl.BlockSpec((bm, c), lambda i: (i, 0)),
        pl.BlockSpec((c,), lambda i: (0,)),
        pl.BlockSpec((c,), lambda i: (0,)),
        pl.BlockSpec((c, h), lambda i: (0, 0)),
        pl.BlockSpec((h,), lambda i: (0,)),
        pl.BlockSpec((h, c), lambda i: (0, 0)),
        pl.BlockSpec((c,), lambda i: (0,)),
    ]
    if save_mask:
        out_shape = (
            jax.ShapeDtypeStruct((m, c), jnp.bfloat16),
            jax.ShapeDtypeStruct((m, n_words_total), jnp.uint32),
        )
        out_specs = (
            (
                pl.BlockSpec((m, c), lambda i: (0, 0)),
                pl.BlockSpec((m, n_words_total), lambda i: (0, 0)),
            )
            if masked
            else (
                pl.BlockSpec((bm, c), lambda i: (i, 0)),
                pl.BlockSpec((bm, n_words_total), lambda i: (i, 0)),
            )
        )
        kname = f"tc2_pt_fwd_mask_c{c}_h{h}_bm{bm}_bh{bh}"
    else:
        out_shape = jax.ShapeDtypeStruct((m, c), jnp.bfloat16)
        out_specs = (
            pl.BlockSpec((m, c), lambda i: (0, 0))
            if masked
            else pl.BlockSpec((bm, c), lambda i: (i, 0))
        )
        kname = f"tc2_pt_fwd_c{c}_h{h}_bm{bm}_bh{bh}"

    return pl.pallas_call(
        kernel,
        out_shape=out_shape,
        grid=(pl.cdiv(m, bm),),
        in_specs=in_specs,
        out_specs=out_specs,
        compiler_params=pltriton.CompilerParams(
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
        ),
        interpret=interpret,
        name=kname,
    )(x2d, scale_f32, offset_f32, w1_bf16, b1_bf16, w2_bf16, b2_bf16)


def _pallas_transition_bwd_dx_impl(
    dy2d_bf16: jax.Array,
    x2d: jax.Array,
    scale_f32: jax.Array,
    w1_bf16: jax.Array,
    w2_bf16: jax.Array,
    relu_mask_u32: jax.Array,
    *,
    eps: float,
    cfg: TransitionKernelConfig,
    interpret: bool,
) -> jax.Array:
    """Fused Pallas Triton backward dx-only kernel reading only dy, x, 1-bit mask, and weights."""
    m, c = int(x2d.shape[0]), int(x2d.shape[1])
    h = int(w1_bf16.shape[1])
    bm, bh = cfg.block_m, cfg.block_h
    masked = cfg.masked
    n_words_total = h // 32
    n_words_tile = bh // 32
    n_h_steps = h // bh
    inv_c = np.float32(1.0 / c)
    eps32 = np.float32(eps)

    def kernel(dy_ref, x_ref, s_ref, w1_ref, w2_ref, mask_ref, dx_ref):
        if masked:
            pid = pl.program_id(0)
            row_start = pid * np.int32(bm)
            rows = row_start + jnp.arange(bm, dtype=jnp.int32)
            row_mask = rows < m
            mask2d = row_mask[:, None]
            dy_bf16 = pltriton.load(
                dy_ref.at[pl.ds(row_start, bm), pl.ds(np.int32(0), c)],
                mask=mask2d,
                other=0.0,
            )
            xv = pltriton.load(
                x_ref.at[pl.ds(row_start, bm), pl.ds(np.int32(0), c)],
                mask=mask2d,
                other=0.0,
            ).astype(jnp.float32)
        else:
            row_start = None
            mask2d = None
            dy_bf16 = pltriton.load(dy_ref)
            xv = pltriton.load(x_ref).astype(jnp.float32)

        shifts = jnp.arange(32, dtype=jnp.uint32)[None, None, :]
        acc_dxn = jnp.zeros((bm, c), dtype=jnp.float32)

        def _body(k, cur_acc):
            h0 = k * np.int32(bh)
            w2_tile = pltriton.load(w2_ref.at[pl.ds(h0, bh), pl.ds(np.int32(0), c)])
            dh_act_bf16 = pltriton.dot(dy_bf16, w2_tile, trans_b=True).astype(jnp.bfloat16)
            w0 = k * np.int32(n_words_tile)
            if masked:
                packed = pltriton.load(
                    mask_ref.at[pl.ds(row_start, bm), pl.ds(w0, n_words_tile)],
                    mask=mask2d,
                    other=np.uint32(0),
                )
            else:
                packed = pltriton.load(mask_ref.at[pl.ds(np.int32(0), bm), pl.ds(w0, n_words_tile)])
            m_bool = (((packed[:, :, None] >> shifts) & jnp.uint32(1)) != jnp.uint32(0)).reshape(
                (bm, bh)
            )
            dh_pre_bf16 = jnp.where(m_bool, dh_act_bf16, jnp.bfloat16(0.0))
            w1_tile = pltriton.load(w1_ref.at[pl.ds(np.int32(0), c), pl.ds(h0, bh)])
            return cur_acc + pltriton.dot(dh_pre_bf16, w1_tile, trans_b=True)

        dxn = jax.lax.fori_loop(np.int32(0), np.int32(n_h_steps), _body, acc_dxn).astype(jnp.bfloat16).astype(jnp.float32)

        # Recompute centered-variance LN stats in registers from x_tile already loaded in SRAM.
        mean = jnp.sum(xv, axis=1) * inv_c
        diff = xv - mean[:, None]
        var = jnp.sum(diff * diff, axis=1) * inv_c
        rstd = jax.lax.rsqrt(var + eps32)
        xhat = diff * rstd[:, None]
        dy_s = dxn * pltriton.load(s_ref)[None, :]
        c1 = jnp.sum(dy_s, axis=1) * inv_c
        c2 = jnp.sum(dy_s * xhat, axis=1) * inv_c
        dx_bf16 = (rstd[:, None] * (dy_s - c1[:, None] - xhat * c2[:, None])).astype(jnp.bfloat16)

        if masked:
            pltriton.store(dx_ref.at[pl.ds(row_start, bm), pl.ds(np.int32(0), c)], dx_bf16, mask=mask2d)
        else:
            pltriton.store(dx_ref, dx_bf16)

    in_specs = [
        pl.BlockSpec((m, c), lambda i: (0, 0))
        if masked
        else pl.BlockSpec((bm, c), lambda i: (i, 0)),
        pl.BlockSpec((m, c), lambda i: (0, 0))
        if masked
        else pl.BlockSpec((bm, c), lambda i: (i, 0)),
        pl.BlockSpec((c,), lambda i: (0,)),
        pl.BlockSpec((c, h), lambda i: (0, 0)),
        pl.BlockSpec((h, c), lambda i: (0, 0)),
        pl.BlockSpec((m, n_words_total), lambda i: (0, 0))
        if masked
        else pl.BlockSpec((bm, n_words_total), lambda i: (i, 0)),
    ]
    out_spec = (
        pl.BlockSpec((m, c), lambda i: (0, 0))
        if masked
        else pl.BlockSpec((bm, c), lambda i: (i, 0))
    )

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((m, c), jnp.bfloat16),
        grid=(pl.cdiv(m, bm),),
        in_specs=in_specs,
        out_specs=out_spec,
        compiler_params=pltriton.CompilerParams(
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
        ),
        interpret=interpret,
        name=f"tc2_pt_bwd_dx_c{c}_h{h}_bm{bm}_bh{bh}",
    )(dy2d_bf16, x2d, scale_f32, w1_bf16, w2_bf16, relu_mask_u32)


def _expand_batch_dim(arr: jax.Array, batched: bool, axis_size: int) -> jax.Array:
    if batched:
        return arr
    return jnp.broadcast_to(jnp.expand_dims(arr, 0), (axis_size,) + arr.shape)


@functools.lru_cache(maxsize=None)
def _get_pallas_transition_op(
    eps: float,
    s_dt: jnp.dtype,
    o_dt: jnp.dtype,
    w1_dt: jnp.dtype,
    b1_dt: jnp.dtype,
    w2_dt: jnp.dtype,
    b2_dt: jnp.dtype,
    block_m: int | None,
    block_h: int | None,
    num_warps: int | None,
    num_stages: int | None,
    interpret: bool,
):
    """Build and cache a rank-polymorphic ``custom_vjp`` + ``custom_vmap`` fused Transition op."""

    def _cfg_for(x_arr: jax.Array, w1_arr: jax.Array) -> TransitionKernelConfig:
        c = int(x_arr.shape[-1])
        h = int(w1_arr.shape[1])
        m = math.prod(int(d) for d in x_arr.shape[:-1])
        base = resolve_transition_config(m, c, h)
        bm = block_m if block_m is not None else base.block_m
        bh = block_h if (block_h is not None and block_h <= h and (h % block_h) == 0) else base.block_h
        nw = num_warps if num_warps is not None else base.num_warps
        raw_ns = num_stages if num_stages is not None else base.num_stages
        ns = _cap_num_stages_for_smem(bh, raw_ns, warn_on_cap=(num_stages is not None))
        return TransitionKernelConfig(
            block_m=bm,
            block_h=bh,
            num_warps=nw,
            num_stages=ns,
            masked=(m % bm) != 0,
        )

    def _call_fwd(x, sf, of, w1_b, b1_b, w2_b, b2_b, *, save_mask: bool):
        orig_shape = x.shape
        c = int(orig_shape[-1])
        h = int(w1_b.shape[1])
        x2d = x.reshape((-1, c))
        cfg = _cfg_for(x, w1_b)
        if save_mask:
            y2d, mask2d = _pallas_transition_fwd_impl(
                x2d, sf, of, w1_b, b1_b, w2_b, b2_b,
                eps=eps, save_mask=True, cfg=cfg, interpret=interpret,
            )
            return y2d.reshape(orig_shape), mask2d.reshape(orig_shape[:-1] + (h // 32,))
        y2d = _pallas_transition_fwd_impl(
            x2d, sf, of, w1_b, b1_b, w2_b, b2_b,
            eps=eps, save_mask=False, cfg=cfg, interpret=interpret,
        )
        return y2d.reshape(orig_shape)

    def _call_bwd_dx(dy_b, x, sf, w1_b, w2_b, relu_mask):
        orig_shape = x.shape
        c = int(orig_shape[-1])
        h = int(w1_b.shape[1])
        cfg = _cfg_for(x, w1_b)
        dx2d = _pallas_transition_bwd_dx_impl(
            dy_b.reshape((-1, c)),
            x.reshape((-1, c)),
            sf,
            w1_b,
            w2_b,
            relu_mask.reshape((-1, h // 32)),
            eps=eps,
            cfg=cfg,
            interpret=interpret,
        )
        return dx2d.reshape(orig_shape)

    @jax.custom_batching.custom_vmap
    def _fwd_prim_nomask(x, sf, of, w1_b, b1_b, w2_b, b2_b):
        return _call_fwd(x, sf, of, w1_b, b1_b, w2_b, b2_b, save_mask=False)

    @_fwd_prim_nomask.def_vmap
    def _fwd_prim_nomask_vmap(axis_size, in_batched, x, sf, of, w1_b, b1_b, w2_b, b2_b):
        x_b = in_batched[0]
        if not any(in_batched[1:]):
            xe = _expand_batch_dim(x, x_b, axis_size)
            return _call_fwd(xe, sf, of, w1_b, b1_b, w2_b, b2_b, save_mask=False), True
        out = jax.vmap(
            lambda xx, s, o, a, b, c, d: _call_fwd(xx, s, o, a, b, c, d, save_mask=False),
            in_axes=tuple(0 if b else None for b in in_batched),
        )(x, sf, of, w1_b, b1_b, w2_b, b2_b)
        return out, True

    @jax.custom_batching.custom_vmap
    def _fwd_prim_mask(x, sf, of, w1_b, b1_b, w2_b, b2_b):
        return _call_fwd(x, sf, of, w1_b, b1_b, w2_b, b2_b, save_mask=True)

    @_fwd_prim_mask.def_vmap
    def _fwd_prim_mask_vmap(axis_size, in_batched, x, sf, of, w1_b, b1_b, w2_b, b2_b):
        x_b = in_batched[0]
        if not any(in_batched[1:]):
            xe = _expand_batch_dim(x, x_b, axis_size)
            return _call_fwd(xe, sf, of, w1_b, b1_b, w2_b, b2_b, save_mask=True), (True, True)
        out = jax.vmap(
            lambda xx, s, o, a, b, c, d: _call_fwd(xx, s, o, a, b, c, d, save_mask=True),
            in_axes=tuple(0 if b else None for b in in_batched),
        )(x, sf, of, w1_b, b1_b, w2_b, b2_b)
        return out, (True, True)

    @jax.custom_batching.custom_vmap
    def _bwd_dx_prim(dy_b, x, sf, w1_b, w2_b, relu_mask):
        return _call_bwd_dx(dy_b, x, sf, w1_b, w2_b, relu_mask)

    @_bwd_dx_prim.def_vmap
    def _bwd_dx_prim_vmap(axis_size, in_batched, dy_b, x, sf, w1_b, w2_b, relu_mask):
        dy_bat, x_bat, s_bat, w1_bat, w2_bat, m_bat = in_batched
        if not any((s_bat, w1_bat, w2_bat)):
            dx = _call_bwd_dx(
                _expand_batch_dim(dy_b, dy_bat, axis_size),
                _expand_batch_dim(x, x_bat, axis_size),
                sf,
                w1_b,
                w2_b,
                _expand_batch_dim(relu_mask, m_bat, axis_size),
            )
            return dx, True
        out = jax.vmap(
            _call_bwd_dx,
            in_axes=tuple(0 if b else None for b in in_batched),
        )(dy_b, x, sf, w1_b, w2_b, relu_mask)
        return out, True

    @jax.custom_vjp
    def _op(x, scale, offset, w1, b1, w2, b2):
        return _fwd_prim_nomask(
            x,
            scale.astype(jnp.float32),
            offset.astype(jnp.float32),
            w1.astype(jnp.bfloat16),
            b1.astype(jnp.bfloat16),
            w2.astype(jnp.bfloat16),
            b2.astype(jnp.bfloat16),
        )

    def _fwd(x, scale, offset, w1, b1, w2, b2):
        sf = scale.astype(jnp.float32)
        of = offset.astype(jnp.float32)
        w1_b = w1.astype(jnp.bfloat16)
        b1_b = b1.astype(jnp.bfloat16)
        w2_b = w2.astype(jnp.bfloat16)
        b2_b = b2.astype(jnp.bfloat16)
        y, relu_mask = _fwd_prim_mask(x, sf, of, w1_b, b1_b, w2_b, b2_b)
        return y, (x, sf, of, w1_b, b1_b, w2_b, relu_mask)

    def _bwd(res, dy):
        x, sf, of, w1_b, b1_b, w2_b, relu_mask = res
        dy_b = dy.astype(jnp.bfloat16)
        dx = _bwd_dx_prim(dy_b, x, sf, w1_b, w2_b, relu_mask)

        # Pure-JAX param grads on logical unbatched shapes: 100% DCE-eliminated when AF2
        # weights are frozen (argnums=0), while exact for general jax.grad and jax.vmap.
        c = int(x.shape[-1])
        h = int(w1_b.shape[1])
        x2d_f = x.reshape((-1, c)).astype(jnp.float32)
        dy2d_f = dy_b.reshape((-1, c)).astype(jnp.float32)
        mean = jnp.mean(x2d_f, axis=1, keepdims=True)
        diff = x2d_f - mean
        var = jnp.mean(diff * diff, axis=1, keepdims=True)
        rstd = jax.lax.rsqrt(var + np.float32(eps))
        xhat = diff * rstd
        xn_bf16 = (xhat * sf[None, :] + of[None, :]).astype(jnp.bfloat16)
        xn_f = xn_bf16.astype(jnp.float32)

        w1_f = w1_b.astype(jnp.float32)
        w2_f = w2_b.astype(jnp.float32)
        active = unpack_relu_mask_lsb(relu_mask, h).reshape((-1, h))

        h_pre_bf16 = jnp.matmul(xn_f, w1_f).astype(jnp.bfloat16) + b1_b[None, :]
        h_act_f = jnp.where(active, h_pre_bf16.astype(jnp.float32), np.float32(0.0))
        dw2 = jnp.matmul(h_act_f.T, dy2d_f).astype(w2_dt)
        db2 = jnp.sum(dy2d_f, axis=0, dtype=jnp.float32).astype(b2_dt)

        dh_act_bf16 = jnp.matmul(dy2d_f, w2_f.T).astype(jnp.bfloat16)
        dh_pre_f = jnp.where(active, dh_act_bf16.astype(jnp.float32), np.float32(0.0))
        dw1 = jnp.matmul(xn_f.T, dh_pre_f).astype(w1_dt)
        db1 = jnp.sum(dh_pre_f, axis=0, dtype=jnp.float32).astype(b1_dt)

        dxn_f = jnp.matmul(dh_pre_f, w1_f.T).astype(jnp.bfloat16).astype(jnp.float32)
        dscale = jnp.sum(dxn_f * xhat, axis=0, dtype=jnp.float32).astype(s_dt)
        doffset = jnp.sum(dxn_f, axis=0, dtype=jnp.float32).astype(o_dt)
        return dx, dscale, doffset, dw1, db1, dw2, db2

    _op.defvjp(_fwd, _bwd, optimize_remat=True)
    return _op


def pallas_transition_bf16(
    x: jax.Array,
    scale: jax.Array,
    offset: jax.Array,
    w1: jax.Array,
    b1: jax.Array,
    w2: jax.Array,
    b2: jax.Array,
    *,
    eps: float = 1e-5,
    block_m: int | None = None,
    block_h: int | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
    interpret: bool | None = None,
) -> jax.Array:
    """Apply Mode-A fused Pallas Triton BF16 PairTransition with 1-bit ReLU mask VJP."""
    x = jnp.asarray(x)
    if x.dtype != jnp.bfloat16 or x.ndim < 2:
        raise ValueError(f"Expected BF16 input with ndim >= 2, got shape={x.shape}, dtype={x.dtype}")
    c = int(x.shape[-1])
    h = int(w1.shape[1])
    m = math.prod(int(d) for d in x.shape[:-1])
    if not _supports_shape(m, c, h):
        raise ValueError(f"Unsupported PairTransition shape m={m}, c={c}, h={h}")
    if w1.shape != (c, h) or b1.shape != (h,) or w2.shape != (h, c) or b2.shape != (c,):
        raise ValueError(
            f"Incompatible weights: w1={w1.shape}, b1={b1.shape}, w2={w2.shape}, b2={b2.shape} for c={c}, h={h}"
        )
    if scale.shape != (c,) or offset.shape != (c,):
        raise ValueError(f"Incompatible LN params: scale={scale.shape}, offset={offset.shape} for c={c}")

    use_interpret = resolve_interpret_mode(interpret)
    op = _get_pallas_transition_op(
        float(eps),
        jnp.dtype(scale.dtype),
        jnp.dtype(offset.dtype),
        jnp.dtype(w1.dtype),
        jnp.dtype(b1.dtype),
        jnp.dtype(w2.dtype),
        jnp.dtype(b2.dtype),
        block_m,
        block_h,
        num_warps,
        num_stages,
        use_interpret,
    )
    return op(x, scale, offset, w1, b1, w2, b2)


def _run_cuda_fused_transition_selftest(cfg: TransitionKernelConfig) -> tuple[bool, str]:
    """Run CUDA fwd + bwd(x & params) + BF16 boundary + vmap isolation selftest."""
    from bindcraft import _accel_cuda

    rng = np.random.default_rng(17)
    m, c, h = 128, 128, 512
    x_np = (rng.standard_normal((m, c)) * 0.5).astype(np.float32)
    s_np = (1.0 + rng.standard_normal((c,)) * 0.1).astype(np.float32)
    o_np = (rng.standard_normal((c,)) * 0.05).astype(np.float32)
    w1_np = (rng.standard_normal((c, h)) * (1.0 / math.sqrt(c))).astype(np.float32)
    b1_np = (rng.standard_normal((h,)) * 0.02).astype(np.float32)
    # Force exact BF16 zero / sign / min-normal boundary entries.
    b1_np[0] = np.float32(2.0 ** -126)
    b1_np[1] = np.float32(-(2.0 ** -126))
    b1_np[2] = np.float32(-0.0)
    b1_np[3] = np.float32(0.0)
    w2_np = (rng.standard_normal((h, c)) * (1.0 / math.sqrt(h))).astype(np.float32)
    b2_np = (rng.standard_normal((c,)) * 0.02).astype(np.float32)
    cot_np = rng.standard_normal((m, c)).astype(np.float32)

    x = jnp.asarray(x_np, dtype=jnp.bfloat16)
    s = jnp.asarray(s_np, dtype=jnp.float32)
    o = jnp.asarray(o_np, dtype=jnp.float32)
    w1 = jnp.asarray(w1_np, dtype=jnp.bfloat16)
    b1 = jnp.asarray(b1_np, dtype=jnp.bfloat16)
    w2 = jnp.asarray(w2_np, dtype=jnp.bfloat16)
    b2 = jnp.asarray(b2_np, dtype=jnp.bfloat16)
    cot = jnp.asarray(cot_np, dtype=jnp.float32)

    # 1. Forward-only (save_mask=False) parity.
    y_got = jax.jit(
        lambda a, sc, of, _w1, _b1, _w2, _b2: pallas_transition_bf16(
            a, sc, of, _w1, _b1, _w2, _b2,
            block_m=cfg.block_m, block_h=cfg.block_h,
            num_warps=cfg.num_warps, num_stages=cfg.num_stages,
            interpret=False,
        )
    )(x, s, o, w1, b1, w2, b2)
    y_ref, _ = jax.jit(reference_pair_transition_bf16)(x, s, o, w1, b1, w2, b2)
    if not bool(jnp.all(jnp.isfinite(y_got))):
        return False, "fwd produced non-finite output"
    y_cos = _accel_cuda._cos_sim(np.asarray(y_got, np.float32), np.asarray(y_ref, np.float32))
    if y_cos < 0.999:
        return False, f"fwd cos_sim too low: {y_cos:.6f}"

    # 2. Differentiable fwd (save_mask=True) + bwd dx + param grads.
    def _loss_got(a, sc, of, _w1, _b1, _w2, _b2):
        y = pallas_transition_bf16(
            a, sc, of, _w1, _b1, _w2, _b2,
            block_m=cfg.block_m, block_h=cfg.block_h,
            num_warps=cfg.num_warps, num_stages=cfg.num_stages,
            interpret=False,
        )
        return jnp.sum(y.astype(jnp.float32) * cot)

    def _loss_ref(a, sc, of, _w1, _b1, _w2, _b2):
        y, _ = reference_pair_transition_bf16(a, sc, of, _w1, _b1, _w2, _b2)
        return jnp.sum(y.astype(jnp.float32) * cot)

    args = (x, s, o, w1, b1, w2, b2)
    val_g, grads_g = jax.jit(jax.value_and_grad(_loss_got, argnums=tuple(range(7))))(*args)
    val_r, grads_r = jax.jit(jax.value_and_grad(_loss_ref, argnums=tuple(range(7))))(*args)
    if not np.isfinite(float(val_g)):
        return False, f"loss non-finite: {val_g}"
    names = ("dx", "dscale", "doffset", "dw1", "db1", "dw2", "db2")
    for name, gg, gr in zip(names, grads_g, grads_r):
        gg_np = np.asarray(gg, dtype=np.float32)
        gr_np = np.asarray(gr, dtype=np.float32)
        if not np.all(np.isfinite(gg_np)):
            return False, f"{name} non-finite"
        thresh = 0.999 if name == "dx" else 0.995
        c_sim = _accel_cuda._cos_sim(gg_np, gr_np)
        if c_sim < thresh:
            return False, f"{name} cos_sim too low: {c_sim:.6f} < {thresh}"

    # 3. vmap 2-lane isolation check.
    xv = jnp.stack([x, x * jnp.bfloat16(-1.5) + jnp.bfloat16(0.25)], axis=0)
    yv_got = jax.jit(
        jax.vmap(
            lambda a: pallas_transition_bf16(
                a, s, o, w1, b1, w2, b2,
                block_m=cfg.block_m, block_h=cfg.block_h,
                num_warps=cfg.num_warps, num_stages=cfg.num_stages,
                interpret=False,
            )
        )
    )(xv)
    diff_lane0 = float(jnp.max(jnp.abs(yv_got[0].astype(jnp.float32) - y_got.astype(jnp.float32))))
    if diff_lane0 > 1e-2:
        return False, f"vmap lane-0 leak: max_abs={diff_lane0:.4e}"
    return True, ""


def _run_outside_trace(fn):
    """Run ``fn`` at top-level JAX trace_ctx without ``ensure_compile_time_eval``."""
    try:
        from jax._src import core as jax_core
        if jax_core.trace_ctx.is_top_level():
            return fn()
    except Exception:
        pass
    from bindcraft import _accel_cuda

    default_dev = getattr(jax.config, "jax_default_device", None)
    target_dev = default_dev if default_dev is not None else _accel_cuda._target_cuda_device()

    def _invoke():
        if target_dev is not None:
            with jax.default_device(target_dev):
                return fn()
        return fn()

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(_invoke).result()


def cuda_fused_transition_selftest_ok() -> bool:
    """Return True if Pallas Triton CUDA PairTransition passes cached runtime selftest."""
    from bindcraft import _accel_cuda

    if _accel_cuda._env_disabled("BC2_FAST_KERNELS") or not _accel_cuda.is_cuda_backend():
        return False
    _accel_cuda._ensure_writable_triton_cache_dir()
    cfg = resolve_transition_config(128, 128, 512)
    dev_key = _accel_cuda._active_cuda_device_key()
    triton_ver = _accel_cuda._pkg_version("triton") or "jax_bundled"
    cache_key = (dev_key, triton_ver, cfg.block_m, cfg.block_h, cfg.num_warps, cfg.num_stages)
    if cache_key in _PT_SELFTEST_CACHE:
        return _PT_SELFTEST_CACHE[cache_key]
    try:
        _accel_cuda._preload_nvidia_pip_libs()
        fp = _accel_cuda._selftest_fingerprint(
            "pallas_pair_transition",
            False,
            extra={
                "pt_schema": _PT_SELFTEST_SCHEMA,
                "triton": triton_ver,
                "block_m": cfg.block_m,
                "block_h": cfg.block_h,
                "num_warps": cfg.num_warps,
                "num_stages": cfg.num_stages,
            },
        )
        if _accel_cuda._read_cached_selftest(fp) is True:
            _PT_SELFTEST_CACHE[cache_key] = True
            return True
        ok, diag = _run_outside_trace(lambda: _run_cuda_fused_transition_selftest(cfg))
        if ok:
            _accel_cuda._write_cached_selftest(fp, True)
            _PT_SELFTEST_CACHE[cache_key] = True
            return True
        warnings.warn(
            f"Pallas Triton CUDA PairTransition self-test failed ({diag}); falling back.",
            RuntimeWarning,
        )
    except Exception as exc:
        warnings.warn(
            f"Pallas Triton CUDA PairTransition unavailable ({exc!r}); falling back.",
            RuntimeWarning,
        )
    _PT_SELFTEST_CACHE[cache_key] = False
    return False


def active_cuda_fused_transition_mode(
    fast_kernels: bool = True,
    *,
    allow_interpret: bool = False,
) -> str:
    """Resolve effective CUDA fused PairTransition mode ('pallas_mode_a' or 'stock')."""
    from bindcraft import _accel_cuda

    if (
        not fast_kernels
        or _accel_cuda._env_disabled("BC2_FAST_KERNELS")
        or not (_accel_cuda.is_cuda_backend() or allow_interpret)
    ):
        return "stock"
    toggle = _resolve_toggle()
    if toggle == "0":
        return "stock"
    return "pallas_mode_a"


def cuda_fused_transition_forward(
    trans_module,
    act: jax.Array,
    mask: jax.Array,
    *,
    interpret: bool | None = None,
    require_selftest: bool | None = None,
):
    """Drop-in Haiku-compatible Mode-A fused CUDA PairTransition inside exact AF2 scopes.

    Returns ``None`` whenever disabled, ineligible, or failing selftest so callers
    can fall back cleanly to ``flat_transition_forward`` / stock ``Transition``.
    """
    del mask
    if active_cuda_fused_transition_mode(fast_kernels=True, allow_interpret=(interpret is True)) != "pallas_mode_a":
        return None
    gc = getattr(trans_module, "global_config", None)
    if gc is None or gc.get("subbatch_size") is not None:
        return None
    if not hasattr(act, "dtype") or act.dtype != jnp.bfloat16 or act.ndim != 3:
        return None

    b_dim, n_dim, c_dim = int(act.shape[0]), int(act.shape[1]), int(act.shape[2])
    if b_dim != n_dim:
        return None
    h_dim = int(c_dim * trans_module.config.num_intermediate_factor)
    m_dim = b_dim * n_dim
    if not _supports_shape(m_dim, c_dim, h_dim):
        return None

    toggle = _resolve_toggle()
    min_n = resolve_min_n()
    min_n_explicit = bool(os.environ.get("BC2_CUDA_FUSED_TRANSITION_MIN_N", "").strip())
    if (toggle == "auto" or min_n_explicit) and n_dim < min_n:
        return None

    use_interpret = resolve_interpret_mode(interpret)
    do_selftest = (toggle == "auto" and not use_interpret) if require_selftest is None else bool(require_selftest)
    if do_selftest and not cuda_fused_transition_selftest_ok():
        return None

    import haiku as hk
    from bindcraft.af.alphafold.model import common_modules, utils

    with hk.experimental.name_scope("input_layer_norm"):
        scale = hk.get_parameter("scale", (c_dim,), jnp.float32, init=hk.initializers.Constant(1.0))
        offset = hk.get_parameter("offset", (c_dim,), jnp.float32, init=hk.initializers.Constant(0.0))
    with hk.experimental.name_scope("transition1"):
        w1 = hk.get_parameter(
            "weights", (c_dim, h_dim), act.dtype, common_modules.get_initializer_scale("relu", (c_dim,))
        )
        b1 = hk.get_parameter("bias", (h_dim,), act.dtype, hk.initializers.Constant(0.0))
    with hk.experimental.name_scope("transition2"):
        w2 = hk.get_parameter(
            "weights",
            (h_dim, c_dim),
            act.dtype,
            common_modules.get_initializer_scale(utils.final_init(gc), (h_dim,)),
        )
        b2 = hk.get_parameter("bias", (c_dim,), act.dtype, hk.initializers.Constant(0.0))

    return pallas_transition_bf16(
        act, scale, offset, w1, b1, w2, b2,
        eps=1e-5,
        interpret=use_interpret,
    )
