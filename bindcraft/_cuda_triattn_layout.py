# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
# Governed by the Ariax Bio Source-Available License 1.0 (see LICENSE).

"""Layout-aligned TriangleAttention QKV/gate/output helpers for CUDA.

Extracts the layout variants from Wave 2 Lane W2-B so ``cuda_attention_forward``
can eliminate redundant QKV and output transpose passes around
``cuex.triangle_attention`` without altering Haiku parameter trees.

Controlled by ``BC2_CUDA_TRIATTN_LAYOUT`` (default ``"packed"``):
  - ``packed`` (default): packed flat-2D QKVG GEMM -> transpose Q/K/V ->
    cuEq -> transpose out -> gate -> flat-2D output GEMM.
  - ``head_major_out`` (optional VRAM-saver): packed flat-2D QKVG GEMM ->
    5D moveaxis to ``(4, ..., B, H, S, D)`` -> cuEq -> gate in
    ``(..., B, H, S, D)`` -> ``einsum("...bhsd,hdc->...bsc")``.

The previously experimental ``head_major_all`` and ``head_major_qkv_flat_out``
layouts (``einsum("...bsc,xhcd->x...bhsd")``) were removed after live SM120
profiling showed both a ``+2.0%`` slowdown and a silent ``N=640`` numerical
corruption.

All helpers preserve arbitrary leading dimensions ``*lead`` (e.g., ``[T, B, S, C]``)
and operate cleanly under ``jax.vmap`` — ``T`` is never flattened into ``B`` or ``R``.
"""
from __future__ import annotations

import os
import warnings
from typing import Callable

import jax
import jax.numpy as jnp

TRI_ATTN_LAYOUT_MODES: frozenset[str] = frozenset({"packed", "head_major_out"})
DEFAULT_TRI_ATTN_LAYOUT: str = "packed"


def active_tri_attn_layout() -> str:
    """Resolve ``BC2_CUDA_TRIATTN_LAYOUT`` (default ``'packed'``)."""
    raw = os.environ.get("BC2_CUDA_TRIATTN_LAYOUT", DEFAULT_TRI_ATTN_LAYOUT).strip().lower()
    if not raw:
        return DEFAULT_TRI_ATTN_LAYOUT
    if raw in TRI_ATTN_LAYOUT_MODES:
        return raw
    warnings.warn(
        f"Unknown BC2_CUDA_TRIATTN_LAYOUT={raw!r}; falling back to {DEFAULT_TRI_ATTN_LAYOUT!r}.",
        RuntimeWarning,
    )
    return DEFAULT_TRI_ATTN_LAYOUT


def _validate_qkvg_weights(q_w: jax.Array, k_w: jax.Array, v_w: jax.Array, g_w: jax.Array) -> tuple[int, int, int]:
    shape = tuple(int(d) for d in q_w.shape)
    if len(shape) != 3:
        raise ValueError(f"Expected 3D Q/K/V/G weights (C_in, H, D), got {shape}")
    for name, w in (("key_w", k_w), ("value_w", v_w), ("gating_w", g_w)):
        if tuple(int(d) for d in w.shape) != shape:
            raise ValueError(f"Expected {name} shape {shape} matching query_w, got {tuple(w.shape)}")
    return shape


def repack_qkvg_weights_packed(
    q_w: jax.Array,
    k_w: jax.Array,
    v_w: jax.Array,
    g_w: jax.Array,
) -> jax.Array:
    """Concatenate ``(C_in, H, D)`` Q/K/V/G weights into packed ``(C_in, 4*H*D)``."""
    c_in, num_head, d_head = _validate_qkvg_weights(q_w, k_w, v_w, g_w)
    return jnp.concatenate([q_w, k_w, v_w, g_w], axis=1).reshape((c_in, 4 * num_head * d_head))


def project_qkvg_packed(
    q_data: jax.Array,
    q_w: jax.Array,
    k_w: jax.Array,
    v_w: jax.Array,
    g_w: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Flat-2D packed QKVG GEMM returning ``(q, k, v, g)`` shaped ``(..., B, S, H, D)``."""
    if q_data.ndim < 3:
        raise ValueError(f"Expected q_data.ndim >= 3 (..., B, S, C), got {q_data.shape}")
    c_in, num_head, d_head = _validate_qkvg_weights(q_w, k_w, v_w, g_w)
    lead = q_data.shape[:-3]
    bsz, n_qo = int(q_data.shape[-3]), int(q_data.shape[-2])
    if int(q_data.shape[-1]) != c_in:
        raise ValueError(f"Expected q_data last dim {c_in}, got {q_data.shape[-1]}")
    w_all = repack_qkvg_weights_packed(q_w, k_w, v_w, g_w)
    qkvg = jnp.matmul(q_data.reshape((*lead, bsz * n_qo, c_in)), w_all).reshape(
        (*lead, bsz, n_qo, 4, num_head, d_head)
    )
    q_raw, k_raw, v_raw, g_raw = jnp.unstack(qkvg, axis=-3)
    return q_raw, k_raw, v_raw, g_raw


def project_qkvg_head_major(
    q_data: jax.Array,
    q_w: jax.Array,
    k_w: jax.Array,
    v_w: jax.Array,
    g_w: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Project Q/K/V/G via packed flat-2D GEMM into head-major ``(1, ..., B, H, S, D)`` slices.

    Uses ``jnp.split(..., 4, axis=0)`` so backward VJPs lower to concatenate
    with zero ``pad(`` ops. Preserves arbitrary leading batch axes ``*lead``
    (including ``[T, B, S, C]``) without flattening ``T`` into ``B`` or ``R``.
    """
    if q_data.ndim < 3:
        raise ValueError(f"Expected q_data.ndim >= 3 (..., B, S, C), got {q_data.shape}")
    c_in, num_head, d_head = _validate_qkvg_weights(q_w, k_w, v_w, g_w)
    lead = q_data.shape[:-3]
    bsz, n_qo = int(q_data.shape[-3]), int(q_data.shape[-2])
    if int(q_data.shape[-1]) != c_in:
        raise ValueError(f"Expected q_data last dim {c_in}, got {q_data.shape[-1]}")

    w_all = repack_qkvg_weights_packed(q_w, k_w, v_w, g_w)
    qkvg = jnp.matmul(q_data.reshape((*lead, bsz * n_qo, c_in)), w_all).reshape(
        (*lead, bsz, n_qo, 4, num_head, d_head)
    )
    # Move the QKVG axis (-3) to axis 0, then swap S (-3) and H (-2).
    qkvg_xbhsd = jnp.swapaxes(jnp.moveaxis(qkvg, -3, 0), -3, -2)

    q, k, v, g = jnp.split(qkvg_xbhsd, 4, axis=0)
    return q, k, v, g


def _broadcast_gating_bias_bhsd(gating_bias: jax.Array, target_ndim: int) -> jax.Array:
    """Broadcast ``(H, D)`` gating bias to ``(..., B, H, S, D)``."""
    lead_ones = (1,) * (target_ndim - 3)
    return gating_bias.reshape((*lead_ones, int(gating_bias.shape[0]), 1, int(gating_bias.shape[1])))


def gate_and_project_output_flat(
    weighted_bshd: jax.Array,
    gate_bshd: jax.Array,
    gating_bias: jax.Array,
    o_weights: jax.Array,
    o_bias: jax.Array,
) -> jax.Array:
    """Apply gating in ``(..., B, S, H, D)`` and flat-2D output projection -> ``(..., B, S, C_out)``."""
    lead = weighted_bshd.shape[:-4]
    bsz, n_qo = int(weighted_bshd.shape[-4]), int(weighted_bshd.shape[-3])
    num_head, vd, out_dim = int(o_weights.shape[0]), int(o_weights.shape[1]), int(o_weights.shape[2])
    gated = weighted_bshd * jax.nn.sigmoid(gate_bshd + gating_bias)
    return (
        jnp.matmul(
            gated.reshape((*lead, bsz * n_qo, num_head * vd)),
            o_weights.reshape((num_head * vd, out_dim)),
        )
        + o_bias
    ).reshape((*lead, bsz, n_qo, out_dim))


def gate_and_project_output_head_major(
    out_1bhsd: jax.Array,
    g_1bhsd: jax.Array,
    gating_bias: jax.Array,
    o_weights: jax.Array,
    o_bias: jax.Array,
) -> jax.Array:
    """Apply gating in ``(..., B, H, S, D)`` and project via ``einsum("...bhsd,hdc->...bsc")``."""
    out_bhsd = jnp.squeeze(out_1bhsd, axis=0)
    g_bhsd = jnp.squeeze(g_1bhsd, axis=0)
    gb = _broadcast_gating_bias_bhsd(gating_bias, g_bhsd.ndim)
    weighted_bhsd = out_bhsd * jax.nn.sigmoid(g_bhsd + gb)
    return jnp.einsum("...bhsd,hdc->...bsc", weighted_bhsd, o_weights) + o_bias


def cueq_triangle_attention_with_layout(
    q_data: jax.Array,
    q_w: jax.Array,
    k_w: jax.Array,
    v_w: jax.Array,
    g_w: jax.Array,
    gating_bias: jax.Array,
    o_w: jax.Array,
    o_b: jax.Array,
    attend_bhsd_fn: Callable[[jax.Array, jax.Array, jax.Array], jax.Array],
    *,
    layout: str | None = None,
) -> jax.Array:
    """Run QKVG projection, ``attend_bhsd_fn(q, k, v)``, gating, and output projection.

    Drop-in helper for ``_accel_cuda.cuda_attention_forward``'s ``use_cueq_tri=True`` branch.
    ``attend_bhsd_fn`` receives ``(q, k, v)`` of shape ``(1, ..., B, H, S, D)`` and returns
    ``out`` of the same shape.
    """
    mode = active_tri_attn_layout() if layout is None else str(layout).strip().lower()
    if mode not in TRI_ATTN_LAYOUT_MODES:
        warnings.warn(
            f"Unknown BC2_CUDA_TRIATTN_LAYOUT={mode!r}; falling back to {DEFAULT_TRI_ATTN_LAYOUT!r}.",
            RuntimeWarning,
        )
        mode = DEFAULT_TRI_ATTN_LAYOUT

    if mode == "packed":
        q_raw, k_raw, v_raw, g_raw = project_qkvg_packed(q_data, q_w, k_w, v_w, g_w)
        q = jnp.swapaxes(q_raw, -3, -2)[None, ...]
        k = jnp.swapaxes(k_raw, -3, -2)[None, ...]
        v = jnp.swapaxes(v_raw, -3, -2)[None, ...]
        out = attend_bhsd_fn(q, k, v)
        weighted_bshd = jnp.swapaxes(jnp.squeeze(out, axis=0), -3, -2)
        return gate_and_project_output_flat(weighted_bshd, g_raw, gating_bias, o_w, o_b)

    q, k, v, g = project_qkvg_head_major(q_data, q_w, k_w, v_w, g_w)
    out = attend_bhsd_fn(q, k, v)
    return gate_and_project_output_head_major(out, g, gating_bias, o_w, o_b)
