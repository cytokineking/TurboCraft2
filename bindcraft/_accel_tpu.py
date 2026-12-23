# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
# Governed by the Ariax Bio Source-Available License 1.0 (see LICENSE).

"""Accelerated Google Cloud TPU kernels and runtime setup for TurboCraft2."""
from __future__ import annotations

import contextlib
import contextvars
import os
from collections.abc import Mapping
from typing import NamedTuple

import jax
import jax.numpy as jnp

from bindcraft import _pallas_tpu
from bindcraft._tpu_tuning import (
    recommended_tpu_attention_route,
    recommended_tpu_unchunked_max_len,  # noqa: F401 - re-exported for bindcraft/af2.py
)

_FALSE_VALUES = frozenset({"0", "false", "f", "no", "n", "off"})
_TPU_INFO_CACHE: dict[str, object] = {}


class TpuRuntimePolicy(NamedTuple):
    """Immutable, hashable snapshot of resolved TPU kernel & dispatch controls."""

    tri_attn_impl: str
    tri_attn_block_size: int | None
    tri_attn_bchunk_block_b: int | None
    tri_attn_small_threshold: int | None
    ln_impl: str
    ln_fast_variance: str
    role: str
    chip_version: str
    fast_kernels: bool = True
    flash_attn_enabled: bool = True
    attention_backend: str = "auto"
    role_policy_enabled: bool = True


_TPU_POLICY_CTX: contextvars.ContextVar[TpuRuntimePolicy | None] = contextvars.ContextVar(
    "tc2_tpu_runtime_policy", default=None
)


def active_tpu_runtime_policy() -> TpuRuntimePolicy | None:
    """Return the currently bound immutable ``TpuRuntimePolicy``, if any."""
    return _TPU_POLICY_CTX.get()


@contextlib.contextmanager
def tpu_runtime_policy_context(policy: TpuRuntimePolicy | tuple | None):
    """Bind a frozen ``TpuRuntimePolicy`` so tracing ignores mutable ``os.environ``."""
    token = _TPU_POLICY_CTX.set(policy)  # type: ignore[arg-type]
    try:
        yield
    finally:
        _TPU_POLICY_CTX.reset(token)


def _get_env(env: Mapping[str, str] | None, name: str, default: str = "") -> str:
    src = os.environ if env is None else env
    val = src.get(name)
    return default if val is None else str(val)


def _env_disabled(name: str, env: Mapping[str, str] | None = None) -> bool:
    return _get_env(env, name, "1").strip().lower() in _FALSE_VALUES


def _env_enabled(name: str, default: str = "0", env: Mapping[str, str] | None = None) -> bool:
    return _get_env(env, name, default).strip().lower() not in _FALSE_VALUES


def _parse_opt_int(env: Mapping[str, str] | None, name: str, *, min_val: int = 0) -> int | None:
    raw = _get_env(env, name, "").strip()
    if not raw:
        return None
    try:
        val = int(raw)
        return val if val >= min_val else None
    except ValueError:
        return None


def _normalize_ln_fast_variance(raw: str) -> str:
    val = str(raw or "match").strip().lower()
    if val in ("1", "true", "yes", "on", "fast"):
        return "fast"
    if val in ("0", "false", "no", "off", "centered"):
        return "centered"
    return "match"


def _normalize_role(role: str | None) -> str:
    r = str(role or "grad").strip().lower()
    return "val" if r in ("val", "eval", "predict", "inference") else "grad"


def _resolve_chip_kind() -> str:
    if not is_tpu_backend():
        return "non_tpu"
    return _pallas_tpu._device_identity()


def resolve_tpu_runtime_policy(
    fast_kernels: bool = True,
    attention_backend: str = "auto",
    *,
    role: str = "grad",
    env: Mapping[str, str] | None = None,
) -> TpuRuntimePolicy:
    """Resolve an immutable, hashable TPU runtime policy capturing all kernel controls."""
    fk = bool(fast_kernels) and not _env_disabled("BC2_FAST_KERNELS", env)
    flash_on = fk and not _env_disabled("BC2_TPU_FLASH_ATTN", env)
    tri_attn_impl = _get_env(env, "BC2_TPU_TRI_ATTN_IMPL", "auto").strip().lower() or "auto"
    raw_bs = _parse_opt_int(env, "BC2_TPU_TRI_ATTN_BLOCK_SIZE", min_val=1)
    tri_attn_block_size = raw_bs if raw_bs in (128, 256) else None
    tri_attn_bchunk_block_b = _parse_opt_int(env, "BC2_TPU_TRI_ATTN_BCHUNK_BLOCK_B", min_val=1)
    tri_attn_small_threshold = _parse_opt_int(env, "BC2_TPU_TRI_ATTN_SMALL_THRESHOLD", min_val=0)
    ln_raw = _get_env(env, "BC2_TPU_LN_IMPL", "pallas").strip().lower() or "pallas"
    # Default-on ("pallas" / "auto") when fast_kernels=True; opt out with "stock"/"0"/"off"/"false".
    ln_impl = "pallas" if (fk and ln_raw in ("pallas", "auto", "1", "true", "on")) else "stock"
    ln_fast_var = _normalize_ln_fast_variance(_get_env(env, "BC2_TPU_LN_FAST_VARIANCE", "centered"))
    role_policy_enabled = _env_enabled("BC2_TPU_ROLE_POLICY", default="1", env=env)
    return TpuRuntimePolicy(
        tri_attn_impl=tri_attn_impl,
        tri_attn_block_size=tri_attn_block_size,
        tri_attn_bchunk_block_b=tri_attn_bchunk_block_b,
        tri_attn_small_threshold=tri_attn_small_threshold,
        ln_impl=ln_impl,
        ln_fast_variance=ln_fast_var,
        role=_normalize_role(role),
        chip_version=_resolve_chip_kind(),
        fast_kernels=fk,
        flash_attn_enabled=flash_on,
        attention_backend=str(attention_backend or "auto").strip().lower() or "auto",
        role_policy_enabled=role_policy_enabled,
    )


def is_tpu_backend() -> bool:
    """Return True when JAX's active default backend is TPU."""
    return _pallas_tpu._is_tpu()


def tpu_info():
    """Return cached jax.experimental.pallas.tpu.TpuInfo or None."""
    if not is_tpu_backend():
        return None
    if "info" not in _TPU_INFO_CACHE:
        try:
            from jax.experimental.pallas import tpu as pltpu
            _TPU_INFO_CACHE["info"] = pltpu.get_tpu_info()
        except Exception:
            _TPU_INFO_CACHE["info"] = None
    return _TPU_INFO_CACHE["info"]


def tpu_device_info() -> dict:
    """Return structured metadata for the active Cloud TPU device and runtime."""
    info = {
        "is_tpu": is_tpu_backend(),
        "device_kind": None,
        "chip_version": None,
        "generation": None,
        "mxu_column_size": None,
        "vmem_mib": None,
        "hbm_gib": None,
        "jax_version": _pallas_tpu._pkg_version("jax", default=None),
        "jaxlib_version": _pallas_tpu._pkg_version("jaxlib", default=None),
        "libtpu_version": _pallas_tpu._pkg_version("libtpu", default=None),
        "accelerator_type_env": os.environ.get("TPU_ACCELERATOR_TYPE") or None,
        "libtpu_init_args": os.environ.get("LIBTPU_INIT_ARGS", "").strip() or None,
    }
    if not info["is_tpu"]:
        return info
    try:
        info["device_kind"] = getattr(jax.devices()[0], "device_kind", None)
    except Exception:
        pass
    ti = tpu_info()
    if ti is not None:
        cv = getattr(ti, "chip_version", None)
        info["chip_version"] = getattr(cv, "value", str(cv)) if cv is not None else None
        info["generation"] = getattr(ti, "generation", None)
        info["mxu_column_size"] = getattr(ti, "mxu_column_size", None)
        vmem_b = getattr(ti, "vmem_capacity_bytes", None)
        if vmem_b:
            info["vmem_mib"] = round(float(vmem_b) / (1024.0 ** 2), 1)
        hbm_b = getattr(ti, "hbm_capacity_bytes", None)
        if hbm_b:
            info["hbm_gib"] = round(float(hbm_b) / (1024.0 ** 3), 2)
    return info


def is_tpu_v5p() -> bool:
    """Return True when running on Cloud TPU v5p (Megacore dual-TensorCore)."""
    if not is_tpu_backend():
        return False
    ti = tpu_info()
    if ti is not None:
        cv = getattr(ti, "chip_version", None)
        label = str(getattr(cv, "value", cv) or "").strip().lower()
        if "v5p" in label or label == "5p":
            return True
    try:
        dk = str(getattr(jax.devices()[0], "device_kind", "") or "").strip().lower()
        if "v5p" in dk or dk == "tpu v5":
            return True
    except Exception:
        pass
    ck = _resolve_chip_kind().strip().lower()
    return "v5p" in ck or ck == "tpu v5"


def tpu_needs_prev_layernorm_barrier() -> bool:
    """Return True on TPU v5p Megacore where ``prev_*`` LayerNorm needs an input barrier.

    On libtpu 0.0.40..0.0.48.1 (TPU v5p Megacore), fusing recycle ``prev_pair``
    directly into ``prev_pair_norm`` triggers a fatal ``fusion_emitter.cc:431``
    ``MegacoreTransformWindow`` check failure. A zero-cost
    ``jax.lax.optimization_barrier`` on the input of ``prev_*`` recycling LayerNorms
    prevents the cross-recycle fusion without altering numerics or non-v5p graphs.
    """
    if not is_tpu_v5p():
        return False
    return not _env_disabled("BC2_TPU_V5P_PREV_LN_BARRIER")


def effective_tpu_hbm_gib() -> float:
    """Return usable per-device TPU HBM budget in GiB (0.0 if unknown)."""
    if not is_tpu_backend():
        return 0.0
    try:
        stats = jax.devices()[0].memory_stats() or {}
        b_lim = stats.get("bytes_limit")
        if b_lim and int(b_lim) > 0:
            return float(b_lim) / (1024.0 ** 3)
    except Exception:
        pass
    ti = tpu_info()
    if ti is not None:
        hbm_b = getattr(ti, "hbm_capacity_bytes", None)
        if hbm_b and int(hbm_b) > 0:
            est_gib = float(hbm_b) * 0.92 / (1024.0 ** 3)
            # On v5p Megacore, tpu_info().hbm_capacity_bytes reports per-core HBM
            # (~47.96 GiB) while each logical JAX device spans 2 cores (~95.73 GiB).
            if is_tpu_v5p() and est_gib < 64.0:
                est_gib *= 2.0
            return est_gib
    return 0.0


def _tpu_tri_attn_impl_env() -> str:
    policy = active_tpu_runtime_policy()
    if policy is not None:
        return str(policy.tri_attn_impl).strip().lower() or "auto"
    return os.environ.get("BC2_TPU_TRI_ATTN_IMPL", "auto").strip().lower() or "auto"


def tpu_tri_attn_available(plan=None, *, bias_dtype=None, require_all: bool = True) -> bool:
    """Return True if Pallas Mosaic TPU Flash Triangle Attention is present and qualified."""
    policy = active_tpu_runtime_policy()
    flash_allowed = bool(policy.flash_attn_enabled) if policy is not None else (not _env_disabled("BC2_TPU_FLASH_ATTN"))
    if not flash_allowed or not is_tpu_backend():
        return False
    if _tpu_tri_attn_impl_env() in ("xla", "chunked", "stock"):
        return False
    if plan is not None:
        tb_dt = jnp.bfloat16 if bias_dtype is None else jnp.dtype(bias_dtype)
        return bool(_pallas_tpu.qualify_tpu_tri_attn_for_plan(plan, bias_dtype=tb_dt))
    if not require_all:
        return bool(_pallas_tpu.qualify_tpu_tri_attn(require_all=False))
    return bool(_pallas_tpu.tpu_tri_attn_selftest_ok())


def active_tpu_role_policy_enabled() -> bool:
    """Return True when role- and chip-aware small-shape attention dispatch is enabled."""
    policy = active_tpu_runtime_policy()
    if policy is not None:
        return bool(policy.role_policy_enabled)
    return _env_enabled("BC2_TPU_ROLE_POLICY", default="1")


def _classify_tpu_attention_op(attn_module) -> str:
    """Classify an Attention module call site as triangle, MSA-row, or generic."""
    parts: list[str] = []
    mod_name = str(getattr(attn_module, "name", "") or "")
    if mod_name:
        parts.append(mod_name)
    try:
        import haiku as hk
        cur = hk.experimental.current_name()
        if cur:
            parts.append(str(cur))
    except Exception:
        pass
    joined = "/".join(parts).lower()
    if "triangle_attention" in joined:
        return "triangle_attention"
    if "msa_row_attention" in joined:
        return "msa_row_attention"
    return "generic_attention"


def _bias_is_hard_mask(bias, op_kind: str, attn_module) -> bool:
    """Return True only when converting additive ``bias`` to a boolean mask is safe."""
    bias_dtype = getattr(bias, "dtype", None)
    if bias_dtype is not None and jnp.issubdtype(bias_dtype, jnp.bool_):
        return True
    if not isinstance(bias, jax.core.Tracer):
        try:
            return bool(jnp.all((bias == 0.0) | (bias <= -1e4)))
        except Exception:
            return False
    # Inside JAX tracing, AF2 TriangleAttention and MSARowAttentionWithPairBias
    # construct hard {0, -1e9} masks.
    return op_kind in ("triangle_attention", "msa_row_attention") or bool(
        getattr(attn_module, "_tpu_hard_mask_bias", False)
    )


def tpu_attention_forward(attn_module, q_data, m_data, bias, nonbatched_bias=None):
    """TPU Attention dispatch with Pallas Mosaic TPU Triangle Attention.

    Returns None when the call should fall through to stock Attention.__call__
    (e.g., cross-attention, gating=False, explicit non-Pallas backend, soft biases).
    """
    if not is_tpu_backend():
        return None
    if not (q_data is m_data and attn_module.config.gating):
        return None
    if q_data.ndim != 3 or q_data.dtype != jnp.bfloat16:
        return None

    key_dim = attn_module.config.get("key_dim", int(q_data.shape[-1]))
    value_dim = attn_module.config.get("value_dim", int(m_data.shape[-1]))
    num_head = attn_module.config.num_head
    if key_dim % num_head != 0 or value_dim % num_head != 0:
        return None
    kd, vd = key_dim // num_head, value_dim // num_head
    if kd != vd:
        return None

    bsz, n_qo, c_in = int(q_data.shape[0]), int(q_data.shape[1]), int(q_data.shape[2])
    n_kv = int(m_data.shape[1])

    policy = active_tpu_runtime_policy()
    fk = bool(attn_module.global_config.get("fast_kernels", True))
    configured_backend = attn_module.global_config.get("attention_backend", "stock")
    requested_backend = attn_module.global_config.get("requested_attention_backend", configured_backend)
    impl_env = _tpu_tri_attn_impl_env()
    role = (
        "val"
        if bool(attn_module.global_config.get("validation_mode", False))
        else (policy.role if policy is not None else "grad")
    )
    role_impl_override: str | None = None
    role_route_override: str | None = None
    override_mode = _pallas_tpu._active_mode_override()

    if configured_backend in ("xla", "stock", "chunked"):
        effective_backend = configured_backend
        allow_native_tri = False
    elif impl_env in ("xla", "chunked", "stock"):
        effective_backend = impl_env
        allow_native_tri = False
    else:
        effective_backend = configured_backend
        allow_native_tri = configured_backend in ("pallas", "auto")
        if requested_backend == "auto" and impl_env == "auto" and override_mode is None:
            if active_tpu_role_policy_enabled():
                ti = tpu_info()
                chip_version = policy.chip_version if policy is not None else _resolve_chip_kind()
                mxu_size = getattr(ti, "mxu_column_size", None) if ti is not None else None
                ln_mode = active_tpu_layernorm_mode(fk)
                if ln_mode == "pallas":
                    from bindcraft import _pallas_tpu_ops

                    class _LnProbe:
                        axis = (-1,)
                        param_axis = None

                    if not _pallas_tpu_ops.tpu_layernorm_eligible(_LnProbe(), q_data):
                        ln_mode = "stock"
                role_route = recommended_tpu_attention_route(
                    chip_kind=chip_version,
                    mxu_column_size=mxu_size,
                    role=role,
                    seq_len=n_qo,
                    heads=num_head,
                    head_dim=kd,
                    ln_mode=ln_mode,
                )
                if role_route in ("stock", "chunked", "xla"):
                    effective_backend = role_route
                    role_route_override = role_route
                    allow_native_tri = False
                elif role_route == "bchunk":
                    role_impl_override = "bchunk"
        if (
            allow_native_tri
            and impl_env == "auto"
            and override_mode is None
            and role_impl_override is None
            and policy is not None
            and policy.tri_attn_small_threshold is not None
            and n_qo < int(policy.tri_attn_small_threshold)
        ):
            role_impl_override = "bchunk"

    op_kind = _classify_tpu_attention_op(attn_module)
    tri_shape_ok = (
        allow_native_tri
        and nonbatched_bias is not None
        and bsz >= 16
        and n_qo == n_kv
        and n_qo >= 16
        and kd in (16, 32)
        and bias.ndim == 4
        and bias.shape[1] == 1
        and bias.shape[2] == 1
        and bias.shape[3] == n_kv
        and (bias.shape[0] == bsz or bias.shape[0] == 1)
        and nonbatched_bias.ndim == 3
        and nonbatched_bias.shape == (num_head, n_qo, n_kv)
        and _bias_is_hard_mask(bias, op_kind, attn_module)
    )

    resolved_plan = None
    use_pallas_tri = False
    if tri_shape_ok:
        override_impl = (
            _pallas_tpu._MODE_TO_IMPL.get(override_mode, override_mode)
            if override_mode is not None
            else None
        )
        eff_impl = override_impl or role_impl_override or impl_env
        bs = policy.tri_attn_block_size if policy is not None else None
        bb = (
            policy.tri_attn_bchunk_block_b
            if policy is not None
            else _parse_opt_int(None, "BC2_TPU_TRI_ATTN_BCHUNK_BLOCK_B", min_val=1)
        )
        resolved_plan = _pallas_tpu.select_tpu_tri_attn_plan(
            bsz,
            num_head,
            kd,
            n_qo,
            bias_dtype_bytes=int(jnp.dtype(nonbatched_bias.dtype).itemsize),
            impl=eff_impl,
            block_size=bs,
            bchunk_block_b=bb,
        )
        use_pallas_tri = bool(tpu_tri_attn_available(resolved_plan, bias_dtype=nonbatched_bias.dtype))

    role_redirect = role_route_override is not None and effective_backend != configured_backend
    if not use_pallas_tri and not role_redirect:
        return None

    import haiku as hk
    from bindcraft.af import accel
    from bindcraft.af.alphafold.model.modules import glorot_uniform

    q_weights = hk.get_parameter("query_w", shape=(c_in, num_head, kd), dtype=q_data.dtype, init=glorot_uniform())
    k_weights = hk.get_parameter("key_w", shape=(c_in, num_head, kd), dtype=q_data.dtype, init=glorot_uniform())
    v_weights = hk.get_parameter("value_w", shape=(c_in, num_head, vd), dtype=q_data.dtype, init=glorot_uniform())
    gating_weights = hk.get_parameter(
        "gating_w", shape=(c_in, num_head, vd), dtype=q_data.dtype, init=hk.initializers.Constant(0.0)
    )
    gating_bias = hk.get_parameter(
        "gating_b", shape=(num_head, vd), dtype=q_data.dtype, init=hk.initializers.Constant(1.0)
    )

    q_raw = jnp.einsum("bqa,ahc->bqhc", q_data, q_weights)
    k_raw = jnp.einsum("bka,ahc->bkhc", m_data, k_weights)
    v_raw = jnp.einsum("bka,ahc->bkhc", m_data, v_weights)
    gate_pre = jnp.einsum("bqc,chv->bqhv", q_data, gating_weights) + gating_bias
    scale = float(kd) ** (-0.5)

    if use_pallas_tri:
        tri_mask = bias[:, 0, 0, :] if jnp.issubdtype(bias.dtype, jnp.bool_) else (bias[:, 0, 0, :] > -1e4)
        if tri_mask.shape[0] == 1 and bsz > 1:
            tri_mask = jnp.broadcast_to(tri_mask, (bsz, n_kv))
        _pallas_tpu._record_dispatch_event(
            {
                "via": "tpu_attention_forward",
                "op_kind": op_kind,
                "role": role,
                "requested_backend": requested_backend,
                "shape": (bsz, num_head, kd, n_qo),
            }
        )
        plan_mode = resolved_plan["mode"] if resolved_plan is not None else role_impl_override
        block_size = (
            int(resolved_plan["block_q"])
            if (resolved_plan is not None and plan_mode == "tiled_3pass")
            else (policy.tri_attn_block_size if policy is not None else None)
        )
        bchunk_block_b = (
            int(resolved_plan["block_b"])
            if (resolved_plan is not None and plan_mode == "bchunk")
            else (
                policy.tri_attn_bchunk_block_b
                if policy is not None
                else _parse_opt_int(None, "BC2_TPU_TRI_ATTN_BCHUNK_BLOCK_B", min_val=1)
            )
        )
        out = _pallas_tpu.tpu_triangle_attention_bhds(
            jnp.transpose(q_raw, (0, 2, 3, 1)),
            jnp.transpose(k_raw, (0, 2, 3, 1)),
            jnp.transpose(v_raw, (0, 2, 3, 1)),
            nonbatched_bias,
            tri_mask,
            scale=scale,
            impl=str(plan_mode) if plan_mode else None,
            block_size=block_size,
            bchunk_block_b=bchunk_block_b,
        )
        weighted_avg = jnp.transpose(out, (0, 3, 1, 2))
    else:
        attend_backend = "chunked" if effective_backend in ("auto", "pallas") else effective_backend
        weighted_avg = accel.attend(
            q_raw * jnp.asarray(scale, dtype=q_data.dtype),
            k_raw,
            v_raw,
            bias,
            nonbatched_bias,
            backend=attend_backend,
            chunk_size=attn_module.global_config.get("attention_chunk_size", 256),
        )

    weighted_avg = weighted_avg * jax.nn.sigmoid(gate_pre)
    init = hk.initializers.Constant(0.0) if attn_module.global_config.zero_init else glorot_uniform()
    o_weights = hk.get_parameter(
        "output_w", shape=(num_head, vd, attn_module.output_dim), dtype=q_data.dtype, init=init
    )
    o_bias = hk.get_parameter(
        "output_b", shape=(attn_module.output_dim,), dtype=q_data.dtype, init=hk.initializers.Constant(0.0)
    )
    return jnp.einsum("bqhc,hco->bqo", weighted_avg, o_weights) + o_bias


def active_tpu_layernorm_mode(fast_kernels: bool = True) -> str:
    """Resolve effective TPU LayerNorm backend (default: 'pallas' when fast_kernels=True; opt-out 'stock')."""
    if not fast_kernels or not is_tpu_backend():
        return "stock"
    policy = active_tpu_runtime_policy()
    if policy is not None:
        if not policy.fast_kernels:
            return "stock"
        req = str(policy.ln_impl).strip().lower()
        ln_fv = _normalize_ln_fast_variance(policy.ln_fast_variance)
    else:
        if _env_disabled("BC2_FAST_KERNELS"):
            return "stock"
        req = os.environ.get("BC2_TPU_LN_IMPL", "pallas").strip().lower() or "pallas"
        ln_fv = _normalize_ln_fast_variance(os.environ.get("BC2_TPU_LN_FAST_VARIANCE", "centered"))
    if req not in ("pallas", "auto", "1", "true", "on"):
        return "stock"
    from bindcraft import _pallas_tpu_ops

    if _pallas_tpu_ops._is_tpu_backend():
        fv_arg: bool | None = True if ln_fv == "fast" else (False if ln_fv == "centered" else None)
        if not _pallas_tpu_ops.tpu_layernorm_selftest_ok(use_fast_variance=fv_arg):
            return "stock"
    return "pallas"


def tpu_layernorm_forward(ln_module, x):
    """Optional opt-in Pallas Mosaic TPU BF16 LayerNorm hook (default: stock XLA VPU)."""
    if active_tpu_layernorm_mode(fast_kernels=True) != "pallas":
        return None
    from bindcraft import _pallas_tpu_ops

    return _pallas_tpu_ops.tpu_layernorm_forward(ln_module, x)


def tpu_runtime_summary(
    fast_kernels: bool = True,
    attention_backend: str | None = None,
    *,
    seq_len: int | None = None,
    role: str = "grad",
) -> dict:
    """Return structured TPU kernel/fallback/device metadata for campaign_metadata.json."""
    info = tpu_device_info()
    if not info["is_tpu"]:
        return {"backend": "non_tpu"}
    policy = active_tpu_runtime_policy()
    fk = (
        bool(fast_kernels) and bool(policy.fast_kernels)
        if policy is not None
        else (bool(fast_kernels) and not _env_disabled("BC2_FAST_KERNELS"))
    )
    impl_env = _tpu_tri_attn_impl_env()
    explicit_non_pallas = attention_backend in ("stock", "chunked", "xla")
    pallas_tri_ok = fk and (not explicit_non_pallas) and tpu_tri_attn_available(require_all=False)
    small_thr = None
    tri_attn_small_mode = None
    if pallas_tri_ok:
        mxu = int(info.get("mxu_column_size") or 128)
        chip_version = info.get("chip_version")
        small_thr = (
            int(policy.tri_attn_small_threshold)
            if (policy is not None and policy.tri_attn_small_threshold is not None)
            else int(_pallas_tpu._small_s_threshold(mxu, chip=chip_version))
        )
        if impl_env == "bchunk" or (
            seq_len is not None and impl_env == "auto" and int(seq_len) < small_thr
        ):
            flash_attn_label = "bchunk_xla"
            tri_attn_small_mode = "bchunk_xla"
        else:
            flash_attn_label = "pallas_tpu_tri_attn"
            tri_attn_small_mode = "bchunk_xla" if (small_thr and impl_env == "auto") else "pallas"
    elif explicit_non_pallas:
        flash_attn_label = str(attention_backend)
    elif impl_env in ("xla", "chunked", "stock"):
        flash_attn_label = impl_env
    else:
        flash_attn_label = "fallback"
    return {
        **info,
        "fast_kernels": fk,
        "role": _normalize_role(policy.role if policy is not None else role),
        "flash_triangle_attention": flash_attn_label,
        "tri_attn_impl_env": impl_env,
        "tri_attn_small_threshold": small_thr,
        "tri_attn_small_shape_mode": tri_attn_small_mode,
        "tri_attn_block_size": (
            policy.tri_attn_block_size
            if policy is not None
            else _parse_opt_int(None, "BC2_TPU_TRI_ATTN_BLOCK_SIZE", min_val=1)
        ),
        "tri_attn_bchunk_block_b": (
            policy.tri_attn_bchunk_block_b
            if policy is not None
            else _parse_opt_int(None, "BC2_TPU_TRI_ATTN_BCHUNK_BLOCK_B", min_val=1)
        ),
        "role_policy_enabled": active_tpu_role_policy_enabled(),
        "fused_layernorm": active_tpu_layernorm_mode(fk),
        "ln_fast_variance": (
            policy.ln_fast_variance
            if policy is not None
            else _normalize_ln_fast_variance(os.environ.get("BC2_TPU_LN_FAST_VARIANCE", "centered"))
        ),
        "bilinear_opm": fk,
        "unchunked_max_len": recommended_tpu_unchunked_max_len(flash_attn=True) if pallas_tri_ok else 384,
        "effective_hbm_gib": round(effective_tpu_hbm_gib(), 2),
        "v5p_prev_ln_barrier": tpu_needs_prev_layernorm_barrier(),
    }
