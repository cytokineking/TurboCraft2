# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
# Governed by the Ariax Bio Source-Available License 1.0 (see LICENSE).
# Derived in part from FreeBindCraft Metal acceleration utilities (Ariax Bio, LLC)
# for TurboCraft2, an independent accelerated fork derived from BindCraft2.

"""Accelerated Apple Silicon Metal kernels for TurboCraft2 (metaljax 0.11.9+fbc4)."""
from __future__ import annotations

import ctypes
from functools import partial
import hashlib
import importlib.metadata
import os
import warnings

import jax
import jax.numpy as jnp

from bindcraft._apple import is_metal_backend, memory_budget_bytes, system_memory_ceiling_bytes

_FALSE_VALUES = frozenset({"0", "false", "f", "no", "n", "off"})

_CLEAR_CACHE_FN = None
_PLUGIN_FBC_CAPS: int | None = None
_NAX_SELFTEST_CACHE: dict[tuple[str, bool], bool] = {}
_COLLECTIVE_SOFTNESS_CACHE: dict[str, bool] = {}
_THREEFRY_REGISTERED = False


def _env_disabled(name: str) -> bool:
    return os.environ.get(name, "1").strip().lower() in _FALSE_VALUES


def _find_loaded_dylib(substring: bytes, env_override: str | None = None) -> str | None:
    """Return the path of a dyld-loaded library matching `env_override` or `substring`."""
    override_real = None
    if env_override:
        override = os.environ.get(env_override, "").strip()
        if override and os.path.isfile(override):
            override_real = os.path.realpath(override)
    try:
        proc = ctypes.CDLL(None)
        img_count = proc._dyld_image_count
        img_count.restype = ctypes.c_uint32
        img_name = proc._dyld_get_image_name
        img_name.argtypes = [ctypes.c_uint32]
        img_name.restype = ctypes.c_char_p
        fallback = None
        for i in range(img_count()):
            raw = img_name(i)
            if not raw:
                continue
            decoded = os.fsdecode(raw)
            if override_real is not None and os.path.realpath(decoded) == override_real:
                return decoded
            if fallback is None and substring in raw:
                fallback = decoded
        return fallback
    except (AttributeError, OSError):
        return None


def metal_plugin_capabilities() -> int:
    """Return FBC kernel capability bitmask from the loaded MetalJAX plugin."""
    global _PLUGIN_FBC_CAPS
    if _PLUGIN_FBC_CAPS is not None:
        return _PLUGIN_FBC_CAPS
    if not is_metal_backend():
        _PLUGIN_FBC_CAPS = 0
        return 0
    # Ensure Metal PJRT client is initialized so libmetal_pjrt_native.dylib is loaded.
    try:
        jax.devices()
    except Exception:
        _PLUGIN_FBC_CAPS = 0
        return 0
    plugin_path = _find_loaded_dylib(b"libmetal_pjrt_native.dylib", env_override="METALJAX_PLUGIN_PATH")
    if plugin_path and os.path.isfile(plugin_path):
        try:
            lib = ctypes.CDLL(plugin_path)
            abi_fn = getattr(lib, "metaljax_fbc_kernels_abi", None)
            if abi_fn is not None:
                abi_fn.argtypes = []
                abi_fn.restype = ctypes.c_uint32
                _PLUGIN_FBC_CAPS = int(abi_fn())
                return _PLUGIN_FBC_CAPS
        except OSError:
            pass
    _PLUGIN_FBC_CAPS = 0
    return 0


def metal_plugin_identity() -> dict:
    """Return provenance metadata for the active MetalJAX native plugin."""
    try:
        version = importlib.metadata.version("metaljax")
    except Exception:
        version = "unknown"
    path = _find_loaded_dylib(b"libmetal_pjrt_native.dylib", env_override="METALJAX_PLUGIN_PATH")
    digest = None
    if path and os.path.isfile(path):
        try:
            with open(path, "rb") as fh:
                digest = hashlib.file_digest(fh, "sha256").hexdigest()
        except OSError:
            pass
    device_kind = None
    if is_metal_backend():
        try:
            device_kind = getattr(jax.devices()[0], "device_kind", None)
        except Exception:
            pass
    return {
        "version": version,
        "device_kind": device_kind,
        "path": path,
        "sha256": digest,
        "caps": hex(metal_plugin_capabilities()),
    }


def metal_plugin_has_portable() -> bool:
    return bool(metal_plugin_capabilities() & 0x1)


def metal_plugin_has_r2_portable() -> bool:
    return bool(metal_plugin_capabilities() & 0x4)


def metal_plugin_has_nax() -> bool:
    return (metal_plugin_capabilities() & 0x12) == 0x12


def metal_plugin_has_r2_nax() -> bool:
    return (metal_plugin_capabilities() & 0x1a) == 0x1a


def clear_metal_cache() -> None:
    """Release unreferenced freed MLX allocator pool buffers without touching live arrays."""
    global _CLEAR_CACHE_FN
    if not is_metal_backend():
        return
    if _CLEAR_CACHE_FN is None:
        fn = None
        for substr, env_ov, sym in (
            (b"libmetal_pjrt_native.dylib", "METALJAX_PLUGIN_PATH", "metaljax_clear_cache"),
            (b"libmlx_metaljax.dylib", None, "_ZN3mlx4core11clear_cacheEv"),
        ):
            path = _find_loaded_dylib(substr, env_override=env_ov)
            if path and os.path.isfile(path):
                try:
                    lib = ctypes.CDLL(path)
                    cand = getattr(lib, sym, None)
                    if cand is not None:
                        cand.argtypes = []
                        cand.restype = None
                        fn = cand
                        break
                except OSError:
                    continue
        _CLEAR_CACHE_FN = fn if fn is not None else (lambda: None)
    _CLEAR_CACHE_FN()


def _active_metal_device_key() -> str:
    try:
        d0 = jax.devices()[0]
        return f"{getattr(d0, 'device_kind', 'metal')}:{getattr(d0, 'id', 0)}"
    except Exception:
        return "metal:0"


def _is_threefry_registered() -> bool:
    if _THREEFRY_REGISTERED:
        return True
    try:
        from jax._src.random import threefry2x32 as tf
        return bool(getattr(tf, "_tc2_metal_threefry_registered", False))
    except Exception:
        return False


def enable_metal_threefry(fast_kernels: bool = True) -> bool:
    """Register bit-exact 1-dispatch metal_threefry2x32_ffi lowering on Metal.

    Evaluated against the master `fast_kernels` switch BEFORE first RNG lowering.
    """
    global _THREEFRY_REGISTERED
    if not fast_kernels or _env_disabled("BC2_FAST_KERNELS") or _env_disabled("BC2_METAL_THREEFRY"):
        return False
    if not metal_plugin_has_portable():
        return False
    try:
        from jax._src.interpreters import mlir
        from jax._src.random import threefry2x32 as tf

        if getattr(tf, "_tc2_metal_threefry_registered", False):
            _THREEFRY_REGISTERED = True
            return True
        jax.config.update("jax_threefry_gpu_kernel_lowering", True)
        mlir.register_lowering(
            tf.threefry2x32_p,
            partial(tf._threefry2x32_gpu_lowering_rule, target_name_prefix="metal"),
            platform="metal",
            inline=False,
        )
        tf._tc2_metal_threefry_registered = True
        _THREEFRY_REGISTERED = True
        return True
    except Exception as exc:
        warnings.warn(
            f"Metal 1-dispatch Threefry registration unavailable ({exc!r}); using stock JAX Threefry.",
            RuntimeWarning,
        )
        return False


def metal_collective_softness_supported() -> bool:
    """Probe whether `collective_softness` QR/inv + grad executes on the active Metal plugin."""
    if not is_metal_backend():
        return True
    dev_key = _active_metal_device_key()
    if dev_key in _COLLECTIVE_SOFTNESS_CACHE:
        return _COLLECTIVE_SOFTNESS_CACHE[dev_key]
    try:
        from bindcraft.loss import elastic_network_covariance

        with jax.ensure_compile_time_eval():
            coords = jax.random.normal(jax.random.PRNGKey(0), (6, 3), dtype=jnp.float32) * 3.0
            mask = jnp.ones((6,), dtype=jnp.float32)

            def _probe(x):
                cov = elastic_network_covariance(x, mask, 8.0, 0.01)
                return jnp.sum(jnp.square(cov))

            val, grad = jax.jit(jax.value_and_grad(_probe))(coords)
            val.block_until_ready()
            grad.block_until_ready()
            ok = bool(jnp.isfinite(val) and jnp.all(jnp.isfinite(grad)))
    except Exception:
        ok = False
    _COLLECTIVE_SOFTNESS_CACHE[dev_key] = ok
    return ok


def nax_flash_attn_available() -> bool:
    """Return True only when Metal NAX flash attention is enabled, supported, and verified."""
    if not is_metal_backend() or _env_disabled("BC2_FAST_KERNELS") or _env_disabled("BC2_METAL_FLASH_ATTN"):
        return False
    if not metal_plugin_has_nax():
        return False
    use_r2_nax = metal_plugin_has_r2_nax() and not _env_disabled("BC2_METAL_FLASH_QKVG")
    return _verify_nax_flash_attn(use_r2_nax)


def metal_unchunked_max_len(fast_kernels: bool = True) -> int:
    """Return unchunked residue ceiling on Metal given deterministic memory ceiling & verified NAX."""
    override = os.environ.get("BC2_METAL_MAX_UNCHUNKED_LEN", "").strip()
    if override:
        try:
            return max(384, int(override))
        except ValueError:
            pass
    if not (fast_kernels and nax_flash_attn_available()):
        return 384
    ceiling_bytes = system_memory_ceiling_bytes()
    if not ceiling_bytes:
        return 384
    budget_gib = float(ceiling_bytes) / float(1 << 30)
    # Empirical M5 Max peak footprints with fbc4 flash (remat=True):
    #   N=406 ~19 GiB -> safe at >= 28 GiB ceiling
    #   N=512 ~28 GiB -> safe at >= 40 GiB ceiling
    #   N=768 ~52 GiB -> safe at >= 68 GiB ceiling
    #   N=1024 ~82 GiB (incl. ~2 GiB flash bwd temp) -> safe at >= 96 GiB ceiling
    if budget_gib >= 96.0:
        return 1024
    if budget_gib >= 68.0:
        return 768
    if budget_gib >= 40.0:
        return 512
    if budget_gib >= 28.0:
        return 448
    return 384


# ---------------------------------------------------------------------------
# FFI custom-VJP primitives (matching metaljax 0.11.9+fbc4 ABI)
# ---------------------------------------------------------------------------

@jax.custom_vjp
def _metal_flash_tri_attn(q, k, v, mask, nonbatched_bias):
    m = mask.astype(q.dtype)
    b = nonbatched_bias.astype(q.dtype)
    y, _ = jax.ffi.ffi_call(
        "metaljax_flash_tri_attn_fwd",
        (
            jax.ShapeDtypeStruct(q.shape, q.dtype),
            jax.ShapeDtypeStruct((q.shape[0], q.shape[2], q.shape[1], 2), jnp.float32),
        ),
        vmap_method="sequential",
    )(q, k, v, m, b)
    return y


def _flash_tri_attn_fwd(q, k, v, mask, nonbatched_bias):
    m = mask.astype(q.dtype)
    b = nonbatched_bias.astype(q.dtype)
    y, lse = jax.ffi.ffi_call(
        "metaljax_flash_tri_attn_fwd",
        (
            jax.ShapeDtypeStruct(q.shape, q.dtype),
            jax.ShapeDtypeStruct((q.shape[0], q.shape[2], q.shape[1], 2), jnp.float32),
        ),
        vmap_method="sequential",
    )(q, k, v, m, b)
    return y, (q, k, v, y, lse, mask, nonbatched_bias)


def _flash_tri_attn_bwd(res, g):
    q, k, v, y, lse, mask, nonbatched_bias = res
    m = mask.astype(q.dtype)
    b = nonbatched_bias.astype(q.dtype)
    dq, dk, dv, db = jax.ffi.ffi_call(
        "metaljax_flash_tri_attn_bwd",
        (
            jax.ShapeDtypeStruct(q.shape, q.dtype),
            jax.ShapeDtypeStruct(k.shape, k.dtype),
            jax.ShapeDtypeStruct(v.shape, v.dtype),
            jax.ShapeDtypeStruct(b.shape, b.dtype),
        ),
        vmap_method="sequential",
    )(q, k, v, y, lse, g.astype(q.dtype), m, b)
    return dq, dk, dv, jnp.zeros_like(mask), db.astype(nonbatched_bias.dtype)


_metal_flash_tri_attn.defvjp(_flash_tri_attn_fwd, _flash_tri_attn_bwd)


@jax.custom_vjp
def _metal_flash_tri_attn_qkvg(qkvg, gb, mask, nonbatched_bias):
    m = mask.astype(qkvg.dtype)
    b = nonbatched_bias.astype(qkvg.dtype)
    gb_b = gb.astype(qkvg.dtype)
    bsz, nlen, _, nhead, hd = qkvg.shape
    y, _ = jax.ffi.ffi_call(
        "metaljax_flash_tri_attn_qkvg_fwd",
        (
            jax.ShapeDtypeStruct((bsz, nlen, nhead, hd), qkvg.dtype),
            jax.ShapeDtypeStruct((bsz, nhead, nlen, 2), jnp.float32),
        ),
        vmap_method="sequential",
    )(qkvg, gb_b, m, b)
    return y


def _flash_tri_attn_qkvg_fwd(qkvg, gb, mask, nonbatched_bias):
    m = mask.astype(qkvg.dtype)
    b = nonbatched_bias.astype(qkvg.dtype)
    gb_b = gb.astype(qkvg.dtype)
    bsz, nlen, _, nhead, hd = qkvg.shape
    y, lse = jax.ffi.ffi_call(
        "metaljax_flash_tri_attn_qkvg_fwd",
        (
            jax.ShapeDtypeStruct((bsz, nlen, nhead, hd), qkvg.dtype),
            jax.ShapeDtypeStruct((bsz, nhead, nlen, 2), jnp.float32),
        ),
        vmap_method="sequential",
    )(qkvg, gb_b, m, b)
    return y, (qkvg, gb, gb_b, y, lse, mask, nonbatched_bias)


def _flash_tri_attn_qkvg_bwd(res, g_out):
    qkvg, gb, gb_b, y, lse, mask, nonbatched_bias = res
    m = mask.astype(qkvg.dtype)
    b = nonbatched_bias.astype(qkvg.dtype)
    dqkvg, db = jax.ffi.ffi_call(
        "metaljax_flash_tri_attn_qkvg_bwd",
        (
            jax.ShapeDtypeStruct(qkvg.shape, qkvg.dtype),
            jax.ShapeDtypeStruct(b.shape, b.dtype),
        ),
        vmap_method="sequential",
    )(qkvg, gb_b, y, lse, g_out.astype(qkvg.dtype), m, b)
    dgb = jnp.sum(dqkvg[:, :, 3, :, :], axis=(0, 1), dtype=jnp.float32).astype(gb.dtype)
    return dqkvg, dgb, jnp.zeros_like(mask), db.astype(nonbatched_bias.dtype)


_metal_flash_tri_attn_qkvg.defvjp(_flash_tri_attn_qkvg_fwd, _flash_tri_attn_qkvg_bwd)


def _verify_nax_flash_attn(use_r2_nax: bool) -> bool:
    """Synchronous NAX Flash Attention self-test (keyed per device & variant, checking dead-row dBias)."""
    dev_key = _active_metal_device_key()
    cache_key = (dev_key, bool(use_r2_nax))
    if cache_key in _NAX_SELFTEST_CACHE:
        return _NAX_SELFTEST_CACHE[cache_key]
    try:
        with jax.ensure_compile_time_eval():
            key = jax.random.PRNGKey(0)
            q = jax.random.normal(key, (2, 19, 1, 32), jnp.bfloat16) * 0.2
            k = jax.random.normal(jax.random.PRNGKey(1), (2, 19, 1, 32), jnp.bfloat16) * 0.2
            v = jax.random.normal(jax.random.PRNGKey(2), (2, 19, 1, 32), jnp.bfloat16) * 0.2
            mask = jnp.zeros((2, 1, 1, 19), jnp.float32).at[1, :, :, :].set(-1e9)
            bias = jax.random.normal(jax.random.PRNGKey(3), (1, 19, 19), jnp.bfloat16) * 0.1
            cot_base = jax.random.normal(jax.random.PRNGKey(9), (2, 19, 1, 32), jnp.float32) * 0.5

            def _guarded_base(qq, bb):
                has_valid = jnp.any(mask > -1e4, axis=-1, keepdims=True)
                safe_mask = jnp.where(has_valid, mask, jnp.full_like(mask, -1e9).at[..., 0].set(0.0))
                out = _metal_flash_tri_attn(qq, k, v, safe_mask, bb)
                out = jnp.where(has_valid.reshape((-1, 1, 1, 1)), out, jnp.zeros((), dtype=out.dtype))
                return jnp.sum(out.astype(jnp.float32) * cot_base)

            def _ref_base(qq, bb):
                logits = jnp.clip(
                    jnp.einsum("bqhc,bkhc->bhqk", qq[:1].astype(jnp.float32), k[:1].astype(jnp.float32))
                    + bb.astype(jnp.float32),
                    -1e8,
                    1e8,
                )
                ref_out = jnp.einsum("bhqk,bkhc->bqhc", jax.nn.softmax(logits, axis=-1), v[:1].astype(jnp.float32))
                return jnp.sum(ref_out * cot_base[:1])

            y, (gq, gb_grad) = jax.jit(jax.value_and_grad(_guarded_base, argnums=(0, 1)))(q, bias)
            ref_y, (ref_gq, ref_gb) = jax.jit(jax.value_and_grad(_ref_base, argnums=(0, 1)))(q, bias)
            y_val, ref_val = float(y), float(ref_y)

            def _cos(a, b):
                af = a.astype(jnp.float32).ravel()
                bf = b.astype(jnp.float32).ravel()
                return float(jnp.dot(af, bf) / (jnp.linalg.norm(af) * jnp.linalg.norm(bf) + 1e-12))

            ok = (
                bool(jnp.isfinite(y))
                and bool(jnp.all(jnp.isfinite(gq)))
                and bool(jnp.all(jnp.isfinite(gb_grad)))
                and float(jnp.max(jnp.abs(gq[1:]))) == 0.0
                and abs(y_val - ref_val) <= max(1e-2, 5e-2 * abs(ref_val))
                and _cos(gq[:1], ref_gq[:1]) > 0.995
                and _cos(gb_grad, ref_gb) > 0.995
            )

            if ok and use_r2_nax:
                for d_head, seed in ((16, 4), (32, 5)):
                    qkvg = jax.random.normal(jax.random.PRNGKey(seed), (2, 19, 4, 1, d_head), jnp.bfloat16) * 0.2
                    gb = jnp.ones((1, d_head), jnp.bfloat16)
                    cot_q = jax.random.normal(jax.random.PRNGKey(seed + 20), (2, 19, 1, d_head), jnp.float32) * 0.5

                    def _guarded_qkvg(x, bb):
                        has_valid = jnp.any(mask > -1e4, axis=-1, keepdims=True)
                        safe_mask = jnp.where(has_valid, mask, jnp.full_like(mask, -1e9).at[..., 0].set(0.0))
                        out = _metal_flash_tri_attn_qkvg(x, gb, safe_mask, bb)
                        out = jnp.where(has_valid.reshape((-1, 1, 1, 1)), out, jnp.zeros((), dtype=out.dtype))
                        return jnp.sum(out.astype(jnp.float32) * cot_q)

                    def _ref_qkvg_loss(x, bb):
                        xf = x[:1].astype(jnp.float32)
                        qf, kf, vf, gf = xf[:, :, 0], xf[:, :, 1], xf[:, :, 2], xf[:, :, 3]
                        lg = jnp.clip(jnp.einsum("bqhc,bkhc->bhqk", qf, kf) + bb.astype(jnp.float32), -1e8, 1e8)
                        ao = jnp.einsum("bhqk,bkhc->bqhc", jax.nn.softmax(lg, axis=-1), vf)
                        yg = ao * jax.nn.sigmoid(gf + gb.astype(jnp.float32))
                        return jnp.sum(yg * cot_q[:1])

                    y2, (g2, gb2) = jax.jit(jax.value_and_grad(_guarded_qkvg, argnums=(0, 1)))(qkvg, bias)
                    ref_y2, (ref_g2, ref_gb2) = jax.jit(jax.value_and_grad(_ref_qkvg_loss, argnums=(0, 1)))(qkvg, bias)
                    y2_val, ref_y2_val = float(y2), float(ref_y2)
                    ok = (
                        bool(jnp.isfinite(y2))
                        and bool(jnp.all(jnp.isfinite(g2)))
                        and bool(jnp.all(jnp.isfinite(gb2)))
                        and float(jnp.max(jnp.abs(g2[1:]))) == 0.0
                        and abs(y2_val - ref_y2_val) <= max(1e-2, 5e-2 * abs(ref_y2_val))
                        and _cos(g2[:1], ref_g2[:1]) > 0.995
                        and _cos(gb2, ref_gb2) > 0.995
                    )
                    if not ok:
                        break
        _NAX_SELFTEST_CACHE[cache_key] = bool(ok)
        if not ok:
            warnings.warn(
                f"Metal 4 NAX Flash Attention self-test failed (r2={use_r2_nax}); falling back to portable Metal attention.",
                RuntimeWarning,
            )
    except Exception as exc:
        warnings.warn(
            f"Metal 4 NAX Flash Attention self-test raised {exc!r}; falling back to portable Metal attention.",
            RuntimeWarning,
        )
        _NAX_SELFTEST_CACHE[cache_key] = False
    return _NAX_SELFTEST_CACHE[cache_key]


def metal_attention_forward(attn_module, q_data, m_data, bias, nonbatched_bias=None):
    """Metal 4 NAX Flash Triangle Attention (fused QKVG+gate, D=16, 32) with single q pre-scaling."""
    if not is_metal_backend() or _env_disabled("BC2_METAL_FLASH_ATTN"):
        return None
    if attn_module.global_config.get("attention_backend") == "stock":
        return None
    if not metal_plugin_has_nax():
        return None

    key_dim = attn_module.config.get("key_dim", int(q_data.shape[-1]))
    value_dim = attn_module.config.get("value_dim", int(m_data.shape[-1]))
    num_head = attn_module.config.num_head
    if key_dim % num_head != 0 or value_dim % num_head != 0:
        return None
    kd = key_dim // num_head
    vd = value_dim // num_head

    use_r2_nax = metal_plugin_has_r2_nax() and not _env_disabled("BC2_METAL_FLASH_QKVG")
    allowed_d = (16, 32) if use_r2_nax else (32,)
    if not (
        nonbatched_bias is not None
        and q_data.dtype == jnp.bfloat16
        and m_data.dtype == jnp.bfloat16
        and kd == vd
        and kd in allowed_d
        and q_data.ndim == 3
        and m_data.ndim == 3
        and int(q_data.shape[0]) > 0
        and q_data.shape[0] == m_data.shape[0]
        and q_data.shape[1] == m_data.shape[1]
        and int(q_data.shape[1]) >= 16
        and bias.ndim == 4
        and bias.shape[1] == 1
        and bias.shape[2] == 1
        and bias.shape[3] == m_data.shape[1]
        and (bias.shape[0] == q_data.shape[0] or bias.shape[0] == 1)
        and nonbatched_bias.ndim == 3
        and nonbatched_bias.shape == (num_head, q_data.shape[1], m_data.shape[1])
    ):
        return None
    if not _verify_nax_flash_attn(use_r2_nax):
        return None

    import haiku as hk
    from bindcraft.af.alphafold.model.modules import glorot_uniform

    bsz, nlen, c_in = int(q_data.shape[0]), int(q_data.shape[1]), int(q_data.shape[2])
    q_weights = hk.get_parameter("query_w", shape=(c_in, num_head, kd), dtype=q_data.dtype, init=glorot_uniform())
    k_weights = hk.get_parameter(
        "key_w", shape=(int(m_data.shape[-1]), num_head, kd), dtype=q_data.dtype, init=glorot_uniform()
    )
    v_weights = hk.get_parameter(
        "value_w", shape=(int(m_data.shape[-1]), num_head, vd), dtype=q_data.dtype, init=glorot_uniform()
    )
    init = hk.initializers.Constant(0.0) if attn_module.global_config.zero_init else glorot_uniform()
    # Keep single pre-scaling of q (metaljax NAX kernel assumes q is already scaled).
    q_scale = jnp.asarray(kd ** (-0.5), dtype=q_data.dtype)

    # Guard all-masked rows (e.g. 32-aa padded rows) so LSE is finite and dead rows cannot leak dBias.
    has_valid = jnp.any(bias > -1e4, axis=-1, keepdims=True)  # [B_or_1, 1, 1, 1]
    fallback_col0 = jnp.full((1, 1, 1, nlen), -1e9, dtype=bias.dtype).at[..., 0].set(0.0)
    safe_bias = jnp.where(has_valid, bias, fallback_col0)
    row_valid_out = has_valid.reshape((-1, 1, 1, 1))

    if use_r2_nax and attn_module.config.gating and (q_data is m_data):
        gating_weights = hk.get_parameter(
            "gating_w", shape=(c_in, num_head, vd), dtype=q_data.dtype, init=hk.initializers.Constant(0.0)
        )
        gating_bias = hk.get_parameter(
            "gating_b", shape=(num_head, vd), dtype=q_data.dtype, init=hk.initializers.Constant(1.0)
        )
        w_qkvg = jnp.concatenate([q_weights * q_scale, k_weights, v_weights, gating_weights], axis=1).reshape(
            (c_in, 4 * num_head * kd)
        )
        qkvg = jnp.matmul(q_data.reshape((bsz * nlen, c_in)), w_qkvg).reshape((bsz, nlen, 4, num_head, kd))
        weighted_avg = _metal_flash_tri_attn_qkvg(qkvg, gating_bias, safe_bias, nonbatched_bias)
        weighted_avg = jnp.where(row_valid_out, weighted_avg, jnp.zeros((), dtype=weighted_avg.dtype))
    else:
        q = jnp.einsum("bqa,ahc->bqhc", q_data, q_weights * q_scale)
        k = jnp.einsum("bka,ahc->bkhc", m_data, k_weights)
        v = jnp.einsum("bka,ahc->bkhc", m_data, v_weights)
        weighted_avg = _metal_flash_tri_attn(q, k, v, safe_bias, nonbatched_bias)
        weighted_avg = jnp.where(row_valid_out, weighted_avg, jnp.zeros((), dtype=weighted_avg.dtype))
        if attn_module.config.gating:
            gating_weights = hk.get_parameter(
                "gating_w", shape=(c_in, num_head, vd), dtype=q_data.dtype, init=hk.initializers.Constant(0.0)
            )
            gating_bias = hk.get_parameter(
                "gating_b", shape=(num_head, vd), dtype=q_data.dtype, init=hk.initializers.Constant(1.0)
            )
            gate_values = jax.nn.sigmoid(jnp.einsum("bqc,chv->bqhv", q_data, gating_weights) + gating_bias)
            weighted_avg = weighted_avg * gate_values

    o_weights = hk.get_parameter(
        "output_w", shape=(num_head, vd, attn_module.output_dim), dtype=q_data.dtype, init=init
    )
    o_bias = hk.get_parameter(
        "output_b", shape=(attn_module.output_dim,), dtype=q_data.dtype, init=hk.initializers.Constant(0.0)
    )
    return (
        jnp.matmul(
            weighted_avg.reshape((bsz * nlen, num_head * vd)),
            o_weights.reshape((num_head * vd, attn_module.output_dim)),
        )
        + o_bias
    ).reshape((bsz, nlen, attn_module.output_dim))


@jax.custom_vjp
def _metal_haiku_layernorm(x, scale, offset, eps):
    y, _ = jax.ffi.ffi_call(
        "metaljax_haiku_ln_fwd",
        (
            jax.ShapeDtypeStruct(x.shape, x.dtype),
            jax.ShapeDtypeStruct(x.shape[:-1] + (2,), jnp.float32),
        ),
        vmap_method="sequential",
    )(x, scale.astype(jnp.float32), offset.astype(jnp.float32), eps.astype(jnp.float32))
    return y


def _haiku_ln_fwd(x, scale, offset, eps):
    sf = scale.astype(jnp.float32)
    of = offset.astype(jnp.float32)
    ef = eps.astype(jnp.float32)
    y, stats = jax.ffi.ffi_call(
        "metaljax_haiku_ln_fwd",
        (
            jax.ShapeDtypeStruct(x.shape, x.dtype),
            jax.ShapeDtypeStruct(x.shape[:-1] + (2,), jnp.float32),
        ),
        vmap_method="sequential",
    )(x, sf, of, ef)
    return y, (x, sf, scale, offset, eps, stats)


def _haiku_ln_bwd(res, dy):
    x, sf, scale, offset, eps, stats = res
    dx, dscale, doffset = jax.ffi.ffi_call(
        "metaljax_haiku_ln_bwd",
        (
            jax.ShapeDtypeStruct(x.shape, x.dtype),
            jax.ShapeDtypeStruct(sf.shape, jnp.float32),
            jax.ShapeDtypeStruct(sf.shape, jnp.float32),
        ),
        vmap_method="sequential",
    )(x, sf, stats, dy.astype(x.dtype))
    return dx, dscale.astype(scale.dtype), doffset.astype(offset.dtype), jnp.zeros_like(eps)


_metal_haiku_layernorm.defvjp(_haiku_ln_fwd, _haiku_ln_bwd)


def metal_layernorm_forward(ln_module, x: jnp.ndarray):
    """1-dispatch Metal Haiku LayerNorm fwd+bwd (returns None to fall back to stock)."""
    if not is_metal_backend() or _env_disabled("BC2_METAL_HAIKU_LN") or not metal_plugin_has_portable():
        return None
    axis = ln_module.axis
    if isinstance(axis, int):
        axis_ok = axis == -1 or axis == x.ndim - 1
    elif isinstance(axis, (tuple, list)):
        axis_ok = len(axis) == 1 and (axis[0] == -1 or axis[0] == x.ndim - 1)
    else:
        axis_ok = False
    param_axis = ln_module.param_axis
    if isinstance(param_axis, int):
        param_axis_ok = param_axis == -1 or param_axis == x.ndim - 1
    elif isinstance(param_axis, (tuple, list)):
        param_axis_ok = len(param_axis) == 0 or (
            len(param_axis) == 1 and (param_axis[0] == -1 or param_axis[0] == x.ndim - 1)
        )
    else:
        param_axis_ok = False
    if not (
        axis_ok
        and param_axis_ok
        and ln_module._temp_create_scale
        and ln_module._temp_create_offset
        and x.ndim >= 1
        and x.dtype in (jnp.bfloat16, jnp.float32)
    ):
        return None

    import haiku as hk

    param_dtype = jnp.float32 if x.dtype == jnp.bfloat16 else x.dtype
    param_shape = (x.shape[-1],)
    scale = hk.get_parameter("scale", param_shape, param_dtype, init=ln_module.scale_init)
    offset = hk.get_parameter("offset", param_shape, param_dtype, init=ln_module.offset_init)
    eps = jnp.asarray([ln_module.eps], dtype=jnp.float32)
    return _metal_haiku_layernorm(x, scale, offset, eps)


def _make_tri_mul_op(incoming: bool):
    fwd_name = "metaljax_tri_mul_in_fwd" if incoming else "metaljax_tri_mul_out_fwd"
    bwd_name = "metaljax_tri_mul_in_bwd" if incoming else "metaljax_tri_mul_out_bwd"

    @jax.custom_vjp
    def _op(proj, gate, mask):
        n, _, c2 = proj.shape
        c = c2 // 2
        y, _, _ = jax.ffi.ffi_call(
            fwd_name,
            (
                jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16),
                jax.ShapeDtypeStruct((c, n, n), jnp.bfloat16),
                jax.ShapeDtypeStruct((c, n, n), jnp.bfloat16),
            ),
            vmap_method="sequential",
        )(proj, gate, mask.astype(jnp.bfloat16))
        return y

    def _fwd(proj, gate, mask):
        n, _, c2 = proj.shape
        c = c2 // 2
        mb = mask.astype(jnp.bfloat16)
        y, at, bt = jax.ffi.ffi_call(
            fwd_name,
            (
                jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16),
                jax.ShapeDtypeStruct((c, n, n), jnp.bfloat16),
                jax.ShapeDtypeStruct((c, n, n), jnp.bfloat16),
            ),
            vmap_method="sequential",
        )(proj, gate, mb)
        return y, (proj, gate, mask, at, bt)

    def _bwd(res, dy):
        proj, gate, mask, at, bt = res
        dproj, dgate = jax.ffi.ffi_call(
            bwd_name,
            (
                jax.ShapeDtypeStruct(proj.shape, jnp.bfloat16),
                jax.ShapeDtypeStruct(gate.shape, jnp.bfloat16),
            ),
            vmap_method="sequential",
        )(proj, gate, mask.astype(jnp.bfloat16), at, bt, dy.astype(jnp.bfloat16))
        return dproj, dgate, jnp.zeros_like(mask)

    _op.defvjp(_fwd, _bwd)
    return _op


def _make_tri_mul_pg4_op(incoming: bool):
    fwd_name = "metaljax_tri_mul_pg4_in_fwd" if incoming else "metaljax_tri_mul_pg4_out_fwd"
    bwd_name = "metaljax_tri_mul_pg4_in_bwd" if incoming else "metaljax_tri_mul_pg4_out_bwd"

    @jax.custom_vjp
    def _op(pg, bias, mask):
        n, _, c4 = pg.shape
        c = c4 // 4
        y, _, _ = jax.ffi.ffi_call(
            fwd_name,
            (
                jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16),
                jax.ShapeDtypeStruct((c, n, n), jnp.bfloat16),
                jax.ShapeDtypeStruct((c, n, n), jnp.bfloat16),
            ),
            vmap_method="sequential",
        )(pg, bias.astype(jnp.bfloat16), mask.astype(jnp.bfloat16))
        return y

    def _fwd(pg, bias, mask):
        n, _, c4 = pg.shape
        c = c4 // 4
        bb = bias.astype(jnp.bfloat16)
        mb = mask.astype(jnp.bfloat16)
        y, at, bt = jax.ffi.ffi_call(
            fwd_name,
            (
                jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16),
                jax.ShapeDtypeStruct((c, n, n), jnp.bfloat16),
                jax.ShapeDtypeStruct((c, n, n), jnp.bfloat16),
            ),
            vmap_method="sequential",
        )(pg, bb, mb)
        return y, (pg, bias, bb, mask, at, bt)

    def _bwd(res, dy):
        pg, bias, bb, mask, at, bt = res
        dpg = jax.ffi.ffi_call(
            bwd_name,
            jax.ShapeDtypeStruct(pg.shape, jnp.bfloat16),
            vmap_method="sequential",
        )(pg, bb, mask.astype(jnp.bfloat16), at, bt, dy.astype(jnp.bfloat16))
        db = jnp.sum(dpg, axis=(0, 1), dtype=jnp.float32).astype(bias.dtype)
        return dpg, db, jnp.zeros_like(mask)

    _op.defvjp(_fwd, _bwd)
    return _op


_metal_tri_mul_out = _make_tri_mul_op(incoming=False)
_metal_tri_mul_in = _make_tri_mul_op(incoming=True)
_metal_tri_mul_pg4_out = _make_tri_mul_pg4_op(incoming=False)
_metal_tri_mul_pg4_in = _make_tri_mul_pg4_op(incoming=True)


def metal_tri_mul_forward(tm_module, left_act, left_mask):
    """Zero-copy PG4 Metal TriangleMultiplication supporting both fused & unfused layouts."""
    if not is_metal_backend() or _env_disabled("BC2_METAL_TRI_MUL") or not metal_plugin_has_portable():
        return None
    c = tm_module.config
    gc = tm_module.global_config
    eq = str(c.equation).replace(" ", "")
    if (
        left_act.dtype != jnp.bfloat16
        or left_act.ndim != 3
        or left_act.shape[0] != left_act.shape[1]
        or left_mask.ndim != 2
        or left_mask.shape != left_act.shape[:2]
        or eq not in ("ikc,jkc->ijc", "kjc,kic->ijc")
    ):
        return None

    from bindcraft._accel_cuda import _linear_params
    from bindcraft.af.alphafold.model import common_modules, modules, utils

    n = int(left_act.shape[0])
    c_in = int(left_act.shape[-1])
    c_mid = int(c.num_intermediate_channel)
    incoming = eq == "kjc,kic->ijc"
    use_r2 = metal_plugin_has_r2_portable() and not _env_disabled("BC2_METAL_TRI_MUL_PG4")

    if c.fuse_projection_weights:
        norm_act = modules._layer_norm(axis=-1, name="left_norm_input")(left_act)
        w_p, b_p = _linear_params("projection", c_in, 2 * c_mid, norm_act.dtype, "linear", 0.0)
        w_g, b_g = _linear_params("gate", c_in, 2 * c_mid, norm_act.dtype, utils.final_init(gc), 1.0)
        w_pg4 = jnp.concatenate([w_p, w_g], axis=1)
        b_pg4 = jnp.concatenate([b_p, b_g], axis=0)
    else:
        norm_act = common_modules.LayerNorm(
            axis=[-1], create_scale=True, create_offset=True, name="layer_norm_input"
        )(left_act)
        w_lp, b_lp = _linear_params("left_projection", c_in, c_mid, norm_act.dtype, "linear", 0.0)
        w_rp, b_rp = _linear_params("right_projection", c_in, c_mid, norm_act.dtype, "linear", 0.0)
        w_lg, b_lg = _linear_params("left_gate", c_in, c_mid, norm_act.dtype, utils.final_init(gc), 1.0)
        w_rg, b_rg = _linear_params("right_gate", c_in, c_mid, norm_act.dtype, utils.final_init(gc), 1.0)
        w_pg4 = jnp.concatenate([w_lp, w_rp, w_lg, w_rg], axis=1)
        b_pg4 = jnp.concatenate([b_lp, b_rp, b_lg, b_rg], axis=0)

    left_2d = norm_act.reshape((n * n, c_in))
    if use_r2:
        pg4 = jnp.matmul(left_2d, w_pg4).reshape((n, n, 4 * c_mid))
        op4 = _metal_tri_mul_pg4_in if incoming else _metal_tri_mul_pg4_out
        act = op4(pg4, b_pg4, left_mask.astype(jnp.float32))
    else:
        pg4 = (jnp.matmul(left_2d, w_pg4) + b_pg4).reshape((n, n, 4 * c_mid))
        proj, gate = jnp.split(pg4, 2, axis=-1)
        op = _metal_tri_mul_in if incoming else _metal_tri_mul_out
        act = op(proj, gate, left_mask.astype(jnp.float32))

    if c.fuse_projection_weights:
        act = modules._layer_norm(axis=-1, name="center_norm")(act)
    else:
        act = common_modules.LayerNorm(
            axis=[-1], create_scale=True, create_offset=True, name="center_layer_norm"
        )(act)

    w_out, b_out = _linear_params("output_projection", c_mid, c_in, act.dtype, utils.final_init(gc), 0.0)
    w_go, b_go = _linear_params("gating_linear", c_in, c_in, norm_act.dtype, utils.final_init(gc), 1.0)
    out_2d = jnp.matmul(act.reshape((n * n, c_mid)), w_out) + b_out
    gate_2d = jnp.matmul(left_2d, w_go) + b_go
    return (out_2d * jax.nn.sigmoid(gate_2d)).reshape((n, n, c_in))


def metal_runtime_summary(fast_kernels: bool = True) -> dict:
    """Return structured Metal plugin/kernel metadata for campaign_metadata.json."""
    if not is_metal_backend():
        return {"backend": "non_metal"}
    ident = metal_plugin_identity()
    has_port = metal_plugin_has_portable()
    fk = bool(fast_kernels) and not _env_disabled("BC2_FAST_KERNELS")
    nax_ok = fk and nax_flash_attn_available()
    use_r2_nax = metal_plugin_has_r2_nax() and not _env_disabled("BC2_METAL_FLASH_QKVG")
    use_pg4 = metal_plugin_has_r2_portable() and not _env_disabled("BC2_METAL_TRI_MUL_PG4")
    budget_bytes = memory_budget_bytes()
    ceiling_bytes = system_memory_ceiling_bytes()
    return {
        "backend": "metal",
        "plugin": ident,
        "fast_kernels": fk,
        "threefry_ffi": bool(_is_threefry_registered()),
        "flash_triangle_attention": (
            ("nax_qkvg_d16_32" if use_r2_nax else "nax_d32")
            if nax_ok
            else "portable"
        ),
        "haiku_layernorm_ffi": bool(fk and has_port and not _env_disabled("BC2_METAL_HAIKU_LN")),
        "tri_mul_impl": (
            ("metal_pg4" if use_pg4 else "metal_v1")
            if (fk and has_port and not _env_disabled("BC2_METAL_TRI_MUL"))
            else "stock"
        ),
        "flat_transition": fk,
        "bilinear_opm": fk,
        "unchunked_max_len": metal_unchunked_max_len(fk),
        "governor_budget_gib": round(budget_bytes / float(1 << 30), 2) if budget_bytes else None,
        "system_ceiling_gib": round(ceiling_bytes / float(1 << 30), 2) if ceiling_bytes else None,
    }
