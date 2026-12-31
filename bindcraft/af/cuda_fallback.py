# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
# Governed by the Ariax Bio Source-Available License 1.2 (see LICENSE).
# Derived in part from FreeBindCraft CUDA acceleration utilities (Ariax Bio, LLC)
# for TurboCraft2, an independent accelerated fork derived from BindCraft2.


"""Qualified cuEquivariance and JAX attention for calls outside the native AF2 stages.

Keep the measured workspace limits and the forward/backward self-tests with
these third-party operations. No native kernels are registered here.
"""
from __future__ import annotations

import functools
import hashlib
import importlib.metadata
import json
import os
import re
import subprocess
import tempfile
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from bindcraft._engine import kernel_env
from bindcraft._engine.cuda import cuda_compute_capability, is_cuda_backend, preload_libraries
from bindcraft._gpu_env import private_tmp_cache_dir as _private_tmp_cache_dir, secure_writable_dir as _secure_writable_dir
from bindcraft._gpu_memory import effective_cuda_vram_gib, target_device

_FALSE_VALUES = frozenset({"0", "false", "f", "no", "n", "off"})
_TRUE_VALUES = frozenset({"1", "true", "t", "yes", "y", "on"})
_SELFTEST_SCHEMA_VERSION = "tc2_v3"

SM90_CUDNN_TRI_ATTN_ENV = "BC2_CUDA_SM90_CUDNN_TRI_ATTN"
# Conservative VRAM-gated unchunked length ceiling for Hopper SM90 cuDNN WGMMA
# triangle attention in `"auto"` mode. Calibrated from H100 80GB SXM/NVL live
# measurements (`+0.82 GiB` @ N=480, `+1.74 GiB` @ N=640, `+14.77 GiB` @ N=1280
# unchunked / `~+3.13 GiB` @ N=1280 chunk_b=256 -> 42.74 GiB JAX peak on 80 GB
# H100 SXM whose default 75% JAX budget is `59.74 GiB`).
CUDA_SM90_CUDNN_TRI_MAX_LEN_TIERS_GIB: tuple[tuple[float, int], ...] = (
    (16.0, 480),
    (22.0, 640),
    (42.0, 768),
    (56.0, 1280),
)
# Max fraction of effective VRAM budget permitted for the estimated O(B*H*S^2)
# BF16 cuDNN fmha_dbias workspace in `"auto"` mode (allows N=480/640 unchunked
# and N=1280 sb=256 on 80 GB H100 while blocking N=1280 unchunked +15.6 GiB).
_SM90_CUDNN_TRI_WORKSPACE_VRAM_FRAC = 0.20
# Forward-only validation allocates no backward dBias workspace; use a separate
# forward estimate cap allowing N=1280 unchunked on >=40 GiB Hopper GPUs.
_SM90_CUDNN_TRI_FWD_WORKSPACE_VRAM_FRAC = 0.15
_SM90_CUDNN_TRI_FWD_MIN_GIB_1280 = 40.0
# Preferred outer-batch chunk sizes for TriangleAttention-only chunking when
# unchunked backward dBias workspace exceeds the 0.20 * VRAM budget.
_SM90_CUDNN_TRI_CHUNK_B_LADDER: tuple[int, ...] = (256, 128)
# Minimum sequence length for SM90 cuDNN WGMMA triangle attention in `"auto"`
# mode. Live H100 NVL runs proved wins at N=480 (+10.87%), N=640 (+15.12%),
# N=1280 sb=256 (+40.21%), and N=1280 sb=None (+32.56%) with +0.00 GiB VRAM
# delta, while regressing -13.44% at N=192. Explicit `=1` keeps `n_qo >= 16`.
_SM90_CUDNN_TRI_ATTN_AUTO_MIN_N = 384

_CUEQ_SELFTEST_CACHE: dict[tuple[str, bool], bool] = {}
_CUEQ_ACTIVE_PAD_KV8: dict[str, bool] = {}

# Empirically calibrated allocator-capped GiB tiers for true O(N^2) cueq_tri_attn unchunking
# with the full 7-model AF2 pool (5 multimer + 2 monomer) + ProteinMPNN resident (~2.44 GiB),
# calibrated so `claimed(max_len) + 2.44 GiB <= 0.80 * min_gib` holds at every tier lower edge
# (preventing multi-compile ladder thrash into sb=32; executable_fits() still gates every shape):
#   < 9.25 GiB -> 384 (8-12 GB cards / tight multi-worker shares)
#   9.25..10.25 -> 416
#   10.25..11.25 -> 448 (shared 16 GB / 14 GB)
#   11.25..12.25 -> 480 (physical 16 GB cards; ~11.94-11.99 GiB budget; N=480 sum=8.74 <= 9.55 GiB;
#                        N=512 fits cleanly at sb=256 in 1 compile, sum=9.39 <= 9.55 GiB)
#   12.25..13.5 -> 512
#   13.5..14.5 -> 544
#   14.5..16.0 -> 576 (20 GB / shared 24 GB)
#   16.0..17.0 -> 608
#   17.0..22.0 -> 640 (physical 24 GB cards; ~17.6-17.99 GiB budget; N=544..640 all fit in 1 compile,
#                      N=640 sum=13.35 <= 14.39 GiB, real NVML peak 14.72 GiB)
#   22.0..42.0 -> 768 (32-48 GB cards; measured N=768 peak ~17.49 GiB)
#   >= 42.0    -> 1024 (64-96+ GB cards; measured N=1024 peak ~29.63 GiB)
CUDA_UNCHUNKED_TIERS_GIB: tuple[tuple[float, int], ...] = (
    (9.25, 416),
    (10.25, 448),
    (11.25, 480),
    (12.25, 512),
    (13.5, 544),
    (14.5, 576),
    (16.0, 608),
    (17.0, 640),
    (22.0, 768),
    (32.0, 896),
    (33.5, 960),
    (42.0, 1024),
    (64.0, 1280),
)

# Forward-only AF2 validation (`predict()`) holds no backward activation checkpoints
# (~1.4 GiB claimed at N=640), allowing higher VRAM-gated unchunked ceilings while
# still staying bounded on 8-12 GB cards and tight multi-worker shares.
CUDA_INFERENCE_UNCHUNKED_TIERS_GIB: tuple[tuple[float, int], ...] = (
    (8.0, 512),
    (10.5, 640),
    (14.5, 768),
    (22.0, 1024),
    (64.0, 1280),
)


def _env_disabled(name: str) -> bool:
    return kernel_env(name, "1").strip().lower() in _FALSE_VALUES


def _pkg_version(pkg: str) -> str | None:
    try:
        return importlib.metadata.version(pkg)
    except Exception:
        return None


def installed_cuda_major():
    from bindcraft._engine import cuda
    if cuda.cuda_env is not None:
        return cuda.cuda_env.installed_cuda_major()
    for mod, major in (("jax_plugins.xla_cuda13", 13), ("jax_plugins.xla_cuda12", 12)):
        try:
            if importlib.util.find_spec(mod) is not None:
                return major
        except Exception:
            pass
    for pkg, major in (("jax-cuda13-plugin", 13), ("nvidia-cuda-runtime-cu13", 13), ("jax-cuda12-plugin", 12), ("nvidia-cuda-runtime-cu12", 12)):
        if _pkg_version(pkg):
            return major
    return None


def installed_cueq_ops_jax_version() -> tuple[str, str]:
    """Return (package_tag, version) matching the active CUDA major when available."""
    preferred = installed_cuda_major()
    order = (preferred, 13 if preferred == 12 else 12) if preferred in (12, 13) else (13, 12)
    for major in order:
        pkg = f"cuequivariance-ops-jax-cu{major}"
        ver = _pkg_version(pkg)
        if ver:
            return f"cu{major}", ver
    return "none", "none"


def _nvidia_driver_version() -> str | None:
    try:
        with open("/proc/driver/nvidia/version", "r", encoding="utf-8") as fh:
            text = fh.read()
        match = re.search(r"Kernel Module\s+(\d+(?:\.\d+)+)", text)
        if match:
            return match.group(1)
    except OSError:
        pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out.splitlines()[0].strip() if out else None
    except Exception:
        return None


def cuda_device_info() -> dict:
    """Return metadata for the active CUDA GPU and installed cuEquivariance runtime."""
    major = installed_cuda_major()
    ops_tag, ops_ver = installed_cueq_ops_jax_version()
    core_pkg = f"cuequivariance-ops-cu{major}" if major in (12, 13) else "cuequivariance-ops-cu12"
    info = {
        "is_cuda": is_cuda_backend(),
        "cuda_major": major,
        "device_kind": None,
        "compute_capability": None,
        "driver_version": _nvidia_driver_version(),
        "jax_version": _pkg_version("jax"),
        "jaxlib_version": _pkg_version("jaxlib"),
        "cueq_version": _pkg_version("cuequivariance-jax"),
        "cueq_ops_core_version": _pkg_version(core_pkg),
        "cueq_ops_jax_tag": ops_tag,
        "cueq_ops_jax_version": None if ops_ver == "none" else ops_ver,
    }
    if info["is_cuda"]:
        try:
            d0 = target_device()
            if d0 is not None:
                info["device_kind"] = getattr(d0, "device_kind", None)
            cc = cuda_compute_capability()
            if cc != (0, 0):
                info["compute_capability"] = f"{cc[0]}.{cc[1]}"
        except Exception:
            pass
    return info


def recommended_cuda_unchunked_max_len(
    effective_vram_gib: float | None = None,
    *,
    is_inference: bool = False,
) -> int:
    """Choose unchunked length ceiling for true O(N^2) cueq_tri_attn by VRAM budget."""
    override = kernel_env("BC2_CUDA_MAX_UNCHUNKED_LEN", "").strip()
    if override:
        try:
            return max(384, int(override))
        except ValueError:
            pass
    gib = effective_cuda_vram_gib() if effective_vram_gib is None else float(effective_vram_gib)
    if gib <= 0.0:
        return 384
    tiers = CUDA_INFERENCE_UNCHUNKED_TIERS_GIB if is_inference else CUDA_UNCHUNKED_TIERS_GIB
    cap = 384
    for min_gib, max_len in tiers:
        if gib >= min_gib:
            cap = max_len
    return cap


def _pad_kv_multiple8(k, v, mask, bias):
    """Pad S_kv to a multiple of 8 with mask=False for SM100f (cc 10.x) kernels."""
    s_kv = int(k.shape[3])
    rem = s_kv % 8
    if rem == 0:
        return k, v, mask, bias
    pad = 8 - rem
    k = jnp.pad(k, ((0, 0), (0, 0), (0, 0), (0, pad), (0, 0)))
    v = jnp.pad(v, ((0, 0), (0, 0), (0, 0), (0, pad), (0, 0)))
    mask = jnp.pad(mask, ((0, 0), (0, 0), (0, 0), (0, 0), (0, pad)), constant_values=False)
    bias = jnp.pad(bias, ((0, 0), (0, 0), (0, 0), (0, 0), (0, pad)))
    return k, v, mask, bias


def _cos_sim(a, b) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def _numpy_tri_attn_ref(q_np, k_np, v_np, b_np, mask_np, scale: float, w_loss):
    """Pure-NumPy float64 reference forward + analytic backward for triangle attention."""
    qf = np.asarray(q_np, dtype=np.float64)
    kf = np.asarray(k_np, dtype=np.float64)
    vf = np.asarray(v_np, dtype=np.float64)
    bf = np.asarray(b_np, dtype=np.float64)
    mf = np.asarray(mask_np, dtype=bool)
    wf = np.asarray(w_loss, dtype=np.float64)

    has_valid = np.any(mf, axis=-1, keepdims=True)
    logits = np.einsum("nhqd,nhkd->nhqk", qf * scale, kf) + bf
    logits = np.where(mf, logits, -1e9)
    m = np.max(logits, axis=-1, keepdims=True)
    e = np.exp(logits - m)
    p = e / np.sum(e, axis=-1, keepdims=True)
    out = np.where(has_valid, np.einsum("nhqk,nhkd->nhqd", p, vf), 0.0)

    dout = np.where(has_valid, wf, 0.0)
    loss = float(np.sum(out * wf))
    dv = np.einsum("nhqk,nhqd->nhkd", p, dout)
    dp = np.einsum("nhqd,nhkd->nhqk", dout, vf)
    ds = p * (dp - np.sum(p * dp, axis=-1, keepdims=True))
    ds = np.where(mf, ds, 0.0)
    dq = np.einsum("nhqk,nhkd->nhqd", ds, kf) * scale
    dk = np.einsum("nhqk,nhqd->nhkd", ds, qf) * scale
    db = np.sum(ds, axis=0, keepdims=True)
    return loss, out, (dq, dk, dv, db)


def _selftest_cache_dir() -> str | None:
    if _env_disabled("JAX_ENABLE_COMPILATION_CACHE") or _env_disabled("BC2_CUDA_SELFTEST_CACHE"):
        return None
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = xdg if xdg else os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "turbocraft2", f"cuda_selftest_{_SELFTEST_SCHEMA_VERSION}")


def _selftest_fingerprint(
    backend_name: str,
    pad_kv8: bool = False,
    *,
    extra: dict[str, object] | None = None,
) -> str:
    info = cuda_device_info()
    major = info.get("cuda_major")
    cu_suffix = f"cu{major}" if major in (12, 13) else "cu12"
    key: dict[str, object] = {
        "schema": _SELFTEST_SCHEMA_VERSION,
        "backend": backend_name,
        "cuda_major": major,
        "pad_kv8": bool(pad_kv8),
        "device_key": _active_cuda_device_key(),
        "device_kind": info.get("device_kind"),
        "cc": info.get("compute_capability"),
        "driver": info.get("driver_version"),
        "jax": info.get("jax_version"),
        "jaxlib": info.get("jaxlib_version"),
        "jax_cuda_plugin": _pkg_version(f"jax-cuda{major}-plugin") if major else None,
        "nvrtc": _pkg_version(f"nvidia-cuda-nvrtc-{cu_suffix}") or _pkg_version("nvidia-cuda-nvrtc"),
        "cudnn": _pkg_version(f"nvidia-cudnn-{cu_suffix}") or _pkg_version("nvidia-cudnn"),
        "cueq": _pkg_version("cuequivariance"),
        "cueq_jax": info.get("cueq_version"),
        "cueq_ops_core": info.get("cueq_ops_core_version"),
        "cueq_ops_jax": info.get("cueq_ops_jax_version"),
    }
    if extra:
        key.update(extra)
    return json.dumps(key, sort_keys=True)


def _selftest_entry_path(fp: str) -> str | None:
    cache_dir = _selftest_cache_dir()
    if not cache_dir:
        return None
    digest = hashlib.sha256(fp.encode("utf-8")).hexdigest()[:24]
    return os.path.join(cache_dir, f"{digest}.json")


def _read_cached_selftest(fp: str) -> bool | None:
    path = _selftest_entry_path(fp)
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and data.get("fingerprint") == fp and isinstance(data.get("passed"), bool):
            return bool(data["passed"])
    except Exception:
        pass
    return None


def _write_cached_selftest(fp: str, passed: bool) -> None:
    path = _selftest_entry_path(fp)
    if not path:
        return
    try:
        cache_dir = os.path.dirname(path)
        os.makedirs(cache_dir, mode=0o700, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=cache_dir, prefix=".selftest_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump({"fingerprint": fp, "passed": bool(passed)}, fh, indent=2, sort_keys=True)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
    except Exception:
        pass


def _cueq_triangle_attention_guarded(cuex, q, k, v, tri_bias, tri_mask, scale: float, pad_kv8: bool):
    """Run cuex.triangle_attention with exact all-masked-row guard and optional SM100f pad_kv8.

    Shapes:
      q, k, v: [1, B, H, S, D]
      tri_bias: [1, 1, H, S, S]
      tri_mask: [1, B, 1, 1, S] bool
    Guarding all-False rows with a single safe dummy key column + output zero-masking
    ensures finite LSE and exact 0 cotangent entering backward even when downstream passes
    nonzero cotangents on dead/padded rows (preventing NaN/dBias leakage into live rows).
    """
    has_valid = jnp.any(tri_mask, axis=-1, keepdims=True)  # [1, B, 1, 1, 1]
    fallback_col0 = jnp.zeros((1, 1, 1, 1, tri_mask.shape[-1]), dtype=jnp.bool_).at[..., 0].set(True)
    safe_mask = jnp.where(has_valid, tri_mask, fallback_col0)
    if pad_kv8:
        tri_bias = tri_bias.astype(q.dtype)
        k, v, safe_mask, tri_bias = _pad_kv_multiple8(k, v, safe_mask, tri_bias)
    out, _, _ = cuex.triangle_attention(q, k, v, tri_bias, safe_mask, scale=scale)
    return jnp.where(has_valid, out, jnp.zeros((), dtype=out.dtype))


def _active_cuda_device_key() -> str:
    try:
        d0 = target_device()
        if d0 is None:
            return "cuda:0"
        return f"{getattr(d0, 'device_kind', 'cuda')}:{getattr(d0, 'id', 0)}"
    except Exception:
        return "cuda:0"


def _run_cueq_selftest_variant(cuex, pad_kv8: bool) -> tuple[bool, str]:
    rng = np.random.default_rng(0)
    s_len = 19  # odd length exercises non-multiple-of-8 & SM100f padding
    n_rows = 3
    n_valid = 2
    n_heads = 4
    mask_np = np.ones((1, n_rows, 1, 1, s_len), dtype=bool)
    mask_np[:, 1, :, :, s_len - 4 :] = False  # partially masked row
    mask_np[:, n_valid:, :, :, :] = False     # fully dead all-masked row
    mask_j = jnp.asarray(mask_np)

    for d_head in (32, 16):
        scale = float(d_head) ** (-0.5)
        q_j = jnp.asarray(rng.standard_normal((1, n_rows, n_heads, s_len, d_head)) * 0.2, dtype=jnp.bfloat16)
        k_j = jnp.asarray(rng.standard_normal((1, n_rows, n_heads, s_len, d_head)) * 0.2, dtype=jnp.bfloat16)
        v_j = jnp.asarray(rng.standard_normal((1, n_rows, n_heads, s_len, d_head)) * 0.2, dtype=jnp.bfloat16)
        b_j = jnp.asarray(rng.standard_normal((1, 1, n_heads, s_len, s_len)) * 0.1, dtype=jnp.bfloat16)
        # Nonzero cotangent on BOTH live and dead rows to validate dead-row isolation!
        w_np = rng.standard_normal((n_rows, n_heads, s_len, d_head)).astype(np.float32) * 0.5
        w_j = jnp.asarray(w_np[None, ...], dtype=jnp.float32)

        def _loss_fn(qq, kk, vv, bb):
            out = _cueq_triangle_attention_guarded(cuex, qq, kk, vv, bb, mask_j, scale, pad_kv8)
            return jnp.sum(out.astype(jnp.float32) * w_j), out

        (y, full_out), grads = jax.jit(
            jax.value_and_grad(_loss_fn, argnums=(0, 1, 2, 3), has_aux=True)
        )(q_j, k_j, v_j, b_j)

        ref_y, ref_out, ref_grads = _numpy_tri_attn_ref(
            np.asarray(q_j[0], dtype=np.float32),
            np.asarray(k_j[0], dtype=np.float32),
            np.asarray(v_j[0], dtype=np.float32),
            np.asarray(b_j[0], dtype=np.float32),
            mask_np[0],
            scale=scale,
            w_loss=w_np,
        )
        y_val = float(y)
        max_abs_err = float(np.max(np.abs(np.asarray(full_out[0], dtype=np.float32) - ref_out)))
        out_finite = bool(jnp.all(jnp.isfinite(full_out)))
        grad_finite = all(bool(jnp.all(jnp.isfinite(g))) for g in grads)
        dead_zero = float(np.max(np.abs(np.asarray(full_out[0, n_valid:], dtype=np.float32)))) == 0.0
        grad_cos = [_cos_sim(np.asarray(g[0], dtype=np.float32), rg) for g, rg in zip(grads, ref_grads)]
        case_ok = (
            bool(jnp.isfinite(y))
            and out_finite
            and grad_finite
            and dead_zero
            and max_abs_err <= 5e-2
            and abs(y_val - ref_y) <= max(2e-2, 5e-2 * abs(ref_y))
            and all(c > 0.995 for c in grad_cos)
        )
        if not case_ok:
            return False, (
                f"pad_kv8={pad_kv8} d_head={d_head} y={y_val:.4f} ref_y={ref_y:.4f} max_abs_err={max_abs_err:.4e} "
                f"out_finite={out_finite} grad_finite={grad_finite} dead_zero={dead_zero} "
                f"grad_cos={[round(c, 5) for c in grad_cos]}"
            )
    return True, ""


def cueq_tri_attn_available() -> bool:
    """Return True if cuEquivariance 0.14+ CUDA triangle_attention passed fwd+bwd self-test."""
    from bindcraft._engine import enabled as _engine_enabled
    if not _engine_enabled("cuda") or _env_disabled("BC2_CUDA_FLASH_ATTN") or not is_cuda_backend():
        return False

    dev_key = _active_cuda_device_key()
    cc = cuda_compute_capability()
    # Volta (sm_70) and Turing (sm_75) lack BF16 FlashAttention support.
    if cc[0] > 0 and cc[0] < 8:
        return False
    initial_pad_kv8 = cc[0] == 10
    cache_key = (dev_key, initial_pad_kv8)
    if cache_key in _CUEQ_SELFTEST_CACHE:
        return _CUEQ_SELFTEST_CACHE[cache_key]

    try:
        preload_libraries()
        import cuequivariance_jax as cuex
        from cuequivariance_jax.triangle import _triangle_attention as ta_mod

        if not getattr(ta_mod, "HAS_CUE_OPS_JAX", False):
            _CUEQ_SELFTEST_CACHE[cache_key] = False
            return False

        candidates = (True,) if initial_pad_kv8 else (False, True)
        fail_diag = ""
        for pad_kv8 in candidates:
            fp = _selftest_fingerprint("cueq_tri_attn", pad_kv8)
            if _read_cached_selftest(fp) is True:
                _CUEQ_ACTIVE_PAD_KV8[dev_key] = pad_kv8
                _CUEQ_SELFTEST_CACHE[cache_key] = True
                return True
            with jax.ensure_compile_time_eval():
                try:
                    ok, diag = _run_cueq_selftest_variant(cuex, pad_kv8)
                except Exception as exc:
                    ok, diag = False, f"pad_kv8={pad_kv8} exc={exc!r}"
            if ok:
                _write_cached_selftest(fp, True)
                _CUEQ_ACTIVE_PAD_KV8[dev_key] = pad_kv8
                _CUEQ_SELFTEST_CACHE[cache_key] = True
                return True
            fail_diag = diag

        _CUEQ_SELFTEST_CACHE[cache_key] = False
        warnings.warn(
            f"cuEquivariance CUDA triangle_attention self-test failed ({fail_diag}); "
            "falling back to cuDNN/stock attention.",
            RuntimeWarning,
        )
    except Exception as exc:
        warnings.warn(
            f"cuEquivariance CUDA triangle_attention unavailable ({exc!r}); "
            "falling back to cuDNN/stock attention.",
            RuntimeWarning,
        )
        _CUEQ_SELFTEST_CACHE[cache_key] = False
    return False


def _cudnn_sm90_tri_attn_raw(q, k, v, tri_bias, kvl, *, scale: float, implementation: str):
    return jax.nn.dot_product_attention(
        q,
        k,
        v,
        bias=tri_bias,
        key_value_seq_lengths=kvl,
        scale=scale,
        implementation=implementation,
    )


@functools.lru_cache(maxsize=16)
def _make_sm90_cudnn_tri_attn_op(scale: float, implementation: str):
    """Build a custom_vjp + sequential_vmap wrapper around cuDNN SDPA tri-attention.

    Unbatched calls invoke ``dot_product_attention`` exactly once in forward and
    once in backward (saving the VJP closure rather than recomputing forward).
    Under ``jax.vmap``, ``sequential_vmap`` peels the vmap axis(es) lane-by-lane so
    JAX 0.11's cuDNN batcher never fails reshaping ``(T, 1, H, S, S)`` to
    ``(T*B, H, S, S)`` or tiles a shared ``(1, H, S, S)`` bias across ``T*B``,
    preserving exact ``(T, 1, H, S, S)`` dBias and zero cross-lane leakage.
    """
    from jax import custom_batching

    @custom_batching.sequential_vmap
    def _fwd_only(q, k, v, tri_bias, kvl):
        return _cudnn_sm90_tri_attn_raw(
            q, k, v, tri_bias, kvl, scale=scale, implementation=implementation
        )

    @custom_batching.sequential_vmap
    def _vjp_fwd(q, k, v, tri_bias, kvl):
        return jax.vjp(
            lambda qq, kk, vv, bb: _cudnn_sm90_tri_attn_raw(
                qq, kk, vv, bb, kvl, scale=scale, implementation=implementation
            ),
            q,
            k,
            v,
            tri_bias,
        )

    @custom_batching.sequential_vmap
    def _vjp_bwd(vjp_fn, dout):
        dq, dk, dv, db = vjp_fn(dout)
        return (dq, dk, dv, db, None)

    @jax.custom_vjp
    def _op(q, k, v, tri_bias, kvl):
        return _fwd_only(q, k, v, tri_bias, kvl)

    _op.defvjp(_vjp_fwd, _vjp_bwd)
    return _op


def sm90_cudnn_tri_attn_mode() -> str:
    """Resolve ``BC2_CUDA_SM90_CUDNN_TRI_ATTN`` into ``'0'``, ``'1'``, or ``'auto'`` (default ``'auto'``)."""
    raw = kernel_env(SM90_CUDNN_TRI_ATTN_ENV, "auto").strip().lower()
    if not raw or raw == "auto":
        return "auto"
    if raw in _FALSE_VALUES:
        return "0"
    if raw in _TRUE_VALUES:
        return "1"
    warnings.warn(
        f"Unknown {SM90_CUDNN_TRI_ATTN_ENV}={raw!r}; falling back to '0'.",
        RuntimeWarning,
    )
    return "0"


def sm90_cudnn_tri_attn_max_len(
    effective_vram_gib: float | None = None,
    *,
    validation_mode: bool = False,
) -> int:
    """Return VRAM-gated max sequence length for SM90 cuDNN triangle attention in ``'auto'`` mode."""
    gib = effective_cuda_vram_gib() if effective_vram_gib is None else float(effective_vram_gib)
    if gib <= 0.0:
        return 0
    cap = 0
    for min_gib, max_len in CUDA_SM90_CUDNN_TRI_MAX_LEN_TIERS_GIB:
        if gib >= min_gib:
            cap = max_len
    if validation_mode and gib >= _SM90_CUDNN_TRI_FWD_MIN_GIB_1280:
        cap = max(cap, 1280)
    return cap


def sm90_cudnn_tri_attn_fits_vram(
    bsz: int,
    num_head: int,
    n_qo: int,
    n_kv: int,
    *,
    effective_vram_gib: float | None = None,
    validation_mode: bool = False,
) -> bool:
    """Return True if the estimated cuDNN SDPA workspace fits the VRAM budget.

    Backward/training runs budget the BF16 ``fmha_dbias`` workspace
    (``B * H * n_qo * n_kv * 2`` bytes <= ``0.20 * vram``). Forward-only
    validation runs allocate no backward ``dBias`` buffer and instead apply a
    dedicated forward budget (``0.25x`` conservative scratch <= ``0.15 * vram``,
    allowing ``N=1280`` unchunked on ``>=40 GiB`` GPUs).
    """
    gib = effective_cuda_vram_gib() if effective_vram_gib is None else float(effective_vram_gib)
    if gib <= 0.0:
        return False
    if max(int(n_qo), int(n_kv)) > sm90_cudnn_tri_attn_max_len(gib, validation_mode=validation_mode):
        return False
    if validation_mode:
        extra_gib_fwd = (float(bsz) * float(num_head) * float(n_qo) * float(n_kv) * 0.5) / (1024.0 ** 3)
        return extra_gib_fwd <= _SM90_CUDNN_TRI_FWD_WORKSPACE_VRAM_FRAC * gib
    extra_gib = (float(bsz) * float(num_head) * float(n_qo) * float(n_kv) * 2.0) / (1024.0 ** 3)
    return extra_gib <= _SM90_CUDNN_TRI_WORKSPACE_VRAM_FRAC * gib


def resolve_sm90_cudnn_tri_attn_chunk_b(
    bsz: int,
    num_head: int,
    n_qo: int,
    n_kv: int,
    *,
    validation_mode: bool = False,
    effective_vram_gib: float | None = None,
) -> int | None:
    """Return outer-batch chunk size for SM90 cuDNN ``TriangleAttention``.

    Returns:
      - ``None`` when ``(bsz, num_head, n_qo, n_kv)`` fits unchunked.
      - ``256`` or ``128`` when outer-batch chunking fits within the VRAM budget
        (keeping ``TriMul``, ``PairTransition``, and projections unchunked).
      - ``0`` when even ``chunk_b=128`` does not fit (caller should fall back to ``cuex``).
    """
    gib = effective_cuda_vram_gib() if effective_vram_gib is None else float(effective_vram_gib)
    if gib <= 0.0:
        return 0
    if sm90_cudnn_tri_attn_fits_vram(
        bsz, num_head, n_qo, n_kv, effective_vram_gib=gib, validation_mode=validation_mode
    ):
        return None
    if max(int(n_qo), int(n_kv)) > sm90_cudnn_tri_attn_max_len(gib, validation_mode=validation_mode):
        return 0
    for chunk_b in _SM90_CUDNN_TRI_CHUNK_B_LADDER:
        if chunk_b < int(bsz) and sm90_cudnn_tri_attn_fits_vram(
            chunk_b, num_head, n_qo, n_kv, effective_vram_gib=gib, validation_mode=validation_mode
        ):
            return chunk_b
    return 0


def _host_valid_mask(mask, *, is_additive_bias: bool = False) -> np.ndarray | None:
    """Convert a non-tracer 1D/2D host mask array to bool, or return None if invalid."""
    if mask is None or isinstance(mask, jax.core.Tracer):
        return None
    try:
        arr = np.asarray(mask)
    except Exception:
        return None
    if arr.ndim not in (1, 2) or arr.size == 0:
        return None
    if arr.dtype == np.bool_:
        return arr
    if np.issubdtype(arr.dtype, np.number):
        if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
            return None
        threshold = -1e4 if is_additive_bias else 0
        return arr > threshold
    return None


def is_contiguous_prefix_mask(mask, *, is_additive_bias: bool = False) -> bool:
    """Host-side check that a 1D seq_mask or 2D pair_mask has only contiguous right-padded prefixes.

    Returns ``False`` on JAX tracers, empty/non-1D/2D inputs, non-finite values, or
    any interior gap (``False`` followed by ``True``). For 2D masks, checks both
    rows and columns so both ``per_row`` and ``per_column`` TriangleAttention are
    guaranteed gap-free. Intended to be called once on static host/packing arrays
    (never per step inside ``jit``).
    """
    valid = _host_valid_mask(mask, is_additive_bias=is_additive_bias)
    if valid is None:
        return False
    # True iff there is never a False immediately followed by a True along the axis.
    if valid.ndim == 1:
        return bool(valid.shape[0] <= 1 or np.all(valid[:-1] | ~valid[1:]))
    rows_ok = valid.shape[1] <= 1 or bool(np.all(valid[:, :-1] | ~valid[:, 1:]))
    cols_ok = valid.shape[0] <= 1 or bool(np.all(valid[:-1, :] | ~valid[1:, :]))
    return rows_ok and cols_ok


def analyze_prefix_or_kv_perm(
    mask,
    *,
    is_additive_bias: bool = False,
) -> tuple[bool, bool, np.ndarray | None]:
    """Classify a 1D seq_mask (or 2D pair_mask) for SM90 cuDNN triangle attention.

    Returns ``(is_contiguous_prefix, needs_kv_perm, kv_perm_int32_or_none)``:
      - Contiguous right-padded prefix: ``(True, False, None)`` (zero-gather fast path).
      - 1D mask with interior gap(s): ``(False, True, perm)`` where
        ``perm = concat(live_indices, pad_indices)`` is a stable ``int32[S]`` bijection
        (relative order preserved within live and padded groups).
      - Non-factorizable 2D gap mask, tracer, empty, non-finite, or wrong rank:
        ``(False, False, None)``.
    """
    valid = _host_valid_mask(mask, is_additive_bias=is_additive_bias)
    if valid is None:
        return False, False, None
    if valid.ndim == 2:
        rows_ok = valid.shape[1] <= 1 or bool(np.all(valid[:, :-1] | ~valid[:, 1:]))
        cols_ok = valid.shape[0] <= 1 or bool(np.all(valid[:-1, :] | ~valid[1:, :]))
        if rows_ok and cols_ok:
            return True, False, None
        return False, False, None
    if valid.shape[0] <= 1 or bool(np.all(valid[:-1] | ~valid[1:])):
        return True, False, None
    live_idx = np.flatnonzero(valid).astype(np.int32)
    pad_idx = np.flatnonzero(~valid).astype(np.int32)
    return False, True, np.concatenate([live_idx, pad_idx], axis=0)


def _resolve_sm90_cudnn_tri_attn_decision(
    attn_module,
    q_data,
    bias,
    nonbatched_bias,
    *,
    bsz: int,
    n_qo: int,
    n_kv: int,
    num_head: int,
    kd: int,
    requested_backend: str,
    effective_vram_gib: float | None = None,
    kv_perm=None,
    allow_batch_chunk: bool = False,
    validation_mode: bool | None = None,
) -> tuple[bool, int | None]:
    """Atomically resolve ``(use_sm90, batch_chunk)`` with a single live VRAM query.

    Preserves ``chunk_b == 0`` strictly as ``(False, None)`` so callers fall back to ``cuex``
    rather than dispatching unchunked.
    """
    mode = sm90_cudnn_tri_attn_mode()
    if mode == "0":
        return False, None
    if requested_backend in ("stock", "chunked"):
        return False, None
    has_prefix = bool(attn_module.global_config.get("contiguous_prefix_mask", False))
    has_kv_perm = (
        kv_perm is not None
        and bool(attn_module.global_config.get("tri_attn_kv_perm_enabled", True))
        and getattr(kv_perm, "ndim", None) == 1
        and int(kv_perm.shape[0]) == n_kv
        and jnp.issubdtype(kv_perm.dtype, jnp.integer)
    )
    if not (has_prefix or has_kv_perm):
        return False, None
    if nonbatched_bias is None or q_data.dtype not in (jnp.bfloat16, jnp.float16):
        return False, None
    if not (
        bsz >= 32
        and n_qo == n_kv
        and n_qo >= 16
        and (n_qo % 8 == 0)
        and kd in (16, 32)
        and bias.ndim == 4
        and bias.shape[1] == 1
        and bias.shape[2] == 1
        and bias.shape[3] == n_kv
        and (bias.shape[0] == bsz or bias.shape[0] == 1)
        and nonbatched_bias.ndim == 3
        and nonbatched_bias.shape == (num_head, n_qo, n_kv)
    ):
        return False, None
    cc = cuda_compute_capability()
    if mode == "auto":
        if cc != (9, 0) or n_qo < _SM90_CUDNN_TRI_ATTN_AUTO_MIN_N:
            return False, None
        is_val = (
            bool(attn_module.global_config.get("validation_mode", False))
            if validation_mode is None
            else bool(validation_mode)
        )
        gib = effective_cuda_vram_gib() if effective_vram_gib is None else float(effective_vram_gib)
        if allow_batch_chunk:
            resolved_chunk = resolve_sm90_cudnn_tri_attn_chunk_b(
                bsz,
                num_head,
                n_qo,
                n_kv,
                validation_mode=is_val,
                effective_vram_gib=gib,
            )
            if resolved_chunk == 0:
                return False, None
            return True, (None if resolved_chunk is None else int(resolved_chunk))
        fits = sm90_cudnn_tri_attn_fits_vram(
            bsz,
            num_head,
            n_qo,
            n_kv,
            effective_vram_gib=gib,
            validation_mode=is_val,
        )
        return fits, None
    # Explicit "1": allow Hopper/Blackwell/Ampere (and unknown cc=(0, 0) in mocked tests),
    # blocking Volta/Turing (sm_70/sm_75) which lack BF16 FlashAttention support.
    if cc[0] > 0 and cc[0] < 8:
        return False, None
    return True, None


def _cudnn_sm90_triangle_attention_guarded(
    q,
    k,
    v,
    tri_bias,
    tri_mask,
    *,
    scale: float,
    implementation: str = "cudnn",
    batch_chunk: int | None = None,
):
    """Run cuDNN SDPA triangle attention using ``key_value_seq_lengths`` only (no bool mask).

    Shapes:
      q, k, v: ``(B, S, H, D)`` (BTNH layout; zero transposes vs packed QKVG GEMM)
      tri_bias: ``(1, H, S, S)`` (broadcast across B so dBias reduces over B only)
      tri_mask: ``(B, S)`` bool, guaranteed contiguous right-padded prefix per row

    Dead (all-False) rows use safe dummy ``kv_len=1`` plus output zero-masking on
    ``has_valid`` so forward produces exact 0.0 and backward receives exact 0.0
    cotangent (preventing NaN and ensuring exact 0.0 dBias contribution from dead rows).

    When ``batch_chunk`` is set (``0 < batch_chunk < B``), shards only the outer
    batch axis ``B`` via ``jax.lax.scan`` (plus a remainder call if ``B % batch_chunk != 0``)
    so peak ``fmha_dbias`` workspace scales as ``batch_chunk`` while surrounding
    projections, ``TriMul``, and ``PairTransition`` remain unchunked.
    """
    if tri_bias.dtype != q.dtype:
        tri_bias = tri_bias.astype(q.dtype)
    mask_b = jnp.asarray(tri_mask, dtype=jnp.bool_)
    op = _make_sm90_cudnn_tri_attn_op(float(scale), str(implementation))
    bsz = int(q.shape[0])

    def _run_chunk(qc, kc, vc, mc):
        has_valid = jnp.any(mc, axis=-1)  # (chunk,)
        kvl = jnp.where(has_valid, jnp.sum(mc, axis=-1, dtype=jnp.int32), jnp.int32(1))
        oc = op(qc, kc, vc, tri_bias, kvl)
        return jnp.where(has_valid[:, None, None, None], oc, jnp.zeros((), dtype=oc.dtype))

    if batch_chunk is None or int(batch_chunk) <= 0 or int(batch_chunk) >= bsz:
        return _run_chunk(q, k, v, mask_b)

    chunk = int(batch_chunk)
    n_full = bsz // chunk
    rem = bsz - n_full * chunk
    outs = []
    if n_full > 0:
        full_len = n_full * chunk
        q_c = q[:full_len].reshape((n_full, chunk, *q.shape[1:]))
        k_c = k[:full_len].reshape((n_full, chunk, *k.shape[1:]))
        v_c = v[:full_len].reshape((n_full, chunk, *v.shape[1:]))
        m_c = mask_b[:full_len].reshape((n_full, chunk, *mask_b.shape[1:]))

        def _scan_body(carry, xs):
            return carry, _run_chunk(*xs)

        _, out_full = jax.lax.scan(_scan_body, None, (q_c, k_c, v_c, m_c))
        outs.append(out_full.reshape((full_len, *out_full.shape[2:])))
    if rem > 0:
        outs.append(
            _run_chunk(
                q[n_full * chunk :],
                k[n_full * chunk :],
                v[n_full * chunk :],
                mask_b[n_full * chunk :],
            )
        )
    return outs[0] if len(outs) == 1 else jnp.concatenate(outs, axis=0)


def cuda_attention_forward(attn_module, q_data, m_data, bias, nonbatched_bias=None, *, kv_perm=None):
    """Fused QKVG + Tier-1 cuEquivariance Flash Triangle Attention + flat-2D output GEMM.

    Returns None when the call should fall through to stock Attention.__call__
    (e.g., Template cross-attention where q_data is not m_data or gating=False).
    """
    if not is_cuda_backend():
        return None
    if not (q_data is m_data and attn_module.config.gating):
        return None
    if q_data.ndim != 3 or q_data.dtype not in (jnp.bfloat16, jnp.float16):
        return None

    key_dim = attn_module.config.get("key_dim", int(q_data.shape[-1]))
    value_dim = attn_module.config.get("value_dim", int(m_data.shape[-1]))
    num_head = attn_module.config.num_head
    if key_dim % num_head != 0 or value_dim % num_head != 0:
        return None
    kd = key_dim // num_head
    vd = value_dim // num_head
    if kd != vd:
        return None

    import haiku as hk
    from bindcraft.af import accel
    from bindcraft.af.alphafold.model.modules import glorot_uniform

    bsz, n_qo, c_in = int(q_data.shape[0]), int(q_data.shape[1]), int(q_data.shape[2])
    n_kv = int(m_data.shape[1])

    q_weights = hk.get_parameter("query_w", shape=(c_in, num_head, kd), dtype=q_data.dtype, init=glorot_uniform())
    k_weights = hk.get_parameter("key_w", shape=(c_in, num_head, kd), dtype=q_data.dtype, init=glorot_uniform())
    v_weights = hk.get_parameter("value_w", shape=(c_in, num_head, vd), dtype=q_data.dtype, init=glorot_uniform())
    gating_weights = hk.get_parameter(
        "gating_w", shape=(c_in, num_head, vd), dtype=q_data.dtype, init=hk.initializers.Constant(0.0)
    )
    gating_bias = hk.get_parameter(
        "gating_b", shape=(num_head, vd), dtype=q_data.dtype, init=hk.initializers.Constant(1.0)
    )

    requested_backend = attn_module.global_config.get("attention_backend", "stock")
    # Respect explicit fallback/reference attention routes ('chunked' during OOM recovery or 'stock').
    allow_native_tri = requested_backend not in ("stock", "chunked")
    scale = float(kd) ** (-0.5)
    # Check SM90 cuDNN WGMMA path before cueq_tri_attn_available() so eligible calls
    # never pay cuEquivariance import/self-test overhead.
    has_prefix = bool(attn_module.global_config.get("contiguous_prefix_mask", False))
    validation_mode = bool(attn_module.global_config.get("validation_mode", False))
    use_sm90, batch_chunk = _resolve_sm90_cudnn_tri_attn_decision(
        attn_module,
        q_data,
        bias,
        nonbatched_bias,
        bsz=bsz,
        n_qo=n_qo,
        n_kv=n_kv,
        num_head=num_head,
        kd=kd,
        requested_backend=requested_backend,
        kv_perm=kv_perm,
        allow_batch_chunk=True,
        validation_mode=validation_mode,
    )
    w_all = jnp.concatenate([q_weights, k_weights, v_weights, gating_weights], axis=1)
    qkvg = (q_data.reshape(-1, c_in) @ w_all.reshape(c_in, -1)).reshape(bsz, n_qo, 4, num_head, kd)
    q_raw, k_raw, v_raw, g_raw = jnp.unstack(qkvg, axis=2)
    init = hk.initializers.Constant(0.0) if attn_module.global_config.zero_init else glorot_uniform()
    o_weights = hk.get_parameter("output_w", (num_head, vd, attn_module.output_dim), q_data.dtype, init)
    o_bias = hk.get_parameter("output_b", (attn_module.output_dim,), q_data.dtype, hk.initializers.Constant(0.0))

    def project_output(weighted):
        gated = weighted * jax.nn.sigmoid(g_raw + gating_bias)
        return (gated.reshape(-1, num_head * vd) @ o_weights.reshape(num_head * vd, -1)
                + o_bias).reshape(bsz, n_qo, attn_module.output_dim)

    if use_sm90:
        from bindcraft.af.alphafold.model import remat_policy


        tri_bias = nonbatched_bias[None, ...]  # [1, H, S, S]
        tri_mask = (bias > -1e4)[:, 0, 0, :]  # [bsz_or_1, S_kv]
        effective_kv_perm = None if has_prefix else kv_perm
        if effective_kv_perm is not None:
            # Compact only the key/value axis S; Q, gate, output, dropout, and residual stay logical.
            # JAX autodiff automatically inverse-permutes dK, dV, and dBias (deterministic scatter via unique_indices).
            k_raw = jnp.take(k_raw, effective_kv_perm, axis=1, unique_indices=True)
            v_raw = jnp.take(v_raw, effective_kv_perm, axis=1, unique_indices=True)
            tri_mask = jnp.take(tri_mask, effective_kv_perm, axis=1)
            tri_bias = jnp.take(tri_bias, effective_kv_perm, axis=-1, unique_indices=True)
        if tri_mask.shape[0] == 1 and bsz > 1:
            tri_mask = jnp.broadcast_to(tri_mask, (bsz, n_kv))

        out_bshd = _cudnn_sm90_triangle_attention_guarded(
            q_raw,
            k_raw,
            v_raw,
            tri_bias,
            tri_mask,
            scale=scale,
            implementation="cudnn",
            batch_chunk=batch_chunk,
        )
        if remat_policy.should_tag_tri_attn_checkpoint(attn_module.global_config):
            from jax.ad_checkpoint import checkpoint_name

            out_bshd = checkpoint_name(out_bshd, remat_policy.CUDA_TRI_ATTN_CHECKPOINT_NAME)
        return project_output(out_bshd)

    use_cueq_tri = (
        allow_native_tri
        and nonbatched_bias is not None
        and q_data.dtype == jnp.bfloat16
        and bsz >= 32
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
        and cueq_tri_attn_available()
    )
    if use_cueq_tri:
        import cuequivariance_jax as cuex



        dev_key = _active_cuda_device_key()
        pad_kv8 = bool(_CUEQ_ACTIVE_PAD_KV8.get(dev_key, False))
        tri_bias = nonbatched_bias[None, None, ...]  # [1, 1, H, S, S]
        tri_mask = (bias > -1e4)[None, ...]  # [1, bsz_or_1, 1, 1, S_kv]
        if tri_mask.shape[1] == 1 and bsz > 1:
            tri_mask = jnp.broadcast_to(tri_mask, (1, bsz, 1, 1, n_kv))

        def _attend_bhsd(q, k, v):
            return _cueq_triangle_attention_guarded(
                cuex, q, k, v, tri_bias, tri_mask, scale=scale, pad_kv8=pad_kv8
            )

        q, k, v = (jnp.swapaxes(x, 1, 2)[None] for x in (q_raw, k_raw, v_raw))
        attended = _attend_bhsd(q, k, v)[0]
        return project_output(jnp.swapaxes(attended, 1, 2))

    # Apply query scaling exactly once before BC2's accel.attend (which uses scale=1.0).
    q = q_raw * jnp.asarray(scale, dtype=q_data.dtype)
    k = k_raw
    v = v_raw
    weighted_avg = accel.attend(
        q,
        k,
        v,
        bias,
        nonbatched_bias,
        backend=requested_backend,
        chunk_size=attn_module.global_config.get("attention_chunk_size", 256),
    )
    from bindcraft.af.alphafold.model import remat_policy

    if remat_policy.should_tag_tri_attn_checkpoint(attn_module.global_config):
        from jax.ad_checkpoint import checkpoint_name

        weighted_avg = checkpoint_name(weighted_avg, remat_policy.CUDA_TRI_ATTN_CHECKPOINT_NAME)

    return project_output(weighted_avg)


_CUEQ_TRIMUL_SELFTEST_CACHE: dict[tuple[str, str, bool], bool] = {}


def _pure_jax_tri_mul_ref(
    a,
    *,
    direction: str,
    mask,
    norm_in_weight,
    norm_in_bias,
    p_in_weight,
    p_in_bias,
    g_in_weight,
    g_in_bias,
    norm_out_weight,
    norm_out_bias,
    p_out_weight,
    p_out_bias,
    g_out_weight,
    g_out_bias,
):
    """Pure-JAX float32 reference for cuex.triangle_multiplicative_update."""
    def _ln(t, w, b):
        tf = t.astype(jnp.float32)
        mean = jnp.mean(tf, axis=-1, keepdims=True)
        var = jnp.mean((tf - mean) ** 2, axis=-1, keepdims=True)
        return (tf - mean) * jax.lax.rsqrt(var + 1e-5) * w.astype(jnp.float32) + b.astype(jnp.float32)

    xn = _ln(a, norm_in_weight, norm_in_bias)
    p = jnp.matmul(xn, p_in_weight.astype(jnp.float32).T) + p_in_bias.astype(jnp.float32)
    g = jax.nn.sigmoid(jnp.matmul(xn, g_in_weight.astype(jnp.float32).T) + g_in_bias.astype(jnp.float32))
    ab = p * g * mask.astype(jnp.float32)[..., None]
    left, right = jnp.split(ab, 2, axis=-1)
    eq = "ikc,jkc->ijc" if direction == "outgoing" else "kic,kjc->ijc"
    z = jnp.einsum(eq, left, right)
    zn = _ln(z, norm_out_weight, norm_out_bias)
    out = jnp.matmul(zn, p_out_weight.astype(jnp.float32).T) + p_out_bias.astype(jnp.float32)
    go = jax.nn.sigmoid(jnp.matmul(xn, g_out_weight.astype(jnp.float32).T) + g_out_bias.astype(jnp.float32))
    return out * go


def _run_cueq_tri_mul_selftest(cuex, require_bwd: bool = False) -> tuple[bool, str]:
    """128x128 masked forward (and optional value_and_grad) self-test for cuEq Triton TriMul.

    cuEquivariance 0.14 falls back to pure-JAX for N <= 100, so N=128, C=128 is required
    to actually compile and execute the Triton kernel (catching PTX/ptxas mismatches).
    """
    rng = np.random.default_rng(7)
    n, c = 128, 128
    valid_n = 96
    x_np = rng.standard_normal((n, n, c)).astype(np.float32) * 0.2
    m1d = (np.arange(n) < valid_n).astype(np.float32)
    mask_np = m1d[:, None] * m1d[None, :]
    x = jnp.asarray(x_np * mask_np[:, :, None], dtype=jnp.bfloat16)
    mask = jnp.asarray(mask_np, dtype=jnp.bfloat16)
    ones = jnp.ones((c,), dtype=jnp.bfloat16)
    zeros = jnp.zeros((c,), dtype=jnp.bfloat16)
    w_in = jnp.asarray(rng.standard_normal((2 * c, c)) * 0.1, dtype=jnp.bfloat16)
    b_in = jnp.zeros((2 * c,), dtype=jnp.bfloat16)
    w_g = jnp.asarray(rng.standard_normal((2 * c, c)) * 0.1, dtype=jnp.bfloat16)
    b_g = jnp.ones((2 * c,), dtype=jnp.bfloat16)
    w_out = jnp.asarray(rng.standard_normal((c, c)) * 0.1, dtype=jnp.bfloat16)
    w_go = jnp.asarray(rng.standard_normal((c, c)) * 0.1, dtype=jnp.bfloat16)
    b_go = jnp.ones((c,), dtype=jnp.bfloat16)
    w_loss = (
        jnp.asarray(rng.standard_normal((n, n, c)) * 0.5, dtype=jnp.float32)
        if require_bwd
        else None
    )
    for direction in ("outgoing", "incoming"):
        if not require_bwd:
            out = jax.jit(
                lambda a, _dir=direction: cuex.triangle_multiplicative_update(
                    a, direction=_dir, mask=mask,
                    norm_in_weight=ones, norm_in_bias=zeros,
                    p_in_weight=w_in, p_in_bias=b_in,
                    g_in_weight=w_g, g_in_bias=b_g,
                    norm_out_weight=ones, norm_out_bias=zeros,
                    p_out_weight=w_out, p_out_bias=zeros,
                    g_out_weight=w_go, g_out_bias=b_go,
                )
            )(x)
            ref_out = jax.jit(
                lambda a, _dir=direction: _pure_jax_tri_mul_ref(
                    a, direction=_dir, mask=mask,
                    norm_in_weight=ones, norm_in_bias=zeros,
                    p_in_weight=w_in, p_in_bias=b_in,
                    g_in_weight=w_g, g_in_bias=b_g,
                    norm_out_weight=ones, norm_out_bias=zeros,
                    p_out_weight=w_out, p_out_bias=zeros,
                    g_out_weight=w_go, g_out_bias=b_go,
                )
            )(x.astype(jnp.float32))
            out_np = np.asarray(out, dtype=np.float32)
            ref_np = np.asarray(ref_out, dtype=np.float32)
            if out_np.shape != (n, n, c) or not np.all(np.isfinite(out_np)):
                return False, f"direction={direction} non-finite or bad shape {out_np.shape}"
            out_cos = _cos_sim(out_np, ref_np)
            dead_max = float(np.max(np.abs(out_np[mask_np < 0.5])))
            if not (out_cos > 0.99 and dead_max <= 1e-2):
                return False, f"direction={direction} fwd mismatch out_cos={out_cos:.5f} dead_max={dead_max:.4e}"
        else:
            def _cueq_loss(a, _dir=direction):
                y = cuex.triangle_multiplicative_update(
                    a, direction=_dir, mask=mask,
                    norm_in_weight=ones, norm_in_bias=zeros,
                    p_in_weight=w_in, p_in_bias=b_in,
                    g_in_weight=w_g, g_in_bias=b_g,
                    norm_out_weight=ones, norm_out_bias=zeros,
                    p_out_weight=w_out, p_out_bias=zeros,
                    g_out_weight=w_go, g_out_bias=b_go,
                )
                return jnp.sum(y.astype(jnp.float32) * w_loss), y

            def _ref_loss(a, _dir=direction):
                y = _pure_jax_tri_mul_ref(
                    a, direction=_dir, mask=mask,
                    norm_in_weight=ones, norm_in_bias=zeros,
                    p_in_weight=w_in, p_in_bias=b_in,
                    g_in_weight=w_g, g_in_bias=b_g,
                    norm_out_weight=ones, norm_out_bias=zeros,
                    p_out_weight=w_out, p_out_bias=zeros,
                    g_out_weight=w_go, g_out_bias=b_go,
                )
                return jnp.sum(y * w_loss), y

            (val, out), grad_x = jax.jit(jax.value_and_grad(_cueq_loss, has_aux=True))(x)
            (_, ref_out), ref_grad_x = jax.jit(jax.value_and_grad(_ref_loss, has_aux=True))(x.astype(jnp.float32))
            out_np = np.asarray(out, dtype=np.float32)
            grad_np = np.asarray(grad_x, dtype=np.float32)
            if out_np.shape != (n, n, c) or not np.all(np.isfinite(out_np)):
                return False, f"direction={direction} bwd non-finite or bad out shape {out_np.shape}"
            if grad_np.shape != (n, n, c) or not np.all(np.isfinite(grad_np)) or not np.isfinite(float(val)):
                return False, f"direction={direction} bwd non-finite grad or loss"
            out_cos = _cos_sim(out_np, ref_out)
            grad_cos = _cos_sim(grad_np, ref_grad_x)
            if not (out_cos > 0.99 and grad_cos > 0.99):
                return False, (
                    f"direction={direction} bwd mismatch out_cos={out_cos:.5f} grad_cos={grad_cos:.5f}"
                )
    return True, ""


def _ensure_writable_triton_cache_dir() -> None:
    """Ensure TRITON_CACHE_DIR points to a trusted writable directory for non-CLI library callers under read-only $HOME."""
    if os.environ.get("TRITON_CACHE_DIR", "").strip():
        return
    import bindcraft
    default_tmp = getattr(bindcraft, "_DEFAULT_TMP_XLA_CACHE", None)
    candidates: list[str] = []
    jax_cache = os.environ.get("JAX_COMPILATION_CACHE_DIR", "").strip()
    if jax_cache and jax_cache != default_tmp:
        candidates.append(os.path.join(jax_cache, "triton"))
    st_dir = _selftest_cache_dir()
    if st_dir:
        candidates.append(os.path.join(st_dir, "triton"))
    for cand in candidates:
        if _secure_writable_dir(cand, require_private=False):
            os.environ["TRITON_CACHE_DIR"] = cand
            return
    try:
        os.environ["TRITON_CACHE_DIR"] = _private_tmp_cache_dir("turbocraft2_triton")
    except OSError:
        pass


def cueq_tri_mul_selftest_ok(require_bwd: bool = False) -> bool:
    """Return True if cuEquivariance Triton TriMul passes cached runtime self-test."""
    if _env_disabled("BC2_CUDA_TRI_MUL") or not is_cuda_backend():
        return False
    _ensure_writable_triton_cache_dir()
    dev_key = _active_cuda_device_key()
    triton_ver = _pkg_version("triton") or "unknown"
    req_bwd = bool(require_bwd)
    cache_key = (dev_key, triton_ver, req_bwd)
    if cache_key in _CUEQ_TRIMUL_SELFTEST_CACHE:
        return _CUEQ_TRIMUL_SELFTEST_CACHE[cache_key]
    try:
        preload_libraries()
        import cuequivariance_jax as cuex
        fp = _selftest_fingerprint(
            "cueq_tri_mul",
            False,
            extra={"triton": triton_ver, "require_bwd": req_bwd},
        )
        if _read_cached_selftest(fp) is True:
            _CUEQ_TRIMUL_SELFTEST_CACHE[cache_key] = True
            return True
        with jax.ensure_compile_time_eval():
            ok, diag = _run_cueq_tri_mul_selftest(cuex, require_bwd=req_bwd)
        if ok:
            _write_cached_selftest(fp, True)
            _CUEQ_TRIMUL_SELFTEST_CACHE[cache_key] = True
            return True
        warnings.warn(
            f"cuEquivariance CUDA TriMul self-test failed ({diag}); falling back to stock TriMul.",
            RuntimeWarning,
        )
    except Exception as exc:
        warnings.warn(
            f"cuEquivariance CUDA TriMul unavailable ({exc!r}); falling back to stock TriMul.",
            RuntimeWarning,
        )
    _CUEQ_TRIMUL_SELFTEST_CACHE[cache_key] = False
    return False


def should_use_cueq_tri_mul(
    n: int,
    global_config,
    *,
    fast_kernels_enabled: bool | None = None,
) -> bool:
    """Unified TriMul cuEquivariance dispatch policy shared by CUDA fast path and module fallback.

    Precedence rules:
      1. Explicit ``BC2_CUDA_TRI_MUL_IMPL=stock`` ALWAYS overrides ``global_config.use_cueq`` -> False.
      2. Explicit ``BC2_CUDA_TRI_MUL_IMPL=val_cueq`` is strictly validation-only (``validation_mode=True``,
         ``fast_kernels=True``, ``N >= 128``) even when ``global_config.use_cueq=True``.
      3. Explicit ``BC2_CUDA_TRI_MUL_IMPL=cueq`` forces cuEq everywhere when ``fast_kernels=True`` and
         fwd+bwd selftest passes.
      4. When ``BC2_CUDA_TRI_MUL_IMPL`` is unset, explicit ``global_config.use_cueq=True``
         opts into cuEq ONLY for ``N >= 128`` with qualified availability.
    """
    if not is_cuda_backend() or fast_kernels_enabled is False:
        return False
    raw_impl = kernel_env("BC2_CUDA_TRI_MUL_IMPL", "").strip().lower()
    if raw_impl == "stock":
        return False

    val_mode = bool(global_config.get("validation_mode", False)) if global_config is not None else False
    fk = (
        bool(global_config.get("fast_kernels", True))
        if fast_kernels_enabled is None and global_config is not None
        else bool(True if fast_kernels_enabled is None else fast_kernels_enabled)
    )
    from bindcraft.af import accel

    if not fk:
        return False
    if raw_impl == "val_cueq":
        if not (val_mode and int(n) >= 128):
            return False
        return bool(accel.cueq_tri_mul_available())

    if raw_impl == "cueq":
        return bool(accel.cueq_tri_mul_available(require_bwd=True))

    if raw_impl == "":
        use_gc_cueq = bool(global_config.get("use_cueq", False)) if global_config is not None else False
        if not (use_gc_cueq and int(n) >= 128):
            return False
        return bool(
            accel.cueq_tri_mul_available(require_bwd=True)
            if not val_mode
            else accel.cueq_tri_mul_available()
        )

    return False


def active_tri_mul_mode(fast_kernels: bool = True) -> str:
    """Resolve effective CUDA TriangleMultiplication backend ('stock', 'stock+val_cueq', 'cueq')."""
    from bindcraft._engine import enabled as _engine_enabled
    if not fast_kernels or not _engine_enabled("cuda") or _env_disabled("BC2_CUDA_TRI_MUL") or not is_cuda_backend():
        return "stock"
    req = kernel_env("BC2_CUDA_TRI_MUL_IMPL", "").strip().lower()
    if req in ("cueq", "val_cueq"):
        from bindcraft.af import accel
        available = (
            accel.cueq_tri_mul_available(require_bwd=True)
            if req == "cueq"
            else accel.cueq_tri_mul_available()
        )
        if available:
            return "cueq" if req == "cueq" else "stock+val_cueq"
    return "stock"


def cuda_runtime_summary(
    fast_kernels: bool = True,
    attention_backend: str | None = None,
    *,
    n_res: int | None = None,
    use_remat: bool = True,
    validation_mode: bool = False,
) -> dict:
    """Return structured CUDA kernel/fallback/device/remat metadata for telemetry."""
    info = cuda_device_info()
    if not info["is_cuda"]:
        return {"backend": "non_cuda"}
    from bindcraft._engine import enabled as _engine_enabled
    fk = bool(fast_kernels) and _engine_enabled("cuda")
    explicit_fallback = attention_backend in ("stock", "chunked")
    cueq_ok = fk and (not explicit_fallback) and cueq_tri_attn_available()
    sm90_mode = sm90_cudnn_tri_attn_mode()
    cc = cuda_compute_capability()
    sm90_eligible = (
        fk
        and (not explicit_fallback)
        and (
            (sm90_mode == "1" and (cc[0] == 0 or cc[0] >= 8))
            or (sm90_mode == "auto" and cc == (9, 0))
        )
    )
    dev_key = _active_cuda_device_key()
    tri_mul_active = active_tri_mul_mode(fk)
    if explicit_fallback:
        flash_attn_label = str(attention_backend)
    elif sm90_eligible and cueq_ok:
        flash_attn_label = "sm90_cudnn_tri_attn+cueq_tri_attn"
    elif sm90_eligible:
        flash_attn_label = "sm90_cudnn_tri_attn"
    elif cueq_ok:
        flash_attn_label = "cueq_tri_attn"
    else:
        flash_attn_label = "fallback"
    from bindcraft.af.alphafold.model import remat_policy

    remat_info = remat_policy.describe_remat_policy(
        n_res=n_res,
        use_remat=use_remat,
        fast_kernels=fk,
        validation_mode=validation_mode,
    )
    return {
        **info,
        "fast_kernels": fk,
        "flash_triangle_attention": flash_attn_label,
        "executed_attention_backend": flash_attn_label,
        "sm90_cudnn_tri_attn_mode": sm90_mode,
        "sm90_cudnn_tri_attn_eligible": bool(sm90_eligible),
        "pad_kv8": bool(_CUEQ_ACTIVE_PAD_KV8.get(dev_key, False)) if cueq_ok else False,
        "qkvg_fused": fk,
        "tri_mul_impl": tri_mul_active,
        "fused_layernorm": "stock",
        "flat_transition": fk,
        "bilinear_opm": fk,
        "remat_policy": remat_info,
        "unchunked_max_len": recommended_cuda_unchunked_max_len() if (cueq_ok or sm90_eligible) else 384,
        "effective_vram_gib": round(effective_cuda_vram_gib(), 2),
    }
