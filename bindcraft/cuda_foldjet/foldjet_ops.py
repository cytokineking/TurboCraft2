# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
"""Zero-PyTorch JAX XLA FFI bindings for FoldJet CUDA TriMul & TriAttn kernels.

Dispatches to:
  - Hopper ``sm_90a`` (CC 9.0): native WGMMA + TMA kernels (Apache-2.0 TriMul + MIT TriAttn)
  - Blackwell/Ada/Ampere ``sm_120a``/``sm_86``/``sm_80``: MIT ``mma.sync`` kernels

FoldJet settings (enabled by default on Hopper and Blackwell):
  - ``BC2_CUDA_FOLDJET_TRIMUL=1``: dispatch AF2-Multimer fused ``C=128`` TriMul to FoldJet FFI
  - ``BC2_CUDA_FOLDJET_TRIMUL_PAD=1``: pad non-aligned TriMul lengths (e.g. 480->512 on sm_90a)
  - ``BC2_CUDA_FOLDJET_TRIMUL_MIN_L``: minimum length before padding (default 240 on Hopper, 0 elsewhere)
  - ``BC2_CUDA_FOLDJET_TRIATTN=1``: dispatch AF2-Multimer ``C=128, H=4, D=32`` TriAttn to FoldJet FFI
  - ``BC2_CUDA_FOLDJET_TRIATTN_PAD=1``: pad TriAttn lengths on SM80/SM120 to a multiple of 8
  - ``BC2_CUDA_FOLDJET_CMDBUF=1``: prewarm and enable XLA command buffers for BF16
  - ``BC2_CUDA_FOLDJET_TRIATTN_SPLIT=1``: use split-GEMM front on SM80/SM120 TriAttn
  - ``BC2_CUDA_FOLDJET_TRIATTN_FUSE_F1`` and ``_FUSE_F3`` default on for SM120 (split disables the F1 default)
  - ``BC2_CUDA_FOLDJET_TRIATTN_F1_MT1=0``: use two tiles per warp for fused SM120 F1
  - ``BC2_CUDA_FOLDJET_TRIATTN_F3_NW4=1``: force four warps for fused SM120 F3 above L=384
  - ``BC2_CUDA_FOLDJET_TRIMUL_DXN_MODE=1``: alt dxn kernel mode on SM80/SM120 TriMul
"""
from __future__ import annotations

import ctypes
import functools
import os
import threading
import warnings

import jax
import jax.ffi
import jax.numpy as jnp
import numpy as np

_TRUE_VALUES = frozenset({"1", "true", "t", "yes", "y", "on"})
_SUPPORTED_CCS = frozenset({(9, 0), (12, 0), (8, 9), (8, 6), (8, 0)})
_REGISTERED: dict[str, bool] = {"trimul": False, "triattn": False}
_LIBS: dict[str, ctypes.CDLL] = {}
_META: dict[str, int] = {}
_AVAILABLE_CACHE: dict[str, bool] = {}


DEFAULT_SM90_TRIMUL_MIN_L = 240
_FALSE_VALUES = frozenset({"0", "false", "f", "no", "n", "off"})
TA_FLAG_FUSE_RESIDUAL = 1 << 0
TA_FLAG_USE_F1        = 1 << 1
TA_FLAG_USE_F3        = 1 << 2
TA_FLAG_DB_ATOMIC     = 1 << 3
TA_FLAG_NO_DY_COPY    = 1 << 4
TA_FLAG_FORCE_BM64    = 1 << 5
TA_FLAG_FORCE_BM128   = 1 << 6
TA_FLAG_USE_SPLIT     = 1 << 7
TA_FLAG_USE_B3        = 1 << 8
TA_FLAG_USE_B1        = 1 << 9
TA_FLAG_USE_LT        = 1 << 10
TA_FLAG_F1_MT1        = 1 << 14
TA_FLAG_F3_NW4        = 1 << 15


def _env_true(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in _TRUE_VALUES:
        return True
    if raw in _FALSE_VALUES:
        return False
    return default


def _verified_arch() -> bool:
    from bindcraft import _accel_cuda
    cc = _accel_cuda.cuda_compute_capability()
    return cc == (9, 0) or cc[0] == 12


def foldjet_trimul_enabled() -> bool:
    return _env_true("BC2_CUDA_FOLDJET_TRIMUL", _verified_arch())


def foldjet_trimul_pad_enabled() -> bool:
    return os.environ.get("BC2_CUDA_FOLDJET_TRIMUL_PAD", "0").strip().lower() in _TRUE_VALUES


def foldjet_triattn_enabled() -> bool:
    return _env_true("BC2_CUDA_FOLDJET_TRIATTN", _verified_arch())


def foldjet_triattn_pad_enabled() -> bool:
    return os.environ.get("BC2_CUDA_FOLDJET_TRIATTN_PAD", "0").strip().lower() in _TRUE_VALUES


def foldjet_fused_dropout_enabled() -> bool:
    from bindcraft import _accel_cuda
    from bindcraft.af.alphafold.model import remat_policy
    default = _accel_cuda.cuda_compute_capability()[0] == 12 and not remat_policy.split_active()
    return _env_true("BC2_CUDA_FOLDJET_FUSED_DROPOUT", default)


def trimul_min_l() -> int:
    raw = os.environ.get("BC2_CUDA_FOLDJET_TRIMUL_MIN_L", "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError:
            pass
    return DEFAULT_SM90_TRIMUL_MIN_L if _trimul_is_sm90_target() else 0


def _triattn_use_split() -> int:
    # Default 0 (packed): faster at N=480/512/640 and within ~5 us at N=256.
    return 1 if os.environ.get("BC2_CUDA_FOLDJET_TRIATTN_SPLIT", "0").strip().lower() in _TRUE_VALUES else 0


def _trimul_dxn_mode() -> int:
    raw = os.environ.get("BC2_CUDA_FOLDJET_TRIMUL_DXN_MODE", "0").strip()
    return 1 if raw == "1" else 0


def foldjet_cmd_buffer_enabled() -> bool:
    default = _verified_arch() and (foldjet_trimul_enabled() or foldjet_triattn_enabled())
    return _env_true("BC2_CUDA_FOLDJET_CMDBUF", default)


def _triattn_use_scratch_pool() -> bool:
    return not foldjet_cmd_buffer_enabled() and _env_true("BC2_CUDA_FOLDJET_TRIATTN_SCRATCH_POOL", True)


def foldjet_cublaslt_mode() -> int:
    raw = os.environ.get("BC2_CUDA_FOLDJET_CUBLASLT", "0").strip()
    if raw == "2":
        return 2
    if raw in _TRUE_VALUES:
        return 1
    return 0


def _sm120_enabled(kind: str) -> bool:
    from bindcraft import _accel_cuda
    return bool(_META.get(f"{kind}_sm120", True)) and _accel_cuda.cuda_compute_capability()[0] == 12


def triattn_flags(*, add_residual: bool = True) -> int:
    sm120 = _sm120_enabled("triattn")
    split = _triattn_use_split()
    flags = 0
    if add_residual:
        flags |= TA_FLAG_FUSE_RESIDUAL
    # An explicit split-QKV request takes precedence over the SM120 F1 default.
    if _env_true("BC2_CUDA_FOLDJET_TRIATTN_FUSE_F1", sm120 and not split):
        flags |= TA_FLAG_USE_F1
        if sm120 and _env_true("BC2_CUDA_FOLDJET_TRIATTN_F1_MT1", True):
            flags |= TA_FLAG_F1_MT1
    if _env_true("BC2_CUDA_FOLDJET_TRIATTN_FUSE_F3", sm120):
        flags |= TA_FLAG_USE_F3
        if sm120 and _env_true("BC2_CUDA_FOLDJET_TRIATTN_F3_NW4", False):
            flags |= TA_FLAG_F3_NW4
    if _env_true("BC2_CUDA_FOLDJET_TRIATTN_DB_ATOMIC", sm120):
        flags |= TA_FLAG_DB_ATOMIC
    if _env_true("BC2_CUDA_FOLDJET_TRIATTN_FUSE_B3", sm120):
        flags |= TA_FLAG_USE_B3
    if _env_true("BC2_CUDA_FOLDJET_TRIATTN_FUSE_B1", sm120):
        flags |= TA_FLAG_USE_B1
    if _env_true("BC2_CUDA_FOLDJET_TRIATTN_NO_DY_COPY", True):
        flags |= TA_FLAG_NO_DY_COPY
    bm = os.environ.get("BC2_CUDA_FOLDJET_TRIATTN_BM", "auto").strip().lower()
    if bm == "64":
        flags |= TA_FLAG_FORCE_BM64
    elif bm == "128":
        flags |= TA_FLAG_FORCE_BM128
    if foldjet_cublaslt_mode() and sm120:
        flags |= TA_FLAG_USE_LT
    if split:
        flags |= TA_FLAG_USE_SPLIT
    return int(flags)


def triattn_pool_bytes() -> int:
    if not _REGISTERED.get("triattn", False) or _is_sm90_loaded("triattn"):
        return 0
    return int(_LIBS["triattn"].tc2_fj_triattn_pool_bytes())


def triattn_release_pool() -> int:
    if not _REGISTERED.get("triattn", False) or _is_sm90_loaded("triattn"):
        return 0
    return int(_LIBS["triattn"].tc2_fj_triattn_release_pool())


def _in_vmap(*arrays) -> bool:
    """Return True if any input is a JAX vmap BatchTracer (FoldJet FFI disables cleanly under vmap)."""
    try:
        from jax._src.interpreters import batching as _batching  # type: ignore[import-not-found]
        batch_tracer_cls = getattr(_batching, "BatchTracer", None)
    except Exception:
        batch_tracer_cls = None
    for a in arrays:
        if a is None:
            continue
        if batch_tracer_cls is not None and isinstance(a, batch_tracer_cls):
            return True
        if getattr(a, "batch_dim", None) is not None:
            return True
    return False


def _is_sm90_loaded(kind: str) -> bool:
    return bool(_META.get(f"{kind}_sm90", 0))


def _trimul_is_sm90_target() -> bool:
    return _is_sm90_target("trimul")


def _is_sm90_target(kind: str) -> bool:
    if _REGISTERED.get(kind, False):
        return _is_sm90_loaded(kind)
    try:
        from bindcraft import _accel_cuda
        return _accel_cuda.cuda_compute_capability() == (9, 0)
    except Exception:
        return False


_REGISTER_LOCK = threading.RLock()
_CAPTURE_READY: set[str] = set()
_CAPTURE_FAILED: set[str] = set()
_CUBLAS_WS_BYTES = 32 << 20  # tc2_fj_runtime::kCublasWsBytes
_TRIMUL_TARGETS = (
    ("tc2_fj_trimul_pack", "FjTrimulPackHandler"),
    ("tc2_fj_trimul_fwd", "FjTrimulFwdHandler"),
    ("tc2_fj_trimul_fwd_nosave", "FjTrimulFwdNoSaveHandler"),
    ("tc2_fj_trimul_bwd_dx", "FjTrimulBwdDxHandler"),
)
_TRIMUL_DROP_TARGETS = (
    ("tc2_fj_trimul_fwd_drop", "FjTrimulFwdDropHandler"),
    ("tc2_fj_trimul_fwd_nosave_drop", "FjTrimulFwdNoSaveDropHandler"),
    ("tc2_fj_trimul_bwd_dx_drop", "FjTrimulBwdDxDropHandler"),
)
_TRIATTN_PACK = ("tc2_fj_triattn_pack", "FjTriattnPackHandler")
_TRIATTN_CORE = (
    ("tc2_fj_triattn_fwd", "FjTriattnFwdHandler"),
    ("tc2_fj_triattn_bwd_dx", "FjTriattnBwdDxHandler"),
)
_TRIATTN_CORE_DROP = (
    ("tc2_fj_triattn_fwd_drop", "FjTriattnFwdDropHandler"),
    ("tc2_fj_triattn_bwd_dx_drop", "FjTriattnBwdDxDropHandler"),
)
_TRIATTN_ARENA = (
    ("tc2_fj_triattn_fwd_arena", "FjTriattnFwdArenaHandler"),
    ("tc2_fj_triattn_bwd_dx_arena", "FjTriattnBwdDxArenaHandler"),
)
_TRIATTN_ARENA_DROP = (
    ("tc2_fj_triattn_fwd_arena_drop", "FjTriattnFwdArenaDropHandler"),
    ("tc2_fj_triattn_bwd_dx_arena_drop", "FjTriattnBwdDxArenaDropHandler"),
)


def ensure_registered(kind: str) -> bool:
    # XLA ORs native and Python traits. Native handlers have no traits and
    # only these separate aliases opt in, even if the switch changes later.
    with _REGISTER_LOCK:
        if not _ensure_eager_registered(kind):
            return False
        if not foldjet_cmd_buffer_enabled() or kind in _CAPTURE_READY:
            return True
        if kind in _CAPTURE_FAILED:
            return False
        try:
            from jaxlib import xla_client
            lib = _LIBS[kind]
            warmup = getattr(lib, f"tc2_fj_{kind}_warmup")
            warmup.argtypes = []
            warmup.restype = ctypes.c_int
            status = warmup()
            if status:
                raise RuntimeError(f"CUDA warmup failed with status {status}")
            if kind == "trimul":
                targets = _TRIMUL_TARGETS if _is_sm90_loaded(kind) else (*_TRIMUL_TARGETS, *_TRIMUL_DROP_TARGETS)
            else:
                core = _TRIATTN_CORE if _is_sm90_loaded(kind) else (*_TRIATTN_ARENA, *_TRIATTN_ARENA_DROP)
                targets = (_TRIATTN_PACK, *core)
            for name, sym in targets:
                jax.ffi.register_ffi_target(
                    name + "_cmd", jax.ffi.pycapsule(getattr(lib, sym)), platform="CUDA",
                    traits=xla_client.CustomCallTargetTraits.COMMAND_BUFFER_COMPATIBLE,
                )
        except Exception as exc:
            _CAPTURE_FAILED.add(kind)
            warnings.warn(f"Disabling FoldJet {kind} for command buffers ({exc!r})", RuntimeWarning)
            return False
        _CAPTURE_READY.add(kind)
        return True


def _bf16_call(name, out_types, *, lt_mode=0):
    """Keep Lt calls eager. XLA allocates and retires all graph scratch."""
    kind = "trimul" if name.startswith("tc2_fj_trimul_") else "triattn"
    capture = not lt_mode and foldjet_cmd_buffer_enabled() and kind in _CAPTURE_READY
    workspace = capture and not name.endswith("_pack") and (
        kind == "trimul" or name.endswith(("_arena", "_arena_drop"))
    )
    if workspace:
        out_types = (*out_types, jax.ShapeDtypeStruct((_CUBLAS_WS_BYTES,), jnp.uint8))
    call = jax.ffi.ffi_call(name + "_cmd" if capture else name, out_types, vmap_method="sequential")
    if workspace:
        return lambda *args, **kwargs: call(*args, **kwargs)[:-1]
    return call


def _ensure_eager_registered(kind: str) -> bool:
    """Build (cached), load, and register XLA FFI targets for ``'trimul'`` or ``'triattn'``."""
    if _REGISTERED.get(kind, False):
        return True
    if kind in _AVAILABLE_CACHE and not _AVAILABLE_CACHE[kind]:
        return False
    try:
        from bindcraft import _accel_cuda
        from bindcraft.cuda_foldjet.build import build_extension

        if not _accel_cuda.is_cuda_backend():
            _AVAILABLE_CACHE[kind] = False
            return False
        cc = _accel_cuda.cuda_compute_capability()
        if cc not in _SUPPORTED_CCS and cc[0] != 12:
            _AVAILABLE_CACHE[kind] = False
            return False
        _accel_cuda._preload_nvidia_pip_libs()
        so_path = build_extension(kind, cc=cc, with_ffi=True)
        # Load with RTLD_LOCAL so trimul and triattn (each statically linked
        # against libcudart and sharing inline tc2_fj_runtime headers) cannot
        # interpose each other's weak symbols or fatbin kernel registries.
        lib = ctypes.CDLL(str(so_path), mode=getattr(ctypes, "RTLD_LOCAL", 0))
        _LIBS[kind] = lib

        if kind == "trimul":
            for target_name, sym in _TRIMUL_TARGETS:
                jax.ffi.register_ffi_target(
                    target_name, jax.ffi.pycapsule(getattr(lib, sym)), platform="CUDA"
                )
            is_sm90 = 0
            if hasattr(lib, "tc2_fj_trimul_is_sm90"):
                lib.tc2_fj_trimul_is_sm90.argtypes = []
                lib.tc2_fj_trimul_is_sm90.restype = ctypes.c_int
                is_sm90 = int(lib.tc2_fj_trimul_is_sm90())
            _META["trimul_sm90"] = is_sm90
            lib.tc2_fj_trimul_num_sms.argtypes = []
            lib.tc2_fj_trimul_num_sms.restype = ctypes.c_int
            _META["nsm"] = int(lib.tc2_fj_trimul_num_sms())
            if is_sm90:
                lib.tc2_fj_trimul_max_b7_clusters.argtypes = []
                lib.tc2_fj_trimul_max_b7_clusters.restype = ctypes.c_int
                _META["trimul_b7_clusters"] = max(1, int(lib.tc2_fj_trimul_max_b7_clusters()))
            else:
                for target_name, sym in _TRIMUL_DROP_TARGETS:
                    jax.ffi.register_ffi_target(
                        target_name, jax.ffi.pycapsule(getattr(lib, sym)), platform="CUDA"
                    )
                lib.tc2_fj_trimul_gate_bwd_blocks.argtypes = [ctypes.c_int, ctypes.c_int]
                lib.tc2_fj_trimul_gate_bwd_blocks.restype = ctypes.c_int
                lib.tc2_fj_trimul_lnin_bwd_blocks.argtypes = [ctypes.c_int, ctypes.c_int]
                lib.tc2_fj_trimul_lnin_bwd_blocks.restype = ctypes.c_int
        else:
            for target_name, sym in (_TRIATTN_PACK, *_TRIATTN_CORE):
                jax.ffi.register_ffi_target(
                    target_name, jax.ffi.pycapsule(getattr(lib, sym)), platform="CUDA"
                )
            is_sm90 = 0
            if hasattr(lib, "tc2_fj_triattn_is_sm90"):
                lib.tc2_fj_triattn_is_sm90.argtypes = []
                lib.tc2_fj_triattn_is_sm90.restype = ctypes.c_int
                is_sm90 = int(lib.tc2_fj_triattn_is_sm90())
            _META["triattn_sm90"] = is_sm90
            if is_sm90:
                lib.tc2_fj_triattn_slab_count.argtypes = [ctypes.c_int]
                lib.tc2_fj_triattn_slab_count.restype = ctypes.c_int
                if hasattr(lib, "tc2_fj_triattn_slab_count_ns"):
                    lib.tc2_fj_triattn_slab_count_ns.argtypes = [ctypes.c_int, ctypes.c_int]
                    lib.tc2_fj_triattn_slab_count_ns.restype = ctypes.c_int
            else:
                for target, sym in (*_TRIATTN_CORE_DROP, *_TRIATTN_ARENA, *_TRIATTN_ARENA_DROP):
                    jax.ffi.register_ffi_target(target, jax.ffi.pycapsule(getattr(lib, sym)), platform="CUDA")
                lib.tc2_fj_triattn_fwd_scratch_bytes.argtypes = [ctypes.c_int, ctypes.c_int32]
                lib.tc2_fj_triattn_fwd_scratch_bytes.restype = ctypes.c_size_t
                lib.tc2_fj_triattn_bwd_scratch_bytes.argtypes = [ctypes.c_int, ctypes.c_int32, ctypes.c_int]
                lib.tc2_fj_triattn_bwd_scratch_bytes.restype = ctypes.c_size_t
                lib.tc2_fj_triattn_bwd_drop_scratch_bytes.argtypes = [ctypes.c_int, ctypes.c_int32, ctypes.c_int]
                lib.tc2_fj_triattn_bwd_drop_scratch_bytes.restype = ctypes.c_size_t
                lib.tc2_fj_triattn_pool_bytes.argtypes = []
                lib.tc2_fj_triattn_pool_bytes.restype = ctypes.c_size_t
                lib.tc2_fj_triattn_release_pool.argtypes = []
                lib.tc2_fj_triattn_release_pool.restype = ctypes.c_size_t
        _META[f"{kind}_sm120"] = int(cc[0] == 12)
        _REGISTERED[kind] = True
        _AVAILABLE_CACHE[kind] = True
        return True
    except Exception as exc:
        warnings.warn(
            f"FoldJet CUDA FFI ({kind}) unavailable ({exc!r}); falling back to default TC2 CUDA path.",
            RuntimeWarning,
        )
        _AVAILABLE_CACHE[kind] = False
        return False


# ----------------------------------------------------------------------------------------------------
# TriangleMultiplication (SM80/SM120 + SM90a WGMMA/TMA)
# ----------------------------------------------------------------------------------------------------

def _trimul_pack_sm80_ffi(wp, bp, wg, bg, wo, bo, wgo, bgo, gi, bi, go, bo_ln):
    hs, d = 128, 128
    out_types = (
        jax.ShapeDtypeStruct((4 * hs, d), jnp.bfloat16),       # w1
        jax.ShapeDtypeStruct((4 * hs,), jnp.float32),          # vs
        jax.ShapeDtypeStruct((4 * hs,), jnp.float32),          # vb
        jax.ShapeDtypeStruct((d, hs), jnp.bfloat16),           # wo3
        jax.ShapeDtypeStruct((d,), jnp.float32),               # so
        jax.ShapeDtypeStruct((d,), jnp.float32),               # eo
        jax.ShapeDtypeStruct((d, d), jnp.bfloat16),            # wg3
        jax.ShapeDtypeStruct((d,), jnp.float32),               # sg
        jax.ShapeDtypeStruct((d,), jnp.float32),               # eg
        jax.ShapeDtypeStruct((4 * hs + d, d), jnp.bfloat16),   # wdx
        jax.ShapeDtypeStruct((hs, d), jnp.bfloat16),           # wo_t
        jax.ShapeDtypeStruct((d,), jnp.float32),               # spx
        jax.ShapeDtypeStruct((d,), jnp.float32),               # eo2
    )
    return _bf16_call("tc2_fj_trimul_pack", out_types)(
        wp, bp, wg, bg, wo, bo, wgo, bgo,
        gi.astype(jnp.float32), bi.astype(jnp.float32),
        go.astype(jnp.float32), bo_ln.astype(jnp.float32),
    )


def _trimul_pack_sm90_ffi(wp, bp, wg, bg, bo, wgo, bgo):
    out_types = (
        jax.ShapeDtypeStruct((512, 128), jnp.bfloat16),        # w1
        jax.ShapeDtypeStruct((5, 128, 128), jnp.bfloat16),     # wt5
        jax.ShapeDtypeStruct((256,), jnp.float32),             # bg_bias
        jax.ShapeDtypeStruct((256,), jnp.float32),             # bp_bias
        jax.ShapeDtypeStruct((128,), jnp.float32),             # bo_bias
        jax.ShapeDtypeStruct((128,), jnp.float32),             # bgo_bias
    )
    return _bf16_call("tc2_fj_trimul_pack", out_types)(
        wp, bp, wg, bg, bo, wgo, bgo
    )


def _make_trimul_op_sm80(direction: int, eps_in: float, eps_out: float, dxn_mode: int, add_res: bool,
                         lt_mode: int, has_drop: bool = False):
    lib = _LIBS["trimul"]
    add_res_i = np.int32(1 if add_res else 0)

    def _call_fwd(z, mask_u8, w1, vs, vb, wo3, so, eo, wg3, sg, eg, keep_u8=None, kr=None):
        l_dim = int(z.shape[0])
        t_dim = l_dim * l_dim
        out_types = (
            jax.ShapeDtypeStruct((l_dim, l_dim, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((256, t_dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((128, l_dim, l_dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((t_dim, 2), jnp.float32),
            jax.ShapeDtypeStruct((t_dim, 2), jnp.float32),
            jax.ShapeDtypeStruct((t_dim, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((t_dim, 128), jnp.bfloat16),
        )
        if has_drop:
            return _bf16_call("tc2_fj_trimul_fwd_drop", out_types, lt_mode=lt_mode)(
                z, mask_u8, w1, vs, vb, wo3, so, eo, wg3, sg, eg, keep_u8, kr,
                direction=np.int32(direction),
                eps_in=np.float32(eps_in),
                eps_out=np.float32(eps_out),
                add_res=add_res_i,
                lt_mode=np.int32(lt_mode),
            )
        return _bf16_call("tc2_fj_trimul_fwd", out_types, lt_mode=lt_mode)(
            z, mask_u8, w1, vs, vb, wo3, so, eo, wg3, sg, eg,
            direction=np.int32(direction),
            eps_in=np.float32(eps_in),
            eps_out=np.float32(eps_out),
            add_res=add_res_i,
            lt_mode=np.int32(lt_mode),
        )

    def _call_fwd_nosave(z, mask_u8, w1, vs, vb, wo3, so, eo, wg3, sg, eg, keep_u8=None, kr=None):
        l_dim = int(z.shape[0])
        t_dim = l_dim * l_dim
        out_types = (
            jax.ShapeDtypeStruct((l_dim, l_dim, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((256, t_dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((128, l_dim, l_dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((t_dim, 2), jnp.float32),
            jax.ShapeDtypeStruct((t_dim, 2), jnp.float32),
        )
        if has_drop:
            return _bf16_call("tc2_fj_trimul_fwd_nosave_drop", out_types, lt_mode=lt_mode)(
                z, mask_u8, w1, vs, vb, wo3, so, eo, wg3, sg, eg, keep_u8, kr,
                direction=np.int32(direction),
                eps_in=np.float32(eps_in),
                eps_out=np.float32(eps_out),
                add_res=add_res_i,
                lt_mode=np.int32(lt_mode),
            )[0]
        return _bf16_call("tc2_fj_trimul_fwd_nosave", out_types, lt_mode=lt_mode)(
            z, mask_u8, w1, vs, vb, wo3, so, eo, wg3, sg, eg,
            direction=np.int32(direction),
            eps_in=np.float32(eps_in),
            eps_out=np.float32(eps_out),
            add_res=add_res_i,
            lt_mode=np.int32(lt_mode),
        )[0]

    if has_drop:
        @jax.custom_vjp
        def _op_drop(z, mask_u8, w1, vs, vb, wo3, so, eo, wg3, sg, eg, wdx, wo_t, gi, go, eo2, spx, keep_u8, kr):
            return _call_fwd_nosave(z, mask_u8, w1, vs, vb, wo3, so, eo, wg3, sg, eg, keep_u8, kr)

        def _fwd_drop(z, mask_u8, w1, vs, vb, wo3, so, eo, wg3, sg, eg, wdx, wo_t, gi, go, eo2, spx, keep_u8, kr):
            out, planes, x, st_in, st_out, ps, gs = _call_fwd(
                z, mask_u8, w1, vs, vb, wo3, so, eo, wg3, sg, eg, keep_u8, kr
            )
            res = (z, mask_u8, w1, vs, vb, wdx, wo_t, gi, go, eo2, spx, planes, x, st_in, st_out, ps, gs, keep_u8, kr)
            return out, res

        def _bwd_drop(res, dy):
            z, mask_u8, w1, vs, vb, wdx, wo_t, gi, go, eo2, spx, planes, x, st_in, st_out, ps, gs, keep_u8, kr = res
            l_dim = int(z.shape[0])
            t_dim = l_dim * l_dim
            nb_gb = int(lib.tc2_fj_trimul_gate_bwd_blocks(t_dim, 128))
            nb_li = int(lib.tc2_fj_trimul_lnin_bwd_blocks(t_dim, 128))
            dy_bf = jnp.asarray(dy, dtype=jnp.bfloat16)
            out_types = (
                jax.ShapeDtypeStruct((l_dim, l_dim, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((t_dim, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((t_dim, 640), jnp.bfloat16),
                jax.ShapeDtypeStruct((128, t_dim), jnp.bfloat16),
                jax.ShapeDtypeStruct((128, t_dim), jnp.bfloat16),
                jax.ShapeDtypeStruct((256, t_dim), jnp.bfloat16),
                jax.ShapeDtypeStruct((t_dim, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((t_dim, 2), jnp.float32),
                jax.ShapeDtypeStruct((nb_gb, 256), jnp.float32),
                jax.ShapeDtypeStruct((t_dim // 256, 256), jnp.float32),
                jax.ShapeDtypeStruct((nb_li, 256), jnp.float32),
            )
            dx = _bf16_call("tc2_fj_trimul_bwd_dx_drop", out_types, lt_mode=lt_mode)(
                z, dy_bf, mask_u8, w1, vs, vb, wdx, wo_t, gi, go, eo2, spx,
                planes, x, st_in, st_out, ps, gs, keep_u8, kr,
                direction=np.int32(direction),
                dxn_mode=np.int32(dxn_mode),
                add_res=add_res_i,
                lt_mode=np.int32(lt_mode),
            )[0]
            return (dx, *(None,) * 18)

        _op_drop.defvjp(_fwd_drop, _bwd_drop)
        return _op_drop

    @jax.custom_vjp
    def _op(z, mask_u8, w1, vs, vb, wo3, so, eo, wg3, sg, eg, wdx, wo_t, gi, go, eo2, spx):
        return _call_fwd_nosave(z, mask_u8, w1, vs, vb, wo3, so, eo, wg3, sg, eg)

    def _fwd(z, mask_u8, w1, vs, vb, wo3, so, eo, wg3, sg, eg, wdx, wo_t, gi, go, eo2, spx):
        out, planes, x, st_in, st_out, ps, gs = _call_fwd(
            z, mask_u8, w1, vs, vb, wo3, so, eo, wg3, sg, eg
        )
        res = (z, mask_u8, w1, vs, vb, wdx, wo_t, gi, go, eo2, spx, planes, x, st_in, st_out, ps, gs)
        return out, res

    def _bwd(res, dy):
        z, mask_u8, w1, vs, vb, wdx, wo_t, gi, go, eo2, spx, planes, x, st_in, st_out, ps, gs = res
        l_dim = int(z.shape[0])
        t_dim = l_dim * l_dim
        nb_gb = int(lib.tc2_fj_trimul_gate_bwd_blocks(t_dim, 128))
        nb_li = int(lib.tc2_fj_trimul_lnin_bwd_blocks(t_dim, 128))
        dy_bf = jnp.asarray(dy, dtype=jnp.bfloat16)
        out_types = (
            jax.ShapeDtypeStruct((l_dim, l_dim, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((t_dim, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((t_dim, 640), jnp.bfloat16),
            jax.ShapeDtypeStruct((128, t_dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((128, t_dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((256, t_dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((t_dim, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((t_dim, 2), jnp.float32),
            jax.ShapeDtypeStruct((nb_gb, 256), jnp.float32),
            jax.ShapeDtypeStruct((t_dim // 256, 256), jnp.float32),
            jax.ShapeDtypeStruct((nb_li, 256), jnp.float32),
        )
        dx = _bf16_call("tc2_fj_trimul_bwd_dx", out_types, lt_mode=lt_mode)(
            z, dy_bf, mask_u8, w1, vs, vb, wdx, wo_t, gi, go, eo2, spx,
            planes, x, st_in, st_out, ps, gs,
            direction=np.int32(direction),
            dxn_mode=np.int32(dxn_mode),
            add_res=add_res_i,
            lt_mode=np.int32(lt_mode),
        )[0]
        return (dx, *(None,) * 16)

    _op.defvjp(_fwd, _bwd)
    return _op


def _make_trimul_op_sm90(direction: int, eps_in: float, eps_out: float, add_res: bool):
    clusters = max(1, int(_META.get("trimul_b7_clusters", 16)))
    add_res_i = np.int32(1 if add_res else 0)

    def _call_fwd(z, mask_u8, w1, wo, wgo, gi, bi, go, bo_ln, bg_bias, bp_bias, bo_bias, bgo_bias):
        l_dim = int(z.shape[0])
        out_types = (
            jax.ShapeDtypeStruct((l_dim, l_dim, 128), jnp.bfloat16),  # out
            jax.ShapeDtypeStruct((256, l_dim, l_dim), jnp.bfloat16),  # planes
            jax.ShapeDtypeStruct((128, l_dim, l_dim), jnp.bfloat16),  # tri
            jax.ShapeDtypeStruct((l_dim, l_dim, 128), jnp.bfloat16),  # xn
        )
        return _bf16_call("tc2_fj_trimul_fwd", out_types)(
            z, mask_u8, w1, wo, wgo, gi, bi, go, bo_ln, bg_bias, bp_bias, bo_bias, bgo_bias,
            direction=np.int32(direction),
            eps_in=np.float32(eps_in),
            eps_out=np.float32(eps_out),
            add_res=add_res_i,
        )

    def _call_fwd_nosave(z, mask_u8, w1, wo, wgo, gi, bi, go, bo_ln, bg_bias, bp_bias, bo_bias, bgo_bias):
        l_dim = int(z.shape[0])
        out_types = (
            jax.ShapeDtypeStruct((l_dim, l_dim, 128), jnp.bfloat16),  # out
            jax.ShapeDtypeStruct((256, l_dim, l_dim), jnp.bfloat16),  # planes_ws
            jax.ShapeDtypeStruct((128, l_dim, l_dim), jnp.bfloat16),  # tri_ws
        )
        return _bf16_call("tc2_fj_trimul_fwd_nosave", out_types)(
            z, mask_u8, w1, wo, wgo, gi, bi, go, bo_ln, bg_bias, bp_bias, bo_bias, bgo_bias,
            direction=np.int32(direction),
            eps_in=np.float32(eps_in),
            eps_out=np.float32(eps_out),
            add_res=add_res_i,
        )[0]

    @jax.custom_vjp
    def _op(z, mask_u8, w1, wt5, wo, wgo, gi, bi, go, bo_ln, bg_bias, bp_bias, bo_bias, bgo_bias):
        return _call_fwd_nosave(z, mask_u8, w1, wo, wgo, gi, bi, go, bo_ln, bg_bias, bp_bias, bo_bias, bgo_bias)

    def _fwd(z, mask_u8, w1, wt5, wo, wgo, gi, bi, go, bo_ln, bg_bias, bp_bias, bo_bias, bgo_bias):
        out, planes, tri, xn = _call_fwd(
            z, mask_u8, w1, wo, wgo, gi, bi, go, bo_ln, bg_bias, bp_bias, bo_bias, bgo_bias
        )
        res = (z, mask_u8, w1, wt5, wo, wgo, gi, bi, go, bo_ln, bg_bias, bp_bias, bo_bias, bgo_bias, planes, tri, xn)
        return out, res

    def _bwd(res, dy):
        z, mask_u8, w1, wt5, wo, wgo, gi, bi, go, bo_ln, bg_bias, bp_bias, bo_bias, bgo_bias, planes, tri, xn = res
        l_dim = int(z.shape[0])
        m_dim = l_dim * l_dim
        dy_bf = jnp.asarray(dy, dtype=jnp.bfloat16)
        out_types = (
            jax.ShapeDtypeStruct((l_dim, l_dim, 128), jnp.bfloat16),  # dx
            jax.ShapeDtypeStruct((m_dim, 128), jnp.bfloat16),         # dg_ws
            jax.ShapeDtypeStruct((128, m_dim), jnp.bfloat16),         # dt_ws
            jax.ShapeDtypeStruct((128, m_dim), jnp.bfloat16),         # dl_ws
            jax.ShapeDtypeStruct((128, m_dim), jnp.bfloat16),         # dr_ws
            jax.ShapeDtypeStruct((clusters, 8, 65536), jnp.uint8),    # ring_ws
            jax.ShapeDtypeStruct((clusters, 8, 10), jnp.uint32),      # flags_ws
        )
        dx = _bf16_call("tc2_fj_trimul_bwd_dx", out_types)(
            z, dy_bf, mask_u8, w1, wt5, wo, wgo, gi, bi, go, bo_ln, bg_bias, bp_bias, bo_bias, bgo_bias,
            planes, tri, xn,
            direction=np.int32(direction),
            add_res=add_res_i,
        )[0]
        return (dx, *(None,) * 13)

    _op.defvjp(_fwd, _bwd)
    return _op


def foldjet_trimul_residual(
    z: jax.Array,
    seq_mask_u8: jax.Array,
    *,
    outgoing: bool,
    wp: jax.Array,
    bp: jax.Array,
    wg: jax.Array,
    bg: jax.Array,
    wo: jax.Array,
    bo: jax.Array,
    wgo: jax.Array,
    bgo: jax.Array,
    gi: jax.Array,
    bi: jax.Array,
    go: jax.Array,
    bo_ln: jax.Array,
    eps_in: float = 1e-5,
    eps_out: float = 1e-5,
    add_res: bool = True,
    drop_keep: jax.Array | None = None,
    drop_kr: jax.Array | None = None,
) -> jax.Array:
    """Compute ``(z if add_res else 0) + TriangleMultiplication(z)`` via FoldJet CUDA XLA FFI.

    All weights are in ``[out, in]`` layout (transposed from Haiku ``[in, out]``).
    For ``outgoing=False`` (AF2 ``kjc,kic->ijc`` = ``B^T A``), halves of ``wp, bp, wg, bg``
    are swapped before packing so FoldJet's ``A^T B`` matches AF2 math identically.
    """
    if not outgoing:
        half = int(wp.shape[0]) // 2
        swap = lambda t: jnp.concatenate([t[half:], t[:half]], axis=0)
        wp, bp, wg, bg = swap(wp), swap(bp), swap(wg), swap(bg)
    direction = 1 if outgoing else 2
    if _is_sm90_loaded("trimul"):
        if drop_keep is not None or drop_kr is not None:
            raise ValueError("Fused FoldJet dropout is not supported on sm_90a TriMul.")
        orig_l = int(z.shape[0])
        pad_l = ((orig_l + 63) // 64) * 64
        if pad_l != orig_l:
            p = pad_l - orig_l
            z_in = jnp.pad(z, ((0, p), (0, p), (0, 0)))
            m_in = jnp.pad(seq_mask_u8, ((0, p),), constant_values=0)
        else:
            z_in, m_in = z, seq_mask_u8
        w1, wt5, bg_bias, bp_bias, bo_bias, bgo_bias = _trimul_pack_sm90_ffi(
            wp, bp, wg, bg, bo, wgo, bgo
        )
        op = _make_trimul_op_sm90(direction, float(eps_in), float(eps_out), bool(add_res))
        out = op(
            z_in, m_in, w1, wt5, wo, wgo,
            gi.astype(jnp.float32), bi.astype(jnp.float32),
            go.astype(jnp.float32), bo_ln.astype(jnp.float32),
            bg_bias, bp_bias, bo_bias, bgo_bias,
        )
        return out[:orig_l, :orig_l, :] if pad_l != orig_l else out

    w1, vs, vb, wo3, so, eo, wg3, sg, eg, wdx, wo_t, spx, eo2 = _trimul_pack_sm80_ffi(
        wp, bp, wg, bg, wo, bo, wgo, bgo, gi, bi, go, bo_ln
    )
    has_drop = drop_keep is not None and drop_kr is not None
    if has_drop and not add_res:
        raise ValueError("Fused FoldJet dropout requires add_res=True.")
    sm120 = _sm120_enabled("trimul")
    op = _make_trimul_op_sm80(
        direction, float(eps_in), float(eps_out), _trimul_dxn_mode(), bool(add_res),
        foldjet_cublaslt_mode() if sm120 else 0,
        has_drop=has_drop,
    )
    if has_drop:
        return op(
            z, seq_mask_u8, w1, vs, vb, wo3, so, eo, wg3, sg, eg, wdx, wo_t,
            gi.astype(jnp.float32), go.astype(jnp.float32), eo2, spx,
            jnp.asarray(drop_keep, jnp.uint8),
            jnp.asarray(drop_kr, jnp.float32).reshape((1,)),
        )
    return op(
        z, seq_mask_u8, w1, vs, vb, wo3, so, eo, wg3, sg, eg, wdx, wo_t,
        gi.astype(jnp.float32), go.astype(jnp.float32), eo2, spx,
    )


# ----------------------------------------------------------------------------------------------------
# TriangleAttention (SM80/SM120 + SM90a WGMMA/TMA)
# ----------------------------------------------------------------------------------------------------

def _triattn_pack_sm80_ffi(wq, wk, wv, wg, wb, gb, gamma, beta):
    out_types = (
        jax.ShapeDtypeStruct((520, 136), jnp.bfloat16),  # wp_fold
        jax.ShapeDtypeStruct((512, 128), jnp.bfloat16),  # w_plain
        jax.ShapeDtypeStruct((512, 128), jnp.bfloat16),  # wp_bare
        jax.ShapeDtypeStruct((8, 128), jnp.bfloat16),    # wb_bare
        jax.ShapeDtypeStruct((520,), jnp.bfloat16),       # b_bare
        jax.ShapeDtypeStruct((520, 128), jnp.bfloat16),  # wp_f1
        jax.ShapeDtypeStruct((520,), jnp.float32),       # bvec_f1
        jax.ShapeDtypeStruct((8 * 128, 64), jnp.bfloat16),  # wp_b1
    )
    return _bf16_call("tc2_fj_triattn_pack", out_types)(
        wq, wk, wv, wg, wb, gb, gamma.astype(jnp.float32), beta.astype(jnp.float32)
    )


def _triattn_pack_sm90_ffi(wq, wk, wv, wg, wb, gb, bo):
    out_types = (
        jax.ShapeDtypeStruct((512, 128), jnp.bfloat16),  # w4
        jax.ShapeDtypeStruct((16, 128), jnp.bfloat16),   # wb16
        jax.ShapeDtypeStruct((4, 128), jnp.float32),     # wb_f32
        jax.ShapeDtypeStruct((128,), jnp.float32),       # gb_f32
        jax.ShapeDtypeStruct((128,), jnp.float32),       # bo_f32
    )
    return _bf16_call("tc2_fj_triattn_pack", out_types)(
        wq, wk, wv, wg, wb, gb, bo
    )


@functools.lru_cache(maxsize=64)
def _make_triattn_op_sm80(transposed: int, eps: float, flags: int, use_pool: bool, has_drop: bool = False):
    lib = _LIBS["triattn"]
    y_cols = 512 if (flags & (TA_FLAG_USE_F1 | TA_FLAG_USE_SPLIT)) else 520

    def _call_fwd(x, key_mask_u8, row_valid_u8, wp_fold, wp_bare, wb_bare, b_bare, wp_f1, bvec_f1, bo, wo, keep_u8=None, kr=None):
        l_dim = int(x.shape[0])
        t_dim = l_dim * l_dim
        base_types = (
            jax.ShapeDtypeStruct((l_dim, l_dim, 128), jnp.bfloat16),  # out
            jax.ShapeDtypeStruct((t_dim, 2), jnp.float32),            # stats
            jax.ShapeDtypeStruct((t_dim, y_cols), jnp.bfloat16),      # y
            jax.ShapeDtypeStruct((4, l_dim, l_dim), jnp.bfloat16),    # bias
            jax.ShapeDtypeStruct((t_dim, 128), jnp.bfloat16),         # o
            jax.ShapeDtypeStruct((4, l_dim, l_dim), jnp.float32),     # lse
        )
        if use_pool:
            if has_drop:
                return jax.ffi.ffi_call("tc2_fj_triattn_fwd_drop", base_types, vmap_method="sequential")(
                    x, key_mask_u8, row_valid_u8, wp_fold, wp_bare, wb_bare, b_bare, wp_f1, bvec_f1, bo, wo,
                    keep_u8, kr,
                    transposed=np.int32(transposed),
                    eps=np.float32(eps),
                    flags=np.int32(flags),
                )
            return jax.ffi.ffi_call("tc2_fj_triattn_fwd", base_types, vmap_method="sequential")(
                x, key_mask_u8, row_valid_u8, wp_fold, wp_bare, wb_bare, b_bare, wp_f1, bvec_f1, bo, wo,
                transposed=np.int32(transposed),
                eps=np.float32(eps),
                flags=np.int32(flags),
            )
        sc_bytes = max(1, int(lib.tc2_fj_triattn_fwd_scratch_bytes(l_dim, flags)))
        if has_drop:
            return _bf16_call(
                "tc2_fj_triattn_fwd_arena_drop",
                (*base_types, jax.ShapeDtypeStruct((sc_bytes,), jnp.uint8)),
                lt_mode=flags & TA_FLAG_USE_LT,
            )(
                x, key_mask_u8, row_valid_u8, wp_fold, wp_bare, wb_bare, b_bare, wp_f1, bvec_f1, bo, wo,
                keep_u8, kr,
                transposed=np.int32(transposed),
                eps=np.float32(eps),
                flags=np.int32(flags),
            )[:6]
        return _bf16_call(
            "tc2_fj_triattn_fwd_arena",
            (*base_types, jax.ShapeDtypeStruct((sc_bytes,), jnp.uint8)),
            lt_mode=flags & TA_FLAG_USE_LT,
        )(
            x, key_mask_u8, row_valid_u8, wp_fold, wp_bare, wb_bare, b_bare, wp_f1, bvec_f1, bo, wo,
            transposed=np.int32(transposed),
            eps=np.float32(eps),
            flags=np.int32(flags),
        )[:6]

    if has_drop:
        @jax.custom_vjp
        def _op_drop(x, key_mask_u8, row_valid_u8, wp_fold, wp_bare, wb_bare, b_bare, wp_f1, bvec_f1, w_plain, wp_b1, wb, bo, wo, gamma, keep_u8, kr):
            return _call_fwd(x, key_mask_u8, row_valid_u8, wp_fold, wp_bare, wb_bare, b_bare, wp_f1, bvec_f1, bo, wo, keep_u8, kr)[0]

        def _fwd_drop(x, key_mask_u8, row_valid_u8, wp_fold, wp_bare, wb_bare, b_bare, wp_f1, bvec_f1, w_plain, wp_b1, wb, bo, wo, gamma, keep_u8, kr):
            out, stats, y, bias, o, lse = _call_fwd(
                x, key_mask_u8, row_valid_u8, wp_fold, wp_bare, wb_bare, b_bare, wp_f1, bvec_f1, bo, wo, keep_u8, kr
            )
            res = (x, row_valid_u8, w_plain, wp_b1, wb, wo, gamma, y, bias, o, lse, stats, keep_u8, kr)
            return out, res

        def _bwd_drop(res, dout):
            x, row_valid_u8, w_plain, wp_b1, wb, wo, gamma, y, bias, o, lse, stats, keep_u8, kr = res
            l_dim = int(x.shape[0])
            dout_bf = jnp.asarray(dout, dtype=jnp.bfloat16)
            out_t = jax.ShapeDtypeStruct((l_dim, l_dim, 128), jnp.bfloat16)
            if use_pool:
                dpair = jax.ffi.ffi_call("tc2_fj_triattn_bwd_dx_drop", out_t, vmap_method="sequential")(
                    x, dout_bf, row_valid_u8, w_plain, wp_b1, wb, wo, gamma, y, bias, o, lse, stats,
                    keep_u8, kr,
                    transposed=np.int32(transposed),
                    flags=np.int32(flags),
                )
            else:
                sc_bytes = max(1, int(lib.tc2_fj_triattn_bwd_drop_scratch_bytes(l_dim, flags, 0)))
                dpair = _bf16_call(
                    "tc2_fj_triattn_bwd_dx_arena_drop",
                    (out_t, jax.ShapeDtypeStruct((sc_bytes,), jnp.uint8)),
                    lt_mode=flags & TA_FLAG_USE_LT,
                )(
                    x, dout_bf, row_valid_u8, w_plain, wp_b1, wb, wo, gamma, y, bias, o, lse, stats,
                    keep_u8, kr,
                    transposed=np.int32(transposed),
                    flags=np.int32(flags),
                )[0]
            return (dpair, *(None,) * 16)

        _op_drop.defvjp(_fwd_drop, _bwd_drop)
        return _op_drop

    @jax.custom_vjp
    def _op(x, key_mask_u8, row_valid_u8, wp_fold, wp_bare, wb_bare, b_bare, wp_f1, bvec_f1, w_plain, wp_b1, wb, bo, wo, gamma):
        return _call_fwd(x, key_mask_u8, row_valid_u8, wp_fold, wp_bare, wb_bare, b_bare, wp_f1, bvec_f1, bo, wo)[0]

    def _fwd(x, key_mask_u8, row_valid_u8, wp_fold, wp_bare, wb_bare, b_bare, wp_f1, bvec_f1, w_plain, wp_b1, wb, bo, wo, gamma):
        out, stats, y, bias, o, lse = _call_fwd(
            x, key_mask_u8, row_valid_u8, wp_fold, wp_bare, wb_bare, b_bare, wp_f1, bvec_f1, bo, wo
        )
        res = (x, row_valid_u8, w_plain, wp_b1, wb, wo, gamma, y, bias, o, lse, stats)
        return out, res

    def _bwd(res, dout):
        x, row_valid_u8, w_plain, wp_b1, wb, wo, gamma, y, bias, o, lse, stats = res
        l_dim = int(x.shape[0])
        dout_bf = jnp.asarray(dout, dtype=jnp.bfloat16)
        out_t = jax.ShapeDtypeStruct((l_dim, l_dim, 128), jnp.bfloat16)
        if use_pool:
            dpair = jax.ffi.ffi_call("tc2_fj_triattn_bwd_dx", out_t, vmap_method="sequential")(
                x, dout_bf, row_valid_u8, w_plain, wp_b1, wb, wo, gamma, y, bias, o, lse, stats,
                transposed=np.int32(transposed),
                flags=np.int32(flags),
            )
        else:
            sc_bytes = max(1, int(lib.tc2_fj_triattn_bwd_scratch_bytes(l_dim, flags, 0)))
            dpair = _bf16_call(
                "tc2_fj_triattn_bwd_dx_arena",
                (out_t, jax.ShapeDtypeStruct((sc_bytes,), jnp.uint8)),
                lt_mode=flags & TA_FLAG_USE_LT,
            )(
                x, dout_bf, row_valid_u8, w_plain, wp_b1, wb, wo, gamma, y, bias, o, lse, stats,
                transposed=np.int32(transposed),
                flags=np.int32(flags),
            )[0]
        return (dpair, *(None,) * 14)

    _op.defvjp(_fwd, _bwd)
    return _op


def _make_triattn_op_sm90(transposed: int, eps: float, add_res: bool):
    lib = _LIBS["triattn"]
    add_res_i = np.int32(1 if add_res else 0)

    def _call_fwd(x, key_mask_u8, row_valid_u8, w4, wb16, gb_f32, bo_f32, wo, gamma, beta):
        l_dim = int(x.shape[0])
        s_pad = ((l_dim + 63) // 64) * 64
        t_dim = l_dim * s_pad
        ntasks = 4 * ((l_dim + 1) // 2) * (s_pad // 64)
        out_types = (
            jax.ShapeDtypeStruct((l_dim, l_dim, 128), jnp.bfloat16),  # out
            jax.ShapeDtypeStruct((t_dim, 128), jnp.bfloat16),         # q
            jax.ShapeDtypeStruct((t_dim, 128), jnp.bfloat16),         # k
            jax.ShapeDtypeStruct((t_dim, 128), jnp.bfloat16),         # v
            jax.ShapeDtypeStruct((t_dim, 128), jnp.bfloat16),         # g
            jax.ShapeDtypeStruct((4, l_dim, s_pad), jnp.bfloat16),    # sbias [4, L, S_pad]
            jax.ShapeDtypeStruct((t_dim, 128), jnp.bfloat16),         # o
            jax.ShapeDtypeStruct((l_dim, 4, s_pad), jnp.float32),     # lse [N=L, H=4, S=S_pad]
            jax.ShapeDtypeStruct((2,), jnp.int32),                    # flags_ws
            jax.ShapeDtypeStruct((1,), jnp.int32),                    # sched_ws
            jax.ShapeDtypeStruct((1 + ntasks,), jnp.int32),           # fix_ws
            jax.ShapeDtypeStruct((1,), jnp.int32),                    # any_live_ws
        )
        return _bf16_call("tc2_fj_triattn_fwd", out_types)(
            x, key_mask_u8, row_valid_u8, w4, wb16, gb_f32, bo_f32, wo, gamma, beta,
            transposed=np.int32(transposed),
            eps=np.float32(eps),
            add_res=add_res_i,
        )

    @jax.custom_vjp
    def _op(x, key_mask_u8, row_valid_u8, w4, wb16, wb_f32, gb_f32, bo_f32, wo, gamma, beta):
        return _call_fwd(x, key_mask_u8, row_valid_u8, w4, wb16, gb_f32, bo_f32, wo, gamma, beta)[0]

    def _fwd(x, key_mask_u8, row_valid_u8, w4, wb16, wb_f32, gb_f32, bo_f32, wo, gamma, beta):
        out, q, k, v, g, sbias, o, lse, _fl, _sc, _fx, _al = _call_fwd(
            x, key_mask_u8, row_valid_u8, w4, wb16, gb_f32, bo_f32, wo, gamma, beta
        )
        res = (x, row_valid_u8, w4, wb_f32, gb_f32, wo, gamma, q, k, v, g, sbias, o, lse)
        return out, res

    def _bwd(res, dout):
        x, row_valid_u8, w4, wb_f32, gb_f32, wo, gamma, q, k, v, g, sbias, o, lse = res
        l_dim = int(x.shape[0])
        s_pad = ((l_dim + 63) // 64) * 64
        t_dim = l_dim * s_pad
        if hasattr(lib, "tc2_fj_triattn_slab_count_ns"):
            p_slabs = max(1, int(lib.tc2_fj_triattn_slab_count_ns(l_dim, s_pad)))
        else:
            p_slabs = max(1, int(lib.tc2_fj_triattn_slab_count(l_dim)))
        dout_bf = jnp.asarray(dout, dtype=jnp.bfloat16)
        out_types = (
            jax.ShapeDtypeStruct((l_dim, l_dim, 128), jnp.bfloat16),       # dpair
            jax.ShapeDtypeStruct((t_dim, 128), jnp.bfloat16),              # dO_ws
            jax.ShapeDtypeStruct((t_dim, 128), jnp.bfloat16),              # dG_ws
            jax.ShapeDtypeStruct((t_dim, 128), jnp.bfloat16),              # dq_ws
            jax.ShapeDtypeStruct((t_dim, 128), jnp.bfloat16),              # dk_ws
            jax.ShapeDtypeStruct((t_dim, 128), jnp.bfloat16),              # dv_ws
            jax.ShapeDtypeStruct((l_dim, 4, s_pad), jnp.float32),          # delta_ws
            jax.ShapeDtypeStruct((4, s_pad, s_pad), jnp.float32),          # dbias_ws
            jax.ShapeDtypeStruct((p_slabs, 4, s_pad, s_pad), jnp.float32), # slab_ws
        )
        dpair = _bf16_call("tc2_fj_triattn_bwd_dx", out_types)(
            x, dout_bf, row_valid_u8, w4, wb_f32, gb_f32, wo, gamma, q, k, v, g, sbias, o, lse,
            transposed=np.int32(transposed),
            eps=np.float32(eps),
            add_res=add_res_i,
        )[0]
        return (dpair, *(None,) * 10)

    _op.defvjp(_fwd, _bwd)
    return _op


def foldjet_triattn_residual(
    x: jax.Array,
    seq_mask_u8: jax.Array,
    *,
    ending: bool,
    wq: jax.Array,
    wk: jax.Array,
    wv: jax.Array,
    wg: jax.Array,
    wb: jax.Array,
    gb: jax.Array,
    wo: jax.Array,
    bo: jax.Array,
    gamma: jax.Array,
    beta: jax.Array,
    eps: float = 1e-5,
    add_res: bool = True,
    drop_keep: jax.Array | None = None,
    drop_kr: jax.Array | None = None,
) -> jax.Array:
    """Compute ``(x if add_res else 0) + TriangleAttention(x)`` via FoldJet CUDA XLA FFI.

    Hopper operates on the original pair tensor, rounding only internal workspaces
    to 64. SM80/SM120 round the external length to a multiple of 8 when needed.
    Uses standard AF2 ending-node transposed-bias orientation (``flip=False``).
    """
    gamma_f = gamma.astype(jnp.float32)
    beta_f = beta.astype(jnp.float32)
    if _is_sm90_loaded("triattn"):
        if drop_keep is not None or drop_kr is not None:
            raise ValueError("Fused FoldJet dropout is not supported on sm_90a TriAttn.")
        w4, wb16, wb_f32, gb_f32, bo_f32 = _triattn_pack_sm90_ffi(wq, wk, wv, wg, wb, gb, bo)
        op = _make_triattn_op_sm90(1 if ending else 0, float(eps), bool(add_res))
        return op(x, seq_mask_u8, seq_mask_u8, w4, wb16, wb_f32, gb_f32, bo_f32, wo, gamma_f, beta_f)

    has_drop = drop_keep is not None and drop_kr is not None
    if has_drop and not add_res:
        raise ValueError("Fused FoldJet dropout requires add_res=True.")
    orig_l = int(x.shape[0])
    pad_l = max(64, ((orig_l + 7) // 8) * 8)
    if pad_l != orig_l:
        p = pad_l - orig_l
        x_in = jnp.pad(x, ((0, p), (0, p), (0, 0)))
        m_in = jnp.pad(seq_mask_u8, ((0, p),), constant_values=0)
        k_in = jnp.pad(jnp.asarray(drop_keep, jnp.uint8), ((0, p), (0, 0)), constant_values=0) if has_drop else None
    else:
        x_in = x
        m_in = seq_mask_u8
        k_in = jnp.asarray(drop_keep, jnp.uint8) if has_drop else None

    flags = triattn_flags(add_residual=add_res)
    wp_fold, w_plain, wp_bare, wb_bare, b_bare, wp_f1, bvec_f1, wp_b1 = _triattn_pack_sm80_ffi(
        wq, wk, wv, wg, wb, gb, gamma_f, beta_f
    )
    op = _make_triattn_op_sm80(int(ending), float(eps), flags, _triattn_use_scratch_pool(), has_drop=has_drop)
    if has_drop:
        out = op(x_in, m_in, m_in, wp_fold, wp_bare, wb_bare, b_bare, wp_f1, bvec_f1,
                 w_plain, wp_b1, wb, bo, wo, gamma_f,
                 k_in, jnp.asarray(drop_kr, jnp.float32).reshape((1,)))
    else:
        out = op(x_in, m_in, m_in, wp_fold, wp_bare, wb_bare, b_bare, wp_f1, bvec_f1,
                 w_plain, wp_b1, wb, bo, wo, gamma_f)
    if pad_l != orig_l:
        return out[:orig_l, :orig_l, :]
    return out


# ----------------------------------------------------------------------------------------------------
# Haiku integration helpers
# ----------------------------------------------------------------------------------------------------

def _fj_scope(hk, name: str, *spec, param_dtype):
    with hk.experimental.name_scope(name):
        return {
            field: hk.get_parameter(field, shape, param_dtype, init=init)
            for field, shape, init in spec
        }


def _can_use_foldjet_trimul(tm_cfg, left_act, left_mask, pair_seq_mask) -> bool:
    if not foldjet_trimul_enabled() or pair_seq_mask is None:
        return False
    if _in_vmap(left_act, left_mask, pair_seq_mask):
        return False
    c = tm_cfg.config if hasattr(tm_cfg, "config") else tm_cfg
    eq = str(c.equation).replace(" ", "")
    if (
        left_act.dtype != jnp.bfloat16
        or left_act.ndim != 3
        or left_act.shape[0] != left_act.shape[1]
        or int(left_act.shape[-1]) != 128
        or int(c.num_intermediate_channel) != 128
        or left_mask.ndim != 2
        or left_mask.shape != left_act.shape[:2]
        or pair_seq_mask.ndim != 1
        or pair_seq_mask.shape[0] != left_act.shape[0]
        or eq not in ("ikc,jkc->ijc", "kjc,kic->ijc")
    ):
        return False
    l_dim = int(left_act.shape[0])
    if l_dim <= 0 or l_dim < trimul_min_l():
        return False
    if _trimul_is_sm90_target():
        if (l_dim % 64) != 0 and not foldjet_trimul_pad_enabled():
            return False
    else:
        if (l_dim % 16) != 0 or ((l_dim * l_dim) % 256) != 0:
            return False
    return ensure_registered("trimul")


def maybe_foldjet_trimul_residual(
    tm_mod, left_act, left_mask, pair_seq_mask, *,
    add_residual: bool = True,
    drop_keep: jax.Array | None = None, drop_kr: jax.Array | None = None,
):
    """Return FoldJet TriMul output (residual if ``add_residual`` else delta), or ``None``."""
    import haiku as hk

    if hk.running_init() or not _can_use_foldjet_trimul(tm_mod, left_act, left_mask, pair_seq_mask):
        return None
    dtype = left_act.dtype
    zeros = hk.initializers.Constant(0.0)
    ones = hk.initializers.Constant(1.0)
    c = tm_mod.config if hasattr(tm_mod, "config") else tm_mod
    outgoing = str(c.equation).replace(" ", "") == "ikc,jkc->ijc"
    if c.fuse_projection_weights:
        ln_in = _fj_scope(hk, "left_norm_input", ("scale", (128,), ones), ("offset", (128,), zeros), param_dtype=jnp.float32)
        proj = _fj_scope(hk, "projection", ("weights", (128, 256), zeros), ("bias", (256,), zeros), param_dtype=dtype)
        gate = _fj_scope(hk, "gate", ("weights", (128, 256), zeros), ("bias", (256,), ones), param_dtype=dtype)
        ln_out = _fj_scope(hk, "center_norm", ("scale", (128,), ones), ("offset", (128,), zeros), param_dtype=jnp.float32)
        wp, bp = proj["weights"].T, proj["bias"]
        wg, bg = gate["weights"].T, gate["bias"]
    else:
        ln_in = _fj_scope(hk, "layer_norm_input", ("scale", (128,), ones), ("offset", (128,), zeros), param_dtype=jnp.float32)
        lp = _fj_scope(hk, "left_projection", ("weights", (128, 128), zeros), ("bias", (128,), zeros), param_dtype=dtype)
        rp = _fj_scope(hk, "right_projection", ("weights", (128, 128), zeros), ("bias", (128,), zeros), param_dtype=dtype)
        lg = _fj_scope(hk, "left_gate", ("weights", (128, 128), zeros), ("bias", (128,), ones), param_dtype=dtype)
        rg = _fj_scope(hk, "right_gate", ("weights", (128, 128), zeros), ("bias", (128,), ones), param_dtype=dtype)
        ln_out = _fj_scope(hk, "center_layer_norm", ("scale", (128,), ones), ("offset", (128,), zeros), param_dtype=jnp.float32)
        wp = jnp.concatenate([lp["weights"], rp["weights"]], axis=1).T
        bp = jnp.concatenate([lp["bias"], rp["bias"]], axis=0)
        wg = jnp.concatenate([lg["weights"], rg["weights"]], axis=1).T
        bg = jnp.concatenate([lg["bias"], rg["bias"]], axis=0)
    out_p = _fj_scope(hk, "output_projection", ("weights", (128, 128), zeros), ("bias", (128,), zeros), param_dtype=dtype)
    gate_o = _fj_scope(hk, "gating_linear", ("weights", (128, 128), zeros), ("bias", (128,), ones), param_dtype=dtype)
    seq_u8 = (pair_seq_mask > 0.5).astype(jnp.uint8)
    return foldjet_trimul_residual(
        left_act, seq_u8, outgoing=outgoing,
        wp=wp, bp=bp, wg=wg, bg=bg,
        wo=out_p["weights"].T, bo=out_p["bias"],
        wgo=gate_o["weights"].T, bgo=gate_o["bias"],
        gi=ln_in["scale"], bi=ln_in["offset"],
        go=ln_out["scale"], bo_ln=ln_out["offset"],
        eps_in=1e-5, eps_out=1e-5,
        add_res=add_residual,
        drop_keep=drop_keep, drop_kr=drop_kr,
    )


def _can_use_foldjet_triattn(ta_cfg, pair_act, pair_mask, pair_seq_mask, global_config=None) -> bool:
    if not foldjet_triattn_enabled() or pair_seq_mask is None:
        return False
    if _in_vmap(pair_act, pair_mask, pair_seq_mask):
        return False
    c = ta_cfg.config if hasattr(ta_cfg, "config") else ta_cfg
    gc = global_config if global_config is not None else ta_cfg.global_config
    if (
        gc.get("subbatch_size") is not None
        or pair_act.dtype != jnp.bfloat16
        or pair_act.ndim != 3
        or pair_act.shape[0] != pair_act.shape[1]
        or int(pair_act.shape[-1]) != 128
        or pair_mask.ndim != 2
        or pair_mask.shape != pair_act.shape[:2]
        or pair_seq_mask.ndim != 1
        or pair_seq_mask.shape[0] != pair_act.shape[0]
        or str(c.orientation) not in ("per_row", "per_column")
        or not bool(c.gating)
        or int(c.num_head) != 4
        or int(c.get("key_dim", 128)) != 128
        or int(c.get("value_dim", 128)) != 128
    ):
        return False
    l_dim = int(pair_act.shape[0])
    if l_dim < 64:
        return False
    if l_dim % 8 and not _is_sm90_target("triattn") and not foldjet_triattn_pad_enabled():
        return False
    return ensure_registered("triattn")


def maybe_foldjet_triattn_residual(
    ta_mod, pair_act, pair_mask, pair_seq_mask, global_config=None, *,
    add_residual: bool = True,
    drop_keep: jax.Array | None = None, drop_kr: jax.Array | None = None,
):
    """Return FoldJet TriAttn output (residual if ``add_residual`` else delta), or ``None``."""
    import haiku as hk

    if hk.running_init() or not _can_use_foldjet_triattn(
        ta_mod, pair_act, pair_mask, pair_seq_mask, global_config=global_config
    ):
        return None
    dtype = pair_act.dtype
    zeros = hk.initializers.Constant(0.0)
    ones = hk.initializers.Constant(1.0)
    c = ta_mod.config if hasattr(ta_mod, "config") else ta_mod
    ending = str(c.orientation) == "per_column"
    ln_q = _fj_scope(hk, "query_norm", ("scale", (128,), ones), ("offset", (128,), zeros), param_dtype=jnp.float32)
    feat_2d_w = hk.get_parameter("feat_2d_weights", shape=(128, 4), dtype=dtype, init=zeros)
    attn = _fj_scope(
        hk, "attention",
        ("query_w", (128, 4, 32), zeros),
        ("key_w", (128, 4, 32), zeros),
        ("value_w", (128, 4, 32), zeros),
        ("gating_w", (128, 4, 32), zeros),
        ("gating_b", (4, 32), ones),
        ("output_w", (4, 32, 128), zeros),
        ("output_b", (128,), zeros),
        param_dtype=dtype,
    )
    seq_u8 = (pair_seq_mask > 0.5).astype(jnp.uint8)
    return foldjet_triattn_residual(
        pair_act, seq_u8, ending=ending,
        wq=attn["query_w"].reshape((128, 128)).T,
        wk=attn["key_w"].reshape((128, 128)).T,
        wv=attn["value_w"].reshape((128, 128)).T,
        wg=attn["gating_w"].reshape((128, 128)).T,
        wb=feat_2d_w.T,
        gb=attn["gating_b"].reshape((128,)),
        wo=attn["output_w"].reshape((128, 128)).T,
        bo=attn["output_b"],
        gamma=ln_q["scale"],
        beta=ln_q["offset"],
        eps=1e-5,
        add_res=add_residual,
        drop_keep=drop_keep, drop_kr=drop_kr,
    )
