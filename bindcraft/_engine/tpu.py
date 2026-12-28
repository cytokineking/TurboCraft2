# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
# Governed by the Ariax Bio Source-Available License 1.1 (see LICENSE).
"""Thin Cloud TPU adapter onto ariax_formers.af2 public TPU API (JAX-free at import time)."""
from contextlib import nullcontext
import os

from . import (
    _has_tpu_device_files,
    _local_tpu_chip_indices,
    ariax_formers_available,
    enabled,
    tpu_requested,
    warn_missing_ariax_formers_once,
)

DEFAULT_RESIDENT_SAVE_MODE = "mid"
MAX_RESIDENT_PAIR_N = 192
RESIDENT_SAVE_MODES = ("none", "mid", "ab", "abz")
TRIMUL_MOSAIC_CHANNELS = 128


def _padded_tile_n(n):
    return ((n + 127) // 128) * 128


def _unsupported(*args, **kwargs):
    return False


def _no_result(*args, **kwargs):
    return None


def _empty_dict(*args, **kwargs):
    return {}


def _empty_tuple(*args, **kwargs):
    return ()


def _empty_str(*args, **kwargs):
    return ""


def _identity(x, *args, **kwargs):
    return x


def _default_unchunked_len(*args, **kwargs):
    return 384


def _off(*args, **kwargs):
    return "off"


def _zero(*args, **kwargs):
    return 0.0


def _capture_noop():
    return nullcontext([])


def _fallback_is_tpu():
    try:
        import jax

        return jax.default_backend().lower() == "tpu"
    except Exception:
        return False


if ariax_formers_available():
    from ariax_formers import af2

    backend = af2.get_tpu_af2_backend()
    tpu_ops = af2.tpu_ops
    platform_selector_tokens = tpu_ops.platform_selector_tokens
    discover_tpu_chips = tpu_ops.discover_tpu_chips
    resolve_tpu_chip_selection = tpu_ops.resolve_tpu_chip_selection
    tpu_accelerator_name = tpu_ops.tpu_accelerator_name
    tpu_present = tpu_ops.tpu_present
    visible_tpu_chips = tpu_ops.visible_tpu_chips
    is_v6e_or_newer = tpu_ops.is_v6e_or_newer
else:
    backend = tpu_ops = None
    TpuRuntimePolicy = ()
    parse_tpu_complex_vmap_b = None
    tpu_triangle_attention_bhds = get_tpu_hw = None
    is_tpu = _fallback_is_tpu
    capture_tri_attn_events = _capture_noop
    tri_attn_mode_override_context = tpu_runtime_policy_context = nullcontext
    tpu_deferred_pair_updates = tpu_remat_fallback_ladder = tri_attn_fallback_ladder = _empty_tuple
    tpu_ipa_mode = _off
    effective_tpu_hbm_gib = _zero
    active_tpu_runtime_policy = mosaic_policy = tpu_info = _no_result
    resolve_tpu_runtime_policy = tpu_transition_forward = _no_result
    tpu_outer_product_mean_forward = tpu_fused_pair_residual = _no_result
    tpu_triattn_fused_forward = tpu_triangle_ln_bias = tpu_resident_trimul_inputs = _no_result
    compute_ipa_attn_qk_point_hqk = active_ln_fast_variance_arg = _no_result
    tpu_attention_forward = tpu_layernorm_forward = tpu_opm_epilogue_forward = _no_result
    tpu_pair_step = tpu_resident_trimul_forward = tpu_tri_mul_forward = _no_result
    tpu_tri_mul_mosaic_forward = pallas_ln_proj_bias_bf16 = configure_tpu_persistent_cache = _no_result
    tpu_runtime_summary = _empty_dict
    resolve_chip_kind = tpu_tri_attn_impl_env = _empty_str
    recommended_tpu_unchunked_max_len = _default_unchunked_len
    tpu_pair_boundary = _identity
    stop_grad_params_enabled = _unsupported
    can_use_pallas_opm_epilogue = is_tpu_v5p = tpu_tri_attn_available = _unsupported
    tpu_ln_proj_bias_enabled = tpu_ln_proj_bias_passthrough_enabled = _unsupported
    tpu_needs_prev_layernorm_barrier = tpu_fast_ipa_enabled = is_vmem_compile_error = _unsupported
    ops = {}

    def platform_selector_tokens(mapping):
        raw = mapping.get("JAX_PLATFORMS") or mapping.get("JAX_PLATFORM_NAME", "")
        return [token.strip().lower() for token in raw.split(",") if token.strip()]

    def tpu_present(env=None):
        mapping = os.environ if env is None else env
        return (
            bool(mapping.get("TPU_ACCELERATOR_TYPE") or mapping.get("TPU_VISIBLE_CHIPS")
                 or mapping.get("TPU_LIBRARY_PATH") or mapping.get("XRT_TPU_CONFIG"))
            or _has_tpu_device_files(mapping)
        )

    def tpu_accelerator_name():
        return os.environ.get("TPU_ACCELERATOR_TYPE")

    def discover_tpu_chips(env=None):
        mapping = os.environ if env is None else env
        raw_vis = str(mapping.get("TPU_VISIBLE_CHIPS") or "").strip()
        if raw_vis:
            return [tok.strip() for tok in raw_vis.split(",") if tok.strip()]
        local = _local_tpu_chip_indices()
        if local:
            return local
        return ["0"] if (tpu_present(mapping) or tpu_requested(mapping)) else []

    def visible_tpu_chips(env=None):
        mapping = os.environ if env is None else env
        return discover_tpu_chips(mapping) if tpu_requested(mapping) else []

    def resolve_tpu_chip_selection(chips, selector):
        if selector in (None, "", "all"):
            return list(chips), []
        tokens = selector if isinstance(selector, (tuple, list)) else str(selector).split(",")
        tokens = [str(t).strip() for t in tokens if str(t).strip()]
        if not tokens:
            return list(chips), []
        ordinals = {str(i): chip for i, chip in enumerate(chips)}
        physical = {chip: chip for chip in chips}
        use_physical = all(t in physical for t in tokens) and any(t not in ordinals for t in tokens)
        aliases = physical if use_physical else physical | ordinals
        selected = dict.fromkeys(aliases[t] for t in tokens if t in aliases)
        return list(selected), [t for t in tokens if t not in aliases]

    def is_v6e_or_newer():
        return False


_TPU_PUBLIC_OPS = frozenset({
    "TpuRuntimePolicy",
    "active_ln_fast_variance_arg",
    "active_tpu_runtime_policy",
    "capture_tri_attn_events",
    "configure_tpu_persistent_cache",
    "effective_tpu_hbm_gib",
    "get_tpu_hw",
    "is_tpu",
    "is_tpu_v5p",
    "is_vmem_compile_error",
    "mosaic_policy",
    "pallas_ln_proj_bias_bf16",
    "parse_tpu_complex_vmap_b",
    "recommended_tpu_unchunked_max_len",
    "resolve_chip_kind",
    "stop_grad_params_enabled",
    "tpu_attention_forward",
    "tpu_deferred_pair_updates",
    "tpu_fused_pair_residual",
    "tpu_info",
    "tpu_layernorm_forward",
    "tpu_ln_proj_bias_enabled",
    "tpu_ln_proj_bias_passthrough_enabled",
    "tpu_needs_prev_layernorm_barrier",
    "tpu_opm_epilogue_forward",
    "tpu_pair_boundary",
    "tpu_pair_step",
    "tpu_resident_trimul_forward",
    "tpu_resident_trimul_inputs",
    "tpu_runtime_policy_context",
    "tpu_tri_attn_available",
    "tpu_tri_attn_impl_env",
    "tpu_triangle_ln_bias",
    "tpu_triattn_fused_forward",
    "tri_attn_fallback_ladder",
    "tri_attn_mode_override_context",
})


def _lazy(name):
    return globals()[name] if name in globals() else __getattr__(name)


def __getattr__(name):
    if backend is None:
        raise AttributeError(name)
    if name == "ops":
        val = backend.get_kernel_ops()
        globals()[name] = val
        return val
    op_map = {
        "resolve_tpu_runtime_policy": lambda: backend.resolve_policy,
        "tpu_runtime_summary": lambda: backend.runtime_summary,
        "tpu_transition_forward": lambda: _lazy("ops")["transition"].forward_haiku,
        "tpu_tri_mul_forward": lambda: _lazy("ops")["trimul"].forward_haiku,
        "tpu_tri_mul_mosaic_forward": lambda: _lazy("ops")["trimul"].forward_mosaic_haiku,
        "tpu_triangle_attention_bhds": lambda: _lazy("ops")["triattn"].bhds,
        "tpu_outer_product_mean_forward": lambda: _lazy("ops")["opm"].forward_haiku,
        "can_use_pallas_opm_epilogue": lambda: _lazy("ops")["opm"].can_use,
        "compute_ipa_attn_qk_point_hqk": lambda: _lazy("ops")["ipa"],
        "tpu_ipa_mode": lambda: _lazy("ops")["ipa"].mode,
        "tpu_fast_ipa_enabled": lambda: _lazy("ops")["ipa"].enabled,
        "tpu_remat_fallback_ladder": lambda: _lazy("ops")["remat"].fallback_ladder,
    }
    if name in op_map:
        val = op_map[name]()
        globals()[name] = val
        return val
    if name in _TPU_PUBLIC_OPS:
        val = getattr(tpu_ops, name)
        globals()[name] = val
        return val
    raise AttributeError(name)


def is_tpu_backend() -> bool:
    """Pure hardware check: True on Cloud TPU regardless of fast_kernels or ariax-formers."""
    return bool(_lazy("is_tpu")())


def tpu_native_available() -> bool:
    """Return True when AriaxFormers Pallas TPU kernels are allowed and available."""
    if not enabled("tpu") or not is_tpu_backend():
        return False
    if backend is None:
        warn_missing_ariax_formers_once("tpu")
        return False
    return True


def resolve_tpu_remat_policy(global_config, *, seq_len=None, **kwargs):
    if backend is None:
        return "block"
    return backend.select_remat_policy(seq_len, global_config=global_config, **kwargs)


def wrap_tpu_remat(fn, global_config, **kwargs):
    if tpu_native_available():
        return _lazy("ops")["remat"].wrap(fn, global_config, **kwargs)
    import haiku as hk

    return hk.remat(fn, prevent_cse=True) if global_config.get("use_remat", True) else fn


def run_tpu_layer_stack(num_blocks, fn, init_x, global_config, *, use_rng=True, name=None, **kwargs):
    if tpu_native_available():
        return _lazy("ops")["remat"].run_layer_stack(
            num_blocks, fn, init_x, global_config, use_rng=use_rng, name=name, **kwargs)
    from bindcraft.af.alphafold.model import layer_stack

    block = wrap_tpu_remat(fn, global_config)
    return layer_stack.layer_stack(num_blocks, use_rng=use_rng, name=name)(block)(init_x)
