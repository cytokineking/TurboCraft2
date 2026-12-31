# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
# Governed by the Ariax Bio Source-Available License 1.2 (see LICENSE).
"""Thin Metal adapter onto ariax_formers.af2 public Metal API (JAX-free at import time)."""

from . import (
    ariax_formers_available,
    enabled,
    metal_requested,
    warn_missing_ariax_formers_once,
)

if ariax_formers_available():
    from ariax_formers import af2

    backend = af2.get_metal_af2_backend()
    metal_ops = af2.metal_ops
    memory = metal_ops.memory
    is_metal_device_active = metal_ops.is_metal_device_active
    maybe_clear_metal_cache = metal_ops.maybe_clear_metal_cache
    memory_budget_bytes = metal_ops.memory_budget_bytes
    system_memory_ceiling_bytes = metal_ops.system_memory_ceiling_bytes
    verify_metal_backend = metal_ops.verify_metal_backend
    ENV_DESIGN_SLOT_COMPACT = metal_ops.ENV_DESIGN_SLOT_COMPACT
    ENV_NATIVE_BATCHED_FFI = metal_ops.ENV_NATIVE_BATCHED_FFI
    ENV_TRUNK_TIER = metal_ops.ENV_TRUNK_TIER
    caps_has_evo_trunk_grad = metal_ops.caps_has_evo_trunk_grad
    caps_has_governor_trunk = metal_ops.caps_has_governor_trunk
    record_kernel_dispatch = metal_ops.record_kernel_dispatch
else:
    backend = metal_ops = memory = None
    ENV_DESIGN_SLOT_COMPACT = "TC2_METAL_DESIGN_SLOT_COMPACT"
    ENV_NATIVE_BATCHED_FFI = "TC2_METAL_NATIVE_BATCHED_FFI"
    ENV_TRUNK_TIER = "TC2_METAL_TRUNK_TIER"

    def is_metal_device_active():
        import jax

        device = getattr(jax.config, "jax_default_device", None)
        if device is not None:
            return str(getattr(device, "platform", "") or "").lower() == "metal"
        return str(jax.default_backend()).lower() == "metal"

    def caps_has_evo_trunk_grad(caps):
        return False

    caps_has_governor_trunk = caps_has_evo_trunk_grad

    def record_kernel_dispatch(name):
        pass

    def memory_budget_bytes():
        return None

    system_memory_ceiling_bytes = memory_budget_bytes

    def maybe_clear_metal_cache(*, force=False):
        return None

    def verify_metal_backend():
        import jax

        if jax.default_backend().lower() != "metal":
            raise RuntimeError("JAX did not select Metal")


def is_metal_backend() -> bool:
    """Pure hardware check: True on Apple Metal regardless of fast_kernels or ariax-formers."""
    return bool(is_metal_device_active())


def metal_native_available() -> bool:
    """Return True when AriaxFormers native Metal kernels are allowed and available."""
    if not enabled("metal") or not is_metal_backend():
        return False
    if backend is None:
        warn_missing_ariax_formers_once("metal")
        return False
    return True


def flash_ipa_enabled() -> bool:
    return metal_native_available() and backend.is_eligible("ipa")


def flash_ipa_fused_ln_enabled() -> bool:
    return metal_native_available() and bool(metal_ops.flash_ipa_fused_ln_enabled())


def prepare_weights(params, *, model_config=None):
    """Pack Metal Evoformer (and optional Extra MSA) weight slabs directly."""
    if backend is None:
        return None
    ee = getattr(model_config, "embeddings_and_evoformer", None) if model_config is not None else None
    num_blocks = int(getattr(ee, "evoformer_num_block", 48) or 48)
    extra_blocks = int(getattr(ee, "extra_msa_stack_num_block", 4) or 4)
    caps = metal_ops.metal_plugin_capabilities()
    evo = backend.pack_evo_slab(params, num_blocks=num_blocks, as_jax=True)
    extra = (
        backend.pack_extra_slab(params, num_blocks=extra_blocks, as_jax=True)
        if metal_ops.native_trunk_grad_available(caps)
        else None
    )
    return evo, extra


_METAL_OP_NAMESPACES = frozenset({"kernels", "trunk", "ipa", "post", "template"})


def __getattr__(name):
    if name in _METAL_OP_NAMESPACES and metal_ops is not None:
        globals()[name] = metal_ops
        return metal_ops
    raise AttributeError(name)


def metal_tri_attn_seam(spec, pair, mask, pending, safe_key, use_dropout, *, skip_drop, kv_perm=None):
    """Keep attention and its Haiku namespace in TurboCraft2."""
    from bindcraft.af.alphafold.model import modules

    updated = metal_ops.materialize_pair_seam(pair, pending)
    config = spec.config
    attention = modules.TriangleAttention(config, spec.global_config, name=spec.name)
    delta = attention(updated, mask, kv_perm=kv_perm)
    return updated, metal_ops.make_drop_seam(
        delta, None, False, safe_key, getattr(config, "dropout_rate", 0.0), use_dropout,
        skip_drop=skip_drop, orientation=config.orientation, shared_dropout=config.shared_dropout,
    )


def metal_pair_transition_seam(spec, pair, mask, pending):
    """Use the native seam when eligible and TurboCraft2's Transition for the fallback."""
    import math
    import jax.numpy as jnp
    from bindcraft.af.alphafold.model import modules

    channels = pair.shape[-1]
    decision = metal_ops.select_pair_transition_policy(
        caps=metal_ops.metal_plugin_capabilities(), c_in=channels,
        c_hidden=int(channels * spec.config.num_intermediate_factor),
        num_rows=math.prod(pair.shape[:-1]), dtype_is_bf16=pair.dtype == jnp.bfloat16,
        subbatch_size=spec.global_config.subbatch_size,
    )
    if decision.enabled:
        return metal_ops.metal_pair_transition_seam(spec, pair, mask, pending)
    metal_ops.record_kernel_fallback(decision.reason)
    updated = metal_ops.materialize_pair_seam(pair, pending)
    transition = modules.Transition(spec.config, spec.global_config, name=spec.name)
    return updated + transition(updated, mask)
