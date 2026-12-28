# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
# Governed by the Ariax Bio Source-Available License 1.1 (see LICENSE).
"""Thin CUDA adapter onto ariax_formers.af2/core, separating hardware from native kernels."""
from contextlib import nullcontext
from importlib import import_module
from types import SimpleNamespace

from . import (
    ariax_formers_available,
    enabled,
    warn_missing_ariax_formers_once,
)

_API_CACHE = None
_API_LOADED = False
_NON_NVIDIA_MARKERS = (
    "metal", "amd", "radeon", "instinct", "rocm", "gfx", "apple", "intel", "arc",
)


def _load_api():
    global _API_CACHE, _API_LOADED
    if _API_LOADED:
        return _API_CACHE
    if not ariax_formers_available():
        _API_CACHE = None
        _API_LOADED = True
        return None
    af2 = import_module("ariax_formers.af2")

    _API_CACHE = SimpleNamespace(
        ensure_trunk_registered=af2.ensure_trunk_registered,
        native_trunk_eligible=af2.native_trunk_eligible,
        pack_model_evoformer_slab=af2.pack_model_evoformer_slab,
        pack_model_tmpl64_slab=af2.pack_model_tmpl64_slab,
        pack_model_extra_msa_slab=af2.pack_model_extra_msa_slab,
        pack_model_sm_slab=af2.pack_model_sm_slab,
        try_run_native_evoformer_stack=af2.try_run_native_evoformer_stack,
        try_run_native_extra_msa_stack=af2.try_run_native_extra_msa_stack,
        try_run_native_template_stack=af2.try_run_native_template_stack,
        try_run_native_structure_module=af2.try_run_native_structure_module,
        can_prepack_multimer_pass_dropouts=af2.can_prepack_multimer_pass_dropouts,
        pack_pass_dropouts=af2.pack_pass_dropouts,
        monomer_native_trunk_eligible=af2.monomer_native_trunk_eligible,
        pack_monomer_evoformer_slab=af2.pack_monomer_evoformer_slab,
        pack_monomer_extra_msa_slab=af2.pack_monomer_extra_msa_slab,
        try_run_native_monomer_evoformer_stack=af2.try_run_native_monomer_evoformer_stack,
        try_run_native_monomer_extra_msa_stack=af2.try_run_native_monomer_extra_msa_stack,
        external_tape_stats=getattr(af2, "external_tape_stats", None),
        release_external_tape_pool=getattr(af2, "release_external_tape_pool", None),
    )
    _API_LOADED = True
    return _API_CACHE


def __getattr__(name):
    if name == "api":
        return _load_api()
    if name == "cuda_env":
        val = import_module("ariax_formers.core.cuda_env") if ariax_formers_available() else None
        globals()[name] = val
        return val
    raise AttributeError(name)


def is_cuda_backend() -> bool:
    """Pure hardware check: True on NVIDIA CUDA (never ROCm/Metal) regardless of fast_kernels."""
    if ariax_formers_available():
        return bool(import_module("ariax_formers.core.cuda_env").is_cuda_backend())
    try:
        import jax

        dev = getattr(jax.config, "jax_default_device", None)
        if dev is not None:
            plat = str(getattr(dev, "platform", "") or "").lower()
            if plat not in ("gpu", "cuda"):
                return False
            devs = [dev]
        else:
            if str(jax.default_backend()).lower() not in ("gpu", "cuda"):
                return False
            devs = list(jax.devices())
        if not devs:
            return False
        for d in devs:
            kind = str(getattr(d, "device_kind", "") or "").lower()
            plat_ver = str(getattr(getattr(d, "client", None), "platform_version", "") or "").lower()
            if any(m in kind for m in _NON_NVIDIA_MARKERS) or any(m in plat_ver for m in ("rocm", "hip", "metal")):
                return False
        return True
    except Exception:
        return False


def cuda_native_available() -> bool:
    """Return True when AriaxFormers native CUDA kernels are allowed and available."""
    if not enabled("cuda") or not is_cuda_backend():
        return False
    if not ariax_formers_available():
        warn_missing_ariax_formers_once("cuda")
        return False
    return True


def cuda_compute_capability() -> tuple[int, int]:
    if not is_cuda_backend():
        return (0, 0)
    if ariax_formers_available():
        return import_module("ariax_formers.core.cuda_env").cuda_compute_capability()
    try:
        import jax

        devs = jax.devices("gpu")
        raw = getattr(devs[0], "compute_capability", None) if devs else None
        if isinstance(raw, str) and "." in raw:
            maj, mn = raw.split(".", 1)
            return (int(maj), int(mn))
    except Exception:
        pass
    return (0, 0)


def device_id() -> int:
    if not ariax_formers_available() or not is_cuda_backend():
        return 0
    return int(import_module("ariax_formers.af2").device_ordinal())


def preload_libraries() -> None:
    if ariax_formers_available() and is_cuda_backend():
        import_module("ariax_formers.core.cuda_env").preload_nvidia_pip_libs()


def cmdbuf_enabled() -> bool:
    if not ariax_formers_available():
        return False
    return bool(import_module("ariax_formers.core.env").cmdbuf_enabled())


def native_trunk_enabled() -> bool:
    if not cuda_native_available():
        return False
    return bool(import_module("ariax_formers.af2").native_trunk_enabled())


def native_aux_enabled() -> bool:
    if not native_trunk_enabled():
        return False
    env = import_module("ariax_formers.core.env")
    return env.get_env_bool("AFM_NATIVE_AUX", ("BC2_CUDA_NATIVE_AUX",), default=True)


def native_sm_enabled() -> bool:
    if not native_trunk_enabled():
        return False
    env = import_module("ariax_formers.core.env")
    return env.get_env_bool("AFM_NATIVE_SM", ("BC2_CUDA_NATIVE_SM",), default=True)


def monomer_native_trunk_enabled() -> bool:
    if not cuda_native_available():
        return False
    return bool(import_module("ariax_formers.af2").monomer_native_trunk_enabled())


def monomer_native_extra_enabled() -> bool:
    return monomer_native_trunk_enabled() and native_aux_enabled()


def native_trunk_env_signature() -> tuple:
    if not ariax_formers_available():
        return ()
    return import_module("ariax_formers.af2").native_trunk_env_signature()


def runtime_fingerprint(*, precision=None, reference: bool = False):
    """Return the CUDA Af2Runtime fingerprint dict via ariax_formers.af2 (or None)."""
    if not ariax_formers_available():
        return None
    af2 = import_module("ariax_formers.af2")
    return af2.create_runtime(backend="cuda", precision=precision, reference=reference).fingerprint()


def prepare_dispatch() -> None:
    """Register the native trunk DSO pair when CUDA native dispatch is active."""
    if not native_trunk_enabled():
        return
    a = _load_api()
    if a is not None:
        a.ensure_trunk_registered(cmdbuf=cmdbuf_enabled())


def multi_state_context(state_lengths=()):
    """Bind multi-state count/lengths during CUDA native trunk tracing or packing."""
    if len(state_lengths) > 1 and native_trunk_enabled():
        return import_module("ariax_formers.af2").multi_state_count_context(
            len(state_lengths), state_lengths=state_lengths,
        )
    return nullcontext()


def extra_mask_proof():
    """Issue a provenance token proving extra_msa_mask is statically empty."""
    if native_trunk_enabled():
        return import_module("ariax_formers.af2").extra_mask_proof()
    return None


def valid_mask_proof(proof) -> bool:
    if proof is None or not ariax_formers_available():
        return False
    return bool(import_module("ariax_formers.af2").valid_extra_mask_proof(proof))


def pack_monomer(params, *, state_lengths, blocks, extra_blocks, cmdbuf):
    a = _load_api()
    if a is None:
        return {"evo": None, "tmpl": None, "extra": None, "sm": None}
    with multi_state_context(state_lengths):
        return {
            "evo": a.pack_monomer_evoformer_slab(params, num_blocks=blocks, cmdbuf=cmdbuf),
            "tmpl": None,
            "extra": a.pack_monomer_extra_msa_slab(
                params, num_blocks=extra_blocks, cmdbuf=cmdbuf,
            ) if extra_blocks else None,
            "sm": None,
        }


def pack_multimer(params, *, state_lengths, blocks, template_blocks, extra_blocks, sm, cmdbuf):
    a = _load_api()
    if a is None:
        return {"evo": None, "tmpl": None, "extra": None, "sm": None}
    with multi_state_context(state_lengths):
        return {
            "evo": a.pack_model_evoformer_slab(params, num_blocks=blocks, cmdbuf=cmdbuf),
            "tmpl": a.pack_model_tmpl64_slab(
                params, num_blocks=template_blocks, cmdbuf=cmdbuf,
            ) if template_blocks else None,
            "extra": a.pack_model_extra_msa_slab(
                params, num_blocks=extra_blocks, cmdbuf=cmdbuf,
            ) if extra_blocks else None,
            "sm": a.pack_model_sm_slab(params, cmdbuf=cmdbuf) if sm else None,
        }


def extra_stack_carry(key, blocks, *, opm_first):
    carry, _, _ = import_module("ariax_formers.af2").pack_evo_stack_keys(
        key, blocks, opm_first=opm_first,
    )
    return carry


def external_tape_mapped_bytes() -> int:
    """Return total mapped external CUDA tape bytes across Main+Extra slots (0 if unavailable)."""
    if not native_trunk_enabled():
        return 0
    a = _load_api()
    stats_fn = getattr(a, "external_tape_stats", None) if a is not None else None
    if stats_fn is None:
        return 0
    total = 0
    for slot in (0, 1):
        try:
            info = stats_fn(slot=slot)
            if isinstance(info, dict):
                total += max(0, int(info.get("mapped_bytes") or 0))
        except Exception:
            pass
    return total


def release_external_tape_pool() -> bool:
    """Release mapped external CUDA tape pool slots via the public ariax_formers.af2 API."""
    if not native_trunk_enabled():
        return False
    a = _load_api()
    release_fn = getattr(a, "release_external_tape_pool", None) if a is not None else None
    if release_fn is None:
        return False
    try:
        release_fn()
        return True
    except Exception:
        return False
