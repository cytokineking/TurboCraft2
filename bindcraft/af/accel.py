# Portions Copyright (c) 2026 Martin Pacesa, University of Zurich, and the BindCraft2 contributors (see LICENSES/BindCraft2-SAL.txt).
# Modifications and additions Copyright (c) 2026 Ariax Bio, LLC (see LICENSE).
# SPDX-License-Identifier: LicenseRef-BindCraft2-SAL AND LicenseRef-AriaxBio-SAL-1.1
from bindcraft._engine import kernel_env
from bindcraft._engine import cuda as cuda_engine
from bindcraft.af import cuda_fallback
from bindcraft._engine import metal as metal_engine
from bindcraft import _engine
import contextlib
import functools
import os
import warnings

import jax
from bindcraft._engine import tpu
import jax.numpy as jnp


LOGIT_CLIP = 1e8

MIN_FUSED_LENGTH = 16

FUSED_DTYPES = (jnp.bfloat16, jnp.float16)

_FALSE_VALUES = frozenset({'0', 'false', 'f', 'no', 'n', 'off'})
_TRUE_VALUES = frozenset({'1', 'true', 't', 'yes', 'y', 'on'})

BF16_WEIGHT_RESIDENCY_ENV = 'BC2_BF16_WEIGHT_RESIDENCY'
METAL_BF16_WEIGHT_RESIDENCY_ENV = 'TC2_METAL_BF16_WEIGHT_RESIDENCY'
METAL_MSACOL2_OPT_ENV = 'TC2_METAL_MSACOL2_OPT'
METAL_REC0_BB_ONLY_ENV = 'TC2_METAL_REC0_BB_ONLY'
METAL_FAST_IPA_ENV = 'TC2_METAL_FAST_IPA'
METAL_FAST_IPA_IJH_MODE_ENV = 'TC2_METAL_FAST_IPA_IJH_MODE'
METAL_OPM_FAST_ENV = 'TC2_METAL_OPM_FAST'

_OPERATOR_THREEFRY_ENV_SET = bool(os.environ.get('JAX_THREEFRY_GPU_KERNEL_LOWERING', '').strip())


def _backend_feature_enabled(
    cuda_env: str | None = None,
    *,
    metal_env: str | None = None,
    fallback_cuda_env: str | None = None,
    default_on_cuda: bool = True,
    default_on_metal: bool = True,
) -> bool:
    """Resolve an exact algebraic model toggle across Metal and CUDA backends.

    On Metal, checks ``metal_env`` first (allowing ``=0`` opt-out or ``=1`` opt-in),
    then falls back to ``cuda_env`` / ``fallback_cuda_env`` aliases if set, and
    otherwise returns ``default_on_metal``. On non-Metal backends, preserves the
    exact ``BC2_CUDA_*`` / ``is_cuda_backend()`` resolution semantics.
    """
    if not fast_kernels_enabled():
        return False
    if metal_engine.is_metal_backend():
        for env_name in (metal_env, cuda_env, fallback_cuda_env):
            if env_name is not None:
                raw = kernel_env(env_name, '').strip().lower()
                if raw:
                    return raw in _TRUE_VALUES
        return bool(default_on_metal)
    for env_name in (cuda_env, fallback_cuda_env):
        if env_name is not None:
            raw = kernel_env(env_name, '').strip().lower()
            if raw:
                return raw in _TRUE_VALUES
    return bool(default_on_cuda) and cuda_engine.is_cuda_backend()


def bf16_weight_residency_enabled() -> bool:
    """Return True when BF16 residency for verified Evoformer weight matrices is enabled.

    Defaults to enabled on Metal and NVIDIA CUDA backends unless disabled via
    ``TC2_METAL_BF16_WEIGHT_RESIDENCY=0`` (Metal) or ``BC2_BF16_WEIGHT_RESIDENCY=0``.
    TPU may override the shared flag via BC2_TPU_BF16_WEIGHTS.
    """
    if not fast_kernels_enabled():
        return False
    if metal_engine.is_metal_backend():
        metal_raw = kernel_env(METAL_BF16_WEIGHT_RESIDENCY_ENV, '').strip().lower()
        if metal_raw:
            return metal_raw in _TRUE_VALUES
        shared_raw = kernel_env(BF16_WEIGHT_RESIDENCY_ENV, '1').strip().lower()
        return shared_raw not in _FALSE_VALUES
    if tpu.is_tpu_backend():
        override = os.environ.get('BC2_TPU_BF16_WEIGHTS', '').strip().lower()
        return (override or kernel_env(BF16_WEIGHT_RESIDENCY_ENV, '1').strip().lower()) not in _FALSE_VALUES
    raw = kernel_env(BF16_WEIGHT_RESIDENCY_ENV, '1').strip().lower()
    if raw in _FALSE_VALUES:
        return False
    return bool(cuda_engine.is_cuda_backend())


def msacol2_opt_enabled() -> bool:
    """Exact N_seq==2 MSAColumnAttention algebraic collapse (default-ON on CUDA, opt-in on Metal)."""
    if tpu.is_tpu_backend():
        raw = kernel_env('BC2_TPU_MSACOL2_OPT', '').strip().lower()
        if raw:
            return raw in _TRUE_VALUES
        return True
    return _backend_feature_enabled(
        'BC2_CUDA_MSACOL2_OPT',
        metal_env=METAL_MSACOL2_OPT_ENV,
        default_on_metal=False,
    )


def rec0_bb_only_enabled() -> bool:
    """Exact rigid-group-0 N/CA/C/CB output for intermediate recycles (default-ON on Metal & CUDA)."""
    if tpu.is_tpu_backend():
        for key in ('BC2_TPU_REC0_BB_ONLY',):
            raw = kernel_env(key, '').strip().lower()
            if raw:
                return raw in _TRUE_VALUES
        return True
    return _backend_feature_enabled(
        'BC2_CUDA_REC0_BB_ONLY',
        metal_env=METAL_REC0_BB_ONLY_ENV,
    )


def fast_ipa_enabled() -> bool:
    """Exact InvariantPointAttention algebraic collapse (default-ON on Metal & CUDA)."""
    return _backend_feature_enabled(
        'BC2_CUDA_FAST_IPA',
        metal_env=METAL_FAST_IPA_ENV,
    )


def opm_fast_enabled() -> bool:
    """Fused-LR + transpose-free + hoisted-norm shallow-MSA OuterProductMean (default-ON on Metal)."""
    return _backend_feature_enabled(
        'BC2_CUDA_OPM_FAST',
        metal_env=METAL_OPM_FAST_ENV,
        default_on_cuda=False,
        default_on_metal=True,
    )


def fast_ipa_ijh_mode() -> str:
    """Contraction layout for IPA result_attention_over_2d.

    On Metal (either as default backend or via ``jax.config.jax_default_device``),
    strictly IEEE-FP32 only (``'einsum'`` default or ``'matmul'``);
    ``'bf16_matmul'`` is explicitly forbidden on Metal and coerced to ``'einsum'``.
    """
    if metal_engine.is_metal_backend() or metal_engine.is_metal_device_active():
        raw = (
            kernel_env(METAL_FAST_IPA_IJH_MODE_ENV, '').strip().lower()
            or kernel_env('BC2_CUDA_FAST_IPA_IJH_MODE', '').strip().lower()
            or 'einsum'
        )
        return 'matmul' if raw == 'matmul' else 'einsum'
    raw = kernel_env('BC2_CUDA_FAST_IPA_IJH_MODE', 'einsum').strip().lower()
    if raw in ('einsum', 'matmul', 'bf16_matmul'):
        return raw
    return 'einsum'


def fast_kernels_enabled() -> bool:
    return _engine.enabled()


def _threefry_context_manager():
    if (
        metal_engine.is_metal_backend()
        or _OPERATOR_THREEFRY_ENV_SET
        or os.environ.get('JAX_THREEFRY_GPU_KERNEL_LOWERING', '').strip()
    ):
        return None
    if not cuda_engine.is_cuda_backend():
        return None
    try:
        from jax._src import config as _jax_config
        return getattr(_jax_config, 'threefry_gpu_kernel_lowering', None)
    except Exception:
        return None


@contextlib.contextmanager
def fast_kernels_context(enabled: bool):
    effective = bool(enabled) and _engine.enabled()
    threefry_state = _threefry_context_manager()
    threefry_cm = threefry_state(effective) if callable(threefry_state) else contextlib.nullcontext()
    with _engine.fast_kernels_context(enabled), threefry_cm:
        yield


def fast_attention_forward(attn_module, q_data, m_data, bias, nonbatched_bias=None, *, role: str | None = None):
    if not fast_kernels_enabled():
        return None
    if metal_engine.metal_native_available():
        eff_role = role if role is not None else getattr(attn_module, 'role', None)
        if eff_role is not None:
            return metal_engine.kernels.metal_attention_forward(attn_module, q_data, m_data, bias, nonbatched_bias, role=eff_role)
        return metal_engine.kernels.metal_attention_forward(attn_module, q_data, m_data, bias, nonbatched_bias)
    if tpu.is_tpu_backend():
        return tpu.tpu_attention_forward(attn_module, q_data, m_data, bias, nonbatched_bias)
    if cuda_engine.is_cuda_backend():
        return cuda_fallback.cuda_attention_forward(attn_module, q_data, m_data, bias, nonbatched_bias)
    return None


def fast_tri_mul_forward(tm_module, left_act, left_mask):
    if not fast_kernels_enabled():
        return None
    if metal_engine.metal_native_available():
        return metal_engine.kernels.metal_tri_mul_forward(tm_module, left_act, left_mask)
    if tpu.is_tpu_backend():
        mosaic = tpu.tpu_tri_mul_mosaic_forward(tm_module, left_act, left_mask)
        if mosaic is not None:
            return mosaic
        return tpu.tpu_tri_mul_forward(tm_module, left_act, left_mask)
    return None


def fast_transition_forward(trans_module, act, mask):
    if not fast_kernels_enabled():
        return None
    if metal_engine.metal_native_available():
        metal_out = metal_engine.kernels.metal_transition_forward(trans_module, act, mask)
        if metal_out is not None:
            return metal_out
        return flat_transition_forward(trans_module, act, mask)
    if cuda_engine.is_cuda_backend() or jax.default_backend().lower() in ('gpu', 'cuda'):
        return flat_transition_forward(trans_module, act, mask)
    if tpu.is_tpu_backend():
        return tpu.tpu_transition_forward(trans_module, act, mask)
    return None


def fast_opm_forward(opm_module, act, mask, *, opm_inv_norm=None):
    if not fast_kernels_enabled():
        return None
    if not (metal_engine.is_metal_backend() or jax.default_backend().lower() in ('gpu', 'cuda', 'tpu')):
        return None
    return bilinear_opm_forward(opm_module, act, mask, opm_inv_norm=opm_inv_norm)


def fast_layernorm_forward(ln_module, x):
    if not fast_kernels_enabled():
        return None
    if metal_engine.metal_native_available():
        return metal_engine.kernels.metal_layernorm_forward(ln_module, x)
    if tpu.is_tpu_backend():
        return tpu.tpu_layernorm_forward(ln_module, x)
    return None


def _normalize_bool_bias(bias, q_dtype, key_count):
    """Convert a boolean valid-key mask to hard additive bias + all-masked row guard.

    Matches the native TPU Pallas contract: ``True`` keys receive ``0.0`` bias,
    ``False`` keys receive ``-1e9`` (FP32) or a dtype-safe negative sentinel, and
    rows with zero valid keys substitute column 0 for a finite softmax while
    returning a ``has_valid`` mask so callers emit exact zeros on dead rows.
    """
    bias_4d = bias.reshape((1,) * (4 - bias.ndim) + bias.shape) if bias.ndim < 4 else bias
    has_valid = jnp.any(bias_4d, axis=-1, keepdims=True)
    safe_mask = jnp.where(
        has_valid,
        bias_4d,
        (jnp.arange(key_count) == 0).reshape((1, 1, 1, key_count)),
    )
    bias_dtype = jnp.float32 if q_dtype == jnp.float16 else q_dtype
    mask_val = -1e9 if bias_dtype != jnp.float16 else max(-LOGIT_CLIP, float(jnp.finfo(bias_dtype).min) * 0.5)
    add_bias = jnp.where(
        safe_mask,
        jnp.asarray(0.0, dtype=bias_dtype),
        jnp.asarray(mask_val, dtype=bias_dtype),
    )
    return add_bias, bias_4d, has_valid


def _stock_logits(q, k, bias, nonbatched_bias):
    logits = jnp.einsum('bqhc,bkhc->bhqk', q, k) + bias
    if nonbatched_bias is not None:
        logits = logits + jnp.expand_dims(nonbatched_bias, axis=0)
    return jnp.clip(logits, -LOGIT_CLIP, LOGIT_CLIP)


def _attend_stock(q, k, v, bias, nonbatched_bias):
    bias_dtype = getattr(bias, 'dtype', None)
    if bias_dtype is not None and jnp.issubdtype(bias_dtype, jnp.bool_):
        add_bias, raw_mask, has_valid = _normalize_bool_bias(bias, q.dtype, k.shape[1])
        logits = _stock_logits(q, k, add_bias, nonbatched_bias)
        weights = jax.nn.softmax(logits)
        weights = jnp.where(raw_mask, weights, jnp.zeros((), dtype=weights.dtype))
        out = jnp.einsum('bhqk,bkhc->bqhc', weights, v).astype(q.dtype)
        return jnp.where(jnp.swapaxes(has_valid, 1, 2), out, jnp.zeros((), dtype=out.dtype))
    weights = jax.nn.softmax(_stock_logits(q, k, bias, nonbatched_bias))
    return jnp.einsum('bhqk,bkhc->bqhc', weights, v)


def _slice_queries(tensor, start, end):
    if tensor is None or tensor.shape[-2] == 1:
        return tensor
    return tensor[..., start:end, :]


_CUDA_CHUNKED_WARNED = False


def _attend_chunked(q, k, v, bias, nonbatched_bias, chunk_size):
    global _CUDA_CHUNKED_WARNED
    query_count = q.shape[1]
    if not chunk_size or chunk_size >= query_count:
        return _attend_stock(q, k, v, bias, nonbatched_bias)
    if (
        not _CUDA_CHUNKED_WARNED
        and not metal_engine.is_metal_backend()
        and q.dtype == jnp.bfloat16
        and jax.default_backend().lower() in ('gpu', 'cuda')
    ):
        _CUDA_CHUNKED_WARNED = True
        warnings.warn(
            f'CUDA BF16 chunked attention (query_count={query_count} > chunk_size={chunk_size}) '
            'can exhibit severe gradient divergence on CUDA 13 / JAX 0.11; prefer default fast_kernels '
            '(cuEquivariance Flash Triangle Attention) or attention_backend="cudnn"/"stock".',
            RuntimeWarning,
        )

    @functools.partial(jax.checkpoint, prevent_cse=False)
    def attend_chunk(query_chunk, bias_chunk, nonbatched_chunk):
        return _attend_stock(query_chunk, k, v, bias_chunk, nonbatched_chunk)

    chunks = [attend_chunk(q[:, start:start + chunk_size],
                           _slice_queries(bias, start, start + chunk_size),
                           _slice_queries(nonbatched_bias, start, start + chunk_size))
              for start in range(0, query_count, chunk_size)]
    return jnp.concatenate(chunks, axis=1)


def _attend_fused(q, k, v, bias, nonbatched_bias, implementation):
    batch, query_count, heads, _ = q.shape
    key_count = k.shape[1]
    mask_val = max(-LOGIT_CLIP, float(jnp.finfo(q.dtype).min) * 0.5)
    fallback_row = jnp.where(
        jnp.arange(key_count) == 0,
        jnp.asarray(0.0, dtype=q.dtype),
        jnp.asarray(mask_val, dtype=q.dtype),
    ).reshape((1, 1, 1, key_count))
    bias_dtype = getattr(bias, 'dtype', None)
    if bias_dtype is not None and jnp.issubdtype(bias_dtype, jnp.bool_):
        bias_num, _, has_valid = _normalize_bool_bias(bias, q.dtype, key_count)
        combined_bias = bias_num if nonbatched_bias is None else bias_num + nonbatched_bias[None]
        if q.dtype == jnp.float16:
            combined_bias = jnp.clip(combined_bias, mask_val, LOGIT_CLIP)
        combined_bias = jnp.broadcast_to(combined_bias.astype(q.dtype), (batch, heads, query_count, key_count))
        safe_bias = jnp.where(has_valid, combined_bias, fallback_row)
    else:
        combined_bias = bias if nonbatched_bias is None else bias + nonbatched_bias[None]
        combined_bias = jnp.broadcast_to(combined_bias.astype(q.dtype), (batch, heads, query_count, key_count))

        # Guard all-masked (dead) query rows with a finite col-0 softmax reference plus output
        # zero-masking: cuDNN backward sees a finite LSE and exact zero cotangent on dead rows,
        # preventing NaN or d(bias) leakage into live pair activations without padding even lengths.
        bias_4d = bias.reshape((1,) * (4 - bias.ndim) + bias.shape) if bias.ndim < 4 else bias
        has_valid = jnp.any(bias_4d > -1e4, axis=-1, keepdims=True)
        safe_bias = jnp.where(has_valid, combined_bias, fallback_row)

    query_pad = query_count % 2
    key_pad = key_count % 2
    if query_pad or key_pad:
        q = jnp.pad(q, ((0, 0), (0, query_pad), (0, 0), (0, 0)))
        k = jnp.pad(k, ((0, 0), (0, key_pad), (0, 0), (0, 0)))
        v = jnp.pad(v, ((0, 0), (0, key_pad), (0, 0), (0, 0)))
        safe_bias = jnp.pad(safe_bias, ((0, 0), (0, 0), (0, query_pad), (0, key_pad)))
        if key_pad:
            safe_bias = safe_bias.at[:, :, :, key_count:].set(jnp.asarray(mask_val, safe_bias.dtype))

    attended = jax.nn.dot_product_attention(q, k, v, bias=safe_bias, scale=1.0, implementation=implementation)
    if query_pad:
        attended = attended[:, :query_count]
    has_valid_out = jnp.swapaxes(has_valid, 1, 2)
    return jnp.where(has_valid_out, attended, jnp.zeros((), dtype=attended.dtype))


def attend(q, k, v, bias, nonbatched_bias=None, backend='stock', chunk_size=256):
    if backend in (None, 'stock', 'auto'):
        return _attend_stock(q, k, v, bias, nonbatched_bias)
    if backend == 'chunked':
        return _attend_chunked(q, k, v, bias, nonbatched_bias, chunk_size)
    if backend == 'pallas':
        # Eligible hard-masked BF16 pair/MSA-row calls are intercepted in
        # tpu_attention_forward(); anything falling through here uses safe chunked XLA.
        return _attend_chunked(q, k, v, bias, nonbatched_bias, chunk_size)
    if backend not in ('cudnn', 'xla'):
        raise ValueError(f'unknown attention backend {backend!r}')
    unsupported_dtype = backend == 'cudnn' and q.dtype not in FUSED_DTYPES
    too_short = min(q.shape[1], k.shape[1]) < MIN_FUSED_LENGTH
    if unsupported_dtype or too_short:
        return _attend_chunked(q, k, v, bias, nonbatched_bias, chunk_size)
    return _attend_fused(q, k, v, bias, nonbatched_bias, backend)


def supported_attention_backend(requested: str='auto') -> str:
    if not fast_kernels_enabled():
        return 'stock' if jax.default_backend().lower() in ('gpu', 'cuda') else 'chunked'
    if requested != 'auto':
        return requested
    if metal_engine.is_metal_backend():
        return 'chunked'
    if tpu.is_tpu_backend():
        impl_env = tpu.tpu_tri_attn_impl_env()
        if impl_env in ('xla', 'stock', 'chunked'):
            return impl_env
        avail = tpu.tpu_tri_attn_available(require_all=False)
        return 'pallas' if avail else 'chunked'
    if jax.default_backend().lower() == 'tpu':
        return 'chunked'
    probe_shape = (1, MIN_FUSED_LENGTH, 1, 8)
    probe_query = jnp.zeros(probe_shape, dtype=jnp.bfloat16)
    try:
        jax.block_until_ready(jax.nn.dot_product_attention(probe_query, probe_query, probe_query, scale=1.0, implementation='cudnn'))
    except Exception:
        if cuda_engine.is_cuda_backend():
            if os.environ.get('BC2_ALLOW_CUDA_CHUNKED_ATTENTION', '').strip().lower() in ('1', 'true', 'yes', 'on'):
                return 'chunked'
            return 'stock'
        return 'chunked'
    return 'cudnn'


def cuequivariance_available() -> bool:
    if not fast_kernels_enabled() or not cuda_engine.is_cuda_backend():
        return False
    try:
        cuda_engine.preload_libraries()
        import cuequivariance_jax  # noqa: F401
    except Exception:
        return False
    return True


def cueq_tri_mul_available(require_bwd: bool = False) -> bool:
    """Return True only when cuEquivariance triangle_multiplicative_update + Triton pass runtime self-test."""
    if not cuequivariance_available():
        return False
    import importlib.util
    if importlib.util.find_spec('triton') is None:
        return False
    return cuda_fallback.cueq_tri_mul_selftest_ok(require_bwd=require_bwd)


def fused_triangle_multiplicative_update(activations, mask, parameters, outgoing: bool):
    if metal_engine.is_metal_backend():
        raise ValueError('cuEquivariance is unsupported on Metal; set use_cueq=False')
    cuda_engine.preload_libraries()
    import cuequivariance_jax as cuequivariance

    original_dtype = activations.dtype

    norm_in, projection, gate = parameters['left_norm_input'], parameters['projection'], parameters['gate']
    center_norm, out_projection, gating = parameters['center_norm'], parameters['output_projection'], parameters['gating_linear']
    projection_weight, projection_bias = projection['weights'].T, projection['bias']
    gate_weight, gate_bias = gate['weights'].T, gate['bias']
    if not outgoing:
        swap_halves = lambda tensor: jnp.concatenate([tensor[tensor.shape[0] // 2:], tensor[:tensor.shape[0] // 2]], axis=0)
        projection_weight, projection_bias = swap_halves(projection_weight), swap_halves(projection_bias)
        gate_weight, gate_bias = swap_halves(gate_weight), swap_halves(gate_bias)
    updated = cuequivariance.triangle_multiplicative_update(
        activations, direction='outgoing' if outgoing else 'incoming', mask=mask.astype(original_dtype),
        norm_in_weight=norm_in['scale'].astype(original_dtype), norm_in_bias=norm_in['offset'].astype(original_dtype),
        p_in_weight=projection_weight, p_in_bias=projection_bias,
        g_in_weight=gate_weight, g_in_bias=gate_bias,
        norm_out_weight=center_norm['scale'].astype(original_dtype), norm_out_bias=center_norm['offset'].astype(original_dtype),
        p_out_weight=out_projection['weights'].T, p_out_bias=out_projection['bias'],
        g_out_weight=gating['weights'].T, g_out_bias=gating['bias'])
    return jnp.asarray(updated).astype(original_dtype)


def metal_execution_report(
    *,
    fast_kernels: bool = True,
    attention_backend: str | None = None,
) -> dict:
    """Return executed Metal kernel labels and active capability flags.

    Distinguishes the requested/policy attention backend token (e.g. ``'chunked'``)
    from the kernel actually executed on Metal (``'metal_nax_flash'``,
    ``'metal_chunked'``, or ``'stock'``).
    """
    if not metal_engine.metal_native_available():
        return {'backend': jax.default_backend().lower(), 'is_metal': False}

    summary = metal_engine.kernels.metal_runtime_summary(fast_kernels=fast_kernels)
    plugin = summary.get('plugin') or {}
    policy = str(attention_backend if attention_backend is not None else supported_attention_backend('auto'))
    fk = bool(summary.get('fast_kernels', False))
    raw_flash = str(summary.get('flash_triangle_attention') or 'portable')
    if policy == 'stock':
        exec_attn = 'stock'
        flash_mode = 'stock'
        qkvg_active = False
    elif fk and raw_flash.startswith('nax'):
        exec_attn = 'metal_nax_flash'
        flash_mode = raw_flash
        qkvg_active = '_qkvg' in raw_flash
    elif fk and 'simdgroup' in raw_flash:
        exec_attn = 'metal_simdgroup_flash'
        flash_mode = raw_flash
        qkvg_active = '_qkvg' in raw_flash
    elif policy == 'chunked':
        exec_attn = 'metal_chunked'
        flash_mode = raw_flash if fk else 'stock'
        qkvg_active = False
    else:
        exec_attn = policy
        flash_mode = raw_flash if fk else 'stock'
        qkvg_active = False
    tri_mul_impl = str(summary.get('tri_mul_impl') or 'stock')
    return {
        'backend': 'metal',
        'is_metal': True,
        'policy_attention_backend': policy,
        'executed_attention_backend': exec_attn,
        'tri_mul_mode': tri_mul_impl,
        'simdgroup_flash_available': bool(summary.get('simdgroup_flash_available', False)),
        'align_impl': summary.get('align_impl'),
        'active_kernels': summary.get('active_kernels'),
        'dispatch_policy': summary.get('dispatch_policy'),
        'metal_kernels_active': {
            'flash': flash_mode,
            'qkvg': bool(qkvg_active),
            'pg4': bool(tri_mul_impl in ('metal_pg4', 'metal_pg4_ln')),
            'tri_mul_fused_ln': bool(tri_mul_impl == 'metal_pg4_ln'),
            'pair_transition_nax': bool(summary.get('pair_transition_nax', False)),
            'native_batched_ffi': bool(summary.get('native_batched_ffi', False)),
            'tri_mul_impl': tri_mul_impl,
            'haiku_ln': bool(summary.get('haiku_layernorm_ffi', False)),
            'threefry': bool(summary.get('threefry_ffi', False)),
            'caps': plugin.get('caps'),
            'dylib_sha256': plugin.get('sha256'),
            'plugin_version': plugin.get('version'),
        },
    }


def _linear_params(name: str, in_dim: int, out_dim: int, dtype, initializer: str = "linear", bias_init: float = 0.0):
    import haiku as hk
    from bindcraft.af.alphafold.model import common_modules

    with hk.experimental.name_scope(name):
        w_init = common_modules.get_initializer_scale(initializer, (in_dim,))
        w = hk.get_parameter("weights", (in_dim, out_dim), dtype, w_init)
        b = hk.get_parameter("bias", (out_dim,), dtype, hk.initializers.Constant(bias_init))
    return w, b


def flat_transition_forward(trans_module, act, mask):
    """Flat-2D Transition GEMMs (shared by CUDA and Metal when unchunked)."""
    if (
        trans_module.global_config.subbatch_size is not None
        or act.dtype not in (jnp.bfloat16, jnp.float16)
        or act.ndim != 3
    ):
        return None

    from bindcraft.af.alphafold.model import common_modules, utils

    b, n, nc = int(act.shape[0]), int(act.shape[1]), int(act.shape[2])
    num_intermediate = int(nc * trans_module.config.num_intermediate_factor)
    act = common_modules.LayerNorm(
        axis=[-1], create_scale=True, create_offset=True, name="input_layer_norm"
    )(act)
    w1, b1 = _linear_params("transition1", nc, num_intermediate, act.dtype, "relu", 0.0)
    w2, b2 = _linear_params(
        "transition2", num_intermediate, nc, act.dtype, utils.final_init(trans_module.global_config), 0.0
    )
    h = jax.nn.relu(jnp.matmul(act.reshape((b * n, nc)), w1) + b1)
    return (jnp.matmul(h, w2) + b2).reshape((b, n, nc))


def bilinear_opm_forward(opm_module, act, mask, max_nseq: int = 8, *, opm_inv_norm=None):
    """Exact two-GEMM bilinear factorization for shallow-MSA OuterProductMean (1 <= N_seq <= 8)."""
    if (
        act.ndim != 3
        or int(act.shape[0]) < 1
        or int(act.shape[0]) > max_nseq
        or mask.ndim != 2
        or mask.shape != act.shape[:2]
    ):
        return None

    import haiku as hk
    from bindcraft.af.alphafold.model import common_modules

    gc = opm_module.global_config
    c = opm_module.config
    s, n, c_in = int(act.shape[0]), int(act.shape[1]), int(act.shape[2])
    co = int(c.num_outer_channel)
    out_c = int(opm_module.num_output_channel)

    mask_f = mask.astype(jnp.float32) if mask.dtype == jnp.bool_ else mask
    mask3 = mask_f[..., None].astype(act.dtype)
    act = common_modules.LayerNorm([-1], True, True, name="layer_norm_input")(act)

    use_fast_opm = opm_fast_enabled() and bool(gc.get("fast_kernels", True)) and not hk.running_init()
    if use_fast_opm:
        # Fuse left_projection + right_projection into a single flat-2D GEMM.
        w_l, b_l = _linear_params("left_projection", c_in, co, act.dtype, "linear", 0.0)
        w_r, b_r = _linear_params("right_projection", c_in, co, act.dtype, "linear", 0.0)
        w_lr = jnp.concatenate([w_l, w_r], axis=1)
        b_lr = jnp.concatenate([b_l, b_r], axis=0)
        lr = jnp.matmul(act.reshape((s * n, c_in)), w_lr) + b_lr
        lr = lr.reshape((s, n, 2 * co)) * mask3
        left_act, right_act = jnp.split(lr, 2, axis=-1)
    else:
        left_act = mask3 * common_modules.Linear(co, initializer="linear", name="left_projection")(act)
        right_act = mask3 * common_modules.Linear(co, initializer="linear", name="right_projection")(act)

    init_w = (
        hk.initializers.Constant(0.0)
        if gc.zero_init
        else hk.initializers.VarianceScaling(scale=2.0, mode="fan_in")
    )
    output_w = hk.get_parameter("output_w", shape=(co, co, out_c), dtype=act.dtype, init=init_w)
    output_b = hk.get_parameter("output_b", shape=(out_c,), dtype=act.dtype, init=hk.initializers.Constant(0.0))

    if use_fast_opm:
        # Contract right_act directly into (s, co_l, n, out_c) / avoid intermediate transpose(tmp).
        # W has shape (co_l, co_r, out_c); dot_general keeps layouts direct for cuBLASLt.
        tmp = jax.lax.dot_general(
            right_act,
            output_w,
            dimension_numbers=(((2,), (1,)), ((), ())),
        )  # [s, n, co_l, out_c]
        out = jax.lax.dot_general(
            left_act,
            tmp,
            dimension_numbers=(((0, 2), (0, 2)), ((), ())),
        ) + output_b  # [n, n, out_c]
        if opm_inv_norm is not None:
            return (out * opm_inv_norm.astype(out.dtype)).astype(act.dtype)
        norm = jnp.einsum("abc,adc->bdc", mask_f[..., None], mask_f[..., None])
        return (out / (1e-3 + norm)).astype(act.dtype)

    w_ecf = jnp.transpose(output_w, (1, 0, 2)).reshape((co, co * out_c))
    tmp = jnp.matmul(right_act.reshape((s * n, co)), w_ecf).reshape((s, n, co, out_c))
    tmp_2d = jnp.transpose(tmp, (0, 2, 1, 3)).reshape((s * co, n * out_c))
    left_2d = jnp.transpose(left_act, (1, 0, 2)).reshape((n, s * co))
    out = jnp.matmul(left_2d, tmp_2d).reshape((n, n, out_c)) + output_b

    norm = jnp.einsum("abc,adc->bdc", mask_f[..., None], mask_f[..., None])
    return (out / (1e-3 + norm)).astype(act.dtype)
