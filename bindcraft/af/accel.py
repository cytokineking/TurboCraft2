# Portions Copyright (c) 2026 Martin Pacesa, University of Zurich, and the BindCraft2 contributors (see LICENSES/BindCraft2-SAL.txt).
# Modifications and additions Copyright (c) 2026 Ariax Bio, LLC (see LICENSE).
# SPDX-License-Identifier: LicenseRef-BindCraft2-SAL AND LicenseRef-AriaxBio-SAL-1.0
import contextlib
import contextvars
import functools
import os
import warnings

import jax
import jax.numpy as jnp

from bindcraft import _apple

LOGIT_CLIP = 1e8

MIN_FUSED_LENGTH = 16

FUSED_DTYPES = (jnp.bfloat16, jnp.float16)

_FALSE_VALUES = frozenset({'0', 'false', 'f', 'no', 'n', 'off'})
_FAST_KERNELS_CTX: contextvars.ContextVar[bool | None] = contextvars.ContextVar('tc2_fast_kernels', default=None)
_OPERATOR_THREEFRY_ENV_SET = bool(os.environ.get('JAX_THREEFRY_GPU_KERNEL_LOWERING', '').strip())


def fast_kernels_enabled() -> bool:
    override = _FAST_KERNELS_CTX.get()
    if override is not None:
        return override
    return os.environ.get('BC2_FAST_KERNELS', '1').strip().lower() not in _FALSE_VALUES


def _threefry_context_manager():
    if (
        _apple.is_metal_backend()
        or _OPERATOR_THREEFRY_ENV_SET
        or os.environ.get('JAX_THREEFRY_GPU_KERNEL_LOWERING', '').strip()
    ):
        return None
    from bindcraft import _accel_cuda
    if not _accel_cuda.is_cuda_backend():
        return None
    try:
        from jax._src import config as _jax_config
        return getattr(_jax_config, 'threefry_gpu_kernel_lowering', None)
    except Exception:
        return None


@contextlib.contextmanager
def fast_kernels_context(enabled: bool):
    env_allowed = os.environ.get('BC2_FAST_KERNELS', '1').strip().lower() not in _FALSE_VALUES
    effective = bool(enabled) and env_allowed
    token = _FAST_KERNELS_CTX.set(effective)
    threefry_state = _threefry_context_manager()
    threefry_cm = threefry_state(effective) if callable(threefry_state) else contextlib.nullcontext()
    try:
        with threefry_cm:
            yield
    finally:
        _FAST_KERNELS_CTX.reset(token)


def fast_attention_forward(attn_module, q_data, m_data, bias, nonbatched_bias=None, *, role: str | None = None):
    if not fast_kernels_enabled():
        return None
    if _apple.is_metal_backend():
        from bindcraft import _accel_metal
        eff_role = role if role is not None else getattr(attn_module, 'role', None)
        if eff_role is not None:
            return _accel_metal.metal_attention_forward(attn_module, q_data, m_data, bias, nonbatched_bias, role=eff_role)
        return _accel_metal.metal_attention_forward(attn_module, q_data, m_data, bias, nonbatched_bias)
    if jax.default_backend().lower() == 'tpu':
        from bindcraft import _accel_tpu
        return _accel_tpu.tpu_attention_forward(attn_module, q_data, m_data, bias, nonbatched_bias)
    from bindcraft import _accel_cuda
    if _accel_cuda.is_cuda_backend():
        return _accel_cuda.cuda_attention_forward(attn_module, q_data, m_data, bias, nonbatched_bias)
    return None


def fast_tri_mul_forward(tm_module, left_act, left_mask):
    if not fast_kernels_enabled():
        return None
    if _apple.is_metal_backend():
        from bindcraft import _accel_metal
        return _accel_metal.metal_tri_mul_forward(tm_module, left_act, left_mask)
    from bindcraft import _accel_cuda
    if _accel_cuda.is_cuda_backend():
        return _accel_cuda.cuda_tri_mul_forward(tm_module, left_act, left_mask)
    return None


def fast_transition_forward(trans_module, act, mask):
    if not fast_kernels_enabled():
        return None
    if _apple.is_metal_backend():
        from bindcraft import _accel_metal
        metal_out = _accel_metal.metal_transition_forward(trans_module, act, mask)
        if metal_out is not None:
            return metal_out
        from bindcraft import _accel_cuda
        return _accel_cuda.flat_transition_forward(trans_module, act, mask)
    from bindcraft import _accel_cuda
    if _accel_cuda.is_cuda_backend() or jax.default_backend().lower() in ('gpu', 'cuda'):
        return _accel_cuda.flat_transition_forward(trans_module, act, mask)
    return None


def fast_opm_forward(opm_module, act, mask, *, opm_inv_norm=None):
    if not fast_kernels_enabled():
        return None
    if not (_apple.is_metal_backend() or jax.default_backend().lower() in ('gpu', 'cuda', 'tpu')):
        return None
    from bindcraft import _accel_cuda
    return _accel_cuda.bilinear_opm_forward(opm_module, act, mask, opm_inv_norm=opm_inv_norm)


def fast_layernorm_forward(ln_module, x):
    if not fast_kernels_enabled():
        return None
    if _apple.is_metal_backend():
        from bindcraft import _accel_metal
        return _accel_metal.metal_layernorm_forward(ln_module, x)
    if jax.default_backend().lower() == 'tpu':
        from bindcraft import _accel_tpu
        return _accel_tpu.tpu_layernorm_forward(ln_module, x)
    from bindcraft import _accel_cuda
    if _accel_cuda.is_cuda_backend():
        return _accel_cuda.cuda_layernorm_forward(ln_module, x)
    return None


def runtime_kernel_summary(fast_kernels: bool = True, attention_backend: str | None = None) -> dict:
    if _apple.is_metal_backend():
        from bindcraft import _accel_metal
        return _accel_metal.metal_runtime_summary(fast_kernels=fast_kernels)
    if jax.default_backend().lower() == 'tpu':
        from bindcraft import _accel_tpu
        return _accel_tpu.tpu_runtime_summary(fast_kernels=fast_kernels, attention_backend=attention_backend)
    from bindcraft import _accel_cuda
    if _accel_cuda.is_cuda_backend():
        return _accel_cuda.cuda_runtime_summary(fast_kernels=fast_kernels, attention_backend=attention_backend)
    return {'backend': jax.default_backend().lower(), 'fast_kernels': bool(fast_kernels)}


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
        and not _apple.is_metal_backend()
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
    if requested != 'auto':
        return requested
    if _apple.is_metal_backend():
        return 'chunked'
    if jax.default_backend().lower() == 'tpu':
        from bindcraft import _accel_tpu
        impl_env = _accel_tpu._tpu_tri_attn_impl_env()
        if impl_env in ('xla', 'stock', 'chunked'):
            return impl_env
        avail = _accel_tpu.tpu_tri_attn_available(require_all=False)
        return 'pallas' if avail else 'chunked'
    probe_shape = (1, MIN_FUSED_LENGTH, 1, 8)
    probe_query = jnp.zeros(probe_shape, dtype=jnp.bfloat16)
    try:
        jax.block_until_ready(jax.nn.dot_product_attention(probe_query, probe_query, probe_query, scale=1.0, implementation='cudnn'))
    except Exception:
        from bindcraft import _accel_cuda
        if _accel_cuda.is_cuda_backend():
            if os.environ.get('BC2_ALLOW_CUDA_CHUNKED_ATTENTION', '').strip().lower() in ('1', 'true', 'yes', 'on'):
                return 'chunked'
            return 'stock'
        return 'chunked'
    return 'cudnn'


def cuequivariance_available() -> bool:
    if _apple.is_metal_backend():
        return False
    try:
        from bindcraft import _accel_cuda
        _accel_cuda._preload_nvidia_pip_libs()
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
    from bindcraft import _accel_cuda
    return _accel_cuda.cueq_tri_mul_selftest_ok(require_bwd=require_bwd)


def fused_triangle_multiplicative_update(activations, mask, parameters, outgoing: bool):
    if _apple.is_metal_backend():
        raise ValueError('cuEquivariance is unsupported on Metal; set use_cueq=False')
    from bindcraft import _accel_cuda
    _accel_cuda._preload_nvidia_pip_libs()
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
    if not _apple.is_metal_backend():
        return {'backend': jax.default_backend().lower(), 'is_metal': False}
    from bindcraft import _accel_metal

    summary = _accel_metal.metal_runtime_summary(fast_kernels=fast_kernels)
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


def executed_attention_backend_name(
    policy_backend: str | None,
    *,
    fast_kernels: bool = True,
) -> str:
    """Map a policy attention backend token to the executed kernel label on Metal."""
    policy = str(policy_backend or 'unknown')
    if not _apple.is_metal_backend():
        return policy
    return str(
        metal_execution_report(
            fast_kernels=fast_kernels,
            attention_backend=policy,
        )['executed_attention_backend']
    )
