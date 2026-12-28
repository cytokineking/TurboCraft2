# Portions Copyright (c) 2026 Martin Pacesa, University of Zurich, and the BindCraft2 contributors (see LICENSES/BindCraft2-SAL.txt).
# Modifications and additions Copyright (c) 2026 Ariax Bio, LLC (see LICENSE).
# SPDX-License-Identifier: LicenseRef-BindCraft2-SAL AND LicenseRef-AriaxBio-SAL-1.1
import importlib.metadata
import importlib.util
import platform
import re
import sys
from bindcraft.model_weights import missing_model_weights, missing_shipped_weights, model_weights

REQUIRED_MODULES = ('jax', 'haiku', 'optax', 'biotite', 'matplotlib', 'numpy', 'scipy', 'ml_collections', 'absl')
ACCELERATOR_MODULES = {
    'cuda13': ('jax_plugins.xla_cuda13', 'cuequivariance_jax', 'cuequivariance_ops_jax'),
    'cuda12': ('jax_plugins.xla_cuda12', 'cuequivariance_jax', 'cuequivariance_ops_jax'),
    'rocm': ('jax_plugins.xla_rocm',),
    'oneapi': ('jax_plugins.xla_oneapi',),
    'metal': ('jaxlib', 'metaljax', 'jax_plugins.metal', 'psutil'),
    'tpu': ('jaxlib', 'libtpu', 'zstandard'),
}

def module_present(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False

def missing_modules(accelerator: str='') -> tuple[str, ...]:
    wanted = REQUIRED_MODULES + ACCELERATOR_MODULES.get(accelerator, ())
    return tuple(name for name in wanted if not module_present(name))

def _darwin_major() -> int:
    try:
        return int(platform.release().split('.')[0])
    except (ValueError, IndexError):
        return 0

def _macos_major() -> int:
    try:
        return int((platform.mac_ver()[0] or '0').split('.')[0])
    except (ValueError, IndexError):
        return 0

def _metal_installation_problems() -> tuple[str, ...]:
    problems = []
    if platform.system() != 'Darwin' or platform.machine().lower() != 'arm64':
        problems.append('Metal requires native arm64 macOS and arm64 Python; deactivate Rosetta/x86_64 environments')
    else:
        if _macos_major() < 14:
            problems.append('Metal requires macOS 14 or newer')
    if sys.implementation.name != 'cpython' or sys.version_info < (3, 12):
        problems.append('Metal requires CPython 3.12 or newer')
    try:
        mj_ver = importlib.metadata.version('metaljax')
    except importlib.metadata.PackageNotFoundError:
        mj_ver = ''
    fbc_match = re.search(r'\+fbc([0-9]+)(?![0-9])', mj_ver, re.IGNORECASE) if mj_ver else None
    if fbc_match and int(fbc_match.group(1)) >= 4:
        if _darwin_major() < 25:
            problems.append(f'metaljax {mj_ver} requires macOS 26+ (Darwin >= 25); install 0.11.9+fbc3 on macOS 14-15')
        else:
            ver_parts = [int(p) for p in (platform.mac_ver()[0] or '0').split('.') if p.isdigit()]
            if ver_parts and tuple((ver_parts + [0, 0, 0])[:3]) < (26, 6, 2):
                problems.append(f'metaljax {mj_ver} embeds MLX built with minos 26.6.2, newer than macOS {platform.mac_ver()[0]}')
    return tuple(problems)

def shadowed_api_names() -> tuple[str, ...]:
    from bindcraft import shadowed_names
    return tuple(f'{name} defined in {" and ".join(modules)}, reached from {modules[0]}' for name, modules in sorted(shadowed_names().items()))

def report(accelerator: str='', shipped_only: bool=False, check_backend: bool=False) -> int:
    modules = missing_modules(accelerator)
    extra_problems = list(_metal_installation_problems()) if accelerator == 'metal' else []
    parameters, redesign_weights = model_weights(download=False)
    checkpoints = missing_shipped_weights(redesign_weights) if shipped_only else missing_model_weights(parameters, redesign_weights)
    problems = [f'module not installed: {name}' for name in modules] + extra_problems + list(checkpoints)
    if check_backend and not (modules or extra_problems):
        if accelerator == 'metal':
            try:
                from bindcraft._engine.metal import verify_metal_backend
                verify_metal_backend()
            except Exception as failure:
                problems.append(f'backend check failed: {failure}')
        elif accelerator.startswith('cuda'):
            try:
                import jax
                import jax.numpy as jnp
                cuda_devices = jax.local_devices(backend='cuda')
                if not cuda_devices:
                    raise RuntimeError('no CUDA devices visible to JAX')
                default_device = jax.devices()[0]
                if default_device not in cuda_devices:
                    raise RuntimeError(f'expected default JAX device on CUDA, got {default_device!r}')
                probe = jax.device_put(jnp.ones((2, 2), dtype=jnp.float32), cuda_devices[0])
                result = float(jax.block_until_ready((probe @ probe)[0, 0]))
                if result != 2.0:
                    raise RuntimeError(f'unexpected CUDA probe result {result!r}')
            except Exception as failure:
                problems.append(f'backend check failed: {failure}')
        elif accelerator == 'tpu':
            try:
                import jax
                import jax.numpy as jnp
                tpu_devices = jax.local_devices(backend='tpu')
                if not tpu_devices:
                    raise RuntimeError('no TPU devices visible to JAX')
                default_device = jax.devices()[0]
                if default_device not in tpu_devices:
                    raise RuntimeError(f'expected default JAX device on TPU, got {default_device!r}')
                probe = jax.device_put(jnp.ones((8, 128), dtype=jnp.bfloat16), tpu_devices[0])
                result = float(jax.block_until_ready((probe @ probe.T)[0, 0]))
                if result != 128.0:
                    raise RuntimeError(f'unexpected TPU probe result {result!r}')
            except Exception as failure:
                problems.append(f'backend check failed: {failure}')
    from bindcraft._engine import ariax_formers_available
    engine_status = (
        'installed (importable; native dispatch is hardware-verified at runtime)'
        if ariax_formers_available()
        else 'not installed (portable JAX fallback)'
    )
    print(f'ariax-formers: {engine_status}')
    for problem in problems:
        print(f'  {problem}', file=sys.stderr)
    for shadowed in shadowed_api_names():
        print(f'  shadowed API name: {shadowed}', file=sys.stderr)
    return 1 if problems else 0

if __name__ == '__main__':
    requested = [argument for argument in sys.argv[1:] if not argument.startswith('-')]
    raise SystemExit(report(requested[0] if requested else '', '--shipped-only' in sys.argv, '--check-backend' in sys.argv))
