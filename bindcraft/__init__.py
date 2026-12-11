# Portions Copyright (c) 2026 Martin Pacesa, University of Zurich, and the BindCraft2 contributors (see LICENSES/BindCraft2-SAL.txt).
# Modifications and additions Copyright (c) 2026 Ariax Bio, LLC (see LICENSE).
# SPDX-License-Identifier: LicenseRef-BindCraft2-SAL AND LicenseRef-AriaxBio-SAL-1.0
import ast
import functools
import importlib.util
import os
import warnings
import pkgutil

from ._apple import configure_before_jax as _configure_before_jax, metal_requested as _metal_requested

_configure_before_jax()

def append_xla_flags(flags: str) -> None:
    os.environ['XLA_FLAGS'] = f"{os.environ.get('XLA_FLAGS', '')} {flags}".strip()

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
if os.environ.get('BINDCRAFT_WORKER_CPUS') and hasattr(os, 'sched_setaffinity'):
    os.sched_setaffinity(0, {int(cpu) for cpu in os.environ['BINDCRAFT_WORKER_CPUS'].split(',') if cpu.strip()})
if not _metal_requested() and os.path.exists('/usr/lib/wsl/lib/libcuda.so.1'):
    os.environ.setdefault('XLA_PYTHON_CLIENT_ALLOCATOR', 'cuda_async')
def _private_tmp_cache_dir(prefix: str) -> str:
    import stat
    import tempfile
    tmp_root = os.environ.get('TMPDIR') or tempfile.gettempdir()
    uid = os.getuid() if hasattr(os, 'getuid') else None
    cand = os.path.join(tmp_root, f'{prefix}_{uid}' if uid is not None else prefix)
    try:
        os.makedirs(cand, mode=0o700, exist_ok=True)
        st = os.lstat(cand)
        if stat.S_ISDIR(st.st_mode) and (uid is None or st.st_uid == uid):
            if uid is not None and (st.st_mode & 0o077):
                os.chmod(cand, 0o700)
            if os.access(cand, os.W_OK):
                return cand
    except OSError:
        pass
    return tempfile.mkdtemp(prefix=f'{prefix}_', dir=tmp_root)

OPERATOR_COMPILATION_CACHE = os.environ.get('JAX_COMPILATION_CACHE_DIR')
OPERATOR_TRITON_CACHE = os.environ.get('TRITON_CACHE_DIR')
_DEFAULT_TMP_XLA_CACHE = None
if not OPERATOR_COMPILATION_CACHE:
    _DEFAULT_TMP_XLA_CACHE = _private_tmp_cache_dir('bindcraft_xla_cache')
    os.environ['JAX_COMPILATION_CACHE_DIR'] = _DEFAULT_TMP_XLA_CACHE
os.environ.setdefault('JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES', 'none')
if not _metal_requested():
    os.environ.setdefault('JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS', '0')
    os.environ.setdefault('JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES', '-1')
_TRITON_GEMM_AUTO_DEFAULT = False

def resolve_triton_gemm_enabled(env: dict[str, str] | None = None) -> bool:
    """Resolve BC2_TRITON_GEMM={auto,1,0} before PJRT init, honoring BC2_FAST_KERNELS=0."""
    mapping = os.environ if env is None else env
    fast_raw = mapping.get('BC2_FAST_KERNELS', '').strip().lower()
    if fast_raw in ('0', 'false', 'no', 'off'):
        return False
    raw = mapping.get('BC2_TRITON_GEMM', '').strip().lower()
    if raw in ('1', 'true', 'yes', 'on'):
        return True
    if raw in ('0', 'false', 'no', 'off'):
        return False
    return _TRITON_GEMM_AUTO_DEFAULT

def _configure_triton_gemm_before_jax() -> None:
    if _metal_requested():
        return
    enabled = resolve_triton_gemm_enabled()
    if 'triton_gemm' not in os.environ.get('XLA_FLAGS', ''):
        append_xla_flags(f"--xla_gpu_enable_triton_gemm={'true' if enabled else 'false'}")
    if enabled and not os.environ.get('TRITON_CACHE_DIR', '').strip():
        home_dir = os.path.expanduser('~')
        if not home_dir or not os.path.isdir(home_dir) or not os.access(home_dir, os.W_OK):
            os.environ['TRITON_CACHE_DIR'] = _private_tmp_cache_dir('bindcraft_triton_cache')

_configure_triton_gemm_before_jax()
if os.environ.get('BC2_XLA_EXTRA', '').strip():
    append_xla_flags(os.environ['BC2_XLA_EXTRA'].strip())
warnings.filterwarnings('ignore', message=r"Error reading persistent compilation cache entry for 'jit_(_where|dot_product_attention)", category=UserWarning)

COMMAND_ENTRY = 'main'
DEFINITION_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
DISPATCHER_MODULE = 'cli'

@functools.cache
def package_modules() -> tuple[str, ...]:
    return tuple(sorted(name for _, name, is_package in pkgutil.iter_modules(__path__) if not is_package and (not name.startswith('_'))))

def module_source(module_name: str) -> str:
    spec = importlib.util.find_spec(f'{__name__}.{module_name}')
    read_source = getattr(spec.loader, 'get_source', None) if spec else None
    return (read_source(spec.name) or '') if read_source else ''

def assigned_names(node: ast.stmt) -> list[str]:
    targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
    return [target.id for target in targets if isinstance(target, ast.Name)]

def defined_names(source: str) -> tuple[str, ...]:
    body = ast.parse(source).body
    declared = [node.value for node in body if '__all__' in assigned_names(node)]
    if declared:
        return tuple(ast.literal_eval(declared[-1]))
    defined = [name for node in body for name in ([node.name] if isinstance(node, DEFINITION_NODES) else assigned_names(node))]
    return tuple(name for name in dict.fromkeys(defined) if not name.startswith('_'))

@functools.cache
def module_definitions() -> dict[str, tuple[str, ...]]:
    definitions = {}
    for module_name in package_modules():
        try:
            definitions[module_name] = defined_names(module_source(module_name))
        except (OSError, SyntaxError, ValueError):
            definitions[module_name] = ()
    return definitions

@functools.cache
def public_api() -> dict[str, str]:
    api: dict[str, str] = {}
    for module_name, names in module_definitions().items():
        for name in names if module_name != DISPATCHER_MODULE else ():
            if name != COMMAND_ENTRY:
                api.setdefault(name, module_name)
    return api

@functools.cache
def shadowed_names() -> dict[str, tuple[str, ...]]:
    contributing = {module: names for module, names in module_definitions().items() if module != DISPATCHER_MODULE}
    defining = {name: tuple(module for module, names in contributing.items() if name in names) for name in public_api()}
    return {name: modules for name, modules in defining.items() if len(modules) > 1}

@functools.cache
def command_modules() -> tuple[str, ...]:
    return tuple(name for name, names in module_definitions().items() if COMMAND_ENTRY in names and name != DISPATCHER_MODULE)

def reload_api() -> None:
    for reading in (package_modules, module_definitions, public_api, shadowed_names, command_modules):
        reading.cache_clear()

def __getattr__(name: str):
    if name == '__all__':
        return tuple(sorted(public_api()))
    if name in public_api():
        return getattr(importlib.import_module(f'{__name__}.{public_api()[name]}'), name)
    if name in package_modules():
        return importlib.import_module(f'{__name__}.{name}')
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')

def __dir__() -> list[str]:
    return sorted({*globals(), *public_api(), *package_modules()})
