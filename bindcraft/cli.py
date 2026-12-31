# Portions Copyright (c) 2026 Martin Pacesa, University of Zurich, and the BindCraft2 contributors (see LICENSES/BindCraft2-SAL.txt).
# Modifications and additions Copyright (c) 2026 Ariax Bio, LLC (see LICENSE).
# SPDX-License-Identifier: LicenseRef-BindCraft2-SAL AND LicenseRef-AriaxBio-SAL-1.2
from bindcraft._engine import bundled_dir, kernel_env
from bindcraft._engine import metal as metal_engine
import ast
from contextlib import contextmanager
import importlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from bindcraft import OPERATOR_COMPILATION_CACHE, OPERATOR_TRITON_CACHE, command_modules, package_modules
from bindcraft.model_weights import missing_model_weights, model_weights

COMMANDS = ('design', 'warmup', 'archive', 'unarchive', 'fetch-weights')
COMMAND_MODULES = {'filter': 'campaign_filter', 'mol1-rank': 'mol1_rank'}
CAMPAIGN_PRESETS = bundled_dir('settings')
USAGE = '\n'.join(('usage: bindcraft design <settings.json> [--core NAME] [--modality NAME[,NAME]] [--early-exit safe|balanced|shadow|off] [--humanize ...] [--metadata <metadata.json>] [--set KEY=VALUE]...',
                   '       bindcraft design --list-targets | --list-modalities | --list-properties | --list-core | --list-settings',
                   '       bindcraft warmup <settings.json> [--core NAME] [--modality NAME[,NAME]] [--set KEY=VALUE]...',
                   '       bindcraft score <design.cif> [--binder CHAINS] [--target CHAINS] [--hotspots SPANS]',
                   '       bindcraft rank <campaign folder> [--on METRIC] [--list]',
                   '       bindcraft mol1-rank <campaign folder> [--table accepted|candidates] [--top N] [--max-rmsd 2.5] [--no-pose-gate] [--no-msa] [--msa-server URL]',
                   '       bindcraft filter <campaign folder> [--where METRIC>=VALUE]... [--filters FILE] [--list]',
                   '       bindcraft campaign_output [<campaign folder> ...]',
                   '       bindcraft archive|unarchive <campaign folder>',
                   '       bindcraft fetch-weights'))

def module_command(command: str):
    module = COMMAND_MODULES.get(command, command)
    if module not in package_modules():
        return None
    return getattr(importlib.import_module(f'bindcraft.{module}'), 'main', None)

COMMAND_PURPOSE = {'warmup': 'Pre-compile a campaign\'s design and validation XLA graphs into the persistent cache without running trajectories.',
                   'archive': 'Pack every trajectory folder of a finished campaign into one archive each, which is what makes it quick to copy.',
                   'unarchive': 'Unpack the trajectory archives of a campaign, so the rounds inside them can be read again.',
                   'fetch-weights': 'Put both checkpoint sets on this machine now, for a compute node whose network reaches nothing.'}

def usage_command(line: str) -> str:
    words = line.split()
    return words[words.index('bindcraft') + 1] if 'bindcraft' in words[:-1] else ''

def command_help_text(command: str) -> str:
    named = [f"usage: {line.strip().removeprefix('usage: ')}" for line in USAGE.splitlines() if command in usage_command(line).split('|')]
    return '\n'.join((*named, '', COMMAND_PURPOSE[command])) if named and command in COMMAND_PURPOSE else usage_text()

def usage_text() -> str:
    spelled = {name for line in USAGE.splitlines() for name in usage_command(line).split('|')} | set(COMMAND_MODULES.values())
    return '\n'.join((USAGE, *(f'       bindcraft {name} [...]' for name in command_modules() if name not in spelled),
                      '', 'bindcraft design -h names every binder format and design property this package ships.',
                      'License: AriaxBio-SAL-1.2 (AI agent policy: AGENTS.md, CLAUDE.md)'))

def split_setting_overrides(arguments: list[str]) -> tuple[list[str], list[str]]:
    paths, assignments, overridden = [], [], False
    for argument in arguments:
        if overridden:
            assignments.append(argument)
        elif argument != '--set':
            paths.append(argument)
        overridden = argument == '--set'
    return paths, assignments + [''] if overridden else assignments

def shipped_preset_names(tier: str) -> tuple[str, ...]:
    return tuple(sorted(path.stem for path in (CAMPAIGN_PRESETS / tier).glob('*.json')))

def design_property_flags() -> dict[str, str]:
    return {'--' + name.replace('_', '-'): name for name in shipped_preset_names('property')}

DESIGN_HELP = '\n'.join(('usage: bindcraft design <settings.json> [--core NAME] [--modality NAME[,NAME]] [--early-exit safe|balanced|shadow|off] [--<property>]...',
                         '                        [--metadata <metadata.json>] [--set KEY=VALUE]...',
                         '',
                         'Design binders against the target a settings file names, on the best practice asked for by name.',
                         '',
                         '  <settings.json>     the campaign: the target it designs against, and anything set by hand',
                         '  --core NAME         a core profile applied under every preset, such as benchmark for a reproducible run',
                         '  --modality NAME     the binder format to design, comma separated to combine (default: binder)',
                         '  --early-exit MODE   empirical trajectory pruning: safe (default), balanced, shadow, or off',
                         '  --set KEY=VALUE     set one setting, over whatever the presets carry; repeat for more',
                         '  --metadata FILE     fields to record with the campaign, which are not settings',
                         '  --list-targets      print the shipped target names alone, one a line',
                         '  --list-modalities   print the modality names alone, one a line',
                         '  --list-properties   print the design property names alone, one a line',
                         '  --list-core         print the core profile names alone, one a line',
                         '  --list-settings     print every setting --set accepts, one a line',
                         '  -h, --help          this help'))

COMMON_SETTINGS = (('project_folder', 'where the campaign writes everything, Binders unless a settings file names one'),
                   ('binder_lengths', 'the binder size, [60,100] for a range to draw from or [80] for one length'),
                   ('number_of_final_designs', 'how many accepted designs to stop at'),
                   ('max_trajectories', 'how many design attempts to spend before giving up'),
                   ('resume', 'true to carry on into a project_folder already written'),
                   ('campaign_seed', 'the seed every trajectory is drawn from'))
SETTING_EXAMPLES = ("  bindcraft design examples/pdl1.json --set 'project_folder=results/my_run'",
                    "  bindcraft design examples/pdl1.json --set 'binder_lengths=[70,90]'")

def campaign_setting_names() -> tuple[str, ...]:
    from bindcraft import module_source
    for node in ast.parse(module_source('settings')).body:
        if 'CAMPAIGN_SETTING_NAMES' in [target.id for target in getattr(node, 'targets', ()) if isinstance(target, ast.Name)]:
            declared = node.value.args[0] if isinstance(node.value, ast.Call) else node.value
            return tuple(sorted(ast.literal_eval(declared)))
    return ()

def common_setting_lines() -> tuple[str, ...]:
    width = max(len(name) for name, _ in COMMON_SETTINGS)
    return tuple(f'  {name:{width}}  {purpose}' for name, purpose in COMMON_SETTINGS)

def preset_descriptions(tier: str) -> dict[str, str]:
    described = {}
    for name in shipped_preset_names(tier):
        try:
            described[name] = json.loads((CAMPAIGN_PRESETS / tier / f'{name}.json').read_text()).get('description') or ''
        except (OSError, ValueError):
            described[name] = ''
    return described

def described_preset_lines(tier: str, flag: bool=False) -> tuple[str, ...]:
    described = preset_descriptions(tier)
    written = {name: '--' + name.replace('_', '-') if flag else name for name in described}
    width = max((len(spelling) for spelling in written.values()), default=0)
    return tuple(f'  {written[name]:{width}}  {description}'.rstrip() for name, description in described.items())

def design_help_text() -> str:
    return '\n'.join((DESIGN_HELP, '',
                      'targets this package ships, as "target" in the campaign file:', *described_preset_lines('target'), '',
                      'binder formats, as --modality NAME:', *described_preset_lines('modality'), '',
                      'design properties, added by their own flag:', *described_preset_lines('property', flag=True), '',
                      'the settings changed most often, as --set KEY=VALUE:', *common_setting_lines(), '',
                      *SETTING_EXAMPLES, '',
                      f'--list-settings names all {len(campaign_setting_names())} of them, and docs/source/reference.md says what each one does.', '',
                      'A preset only sets a default: --set and the settings file both win over it, and a combination',
                      'this package declares unsupported is refused before the campaign starts.', '',
                      'License: AriaxBio-SAL-1.2 (AI agent policy: AGENTS.md, CLAUDE.md)'))

def split_campaign_presets(arguments: list[str]) -> tuple[list[str], list[str]]:
    property_flags = design_property_flags()
    named_flags = {'--modality': 'modality', '--core': 'core'}
    scalar_flags = {'--early-exit': 'early_exit'}
    paths, named_values, assignments, pending, pending_scalar = [], {'modality': [], 'core': []}, [], None, None
    for argument in arguments:
        if pending_scalar:
            assignments.append(f'{pending_scalar}={json.dumps(argument)}')
            pending_scalar = None
        elif pending:
            named_values[pending] += [name for name in argument.split(',') if name]
            pending = None
        elif argument in scalar_flags:
            pending_scalar = scalar_flags[argument]
        elif any(argument.startswith(f'{flag}=') for flag in scalar_flags):
            flag, _, value = argument.partition('=')
            assignments.append(f'{scalar_flags[flag]}={json.dumps(value)}')
        elif argument in named_flags:
            pending = named_flags[argument]
        elif argument in property_flags:
            assignments.append(f'{property_flags[argument]}=true')
        else:
            paths.append(argument)
    assignments += [f'{setting}={json.dumps(names)}' for setting, names in named_values.items() if names]
    return paths, assignments + [''] if (pending or pending_scalar) else assignments

def split_metadata_file(arguments: list[str]) -> tuple[list[str], str | None]:
    paths, metadata_path, named = [], None, False
    for argument in arguments:
        if named:
            metadata_path, named = argument, False
        elif argument == '--metadata':
            named = True
        else:
            paths.append(argument)
    return paths, '' if named else metadata_path

def _query_cuda_gpus() -> list[tuple[str, str, str]]:
    try:
        listing = subprocess.run(
            ['nvidia-smi', '--query-gpu=uuid,name,compute_cap', '--format=csv,noheader'],
            capture_output=True, text=True, check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return []
    rows = []
    for line in listing.splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) >= 3:
            rows.append((parts[0], ','.join(parts[1:-1]).strip(), parts[-1]))
    return rows


def design_card_name() -> str | None:
    from bindcraft._engine import tpu as tpu_platform
    from bindcraft.design_workers import visible_design_gpus
    names = {uuid: name for uuid, name, _cc in _query_cuda_gpus()}
    gpu_name = next(filter(None, map(names.get, visible_design_gpus())), None)
    if gpu_name:
        return gpu_name
    if tpu_platform.tpu_requested():
        return f"tpu_{tpu_platform.tpu_accelerator_name() or 'generic'}"
    return None

def campaign_compile_cache_root(settings_path: str, assignments: list[str]=()) -> str | None:
    named = [value for name, _, value in (assignment.partition('=') for assignment in assignments) if name.strip() == 'project_folder']
    try:
        project_folder = named[-1] if named else json.loads(Path(settings_path).read_text(encoding='utf-8')).get('project_folder', 'bindcraft_campaign')
        return os.path.join(os.path.abspath(project_folder), 'compile_cache')
    except (OSError, ValueError, AttributeError):
        return None

def operator_compile_cache_root() -> str | None:
    home_cache = os.environ.get('XDG_CACHE_HOME') or os.path.join(os.path.expanduser('~'), '.cache')
    root = os.path.join(home_cache, 'bindcraft', 'compile_cache')
    try:
        os.makedirs(root, exist_ok=True)
        return root if os.access(root, os.W_OK) else None
    except OSError:
        return None

_FALSE_ENV_VALUES = frozenset({'0', 'false', 'f', 'no', 'n', 'off'})
_CUDA_CACHE_ENV_KEYS = (
    'JAX_COMPILATION_CACHE_DIR',
    'TRITON_CACHE_DIR',
    'JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS',
    'JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES',
)
_CUDA_CACHE_JAX_CONFIG_KEYS = (
    'jax_compilation_cache_dir',
    'jax_persistent_cache_min_compile_time_secs',
    'jax_persistent_cache_min_entry_size_bytes',
)
_JAX_CACHE_THRESHOLD_DEFAULTS = {
    'jax_persistent_cache_min_compile_time_secs': 1.0,
    'jax_persistent_cache_min_entry_size_bytes': 0,
}
_CACHE_PRIOR_STATES: dict[str, tuple[dict[str, str | None] | None, dict[str, object] | None, bool]] = {
    'cuda': (None, None, False),
    'metal': (None, None, False),
}


def _cuda_persistent_cache_env_disabled() -> bool:
    return kernel_env('BC2_CUDA_PERSISTENT_CACHE', '').strip().lower() in _FALSE_ENV_VALUES


def _capture_jax_cache_config(jax_mod, keys: tuple[str, ...]) -> dict[str, object]:
    cfg = getattr(jax_mod, 'config', None)
    return {k: getattr(cfg, k, None) for k in keys}


def _restore_jax_cache_config(jax_mod, prior_cfg: dict[str, object] | None, prior_env: dict[str, str | None] | None, keys: tuple[str, ...]) -> None:
    from jax.experimental.compilation_cache import compilation_cache as _cc
    _cc.reset_cache()
    if prior_cfg is not None:
        prior_dir = prior_cfg.get('jax_compilation_cache_dir')
        if prior_dir:
            _cc.set_cache_dir(str(prior_dir))
        else:
            jax_mod.config.update('jax_compilation_cache_dir', None)
        for key in keys:
            if key != 'jax_compilation_cache_dir' and key in prior_cfg and prior_cfg[key] is not None:
                jax_mod.config.update(key, prior_cfg[key])
        return
    if prior_env is not None:
        prev_dir = prior_env.get('JAX_COMPILATION_CACHE_DIR')
        if prev_dir:
            _cc.set_cache_dir(str(prev_dir))
        else:
            jax_mod.config.update('jax_compilation_cache_dir', None)
        for env_key, cfg_key, cast in (
            ('JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS', 'jax_persistent_cache_min_compile_time_secs', float),
            ('JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES', 'jax_persistent_cache_min_entry_size_bytes', int),
        ):
            if cfg_key not in keys:
                continue
            prev_val = prior_env.get(env_key)
            if prev_val is not None:
                try:
                    jax_mod.config.update(cfg_key, cast(prev_val))
                except ValueError:
                    pass
            else:
                entry = (getattr(jax_mod.config, 'meta', None) or {}).get(cfg_key)
                default_val = entry.default if hasattr(entry, 'default') else _JAX_CACHE_THRESHOLD_DEFAULTS[cfg_key]
                jax_mod.config.update(cfg_key, default_val)


def _snapshot_cache_state(kind: str, env_keys: tuple[str, ...], cfg_keys: tuple[str, ...]) -> None:
    prior_env, prior_cfg, captured = _CACHE_PRIOR_STATES[kind]
    if prior_env is None:
        prior_env = {k: os.environ.get(k) for k in env_keys}
    if not captured and 'jax' in sys.modules:
        prior_cfg = _capture_jax_cache_config(sys.modules['jax'], cfg_keys)
        captured = True
    _CACHE_PRIOR_STATES[kind] = (prior_env, prior_cfg, captured)


def _restore_cache_state(kind: str, cfg_keys: tuple[str, ...], *, require_captured: bool = False) -> None:
    prior_env, prior_cfg, captured = _CACHE_PRIOR_STATES[kind]
    if prior_env is not None:
        for key, prev in prior_env.items():
            if prev is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev
    should_restore_jax = (captured if require_captured else (prior_cfg is not None or prior_env is not None))
    if should_restore_jax and 'jax' in sys.modules:
        try:
            _restore_jax_cache_config(sys.modules['jax'], prior_cfg, prior_env, cfg_keys)
        except Exception as exc:
            print(f'warning: unable to restore JAX compilation cache: {exc}', file=sys.stderr)
    _CACHE_PRIOR_STATES[kind] = (None, None, False)


def restore_cuda_compile_cache() -> None:
    """Restore env vars and JAX cache config mutated by an earlier CUDA cache activation."""
    _restore_cache_state('cuda', _CUDA_CACHE_JAX_CONFIG_KEYS)


def _snapshot_cuda_cache_state() -> None:
    _snapshot_cache_state('cuda', _CUDA_CACHE_ENV_KEYS, _CUDA_CACHE_JAX_CONFIG_KEYS)


def _detect_cuda_cc() -> tuple[int, int] | None:
    """Pure-stdlib compute-cap probe (never imports JAX)."""
    from bindcraft.design_workers import visible_design_gpus
    caps = {uuid: cc for uuid, _name, cc in _query_cuda_gpus() if cc}
    cc_raw = next(filter(None, map(caps.get, visible_design_gpus())), None)
    if cc_raw is None and caps:
        cc_raw = next(iter(caps.values()))
    if cc_raw and '.' in cc_raw:
        try:
            maj_s, min_s = cc_raw.split('.', 1)
            return (int(maj_s), int(min_s))
        except ValueError:
            return None
    return None


def compile_cache_namespace(card: str) -> str:
    """Choose the application cache directory before importing JAX."""
    from bindcraft._engine import cuda_dso_tag
    from importlib.metadata import PackageNotFoundError, version
    try:
        jaxlib_ver = version('jaxlib')
    except PackageNotFoundError:
        jaxlib_ver = 'unknown'
    if card.lower().startswith('tpu_'):
        try:
            libtpu_ver = version('libtpu')
        except PackageNotFoundError:
            libtpu_ver = 'none'
        raw = f'{card}_jaxlib_{jaxlib_ver}_libtpu_{libtpu_ver}'
        return re.sub(r'[^A-Za-z0-9._-]+', '_', raw).strip('_')
    cueq_tag, cueq_ver = 'none', 'none'
    order = (12, 13) if ('jax_plugins.xla_cuda12' in sys.modules and 'jax_plugins.xla_cuda13' not in sys.modules) else (13, 12)
    for major in order:
        try:
            cueq_ver = version(f'cuequivariance-ops-jax-cu{major}')
            cueq_tag = f'cu{major}'
            break
        except PackageNotFoundError:
            continue
    trunk_tag = cuda_dso_tag(_detect_cuda_cc())
    raw = f'{card}_jaxlib_{jaxlib_ver}_cueq_{cueq_tag}_{cueq_ver}' + (f'_tc2_{trunk_tag}' if trunk_tag else '')
    return re.sub(r'[^A-Za-z0-9._-]+', '_', raw).strip('_')

def _norm_cache_path(path_obj) -> str | None:
    if path_obj is None:
        return None
    try:
        s = os.fspath(path_obj)
    except TypeError:
        s = str(path_obj)
    s = s.strip()
    if s.startswith('gs://'):
        return s.rstrip('/')
    return os.path.realpath(s) if s else None


def _apply_jax_compile_cache(compile_cache: str, *, set_thresholds: bool=False, is_metal: bool=False) -> None:
    if 'jax' not in sys.modules:
        return
    try:
        jax_mod = sys.modules['jax']
        prev_dir = getattr(jax_mod.config, 'jax_compilation_cache_dir', None)
        norm_target = _norm_cache_path(compile_cache)
        norm_prev = _norm_cache_path(prev_dir)
        from jax.experimental.compilation_cache import compilation_cache as _cc
        active_cache = None
        active_path = None
        try:
            from jax._src import compilation_cache as _scc
            active_cache = getattr(_scc, '_cache', None)
            active_path = _norm_cache_path(getattr(active_cache, '_path', None))
        except Exception:
            pass
        needs_reset = (norm_prev != norm_target) or (active_cache is not None and active_path != norm_target)
        if needs_reset:
            _cc.reset_cache()
        if norm_prev != norm_target or needs_reset:
            _cc.set_cache_dir(compile_cache)
        if set_thresholds:
            if os.environ.get('JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS', '0') == '0':
                jax_mod.config.update('jax_persistent_cache_min_compile_time_secs', 0)
            if os.environ.get('JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES', '-1') == '-1':
                jax_mod.config.update('jax_persistent_cache_min_entry_size_bytes', -1)
        if is_metal and metal_engine.backend is not None and hasattr(jax_mod, 'devices'):
            metal_engine.kernels.enable_metal_jax_persistent_cache()
    except Exception as exc:
        print(f'warning: unable to switch JAX compilation cache to {compile_cache}: {exc}', file=sys.stderr)

CAP_M7_LOWERCACHE = 1 << 33  # 0x200000000 (metaljax_fbc_kernels_abi_v2)
_METAL_CACHE_ENV_KEYS = (
    'JAX_COMPILATION_CACHE_DIR',
    'JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS',
    'JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES',
)
_METAL_CACHE_JAX_CONFIG_KEYS = ('jax_compilation_cache_dir',)


def _metal_lowercache_env_disabled() -> bool:
    return kernel_env('TC2_METAL_LOWERCACHE', '').strip().lower() in _FALSE_ENV_VALUES


def restore_metal_compile_cache() -> None:
    """Restore env vars and JAX cache config mutated by an earlier Metal cache activation."""
    _restore_cache_state('metal', _METAL_CACHE_JAX_CONFIG_KEYS, require_captured=True)


def _snapshot_metal_cache_state() -> None:
    _snapshot_cache_state('metal', _METAL_CACHE_ENV_KEYS, _METAL_CACHE_JAX_CONFIG_KEYS)

def metal_compile_cache_namespace(chip: str, plugin_sha256: str | None, caps_v2: int) -> str:
    """Build a Metal persistent compile-cache namespace (chip + plugin sha[:12] + caps_v2 + jaxlib)."""
    from importlib.metadata import PackageNotFoundError, version
    try:
        jaxlib_ver = version('jaxlib')
    except PackageNotFoundError:
        jaxlib_ver = 'unknown'
    sha_tag = (plugin_sha256 or 'unknown')[:12]
    raw = f'metal_{chip or "apple"}_{sha_tag}_caps_{int(caps_v2):x}_jaxlib_{jaxlib_ver}'
    return re.sub(r'[^A-Za-z0-9._-]+', '_', raw).strip('_')

def _probe_metal_caps_v2(dylib_path: str | None, *, already_loaded: bool) -> int:
    """Probe metaljax_fbc_kernels_abi_v2() without mutating parent MLX env vars pre-config."""
    if not dylib_path or not os.path.isfile(dylib_path):
        return 0
    import ctypes
    if already_loaded:
        try:
            lib = ctypes.CDLL(dylib_path)
            fn = getattr(lib, 'metaljax_fbc_kernels_abi_v2', None)
            if fn is None:
                return 0
            fn.argtypes = []
            fn.restype = ctypes.c_uint64
            return int(fn())
        except OSError:
            return 0
    probe_code = (
        'import ctypes, sys; '
        'lib = ctypes.CDLL(sys.argv[1]); '
        'fn = getattr(lib, "metaljax_fbc_kernels_abi_v2", None); '
        'print(0 if fn is None else int((setattr(fn, "restype", ctypes.c_uint64) or fn())))'
    )
    try:
        out = subprocess.run(
            [sys.executable, '-c', probe_code, dylib_path],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if out.returncode == 0 and out.stdout.strip():
            return int(out.stdout.strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return 0
    return 0

def _resolve_metal_compile_cache_key() -> str | None:
    """Return a Metal JAX persistent compile-cache namespace when persistent cache support is lit."""
    if _metal_lowercache_env_disabled():
        return None
    from bindcraft._engine.metal import memory as _mmp
    if _mmp is None:
        return None
    ident = _mmp.metal_plugin_identity()
    caps_v2 = _probe_metal_caps_v2(ident.get('dylib_path'), already_loaded=bool(ident.get('loaded')))
    if not (caps_v2 & CAP_M7_LOWERCACHE):
        return None
    chip = str(ident.get('chip') or 'apple')
    return metal_compile_cache_namespace(chip, ident.get('dylib_sha256'), caps_v2)

def use_campaign_compile_cache(settings_path: str, assignments: list[str]=()) -> str | None:
    from bindcraft._engine import tpu as tpu_platform
    if OPERATOR_COMPILATION_CACHE:
        is_gcs = OPERATOR_COMPILATION_CACHE.strip().startswith('gs://')
        target_cache = _norm_cache_path(OPERATOR_COMPILATION_CACHE) if is_gcs else OPERATOR_COMPILATION_CACHE
        if is_gcs:
            missing_gcs = []
            for mod, pkg in (('etils.epath', 'etils[epath]'), ('gcsfs', 'gcsfs')):
                try:
                    found = importlib.util.find_spec(mod) is not None
                except (ImportError, ValueError):
                    found = False
                if not found:
                    missing_gcs.append(pkg)
            if missing_gcs:
                print(f'warning: GCS compilation cache {target_cache} requires {", ".join(missing_gcs)} to persist across processes', file=sys.stderr)
        if not OPERATOR_TRITON_CACHE and not is_gcs and not tpu_platform.tpu_requested():
            os.environ['TRITON_CACHE_DIR'] = os.path.join(OPERATOR_COMPILATION_CACHE, 'triton')
        _apply_jax_compile_cache(target_cache, set_thresholds=False, is_metal=metal_engine.metal_requested())
        return target_cache
    is_cuda_card = False
    is_metal = metal_engine.metal_requested()
    if is_metal:
        cache_key = _resolve_metal_compile_cache_key()
        if cache_key is None:
            restore_metal_compile_cache()
            return None
        card = 'metal_'
    else:
        card = design_card_name()
        if card is None:
            return None
        is_cuda_card = not card.lower().startswith('tpu_')
        if is_cuda_card and _cuda_persistent_cache_env_disabled():
            restore_cuda_compile_cache()
            return None
        cache_key = compile_cache_namespace(card)
    # Prefer the user-wide persistent cache (~/.cache/bindcraft/compile_cache/<namespace>)
    # so separate campaigns on the same GPU reuse compiled graphs as documented, falling back
    # to the campaign folder when the user cache directory is read-only.
    for root in (operator_compile_cache_root(), campaign_compile_cache_root(settings_path, assignments)):
        if root is None:
            continue
        compile_cache = os.path.join(root, cache_key)
        try:
            os.makedirs(compile_cache, exist_ok=True)
        except OSError:
            continue
        if not os.access(compile_cache, os.W_OK):
            continue
        if is_metal:
            _snapshot_metal_cache_state()
        if is_cuda_card:
            _snapshot_cuda_cache_state()
        os.environ['JAX_COMPILATION_CACHE_DIR'] = compile_cache
        if not OPERATOR_TRITON_CACHE and is_cuda_card:
            os.environ['TRITON_CACHE_DIR'] = os.path.join(compile_cache, 'triton')
        os.environ.setdefault('JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS', '0')
        os.environ.setdefault('JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES', '-1')
        _apply_jax_compile_cache(compile_cache, set_thresholds=True, is_metal=is_metal)
        return compile_cache
    if is_cuda_card:
        restore_cuda_compile_cache()
    if is_metal:
        restore_metal_compile_cache()
    return None

def _parse_simple_override(raw: str):
    text = raw.strip()
    low = text.lower()
    if low == 'true':
        return True
    if low == 'false':
        return False
    if low in ('null', 'none'):
        return None
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return text


def _overridden_dict(request: dict, overrides: dict) -> dict:
    merged = dict(request)
    for name, value in overrides.items():
        merged[name] = _overridden_dict(merged[name], value) if isinstance(value, dict) and isinstance(merged.get(name), dict) else value
    return merged


def _parse_cli_overrides(assignments: list[str] | tuple[str, ...]) -> dict:
    """Stdlib-only equivalent of settings.parse_setting_overrides (never imports JAX)."""
    overrides: dict = {}
    for assignment in assignments:
        name, separator, value = assignment.partition('=')
        if not separator or not name:
            continue
        block = overrides
        *blocks, setting = name.split('.')
        for block_name in blocks:
            child = block.setdefault(block_name.strip(), {})
            if not isinstance(child, dict):
                child = {}
                block[block_name.strip()] = child
            block = child
        block[setting.strip()] = _parse_simple_override(value)
    return overrides


def _read_preset_json(tier: str, name: str) -> dict:
    path = CAMPAIGN_PRESETS / tier / f'{name}.json'
    try:
        loaded = json.loads(path.read_text(encoding='utf-8'))
        return loaded if isinstance(loaded, dict) else {}
    except (OSError, ValueError):
        return {}


def _resolve_cli_settings(settings_path: str, assignments: list[str] | tuple[str, ...] = ()) -> dict:
    """Resolve core/target/modality/property presets + file + CLI overrides without importing JAX."""
    try:
        raw = json.loads(Path(settings_path).read_text(encoding='utf-8'))
        request = raw if isinstance(raw, dict) else {}
    except (OSError, ValueError):
        request = {}
    overrides = _parse_cli_overrides(assignments)
    combined = _overridden_dict(request, overrides)
    layers: list[dict] = []
    # Core profiles
    core_names = combined.get('core') or ()
    core_names = (core_names,) if isinstance(core_names, str) else tuple(core_names)
    for cname in core_names:
        if cname and cname not in ('default', 'reference'):
            layers.append(_read_preset_json('core', str(cname)))
    # Target, modality, and boolean property presets (mirroring settings.PRESET_TIERS)
    target_names = combined.get('target') or ()
    target_names = (target_names,) if isinstance(target_names, str) else tuple(target_names)
    for tname in target_names:
        if tname:
            layers.append(_read_preset_json('target', str(tname)))
    modality_names = combined.get('modality') or ()
    modality_names = (modality_names,) if isinstance(modality_names, str) else tuple(modality_names)
    for mname in modality_names:
        if mname:
            layers.append(_read_preset_json('modality', str(mname)))
    for pname in shipped_preset_names('property'):
        if combined.get(pname):
            layers.append(_read_preset_json('property', pname))
    resolved: dict = {}
    for layer in (*layers, combined):
        resolved = _overridden_dict(resolved, layer)
    return resolved


def _cli_tpu_chip_plan(settings_path: str, assignments: list[str] = ()) -> tuple[list[str], str | None]:
    """Return ``(fanout_chips, in_process_single_chip)`` before JAX is imported.

    - Multi-chip fan-out returns ``(selected_chips, None)`` so the parent stays CPU-only
      and never locks ``/dev/vfio/<n>`` before spawning isolated workers.
    - Single-chip runs on hosts with >= 2 TPU chips return ``([], physical_chip)`` so the
      parent pins ``TPU_VISIBLE_CHIPS`` + ``1,1,1`` bounds before importing JAX and never
      grabs all chips on the host.
    """
    if 'BINDCRAFT_WORKER_ID' in os.environ:
        return [], None
    from bindcraft._engine import tpu as tpu_platform
    if not tpu_platform.tpu_requested():
        return [], None
    chips = tpu_platform.visible_tpu_chips()
    if not chips:
        return [], None
    settings = _resolve_cli_settings(settings_path, assignments)
    mol1_enabled = bool(settings.get('mol1'))
    if len(chips) < 2 and not mol1_enabled:
        return [], None
    selector = os.environ.get('BINDCRAFT_TPU_IDS', os.environ.get('BINDCRAFT_GPU_IDS', settings.get('gpu_ids')))
    selected, missing = tpu_platform.resolve_tpu_chip_selection(chips, selector)
    if missing:
        raise ValueError(f'requested TPU chips {missing} are not visible to this process')
    if not selected:
        return [], None
    # Cloud TPU /dev/vfio/<n> is single-process exclusive: keep the parent CPU-only even for
    # 1-chip --mol1 runs so the AF2 worker exits and releases the chip before Mol-1 catch-up.
    if mol1_enabled:
        return (selected if settings.get('auto_multi_gpu', True) else selected[:1]), None
    if not settings.get('auto_multi_gpu', True):
        return [], selected[0]
    if len(selected) < 2:
        return [], selected[0]
    # Reconcile trajectory budget with campaign_trajectory_budget() (default 100 for trajectory_only).
    raw_max_traj = settings.get('max_trajectories')
    if raw_max_traj in (None, '') and settings.get('trajectory_only'):
        raw_max_traj = 100
    raw_workers = os.environ.get('BINDCRAFT_DESIGN_WORKERS')
    if raw_workers is None or raw_workers == '':
        raw_workers = settings.get('design_workers')
    for val, allow_zero in ((raw_max_traj, True), (raw_workers, False)):
        try:
            if val is not None and val != '':
                ival = int(val)
                if ival == 1 or (allow_zero and ival == 0):
                    return [], selected[0]
        except (TypeError, ValueError):
            pass
    return selected, None


@contextmanager
def _pinned_env(updates: dict[str, str]):
    saved = {env_key: os.environ.get(env_key) for env_key in updates}
    os.environ.update(updates)
    try:
        yield
    finally:
        for env_key, prev in saved.items():
            if prev is None:
                os.environ.pop(env_key, None)
            else:
                os.environ[env_key] = prev


def design(settings_path: str, assignments: list[str]=(), metadata_path: str | None=None) -> None:
    compile_cache = use_campaign_compile_cache(settings_path, assignments)
    # Keep multi-chip Cloud TPU parent processes off PJRT/VFIO so child workers can open /dev/vfio/<n> exclusively,
    # and isolate single-chip runs on multi-chip hosts before JAX initializes.
    fanout_chips: list[str] = []
    single_chip: str | None = None
    if 'jax' not in sys.modules:
        try:
            fanout_chips, single_chip = _cli_tpu_chip_plan(settings_path, assignments)
        except ValueError as refusal:
            print(f'campaign refused:\n{refusal}', file=sys.stderr)
            raise SystemExit(2)
    else:
        from bindcraft._engine import tpu as tpu_platform
        if 'BINDCRAFT_WORKER_ID' not in os.environ and tpu_platform.tpu_requested():
            try:
                preinit_fanout, preinit_single = _cli_tpu_chip_plan(settings_path, assignments)
            except ValueError as refusal:
                print(f'campaign refused:\n{refusal}', file=sys.stderr)
                raise SystemExit(2)
            already_parent = os.environ.get('BINDCRAFT_TPU_PARENT_RESOLVED') == '1'
            if preinit_fanout and not already_parent:
                print(
                    'campaign refused:\n'
                    'JAX was already imported before CLI multi-chip TPU isolation planning '
                    f'(requested chips {preinit_fanout}). Restart in a clean process where JAX is '
                    'imported after CLI chip planning.',
                    file=sys.stderr,
                    flush=True,
                )
                raise SystemExit(2)
            if preinit_single is not None:
                print(
                    'warning: JAX was already imported before CLI TPU chip planning; '
                    'single-chip isolation may be incomplete',
                    file=sys.stderr,
                    flush=True,
                )
    env_updates: dict[str, str] = {}
    if fanout_chips:
        saved_jp = os.environ.get('JAX_PLATFORMS')
        env_updates = {
            'BINDCRAFT_TPU_PARENT_ORIG_JAX_PLATFORMS': saved_jp if saved_jp is not None else '__UNSET__',
            'BINDCRAFT_TPU_PARENT_CHIPS': ','.join(fanout_chips),
            'BINDCRAFT_TPU_PARENT_RESOLVED': '1',
            'JAX_PLATFORMS': 'cpu',
        }
    elif single_chip is not None:
        env_updates = {
            'TPU_VISIBLE_CHIPS': single_chip,
            'TPU_CHIPS_PER_HOST_BOUNDS': '1,1,1',
            'TPU_HOST_BOUNDS': '1,1,1',
            'BINDCRAFT_TPU_SINGLE_CHIP_RESOLVED': '1',
        }
    with _pinned_env(env_updates):
        from bindcraft.campaign import launch_campaign
        from bindcraft.design_workers import running_as_design_worker
        if compile_cache and not running_as_design_worker():
            print(f'compiled graphs cached in {compile_cache}', flush=True)
        from bindcraft.preflight import CampaignPreflightError
        try:
            status = launch_campaign(settings_path, assignments, metadata_path=metadata_path)
        except CampaignPreflightError as refusal:
            print(f'campaign refused:\n{refusal}', file=sys.stderr)
            raise SystemExit(2)
        if status:
            raise SystemExit(status)

def warmup(settings_path: str, assignments: list[str]=()) -> None:
    from bindcraft._engine import tpu as tpu_platform
    if metal_engine.metal_requested() and _resolve_metal_compile_cache_key() is None:
        print('warmup skipped on Apple Silicon Metal: Metal backend does not use a persistent XLA disk cache', flush=True)
        return
    compile_cache = use_campaign_compile_cache(settings_path, assignments)
    env_updates: dict[str, str] = {}
    if 'jax' not in sys.modules and tpu_platform.tpu_requested():
        try:
            fanout_chips, single_chip = _cli_tpu_chip_plan(settings_path, assignments)
        except ValueError as refusal:
            print(f'warmup refused:\n{refusal}', file=sys.stderr)
            raise SystemExit(2)
        warmup_chip = single_chip or (fanout_chips[0] if fanout_chips else None)
        if warmup_chip is not None and not os.environ.get('TPU_VISIBLE_CHIPS', '').strip():
            env_updates = {
                'TPU_VISIBLE_CHIPS': warmup_chip,
                'TPU_CHIPS_PER_HOST_BOUNDS': '1,1,1',
                'TPU_HOST_BOUNDS': '1,1,1',
                'BINDCRAFT_TPU_SINGLE_CHIP_RESOLVED': '1',
            }
    with _pinned_env(env_updates):
        if compile_cache:
            print(f'warming compiled graphs into {compile_cache}', flush=True)
        from bindcraft.campaign import warmup_campaign
        from bindcraft.preflight import CampaignPreflightError
        try:
            status = warmup_campaign(settings_path, assignments)
        except CampaignPreflightError as refusal:
            print(f'warmup refused:\n{refusal}', file=sys.stderr)
            raise SystemExit(2)
        if status:
            raise SystemExit(status)

def archive_trajectories(command: str, project_folder: str) -> None:
    from bindcraft.campaign_output import archive_campaign_trajectories, restore_campaign_trajectories
    packed = (archive_campaign_trajectories if command == 'archive' else restore_campaign_trajectories)(project_folder)
    print(f'{command}d {len(packed)} trajectory folder(s) under {project_folder}', flush=True)

def fetch_weights() -> None:
    try:
        parameters, redesign_weights = model_weights()
    except (ValueError, OSError) as failure:
        print(failure, file=sys.stderr)
        raise SystemExit(2)
    missing = missing_model_weights(parameters, redesign_weights)
    if missing:
        print('checkpoints missing or unfinished:\n' + '\n'.join(f'  {problem}' for problem in missing), file=sys.stderr)
        raise SystemExit(2)
    print(f'AlphaFold parameters {parameters}\nProteinMPNN weights {redesign_weights}')

def main(arguments: list[str] | None=None) -> None:
    arguments = list(sys.argv[1:] if arguments is None else arguments)
    for flag, tier in (('--list-targets', 'target'), ('--list-modalities', 'modality'), ('--list-properties', 'property')):
        if flag in arguments:
            print('\n'.join(shipped_preset_names(tier)))
            return
    if '--list-core' in arguments:
        print('\n'.join(name for name in shipped_preset_names('core') if name not in ('default', 'reference')))
        return
    if '--list-settings' in arguments:
        print('\n'.join(campaign_setting_names()))
        return
    command, rest = (arguments[0], arguments[1:]) if arguments else ('', [])
    if command and command not in COMMANDS and command not in COMMAND_MODULES and command not in package_modules() and (not command.startswith('-')):
        command, rest = 'design', arguments
    if command in COMMANDS and {'-h', '--help'} & set(rest):
        print(design_help_text() if command == 'design' else command_help_text(command))
        return
    if command == 'design':
        settings_paths, assignments = split_setting_overrides(rest)
        settings_paths, preset_assignments = split_campaign_presets(settings_paths)
        settings_paths, metadata_path = split_metadata_file(settings_paths)
        if len(settings_paths) == 1 and metadata_path != '':
            return design(settings_paths[0], preset_assignments + assignments, metadata_path)
    if command == 'warmup':
        settings_paths, assignments = split_setting_overrides(rest)
        settings_paths, preset_assignments = split_campaign_presets(settings_paths)
        if len(settings_paths) == 1:
            return warmup(settings_paths[0], preset_assignments + assignments)
    if command in ('archive', 'unarchive') and len(rest) == 1:
        return archive_trajectories(command, rest[0])
    if command == 'fetch-weights' and (not rest):
        return fetch_weights()
    run_module = module_command(command) if command else None
    if run_module:
        return run_module(rest)
    asked_for_help = command in ('-h', '--help')
    print(usage_text(), file=sys.stdout if asked_for_help else sys.stderr)
    raise SystemExit(0 if asked_for_help else 2)
if __name__ == '__main__':
    main()
