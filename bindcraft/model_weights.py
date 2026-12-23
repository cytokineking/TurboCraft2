import os
import shutil
import sys
import tarfile
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

MPNN_WEIGHT_VARIANTS = {'neutral': 'weights_neutral', 'negative': 'weights_negative', 'positive': 'weights_positive'}
DEFAULT_MPNN_MODEL = 'v_48_020'
DEFAULT_MPNN_VARIANT = 'negative'
CAMPAIGN_MODELS = tuple(f'model_{index}_multimer_v3' for index in range(1, 6)) + ('model_1_ptm', 'model_2_ptm')
MPNN_CHECKPOINT_FLOOR, ALPHAFOLD_CHECKPOINT_FLOOR = 1 << 20, 100 << 20
DEFAULT_WEIGHT_LOAD_WORKERS = 4
RAW_NPZ_ROLLING_WINDOW = 2
ALPHAFOLD_PARAMETER_URL = 'https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar'
ALPHAFOLD_PARAMETER_GIGABYTES = 5.3
SHIPPED_WEIGHTS = Path(__file__).resolve().parent / 'weights'

def weight_cache() -> Path:
    return Path(os.environ.get('BINDCRAFT_WEIGHTS') or Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache') / 'bindcraft')

def proteinmpnn_weights() -> str:
    return os.environ.get('BINDCRAFT_MPNN_WEIGHTS') or str(SHIPPED_WEIGHTS / 'proteinmpnn' / MPNN_WEIGHT_VARIANTS['neutral'])

def mpnn_variant_directory(data_dir: str, variant: str) -> str:
    variant = str(variant).lower()
    if variant not in MPNN_WEIGHT_VARIANTS:
        raise ValueError(f'unknown mpnn_variant {variant!r}; use one of {", ".join(sorted(MPNN_WEIGHT_VARIANTS))}')
    return os.path.join(os.path.dirname(data_dir.rstrip(os.sep)), MPNN_WEIGHT_VARIANTS[variant])

def alphafold_parameter_file(parameters: str, model_name: str) -> str | None:
    candidate_paths = (os.path.join(parameters, 'params', f'params_{model_name}.npz'), os.path.join(parameters, f'params_{model_name}.npz'), os.path.join(parameters, 'params', f'{model_name}.npz'), os.path.join(parameters, f'{model_name}.npz'))
    return next((path for path in candidate_paths if os.path.isfile(path)), None)

def whole_checkpoint(path: str | None, floor_bytes: int) -> bool:
    return bool(path) and os.path.isfile(path) and os.path.getsize(path) >= floor_bytes

def missing_shipped_weights(redesign_weights: str) -> tuple[str, ...]:
    return tuple(f'ProteinMPNN {variant} weights: no checkpoint at {checkpoint}' for variant in sorted(MPNN_WEIGHT_VARIANTS) for checkpoint in (os.path.join(mpnn_variant_directory(redesign_weights, variant), f'{DEFAULT_MPNN_MODEL}.npz'),) if not whole_checkpoint(checkpoint, MPNN_CHECKPOINT_FLOOR))

def missing_model_weights(parameters: str, redesign_weights: str) -> tuple[str, ...]:
    problems = [f'ProteinMPNN {variant} weights: no checkpoint at {checkpoint}' for variant in sorted(MPNN_WEIGHT_VARIANTS) for checkpoint in (os.path.join(mpnn_variant_directory(redesign_weights, variant), f'{DEFAULT_MPNN_MODEL}.npz'),) if not whole_checkpoint(checkpoint, MPNN_CHECKPOINT_FLOOR)]
    for model_name in CAMPAIGN_MODELS:
        checkpoint = alphafold_parameter_file(parameters, model_name) if parameters else None
        if not whole_checkpoint(checkpoint, ALPHAFOLD_CHECKPOINT_FLOOR):
            problems.append(f'AlphaFold {model_name}: {checkpoint or f"no params_{model_name}.npz under {parameters or chr(39)+chr(39)}"}')
    return tuple(problems)

def holds_alphafold_parameters(directory: Path) -> bool:
    return any(directory.glob('params_*.npz')) or any((directory / 'params').glob('params_*.npz'))

def alphafold_parameters(download: bool=True) -> str:
    configured = os.environ.get('BINDCRAFT_AF2_PARAMS')
    if configured:
        return configured
    cached = weight_cache() / 'alphafold'
    found = next((directory for directory in (SHIPPED_WEIGHTS / 'alphafold', cached) if directory.is_dir() and holds_alphafold_parameters(directory)), None)
    if found is not None:
        return str(found)
    return download_alphafold_parameters(cached) if download else ''

def download_alphafold_parameters(destination: Path) -> str:
    print(f'bindcraft: downloading AlphaFold parameters ({ALPHAFOLD_PARAMETER_GIGABYTES:.1f} GB, once) to {destination}', flush=True)
    staging = Path(f'{destination}.incoming.{os.getpid()}')
    shutil.rmtree(staging, ignore_errors=True)
    try:
        staging.mkdir(parents=True)
        archive = staging / 'alphafold_params.tar'
        with urllib.request.urlopen(ALPHAFOLD_PARAMETER_URL, timeout=60) as response, open(archive, 'wb') as archive_file:
            expected = int(response.headers.get('Content-Length') or 0) / 1e9 or ALPHAFOLD_PARAMETER_GIGABYTES
            drawing = sys.stdout.isatty()
            while chunk := response.read(1 << 22):
                archive_file.write(chunk)
                if drawing:
                    print(f'\r  {archive_file.tell() / 1e9:.1f} of {expected:.1f} GB', end='', flush=True)
        if drawing:
            print()
        print(f'  unpacking {archive.name}', flush=True)
        with tarfile.open(archive) as parameters:
            parameters.extractall(staging, filter='data')
        archive.unlink()
    except (OSError, urllib.error.URLError, tarfile.TarError) as failure:
        shutil.rmtree(staging, ignore_errors=True)
        raise ValueError(f'AlphaFold parameters could not be downloaded from {ALPHAFOLD_PARAMETER_URL}: {failure}\nrun "bindcraft fetch-weights" where the network reaches it, or set BINDCRAFT_AF2_PARAMS to a directory holding params_<model>.npz')
    if destination.is_dir():
        shutil.rmtree(staging, ignore_errors=True)
    else:
        staging.rename(destination)
    return str(destination)

def _read_alphafold_npz_raw(parameters: str, model_name: str) -> dict | None:
    import numpy as np

    path = alphafold_parameter_file(parameters, model_name)
    if path is None:
        return None
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}

def load_alphafold_model_parameters(
    models: Iterable[str],
    data_dir: str | None,
    *,
    fuse: bool = True,
    max_workers: int = DEFAULT_WEIGHT_LOAD_WORKERS,
    loader: Callable[..., object] | None = None,
) -> dict[str, object]:
    """Load AlphaFold Haiku parameters for `models` using bounded parallel `.npz` I/O.

    Preserves deterministic input dict order and raises the earliest failing model's error.
    When using the default AlphaFold loader, disk read + zlib decompression runs across
    up to `min(max_workers, len(unique_models))` threads while Haiku/JAX tree assembly
    runs sequentially on the calling thread to avoid concurrent device queue contention.
    """
    model_names = tuple(models)
    if not model_names:
        return {}
    if not data_dir:
        raise ValueError(f'no AlphaFold parameters for {model_names[0]!r} in data_dir {data_dir!r}; run "bindcraft fetch-weights" to download them')

    from bindcraft.af.alphafold.model import data as af_data, utils as af_utils

    raw_loader = af_data.get_model_haiku_params if loader is None else loader
    use_raw_npz = (
        getattr(raw_loader, '__module__', None) == 'bindcraft.af.alphafold.model.data'
        and getattr(raw_loader, '__qualname__', None) == 'get_model_haiku_params'
    )

    def _missing(model_name: str) -> ValueError:
        return ValueError(f'no AlphaFold parameters for {model_name!r} in data_dir {data_dir!r}; run "bindcraft fetch-weights" to download them')

    def _load_raw(model_name: str):
        raw = _read_alphafold_npz_raw(data_dir, model_name)
        if raw is None:
            raise _missing(model_name)
        return raw

    def _load_via_callable(model_name: str):
        params = raw_loader(model_name=model_name, data_dir=data_dir, fuse=fuse)
        if params is None:
            raise _missing(model_name)
        return params

    unique_names = tuple(dict.fromkeys(model_names))
    worker_count = min(max(1, int(max_workers)), len(unique_names))
    loaded_by_name: dict[str, object] = {}

    if worker_count <= 1:
        for name in unique_names:
            if use_raw_npz:
                raw = _load_raw(name)
                loaded_by_name[name] = af_utils.flat_params_to_haiku(raw, fuse=fuse)
                del raw
            else:
                loaded_by_name[name] = _load_via_callable(name)
    else:
        errors: dict[str, Exception] = {}
        worker_fn = _load_raw if use_raw_npz else _load_via_callable
        window = min(worker_count, RAW_NPZ_ROLLING_WINDOW) if use_raw_npz else worker_count
        pending_iter = iter(unique_names)
        with ThreadPoolExecutor(max_workers=window) as executor:
            in_flight = {}
            for _ in range(window):
                next_name = next(pending_iter, None)
                if next_name is None:
                    break
                in_flight[executor.submit(worker_fn, next_name)] = next_name
            while in_flight:
                done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                while done:
                    future = done.pop()
                    name = in_flight.pop(future)
                    try:
                        result = future.result()
                        if use_raw_npz:
                            loaded_by_name[name] = af_utils.flat_params_to_haiku(result, fuse=fuse)
                            del result
                        else:
                            loaded_by_name[name] = result
                    except Exception as exc:
                        errors[name] = exc
                    del future
                    next_name = next(pending_iter, None)
                    if next_name is not None:
                        in_flight[executor.submit(worker_fn, next_name)] = next_name
        for name in unique_names:
            if name in errors:
                raise errors[name]

    return {name: loaded_by_name[name] for name in model_names}

def model_weights(download: bool=True) -> tuple[str, str]:
    os.environ['BINDCRAFT_MPNN_WEIGHTS'] = redesign_weights = proteinmpnn_weights()
    parameters = alphafold_parameters(download)
    if parameters:
        os.environ['BINDCRAFT_AF2_PARAMS'] = parameters
    return parameters, redesign_weights
