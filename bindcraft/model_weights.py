# Portions Copyright (c) 2026 Martin Pacesa, University of Zurich, and the BindCraft2 contributors (see LICENSES/BindCraft2-SAL.txt).
# Modifications and additions Copyright (c) 2026 Ariax Bio, LLC (see LICENSE).
# SPDX-License-Identifier: LicenseRef-BindCraft2-SAL AND LicenseRef-AriaxBio-SAL-1.1
import errno
import http.client
import logging
import os
import re
import shutil
import sys
import tarfile
import time
import traceback
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

logger = logging.getLogger(__name__)

MPNN_WEIGHT_VARIANTS = {'neutral': 'weights_neutral', 'negative': 'weights_negative', 'positive': 'weights_positive'}
DEFAULT_MPNN_MODEL = 'v_48_020'
DEFAULT_MPNN_VARIANT = 'negative'
CAMPAIGN_MODELS = tuple(f'model_{index}_multimer_v3' for index in range(1, 6)) + ('model_1_ptm', 'model_2_ptm')
MPNN_CHECKPOINT_FLOOR, ALPHAFOLD_CHECKPOINT_FLOOR = 1 << 20, 100 << 20
DEFAULT_WEIGHT_LOAD_WORKERS = 4
RAW_NPZ_ROLLING_WINDOW = 2
ALPHAFOLD_PARAMETER_URL = 'https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar'
ALPHAFOLD_PARAMETER_GIGABYTES = 5.3
_ALPHAFOLD_DOWNLOAD_CHUNK_BYTES = 1 << 20
_ALPHAFOLD_DOWNLOAD_TIMEOUT_S = 60
_ALPHAFOLD_DOWNLOAD_MAX_ATTEMPTS = 16
_ALPHAFOLD_DOWNLOAD_MAX_STALLS = 6
_RETRYABLE_HTTP_STATUS = frozenset({408, 429, 500, 502, 503, 504})
_FATAL_LOCAL_ERRNOS = frozenset({errno.ENOSPC, errno.EACCES, errno.EPERM, errno.EROFS})
_CONTENT_RANGE_RE = re.compile(r'^bytes\s+(\d+)-(\d+)/(\d+|\*)$')
_CONTENT_RANGE_UNSAT_RE = re.compile(r'^bytes\s+\*/(\d+)$')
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

def _parse_positive_int(raw: str | None) -> int | None:
    if not raw:
        return None
    try:
        value = int(raw.strip())
    except ValueError:
        return None
    return value if value > 0 else None

def download_alphafold_parameters(destination: Path) -> str:
    print(f'bindcraft: downloading AlphaFold parameters ({ALPHAFOLD_PARAMETER_GIGABYTES:.1f} GB, once) to {destination}', flush=True)
    staging = Path(f'{destination}.incoming.{os.getpid()}')
    shutil.rmtree(staging, ignore_errors=True)
    try:
        staging.mkdir(parents=True)
        archive = staging / 'alphafold_params.tar'
        drawing = sys.stdout.isatty()
        printed_progress = False
        offset = 0
        expected_total: int | None = None
        expected_etag: str | None = None
        stalls = 0
        for attempt in range(1, _ALPHAFOLD_DOWNLOAD_MAX_ATTEMPTS + 1):
            bytes_this_attempt = 0
            retry_error: Exception | None = None
            headers: dict[str, str] = {}
            if offset > 0:
                headers['Range'] = f'bytes={offset}-'
                if expected_etag:
                    headers['If-Range'] = expected_etag
            request = urllib.request.Request(ALPHAFOLD_PARAMETER_URL, headers=headers)
            try:
                with urllib.request.urlopen(request, timeout=_ALPHAFOLD_DOWNLOAD_TIMEOUT_S) as response:
                    status = getattr(response, 'status', None)
                    if status is None and hasattr(response, 'getcode'):
                        status = response.getcode()
                    status = 200 if status is None else int(status)
                    resp_etag = response.headers.get('ETag') or None
                    if status == 206 and offset > 0:
                        content_range = (response.headers.get('Content-Range') or '').strip()
                        match = _CONTENT_RANGE_RE.match(content_range)
                        valid_partial = False
                        parsed_total: int | None = None
                        if match:
                            start = int(match.group(1))
                            end = int(match.group(2))
                            total_tok = match.group(3)
                            if total_tok != '*':
                                parsed_total = int(total_tok)
                            etag_ok = not (expected_etag and resp_etag and resp_etag != expected_etag)
                            total_ok = parsed_total is None or (end < parsed_total and (expected_total is None or parsed_total == expected_total))
                            valid_partial = (start == offset and end >= start and etag_ok and total_ok)
                        if not valid_partial:
                            archive.write_bytes(b'')
                            offset = 0
                            expected_total = None
                            expected_etag = None
                            retry_error = http.client.HTTPException(f'invalid 206 Content-Range {content_range!r}')
                        else:
                            if parsed_total is not None:
                                expected_total = parsed_total
                            if resp_etag:
                                expected_etag = resp_etag
                            mode = 'r+b'
                    elif status == 200:
                        offset = 0
                        expected_total = _parse_positive_int(response.headers.get('Content-Length'))
                        expected_etag = resp_etag
                        mode = 'wb'
                    else:
                        raise urllib.error.HTTPError(ALPHAFOLD_PARAMETER_URL, status, f'unexpected HTTP status {status}', response.headers, None)
                    if retry_error is None:
                        expected_gb = (expected_total / 1e9) if expected_total else ALPHAFOLD_PARAMETER_GIGABYTES
                        with open(archive, mode) as archive_file:
                            if mode == 'r+b':
                                archive_file.seek(offset)
                                archive_file.truncate(offset)
                            while chunk := response.read(_ALPHAFOLD_DOWNLOAD_CHUNK_BYTES):
                                archive_file.write(chunk)
                                bytes_this_attempt += len(chunk)
                                if drawing:
                                    printed_progress = True
                                    print(f'\r  {archive_file.tell() / 1e9:.1f} of {expected_gb:.1f} GB', end='', flush=True)
                        actual_size = archive.stat().st_size if archive.is_file() else 0
                        offset = actual_size
                        if actual_size == 0:
                            retry_error = http.client.IncompleteRead(b'', expected_total)
                        elif expected_total is not None and actual_size < expected_total:
                            retry_error = http.client.IncompleteRead(b'', expected_total - actual_size)
                        elif expected_total is not None and actual_size > expected_total:
                            archive.write_bytes(b'')
                            offset = 0
                            expected_total = None
                            expected_etag = None
                            retry_error = http.client.HTTPException(f'archive exceeded Content-Length ({actual_size} > {expected_total})')
                        else:
                            break
            except urllib.error.HTTPError as err:
                if err.code == 416 and offset > 0:
                    unsat_hdr = (err.headers.get('Content-Range') if err.headers else '') or ''
                    unsat_match = _CONTENT_RANGE_UNSAT_RE.match(unsat_hdr.strip())
                    unsat_total = int(unsat_match.group(1)) if unsat_match else expected_total
                    if unsat_total is not None and unsat_total > 0 and offset == unsat_total:
                        break
                    archive.write_bytes(b'')
                    offset = 0
                    expected_total = None
                    expected_etag = None
                    retry_error = err
                elif err.code in _RETRYABLE_HTTP_STATUS:
                    offset = archive.stat().st_size if archive.is_file() else 0
                    retry_error = err
                else:
                    raise
            except (http.client.HTTPException, TimeoutError, urllib.error.URLError, OSError) as err:
                if isinstance(err, OSError) and getattr(err, 'errno', None) in _FATAL_LOCAL_ERRNOS:
                    raise
                offset = archive.stat().st_size if archive.is_file() else 0
                retry_error = err

            if bytes_this_attempt > 0:
                stalls = 0
                delay = 1.0
            else:
                stalls += 1
                delay = min(30.0, float(2 ** (stalls - 1)))
            if stalls >= _ALPHAFOLD_DOWNLOAD_MAX_STALLS or attempt >= _ALPHAFOLD_DOWNLOAD_MAX_ATTEMPTS:
                assert retry_error is not None
                raise retry_error
            if drawing and printed_progress:
                print()
                printed_progress = False
            print(f'  download interrupted at {offset / 1e9:.2f} GB ({retry_error}); retrying in {delay:.0f}s (attempt {attempt + 1}/{_ALPHAFOLD_DOWNLOAD_MAX_ATTEMPTS})', flush=True)
            time.sleep(delay)
        if drawing and printed_progress:
            print()
        print(f'  unpacking {archive.name}', flush=True)
        with tarfile.open(archive) as parameters:
            parameters.extractall(staging, filter='data')
        archive.unlink()
    except (OSError, urllib.error.URLError, http.client.HTTPException, tarfile.TarError) as failure:
        shutil.rmtree(staging, ignore_errors=True)
        raise ValueError(f'AlphaFold parameters could not be downloaded from {ALPHAFOLD_PARAMETER_URL}: {failure}\nrun "bindcraft fetch-weights" where the network reaches it, or set BINDCRAFT_AF2_PARAMS to a directory holding params_<model>.npz')
    if holds_alphafold_parameters(destination):
        shutil.rmtree(staging, ignore_errors=True)
    else:
        try:
            staging.rename(destination)
        except OSError:
            if holds_alphafold_parameters(destination):
                shutil.rmtree(staging, ignore_errors=True)
            else:
                shutil.rmtree(staging, ignore_errors=True)
                raise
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
    bf16_residency: bool | None = None,
    max_workers: int = DEFAULT_WEIGHT_LOAD_WORKERS,
    loader: Callable[..., object] | None = None,
) -> dict[str, object]:
    """Load AlphaFold Haiku parameters for `models` using bounded rolling-window `.npz` I/O.

    Preserves deterministic input dict order and raises the earliest failing model's error.
    When using the default AlphaFold loader, disk read + zlib decompression runs across a
    rolling window of up to `min(max_workers, RAW_NPZ_ROLLING_WINDOW)` threads reading
    directly via `np.load(path)` (avoiding `io.BytesIO(f.read())` host RAM doubling) while
    Haiku/JAX tree assembly runs sequentially on the calling thread.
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
    use_cpu_prep = (
        use_raw_npz
        and getattr(af_utils.flat_params_to_haiku, '__module__', None) == 'bindcraft.af.alphafold.model.utils'
        and getattr(af_utils.flat_params_to_haiku, '__qualname__', None) == 'flat_params_to_haiku'
    )
    use_bf16 = bool(bf16_residency)
    import jax
    x64_enabled = bool(jax.config.jax_enable_x64)

    def _missing(model_name: str) -> ValueError:
        return ValueError(f'no AlphaFold parameters for {model_name!r} in data_dir {data_dir!r}; run "bindcraft fetch-weights" to download them')

    def _load_raw(model_name: str):
        raw = _read_alphafold_npz_raw(data_dir, model_name)
        if raw is None:
            raise _missing(model_name)
        return raw

    def _load_raw_and_prepare(model_name: str):
        raw = _load_raw(model_name)
        return af_utils.prepare_haiku_params_cpu(
            raw,
            fuse=fuse,
            bf16_residency=use_bf16,
            consume_input=True,
            x64_enabled=x64_enabled,
        )

    def _load_via_callable(model_name: str):
        if bf16_residency is None:
            params = raw_loader(model_name=model_name, data_dir=data_dir, fuse=fuse)
        else:
            params = raw_loader(
                model_name=model_name,
                data_dir=data_dir,
                fuse=fuse,
                bf16_residency=bf16_residency,
            )
        if params is None:
            raise _missing(model_name)
        return params

    def _raw_bf16_candidate_bytes(raw_dict: dict) -> int:
        total = 0
        for path, array in raw_dict.items():
            if '//' not in path:
                continue
            scope, name = path.split('//', 1)
            if af_utils.is_bf16_resident_param(scope, name) and getattr(array, 'ndim', 0) >= 2:
                dtype_str = str(getattr(array, 'dtype', ''))
                if dtype_str == 'float32':
                    total += int(array.nbytes) // 2
                elif dtype_str == 'float64' and not x64_enabled:
                    total += int(array.nbytes) // 4
        return total

    unique_names = tuple(dict.fromkeys(model_names))
    worker_count = min(max(1, int(max_workers)), len(unique_names))
    loaded_by_name: dict[str, object] = {}
    total_saved_bytes = 0

    def _assemble_raw(name: str, raw: dict) -> tuple[object, int]:
        saved = _raw_bf16_candidate_bytes(raw) if use_bf16 else 0
        params = af_utils.flat_params_to_haiku(
            raw,
            fuse=fuse,
            bf16_residency=use_bf16,
            model_name=name,
        )
        return params, saved

    def _clear_inner_traceback(exc: BaseException) -> None:
        tb = exc.__traceback__
        if tb is not None and tb.tb_next is not None:
            traceback.clear_frames(tb.tb_next)

    if worker_count <= 1:
        raw = None
        params = None
        try:
            for name in unique_names:
                if use_raw_npz:
                    raw = _load_raw(name)
                    params, saved = _assemble_raw(name, raw)
                    raw = None
                    loaded_by_name[name] = params
                    total_saved_bytes += saved
                    params = None
                else:
                    loaded_by_name[name] = _load_via_callable(name)
        except Exception as exc:
            raw = None
            params = None
            loaded_by_name.clear()
            _clear_inner_traceback(exc)
            raise
    else:
        index_by_name = {name: idx for idx, name in enumerate(unique_names)}
        earliest_failure: tuple[int, Exception] | None = None
        worker_fn = _load_raw_and_prepare if use_cpu_prep else (_load_raw if use_raw_npz else _load_via_callable)
        window = min(worker_count, RAW_NPZ_ROLLING_WINDOW) if use_raw_npz else worker_count
        pending_iter = iter(unique_names)
        result = None
        host_tree = None
        params = None
        with ThreadPoolExecutor(max_workers=window) as executor:
            in_flight = {}
            for _ in range(window):
                next_name = next(pending_iter, None)
                if next_name is None:
                    break
                in_flight[executor.submit(worker_fn, next_name)] = next_name
            while in_flight:
                done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                done_items = sorted(
                    ((index_by_name[in_flight.pop(future)], future) for future in done),
                    key=lambda item: item[0],
                )
                done.clear()
                while done_items:
                    idx, future = done_items.pop(0)
                    name = unique_names[idx]
                    if future.cancelled():
                        del future
                        continue
                    if earliest_failure is not None and idx >= earliest_failure[0]:
                        del future
                        continue
                    try:
                        result = future.result()
                        del future
                        if use_cpu_prep:
                            host_tree, saved = result
                            result = None
                            params = af_utils.haiku_params_to_device(host_tree, saved, model_name=name)
                            host_tree = None
                            if earliest_failure is None:
                                loaded_by_name[name] = params
                                total_saved_bytes += saved
                            params = None
                        elif use_raw_npz:
                            params, saved = _assemble_raw(name, result)
                            result = None
                            if earliest_failure is None:
                                loaded_by_name[name] = params
                                total_saved_bytes += saved
                            params = None
                        elif earliest_failure is None:
                            loaded_by_name[name] = result
                        result = None
                    except Exception as exc:
                        result = None
                        host_tree = None
                        params = None
                        future = None
                        del future
                        _clear_inner_traceback(exc)
                        loaded_by_name.clear()
                        if earliest_failure is None or idx < earliest_failure[0]:
                            earliest_failure = (idx, exc)
                        for queued in list(in_flight):
                            if queued.cancel():
                                in_flight.pop(queued, None)
                        queued = None
                while earliest_failure is None and len(in_flight) < window:
                    next_name = next(pending_iter, None)
                    if next_name is None:
                        break
                    in_flight[executor.submit(worker_fn, next_name)] = next_name
            in_flight.clear()
        done = None
        done_items = None
        queued = None
        future = None
        result = None
        host_tree = None
        params = None
        del pending_iter
        if earliest_failure is not None:
            loaded_by_name.clear()
            earliest_err = earliest_failure[1]
            earliest_failure = None
            raise earliest_err

    if use_raw_npz and use_bf16 and total_saved_bytes:
        logger.info(
            'bindcraft: BF16 weight residency saved %.2f MiB (%.4f GiB) across %d model(s) (%d bytes)',
            total_saved_bytes / (1024.0 ** 2),
            total_saved_bytes / (1024.0 ** 3),
            len(unique_names),
            total_saved_bytes,
        )

    return {name: loaded_by_name[name] for name in model_names}

def model_weights(download: bool=True) -> tuple[str, str]:
    os.environ['BINDCRAFT_MPNN_WEIGHTS'] = redesign_weights = proteinmpnn_weights()
    parameters = alphafold_parameters(download)
    if parameters:
        os.environ['BINDCRAFT_AF2_PARAMS'] = parameters
    return parameters, redesign_weights
