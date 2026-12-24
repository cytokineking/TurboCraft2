# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
"""Zero-PyTorch JIT builder for FoldJet MIT CUDA XLA FFI extensions."""
from __future__ import annotations

import concurrent.futures
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading

import jax
import jax.ffi

_DIR = Path(__file__).resolve().parent


def _find_nvcc() -> str | None:
    env_nvcc = os.environ.get("NVCC", "").strip()
    if env_nvcc and os.path.isfile(env_nvcc):
        return env_nvcc
    found = shutil.which("nvcc")
    if found:
        return found
    for cand in ("/usr/local/cuda/bin/nvcc", "/usr/local/cuda-13/bin/nvcc", "/usr/local/cuda-12/bin/nvcc"):
        if os.path.isfile(cand):
            return cand
    try:
        import nvidia  # type: ignore[import-not-found]
        for root in getattr(nvidia, "__path__", ()):
            for p in sorted(Path(root).glob("**/bin/nvcc")):
                if p.is_file():
                    return str(p)
    except Exception:
        pass
    return None


def _cuda_include_dirs() -> list[str]:
    dirs: list[str] = []
    for cand in ("/usr/local/cuda/include", "/usr/local/cuda-13/include", "/usr/local/cuda-12/include"):
        if os.path.isdir(cand) and cand not in dirs:
            dirs.append(cand)
    try:
        import nvidia  # type: ignore[import-not-found]
        for root in getattr(nvidia, "__path__", ()):
            for p in sorted(Path(root).glob("**/include")):
                if p.is_dir() and str(p) not in dirs:
                    dirs.append(str(p))
    except Exception:
        pass
    return dirs


def _cuda_lib_link_args(*, with_lt: bool = False) -> list[str]:
    """Find libcublas / libcublasLt / libcudart link dirs and flags without requiring unversioned .so symlinks."""
    lib_dirs: list[str] = []
    cublas_soname: str | None = None
    cublaslt_soname: str | None = None
    for cand in ("/usr/local/cuda/lib64", "/usr/local/cuda-13/lib64", "/usr/local/cuda-12/lib64"):
        if os.path.isdir(cand):
            lib_dirs.append(cand)
            if (Path(cand) / "libcublas.so").is_file() and cublas_soname is None:
                cublas_soname = "libcublas.so"
            if (Path(cand) / "libcublasLt.so").is_file() and cublaslt_soname is None:
                cublaslt_soname = "libcublasLt.so"
    try:
        import nvidia  # type: ignore[import-not-found]
        for root in getattr(nvidia, "__path__", ()):
            for p in sorted(Path(root).glob("**/lib")):
                if not p.is_dir():
                    continue
                sp = str(p)
                if sp not in lib_dirs:
                    lib_dirs.append(sp)
                for soname in ("libcublas.so", "libcublas.so.13", "libcublas.so.12"):
                    if (p / soname).is_file() and cublas_soname is None:
                        cublas_soname = soname
                for soname in ("libcublasLt.so", "libcublasLt.so.13", "libcublasLt.so.12"):
                    if (p / soname).is_file() and cublaslt_soname is None:
                        cublaslt_soname = soname
    except Exception:
        pass
    args: list[str] = []
    for d in lib_dirs:
        args.extend(["-L", d])
    if cublas_soname == "libcublas.so" or cublas_soname is None:
        args.append("-lcublas")
    else:
        args.append(f"-l:{cublas_soname}")
    if not with_lt:
        return args
    if cublaslt_soname == "libcublasLt.so" or cublaslt_soname is None:
        args.append("-lcublasLt")
    else:
        args.append(f"-l:{cublaslt_soname}")
    return args


def _source_digest(cu_paths: list[Path], vendor_dir: Path) -> str:
    h = hashlib.sha256()
    for cu_path in cu_paths:
        h.update(cu_path.name.encode("utf-8"))
        h.update(cu_path.read_bytes())
    for pat in ("*.cuh", "*.inc"):
        for p in sorted(_DIR.glob(pat)):
            h.update(p.name.encode("utf-8"))
            h.update(p.read_bytes())
        for p in sorted(vendor_dir.rglob(pat)):
            h.update(str(p.relative_to(vendor_dir)).encode("utf-8"))
            h.update(p.read_bytes())
    # Hash compiler isolation flags into the cache key so pre-fix .so files are never reused.
    h.update(b"abi:no-gnu-unique-v1")
    return h.hexdigest()[:16]


def _arch_flags(cc: tuple[int, int]) -> tuple[str, list[str]]:
    if cc == (9, 0):
        return "sm90a", ["-gencode=arch=compute_90a,code=sm_90a", "-DTC2_SM90_NO_TORCH=1"]
    if cc[0] == 12:
        target = f"12{cc[1]}a"
        return f"sm{target}", [f"-gencode=arch=compute_{target},code=sm_{target}", "-DTC2_SM120=1", "-DMWE_SM120=1", "-DTRIATTN_SM120=1"]
    if cc in ((8, 6), (8, 9)):
        target = f"8{cc[1]}"
        return f"sm{target}", [f"-gencode=arch=compute_{target},code=sm_{target}", "-DMWE_SM120=1", "-DTRIATTN_SM120=1", "-DMWE_SM86=1"]
    if cc == (8, 0):
        return "sm80", ["-gencode=arch=compute_80,code=sm_80"]
    raise RuntimeError(f"Unsupported CUDA compute capability for FoldJet kernels: {cc}")


def _extension_sources(kind: str, cc: tuple[int, int]) -> tuple[list[Path], Path]:
    if cc == (9, 0):
        if kind == "trimul":
            return (
                [
                    _DIR / "foldjet_trimul_sm90_ffi.cu",
                    _DIR / "trimul_sm90_k1k3_tu.cu",
                    _DIR / "trimul_sm90_b1_tu.cu",
                    _DIR / "trimul_sm90_b7_tu.cu",
                ],
                _DIR / "vendor" / "trimul_sm90",
            )
        return (
            [
                _DIR / "foldjet_triattn_sm90_ffi.cu",
                _DIR / "triattn_sm90_core_tu.cu",
                _DIR / "triattn_sm90_mod_tu.cu",
                _DIR / "triattn_sm90_bwd_tu.cu",
            ],
            _DIR / "vendor" / "triattn_sm90",
        )
    return ([_DIR / f"foldjet_{kind}_ffi.cu"], _DIR / "vendor" / f"{kind}_sm80")


def _cache_dir() -> Path:
    base = Path(os.environ.get("XDG_CACHE_HOME", "").strip() or (Path.home() / ".cache"))
    d = base / "turbocraft2" / "foldjet_ffi"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _nvcc_jobs() -> int:
    raw = os.environ.get("BC2_CUDA_FOLDJET_NVCC_JOBS", "").strip()
    if raw:
        try:
            n = int(raw)
            if n >= 1:
                return n
        except ValueError:
            pass
    return 4


_nvcc_slots = threading.Condition()
_nvcc_active = 0


def _run_nvcc(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    """Share one process-wide budget across all compiles and links, including nested pools."""
    global _nvcc_active
    limit = _nvcc_jobs()
    with _nvcc_slots:
        _nvcc_slots.wait_for(lambda: _nvcc_active < limit)
        _nvcc_active += 1
    try:
        return subprocess.run(cmd, capture_output=True, text=True)
    finally:
        with _nvcc_slots:
            _nvcc_active -= 1
            _nvcc_slots.notify_all()


@contextmanager
def _destination_lock(so_path: Path):
    # A stable sidecar also serializes independent processes sharing a POSIX cache.
    # Keep its inode in place so waiters and new builds always lock the same file.
    import fcntl

    with so_path.with_suffix(".so.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _compile_tu(nvcc: str, common_flags: list[str], cu_path: Path, obj_dir: Path) -> tuple[Path, list[str], subprocess.CompletedProcess[str]]:
    obj_path = obj_dir / f"{cu_path.stem}.o"
    c_cmd = [nvcc, "-c", *common_flags, str(cu_path), "-o", str(obj_path)]
    proc = _run_nvcc(c_cmd)
    return obj_path, c_cmd, proc


def build_extension(kind: str, cc: tuple[int, int] | None = None, *, with_ffi: bool = True, force: bool = False) -> Path:
    """Compile and cache zero-PyTorch libtc2_foldjet_{trimul|triattn}.so."""
    if kind not in ("trimul", "triattn"):
        raise ValueError(f"Unknown FoldJet extension kind: {kind!r}")
    if cc is None:
        from bindcraft import _accel_cuda
        cc = _accel_cuda.cuda_compute_capability()
    arch_tag, arch_flags = _arch_flags(cc)
    cu_paths, vendor_dir = _extension_sources(kind, cc)
    digest = _source_digest(cu_paths, vendor_dir)
    ffi_tag = f"ffi_{jax.__version__}" if with_ffi else "cabi"
    so_path = _cache_dir() / f"libtc2_foldjet_{kind}_{arch_tag}_{ffi_tag}_{digest}.so"
    if so_path.is_file() and not force:
        return so_path

    with _destination_lock(so_path):
        if so_path.is_file() and not force:
            return so_path
        nvcc = _find_nvcc()
        if nvcc is None:
            raise RuntimeError("nvcc not found; cannot build FoldJet CUDA FFI extension.")
        return _build_library(
            kind, nvcc, cu_paths, vendor_dir, arch_flags, so_path, with_ffi=with_ffi, with_lt=cc[0] == 12
        )


def _build_library(
    kind: str, nvcc: str, cu_paths: list[Path], vendor_dir: Path, arch_flags: list[str], so_path: Path,
    *, with_ffi: bool, with_lt: bool,
) -> Path:
    common_flags = [
        "-O3",
        "-std=c++17",
        "--expt-relaxed-constexpr",
        # -fno-gnu-unique prevents glibc from merging template/inline static locals
        # (e.g. tc2_fj_runtime::set_smem, ScopedCublasHandle) across RTLD_LOCAL .so files.
        "-Xcompiler", "-fPIC,-fno-gnu-unique",
        *arch_flags,
        f"-I{_DIR}",
        f"-I{vendor_dir}",
    ]
    for inc in _cuda_include_dirs():
        common_flags.append(f"-I{inc}")
    if with_ffi:
        common_flags.append(f"-I{jax.ffi.include_dir()}")
    else:
        common_flags.append("-DTC2_NO_XLA_FFI=1")

    with tempfile.NamedTemporaryFile(dir=str(so_path.parent), suffix=".so", delete=False) as tf:
        tmp_so = Path(tf.name)
    try:
        if len(cu_paths) == 1:
            cmd = [nvcc, "-shared", *common_flags, str(cu_paths[0]), *_cuda_lib_link_args(with_lt=with_lt), "-o", str(tmp_so)]
            proc = _run_nvcc(cmd)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"nvcc failed building {kind} ({' '.join(cmd)}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )
        else:
            with tempfile.TemporaryDirectory(dir=str(so_path.parent)) as obj_dir:
                obj_root = Path(obj_dir)
                max_workers = min(len(cu_paths), _nvcc_jobs())
                if max_workers <= 1:
                    results = [_compile_tu(nvcc, common_flags, cu_path, obj_root) for cu_path in cu_paths]
                else:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
                        futures = [
                            pool.submit(_compile_tu, nvcc, common_flags, cu_path, obj_root)
                            for cu_path in cu_paths
                        ]
                        results = [fut.result() for fut in futures]
                errors: list[str] = []
                objs: list[str] = []
                for cu_path, (obj_path, c_cmd, proc) in zip(cu_paths, results):
                    if proc.returncode != 0:
                        errors.append(
                            f"nvcc failed compiling {cu_path.name} ({' '.join(c_cmd)}):\n"
                            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                        )
                    else:
                        objs.append(str(obj_path))
                if errors:
                    raise RuntimeError("\n\n".join(errors))
                l_cmd = [nvcc, "-shared", *arch_flags, *objs, *_cuda_lib_link_args(with_lt=with_lt), "-o", str(tmp_so)]
                proc = _run_nvcc(l_cmd)
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"nvcc failed linking {kind} ({' '.join(l_cmd)}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                    )
        os.replace(tmp_so, so_path)
    finally:
        if tmp_so.exists():
            try:
                tmp_so.unlink()
            except OSError:
                pass
    return so_path


def prebuild_extensions(
    kinds: tuple[str, ...] = ("trimul", "triattn"),
    cc: tuple[int, int] | None = None,
    *,
    with_ffi: bool = True,
    force: bool = False,
) -> dict[str, Path]:
    """Compile multiple FoldJet extensions in parallel (e.g. cold startup or image prebuild)."""
    uniq = tuple(dict.fromkeys(kinds))
    if not uniq:
        return {}
    workers = min(len(uniq), _nvcc_jobs())
    if workers <= 1:
        return {k: build_extension(k, cc=cc, with_ffi=with_ffi, force=force) for k in uniq}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {k: pool.submit(build_extension, k, cc=cc, with_ffi=with_ffi, force=force) for k in uniq}
        out: dict[str, Path] = {}
        errors: list[str] = []
        for k in uniq:
            try:
                out[k] = futs[k].result()
            except Exception as exc:
                errors.append(f"{k}: {exc}")
        if errors:
            raise RuntimeError("\n\n".join(errors))
        return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Prebuild FoldJet CUDA FFI extensions in parallel.")
    ap.add_argument("--kinds", nargs="+", default=["trimul", "triattn"], choices=["trimul", "triattn"])
    ap.add_argument("--cc", default="", help="Optional compute capability override, e.g. 9.0 or 12.0")
    ap.add_argument("--no-ffi", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cc_arg = tuple(int(x) for x in args.cc.split(".")) if args.cc else None
    built = prebuild_extensions(tuple(args.kinds), cc=cc_arg, with_ffi=not args.no_ffi, force=args.force)
    for k, p in built.items():
        print(f"{k}: {p}")
