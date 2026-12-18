# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
# Governed by the Ariax Bio Source-Available License 1.0 (see LICENSE).

"""Shared stdlib-only GPU visibility, nvidia-smi query, and private cache-dir helpers.

Intentionally imports no JAX so CLI startup, parent launchers, and standalone `mol1-rank`
can inspect GPU visibility and configure cache directories without initializing PJRT.
"""
from __future__ import annotations

import os
import stat
import subprocess
import tempfile
from collections.abc import Mapping

CUDA_DISABLED_TOKENS = frozenset(('-1', 'none', 'nodevfiles'))


def _is_valid_cuda_device_token(tok: str) -> bool:
    low = tok.lower()
    if low in CUDA_DISABLED_TOKENS:
        return False
    return tok.isdigit() or low.startswith(('gpu-', 'mig-'))


def visible_cuda_device_tokens(env: Mapping[str, str] | None = None) -> list[str] | None:
    """Parse `CUDA_VISIBLE_DEVICES`.

    Returns:
      - `None` when `CUDA_VISIBLE_DEVICES` is unset in `env`.
      - `[]` when explicitly set to empty or a CUDA-disabling/invalid leading token (`-1`, `-2`, `none`, `nodevfiles`).
      - Deduplicated list of device tokens before the first invalid/disabling token otherwise.
    """
    mapping = os.environ if env is None else env
    if 'CUDA_VISIBLE_DEVICES' not in mapping:
        return None
    raw = str(mapping['CUDA_VISIBLE_DEVICES']).strip()
    if not raw:
        return []
    tokens = [tok.strip() for tok in raw.split(',') if tok.strip()]
    if not tokens:
        return []
    # CUDA stops parsing CUDA_VISIBLE_DEVICES at the first disabling or invalid token (e.g. "0,-1,1" / "0,-2,1" -> ["0"]).
    usable: list[str] = []
    for tok in tokens:
        if not _is_valid_cuda_device_token(tok):
            break
        if tok not in usable:
            usable.append(tok)
    return usable


def cuda_visible_devices_disabled(env: Mapping[str, str] | None = None) -> bool:
    tokens = visible_cuda_device_tokens(env)
    return tokens is not None and len(tokens) == 0


def query_nvidia_smi_rows(
    fields: str,
    *,
    device: str = '',
    timeout: float = 5.0,
) -> list[list[str]]:
    """Run `nvidia-smi --query-gpu=<fields> --format=csv,noheader,nounits` safely."""
    cmd = ['nvidia-smi', f'--query-gpu={fields}', '--format=csv,noheader,nounits']
    if device:
        cmd.extend(['-i', str(device)])
    try:
        out = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    rows: list[list[str]] = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append([part.strip() for part in line.split(',')])
    return rows


def secure_writable_dir(path: str, *, require_private: bool = False) -> bool:
    """Verify `path` is a real writable directory (never a symlink; UID-owned + 0700 when `require_private`)."""
    try:
        uid = os.getuid() if hasattr(os, 'getuid') else None
        if os.path.lexists(path):
            st = os.lstat(path)
            if not stat.S_ISDIR(st.st_mode) or stat.S_ISLNK(st.st_mode):
                return False
            if require_private and uid is not None and st.st_uid != uid:
                return False
            if require_private and uid is not None and (st.st_mode & 0o077):
                os.chmod(path, 0o700)
        else:
            os.makedirs(path, mode=0o700 if require_private else 0o755, exist_ok=True)
            st = os.lstat(path)
            if not stat.S_ISDIR(st.st_mode) or stat.S_ISLNK(st.st_mode):
                return False
            if require_private and uid is not None and (st.st_mode & 0o077):
                os.chmod(path, 0o700)
        return os.access(path, os.W_OK)
    except OSError:
        return False


def private_tmp_cache_dir(prefix: str) -> str:
    """Return a user-private writable temp cache directory, falling back to `mkdtemp`."""
    tmp_root = os.environ.get('TMPDIR') or tempfile.gettempdir()
    uid = os.getuid() if hasattr(os, 'getuid') else None
    cand = os.path.join(tmp_root, f'{prefix}_{uid}' if uid is not None else prefix)
    if secure_writable_dir(cand, require_private=True):
        return cand
    return tempfile.mkdtemp(prefix=f'{prefix}_', dir=tmp_root)
