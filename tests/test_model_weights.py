# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
# Governed by the Ariax Bio Source-Available License 1.1 (see LICENSE).

"""Unit tests for resumable AlphaFold parameter downloads in bindcraft.model_weights."""
from __future__ import annotations

import errno
import http.client
import io
import tarfile
import urllib.error
from pathlib import Path

import pytest

from bindcraft import model_weights as mw


def _make_sample_tar_bytes() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        payload = b"dummy-alphafold-checkpoint-payload" * 32
        info = tarfile.TarInfo(name="params_model_1_ptm.npz")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


class _FakeHeaders(dict):
    def get(self, key, default=None):
        for k, v in self.items():
            if k.lower() == key.lower():
                return v
        return default


class _FakeResponse:
    def __init__(self, status: int, headers: dict[str, str], chunks: list[bytes], *, raise_after: Exception | None = None):
        self.status = status
        self.headers = _FakeHeaders(headers)
        self._chunks = list(chunks)
        self._raise_after = raise_after

    def read(self, _n: int = -1) -> bytes:
        if self._chunks:
            return self._chunks.pop(0)
        if self._raise_after is not None:
            exc = self._raise_after
            self._raise_after = None
            raise exc
        return b""

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def test_download_resumes_206_after_timeout_and_incomplete_read(monkeypatch, tmp_path):
    tar_bytes = _make_sample_tar_bytes()
    total = len(tar_bytes)
    p1 = total // 3
    p2 = (2 * total) // 3
    etag = '"abc123"'
    seen_headers: list[dict[str, str]] = []
    calls = 0

    def _fake_urlopen(req, timeout=60):
        nonlocal calls
        calls += 1
        seen_headers.append(dict(req.header_items()))
        if calls == 1:
            return _FakeResponse(
                200,
                {"Content-Length": str(total), "ETag": etag},
                [tar_bytes[:p1]],
                raise_after=TimeoutError("The read operation timed out"),
            )
        if calls == 2:
            assert req.get_header("Range") == f"bytes={p1}-"
            assert req.get_header("If-range") == etag
            return _FakeResponse(
                206,
                {"Content-Range": f"bytes {p1}-{total - 1}/{total}", "ETag": etag},
                [tar_bytes[p1:p2]],
                raise_after=http.client.IncompleteRead(b"", total - p2),
            )
        assert req.get_header("Range") == f"bytes={p2}-"
        assert req.get_header("If-range") == etag
        return _FakeResponse(
            206,
            {"Content-Range": f"bytes {p2}-{total - 1}/{total}", "ETag": etag},
            [tar_bytes[p2:]],
        )

    monkeypatch.setattr(mw.urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(mw.time, "sleep", lambda _s: None)
    dest = tmp_path / "alphafold"
    out = mw.download_alphafold_parameters(dest)
    assert out == str(dest)
    assert calls == 3
    assert mw.holds_alphafold_parameters(dest)
    assert (dest / "params_model_1_ptm.npz").read_bytes() == b"dummy-alphafold-checkpoint-payload" * 32
    assert not list(tmp_path.glob("alphafold.incoming.*"))


def test_download_restarts_cleanly_on_200_and_truncated_eof(monkeypatch, tmp_path):
    tar_bytes = _make_sample_tar_bytes()
    total = len(tar_bytes)
    cut = total // 2
    calls = 0

    def _fake_urlopen(req, timeout=60):
        nonlocal calls
        calls += 1
        if calls == 1:
            # Premature clean EOF without raising (size < Content-Length).
            return _FakeResponse(200, {"Content-Length": str(total), "ETag": '"v1"'}, [tar_bytes[:cut]])
        # Server ignores Range / ETag changed and responds 200 OK with full content.
        assert req.get_header("Range") == f"bytes={cut}-"
        return _FakeResponse(200, {"Content-Length": str(total), "ETag": '"v2"'}, [tar_bytes])

    monkeypatch.setattr(mw.urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(mw.time, "sleep", lambda _s: None)
    # Also verify pre-existing empty destination dir does not discard downloaded weights.
    dest = tmp_path / "alphafold"
    dest.mkdir()
    mw.download_alphafold_parameters(dest)
    assert calls == 2
    assert mw.holds_alphafold_parameters(dest)


def test_download_handles_416_complete_and_stale(monkeypatch, tmp_path):
    tar_bytes = _make_sample_tar_bytes()
    total = len(tar_bytes)

    # Case A: 416 with Content-Range bytes */total matching offset -> completes without restart.
    calls_a = 0

    def _urlopen_416_complete(req, timeout=60):
        nonlocal calls_a
        calls_a += 1
        if calls_a == 1:
            # Wrote all bytes, then connection raised right after final byte.
            return _FakeResponse(
                200,
                {"Content-Length": str(total), "ETag": '"e1"'},
                [tar_bytes],
                raise_after=TimeoutError("post-body reset"),
            )
        raise urllib.error.HTTPError(
            mw.ALPHAFOLD_PARAMETER_URL,
            416,
            "Range Not Satisfiable",
            _FakeHeaders({"Content-Range": f"bytes */{total}"}),
            None,
        )

    monkeypatch.setattr(mw.urllib.request, "urlopen", _urlopen_416_complete)
    monkeypatch.setattr(mw.time, "sleep", lambda _s: None)
    dest_a = tmp_path / "af_a"
    mw.download_alphafold_parameters(dest_a)
    assert calls_a == 2
    assert mw.holds_alphafold_parameters(dest_a)

    # Case B: 416 stale/mismatch -> truncates and restarts cleanly from 0.
    calls_b = 0

    def _urlopen_416_stale(req, timeout=60):
        nonlocal calls_b
        calls_b += 1
        if calls_b == 1:
            return _FakeResponse(200, {"Content-Length": str(total + 999)}, [tar_bytes[:128]], raise_after=TimeoutError("reset"))
        if calls_b == 2:
            raise urllib.error.HTTPError(
                mw.ALPHAFOLD_PARAMETER_URL,
                416,
                "Range Not Satisfiable",
                _FakeHeaders({"Content-Range": f"bytes */{total}"}),
                None,
            )
        assert req.get_header("Range") is None
        return _FakeResponse(200, {"Content-Length": str(total)}, [tar_bytes])

    monkeypatch.setattr(mw.urllib.request, "urlopen", _urlopen_416_stale)
    dest_b = tmp_path / "af_b"
    mw.download_alphafold_parameters(dest_b)
    assert calls_b == 3
    assert mw.holds_alphafold_parameters(dest_b)


def test_download_fails_fast_on_404_and_enospc_and_cleans_staging(monkeypatch, tmp_path):
    calls_404 = 0

    def _urlopen_404(req, timeout=60):
        nonlocal calls_404
        calls_404 += 1
        raise urllib.error.HTTPError(mw.ALPHAFOLD_PARAMETER_URL, 404, "Not Found", _FakeHeaders({}), None)

    monkeypatch.setattr(mw.urllib.request, "urlopen", _urlopen_404)
    monkeypatch.setattr(mw.time, "sleep", lambda _s: None)
    with pytest.raises(ValueError, match="404"):
        mw.download_alphafold_parameters(tmp_path / "af_404")
    assert calls_404 == 1
    assert not list(tmp_path.glob("af_404.incoming.*"))

    calls_enospc = 0

    def _urlopen_enospc(req, timeout=60):
        nonlocal calls_enospc
        calls_enospc += 1
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(mw.urllib.request, "urlopen", _urlopen_enospc)
    with pytest.raises(ValueError, match="No space left on device"):
        mw.download_alphafold_parameters(tmp_path / "af_enospc")
    assert calls_enospc == 1
    assert not list(tmp_path.glob("af_enospc.incoming.*"))
