# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
# Governed by the Ariax Bio Source-Available License 1.2 (see LICENSE).

"""JAX-free structure parsing, template preparation, target-only MSA caching, and cf-af3 input specs."""
from __future__ import annotations

import csv
import fcntl
import functools
import glob
import hashlib
import io
import json
import os
import platform
import random
import re
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bindcraft._scaffold_edits import ResidueFlags, scaffold_edit_spans

MOL1_INPUT_SCHEMA_VERSION = "mol1_v2"
DEFAULT_COLABFOLD_MSA_SERVER = "https://api.colabfold.com"
MIN_MSA_TARGET_LENGTH = 15
DEFAULT_MSA_TIMEOUT_SECONDS = 600.0
DEFAULT_MSA_INLINE_TIMEOUT_SECONDS = 180.0
DEFAULT_MSA_REQUEST_TIMEOUT_SECONDS = 15.0
DEFAULT_MSA_POLL_INTERVAL_SECONDS = 5.0
DEFAULT_MSA_FAILURE_COOLDOWN_SECONDS = 300.0
_MSA_USER_AGENT = "Mozilla/5.0 (compatible; localfold)"

FASTA_SUFFIXES = (".fasta", ".fa", ".faa")
STRUCTURE_SUFFIXES = (".cif", ".pdb", ".mmcif", ".ent")
CHAIN_LETTERS = tuple([chr(ord("A") + i) for i in range(26)] + [chr(ord("a") + i) for i in range(26)])

# Canonical 20 + common modified/protonated PDB/Amber/CHARMM/OpenMM protein residue aliases.
THREE_TO_ONE: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",
    "HID": "H", "HIE": "H", "HIP": "H", "HSD": "H", "HSE": "H", "HSP": "H",
    "CYX": "C", "CYM": "C", "CSS": "C",
    "ASH": "D", "GLH": "E", "LYN": "K",
    "SEP": "S", "TPO": "T", "PTR": "Y",
}
BACKBONE_ATOMS = frozenset(("N", "CA", "C"))
BACKBONE_FIT_ATOMS = ("N", "CA", "C", "O")
_BACKBONE_FIT_INDEX = {name: idx for idx, name in enumerate(BACKBONE_FIT_ATOMS)}
_EPITOPE_SUFFIX_RE = re.compile(r"^(?P<base>.+)_epitope_(?P<idx>\d+)$")

_REPO_ROOT = Path(__file__).resolve().parent.parent
_FAILED_MSA_LOCK = threading.Lock()
_FAILED_MSA_COOLDOWN: dict[tuple[str, str], float] = {}


@dataclass(frozen=True)
class ChainStructure:
    chain_id: str
    sequence: str
    res_ids: tuple[int, ...]
    ca_coords: np.ndarray      # shape (L, 3), float64, read-only
    ca_mask: np.ndarray        # shape (L,), bool, read-only
    bb_coords: np.ndarray      # shape (L, 4, 3), float64, read-only (N, CA, C, O)
    bb_mask: np.ndarray        # shape (L, 4), bool, read-only
    heavy_coords: np.ndarray   # shape (M, 3), float64, read-only (non-H finite atoms)
    heavy_res_idx: np.ndarray  # shape (M,), int32, read-only (0-based residue index)


@dataclass(frozen=True)
class Mol1JobSpec:
    design: str
    state_name: str
    is_detarget: bool
    reference_cif: str
    target_sequences: tuple[str, ...]
    binder_sequences: tuple[str, ...]
    target_chain_indices: tuple[int, ...]
    binder_chain_indices: tuple[int, ...]
    cyclize_peptide: bool
    template_arg: str
    target_template_source: str
    binder_template_source: str
    job_digest: str
    a3m_paths: tuple[str, ...] = ()
    target_a3m_paths: tuple[str, ...] = ()
    msa_active: bool = False
    binder_copies: int = 1
    warnings: tuple[str, ...] = ()

    @property
    def all_sequences(self) -> tuple[str, ...]:
        return self.target_sequences + self.binder_sequences


def clear_msa_failure_cache() -> None:
    with _FAILED_MSA_LOCK:
        _FAILED_MSA_COOLDOWN.clear()


def _partial_path(path: str) -> str:
    return f"{path}.{platform.node()}.{os.getpid()}.{threading.get_ident()}.partial"


def is_fasta_path(path: str | None) -> bool:
    return bool(path) and Path(str(path)).suffix.lower() in FASTA_SUFFIXES


def _is_mmcif_file(path: str, text: str) -> bool:
    low = path.lower()
    if low.endswith((".cif", ".mmcif")):
        return True
    if low.endswith((".pdb", ".ent")):
        return False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(("data_", "loop_", "_")):
            return True
        if stripped.startswith(("ATOM", "HETATM")):
            return False
    return False


def _biotite_io():
    import biotite.structure.io.pdb as _pdb
    import biotite.structure.io.pdbx as _pdbx
    return _pdb, _pdbx


def _file_cache_key(path: str) -> tuple[str, int, int]:
    abs_path = os.path.abspath(path)
    st = os.stat(abs_path)
    return abs_path, st.st_mtime_ns, st.st_size


def _read_atom_array(path: str):
    _pdb, _pdbx = _biotite_io()
    text = Path(path).read_text()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r".*not found within 'atom_site' category.*", category=UserWarning)
        warnings.filterwarnings("ignore", message=r"\d+ elements were guessed from atom name", category=UserWarning)
        if _is_mmcif_file(path, text):
            block = _pdbx.CIFFile.read(io.StringIO(text)).block
            return _pdbx.get_structure(block, model=1, use_author_fields=True)
        return _pdb.PDBFile.read(io.StringIO(text)).get_structure(model=1)


@functools.lru_cache(maxsize=128)
def _read_bindcraft_cif_stamp_cached(abs_path: str, _mtime_ns: int, _size: int) -> tuple[tuple[str, str], ...]:
    text = Path(abs_path).read_text()
    if not _is_mmcif_file(abs_path, text):
        return ()
    _, _pdbx = _biotite_io()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        block = _pdbx.CIFFile.read(io.StringIO(text)).block
    category = block.get("bindcraft")
    if category is None:
        return ()
    return tuple((name, str(column.as_item())) for name, column in category.items())


def read_bindcraft_cif_stamp(path: str) -> dict[str, str]:
    """Read the `_bindcraft` metadata category from a BindCraft2/TurboCraft2 mmCIF file."""
    if not path or not os.path.isfile(path):
        return {}
    try:
        key = _file_cache_key(path)
        return dict(_read_bindcraft_cif_stamp_cached(*key))
    except (OSError, ValueError):
        return {}


def _is_hydrogen_atom(atom_name: str, element: str) -> bool:
    elem = element.strip().upper()
    if elem in (".", "?"):
        elem = ""
    if elem:
        return elem in ("H", "D", "T")
    name = atom_name.strip().upper()
    if not name:
        return False
    return name[0] in ("H", "D") or (len(name) >= 2 and name[0].isdigit() and name[1] in ("H", "D"))


@functools.lru_cache(maxsize=64)
def _read_structure_chains_cached(abs_path: str, _mtime_ns: int, _size: int) -> tuple[tuple[str, ChainStructure], ...]:
    atom_array = _read_atom_array(abs_path)
    all_coords = np.asarray(atom_array.coord, dtype=np.float64)
    has_element = hasattr(atom_array, "element") and atom_array.element is not None
    chain_order: list[str] = []
    per_chain_residues: dict[str, dict[tuple[int, str], dict]] = {}
    for idx in range(atom_array.array_length()):
        res_name = str(atom_array.res_name[idx]).strip()
        aa = THREE_TO_ONE.get(res_name)
        if aa is None:
            continue
        chain_id = str(atom_array.chain_id[idx]).strip()
        res_id = int(atom_array.res_id[idx])
        ins_code = str(atom_array.ins_code[idx]).strip()
        atom_name = str(atom_array.atom_name[idx]).strip()
        element = str(atom_array.element[idx]).strip() if has_element else ""
        if chain_id not in per_chain_residues:
            chain_order.append(chain_id)
            per_chain_residues[chain_id] = {}
        entry = per_chain_residues[chain_id].setdefault(
            (res_id, ins_code),
            {"aa": aa, "atoms": set(), "bb": [None, None, None, None], "heavy": {}},
        )
        entry["atoms"].add(atom_name)
        coord = all_coords[idx]
        is_finite = bool(np.all(np.isfinite(coord)))
        bb_idx = _BACKBONE_FIT_INDEX.get(atom_name)
        if bb_idx is not None and is_finite:
            entry["bb"][bb_idx] = coord
        if is_finite and not _is_hydrogen_atom(atom_name, element):
            entry["heavy"][atom_name] = coord

    items: list[tuple[str, ChainStructure]] = []
    for chain_id in chain_order:
        residues = [
            (res_id, info)
            for (res_id, _ins), info in sorted(per_chain_residues[chain_id].items(), key=lambda kv: kv[0])
            if info["atoms"].issuperset(BACKBONE_ATOMS)
        ]
        if not residues:
            continue
        seq = "".join(info["aa"] for _, info in residues)
        res_ids = tuple(int(r) for r, _ in residues)
        n_res = len(residues)
        bb_coords = np.zeros((n_res, 4, 3), dtype=np.float64)
        bb_mask = np.zeros((n_res, 4), dtype=bool)
        heavy_coord_list: list[np.ndarray] = []
        heavy_res_list: list[int] = []
        for pos, (_, info) in enumerate(residues):
            bb_list = info["bb"]
            for a_idx in range(4):
                if bb_list[a_idx] is not None:
                    bb_coords[pos, a_idx] = bb_list[a_idx]
                    bb_mask[pos, a_idx] = True
            for h_coord in info["heavy"].values():
                heavy_coord_list.append(h_coord)
                heavy_res_list.append(pos)
        ca_coords = bb_coords[:, 1].copy()
        ca_mask = bb_mask[:, 1].copy()
        if heavy_coord_list:
            heavy_coords = np.asarray(heavy_coord_list, dtype=np.float64)
            heavy_res_idx = np.asarray(heavy_res_list, dtype=np.int32)
        else:
            heavy_coords = np.zeros((0, 3), dtype=np.float64)
            heavy_res_idx = np.zeros((0,), dtype=np.int32)
        for arr in (ca_coords, ca_mask, bb_coords, bb_mask, heavy_coords, heavy_res_idx):
            arr.setflags(write=False)
        items.append(
            (
                chain_id,
                ChainStructure(
                    chain_id=chain_id,
                    sequence=seq,
                    res_ids=res_ids,
                    ca_coords=ca_coords,
                    ca_mask=ca_mask,
                    bb_coords=bb_coords,
                    bb_mask=bb_mask,
                    heavy_coords=heavy_coords,
                    heavy_res_idx=heavy_res_idx,
                ),
            )
        )
    return tuple(items)


def read_structure_chains(path: str) -> dict[str, ChainStructure]:
    """Read ordered polymer amino-acid chains, sequences, residue IDs, and C-alpha coordinates."""
    return dict(_read_structure_chains_cached(*_file_cache_key(path)))


def selected_chain_names(chains: str, available_chain_names: list[str]) -> list[str]:
    """Match bindcraft.protein.selected_chain_names semantics (supports 'A,B' or 'AB')."""
    selected: list[str] = []
    available = set(available_chain_names)
    for token in (chains or "").split(","):
        token = token.strip()
        if not token:
            continue
        if len(token) == 1 or token in available:
            selected.append(token)
        else:
            selected.extend(list(token))
    return selected


def resolve_design_chain_roles(
    structure_path: str,
    available_chains: list[str],
) -> tuple[list[str], list[str]]:
    """Return `(target_chains, binder_chains)` for a BindCraft2/TurboCraft2 complex structure."""
    stamp = read_bindcraft_cif_stamp(structure_path)
    binder_spec = stamp.get("binder_chains", "")
    target_spec = stamp.get("target_chains", "")
    binder_chains = selected_chain_names(binder_spec, available_chains) if binder_spec else []
    target_chains = selected_chain_names(target_spec, available_chains) if target_spec else []
    if not binder_chains:
        binder_chains = (
            [name for name in available_chains if name not in target_chains]
            if target_chains
            else (available_chains[1:] or list(available_chains))
        )
    if not target_chains:
        target_chains = [name for name in available_chains if name not in binder_chains]
    return target_chains, binder_chains


def parse_design_edit_positions(edit_string: str, chain_letter: str) -> set[int]:
    """Return scaffold residue IDs marked `ResidueFlags.DESIGN` in `mutate_positions`."""
    if not edit_string or not edit_string.strip():
        return set()
    designed: set[int] = set()
    for start, end, _lengths, flags in scaffold_edit_spans(edit_string, chain_letter):
        if flags & ResidueFlags.DESIGN:
            designed.update(range(start, end + 1))
    return designed


@functools.lru_cache(maxsize=64)
def _file_sha256_cached(abs_path: str, _mtime_ns: int, _size: int) -> str:
    h = hashlib.sha256()
    with open(abs_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def file_sha256(path: str) -> str:
    return _file_sha256_cached(*_file_cache_key(path))


def resolve_mol1_msa_server(explicit: str = "", settings: dict | None = None) -> str:
    """Resolve and validate the ColabFold/MMseqs2 MSA server base URL."""
    raw = (
        str(explicit or "").strip()
        or str((settings or {}).get("mol1_msa_server") or "").strip()
        or os.environ.get("COLABFOLD_MSA_SERVER", "").strip()
        or DEFAULT_COLABFOLD_MSA_SERVER
    ).rstrip("/")
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(
            f"mol1_msa_server must be an http(s) URL (e.g. {DEFAULT_COLABFOLD_MSA_SERVER}); got {raw!r}"
        )
    return raw


def _msa_cache_path(sequence: str, server_url: str, cache_dir: str) -> str:
    key = hashlib.sha256(f"{server_url.rstrip('/')}|{sequence}".encode()).hexdigest()[:16]
    return os.path.join(cache_dir, f"target_{key}.a3m")


def _write_text_atomic(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    partial = _partial_path(path)
    Path(partial).write_text(text)
    os.replace(partial, path)


def write_single_sequence_a3m(sequence: str, cache_dir: str) -> str:
    """Write and cache a minimal 1-sequence A3M file for chains that must not receive external MSAs."""
    os.makedirs(cache_dir, exist_ok=True)
    digest = hashlib.sha256(sequence.encode()).hexdigest()[:16]
    path = os.path.join(cache_dir, f"single_{digest}.a3m")
    if not (os.path.isfile(path) and os.path.getsize(path) > 0):
        _write_text_atomic(path, f">query\n{sequence}\n")
    return os.path.abspath(path)


def _extract_first_fasta_sequence(a3m_text: str) -> tuple[str, str]:
    """Return `(header_token, query_sequence)` for the first FASTA record in an A3M chunk."""
    lines = [ln.strip() for ln in a3m_text.splitlines() if ln.strip()]
    if not lines or not lines[0].startswith(">"):
        return "", ""
    header_tok = lines[0][1:].strip().split()[0] if lines[0][1:].strip() else ""
    seq_parts: list[str] = []
    for ln in lines[1:]:
        if ln.startswith(">"):
            break
        seq_parts.append(ln)
    return header_tok, "".join(seq_parts)


def _strip_first_fasta_record(a3m_text: str) -> str:
    """Remove the leading query `>header\\nSEQ` record from an environmental A3M chunk before concatenation."""
    lines = a3m_text.splitlines()
    idx = 0
    while idx < len(lines) and not lines[idx].strip():
        idx += 1
    if idx < len(lines) and lines[idx].startswith(">"):
        idx += 1
        while idx < len(lines) and not lines[idx].startswith(">"):
            idx += 1
    rest = "\n".join(lines[idx:]).strip()
    return (rest + "\n") if rest else ""


def _split_colabfold_a3m_records(raw_text: str, ordered_queries: list[tuple[str, str]]) -> dict[str, str]:
    """Split a null-delimited ColabFold A3M payload strictly by explicit query ID header."""
    known_ids = {qid for qid, _ in ordered_queries}
    by_qid: dict[str, str] = {}
    for chunk in (c.strip() for c in raw_text.split("\x00") if c.strip()):
        header_tok, _qseq = _extract_first_fasta_sequence(chunk)
        if header_tok in known_ids and header_tok not in by_qid:
            by_qid[header_tok] = chunk + "\n"
    return by_qid


def _parse_colabfold_tar_a3ms(tar_bytes: bytes, ordered_queries: list[tuple[str, str]]) -> dict[str, str]:
    """Extract and strictly validate per-query `uniref.a3m` + environmental A3Ms from a ColabFold tarball."""
    uniref_raw = ""
    env_raws: list[str] = []
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            bname = os.path.basename(member.name).lower()
            if not bname.endswith(".a3m"):
                continue
            fh = tf.extractfile(member)
            if fh is None:
                continue
            text = fh.read().decode("utf-8", errors="replace")
            if bname == "uniref.a3m":
                uniref_raw = text
            elif "bfd" in bname or "mgnify" in bname or bname == "env.a3m":
                env_raws.append(text)

    if not uniref_raw and not env_raws:
        raise RuntimeError("ColabFold MSA archive contained no .a3m files")

    uniref_map = _split_colabfold_a3m_records(uniref_raw, ordered_queries) if uniref_raw else {}
    env_maps = [_split_colabfold_a3m_records(raw, ordered_queries) for raw in env_raws]

    combined: dict[str, str] = {}
    for qid, seq in ordered_queries:
        primary = uniref_map.get(qid, "").replace("\x00", "").strip()
        if not primary:
            raise RuntimeError(f"ColabFold MSA archive missing uniref.a3m record for query {qid}")
        header_tok, returned_seq = _extract_first_fasta_sequence(primary)
        if header_tok != qid or returned_seq.upper() != seq.upper():
            raise RuntimeError(
                f"ColabFold MSA archive query mismatch for {qid}: "
                f"expected length {len(seq)}, got header={header_tok!r} len={len(returned_seq)}"
            )

        extra_parts: list[str] = []
        for emap in env_maps:
            echunk = emap.get(qid, "").replace("\x00", "").strip()
            if not echunk:
                continue
            ehdr, eseq = _extract_first_fasta_sequence(echunk)
            if ehdr != qid or eseq.upper() != seq.upper():
                raise RuntimeError(f"ColabFold environmental MSA query mismatch for {qid}")
            stripped = _strip_first_fasta_record(echunk)
            if stripped:
                extra_parts.append(stripped)

        combined[seq] = primary + "\n" + "".join(extra_parts)
    return combined


def sanitize_url_for_display(url: str) -> str:
    """Strip embedded username/password (and query/fragment) from a URL before logging."""
    raw = (url or "").strip()
    if not raw:
        return DEFAULT_COLABFOLD_MSA_SERVER
    try:
        parsed = urllib.parse.urlsplit(raw)
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        netloc = f"{host}:{parsed.port}" if parsed.port else host
        if not netloc:
            return raw.rstrip("/")
        return urllib.parse.urlunsplit((parsed.scheme, netloc, parsed.path, "", "")).rstrip("/")
    except Exception:
        return raw.rstrip("/")


def _http_request_bytes(
    url: str,
    *,
    data: bytes | None = None,
    timeout: float = DEFAULT_MSA_REQUEST_TIMEOUT_SECONDS,
) -> bytes:
    headers = {"User-Agent": _MSA_USER_AGENT}
    if data is not None:
        headers["Content-Type"] = "application/x-www-form-urlencoded"
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if host in ("127.0.0.1", "localhost", "::1")
        else None
    )
    deadline = time.monotonic() + max(1.0, float(timeout))
    last_exc: Exception | None = None
    for attempt in range(3):
        remaining = deadline - time.monotonic()
        if attempt > 0 and remaining <= 0:
            break
        req = urllib.request.Request(url, data=data, headers=headers)
        req_timeout = max(1.0, remaining)
        try:
            ctx = (
                opener.open(req, timeout=req_timeout)
                if opener is not None
                else urllib.request.urlopen(req, timeout=req_timeout)
            )
            with ctx as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code not in (429, 500, 502, 503, 504):
                raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_exc = exc
        backoff = min(0.5 * (2 ** attempt), max(0.0, deadline - time.monotonic()))
        if attempt < 2 and backoff > 0:
            time.sleep(backoff)
    assert last_exc is not None
    raise last_exc


def fetch_colabfold_target_msas(
    sequences: list[str] | tuple[str, ...],
    cache_dir: str,
    *,
    server_url: str = DEFAULT_COLABFOLD_MSA_SERVER,
    timeout_seconds: float = DEFAULT_MSA_TIMEOUT_SECONDS,
    request_timeout_seconds: float = DEFAULT_MSA_REQUEST_TIMEOUT_SECONDS,
    poll_interval: float = DEFAULT_MSA_POLL_INTERVAL_SECONDS,
    failure_cooldown_seconds: float = DEFAULT_MSA_FAILURE_COOLDOWN_SECONDS,
    quiet: bool = False,
) -> tuple[dict[str, str], tuple[str, ...]]:
    """Fetch and cache target-only MSAs in ONE ColabFold MMseqs2 API ticket per missing target set.

    Only unique target chains with `len(seq) >= MIN_MSA_TARGET_LENGTH` (15 aa) are submitted;
    short peptides and binder sequences are NEVER sent to the external server.
    On network/API failure, returns any already-cached paths plus a warning tuple (fail-open
    to zero-MSA + structural template without caching corrupt files) and memoizes the failure
    briefly so outages do not repeatedly stall every subsequent design.
    """
    resolved_server = resolve_mol1_msa_server(server_url)
    display_server = sanitize_url_for_display(resolved_server)
    eligible = list(
        dict.fromkeys(
            seq.strip().upper()
            for seq in sequences
            if seq and len(seq.strip()) >= MIN_MSA_TARGET_LENGTH
        )
    )
    if not eligible:
        return {}, ()

    os.makedirs(cache_dir, exist_ok=True)
    cached: dict[str, str] = {}
    uncached: list[str] = []
    for seq in eligible:
        cpath = _msa_cache_path(seq, resolved_server, cache_dir)
        if os.path.isfile(cpath) and os.path.getsize(cpath) > 0:
            cached[seq] = os.path.abspath(cpath)
        else:
            uncached.append(seq)
    if not uncached:
        return cached, ()

    # Skip sequences that recently failed against this server to avoid N repeated outage stalls.
    now = time.monotonic()
    with _FAILED_MSA_LOCK:
        active_missing = [
            seq for seq in uncached
            if _FAILED_MSA_COOLDOWN.get((resolved_server, seq), 0.0) <= now
        ]
    if not active_missing:
        return cached, (
            f"target MSA fetch from {display_server} skipped during failure cooldown; using zero-MSA + structural template",
        )

    lock_path = os.path.join(cache_dir, ".msa_fetch.lock")
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    missing: list[str] = []
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        # Re-check cache after acquiring lock so parallel GPU workers share a single API call.
        for seq in active_missing:
            cpath = _msa_cache_path(seq, resolved_server, cache_dir)
            if os.path.isfile(cpath) and os.path.getsize(cpath) > 0:
                cached[seq] = os.path.abspath(cpath)
            else:
                missing.append(seq)
        if not missing:
            return cached, ()

        if not quiet:
            print(
                f"  mol1: fetching target MSA from {display_server} for {len(missing)} chain(s) (cached once per campaign)...",
                flush=True,
            )

        ordered_queries = [(str(101 + idx), seq) for idx, seq in enumerate(missing)]
        query_fasta = "".join(f">{qid}\n{seq}\n" for qid, seq in ordered_queries)
        payload = urllib.parse.urlencode({"q": query_fasta, "mode": "env"}).encode("utf-8")

        req_cap = max(1.0, float(request_timeout_seconds))
        deadline = time.monotonic() + max(1.0, float(timeout_seconds))
        ticket_raw = _http_request_bytes(
            f"{resolved_server}/ticket/msa",
            data=payload,
            timeout=min(req_cap, max(1.0, deadline - time.monotonic())),
        )
        ticket = json.loads(ticket_raw.decode("utf-8"))
        ticket_id = str(ticket.get("id") or "").strip()
        status = str(ticket.get("status") or "UNKNOWN").upper()
        if not ticket_id:
            raise RuntimeError(f"MSA server returned no ticket id (status={status!r})")

        while status in ("UNKNOWN", "PENDING", "RUNNING", "RATELIMIT", "MAINTENANCE"):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"MSA server ticket {ticket_id} timed out after {timeout_seconds:.0f}s (last status={status})"
                )
            base_wait = max(float(poll_interval), 10.0) if status in ("RATELIMIT", "MAINTENANCE") else float(poll_interval)
            jitter = random.uniform(0.0, min(1.0, base_wait * 0.25)) if base_wait > 0 else 0.0
            time.sleep(min(remaining, base_wait + jitter))
            poll_raw = _http_request_bytes(
                f"{resolved_server}/ticket/{urllib.parse.quote(ticket_id, safe='')}",
                timeout=min(req_cap, max(1.0, deadline - time.monotonic())),
            )
            poll = json.loads(poll_raw.decode("utf-8"))
            status = str(poll.get("status") or "UNKNOWN").upper()

        if status != "COMPLETE":
            raise RuntimeError(f"MSA server ticket {ticket_id} ended with status={status!r}")

        tar_bytes = _http_request_bytes(
            f"{resolved_server}/result/download/{urllib.parse.quote(ticket_id, safe='')}",
            timeout=min(max(60.0, req_cap), max(5.0, deadline - time.monotonic())),
        )
        parsed_a3ms = _parse_colabfold_tar_a3ms(tar_bytes, ordered_queries)
        for seq in missing:
            a3m_text = parsed_a3ms[seq]
            cpath = _msa_cache_path(seq, resolved_server, cache_dir)
            _write_text_atomic(cpath, a3m_text)
            cached[seq] = os.path.abspath(cpath)
        if not quiet:
            depths = [
                sum(1 for ln in Path(cached[s]).read_text().splitlines() if ln.startswith(">"))
                for s in missing
                if s in cached
            ]
            print(
                f"  mol1: cached target MSA ({', '.join(f'{d} seqs' for d in depths)}) in {cache_dir}",
                flush=True,
            )
        return cached, ()
    except Exception as exc:
        if failure_cooldown_seconds > 0:
            until = time.monotonic() + float(failure_cooldown_seconds)
            with _FAILED_MSA_LOCK:
                for seq in (missing or active_missing):
                    _FAILED_MSA_COOLDOWN[(resolved_server, seq)] = until
        msg = (
            f"target MSA fetch from {display_server} failed ({type(exc).__name__}: {exc}); "
            "falling back to zero-MSA + structural template"
        )
        if not quiet:
            print(f"  mol1: warning: {msg}", flush=True)
        return cached, (msg,)
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(lock_fd)


def build_framework_template_cif(
    scaffold_path: str,
    mutate_positions: str,
    output_dir: str,
) -> tuple[str, list[str]]:
    """Create and cache a framework-only scaffold mmCIF with `DESIGN` residues stripped.

    Conserved framework residues and `!`-held paratope anchors are preserved with their
    original chain IDs (e.g. `A`, or `H` and `L` for scFv/Fab) and author residue numbering.
    """
    scaffold_abs = os.path.abspath(scaffold_path)
    digest = hashlib.sha256(
        f"{MOL1_INPUT_SCHEMA_VERSION}|{file_sha256(scaffold_abs)}|{mutate_positions.strip()}".encode()
    ).hexdigest()[:12]
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"binder_framework_{digest}.cif")

    if os.path.isfile(out_path) and os.path.getsize(out_path) > 0:
        kept_chains = list(read_structure_chains(out_path).keys())
        if kept_chains:
            return out_path, kept_chains

    atom_array = _read_atom_array(scaffold_abs)
    chains_in_order = list(
        dict.fromkeys(
            str(atom_array.chain_id[i]).strip()
            for i in range(atom_array.array_length())
            if str(atom_array.res_name[i]).strip() in THREE_TO_ONE
        )
    )
    stripped_by_chain = {
        ch: parse_design_edit_positions(mutate_positions, ch)
        for ch in chains_in_order
    }
    keep_mask = np.zeros(atom_array.array_length(), dtype=bool)
    kept_chains_set: set[str] = set()
    for i in range(atom_array.array_length()):
        res_name = str(atom_array.res_name[i]).strip()
        if res_name not in THREE_TO_ONE:
            continue
        ch = str(atom_array.chain_id[i]).strip()
        res_id = int(atom_array.res_id[i])
        if res_id not in stripped_by_chain.get(ch, set()):
            keep_mask[i] = True
            kept_chains_set.add(ch)

    kept_chains = [ch for ch in chains_in_order if ch in kept_chains_set]
    if not kept_chains:
        raise ValueError(
            f"Stripping mutate_positions={mutate_positions!r} removed all residues from scaffold {scaffold_path}"
        )

    _, _pdbx = _biotite_io()
    filtered = atom_array[keep_mask]
    cif_file = _pdbx.CIFFile()
    _pdbx.set_structure(cif_file, filtered, data_block="framework")
    partial = _partial_path(out_path)
    cif_file.write(partial)
    os.replace(partial, out_path)
    return out_path, kept_chains


def resolve_existing_structure_path(path: str | None, project_folder: str = "") -> str | None:
    """Resolve an input target/scaffold path cleanly, including shipped repo fallbacks.

    Never falls back to an AF2-predicted design structure (to prevent coordinate leakage).
    """
    if not path:
        return None
    raw = str(path).strip()
    if not raw or "\n" in raw:
        return None
    candidates: list[Path] = [Path(raw)]
    if project_folder and not os.path.isabs(raw):
        candidates.append(Path(project_folder) / raw)
        candidates.append(Path(project_folder).parent / raw)
    basename = os.path.basename(raw)
    if basename:
        from bindcraft._engine import bundled_dir
        candidates.append(bundled_dir("settings") / "target" / "structures" / basename)
        candidates.append(bundled_dir("scaffolds") / basename)
        if project_folder:
            candidates.append(Path(project_folder) / basename)
    for cand in candidates:
        if cand.is_file():
            return str(cand.resolve())
    return None


def _read_metadata_settings_from_dir(root: Path) -> dict | None:
    from bindcraft.campaign_output import read_campaign_metadata_record
    record = read_campaign_metadata_record(str(root))
    if record and isinstance(record.get("settings"), dict):
        return dict(record["settings"])
    return None


def _coerce_sweep_cell(raw: str):
    text = raw.strip()
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


_SWEEP_STANDARD_COLS = frozenset(
    (
        "arm", "rank", "trajectories", "accepted_designs", "accepted_per_trajectory",
        "accepted_interface_ptm", "trajectory_interface_ptm", "paired_trajectories",
        "paired_change", "paired_error", "resolved",
    )
)


def load_campaign_settings(project_folder: str) -> dict:
    """Load campaign settings from `campaign_metadata*.json`, inheriting parent sweep-root metadata for sweep arms."""
    root = Path(project_folder).resolve()
    direct = _read_metadata_settings_from_dir(root)
    if direct is not None:
        return direct
    parent = root.parent
    if parent != root:
        parent_settings = _read_metadata_settings_from_dir(parent)
        if parent_settings is not None:
            merged = dict(parent_settings)
            sweep_csv = parent / "sweep.csv"
            if sweep_csv.is_file():
                try:
                    with open(sweep_csv, newline="") as fh:
                        for row in csv.DictReader(fh):
                            if str(row.get("arm") or "").strip() == root.name:
                                for col, val in row.items():
                                    if col and col not in _SWEEP_STANDARD_COLS and val not in (None, ""):
                                        merged[col] = _coerce_sweep_cell(str(val))
                                break
                except OSError:
                    pass
            return merged
    return {}


def is_sweep_arm_folder(project_folder: str) -> bool:
    """True when `project_folder` is a child arm of a parameter sweep whose root holds `campaign_metadata*.json`."""
    root = Path(project_folder).resolve()
    if _read_metadata_settings_from_dir(root) is not None:
        return False
    parent = root.parent
    if parent == root:
        return False
    parent_settings = _read_metadata_settings_from_dir(parent)
    return bool(parent_settings and parent_settings.get("parameter_sweep"))


def is_detarget_entry(target: dict) -> bool:
    if str(target.get("objective", "")).strip().lower() == "detarget":
        return True
    try:
        return float(target.get("weight", 1.0)) < 0.0
    except (TypeError, ValueError):
        return False


def campaign_target_entries(settings: dict) -> list[dict]:
    """Return normalized target descriptors in campaign order."""
    entries: list[dict] = []
    for raw in settings.get("targets") or ():
        if not isinstance(raw, dict):
            continue
        name = str(raw.get("name") or "").strip()
        if not name:
            continue
        detarget = is_detarget_entry(raw)
        try:
            weight = float(raw.get("weight", -1.0 if detarget else 1.0))
        except (TypeError, ValueError):
            weight = -1.0 if detarget else 1.0
        if detarget and weight > 0:
            weight = -weight
        entries.append(
            {
                "name": name,
                "target_path": raw.get("target_path") or "",
                "chains": str(raw.get("chains") or ""),
                "weight": weight,
                "objective": "detarget" if detarget else "target",
            }
        )
    return entries


def target_entry_for_state(
    state_name: str,
    by_name: dict[str, dict],
    target_entries: list[dict],
) -> dict | None:
    """Resolve a target entry for `state_name`, handling `{target}_epitope_<k>` multi-crop FASTA names."""
    if state_name in by_name:
        return by_name[state_name]
    m = _EPITOPE_SUFFIX_RE.match(state_name)
    if m and m.group("base") in by_name:
        return by_name[m.group("base")]
    if len(target_entries) == 1:
        return target_entries[0]
    return None


def find_design_state_cifs(
    stage_dir: str,
    design: str,
    target_names: list[str],
    table: str = "accepted",
) -> dict[str, str]:
    """Locate the written BindCraft2 complex `.cif` for each target state of `design`.

    Prefers the authoritative `_bindcraft.state` stamp written on complex CIFs (eliminating
    ambiguity on multi-crop `idr_crop_count > 1` targets and prefix-overlapping target names),
    with safe escaped exact/crop-range filename fallbacks for legacy unstamped structures.
    """
    search_dirs = (
        [stage_dir]
        if table == "accepted"
        else [os.path.join(stage_dir, "Complexes"), stage_dir]
    )
    esc_design = glob.escape(design)
    candidates: list[str] = []
    seen_paths: set[str] = set()
    for folder in search_dirs:
        if not os.path.isdir(folder):
            continue
        esc_folder = glob.escape(folder)
        for pattern in (f"{esc_design}.cif", f"{esc_design}_*.cif"):
            for path in sorted(glob.glob(os.path.join(esc_folder, pattern))):
                if path.endswith("_monomer.cif") or path in seen_paths or not os.path.isfile(path):
                    continue
                seen_paths.add(path)
                candidates.append(path)

    if not candidates:
        return {}
    if not target_names:
        direct = next((p for p in candidates if os.path.basename(p) == f"{design}.cif"), None)
        return {"": direct} if direct else {}

    found: dict[str, str] = {}
    used_paths: set[str] = set()
    target_set = set(target_names)

    # Pass 1: authoritative `_bindcraft.state` metadata stamp.
    for path in candidates:
        stamp = read_bindcraft_cif_stamp(path)
        st = (stamp.get("state") or stamp.get("state_name") or "").strip()
        if st and st in target_set and st not in found:
            found[st] = path
            used_paths.add(path)

    if len(found) == len(target_names):
        return found

    # Pass 2: safe exact and crop-range filename fallbacks for legacy unstamped CIFs.
    remaining_candidates = [p for p in candidates if p not in used_paths]
    if len(target_names) == 1:
        tname = target_names[0]
        if tname not in found:
            ep_match = _EPITOPE_SUFFIX_RE.match(tname)
            base_name = ep_match.group("base") if ep_match else tname
            crop_re = re.compile(rf"^{re.escape(design)}_{re.escape(base_name)}_\d+-\d+\.cif$")
            for matcher in (
                lambda b: b == f"{design}.cif",
                lambda b: b == f"{design}_{tname}.cif",
                lambda b: bool(crop_re.match(b)),
            ):
                hit = next((p for p in remaining_candidates if matcher(os.path.basename(p))), None)
                if hit:
                    found[tname] = hit
                    break
        return found

    for tname in target_names:
        if tname in found:
            continue
        exact_name = f"{design}_{tname}.cif"
        crop_re = re.compile(rf"^{re.escape(design)}_{re.escape(tname)}_\d+-\d+\.cif$")
        hit = next(
            (p for p in remaining_candidates if p not in used_paths and os.path.basename(p) == exact_name),
            None,
        ) or next(
            (p for p in remaining_candidates if p not in used_paths and crop_re.match(os.path.basename(p))),
            None,
        )
        if hit:
            found[tname] = hit
            used_paths.add(hit)

    # Pass 3: legacy unstamped multi-crop FASTA (`{base}_epitope_<k>` -> `{design}_{base}_{start}-{end}.cif`).
    unmatched_epitopes: dict[str, list[tuple[int, str]]] = {}
    for tname in target_names:
        if tname in found:
            continue
        m = _EPITOPE_SUFFIX_RE.match(tname)
        if m:
            unmatched_epitopes.setdefault(m.group("base"), []).append((int(m.group("idx")), tname))
    for base, state_list in unmatched_epitopes.items():
        crop_re = re.compile(rf"^{re.escape(design)}_{re.escape(base)}_(\d+)-(\d+)\.cif$")
        crop_files = [
            p for p in remaining_candidates
            if p not in used_paths and crop_re.match(os.path.basename(p))
        ]
        if len(crop_files) == len(state_list):
            for (_idx, tname), path in zip(sorted(state_list), sorted(crop_files)):
                found[tname] = path
                used_paths.add(path)

    return found


def build_cyclic_job_json(spec: Mol1JobSpec, seed: int) -> dict:
    """Build a lean AlphaFold 3 job JSON payload with head-to-tail `bondedAtomPairs`.

    Leaves `templates: []` on every chain so `cf-af3 --job=... --template=...` applies the
    shared `+`-joined Slot 0 target template cleanly (preserving multi-chain target geometry
    and arbitrary PDB author numbering without inline mmCIF duplication).
    """
    sequences_block: list[dict] = []
    for idx, t_seq in enumerate(spec.target_sequences):
        unpaired_msa = ""
        if idx < len(spec.target_a3m_paths):
            a3m_path = spec.target_a3m_paths[idx]
            if a3m_path and os.path.isfile(a3m_path):
                unpaired_msa = Path(a3m_path).read_text()
        sequences_block.append(
            {
                "protein": {
                    "id": CHAIN_LETTERS[idx],
                    "sequence": t_seq,
                    "unpairedMsa": unpaired_msa,
                    "pairedMsa": "",
                    "templates": [],
                }
            }
        )

    bonded_pairs: list[list] = []
    for b_offset, b_seq in enumerate(spec.binder_sequences):
        b_id = CHAIN_LETTERS[len(spec.target_sequences) + b_offset]
        sequences_block.append(
            {
                "protein": {
                    "id": b_id,
                    "sequence": b_seq,
                    "unpairedMsa": "",
                    "pairedMsa": "",
                    "templates": [],
                }
            }
        )
        if len(b_seq) >= 2:
            bonded_pairs.append([[b_id, 1, "N"], [b_id, len(b_seq), "C"]])

    job_name = f"{spec.design}_{spec.state_name}" if spec.state_name else spec.design
    return {
        "name": job_name,
        "dialect": "alphafold3",
        "version": 2,
        "modelSeeds": [int(seed)],
        "sequences": sequences_block,
        "bondedAtomPairs": bonded_pairs,
    }


def compute_job_digest(
    *,
    target_sequences: tuple[str, ...],
    binder_sequences: tuple[str, ...],
    cyclize_peptide: bool,
    target_template_path: str | None,
    target_template_chains: list[str],
    binder_template_path: str | None,
    binder_template_chains: list[str],
    target_a3m_paths: tuple[str, ...] | list[str] = (),
    recycles: int,
    samples: int,
    steps: int,
    seed: int,
    no_fp8: bool,
) -> str:
    """Compute a deterministic SHA-256 cache digest over sequences, templates, MSAs, and Mol-1 settings."""
    basis = {
        "schema": MOL1_INPUT_SCHEMA_VERSION,
        "target_sequences": list(target_sequences),
        "binder_sequences": list(binder_sequences),
        "cyclize_peptide": bool(cyclize_peptide),
        "target_template_sha": file_sha256(target_template_path) if target_template_path and os.path.isfile(target_template_path) else "",
        "target_template_chains": list(target_template_chains),
        "binder_template_sha": file_sha256(binder_template_path) if binder_template_path and os.path.isfile(binder_template_path) else "",
        "binder_template_chains": list(binder_template_chains),
        "target_msa_shas": [
            file_sha256(p) if p and os.path.isfile(p) else ""
            for p in target_a3m_paths
        ],
        "recycles": int(recycles),
        "samples": int(samples),
        "steps": int(steps),
        "seed": int(seed),
        "no_fp8": bool(no_fp8),
    }
    return hashlib.sha256(json.dumps(basis, sort_keys=True).encode()).hexdigest()[:16]


def resolve_job_sequences(
    *,
    design: str,
    reference_cif: str,
    binder_sequence_fallback: str,
    target_entry: dict | None,
    project_folder: str = "",
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Extract ordered `(target_sequences, binder_sequences)` for one design+target state."""
    target_sequences: tuple[str, ...] = ()
    binder_sequences: tuple[str, ...] = ()
    if reference_cif and os.path.isfile(reference_cif):
        chains = read_structure_chains(reference_cif)
        available = list(chains.keys())
        t_names, b_names = resolve_design_chain_roles(reference_cif, available)
        target_sequences = tuple(chains[c].sequence for c in t_names if c in chains)
        binder_sequences = tuple(chains[c].sequence for c in b_names if c in chains)
    else:
        raw_b = (binder_sequence_fallback or "").strip()
        if not raw_b:
            raise ValueError(f"{design}: no reference structure and no Binder_Sequence to fold")
        binder_sequences = tuple(part.strip() for part in raw_b.split("/") if part.strip())
        raw_tpath = (target_entry or {}).get("target_path") or ""
        resolved_t = resolve_existing_structure_path(raw_tpath, project_folder)
        if resolved_t and not is_fasta_path(resolved_t):
            t_chains_map = read_structure_chains(resolved_t)
            t_avail = list(t_chains_map.keys())
            t_sel = selected_chain_names((target_entry or {}).get("chains", ""), t_avail) or t_avail
            target_sequences = tuple(t_chains_map[c].sequence for c in t_sel if c in t_chains_map)
        elif raw_tpath and is_fasta_path(raw_tpath):
            raise ValueError(
                f"{design}: FASTA/cropped target requires the persisted complex .cif to recover the validated target crop sequence"
            )
        elif target_entry is not None:
            raise ValueError(
                f"{design}: no reference .cif and target structure {raw_tpath!r} could not be resolved"
            )
    if not binder_sequences:
        raise ValueError(f"{design}: could not identify any binder chain sequence")
    return target_sequences, binder_sequences


def build_mol1_job_spec(
    *,
    design: str,
    state_name: str,
    is_detarget: bool,
    reference_cif: str,
    binder_sequence_fallback: str,
    target_entry: dict | None,
    settings: dict,
    templates_dir: str,
    project_folder: str = "",
    recycles: int = 19,
    samples: int = 5,
    steps: int = 200,
    seed: int = 101,
    no_target_template: bool = False,
    no_binder_template: bool = False,
    no_fp8: bool = False,
    target_msa_by_seq: dict[str, str] | None = None,
    msa_dir: str = "",
    precomputed_sequences: tuple[tuple[str, ...], tuple[str, ...]] | None = None,
) -> Mol1JobSpec:
    """Build a modality-aware, zero-leakage Mol-1 job specification for one design+target state."""
    notes: list[str] = []

    if precomputed_sequences is not None:
        target_sequences, binder_sequences = precomputed_sequences
    else:
        target_sequences, binder_sequences = resolve_job_sequences(
            design=design,
            reference_cif=reference_cif,
            binder_sequence_fallback=binder_sequence_fallback,
            target_entry=target_entry,
            project_folder=project_folder,
        )

    n_target = len(target_sequences)
    n_binder = len(binder_sequences)
    target_chain_indices = tuple(range(n_target))
    binder_chain_indices = tuple(range(n_target, n_target + n_binder))

    # 1. Target template (Slot 0) — strictly from original input structure, NEVER from AF2 prediction.
    target_template_path: str | None = None
    target_template_chains: list[str] = []
    if n_target > 0 and not no_target_template and target_entry is not None:
        raw_tpath = target_entry.get("target_path") or ""
        if not is_fasta_path(raw_tpath):
            resolved_t = resolve_existing_structure_path(raw_tpath, project_folder)
            if resolved_t is None:
                if raw_tpath:
                    notes.append(f"target structure not found at {raw_tpath!r}; folding target without template")
            else:
                t_chains_map = read_structure_chains(resolved_t)
                t_avail = list(t_chains_map.keys())
                t_sel = selected_chain_names(target_entry.get("chains", ""), t_avail) or t_avail
                t_sel = [c for c in t_sel if c in t_chains_map]
                if len(t_sel) == n_target:
                    target_template_path = resolved_t
                    target_template_chains = t_sel
                else:
                    notes.append(
                        f"target template chain count ({len(t_sel)}) != complex target chain count ({n_target}); folding target without template"
                    )

    # 2. Framework-only binder template (Slot 1) — ONLY for non-cyclic scaffolded modalities.
    cyclize = bool(settings.get("cyclize_peptide", False))
    binder_template_path: str | None = None
    binder_template_chains: list[str] = []
    raw_scaffold = settings.get("binder_scaffold") or ""
    if raw_scaffold and not no_binder_template and not cyclize:
        resolved_scaffold = resolve_existing_structure_path(raw_scaffold, project_folder)
        if resolved_scaffold is None:
            notes.append(f"binder_scaffold not found at {raw_scaffold!r}; folding binder single-sequence")
        else:
            mutate_positions = str(settings.get("mutate_positions") or "")
            fw_path, fw_chains = build_framework_template_cif(
                resolved_scaffold, mutate_positions, templates_dir
            )
            if len(fw_chains) == n_binder:
                binder_template_path = fw_path
                binder_template_chains = fw_chains
            else:
                notes.append(
                    f"scaffold chain count ({len(fw_chains)}) != binder chain count ({n_binder}); folding binder single-sequence"
                )

    # 3. Assemble target-only MSA paths (binder chains & short peptides strictly single-sequence).
    msa_map = target_msa_by_seq or {}
    target_fetched_a3ms: tuple[str, ...] = tuple(
        msa_map.get(seq.strip().upper(), "")
        for seq in target_sequences
    )
    msa_active = any(bool(p) and os.path.isfile(p) for p in target_fetched_a3ms)
    resolved_msa_dir = msa_dir or os.path.join(os.path.dirname(templates_dir.rstrip(os.sep)) or ".", "msas")
    a3m_paths: tuple[str, ...] = ()
    if msa_active and not cyclize:
        chain_a3ms: list[str] = []
        for t_seq, fetched_path in zip(target_sequences, target_fetched_a3ms):
            if fetched_path and os.path.isfile(fetched_path):
                chain_a3ms.append(os.path.abspath(fetched_path))
            else:
                chain_a3ms.append(write_single_sequence_a3m(t_seq, resolved_msa_dir))
        for b_seq in binder_sequences:
            chain_a3ms.append(write_single_sequence_a3m(b_seq, resolved_msa_dir))
        a3m_paths = tuple(chain_a3ms)

    # 4. Build shared CLI `--template` slots for BOTH linear and cyclic jobs.
    #    (`cf-af3 --job=... --template=...` applies Slot 0 when job JSON leaves `templates: []`.)
    slots: list[str] = []
    target_tpl_src = "none"
    binder_tpl_src = "none"
    if target_template_path and target_template_chains:
        slots.append(
            "+".join(
                f"{target_template_path}:{ch}@{idx}"
                for idx, ch in enumerate(target_template_chains)
            )
        )
        target_tpl_src = target_template_path
    if binder_template_path and binder_template_chains:
        slots.append(
            "+".join(
                f"{binder_template_path}:{ch}@{n_target + offset}"
                for offset, ch in enumerate(binder_template_chains)
            )
        )
        binder_tpl_src = binder_template_path
    template_arg = ",".join(slots)

    digest = compute_job_digest(
        target_sequences=target_sequences,
        binder_sequences=binder_sequences,
        cyclize_peptide=cyclize,
        target_template_path=target_template_path if target_tpl_src != "none" else None,
        target_template_chains=target_template_chains if target_tpl_src != "none" else [],
        binder_template_path=binder_template_path if binder_tpl_src != "none" else None,
        binder_template_chains=binder_template_chains if binder_tpl_src != "none" else [],
        target_a3m_paths=target_fetched_a3ms if msa_active else (),
        recycles=recycles,
        samples=samples,
        steps=steps,
        seed=seed,
        no_fp8=no_fp8,
    )

    raw_copies = settings.get("copies")
    try:
        binder_copies = max(1, int(raw_copies)) if raw_copies is not None else 1
    except (TypeError, ValueError):
        binder_copies = 1

    return Mol1JobSpec(
        design=design,
        state_name=state_name,
        is_detarget=is_detarget,
        reference_cif=reference_cif,
        target_sequences=target_sequences,
        binder_sequences=binder_sequences,
        target_chain_indices=target_chain_indices,
        binder_chain_indices=binder_chain_indices,
        cyclize_peptide=cyclize,
        template_arg=template_arg,
        target_template_source=target_tpl_src,
        binder_template_source=binder_tpl_src,
        job_digest=digest,
        a3m_paths=a3m_paths,
        target_a3m_paths=target_fetched_a3ms if msa_active else (),
        msa_active=msa_active,
        binder_copies=binder_copies,
        warnings=tuple(notes),
    )
