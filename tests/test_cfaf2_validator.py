# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""CPU unit tests for the persistent cf-af2 hybrid validator."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from bindcraft import MPNN_stage, _cfaf2_validator as cfv, _cuda_batched_val
from bindcraft.af2 import MONOMER_CHAIN_GAP, monomer_chain_break_indices
from bindcraft.protein import ATOM_INDEX, ResidueFlags, StructurePrediction
from tests.conftest import make_chain


def _read_idx_and_bin(in_dir: Path) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    raw = np.fromfile(in_dir / "model.bin", dtype=np.float32)
    raw_i = raw.view(np.int32)
    tensors: dict[str, np.ndarray] = {}
    meta: dict[str, int] = {}
    for line in (in_dir / "model.idx").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts:
            continue
        kind = parts[0]
        if kind == "m":
            meta[parts[1]] = int(parts[2])
        else:
            name, off, cnt = parts[1], int(parts[2]), int(parts[3])
            tensors[name] = (raw_i[off : off + cnt] if kind == "i" else raw[off : off + cnt]).copy()
    return tensors, meta


def test_cfaf2_monomer_chain_gap_49_matches_af2(tmp_path):
    binder = make_chain(64, (0.0, 0.0, 0.0), flags=int(ResidueFlags.DESIGN), aa_idx=0)
    target = make_chain(80, (10.0, 0.0, 0.0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), aa_idx=3)
    comp = {"binder": binder, "target_pdl1": target}

    in_dir = tmp_path / "monomer_in"
    length, slices, cnames, clens = cfv.write_cfaf2_input(in_dir, comp, is_multimer=False, recycles=3)
    assert length == 144
    assert cnames == ("binder", "target_pdl1")
    assert clens == (64, 80)
    assert slices == {"binder": slice(0, 64), "target_pdl1": slice(64, 144)}

    tensors, meta = _read_idx_and_bin(in_dir)
    assert meta["meta/passes"] == 4
    assert meta["meta/tokens"] == 144
    assert meta["meta/templates"] == 1

    raw_ri = jnp.concatenate([binder.residue_index, target.residue_index])
    expected_ri = np.asarray(monomer_chain_break_indices(clens, raw_ri))
    np.testing.assert_array_equal(tensors["residue_index"], expected_ri)
    assert int(tensors["residue_index"][64] - tensors["residue_index"][63]) == MONOMER_CHAIN_GAP + 1

    # Verify target-only template masking (binder template masked to 21 / zero)
    assert np.all(tensors["t/aatype"][:64] == 21)
    assert np.all(tensors["t/aatype"][64:] == 3)
    assert np.all(tensors["t/mask"].reshape(144, 37)[:64] == 0.0)
    assert np.any(tensors["t/mask"].reshape(144, 37)[64:] == 1.0)

    # All 4 recycle passes must be serialized
    for p in range(4):
        assert f"f{p}/msa_feat" in tensors
        assert f"f{p}/msa_mask" in tensors

    # Multimer mode preserves raw residue_index without MONOMER_CHAIN_GAP jump
    mm_dir = tmp_path / "mm_in"
    cfv.write_cfaf2_input(mm_dir, comp, is_multimer=True, recycles=2)
    mm_t, mm_meta = _read_idx_and_bin(mm_dir)
    assert mm_meta["meta/passes"] == 3
    np.testing.assert_array_equal(mm_t["residue_index"], np.asarray(raw_ri))


def test_cfaf2_routing_gates_and_multichain_template_safety(monkeypatch):
    monkeypatch.setenv("BC2_CUDA_CFAF2_VAL", "1")
    monkeypatch.delenv("BC2_CUDA_CFAF2_ALLOW_MULTICHAIN_TEMPLATE", raising=False)
    monkeypatch.delenv("BC2_CUDA_CFAF2_MIN_LEN", raising=False)

    binder_64 = make_chain(64, (0.0, 0.0, 0.0), flags=int(ResidueFlags.DESIGN), aa_idx=0)
    target_115 = make_chain(115, (8.0, 0.0, 0.0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), aa_idx=2)
    target_50 = make_chain(50, (8.0, 0.0, 0.0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), aa_idx=2)

    # Monomer always stays on JAX
    ok, reason = cfv.can_route_complex_to_cfaf2({"binder": binder_64}, "model_1_ptm", require_binary=False)
    assert not ok and reason == "monomer_stays_on_jax"

    # Complex N=114 <= 128 stays on JAX
    ok, reason = cfv.can_route_complex_to_cfaf2({"binder": binder_64, "target_p": target_50}, "model_1_ptm", require_binary=False)
    assert not ok and reason == "len_114_below_129"

    # Complex N=179 > 128 with single templated chain routes to cf-af2
    ok, reason = cfv.can_route_complex_to_cfaf2({"binder": binder_64, "target_p": target_115}, "model_1_ptm", require_binary=False)
    assert ok and reason == "ok"

    # Dropout falls back to JAX
    ok, reason = cfv.can_route_complex_to_cfaf2({"binder": binder_64, "target_p": target_115}, "model_1_ptm", dropout=True, require_binary=False)
    assert not ok and reason == "dropout_enabled"

    # Cyclic peptide falls back to JAX
    cyc_binder = binder_64.replace(flags=jnp.full((64,), int(ResidueFlags.DESIGN | ResidueFlags.CYCLIC), dtype=jnp.uint8))
    ok, reason = cfv.can_route_complex_to_cfaf2({"binder": cyc_binder, "target_p": target_115}, "model_1_ptm", require_binary=False)
    assert not ok and reason == "cyclic_residue"

    # Soft sequence falls back to JAX
    soft_binder = binder_64.replace(sequence=jnp.full((64, 20), 0.05, dtype=jnp.float32))
    ok, reason = cfv.can_route_complex_to_cfaf2({"binder": soft_binder, "target_p": target_115}, "model_1_ptm", require_binary=False)
    assert not ok and reason == "non_one_hot_sequence"

    # Two templated chains (e.g. VHH scaffold framework + target) blocked unless explicitly allowed
    vhh_binder = make_chain(120, (0.0, 0.0, 0.0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), aa_idx=1)
    ok, reason = cfv.can_route_complex_to_cfaf2({"binder": vhh_binder, "target_p": target_115}, "model_2_multimer_v3", require_binary=False)
    assert not ok and reason == "multichain_template_interchain_mask_unsupported"

    # Disabled when env var off
    monkeypatch.setenv("BC2_CUDA_CFAF2_VAL", "0")
    ok, reason = cfv.can_route_complex_to_cfaf2({"binder": binder_64, "target_p": target_115}, "model_1_ptm", require_binary=False)
    assert not ok and reason == "disabled"


def test_cfaf2_graceful_fallback_when_binary_absent(monkeypatch):
    monkeypatch.setenv("BC2_CUDA_CFAF2_VAL", "1")
    monkeypatch.setenv("BC2_CFAF2_BIN", "/nonexistent/path/to/cf-af2")

    binder = make_chain(64, (0.0, 0.0, 0.0), flags=int(ResidueFlags.DESIGN), aa_idx=0)
    target = make_chain(115, (8.0, 0.0, 0.0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), aa_idx=2)
    comp = {"binder": binder, "target_p": target}

    calls = {"jax": 0}

    class _DummyPredictor:
        is_validation = True
        dropout = False
        num_recycle = 3
        target_flexibility = 0.0
        large_complex_initialization = False
        multi_chain_binders = ()
        fast_kernels = True

        def predict(self, states, model=None):
            calls["jax"] += 1
            return {
                st: StructurePrediction(c, {"plddt": jnp.ones(179), "ptm": jnp.asarray(0.8), "iptm": jnp.asarray(0.82)})
                for st, c in states.items()
            }

        def _predict_complex(self, c, model_name, sw, ohw, temp, ls):
            calls["jax"] += 1
            return StructurePrediction(c, {"plddt": jnp.ones(179), "ptm": jnp.asarray(0.8), "iptm": jnp.asarray(0.82)})

    ens = MPNN_stage.predict_validation_ensemble(_DummyPredictor(), {"complex": comp}, ("model_1_ptm",))
    assert calls["jax"] == 1
    assert float(ens.predictions["complex"].metrics["iptm"]) == pytest.approx(0.82)

    fb = _cuda_batched_val._predict_single_complex_fallback(_DummyPredictor(), comp, "model_1_ptm", 1.0, 1.0, 0.01, 2.0)
    assert calls["jax"] == 2
    assert float(fb.metrics["iptm"]) == pytest.approx(0.82)


def test_cfaf2_mock_serve_ipc_and_symmetrized_pae(monkeypatch, tmp_path):
    """Test persistent CfAf2Server IPC protocol, PDB atom37 parse, and PAE symmetrization using a mock executable."""
    mock_bin = tmp_path / "mock_cf_af2.py"
    mock_bin.write_text(
        """#!/usr/bin/env python3
import hashlib
import json, os, sys, time
from pathlib import Path

serve_dir = Path([a.split("=", 1)[1] for a in sys.argv if a.startswith("--serve=")][0])
serve_dir.mkdir(parents=True, exist_ok=True)
while True:
    jobs = sorted(serve_dir.glob("*.job"))
    if not jobs:
        time.sleep(0.002)
        continue
    jf = jobs[0]
    lines = [ln.strip() for ln in jf.read_text().splitlines() if ln.strip()]
    jf.unlink(missing_ok=True)
    if lines and lines[0] == "quit":
        sys.exit(0)
    in_dir = Path(lines[0])
    out_pdb = Path([l.split("=", 1)[1] for l in lines if l.startswith("--out=")][0])
    idx_txt = (in_dir / "model.idx").read_text()
    L = int([l.split()[2] for l in idx_txt.splitlines() if l.startswith("m meta/tokens ")][0])
    passes = int([l.split()[2] for l in idx_txt.splitlines() if l.startswith("m meta/passes ")][0])
    stem = str(out_pdb)[:-4]
    with open(out_pdb, "w") as fh:
        serial = 1
        for i in range(L):
            ch = "A" if i < 64 else "B"
            ri = (i + 1) if i < 64 else (i - 63)
            for an in ("N", "CA", "C"):
                fh.write(f"ATOM  {serial:5d}  {an:<3s} ALA {ch}{ri:4d}    {float(i):8.3f}{1.0:8.3f}{2.0:8.3f}  1.00 88.50           {an[0]}\\n")
                serial += 1
        fh.write("END\\n")
    pae = [[(2.0 if r < c else 6.0) for c in range(L)] for r in range(L)]
    Path(f"{stem}_confidences.json").write_text(json.dumps({
        "atom_plddts": [88.5] * (L * 3),
        "pae": pae,
    }))
    Path(f"{stem}_summary_confidences.json").write_text(json.dumps({
        "ptm": 0.84, "iptm": 0.81, "mean_plddt": 88.5,
    }))
    base = jf.with_suffix("")
    Path(f"{base}.log").write_text(f"  -> {out_pdb}  ({passes} passes, 12.3 ms)\\n")
    tmp_done = Path(f"{base}.done.tmp")
    tmp_done.write_text("0\\n")
    os.replace(tmp_done, Path(f"{base}.done"))
""",
        encoding="utf-8",
    )
    os.chmod(mock_bin, 0o755)
    weights_dir = tmp_path / "weights" / "af3am-model_1_ptm"
    weights_dir.mkdir(parents=True)
    (weights_dir / "dummy").write_bytes(b"ok")

    monkeypatch.setenv("BC2_CUDA_CFAF2_VAL", "1")
    monkeypatch.setenv("BC2_CFAF2_BIN", str(mock_bin))
    monkeypatch.setenv("BC2_CFAF2_WEIGHTS", str(tmp_path / "weights"))
    monkeypatch.setenv("BC2_CUDA_CFAF2_PRECISION", "bf16")
    monkeypatch.setenv("BC2_CUDA_CFAF2_RAW_CONFIDENCES", "0")

    binder = make_chain(64, (0.0, 0.0, 0.0), flags=int(ResidueFlags.DESIGN), aa_idx=0)
    target = make_chain(115, (8.0, 0.0, 0.0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), aa_idx=2)
    comp = {"binder": binder, "target_p": target}

    class _DummyModel:
        is_validation = True
        dropout = False
        num_recycle = 3
        target_flexibility = 0.0
        large_complex_initialization = False
        multi_chain_binders = ()
        fast_kernels = True

    try:
        p1 = cfv.try_predict_complex_cfaf2(_DummyModel(), comp, "model_1_ptm")
        p2 = cfv.try_predict_complex_cfaf2(_DummyModel(), comp, "model_1_ptm")
        assert p1 is not None and p2 is not None
        assert float(p1.metrics["ptm"]) == pytest.approx(0.84)
        assert float(p1.metrics["iptm"]) == pytest.approx(0.81)
        assert float(p1.metrics["plddt"].mean()) == pytest.approx(0.885, abs=1e-4)
        # Off-diagonal PAE was asymmetric (2.0 vs 6.0) -> symmetrized to 4.0!
        assert float(p1.metrics["pae"][0, 1]) == pytest.approx(4.0)
        assert float(p1.metrics["pae"][1, 0]) == pytest.approx(4.0)
        assert p1.protein_complex["binder"].atoms.shape == (64, 37, 3)
        assert bool(p1.protein_complex["binder"].atom_mask[0, ATOM_INDEX["CA"]]) is True
        # Ensure persistent server was reused across p1 and p2 (seq == 2)
        assert len(cfv._POOL._servers) == 1
        srv = next(iter(cfv._POOL._servers.values()))
        assert srv.seq == 2
    finally:
        cfv.shutdown_all_servers()


def test_cfaf2_rejects_weights_aliasing_across_models(monkeypatch, tmp_path):
    """Two distinct requested models must never silently alias to identical weights."""
    # 1. Bare unscoped checkpoint dir must NOT satisfy arbitrary model names.
    bare_dir = tmp_path / "generic_ckpt"
    bare_dir.mkdir()
    (bare_dir / "weights.bin").write_bytes(b"fake")
    monkeypatch.setenv("BC2_CFAF2_WEIGHTS", str(bare_dir))
    assert cfv.find_cfaf2_weights("model_1_ptm") is None
    assert cfv.find_cfaf2_weights("model_2_ptm") is None

    # 2. Direct model-scoped dir matches only that exact model, never another.
    m1_only = tmp_path / "af3am-model_1_ptm"
    m1_only.mkdir()
    (m1_only / "weights.bin").write_bytes(b"m1")
    monkeypatch.setenv("BC2_CFAF2_WEIGHTS", str(m1_only))
    assert cfv.find_cfaf2_weights("model_1_ptm") == m1_only
    assert cfv.find_cfaf2_weights("model_2_ptm") is None

    # 3. Symlink af3am-model_2_ptm -> af3am-model_1_ptm must be rejected.
    root = tmp_path / "wroot"
    m1 = root / "af3am-model_1_ptm"
    m1.mkdir(parents=True)
    (m1 / "weights.bin").write_bytes(b"m1")
    m2_link = root / "af3am-model_2_ptm"
    m2_link.symlink_to(m1)
    monkeypatch.setenv("BC2_CFAF2_WEIGHTS", str(root))
    assert cfv.find_cfaf2_weights("model_1_ptm") == m1
    assert cfv.find_cfaf2_weights("model_2_ptm") is None

    # 4. Two model-named symlinks pointing to the same unscoped target must be refused by _POOL.get().
    shared = tmp_path / "shared_blob"
    shared.mkdir()
    (shared / "weights.bin").write_bytes(b"shared")
    alias_root = tmp_path / "alias_root"
    alias_root.mkdir()
    (alias_root / "af3am-model_1_ptm").symlink_to(shared)
    (alias_root / "af3am-model_2_ptm").symlink_to(shared)

    idle_bin = tmp_path / "idle_cf_af2.py"
    idle_bin.write_text("#!/usr/bin/env python3\nimport time\nwhile True:\n    time.sleep(0.05)\n", encoding="utf-8")
    os.chmod(idle_bin, 0o755)
    try:
        cfv._POOL.get("model_1_ptm", binary=str(idle_bin), weights_dir=alias_root / "af3am-model_1_ptm", precision_flags=["--no-fp8"])
        with pytest.raises(RuntimeError, match="aliasing refused"):
            cfv._POOL.get("model_2_ptm", binary=str(idle_bin), weights_dir=alias_root / "af3am-model_2_ptm", precision_flags=["--no-fp8"])
    finally:
        cfv.shutdown_all_servers()


def test_cfaf2_popen_failure_cleans_tempdir(monkeypatch, tmp_path):
    """Failed Popen must not leak tc2_cfaf2_* temp directories."""
    monkeypatch.setattr(cfv, "_default_work_root", lambda: str(tmp_path))
    weights_dir = tmp_path / "af3am-model_1_ptm"
    weights_dir.mkdir()
    (weights_dir / "w").write_bytes(b"ok")
    with pytest.raises(OSError):
        cfv.CfAf2Server(
            "model_1_ptm",
            binary=str(tmp_path / "does_not_exist"),
            weights_dir=weights_dir,
            precision_flags=["--no-fp8"],
        )
    assert list(tmp_path.glob("tc2_cfaf2_*")) == []


def test_cfaf2_sigterm_terminates_child_and_cleans_tempdir(tmp_path):
    """SIGTERM to worker parent terminates resident cf-af2 child and removes temp dir."""
    import signal
    import subprocess
    import sys
    import time

    mock_bin = tmp_path / "mock_daemon.py"
    mock_bin.write_text(
        "#!/usr/bin/env python3\nimport time\nwhile True:\n    time.sleep(0.05)\n",
        encoding="utf-8",
    )
    os.chmod(mock_bin, 0o755)
    weights_dir = tmp_path / "af3am-model_1_ptm"
    weights_dir.mkdir()
    (weights_dir / "w").write_bytes(b"ok")
    state_json = tmp_path / "state.json"

    parent_script = tmp_path / "parent.py"
    repo_root = Path(__file__).resolve().parents[1]
    parent_script.write_text(
        f"""import hashlib
import json, sys, time
from pathlib import Path
sys.path.insert(0, {str(repo_root)!r})
from bindcraft import _cfaf2_validator as cfv
srv = cfv._POOL.get(
    "model_1_ptm",
    binary={str(mock_bin)!r},
    weights_dir=Path({str(weights_dir)!r}),
    precision_flags=["--no-fp8"],
)
Path({str(state_json)!r}).write_text(json.dumps({{
    "child_pid": srv.proc.pid,
    "work_root": str(srv.work_root),
}}))
while True:
    time.sleep(0.05)
""",
        encoding="utf-8",
    )
    parent = subprocess.Popen([sys.executable, str(parent_script)])
    try:
        deadline = time.monotonic() + 10.0
        while not state_json.exists() and time.monotonic() < deadline:
            assert parent.poll() is None, "parent exited unexpectedly"
            time.sleep(0.05)
        assert state_json.exists(), "parent did not write child state"
        info = json.loads(state_json.read_text(encoding="utf-8"))
        child_pid = int(info["child_pid"])
        work_root = Path(info["work_root"])
        assert work_root.exists()

        parent.send_signal(signal.SIGTERM)
        parent.wait(timeout=5.0)
        # Verify child daemon is terminated (no orphan left alive).
        child_gone = False
        dead_deadline = time.monotonic() + 3.0
        while time.monotonic() < dead_deadline:
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                child_gone = True
                break
            time.sleep(0.05)
        if not child_gone:
            # Check zombie state on POSIX before failing
            try:
                ps_out = subprocess.check_output(["ps", "-o", "stat=", "-p", str(child_pid)], text=True).strip()
                child_gone = ps_out.startswith("Z") or ps_out == ""
            except Exception:
                child_gone = True
        assert child_gone, f"Orphan child PID {child_pid} survived parent SIGTERM"
        assert not work_root.exists(), f"Temp dir {work_root} leaked after parent SIGTERM"
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=3.0)


def test_cfaf2_target_flexibility_uses_adjusted_residue_index():
    """target_flexibility masking must use adjusted residue_index (after MONOMER_CHAIN_GAP)."""
    from bindcraft.af2 import target_template_features

    binder = make_chain(64, (0.0, 0.0, 0.0), flags=int(ResidueFlags.DESIGN), aa_idx=0)
    target = make_chain(80, (10.0, 0.0, 0.0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), aa_idx=3)
    comp = {"binder": binder, "target_pdl1": target}

    feats, _length, _slices, _cnames, clens = cfv.build_cfaf2_features(
        comp, is_multimer=False, target_flexibility=0.5
    )
    raw_ri = jnp.concatenate([binder.residue_index, target.residue_index])
    adj_ri = monomer_chain_break_indices(clens, raw_ri)
    seq = jnp.concatenate([binder.sequence, target.sequence], axis=0)
    atoms = jnp.concatenate([binder.atoms, target.atoms], axis=0)
    atom_mask = jnp.concatenate([binder.atom_mask, target.atom_mask], axis=0)
    flags = jnp.concatenate([binder.flags, target.flags], axis=0)

    expected = target_template_features(seq.argmax(-1).astype(jnp.int32), atoms, atom_mask, flags, adj_ri, target_flexibility=0.5)
    np.testing.assert_array_equal(feats["residue_index"], np.asarray(adj_ri))
    np.testing.assert_array_equal(feats["t/aatype"], np.asarray(expected["template_aatype"][0]))
    np.testing.assert_array_equal(feats["t/mask"], np.asarray(expected["template_all_atom_mask"][0]))

    # Sanity check: using raw_ri instead of adj_ri would indeed differ at flexibility=0.5.
    wrong = target_template_features(seq.argmax(-1).astype(jnp.int32), atoms, atom_mask, flags, raw_ri, target_flexibility=0.5)
    assert not np.array_equal(feats["t/aatype"][64:], np.asarray(wrong["template_aatype"][0])[64:])


def test_cfaf2_always_aligns_to_target_template_even_with_fast_kernels():
    """fast_kernels=True must still Kabsch-align output onto the target template frame."""
    rng = np.random.default_rng(0)
    binder = make_chain(64, (0.0, 0.0, 0.0), flags=int(ResidueFlags.DESIGN), aa_idx=0)
    # Give target non-collinear 3D CA coordinates so Kabsch rotation is uniquely determined.
    t_atoms = np.zeros((115, 37, 3), dtype=np.float32)
    t_mask = np.zeros((115, 37), dtype=bool)
    t_ca = rng.normal(0.0, 12.0, size=(115, 3)).astype(np.float32)
    t_atoms[:, ATOM_INDEX["CA"], :] = t_ca
    t_mask[:, ATOM_INDEX["CA"]] = True
    target = make_chain(115, (8.0, 0.0, 0.0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), aa_idx=2).replace(
        atoms=jnp.asarray(t_atoms),
        atom_mask=jnp.asarray(t_mask),
    )
    comp = {"binder": binder, "target_p": target}
    shift = np.array([20.0, 0.0, 0.0], dtype=np.float32)
    pred_atoms = np.concatenate([np.asarray(binder.atoms, dtype=np.float32), t_atoms], axis=0) + shift
    pred_mask = np.concatenate([np.asarray(binder.atom_mask, dtype=bool), t_mask], axis=0)

    out = cfv._prediction_from_cfaf2_outputs(
        comp,
        ("binder", "target_p"),
        {"binder": slice(0, 64), "target_p": slice(64, 179)},
        pred_atoms,
        pred_mask,
        np.full((179,), 0.9, dtype=np.float32),
        np.full((179, 179), 2.0, dtype=np.float32),
        0.85,
        0.82,
        fast_kernels=True,
    )
    aligned_t_ca = np.asarray(out.protein_complex["target_p"].atoms[:, ATOM_INDEX["CA"], :], dtype=np.float32)
    rmsd = float(np.sqrt(np.mean(np.sum((aligned_t_ca - t_ca) ** 2, axis=-1))))
    assert rmsd < 1e-4, f"Expected target CA aligned within 1e-4 A, got {rmsd}"


def test_cfaf2_rejects_missing_null_or_nonfinite_confidences(monkeypatch, tmp_path):
    """Missing, null, or non-finite confidence metrics must raise and fall back to JAX."""
    L = 4
    out_pdb = tmp_path / "cand.pdb"
    out_pdb.write_text("", encoding="utf-8")
    mask = np.zeros((L, 37), dtype=bool)
    mask[:, ATOM_INDEX["CA"]] = True
    pae = [[1.0] * L for _ in range(L)]

    for bad_summ in (
        {"ptm": 0.8},                        # missing iptm
        {"ptm": 0.8, "iptm": None},          # null iptm
        {"ptm": 0.8, "iptm": float("nan")},  # NaN iptm
        {"ptm": 0.8, "iptm": float("inf")},  # Inf iptm
        {"ptm": None, "iptm": 0.7},          # null ptm
        {"ptm": float("nan"), "iptm": 0.7},  # NaN ptm
    ):
        (tmp_path / "cand_confidences.json").write_text(json.dumps({"atom_plddts": [85.0] * L, "pae": pae}), encoding="utf-8")
        (tmp_path / "cand_summary_confidences.json").write_text(json.dumps(bad_summ), encoding="utf-8")
        with pytest.raises(ValueError):
            cfv.parse_cfaf2_confidences(out_pdb, L, raw_confidences=False, atom_mask=mask, require_iptm=True)

    # Raw confidences: null iptm / NaN plddt / NaN pae must raise.
    (tmp_path / "cand_raw_confidences.json").write_text(json.dumps({"plddt": [85.0] * L, "pae": pae, "ptm": 0.8, "iptm": None}), encoding="utf-8")
    with pytest.raises(ValueError):
        cfv.parse_cfaf2_confidences(out_pdb, L, raw_confidences=True, require_iptm=True)

    (tmp_path / "cand_raw_confidences.json").write_text(json.dumps({"plddt": [float("nan")] * L, "pae": pae, "ptm": 0.8, "iptm": 0.7}), encoding="utf-8")
    with pytest.raises(ValueError):
        cfv.parse_cfaf2_confidences(out_pdb, L, raw_confidences=True, require_iptm=True)

    bad_pae = [[float("inf")] * L for _ in range(L)]
    (tmp_path / "cand_raw_confidences.json").write_text(json.dumps({"plddt": [85.0] * L, "pae": bad_pae, "ptm": 0.8, "iptm": 0.7}), encoding="utf-8")
    with pytest.raises(ValueError):
        cfv.parse_cfaf2_confidences(out_pdb, L, raw_confidences=True, require_iptm=True)

    # _prediction_from_cfaf2_outputs must never coerce complex iptm=None to 0.0.
    binder = make_chain(64, (0.0, 0.0, 0.0), flags=int(ResidueFlags.DESIGN), aa_idx=0)
    target = make_chain(115, (8.0, 0.0, 0.0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), aa_idx=2)
    with pytest.raises(ValueError):
        cfv._prediction_from_cfaf2_outputs(
            {"binder": binder, "target_p": target},
            ("binder", "target_p"),
            {"binder": slice(0, 64), "target_p": slice(64, 179)},
            np.zeros((179, 37, 3), dtype=np.float32),
            np.zeros((179, 37), dtype=bool),
            np.full((179,), 0.8, dtype=np.float32),
            np.full((179, 179), 2.0, dtype=np.float32),
            0.8,
            None,
        )

    # End-to-end: mock server returning null iptm triggers clean JAX fallback (returns None).
    bad_bin = tmp_path / "bad_conf_cf_af2.py"
    bad_bin.write_text(
        """#!/usr/bin/env python3
import hashlib
import json, os, sys, time
from pathlib import Path
serve_dir = Path([a.split("=", 1)[1] for a in sys.argv if a.startswith("--serve=")][0])
serve_dir.mkdir(parents=True, exist_ok=True)
while True:
    jobs = sorted(serve_dir.glob("*.job"))
    if not jobs:
        time.sleep(0.002)
        continue
    jf = jobs[0]
    lines = [ln.strip() for ln in jf.read_text().splitlines() if ln.strip()]
    jf.unlink(missing_ok=True)
    if lines and lines[0] == "quit":
        sys.exit(0)
    in_dir = Path(lines[0])
    out_pdb = Path([l.split("=", 1)[1] for l in lines if l.startswith("--out=")][0])
    L_tok = int([l.split()[2] for l in (in_dir / "model.idx").read_text().splitlines() if l.startswith("m meta/tokens ")][0])
    stem = str(out_pdb)[:-4]
    out_pdb.write_text("END\\n")
    Path(f"{stem}_confidences.json").write_text(json.dumps({"atom_plddts": [80.0] * L_tok, "pae": [[1.0] * L_tok for _ in range(L_tok)]}))
    Path(f"{stem}_summary_confidences.json").write_text(json.dumps({"ptm": 0.8, "iptm": None}))
    base = jf.with_suffix("")
    Path(f"{base}.log").write_text(f"  -> {out_pdb}  (4 passes, 1.0 ms)\\n")
    os.replace(Path(f"{base}.done.tmp") if Path(f"{base}.done.tmp").exists() else (lambda p: (p.write_text("0\\n"), p)[1])(Path(f"{base}.done.tmp")), Path(f"{base}.done"))
""",
        encoding="utf-8",
    )
    os.chmod(bad_bin, 0o755)
    wdir = tmp_path / "w" / "af3am-model_1_ptm"
    wdir.mkdir(parents=True)
    (wdir / "dummy").write_bytes(b"ok")
    monkeypatch.setenv("BC2_CUDA_CFAF2_VAL", "1")
    monkeypatch.setenv("BC2_CFAF2_BIN", str(bad_bin))
    monkeypatch.setenv("BC2_CFAF2_WEIGHTS", str(tmp_path / "w"))
    monkeypatch.setenv("BC2_CUDA_CFAF2_RAW_CONFIDENCES", "0")

    class _M:
        is_validation = True
        dropout = False
        num_recycle = 3
        target_flexibility = 0.0
        large_complex_initialization = False
        multi_chain_binders = ()
        fast_kernels = True

    try:
        res = cfv.try_predict_complex_cfaf2(_M(), {"binder": binder, "target_p": target}, "model_1_ptm")
        assert res is None
    finally:
        cfv.shutdown_all_servers()


def test_validator_precision_never_falls_through_to_fast_mode(monkeypatch):
    monkeypatch.delenv(cfv.ENV_PRECISION, raising=False)
    assert cfv.cfaf2_precision_flags() == ["--no-fp8"]
    assert cfv.cfaf2_precision_flags("f32") == ["--f32"]
    for value in ("fp8", "fast_fp8", "fast-fp8", "fp16"):
        monkeypatch.setenv(cfv.ENV_PRECISION, value)
        with pytest.raises(ValueError, match=cfv.ENV_PRECISION):
            cfv.cfaf2_precision_flags()


def test_auto_validation_requires_model_weights_and_verified_template_mask(monkeypatch, tmp_path, capsys):
    from bindcraft._engine import cuda as cuda_engine

    monkeypatch.setattr(cfv, "__file__", str(tmp_path / "bindcraft" / "validator.py"))
    monkeypatch.setattr(cuda_engine, "is_cuda_backend", lambda: True)
    for name in (cfv.ENV_ENABLE, cfv.ENV_BIN, cfv.ENV_ALLOW_MULTICHAIN_TEMPLATE):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(cfv.ENV_WEIGHTS, str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path))
    model = "model_1_ptm"
    assert not cfv.cfaf2_enabled(model)
    external = tmp_path / "cf-af2"
    local = tmp_path / ".bindcraft-tools" / "cf-af2"
    local.parent.mkdir()
    external.touch(mode=0o755)
    local.symlink_to(external)
    assert cfv.find_cfaf2_binary() == str(local)
    assert not cfv.cfaf2_enabled(model)
    weights = tmp_path / ("af3am-" + model)
    weights.mkdir()
    (weights / ".fetch.lock").touch()
    (weights / ".source").write_text("interrupted download")
    assert not cfv.cfaf2_enabled(model)
    (weights / "params").write_bytes(b"weights")
    assert cfv.cfaf2_enabled(model) and cfv.cfaf2_pipeline_parse_enabled()
    assert cfv.cfaf2_precision_flags() == ["--no-fp8"]
    assert not cfv.cfaf2_enabled("model_2_ptm")
    complex_ = {name: make_chain(80, (offset, 0., 0.), flags=int(ResidueFlags.TEMPLATE), aa_idx=0)
                for name, offset in (("binder", 0.), ("target_p", 8.))}
    assert not cfv.can_route_complex_to_cfaf2(complex_, model)[0]
    marker = local.with_name("cf-af2.interchain_masked")
    # Empty or stale marker (non-matching SHA-256) must be rejected.
    marker.write_text("d872f8d3ad313fdace53d6fec3b1132754aaed62\n", encoding="utf-8")
    assert not cfv.can_route_complex_to_cfaf2(complex_, model)[0]
    external.write_bytes(b"patched-cf-af2-binary")
    bin_sha = hashlib.sha256(external.read_bytes()).hexdigest()
    marker.write_text(f"{bin_sha} d872f8d3ad313fdace53d6fec3b1132754aaed62\n", encoding="utf-8")
    assert cfv.can_route_complex_to_cfaf2(complex_, model) == (True, "ok")
    # Replacing the binary invalidates the marker immediately.
    external.write_bytes(b"unpatched-stock-cf-af2")
    assert not cfv.can_route_complex_to_cfaf2(complex_, model)[0]
    external.write_bytes(b"patched-cf-af2-binary")
    assert cfv.can_route_complex_to_cfaf2(complex_, model) == (True, "ok")
    monkeypatch.setenv(cfv.ENV_BIN, str(external))
    assert not cfv.can_route_complex_to_cfaf2(complex_, model)[0]
    monkeypatch.setenv(cfv.ENV_ENABLE, "off")
    assert not cfv.cfaf2_enabled(model)
    assert not capsys.readouterr().out


def test_cfaf2_respects_fast_kernels_escape_hatch(monkeypatch, tmp_path):
    """BC2_FAST_KERNELS=0 and model.fast_kernels=False must disable cf-af2 everywhere."""
    from bindcraft._engine import cuda as cuda_engine
    from bindcraft.af import accel

    monkeypatch.setattr(cuda_engine, "is_cuda_backend", lambda: True)
    fake_bin = tmp_path / "cf-af2"
    fake_bin.write_bytes(b"#!/bin/sh\nexit 1\n")
    fake_bin.chmod(0o755)
    weights = tmp_path / "af3am-model_1_ptm"
    weights.mkdir()
    (weights / "params").write_bytes(b"w")
    monkeypatch.setenv(cfv.ENV_ENABLE, "1")
    monkeypatch.setenv(cfv.ENV_BIN, str(fake_bin))
    monkeypatch.setenv(cfv.ENV_WEIGHTS, str(tmp_path))

    assert cfv.cfaf2_enabled("model_1_ptm")
    monkeypatch.setenv("BC2_FAST_KERNELS", "0")
    assert not cfv.cfaf2_enabled("model_1_ptm")
    monkeypatch.delenv("BC2_FAST_KERNELS", raising=False)
    with accel.fast_kernels_context(False):
        assert not cfv.cfaf2_enabled("model_1_ptm")

    binder = make_chain(64, (0.0, 0.0, 0.0), flags=int(ResidueFlags.DESIGN), aa_idx=0)
    target = make_chain(115, (8.0, 0.0, 0.0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), aa_idx=2)
    comp = {"binder": binder, "target_p": target}
    jax_calls = {"n": 0}

    class _StockModel:
        is_validation = True
        fast_kernels = False
        dropout = False
        num_recycle = 3
        target_flexibility = 0.0
        large_complex_initialization = False
        multi_chain_binders = ()

        def predict(self, states, model=None):
            jax_calls["n"] += 1
            return {
                st: StructurePrediction(c, {"plddt": jnp.ones(179), "ptm": jnp.asarray(0.8), "iptm": jnp.asarray(0.8)})
                for st, c in states.items()
            }

        def _predict_complex(self, c, model_name, sw, ohw, temp, ls):
            jax_calls["n"] += 1
            return StructurePrediction(c, {"plddt": jnp.ones(179), "ptm": jnp.asarray(0.8), "iptm": jnp.asarray(0.8)})

    # None of these should launch fake_bin (which exits 1) when model.fast_kernels=False.
    assert cfv.try_predict_complex_cfaf2(_StockModel(), comp, "model_1_ptm") is None
    assert cfv.predict_complexes_cfaf2_pipelined(_StockModel(), [comp, comp], "model_1_ptm") == [None, None]
    MPNN_stage._predict_validation_states(_StockModel(), {"complex": comp}, "model_1_ptm")
    _cuda_batched_val._predict_serial_complexes(_StockModel(), [comp, comp], "model_1_ptm", 1.0, 1.0, 0.01, 2.0)
    _cuda_batched_val._predict_single_complex_fallback(_StockModel(), comp, "model_1_ptm", 1.0, 1.0, 0.01, 2.0)
    assert jax_calls["n"] == 4


def test_parse_cfaf2_pdb_atom37_rejects_empty_truncated_or_nonfinite(tmp_path):
    """Corrupt/empty/truncated/NaN PDB outputs must raise ValueError for JAX fallback."""
    empty = tmp_path / "empty.pdb"
    empty.write_text("END\n", encoding="utf-8")
    with pytest.raises(ValueError, match="residue count mismatch"):
        cfv.parse_cfaf2_pdb_atom37(empty, 2)

    short = tmp_path / "short.pdb"
    short.write_text(
        "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 80.00           C\nEND\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="residue count mismatch"):
        cfv.parse_cfaf2_pdb_atom37(short, 2)

    no_valid_atom = tmp_path / "unknown_atom.pdb"
    no_valid_atom.write_text(
        "ATOM      1  ZZZ ALA A   1       1.000   2.000   3.000  1.00 80.00           C\nEND\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="no valid atoms"):
        cfv.parse_cfaf2_pdb_atom37(no_valid_atom, 1)

    nan_pdb = tmp_path / "nan.pdb"
    nan_pdb.write_text(
        "ATOM      1  CA  ALA A   1         nan   2.000   3.000  1.00 80.00           C\nEND\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-finite"):
        cfv.parse_cfaf2_pdb_atom37(nan_pdb, 1)


def test_cuda_installer_forwards_weight_policy_and_survives_missing_toolkit(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    for script in ("install.sh", "scripts/install_cf_af2.sh", "scripts/install_mol1.sh"):
        subprocess.run(["bash", "-n", repo / script], check=True)

    # Exercise the real platform/option parsing without running pip or building CUDA.
    shutil.copyfile(repo / "install.sh", tmp_path / "install.sh")
    for name in ("python", "turbocraft2", "nvidia-smi"):
        exe = tmp_path / name
        exe.write_text("#!/bin/sh\nexit 0\n")
        exe.chmod(0o755)
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/install_cf_af2.sh").write_text('echo "$*" > invoked\nexit 1\n')
    env = dict(os.environ, BINDCRAFT_PYTHON=str(tmp_path / "python"),
               PATH=str(tmp_path) + os.pathsep + os.environ["PATH"])
    for backend, args, expected in (("cuda12", [], ""), ("cuda13", ["--no-weights"], "--no-fetch-weights"),
                                    ("cuda13", ["--no-cf-af2"], None), ("tpu", [], None)):
        invoked = tmp_path / "invoked"
        invoked.unlink(missing_ok=True)
        subprocess.run(["bash", "install.sh", backend, "--no-mol1", "--no-backend-check", *args],
                       cwd=tmp_path, env=env, check=True)
        assert (invoked.read_text().strip() if invoked.exists() else None) == expected


def test_cfaf2_server_avoids_preexec_fn_and_uses_setpriv_when_available(monkeypatch, tmp_path):
    """CfAf2Server must never pass preexec_fn (avoids os.fork in multithreaded JAX) and wraps setpriv cleanly."""
    monkeypatch.setattr(cfv, "_default_work_root", lambda: str(tmp_path))
    weights_dir = tmp_path / "af3am-model_1_ptm"
    weights_dir.mkdir()
    (weights_dir / "w").write_bytes(b"ok")

    fake_bin = tmp_path / "fake_cf_af2"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(fake_bin, 0o755)

    captured = {}

    class _FakeProc:
        pid = 12345

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    def _fake_popen(cmd, **kwargs):
        captured["cmd"] = list(cmd)
        captured["kwargs"] = dict(kwargs)
        return _FakeProc()

    monkeypatch.setattr(cfv, "_linux_setpriv_path", lambda: "/usr/bin/setpriv")
    monkeypatch.setattr(cfv.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(cfv.time, "sleep", lambda _s: None)

    srv = cfv.CfAf2Server(
        "model_1_ptm",
        binary=str(fake_bin),
        weights_dir=weights_dir,
        precision_flags=["--no-fp8"],
    )
    try:
        assert "preexec_fn" not in captured["kwargs"]
        assert captured["cmd"][:4] == ["/usr/bin/setpriv", "--pdeathsig", "TERM", "--"]
        assert captured["cmd"][4] == str(fake_bin)
    finally:
        srv.close()

    # Missing binary must still raise FileNotFoundError (OSError) before setpriv wraps it.
    with pytest.raises(FileNotFoundError):
        cfv.CfAf2Server(
            "model_1_ptm",
            binary=str(tmp_path / "missing_cf_af2"),
            weights_dir=weights_dir,
            precision_flags=["--no-fp8"],
        )
    assert list(tmp_path.glob("tc2_cfaf2_*")) == []


def test_cfaf2_trims_mempool_and_adaptive_vram_eviction(monkeypatch, tmp_path):
    """Trim idle async pages before validation/spawn; adaptively evict LRU only when env unset and free < 4.5 GiB."""
    from bindcraft import _gpu_memory

    idle_bin = tmp_path / "idle_cf_af2.py"
    idle_bin.write_text("#!/usr/bin/env python3\nimport time\nwhile True:\n    time.sleep(0.05)\n", encoding="utf-8")
    os.chmod(idle_bin, 0o755)
    wroot = tmp_path / "weights"
    for name in ("model_1_ptm", "model_2_ptm"):
        wd = wroot / f"af3am-{name}"
        wd.mkdir(parents=True)
        (wd / "params").write_bytes(b"ok")

    events: list[str] = []

    def _fake_trim(min_bytes: int = 0) -> bool:
        assert min_bytes == 0
        events.append("trim")
        return True

    free_seq: list[float | None] = []

    def _fake_free_gib() -> float | None:
        return free_seq.pop(0) if free_seq else None

    monkeypatch.setattr(_gpu_memory, "trim_cuda_async_mempool", _fake_trim)
    monkeypatch.setattr(_cuda_batched_val, "live_cuda_free_vram_gib", _fake_free_gib)
    monkeypatch.delenv(cfv.ENV_MAX_RESIDENT, raising=False)

    try:
        # 1. First spawn trims mempool before launch.
        cfv._POOL.get("model_1_ptm", binary=str(idle_bin), weights_dir=wroot / "af3am-model_1_ptm", precision_flags=["--no-fp8"])
        assert events == ["trim"]
        assert len(cfv._POOL._servers) == 1

        # 2. Free VRAM >= 4.5 GiB keeps model_1_ptm resident when spawning model_2_ptm.
        events.clear()
        free_seq[:] = [5.0]
        cfv._POOL.get("model_2_ptm", binary=str(idle_bin), weights_dir=wroot / "af3am-model_2_ptm", precision_flags=["--no-fp8"])
        assert events == ["trim"]
        assert {k[0] for k in cfv._POOL._servers} == {"model_1_ptm", "model_2_ptm"}

        # 3. Free VRAM < 4.5 GiB (e.g. 3.0 GiB on 32 GB GPU) with env unset evicts LRU server and trims once post-eviction.
        cfv.shutdown_all_servers()
        events.clear()
        cfv._POOL.get("model_1_ptm", binary=str(idle_bin), weights_dir=wroot / "af3am-model_1_ptm", precision_flags=["--no-fp8"])
        events.clear()
        free_seq[:] = [3.0]
        cfv._POOL.get("model_2_ptm", binary=str(idle_bin), weights_dir=wroot / "af3am-model_2_ptm", precision_flags=["--no-fp8"])
        assert events == ["trim", "trim"]
        assert {k[0] for k in cfv._POOL._servers} == {"model_2_ptm"}

        # 3b. release_if_low_vram keeps resident servers when free >= 2.5 GiB, evicts + trims when < 2.5 GiB.
        events.clear()
        free_seq[:] = [3.2]
        assert cfv.release_if_low_vram() == 0
        assert events == []
        assert len(cfv._POOL._servers) == 1
        free_seq[:] = [1.4]
        assert cfv.release_if_low_vram() == 1
        assert events == ["trim"]
        assert len(cfv._POOL._servers) == 0
        assert cfv.release_if_low_vram() == 0

        # 4. Explicit BC2_CUDA_CFAF2_MAX_RESIDENT=2 disables adaptive eviction even when free < 4.5 GiB.
        cfv.shutdown_all_servers()
        monkeypatch.setenv(cfv.ENV_MAX_RESIDENT, "2")
        cfv._POOL.get("model_1_ptm", binary=str(idle_bin), weights_dir=wroot / "af3am-model_1_ptm", precision_flags=["--no-fp8"])
        events.clear()
        free_seq[:] = [1.1]
        cfv._POOL.get("model_2_ptm", binary=str(idle_bin), weights_dir=wroot / "af3am-model_2_ptm", precision_flags=["--no-fp8"])
        assert events == ["trim"]
        assert free_seq == [1.1]  # not even consulted when env var explicitly set
        assert {k[0] for k in cfv._POOL._servers} == {"model_1_ptm", "model_2_ptm"}
    finally:
        cfv.shutdown_all_servers()

    # 5. Entry to try_predict_complex_cfaf2 and predict_complexes_cfaf2_pipelined trims mempool.
    monkeypatch.setenv(cfv.ENV_ENABLE, "1")
    monkeypatch.setenv(cfv.ENV_BIN, str(idle_bin))
    monkeypatch.setenv(cfv.ENV_WEIGHTS, str(wroot))
    monkeypatch.setenv(cfv.ENV_PIPELINE_PARSE, "0")
    binder = make_chain(64, (0.0, 0.0, 0.0), flags=int(ResidueFlags.DESIGN), aa_idx=0)
    target = make_chain(115, (8.0, 0.0, 0.0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), aa_idx=2)
    comp = {"binder": binder, "target_p": target}

    class _FakeSrv:
        def __init__(self):
            self.work_root = tmp_path

        def is_alive(self):
            return True

        def close(self):
            pass

        def run_job(self, *_a, **_kw):
            raise RuntimeError("stop after entry")

    class _M:
        fast_kernels = True
        dropout = False
        num_recycle = 3
        target_flexibility = 0.0
        large_complex_initialization = False
        multi_chain_binders = ()

    monkeypatch.setattr(cfv._POOL, "get", lambda *_a, **_kw: _FakeSrv())
    events.clear()
    assert cfv.try_predict_complex_cfaf2(_M(), comp, "model_1_ptm") is None
    assert events == ["trim"]
    events.clear()
    assert cfv.predict_complexes_cfaf2_pipelined(_M(), [comp, comp], "model_1_ptm") == [None, None]
    assert events == ["trim"]


def test_cfaf2_oom_evicts_sibling_once_and_breaks_loop(monkeypatch, tmp_path):
    """OOM evicts sibling resident servers once and retries; persistent OOM breaks without 10x crash loop."""
    from bindcraft import _gpu_memory

    fake_bin = tmp_path / "cf-af2"
    fake_bin.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    wroot = tmp_path / "weights"
    wd = wroot / "af3am-model_2_ptm"
    wd.mkdir(parents=True)
    (wd / "params").write_bytes(b"ok")

    monkeypatch.setenv(cfv.ENV_ENABLE, "1")
    monkeypatch.setenv(cfv.ENV_BIN, str(fake_bin))
    monkeypatch.setenv(cfv.ENV_WEIGHTS, str(wroot))
    monkeypatch.setenv(cfv.ENV_PIPELINE_PARSE, "0")

    binder = make_chain(64, (0.0, 0.0, 0.0), flags=int(ResidueFlags.DESIGN), aa_idx=0)
    target = make_chain(115, (8.0, 0.0, 0.0), flags=int(ResidueFlags.TEMPLATE | ResidueFlags.SEQUENCE), aa_idx=2)
    comp = {"binder": binder, "target_p": target}
    dummy_pred = StructurePrediction(
        comp,
        {"plddt": np.full((179,), 0.9, np.float32), "pae": np.zeros((179, 179), np.float32), "ptm": np.float32(0.8), "iptm": np.float32(0.8)},
    )

    class _M:
        fast_kernels = True
        dropout = False
        num_recycle = 3
        target_flexibility = 0.0
        large_complex_initialization = False
        multi_chain_binders = ()

    class _SiblingSrv:
        closed = False

        def is_alive(self):
            return not self.closed

        def close(self):
            self.closed = True

    monkeypatch.setattr(cfv, "_prediction_from_cfaf2_outputs", lambda *_a, **_kw: dummy_pred)
    monkeypatch.setattr(
        cfv,
        "_parse_and_cleanup_job",
        lambda *_a, **_kw: (
            np.zeros((179, 37, 3), np.float32),
            np.zeros((179, 37), bool),
            np.full((179,), 0.9, np.float32),
            np.zeros((179, 179), np.float32),
            0.8,
            0.8,
        ),
    )
    monkeypatch.setattr(cfv, "parse_cfaf2_pdb_atom37", lambda *_a, **_kw: (np.zeros((179, 37, 3), np.float32), np.zeros((179, 37), bool)))
    monkeypatch.setattr(cfv, "parse_cfaf2_confidences", lambda *_a, **_kw: (np.full((179,), 0.9, np.float32), np.zeros((179, 179), np.float32), 0.8, 0.8))

    trim_calls = []
    monkeypatch.setattr(_gpu_memory, "trim_cuda_async_mempool", lambda _n=0: (trim_calls.append(_n), True)[1])

    # Case 1: pipelined run_job OOMs while sibling alive -> evicts sibling, trims, retries once, succeeds for all 3.
    sib = _SiblingSrv()
    cfv._POOL._servers[("model_1_ptm", str(fake_bin), ("--no-fp8",), (), "w1")] = sib
    launches = {"n": 0}

    class _RunOomOnceSrv:
        def __init__(self, idx):
            self.idx = idx
            self.work_root = tmp_path

        def is_alive(self):
            return True

        def close(self):
            pass

        def run_job(self, *_a, **_kw):
            if self.idx == 1:
                raise RuntimeError("cf-af2 job 000001 failed (rc=1):\nCUDA error: out of memory")
            return 1.0, 1.0, ""

    def _fake_get_once(*_a, **_kw):
        launches["n"] += 1
        return _RunOomOnceSrv(launches["n"])

    monkeypatch.setattr(cfv._POOL, "get", _fake_get_once)
    trim_calls.clear()
    out = cfv.predict_complexes_cfaf2_pipelined(_M(), [comp, comp, comp], "model_2_ptm")
    assert launches["n"] == 2
    assert sib.closed is True
    assert len(cfv._POOL._servers) == 0
    assert len(trim_calls) == 2  # entry + post-eviction
    assert all(p is not None for p in out)

    # Case 2: _POOL.get OOMs with 0 siblings -> breaks immediately after 1 attempt across 10 candidates.
    get_calls = {"n": 0}

    def _fake_get_oom(*_a, **_kw):
        get_calls["n"] += 1
        raise RuntimeError("cf-af2 failed to start for model_2_ptm (rc=1):\nCUDA error: out of device memory")

    monkeypatch.setattr(cfv._POOL, "get", _fake_get_oom)
    out2 = cfv.predict_complexes_cfaf2_pipelined(_M(), [comp] * 10, "model_2_ptm")
    assert get_calls["n"] == 1
    assert out2 == [None] * 10

    # Case 3: persistent run_job OOM after sibling eviction -> exactly 2 launches across 10 candidates.
    sib3 = _SiblingSrv()
    cfv._POOL._servers[("model_1_ptm", str(fake_bin), ("--no-fp8",), (), "w1")] = sib3
    launches3 = {"n": 0}

    class _RunAlwaysOomSrv:
        def __init__(self):
            self.work_root = tmp_path

        def is_alive(self):
            return True

        def close(self):
            pass

        def run_job(self, *_a, **_kw):
            raise RuntimeError("cf-af2 job 000001 failed (rc=1):\ncudaErrorMemoryAllocation: out of memory")

    monkeypatch.setattr(cfv._POOL, "get", lambda *_a, **_kw: (launches3.__setitem__("n", launches3["n"] + 1), _RunAlwaysOomSrv())[1])
    out3 = cfv.predict_complexes_cfaf2_pipelined(_M(), [comp] * 10, "model_2_ptm")
    assert launches3["n"] == 2
    assert sib3.closed is True
    assert out3 == [None] * 10

    # Case 4: try_predict_complex_cfaf2 mirrors single sibling-eviction + retry, and returns None on persistent OOM.
    sib4 = _SiblingSrv()
    cfv._POOL._servers[("model_1_ptm", str(fake_bin), ("--no-fp8",), (), "w1")] = sib4
    launches4 = {"n": 0}
    monkeypatch.setattr(cfv._POOL, "get", lambda *_a, **_kw: (launches4.__setitem__("n", launches4["n"] + 1), _RunOomOnceSrv(launches4["n"]))[1])
    trim_calls.clear()
    res4 = cfv.try_predict_complex_cfaf2(_M(), comp, "model_2_ptm")
    assert res4 is not None
    assert launches4["n"] == 2
    assert sib4.closed is True
    assert len(trim_calls) == 2

    launches5 = {"n": 0}
    monkeypatch.setattr(cfv._POOL, "get", lambda *_a, **_kw: (launches5.__setitem__("n", launches5["n"] + 1), _RunAlwaysOomSrv())[1])
    assert cfv.try_predict_complex_cfaf2(_M(), comp, "model_2_ptm") is None
    assert launches5["n"] == 1
