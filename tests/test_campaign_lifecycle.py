# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Campaign lifecycle, crash-safe resume, metadata precedence, and compile-cache identity tests."""
from __future__ import annotations

import functools
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def test_kill_switch_and_compile_cache_namespace():
    from bindcraft.cli import compile_cache_namespace
    from bindcraft.design_workers import design_workers_per_gpu
    from bindcraft.settings import resolve_fast_kernels

    assert resolve_fast_kernels({"fast_kernels": True}) is (
        os.environ.get("BC2_FAST_KERNELS", "1").strip().lower() not in ("0", "false", "f", "no", "n", "off")
    )
    assert resolve_fast_kernels({"fast_kernels": False}) is False
    ns = compile_cache_namespace("NVIDIA RTX PRO 6000")
    assert "NVIDIA_RTX_PRO_6000" in ns and "_jaxlib_" in ns and "_cueq_" in ns
    assert design_workers_per_gpu({"workers_per_gpu": "auto"}, free_gb=80.0, residue_count=160) == 1
    assert design_workers_per_gpu({"workers_per_gpu": 2}, free_gb=80.0, residue_count=160) == 2


def test_cli_and_design_workers_lazy_jax_import():
    code = (
        "import sys, bindcraft, bindcraft.cli, bindcraft.design_workers, bindcraft.selfcheck\n"
        "assert 'jax' not in sys.modules, [m for m in sys.modules if m.startswith('jax')]\n"
        "assert bindcraft.selfcheck.shadowed_api_names() == ()\n"
        "print('OK')\n"
    )
    assert subprocess.check_output([sys.executable, "-c", code], text=True).strip().endswith("OK")


def test_dead_claim_reaped_and_committed_preserved(tmp_path):
    from bindcraft.campaign_output import CampaignProgress, TRAJECTORY_STAGE, stage_folder

    p_orphan = tmp_path / "orphan"
    p_orphan.mkdir()
    orphan_dir = os.path.join(stage_folder(str(p_orphan), TRAJECTORY_STAGE), "design_orphan_1")
    crash_orphan = (
        "import os, sys; from pathlib import Path\n"
        "from bindcraft.campaign_output import CampaignProgress, TRAJECTORY_STAGE, claimed_trajectory_directory, stage_folder\n"
        "proj = sys.argv[1]; prog = CampaignProgress(proj, requested_designs=1, max_trajectories=2)\n"
        "t1, acc = prog.claim_trajectory(); assert (t1, acc) == (1, 0)\n"
        "od = os.path.join(stage_folder(proj, TRAJECTORY_STAGE), 'design_orphan_1')\n"
        "assert claimed_trajectory_directory(od); (Path(od)/'partial.cif').write_text('x')\n"
        "prog.register_claim_design(t1, 'design_orphan_1'); os._exit(137)\n"
    )
    assert subprocess.run([sys.executable, "-c", crash_orphan, str(p_orphan)], cwd=str(p_orphan), capture_output=True).returncode == 137
    assert os.path.isdir(orphan_dir)
    prog = CampaignProgress(str(p_orphan), requested_designs=1, max_trajectories=2)
    assert prog.campaign_status() == (0, 0) and not os.path.exists(orphan_dir)
    t2, _ = prog.claim_trajectory()
    assert t2 == 2
    prog.finish_trajectory(t2, committed=True)
    t3, _ = prog.claim_trajectory()
    assert t3 == 3
    prog.finish_trajectory(t3, committed=True)
    assert prog.claim_trajectory() is None and prog.is_complete()

    p_done = tmp_path / "done"
    p_done.mkdir()
    done_dir = os.path.join(stage_folder(str(p_done), TRAJECTORY_STAGE), "design_done_1")
    crash_done = (
        "import os, sys\n"
        "from bindcraft.campaign_output import CampaignProgress, TRAJECTORY_STAGE, append_campaign_metrics, claimed_trajectory_directory, stage_folder, stage_table\n"
        "proj = sys.argv[1]; prog = CampaignProgress(proj, requested_designs=1, max_trajectories=2)\n"
        "t1, _ = prog.claim_trajectory(); td = os.path.join(stage_folder(proj, TRAJECTORY_STAGE), 'design_done_1')\n"
        "assert claimed_trajectory_directory(td); prog.register_claim_design(t1, 'design_done_1')\n"
        "append_campaign_metrics(stage_table(proj, TRAJECTORY_STAGE), {'design': 'design_done_1', 'trajectory': 1, 'length': 80}); os._exit(137)\n"
    )
    assert subprocess.run([sys.executable, "-c", crash_done, str(p_done)], cwd=str(p_done), capture_output=True).returncode == 137
    prog_done = CampaignProgress(str(p_done), requested_designs=1, max_trajectories=2)
    assert prog_done.campaign_status() == (0, 1) and os.path.isdir(done_dir)


def test_unreadable_state_rebuilds_and_concurrent_acceptance_race(tmp_path):
    from bindcraft.campaign_output import (
        CampaignProgress, RANK_STAGE, TRAJECTORY_STAGE, accepted_table,
        append_campaign_metrics, claimed_trajectory_directory, read_metric_rows, stage_folder, stage_table,
    )

    p_rb = tmp_path / "rebuild"
    p_rb.mkdir()
    csv_path = stage_table(str(p_rb), TRAJECTORY_STAGE)
    append_campaign_metrics(csv_path, {"design": "d2", "trajectory": 2, "length": 80})
    append_campaign_metrics(csv_path, {"design": "d5", "trajectory": 5, "length": 80})
    (p_rb / ".campaign_state.json").write_text("{corrupt json")
    sibling_dir = os.path.join(stage_folder(str(p_rb), TRAJECTORY_STAGE), "d6_sibling")
    assert claimed_trajectory_directory(sibling_dir)
    prog = CampaignProgress(str(p_rb), requested_designs=1, max_trajectories=4)
    assert prog.campaign_status() == (0, 2)
    t_next, _ = prog.claim_trajectory()
    assert t_next == 6 and not claimed_trajectory_directory(sibling_dir)
    prog.finish_trajectory(t_next, committed=False)
    assert os.path.isdir(sibling_dir) and prog.campaign_status() == (0, 2)

    p_race = tmp_path / "race"
    rank_dir = stage_folder(str(p_race), RANK_STAGE)
    os.makedirs(rank_dir, exist_ok=True)
    barrier = p_race / "go.flag"
    worker = (
        "import os, sys, time; from pathlib import Path\n"
        "from bindcraft.campaign_output import CampaignProgress, RANK_STAGE, stage_folder\n"
        "proj, idx, b = sys.argv[1], int(sys.argv[2]), sys.argv[3]\n"
        "prog = CampaignProgress(proj, requested_designs=1, max_trajectories=10)\n"
        "while not os.path.exists(b): time.sleep(0.01)\n"
        "d = f'race_design_{idx}'; cif = os.path.join(stage_folder(proj, RANK_STAGE), f'{d}.cif')\n"
        "Path(cif).write_text('data_model\\n')\n"
        "res = prog.commit_accepted_design({'design': d, 'i_pDAE': 0.8 + 0.01 * idx, 'Binder_Sequence': 'AAA'})\n"
        "if res is None: os.unlink(cif); print('LOST')\n"
        "else: print(f'WON:{res}')\n"
    )
    p0 = subprocess.Popen([sys.executable, "-c", worker, str(p_race), "0", str(barrier)], cwd=str(p_race), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    p1 = subprocess.Popen([sys.executable, "-c", worker, str(p_race), "1", str(barrier)], cwd=str(p_race), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    time.sleep(0.15)
    barrier.write_text("go")
    out0, err0 = p0.communicate(timeout=15)
    out1, err1 = p1.communicate(timeout=15)
    assert p0.returncode == 0 and p1.returncode == 0, (err0, err1)
    assert sorted([out0.strip(), out1.strip()]) == ["LOST", "WON:1"]
    rows = read_metric_rows(accepted_table(str(p_race)))
    assert len(rows) == 1 and [p.stem for p in Path(rank_dir).glob("*.cif")] == [rows[0]["design"]]


def test_flock_no_deadlock_idempotent_completion_and_fd_hygiene(tmp_path, monkeypatch):
    from bindcraft import campaign_output as co

    p_dead = tmp_path / "dead"
    p_dead.mkdir()
    child = (
        "import sys; from bindcraft.campaign_output import CampaignProgress, claim_redesigned_sequence\n"
        "p = sys.argv[1]; prog = CampaignProgress(p, requested_designs=1, max_trajectories=2)\n"
        "assert prog.claim_trajectory()[0] == 1 and claim_redesigned_sequence(p, 'ACDEFGHIK') is False\n"
    )
    assert subprocess.run([sys.executable, "-c", child, str(p_dead)], cwd=str(p_dead), capture_output=True, timeout=15).returncode == 0
    prog = co.CampaignProgress(str(p_dead), requested_designs=1, max_trajectories=2)
    t2, _ = prog.claim_trajectory()
    assert t2 == 2
    prog.finish_trajectory(t2, committed=False)

    p_idem = tmp_path / "idem"
    p_idem.mkdir()
    owner = co.CampaignProgress(str(p_idem), requested_designs=2, max_trajectories=2)
    t1, _ = owner.claim_trajectory()
    owner.register_claim_design(t1, "d1")
    intruder = co.CampaignProgress(str(p_idem), requested_designs=2, max_trajectories=2)
    intruder.finish_trajectory(t1, committed=True)
    assert intruder.campaign_status() == (0, 0)
    co.append_campaign_metrics(co.stage_table(str(p_idem), co.TRAJECTORY_STAGE), {"design": "d1", "trajectory": 1, "length": 80})
    (p_idem / ".campaign_state.json").write_text("{broken")
    assert intruder.campaign_status() == (0, 1)
    owner.finish_trajectory(t1, committed=True)
    assert owner.campaign_status() == (0, 1)

    p_fail = tmp_path / "fail_claim"
    p_fail.mkdir()
    prog_fail = co.CampaignProgress(str(p_fail), requested_designs=1, max_trajectories=1)
    real_replace = co.os.replace
    monkeypatch.setattr(co.os, "replace", lambda s, d: (_ for _ in ()).throw(OSError("simulated disk full")) if str(d).endswith(".campaign_state.json") else real_replace(s, d))
    with pytest.raises(OSError, match="simulated disk full"):
        prog_fail.claim_trajectory()
    monkeypatch.setattr(co.os, "replace", real_replace)
    assert prog_fail._active_tokens == {}
    t_ok, _ = prog_fail.claim_trajectory()
    assert t_ok == 1
    prog_fail.finish_trajectory(t_ok, committed=False)
    assert co.claim_redesigned_sequence(str(p_fail), "SEQ_0") is False
    co.record_redesigned_sequence(str(p_fail), "SEQ_0")
    assert os.path.realpath(str(p_fail)) not in co._PROCESS_SEQ_LOCKS


def test_canonical_metadata_precedence_and_atomic_cif_write(tmp_path, monkeypatch):
    import jax.numpy as jnp
    from bindcraft.campaign_output import read_campaign_metadata_record, read_campaign_metadata_settings, write_campaign_metadata
    from bindcraft.protein import ATOM_INDEX, Protein, write_structure

    ckpt = tmp_path / "fake_af2_weights.npz"
    ckpt.write_bytes(b"NOT_HASHED_BYTES" * 64)
    real_sha = hashlib.sha256
    chunks: list[bytes] = []
    monkeypatch.setattr(hashlib, "sha256", lambda d=b"", *a, **kw: (chunks.append(bytes(d)) if d else None, real_sha(d, *a, **kw))[1])
    sf = tmp_path / "settings.json"
    sf.write_text("{}")

    write_campaign_metadata(str(tmp_path), {"project_folder": str(tmp_path), "early_exit": "off"}, str(sf), (str(ckpt),))
    assert not any(b"NOT_HASHED_BYTES" in c for c in chunks)
    leg = tmp_path / "campaign_metadata_deadbeef.json"
    leg.write_text(json.dumps({"settings": {"early_exit": "legacy"}}))
    os.utime(leg, (time.time() + 3600, time.time() + 3600))
    assert read_campaign_metadata_settings(str(tmp_path))["early_exit"] == "off"
    write_campaign_metadata(str(tmp_path), {"project_folder": str(tmp_path), "early_exit": "safe"}, str(sf), (str(ckpt),))
    rec_b = read_campaign_metadata_record(str(tmp_path))
    assert rec_b["settings"]["early_exit"] == "safe" and rec_b["original_settings"]["early_exit"] == "off"
    write_campaign_metadata(str(tmp_path), {"project_folder": str(tmp_path), "early_exit": "off"}, str(sf), (str(ckpt),))
    assert "original_settings" not in read_campaign_metadata_record(str(tmp_path))

    atoms = jnp.zeros((3, 37, 3), dtype=jnp.float32).at[:, ATOM_INDEX["N"], 0].set(jnp.array([0.0, 3.8, 7.6])).at[:, ATOM_INDEX["CA"], 0].set(jnp.array([1.4, 5.2, 9.0])).at[:, ATOM_INDEX["C"], 0].set(jnp.array([2.8, 6.6, 10.4]))
    mask = jnp.zeros((3, 37), dtype=bool).at[:, ATOM_INDEX["N"]].set(True).at[:, ATOM_INDEX["CA"]].set(True).at[:, ATOM_INDEX["C"]].set(True)
    prot = Protein(sequence=jnp.eye(20, dtype=jnp.float32)[:3], atoms=atoms, atom_mask=mask, residue_index=jnp.array([1, 2, 3], dtype=jnp.int32), flags=jnp.zeros((3,), dtype=jnp.int32))
    out = tmp_path / "out.cif"
    write_structure({"binder_0": prot}, str(out))
    assert out.is_file() and out.stat().st_size > 0 and not list(tmp_path.glob("*.partial"))


def _make_stub_af2_model():
    import jax
    from bindcraft import af2
    from bindcraft.prediction import CompiledModelCache

    m = object.__new__(af2.AlphaFoldDesignModel)
    m.presets = ("model_1_multimer_v3",)
    m.models = ("model_1_multimer_v3",)
    m.model_families = {"model_1_multimer_v3": ("multimer",)}
    m.model_family_models = {("multimer",): "model_1_multimer_v3"}
    m.model_parameters = {"model_1_multimer_v3": {}}
    m._param_tree_sigs = {"model_1_multimer_v3": (jax.tree_util.tree_structure({}), ())}
    m.fast_kernels, m.is_validation, m.use_cueq, m.use_remat, m.dropout = True, False, False, True, True
    m.attention_backend = m.requested_attention_backend = "chunked"
    m.subbatch_size, m.length_bucket_size, m.target_pad_length = "auto", 32, 0
    m.multi_chain_binders, m.num_recycle, m.target_flexibility = (), 0, 0.0
    m.large_complex_initialization, m.cyclic_offset_mode, m.amino_acid_bias, m._cpu_key_device = False, "direction", None, None
    m._key = m._compile_key = jax.random.PRNGKey(0)
    m._state_lock, m._shape_compile_locks, m._post_first_gradient_hook, m._tls = threading.Lock(), {}, None, threading.local()
    m.alphafold_runners = {}
    m.prediction_compile_cache, m.prediction_executables = CompiledModelCache(4), CompiledModelCache(4)
    m.gradient_compile_cache = af2._GradientCompileCache(4, on_evict=m._invalidate_grad_compile_key)
    m._compiled_grad_exec_keys = CompiledModelCache(16)
    m._grad_static_pack_cache, m._pred_static_pack_cache = OrderedDict(), OrderedDict()
    m.shape_attention_backend, m.shape_subbatch_size, m.prediction_shape_subbatch = {}, {}, {}
    m.executed_lengths = set()
    m.last_attention_backend, m.last_subbatch_size = "chunked", None
    return m


def test_compile_only_distinguishes_argument_dtypes(tmp_path, monkeypatch):
    import jax
    import jax.numpy as jnp
    from bindcraft.prediction import CompiledModelCache
    from bindcraft.protein import ATOM_INDEX, Protein

    cache_dir = tmp_path / "xla_cache"
    cache_dir.mkdir()
    monkeypatch.setenv("JAX_COMPILATION_CACHE_DIR", str(cache_dir))
    m = _make_stub_af2_model()
    m.presets = m.models = ("model_1_ptm",)
    m.model_families = {"model_1_ptm": ("monomer", "ptm", False)}
    m.model_parameters = {"model_1_ptm": {"w": jnp.ones((1,), dtype=jnp.float32)}}
    m._param_tree_sigs = {"model_1_ptm": (("w",), ((1,), "float32"))}
    m.prediction_compile_cache, m.prediction_executables = CompiledModelCache(8), CompiledModelCache(8)
    m.key = m._compile_key = jax.random.PRNGKey(0)
    calls = []

    class _FakeJit:
        def lower(self, *args):
            return SimpleNamespace(compile=lambda: (calls.append(1), lambda *a: (a[3], a[4], {}))[1])

    m._compiled_complex_prediction = lambda *a, **kw: _FakeJit()

    def _p(dt):
        return Protein(
            sequence=jnp.zeros((8, 20), dtype=dt), atoms=jnp.zeros((8, len(ATOM_INDEX), 3), dtype=dt),
            atom_mask=jnp.ones((8, len(ATOM_INDEX)), dtype=bool), flags=jnp.zeros((8,), dtype=jnp.uint8),
            residue_index=jnp.arange(8, dtype=jnp.int32),
        )

    m.predict({"complex": {"binder": _p(jnp.float16)}}, model="model_1_ptm", compile_only=True)
    m.predict({"complex": {"binder": _p(jnp.float16)}}, model="model_1_ptm", compile_only=True)
    assert len(calls) == 1
    m.predict({"complex": {"binder": _p(jnp.float32)}}, model="model_1_ptm", compile_only=True)
    assert len(calls) == 2 and not list(cache_dir.glob(".tc2_shape_*.ok"))


def test_unified_grad_identity_lock_digest_and_lru_fence(tmp_path, monkeypatch):
    import jax
    import jax.numpy as jnp
    from bindcraft import af2
    from bindcraft.loss import DesignLoss, plddt_loss
    from bindcraft.protein import ATOM_INDEX, Protein, ResidueFlags

    for k in ("BC2_REMAT_POLICY", "BC2_CUDA_REMAT_MODE", "BC2_CUDA_REMAT_TAIL_BLOCKS"):
        monkeypatch.delenv(k, raising=False)
    model = _make_stub_af2_model()
    loss_a = {"l1": DesignLoss(lambda *a, **kw: jnp.asarray(0.0), 1.0, frozenset({"state_0"}))}
    loss_b = {"l1": DesignLoss(lambda *a, **kw: jnp.asarray(0.0), 1.0, frozenset({"state_1"}))}
    shapes = (("state_0", ("binder", "target_state_0"), (64, 448)),)
    k_base = model._grad_compile_cache_key(("multimer",), shapes, (), loss_a, "chunked", None, num_recycle=1, target_flexibility=0.0, large_complex_initialization=False)
    k_req = model._grad_compile_cache_key(("multimer",), shapes, (), loss_b, "chunked", None, num_recycle=1, target_flexibility=0.0, large_complex_initialization=False)
    k_be = model._grad_compile_cache_key(("multimer",), shapes, (), loss_a, "stock", None, num_recycle=1, target_flexibility=0.0, large_complex_initialization=False)
    k_sb = model._grad_compile_cache_key(("multimer",), shapes, (), loss_a, "chunked", 256, num_recycle=1, target_flexibility=0.0, large_complex_initialization=False)
    assert len({k_base, k_req, k_be, k_sb}) == 4

    script = (
        "import functools, json; from bindcraft import af2; from bindcraft.loss import DesignLoss, plddt_loss\n"
        "m = object.__new__(af2.AlphaFoldDesignModel)\n"
        "loss = {'p': DesignLoss(functools.partial(plddt_loss, prediction_state='complex', chain='binder'), 1.0, frozenset({'a','b'}))}\n"
        "sig = (('multimer',), (('state_0', ('binder',), (32,)),), (), (), 0, 0.0, False, True, False, (True, None, None, None, None, None), False)\n"
        "arg_a = ('p', 't', (((32, 20), 'float32', False, None),))\n"
        f"d = {str(tmp_path)!r}\n"
        "print(json.dumps({'a': af2._compile_lock_path(d, m._grad_compile_lock_key(sig, loss, 'chunked', None, arg_a)),"
        " 'b': af2._compile_lock_path(d, m._grad_compile_lock_key(sig, loss, 'stock', None, arg_a))}))\n"
    )
    out1 = json.loads(subprocess.check_output([sys.executable, "-c", script], env={**os.environ, "PYTHONHASHSEED": "11", "JAX_PLATFORMS": "cpu"}, text=True))
    out2 = json.loads(subprocess.check_output([sys.executable, "-c", script], env={**os.environ, "PYTHONHASHSEED": "97", "JAX_PLATFORMS": "cpu"}, text=True))
    assert out1 == out2 and out1["a"] != out1["b"]

    # Stale in-flight executable finishing after LRU eviction must NOT fence replacement.
    def _runner(config, **kw):
        def _apply(params, key, inputs):
            L = inputs["aatype"].shape[0]
            return {"structure_module": {"final_atom_positions": jnp.zeros((L, 37, 3)), "final_atom_mask": jnp.ones((L, 37), dtype=bool)}, "predicted_lddt": {"logits": inputs["target_feat"][:, :1] * jnp.linspace(-2.0, 2.0, 50)}}
        return SimpleNamespace(config=config, apply=_apply)

    monkeypatch.setattr(af2.af_model, "RunModel", _runner)
    monkeypatch.setattr(af2.af_data, "get_model_haiku_params", lambda **kw: {})
    dm = af2.AlphaFoldDesignModel("model_1_multimer_v3", data_dir="fixture-only", max_cache_size=1, num_recycle=0, dropout=False, length_bucket_size=4, attention_backend="chunked", subbatch_size=None)
    rng = np.random.default_rng(31)
    binder = Protein(
        sequence=jnp.asarray(rng.normal(size=(5, 20)), dtype=jnp.float16),
        atoms=jnp.asarray(rng.normal(size=(5, len(ATOM_INDEX), 3)), dtype=jnp.float16),
        atom_mask=jnp.ones((5, len(ATOM_INDEX)), dtype=bool),
        flags=jnp.full((5,), int(ResidueFlags.DESIGN), dtype=jnp.uint8),
        residue_index=jnp.arange(1, 6, dtype=jnp.int32),
    )
    states = {"complex": {"binder": binder}}
    la = {"la": DesignLoss(functools.partial(plddt_loss, prediction_state="complex", chain="binder"), 1.0, frozenset({"complex"}))}
    lb = {"lb": DesignLoss(functools.partial(plddt_loss, prediction_state="complex", chain="binder"), 1.0, frozenset({"complex"}))}
    entered, release, fences, errs = threading.Event(), threading.Event(), [], []
    orig_block, orig_compile = jax.block_until_ready, dm._compiled_sequence_gradients
    cnt = {"n": 0}

    def _wrap(m_name, c_s, r_s, losses, be, sb, **kw):
        real_fn = orig_compile(m_name, c_s, r_s, losses, be, sb, **kw)
        if "la" not in losses:
            return real_fn
        idx = cnt["n"]; cnt["n"] += 1
        if idx == 0:
            class _SlowOld:
                def lower(self, *a): return real_fn.lower(*a)
                def __call__(self, *a):
                    entered.set()
                    assert release.wait(timeout=5.0)
                    return real_fn(*a)
            return _SlowOld()
        return real_fn

    monkeypatch.setattr(dm, "_compiled_sequence_gradients", _wrap)
    monkeypatch.setattr(jax, "block_until_ready", lambda x: (fences.append(1), orig_block(x))[1])

    def _run():
        try:
            dm.sequence_gradients(states, la, model="model_1_multimer_v3")
        except BaseException as exc:
            errs.append(exc)

    th = threading.Thread(target=_run)
    th.start()
    assert entered.wait(timeout=5.0)
    dm.sequence_gradients(states, lb, model="model_1_multimer_v3")
    dm.sequence_gradients(states, la, model="model_1_multimer_v3", compile_only=True)
    assert len(fences) == 1
    release.set()
    th.join(timeout=5.0)
    assert not errs and len(fences) == 2 and len(dm.executed_lengths) == 0
    dm.sequence_gradients(states, la, model="model_1_multimer_v3")
    assert len(fences) == 3 and len(dm.executed_lengths) == 1


def test_cli_propagates_runtime_value_and_os_errors_but_refuses_preflight(tmp_path, monkeypatch, capsys):
    from bindcraft import campaign, cli
    from bindcraft.preflight import CampaignPreflightError

    sf = tmp_path / "req.json"
    sf.write_text("{}")
    monkeypatch.setattr(cli, "use_campaign_compile_cache", lambda *a, **kw: None)
    monkeypatch.setattr(cli, "_cli_tpu_chip_plan", lambda *a, **kw: ([], None))

    def _boom_val(*a, **kw):
        raise ValueError("too many values to unpack (expected 2)")

    monkeypatch.setattr(campaign, "launch_campaign", _boom_val)
    with pytest.raises(ValueError, match="too many values to unpack"):
        cli.design(str(sf))
    assert "campaign refused:" not in capsys.readouterr().err

    def _boom_os(*a, **kw):
        raise OSError("unexpected runtime io error")

    monkeypatch.setattr(campaign, "warmup_campaign", _boom_os)
    with pytest.raises(OSError, match="unexpected runtime io error"):
        cli.warmup(str(sf))
    assert "warmup refused:" not in capsys.readouterr().err

    def _refuse(*a, **kw):
        raise CampaignPreflightError("bad setting")

    monkeypatch.setattr(campaign, "launch_campaign", _refuse)
    with pytest.raises(SystemExit) as exc:
        cli.design(str(sf))
    assert exc.value.code == 2
    assert "campaign refused:\nbad setting" in capsys.readouterr().err


def test_design_gpu_note_reports_metal_and_tpu_without_false_cpu_warning(monkeypatch):
    import importlib.util
    from bindcraft import _engine, design_workers

    spec = importlib.util.spec_from_file_location("tc2_root_launcher", Path(__file__).resolve().parents[1] / "bindcraft.py")
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)

    monkeypatch.setattr(design_workers, "visible_design_gpus", lambda: [])
    monkeypatch.setattr(_engine, "metal_requested", lambda: True)
    monkeypatch.setattr(_engine, "tpu_requested", lambda *a, **kw: False)
    monkeypatch.setattr(launcher, "_apple_silicon_chip_name", lambda: "Apple M5 Max")
    note_metal = launcher.design_gpu_note()
    assert "Apple Silicon Metal GPU visible (Apple M5 Max)" in note_metal
    assert "no GPU visible" not in note_metal

    monkeypatch.setattr(_engine, "metal_requested", lambda: False)
    monkeypatch.setattr(_engine, "tpu_requested", lambda *a, **kw: True)
    monkeypatch.setattr(design_workers, "visible_design_tpus", lambda: ["0", "1", "2", "3"])
    note_tpu = launcher.design_gpu_note()
    assert "4 Cloud TPU chips visible" in note_tpu
    assert "no GPU visible" not in note_tpu


def test_lazy_matplotlib_and_metal_experimental_log_filter(monkeypatch):
    import ast
    import logging
    import subprocess
    import sys
    from bindcraft import _engine

    root = Path(__file__).resolve().parents[1]
    tree = ast.parse((root / "bindcraft" / "trajectory_output.py").read_text())
    top_level_imports = [
        node for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
        and (
            (isinstance(node, ast.Import) and any(a.name.startswith("matplotlib") for a in node.names))
            or (isinstance(node, ast.ImportFrom) and (node.module or "").startswith("matplotlib"))
        )
    ]
    assert not top_level_imports, "trajectory_output.py must not import matplotlib at module top level"
    code = (
        "import sys; "
        "import bindcraft.campaign, bindcraft.trajectory_output; "
        "assert 'matplotlib.pyplot' not in sys.modules, 'matplotlib.pyplot eagerly imported'"
    )
    subprocess.run([sys.executable, "-c", code], cwd=root, env=dict(os.environ, JAX_PLATFORMS="cpu", PYTHONPATH=str(root)), check=True)

    logger = logging.getLogger("jax._src.xla_bridge")
    saved_filters = list(logger.filters)
    try:
        logger.filters[:] = [f for f in logger.filters if not isinstance(f, _engine._MetalExperimentalLogFilter)]
        monkeypatch.delenv("TC2_VERBOSE_JAX", raising=False)
        monkeypatch.delenv("AFM_VERBOSE", raising=False)
        monkeypatch.setattr(_engine, "metal_requested", lambda: True)
        _engine._install_metal_experimental_log_filter()
        metal_filters = [f for f in logger.filters if isinstance(f, _engine._MetalExperimentalLogFilter)]
        assert len(metal_filters) == 1
        rec_exp = logging.LogRecord("jax._src.xla_bridge", logging.WARNING, __file__, 1, "Platform 'metal' is experimental and not all JAX functionality may be correctly supported!", (), None)
        rec_real = logging.LogRecord("jax._src.xla_bridge", logging.WARNING, __file__, 1, "Real PJRT failure", (), None)
        assert metal_filters[0].filter(rec_exp) is False
        assert metal_filters[0].filter(rec_real) is True
        # Verbose opt-out skips installing filter
        logger.filters[:] = [f for f in logger.filters if not isinstance(f, _engine._MetalExperimentalLogFilter)]
        monkeypatch.setenv("TC2_VERBOSE_JAX", "1")
        _engine._install_metal_experimental_log_filter()
        assert not any(isinstance(f, _engine._MetalExperimentalLogFilter) for f in logger.filters)
    finally:
        logger.filters[:] = saved_filters


def test_startup_log_dedup_and_implicit_early_exit_bypass(tmp_path):
    from bindcraft.campaign_log import VERSION, campaign_header, campaign_metadata_written

    meta_line = campaign_metadata_written(VERSION, "/tmp/req.json", str(tmp_path / "campaign_metadata.json"))
    assert VERSION not in meta_line
    assert str(tmp_path) not in meta_line
    assert "campaign_metadata.json" in meta_line

    # Implicit default early_exit ('safe') bypassed due to relaxed min_iptm_final=0.6 should stay quiet
    settings = {
        "project_folder": str(tmp_path),
        "modality": "VHH",
        "early_exit": "safe",
        "min_iptm_final": 0.6,
        "filters": {"i_pTM": {"threshold": 0.6, "higher": True}},
    }
    chain_residues = {"PDL1": {"target_A": 115, "binder_B": 120}}
    lines_implicit = campaign_header("pdl1_vhh", settings, chain_residues, {"plddt": 0.1})
    assert lines_implicit[0] == VERSION
    assert not any(line.startswith("early_exit ") for line in lines_implicit)

    lines_explicit = campaign_header("pdl1_vhh", settings, chain_residues, {"plddt": 0.1}, early_exit_explicit=True)
    assert any(line.startswith("early_exit safe requested, bypassed") for line in lines_explicit)
