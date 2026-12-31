# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Unit tests for the vendored Mol-1 TPU JAX + Pallas Mosaic backend and runtime wiring."""
from __future__ import annotations

import io
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from bindcraft import _mol1, _mol1_inputs, cli as bc_cli, design_workers, mol1_rank
from bindcraft._engine import tpu as tpu_platform
from bindcraft._mol1_tpu import cli as mol1_cli
from bindcraft._mol1_tpu import scoring as mol1_scoring
from bindcraft._mol1_tpu import weights as mol1_weights


class TestMol1TpuWeights(unittest.TestCase):
    def test_dequantize_int8_row_blocks_exact(self) -> None:
        codes = np.array([[10, -20, 30, 40], [5, -10, 15, -20], [1, 2, 3, 4]], dtype=np.int8)
        scales = np.array([[0.5, 0.25, 0.1, 2.0], [1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
        out = mol1_weights._dequantize_int8(codes.tobytes(), (3, 4), scales)
        expected = np.vstack([
            codes[:2].astype(np.float32) * scales[0],
            codes[2:].astype(np.float32) * scales[1],
        ])
        np.testing.assert_allclose(out, expected, rtol=0.0, atol=1e-7)

    def test_blob_stream_roundtrip(self) -> None:
        buf = io.BytesIO()
        scope, name, dtype = b"diffuser/evoformer", b"test_w", b"float32"
        arr = np.array([[1.5, -2.5], [3.0, 4.0]], dtype=np.float32)
        payload = arr.tobytes()
        buf.write(struct.pack("<4iI", len(scope), len(name), len(dtype), 2, len(payload)))
        buf.write(scope + name + dtype + struct.pack("<2i", 2, 2) + payload)
        buf.seek(0)
        recs = list(mol1_weights._read_records_from_stream(buf))
        self.assertEqual(len(recs), 1)
        full_name, dt, shape, raw = recs[0]
        self.assertEqual((full_name, dt, shape), ("diffuser/evoformer/test_w", "float32", (2, 2)))
        np.testing.assert_array_equal(np.frombuffer(raw, dtype=np.float32).reshape(shape), arr)


class TestMol1TpuScoring(unittest.TestCase):
    def test_has_clash_chain_pairs_rules(self) -> None:
        atoms = [
            mol1_scoring.ScoreAtom(i, "A", "ALA", nm, nm[0], "ALA", 1, " ", False, 1)
            for i, nm in enumerate(("N", "CA", "C"))
        ] + [
            mol1_scoring.ScoreAtom(3 + i, "B", "ALA", nm, nm[0], "ALA", 1, " ", False, 1)
            for i, nm in enumerate(("N", "CA", "C"))
        ]
        chains = mol1_scoring.build_score_chains(atoms)
        self.assertEqual(len(chains), 2)
        self.assertTrue(all(c.polymer for c in chains))
        far = np.array([[0, 0, 0], [1.5, 0, 0], [3.0, 0, 0], [10, 0, 0], [11.5, 0, 0], [13.0, 0, 0]], dtype=np.float32)
        self.assertFalse(mol1_scoring.has_clash_chain_pairs(atoms, chains, far))
        clashing = np.array([[0, 0, 0], [1.5, 0, 0], [3.0, 0, 0], [0.2, 0, 0], [1.6, 0, 0], [10.0, 0, 0]], dtype=np.float32)
        self.assertTrue(mol1_scoring.has_clash_chain_pairs(atoms, chains, clashing))
        self.assertFalse(mol1_scoring.has_clash_chain_pairs(atoms[:3], chains[:1], clashing[:3]))

    def test_rebuild_cterminal_oxygens_reflects_across_c_ca(self) -> None:
        atoms = [
            mol1_scoring.ScoreAtom(0, "A", "ALA", "CA", "C", "ALA", 1, " ", False, 1),
            mol1_scoring.ScoreAtom(1, "A", "ALA", "C", "C", "ALA", 1, " ", False, 1),
            mol1_scoring.ScoreAtom(2, "A", "ALA", "O", "O", "ALA", 1, " ", False, 1),
            mol1_scoring.ScoreAtom(3, "A", "ALA", "OXT", "O", "ALA", 1, " ", False, 1),
        ]
        chains = mol1_scoring.build_score_chains(atoms)
        coords = np.array([[1.5, 0.0, 0.0], [0.0, 0.0, 0.0], [-0.6, 1.0, 0.0], [-2.0, 5.0, 0.0]], dtype=np.float32)
        repaired = mol1_scoring.rebuild_cterminal_oxygens(atoms, chains, coords)
        np.testing.assert_allclose(repaired[2], [-0.6, 1.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(repaired[3], [-0.6, -1.0, 0.0], atol=1e-6)

    def test_write_cif_and_summary_parsed_by_turbocraft2_mol1(self) -> None:
        dense, n_tok = 24, 6
        atoms = []
        for t in range(n_tok):
            ch = "A" if t < 3 else "B"
            seq = (t % 3) + 1
            for k, (nm, el) in enumerate((("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O"))):
                atoms.append(mol1_scoring.ScoreAtom(t * dense + k, ch, "ALA", nm, el, "ALA", seq, " ", False, 1))
        chains = mol1_scoring.build_score_chains(atoms)
        coords = np.zeros((n_tok * dense, 3), dtype=np.float32)
        for idx, a in enumerate(atoms):
            coords[a.slot] = [float(idx * 2.0), float((idx % 3) * 1.5), 0.0]
        plddt = np.full((n_tok * dense,), 91.25, dtype=np.float32)
        pae = np.full((n_tok, n_tok), 2.5, dtype=np.float32)
        tm_global = np.full((n_tok, n_tok), 0.85, dtype=np.float32)
        tm_chain = np.full((n_tok, n_tok), 0.82, dtype=np.float32)
        contact = np.full((n_tok, n_tok), 0.4, dtype=np.float32)
        asym = np.array([1, 1, 1, 2, 2, 2], dtype=np.int32)
        seq_mask = np.ones((n_tok,), dtype=np.float32)
        pred_mask = np.zeros((n_tok * dense,), dtype=np.float32)
        for a in atoms:
            pred_mask[a.slot] = 1.0
        layout, _tmg, _tmc = mol1_scoring.build_tm_tables(asym, seq_mask)
        frame_mask = np.ones((n_tok,), dtype=bool)
        sc = mol1_scoring.score_sample(
            coords=coords, plddt=plddt, pae=pae, tm_global=tm_global, tm_chain=tm_chain,
            contact_probs=contact, layout=layout, frame_mask=frame_mask, seq_mask=seq_mask,
            asym_global=asym, pred_atom_mask=pred_mask, atoms=atoms, chains=chains,
        )
        self.assertAlmostEqual(sc["ptm"], 0.85, places=5)
        self.assertAlmostEqual(sc["iptm"], 0.85, places=5)
        self.assertFalse(sc["has_clash"])
        meta = {"batch.tokens": float(n_tok), "batch.dense": float(dense)}
        tensors = {"batch.asymId": asym, "batch.outputAsymId": asym, "batch.residueIndex": np.array([1, 2, 3, 1, 2, 3], dtype=np.int32)}
        with tempfile.TemporaryDirectory() as td:
            out_cif = Path(td) / "design_0.cif"
            order = mol1_scoring.write_structure(out_cif, coords, plddt, atoms, chains, [])
            mol1_scoring.write_confidences(
                out_cif, order, meta=meta, tensors=tensors, layout=layout,
                frame_mask=frame_mask, chain_names=["A", "B"], scores=sc,
            )
            parsed_chains = _mol1_inputs.read_structure_chains(str(out_cif))
            self.assertEqual([(cid, ch.sequence) for cid, ch in parsed_chains.items()], [("A", "AAA"), ("B", "AAA")])
            top_path, sample_paths = _mol1._discover_sample_summary_paths(str(out_cif), samples=1, seed=42)
            self.assertIsNotNone(top_path)
            self.assertEqual(len(sample_paths), 1)
            parsed = _mol1.parse_single_summary_confidences(json.loads(Path(sample_paths[0]).read_text()), (0,), (1,), (3,))
            self.assertEqual(parsed["has_clash"], 0)
            self.assertAlmostEqual(float(parsed["ptm"]), 0.85, places=3)
            self.assertAlmostEqual(float(parsed["i_ptm"]), 0.82, places=3)
            self.assertAlmostEqual(float(parsed["ranking_score"]), 0.85, places=3)


class TestMol1TpuCli(unittest.TestCase):
    def test_resolve_job_seeds_honors_job_json_and_cli_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            job_path = Path(td) / "job.json"
            job_path.write_text(json.dumps({"name": "demo", "modelSeeds": [101, 202]}), encoding="utf-8")

            cfg_job = mol1_cli._parse_job_flags(["--model=mol1", f"--job={job_path}"])
            self.assertEqual(mol1_cli._resolve_job_seeds(cfg_job), [101, 202])

            cfg_seed = mol1_cli._parse_job_flags(["--model=mol1", f"--job={job_path}", "--seed=7"])
            self.assertEqual(mol1_cli._resolve_job_seeds(cfg_seed), [7])

            cfg_default_seed_explicit = mol1_cli._parse_job_flags(["--model=mol1", f"--job={job_path}", "--seed=42"])
            self.assertEqual(mol1_cli._resolve_job_seeds(cfg_default_seed_explicit), [42])

            cfg_seeds = mol1_cli._parse_job_flags(["--model=mol1", f"--job={job_path}", "--seeds=9,11"])
            self.assertEqual(mol1_cli._resolve_job_seeds(cfg_seeds), [9, 11])

            cfg_default = mol1_cli._parse_job_flags(["--model=mol1", "--sequence=AAA"])
            self.assertEqual(mol1_cli._resolve_job_seeds(cfg_default), [int(cfg_default["seed"])])


class TestMol1TpuRuntimeWiring(unittest.TestCase):
    def test_is_tpu_mol1_target_passes_none_for_vfio_and_isolates_explicit_env(self) -> None:
        seen_args: list[object] = []

        def _fake_tpu_requested(env=None):
            seen_args.append(env)
            return env is None

        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(tpu_platform, "tpu_requested", side_effect=_fake_tpu_requested):
            self.assertTrue(_mol1.is_tpu_mol1_target())
            self.assertFalse(_mol1.is_tpu_mol1_target({}))
            self.assertEqual(seen_args, [None, {}])

        # Simulate device-only discovery without environment markers.
        with (
            mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}, clear=True),
            mock.patch.object(tpu_platform, "tpu_requested", side_effect=lambda env=None: env is None),
        ):
            self.assertTrue(_mol1.is_tpu_mol1_target())
            self.assertFalse(_mol1.is_tpu_mol1_target({}))
            env_vfio = _mol1._prepare_mol1_subprocess_env("2")
        self.assertNotIn("CUDA_VISIBLE_DEVICES", env_vfio)
        self.assertEqual(env_vfio["TPU_VISIBLE_CHIPS"], "2")

        with (
            mock.patch.dict(os.environ, {"JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": "0"}, clear=True),
            mock.patch.object(tpu_platform, "tpu_requested", side_effect=lambda env=None: env is None),
        ):
            env = _mol1._prepare_mol1_subprocess_env("2")
        self.assertNotIn("CUDA_VISIBLE_DEVICES", env)
        self.assertEqual(env["JAX_PLATFORMS"], "tpu")
        self.assertEqual(env["TPU_VISIBLE_CHIPS"], "2")

    def test_standalone_cpu_parent_discovers_vfio_chips_for_rank_workers(self) -> None:
        parent = {"JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": "0"}
        with (
            mock.patch.dict(os.environ, parent, clear=True),
            mock.patch.object(tpu_platform, "discover_tpu_chips", return_value=["4", "5", "6", "7"]),
            mock.patch.object(tpu_platform, "tpu_present", side_effect=lambda env=None: env is None),
        ):
            self.assertTrue(_mol1.is_tpu_mol1_target())
            self.assertFalse(_mol1.is_tpu_mol1_target(parent))
            self.assertEqual(tpu_platform.visible_tpu_chips(), [])
            self.assertEqual(mol1_rank._parse_gpu_devices(), ["4", "5", "6", "7"])
            self.assertEqual(mol1_rank._parse_gpu_devices("1,3"), ["5", "7"])
            child = _mol1._prepare_mol1_subprocess_env("5")
            self.assertEqual(child["JAX_PLATFORMS"], "tpu")
            self.assertEqual(child["TPU_VISIBLE_CHIPS"], "5")
            self.assertEqual(child["TPU_CHIPS_PER_HOST_BOUNDS"], "1,1,1")
            self.assertNotIn("CUDA_VISIBLE_DEVICES", child)
            self.assertEqual(dict(os.environ), parent)

    def test_cpu_platform_name_and_tpu_metadata_without_parent_markers(self) -> None:
        for key in ("JAX_PLATFORMS", "JAX_PLATFORM_NAME"):
            parent = {key: "cpu", "TPU_ACCELERATOR_TYPE": "v6e-4"}
            with (
                self.subTest(key=key),
                mock.patch.dict(os.environ, parent, clear=True),
                mock.patch.object(tpu_platform, "discover_tpu_chips", return_value=["0", "1", "2", "3"]),
            ):
                self.assertTrue(_mol1.is_tpu_mol1_target(parent))
                self.assertEqual(mol1_rank._parse_gpu_devices(), ["0", "1", "2", "3"])
                child = _mol1._prepare_mol1_subprocess_env("2")
                self.assertEqual(child["JAX_PLATFORMS"], "tpu")
                self.assertNotIn("JAX_PLATFORM_NAME", child)
                self.assertEqual(child["TPU_VISIBLE_CHIPS"], "2")
                self.assertEqual(os.environ[key], "cpu")

    def test_mol1_respects_explicit_backend_and_force_cpu(self) -> None:
        markers = {"TPU_ACCELERATOR_TYPE": "v6e-4", "BINDCRAFT_TPU_PARENT_CHIPS": "0,1"}
        for platform in ("cuda", "gpu", "metal", "rocm", "cuda,cpu"):
            for key in ("JAX_PLATFORMS", "JAX_PLATFORM_NAME"):
                self.assertFalse(_mol1.is_tpu_mol1_target({**markers, key: platform}))
        self.assertFalse(_mol1.is_tpu_mol1_target({"JAX_PLATFORMS": "cpu"}))
        self.assertFalse(_mol1.is_tpu_mol1_target({**markers, "TC2_MOL1_FORCE_CPU": "1"}))
        self.assertTrue(_mol1.is_tpu_mol1_target({**markers, "JAX_PLATFORMS": "cpu"}))

    def test_single_chip_mol1_keeps_parent_cpu_only_and_spawns_worker(self) -> None:
        settings_no_auto = {"mol1": True, "auto_multi_gpu": False}
        with (
            mock.patch.dict(os.environ, {"JAX_PLATFORMS": "tpu"}, clear=False),
            mock.patch.object(tpu_platform, "tpu_requested", return_value=True),
            mock.patch.object(tpu_platform, "visible_tpu_chips", return_value=["0", "1"]),
            mock.patch.object(bc_cli, "_resolve_cli_settings", return_value=settings_no_auto),
        ):
            os.environ.pop("BINDCRAFT_WORKER_ID", None)
            self.assertEqual(bc_cli._cli_tpu_chip_plan("dummy.json"), (["0"], None))

        with (
            mock.patch.dict(os.environ, {"BINDCRAFT_TPU_PARENT_CHIPS": "0"}, clear=False),
            mock.patch.object(design_workers, "running_as_design_worker", return_value=False),
            mock.patch.object(design_workers, "plan_design_workers", return_value=[]),
            mock.patch.object(design_workers, "visible_design_tpus", return_value=["0"]),
            mock.patch.object(design_workers, "launch_design_workers", return_value=0) as launch_mock,
            mock.patch("bindcraft.settings.resolve_fast_kernels", return_value=True),
        ):
            rc = design_workers.dispatch_design_workers(settings_no_auto, ".", worker_command=["echo", "worker"])
            self.assertEqual(rc, 0)
            plan = launch_mock.call_args.args[0]
            self.assertEqual(len(plan), 1)
            self.assertEqual(plan[0]["tpu"], "0")

    def test_run_mol1_batch_tpu_single_invocation_and_partial_failure_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "mol1"
            specs = [
                _mol1_inputs.Mol1JobSpec(
                    design=f"d{i}", state_name="", is_detarget=False, reference_cif="",
                    target_sequences=("AAA",), binder_sequences=("GGG",),
                    target_chain_indices=(0,), binder_chain_indices=(1,),
                    template_arg="", target_template_source="", binder_template_source="",
                    a3m_paths=(), cyclize_peptide=False, job_digest=f"digest{i:010d}", warnings=(),
                )
                for i in range(2)
            ]
            seen_cmds: list[list[str]] = []
            seen_envs: list[dict[str, str]] = []

            def _fake_run(cmd, *, env, timeout_seconds):
                seen_cmds.append(list(cmd))
                seen_envs.append(dict(env))
                batch_arg = next(tok for tok in cmd if tok.startswith("--batch="))
                lines = [ln for ln in Path(batch_arg.split("=", 1)[1]).read_text().splitlines() if ln.strip()]
                self.assertEqual(len(lines), 2)
                Path(lines[0].split()[0]).write_text("data_x\n")
                return 1, "", "Error on batch line 2: simulated boom"

            fake_ok = _mol1.Mol1StateResult(design="d0", state_name="", status="ok", job_digest=specs[0].job_digest, i_ptm=0.81)
            with (
                mock.patch.dict(os.environ, {"BINDCRAFT_TPU_PARENT_CHIPS": "0", "JAX_PLATFORMS": "cpu"}, clear=True),
                mock.patch.object(_mol1, "_run_subprocess_pgrp", side_effect=_fake_run),
                mock.patch.object(_mol1, "_finalize_mol1_work_dir", return_value=fake_ok) as fin_mock,
            ):
                results = _mol1.run_mol1_batch_tpu(
                    specs, str(out_dir), binary="/fake/cf-af3", recycles=3, samples=1,
                    steps=200, seed=42, pose_gate=False, tpu_chip="0",
                )
            self.assertEqual(len(seen_cmds), 1)
            self.assertIn("--model=mol1", seen_cmds[0])
            self.assertTrue(any(tok.startswith("--batch=") for tok in seen_cmds[0]))
            self.assertEqual((seen_envs[0]["JAX_PLATFORMS"], seen_envs[0]["TPU_VISIBLE_CHIPS"]), ("tpu", "0"))
            fin_mock.assert_called_once()
            self.assertEqual([r.status for r in results], ["ok", "failed"])
            self.assertIn("simulated boom", results[1].error)


class TestMol1TpuDeepMsaChunking(unittest.TestCase):
    def test_msa_cutoff_bucketing_and_prepare_inputs_shape_stability(self) -> None:
        from bindcraft._mol1_tpu import model as mol1_model

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("BC2_MOL1_TPU_MAX_MSA", None)
            # Matches upstream colabfold-cuda trunk.cuh: default numMsa>=1024 samples full pool; <1024 caps.
            self.assertEqual(mol1_model._effective_msa_cutoff(4359, 1024), 4359)
            self.assertEqual(mol1_model._effective_msa_cutoff(4359, 512), 512)
            self.assertEqual(mol1_model._effective_msa_cutoff(1, 1024), 1)
            with mock.patch.dict(os.environ, {"BC2_MOL1_TPU_MAX_MSA": "1024"}):
                self.assertEqual(mol1_model._effective_msa_cutoff(4359, 1024), 1024)
                self.assertEqual(mol1_model._effective_msa_cutoff(4359, 512), 512)

        for raw, expected in (
            (1, 1), (2, 64), (64, 64), (65, 128), (128, 128), (129, 256),
            (512, 512), (987, 1024), (1024, 1024), (4359, 4608), (4608, 4608),
        ):
            got = mol1_model._bucket_msa_depth(raw)
            self.assertEqual(got, expected)
            if got >= mol1_model._MSA_CHUNK_SIZE:
                self.assertEqual(got % mol1_model._MSA_CHUNK_SIZE, 0)

        t_len, d_len, s_len, pool_rows = 6, 24, 1, 4359
        rng = np.random.default_rng(7)
        codes = rng.integers(0, 22, size=(pool_rows, t_len), dtype=np.int32)
        dels = rng.integers(0, 10, size=(pool_rows, t_len), dtype=np.int32)
        masks = np.ones((pool_rows, t_len), dtype=np.int32)
        packed = codes | (dels << 8) | (masks << 16)

        def _make_featurised(p_rows: int, num_msa: int) -> tuple[dict[str, float], dict[str, np.ndarray]]:
            meta = {
                "batch.tokens": float(t_len),
                "batch.dense": float(d_len),
                "batch.subsets": float(s_len),
                "batch.sequences": float(p_rows),
                "batch.numMsa": float(num_msa),
                "template.passes": 0.0,
            }
            tensors = {
                "batch.msaPacked": packed[:p_rows].copy(),
                "batch.aatype": np.zeros((t_len,), dtype=np.int32),
                "batch.profile": np.zeros((t_len, 31), dtype=np.float32),
                "batch.deletionMean": np.zeros((t_len,), dtype=np.float32),
                "batch.seqMask": np.ones((t_len,), dtype=np.float32),
                "batch.features.residueIndex": np.arange(t_len, dtype=np.int32),
                "batch.features.tokenIndex": np.arange(t_len, dtype=np.int32),
                "batch.features.asymId": np.ones((t_len,), dtype=np.int32),
                "batch.features.entityId": np.ones((t_len,), dtype=np.int32),
                "batch.features.symId": np.ones((t_len,), dtype=np.int32),
                "batch.refPos": np.zeros((t_len * d_len, 3), dtype=np.float32),
                "batch.refMask": np.ones((t_len * d_len,), dtype=np.float32),
                "batch.refElement": np.zeros((t_len * d_len,), dtype=np.int32),
                "batch.refCharge": np.zeros((t_len * d_len,), dtype=np.float32),
                "batch.refAtomNameChars": np.zeros((t_len * d_len, 4), dtype=np.int32),
                "batch.refSpaceUid": np.zeros((t_len * d_len,), dtype=np.float32),
                "batch.predDenseAtomMask": np.ones((t_len * d_len,), dtype=np.float32),
                "batch.tokenAtomsToQueries.indices": np.zeros((s_len, 32), dtype=np.int32),
                "batch.tokenAtomsToQueries.mask": np.zeros((s_len, 32), dtype=np.float32),
                "batch.queriesToKeys.indices": np.zeros((s_len, 128), dtype=np.int32),
                "batch.queriesToKeys.mask": np.zeros((s_len, 128), dtype=np.float32),
                "batch.queriesToTokenAtoms.indices": np.zeros((t_len, d_len), dtype=np.int32),
                "batch.queriesToTokenAtoms.mask": np.zeros((t_len, d_len), dtype=np.float32),
                "batch.tokensToQueries.indices": np.zeros((s_len, 32), dtype=np.int32),
                "batch.tokensToQueries.mask": np.zeros((s_len, 32), dtype=np.float32),
                "batch.tokensToKeys.indices": np.zeros((s_len, 128), dtype=np.int32),
                "batch.tokensToKeys.mask": np.zeros((s_len, 128), dtype=np.float32),
                "batch.tokenAtomsToPseudoBeta.indices": np.zeros((t_len,), dtype=np.int32),
                "batch.tokenAtomsToPseudoBeta.mask": np.ones((t_len,), dtype=np.float32),
            }
            return meta, tensors

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("BC2_MOL1_TPU_MAX_MSA", None)
            meta_deep, ten_deep = _make_featurised(pool_rows, 1024)
            shapes = set()
            for sd in (101, 202, 303):
                inp = mol1_model.prepare_mol1_inputs(meta_deep, ten_deep, seed=sd, n_passes=20)
                shapes.add(inp["msa_code"].shape)
                self.assertEqual(str(inp["msa_code"].dtype), "uint8")
                self.assertEqual(str(inp["msa_del"].dtype), "uint8")
                self.assertEqual(str(inp["msa_mask"].dtype), "bool")
            self.assertEqual(shapes, {(20, 4608, t_len)})

            meta_cap, ten_cap = _make_featurised(pool_rows, 512)
            inp_cap = mol1_model.prepare_mol1_inputs(meta_cap, ten_cap, seed=101, n_passes=20)
            self.assertEqual(inp_cap["msa_code"].shape, (20, 512, t_len))

            meta_nomsa, ten_nomsa = _make_featurised(1, 1024)
            inp_nomsa = mol1_model.prepare_mol1_inputs(meta_nomsa, ten_nomsa, seed=101, n_passes=20)
            self.assertEqual(inp_nomsa["msa_code"].shape, (20, 1, t_len))

    def test_chunked_msa_embed_and_stack_matches_unchunked_exact(self) -> None:
        import jax
        import jax.numpy as jnp
        from bindcraft._mol1_tpu import model as mol1_model

        rng = np.random.default_rng(123)
        n_blk, t_len, c_msa, c_pair, c_outer = 4, 8, 32, 16, 4
        s_live, s_pad = 29, 64

        def _w(shape, dtype):
            return jnp.asarray(rng.normal(0.0, 0.15, size=shape), dtype=dtype)

        def _ones(shape, dtype):
            return jnp.ones(shape, dtype=dtype)

        def _zeros(shape, dtype):
            return jnp.zeros(shape, dtype=dtype)

        def _build_msa_weights(dt):
            def _tri():
                return {
                    "ln_s": _ones((n_blk, c_pair), jnp.float32),
                    "ln_b": _zeros((n_blk, c_pair), jnp.float32),
                    "pg_w": _w((n_blk, c_pair, 4 * c_pair), dt),
                    "cn_s": _ones((n_blk, c_pair), jnp.float32),
                    "cn_b": _zeros((n_blk, c_pair), jnp.float32),
                    "out_w": _w((n_blk, c_pair, c_pair), dt),
                    "g_w": _w((n_blk, c_pair, c_pair), dt),
                }

            def _attn():
                return {
                    "ln_s": _ones((n_blk, c_pair), jnp.float32),
                    "ln_b": _zeros((n_blk, c_pair), jnp.float32),
                    "bias_w": _w((n_blk, c_pair, 2), dt),
                    "qkvg_w": _w((n_blk, c_pair, 4 * 2 * 4), dt),
                    "out_w": _w((n_blk, 2 * 4, c_pair), dt),
                }

            return {
                "tri_outgoing": _tri(),
                "tri_incoming": _tri(),
                "attn1": _attn(),
                "attn2": _attn(),
                "pair_tr": {
                    "ln_s": _ones((n_blk, c_pair), jnp.float32),
                    "ln_b": _zeros((n_blk, c_pair), jnp.float32),
                    "w1": _w((n_blk, c_pair, 4 * c_pair), dt),
                    "w2": _w((n_blk, 2 * c_pair, c_pair), dt),
                },
                "opm_ln_s": _ones((n_blk, c_msa), jnp.float32),
                "opm_ln_b": _zeros((n_blk, c_msa), jnp.float32),
                "opm_lw": _w((n_blk, c_msa, c_outer), dt),
                "opm_rw": _w((n_blk, c_msa, c_outer), dt),
                "opm_ow": _w((n_blk, c_outer, c_outer, c_pair), dt),
                "opm_ob": _w((n_blk, c_pair), jnp.float32),
                "ma_s": _ones((n_blk, c_msa), jnp.float32),
                "ma_b": _zeros((n_blk, c_msa), jnp.float32),
                "mp_s": _ones((n_blk, c_pair), jnp.float32),
                "mp_b": _zeros((n_blk, c_pair), jnp.float32),
                "mp_w": _w((n_blk, c_pair, 8), dt),
                "mv_w": _w((n_blk, c_msa, 8, 8), dt),
                "mg_w": _w((n_blk, c_msa, 64), dt),
                "mo_w": _w((n_blk, 64, c_msa), dt),
                "mt_s": _ones((n_blk, c_msa), jnp.float32),
                "mt_b": _zeros((n_blk, c_msa), jnp.float32),
                "mt_w1": _w((n_blk, c_msa, 4 * c_msa), dt),
                "mt_w2": _w((n_blk, 2 * c_msa, c_msa), dt),
            }

        code_live = rng.integers(0, 22, size=(s_live, t_len), dtype=np.uint8)
        del_live = rng.integers(0, 12, size=(s_live, t_len), dtype=np.uint8)
        mask_live = np.ones((s_live, t_len), dtype=np.bool_)
        mask_live[5:, -1] = False  # partial gap column

        code_pad = np.zeros((s_pad, t_len), dtype=np.uint8)
        del_pad = np.zeros((s_pad, t_len), dtype=np.uint8)
        mask_pad = np.zeros((s_pad, t_len), dtype=np.bool_)
        code_pad[:s_live] = code_live
        del_pad[:s_live] = del_live
        mask_pad[:s_live] = mask_live

        pair_mask = jnp.ones((t_len, t_len), dtype=jnp.float32)

        for dt, atol, rtol in ((jnp.float32, 1e-5, 0.0), (jnp.bfloat16, 2e-2, 2e-2)):
            mw = _build_msa_weights(dt)
            msa_w = _w((34, c_msa), dt)
            msa_tf = _w((t_len, c_msa), jnp.float32)
            pair_init = _w((t_len, t_len, c_pair), dt)

            def _run(c_in, d_in, m_in, csz):
                msa_e = mol1_model._embed_msa_slice(c_in, d_in, m_in, msa_w, msa_tf, dt, chunk_size=csz)
                return mol1_model._msa_stack(msa_e, pair_init, m_in, pair_mask, mw, chunk_size=csz)

            ref = jax.jit(_run, static_argnums=(3,))(
                jnp.asarray(code_live, dtype=jnp.int32),
                jnp.asarray(del_live, dtype=jnp.float32),
                jnp.asarray(mask_live, dtype=jnp.float32),
                1024,
            )
            chunked_unpadded = jax.jit(_run, static_argnums=(3,))(
                jnp.asarray(code_live, dtype=jnp.uint8),
                jnp.asarray(del_live, dtype=jnp.uint8),
                jnp.asarray(mask_live, dtype=jnp.bool_),
                8,
            )
            chunked_padded = jax.jit(_run, static_argnums=(3,))(
                jnp.asarray(code_pad, dtype=jnp.uint8),
                jnp.asarray(del_pad, dtype=jnp.uint8),
                jnp.asarray(mask_pad, dtype=jnp.bool_),
                8,
            )
            ref_np = np.asarray(ref, np.float32)
            cu_np = np.asarray(chunked_unpadded, np.float32)
            cp_np = np.asarray(chunked_padded, np.float32)
            np.testing.assert_array_equal(cp_np, cu_np)
            np.testing.assert_allclose(cu_np, ref_np, atol=atol, rtol=rtol)
            cos = float(np.dot(cu_np.ravel(), ref_np.ravel()) / (np.linalg.norm(cu_np) * np.linalg.norm(ref_np)))
            self.assertGreater(cos, 0.99995)


if __name__ == "__main__":
    unittest.main()
