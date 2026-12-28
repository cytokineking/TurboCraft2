#!/usr/bin/env python3
# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Deterministic non-degenerate IEEE-FP32-oracle VJP parity probe for TurboCraft2.

Compares TC2 fast-kernel candidates against an isolated stock IEEE-FP32 AlphaFold2
oracle (bfloat16=False, fast_kernels=False, jax_default_matmul_precision=highest,
attention_backend='stock') on identical complex coordinates, padding, model,
num_recycle, and PRNG seed.

Subcommands (--phase):
  make-inputs  Build & cache well-conditioned non-clashing complexes (179, 195, 244, 457)
               plus raw step-0 random-init 179_step0 for clash-chaos comparison.
  ref          Run the isolated IEEE-FP32 stock AF2 oracle for one case & dropout flag.
  cand         Run one candidate configuration (fast_kernels, remat mode, bucket, etc.).
  compare      Compare candidate .npz outputs against the IEEE-FP32 oracle .npz.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

CASES: dict[str, dict[str, Any]] = {
    "179": {"target": "hPDL1", "binder_len": 64, "opt_steps": 30, "default_bucket": 32, "fp32_subbatch": None},
    "195": {"target": "hPDL1", "binder_len": 80, "opt_steps": 30, "default_bucket": 32, "fp32_subbatch": None},
    "244": {"target": "hPDL1", "binder_len": 129, "opt_steps": 30, "default_bucket": 32, "fp32_subbatch": 256},
    "457": {"target": "hIL2R", "binder_len": 70, "opt_steps": 15, "default_bucket": 32, "fp32_subbatch": 128},
    "179_step0": {"target": "hPDL1", "binder_len": 64, "opt_steps": 0, "default_bucket": 32, "fp32_subbatch": None},
}


def _configure_env(is_ref: bool, fast_kernels: bool, remat_mode: str | None, tail_blocks: int | None,
                   prevent_cse: bool | None, bucket: int | None) -> None:
    if is_ref:
        os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = "highest"
        os.environ["BC2_FAST_KERNELS"] = "0"
        os.environ["BC2_BF16_WEIGHT_RESIDENCY"] = "0"
        os.environ["BC2_CUDA_SM90_CUDNN_TRI_ATTN"] = "0"
        os.environ["BC2_CUDA_TRI_MUL_IMPL"] = "stock"
        os.environ["BC2_CUDA_BF16_PAIR_OUTPUT"] = "0"
    else:
        os.environ["BC2_FAST_KERNELS"] = "1" if fast_kernels else "0"
        if remat_mode is not None:
            os.environ["BC2_CUDA_REMAT_MODE"] = remat_mode
        if tail_blocks is not None:
            os.environ["BC2_CUDA_REMAT_TAIL_BLOCKS"] = str(tail_blocks)
        if prevent_cse is not None:
            os.environ["BC2_CUDA_REMAT_PREVENT_CSE"] = "1" if prevent_cse else "0"
    if bucket is not None:
        os.environ["BC2_CUDA_AF2_LENGTH_BUCKET"] = str(bucket)


def _geometry_diagnostics(atom_pos: np.ndarray, atom_mask: np.ndarray, binder_len: int) -> dict[str, Any]:
    """Compute C-alpha and backbone clash diagnostics between binder and target."""
    from bindcraft.protein import ATOM_INDEX

    ca_idx = ATOM_INDEX["CA"]
    ca = atom_pos[:, ca_idx, :].astype(np.float64)
    ca_m = atom_mask[:, ca_idx].astype(bool)
    b_ca, t_ca = ca[:binder_len][ca_m[:binder_len]], ca[binder_len:][ca_m[binder_len:]]
    # Intra-binder non-adjacent C-alpha distances (|i-j| >= 2)
    b_dmat = np.linalg.norm(b_ca[:, None, :] - b_ca[None, :, :], axis=-1)
    idx_i, idx_j = np.triu_indices(len(b_ca), k=2)
    intra_min = float(np.min(b_dmat[idx_i, idx_j])) if len(idx_i) else float("nan")
    intra_clash = int(np.sum(b_dmat[idx_i, idx_j] < 3.0)) if len(idx_i) else 0
    # Inter-chain C-alpha distances
    inter_dmat = np.linalg.norm(b_ca[:, None, :] - t_ca[None, :, :], axis=-1)
    inter_min = float(np.min(inter_dmat)) if inter_dmat.size else float("nan")
    inter_clash = int(np.sum(inter_dmat < 3.0)) if inter_dmat.size else 0
    inter_contacts_8a = int(np.sum(inter_dmat < 8.0)) if inter_dmat.size else 0
    # Backbone N/CA/C/O inter-chain clash (< 2.0 A)
    bb_idx = [ATOM_INDEX[a] for a in ("N", "CA", "C", "O")]
    b_bb = atom_pos[:binder_len, bb_idx, :][atom_mask[:binder_len, bb_idx].astype(bool)].astype(np.float64)
    t_bb = atom_pos[binder_len:, bb_idx, :][atom_mask[binder_len:, bb_idx].astype(bool)].astype(np.float64)
    if len(b_bb) and len(t_bb):
        bb_d = np.linalg.norm(b_bb[:, None, :] - t_bb[None, :, :], axis=-1)
        bb_min = float(np.min(bb_d))
        bb_clash_2a = int(np.sum(bb_d < 2.0))
    else:
        bb_min, bb_clash_2a = float("nan"), 0
    return {
        "intra_binder_min_ca_A": round(intra_min, 3),
        "intra_binder_ca_clash_lt3A": intra_clash,
        "inter_min_ca_A": round(inter_min, 3),
        "inter_ca_clash_lt3A": inter_clash,
        "inter_ca_contacts_lt8A": inter_contacts_8a,
        "inter_bb_min_A": round(bb_min, 3),
        "inter_bb_clash_lt2A": bb_clash_2a,
    }


def _load_case_setup(case_name: str, seed: int = 0):
    import jax
    from bindcraft.protein_preparation import initialize_design_trajectory
    from bindcraft.settings import build_design_settings, read_settings

    spec = CASES[case_name]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump(
            {
                "target": spec["target"],
                "binder_lengths": [spec["binder_len"], spec["binder_len"]],
                "campaign_seed": int(seed),
                "autotune": False,
                "desperation": False,
            },
            fh,
        )
        tmp_path = fh.name
    try:
        ds = build_design_settings(read_settings(tmp_path))
        p_states, multi_chain_binders, losses = initialize_design_trajectory(ds, jax.random.PRNGKey(seed))
    finally:
        os.unlink(tmp_path)
    return spec, p_states, multi_chain_binders, losses


def _replace_binder_seq(p_states, new_seq_np: np.ndarray, dtype=None):
    import jax.numpy as jnp

    out = {}
    for st_name, comp in p_states.items():
        new_comp = {}
        for ch_name, prot in comp.items():
            if ch_name == "binder":
                dt = prot.sequence.dtype if dtype is None else dtype
                new_comp[ch_name] = prot.replace(sequence=jnp.asarray(new_seq_np, dtype=dt))
            else:
                new_comp[ch_name] = prot
        out[st_name] = new_comp
    return out


def _eval_padded_vjp(
    *,
    p_states,
    multi_chain_binders,
    losses,
    params_dir: str,
    model_name: str,
    num_recycle: int,
    bucket_size: int,
    dropout: bool,
    prng_seed: int,
    fast_kernels: bool,
    attention_backend: str,
    subbatch_size: int | None | str,
    is_ieee_fp32_oracle: bool,
):
    """Run exact AlphaFoldDesignModel graph and return loss, RAW padded binder grad, real metrics."""
    import jax
    import jax.numpy as jnp
    from bindcraft import af2
    from bindcraft.af.alphafold.model import model as af_model
    from bindcraft.loss import frozen_interface_arguments, renamed_state_losses
    from bindcraft.prediction import concatenate_chain_arrays, residue_chain_ids, split_residue_arrays_by_chain
    from bindcraft.protein import Protein, real_residue_weights

    if is_ieee_fp32_oracle:
        jax.config.update("jax_default_matmul_precision", "highest")
        orig_run_model = af_model.RunModel

        def _fp32_run_model(config, *args, **kwargs):
            gc = config.model.global_config
            gc.bfloat16 = False
            gc.bfloat16_output = False
            gc.bf16_pair_output = False
            gc.fast_kernels = False
            gc.use_cueq = False
            gc.attention_backend = "stock"
            assert not bool(gc.bfloat16) and not bool(gc.fast_kernels) and gc.attention_backend == "stock"
            return orig_run_model(config, *args, **kwargs)

        af_model.RunModel = _fp32_run_model
    else:
        orig_run_model = None

    try:
        model = af2.AlphaFoldDesignModel(
            presets=(model_name,),
            data_dir=params_dir,
            num_recycle=int(num_recycle),
            dropout=bool(dropout),
            subbatch_size=subbatch_size,
            length_bucket_size=int(bucket_size),
            attention_backend=attention_backend,
            use_cueq=False,
            use_remat=True,
            fast_kernels=bool(fast_kernels),
            multi_chain_binders=multi_chain_binders,
        )
        # Override runner to guarantee FP32 weights/activations/matmul for oracle.
        if is_ieee_fp32_oracle:
            model_family = model.model_families[model_name]
            runner = model._alphafold_runner(
                model_family,
                subbatch_size if isinstance(subbatch_size, (int, type(None))) else None,
                attention_backend="stock",
                is_validation=False,
                empty_extra_msa=False,
                static_no_dropout=False,
            )
            recycle_runner = None
            raw_params = model.model_parameters[model_name]
            non_fp32 = [
                str(getattr(x, "dtype", None))
                for x in jax.tree_util.tree_leaves(raw_params)
                if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating) and x.dtype != jnp.float32
            ]
            if non_fp32:
                raise RuntimeError(
                    f"IEEE FP32 oracle loaded non-FP32 weights ({len(non_fp32)} leaves, e.g. {non_fp32[:3]}). "
                    "Ensure BC2_BF16_WEIGHT_RESIDENCY=0 is set before loading parameters."
                )
            params_model = raw_params
            atom_pos_dtype = jnp.float32
        else:
            model_family = model.model_families[model_name]
            st_temp_len = sum(len(p) for p in next(iter(p_states.values())).values())
            padded_total = af2.padded_prediction_length(st_temp_len, bucket_size)
            eff_sb = (
                af2.resolve_subbatch_size(
                    padded_total, subbatch_size, fast_kernels=model.fast_kernels, attention_backend=attention_backend
                )
                if subbatch_size == "auto"
                else subbatch_size
            )
            runner = model._alphafold_runner(model_family, eff_sb, attention_backend=attention_backend, is_validation=False)
            recycle_runner = (
                model._alphafold_runner(
                    model_family, eff_sb, attention_backend=attention_backend, intermediate_recycle=True, is_validation=False
                )
                if (model.fast_kernels and num_recycle > 0)
                else None
            )
            params_model = model.model_parameters[model_name]
            atom_pos_dtype = jnp.float32

        state_names, chain_names, complex_shapes, _, shared_chains, sequences, state_templates = (
            model._pack_gradient_inputs(p_states, int(bucket_size))
        )
        # Keep FP32 sequence logits for oracle so input quantization matches IEEE FP32.
        if is_ieee_fp32_oracle:
            sequences = {k: v.astype(jnp.float32) for k, v in sequences.items()}
        losses_ren = renamed_state_losses(losses, state_names)
        weights = {n: jnp.asarray(e.weight, dtype=jnp.float32) for n, e in losses_ren.items()}
        frozen_if = frozen_interface_arguments(losses_ren, shared_chains)

        state_name, chain_tuple, chain_lengths = complex_shapes[0]
        template = state_templates[state_name]
        real_binder_len = len(next(iter(p_states.values()))["binder"])
        binder_canon = chain_names["binder"]
        binder_pos = chain_tuple.index(binder_canon)
        padded_binder_len = chain_lengths[binder_pos]
        padded_total_len = sum(chain_lengths)
        real_total_len = sum(len(p) for p in next(iter(p_states.values())).values())

        def _loss_fn(seqs):
            seq_cat = jnp.concatenate([seqs[c] for c in chain_tuple], axis=0)
            asym_id = af2.residue_chain_ids(chain_lengths)
            entity_id = af2.residue_entity_ids(chain_tuple, chain_lengths, multi_chain_binders)
            seq_mask = real_residue_weights(template["flags"])
            seq_feat, seq_prof = af2.prepare_design_sequence_features(
                seq_cat,
                template["flags"],
                jnp.asarray(1.0, jnp.float32),
                jnp.asarray(0.0, jnp.float32),
                jnp.asarray(1.0, jnp.float32),
                jnp.asarray(2.0, jnp.float32),
                model.amino_acid_bias,
            )
            inp = af2.alphafold_input_features(
                seq_feat,
                seq_prof,
                template["atoms"],
                template["atom_mask"],
                template["residue_index"],
                asym_id,
                seq_mask,
                template["flags"],
                jnp.asarray(dropout),
                model.cyclic_offset_mode,
                entity_id,
                model.target_flexibility,
                model.large_complex_initialization,
            )
            # Match key across oracle and candidate exactly!
            call_key = jax.random.PRNGKey(int(prng_seed))
            out = af2.recycled_alphafold_outputs(
                runner, params_model, call_key, inp, int(num_recycle),
                recycle_runner=recycle_runner, scan_recycles=False,
            )
            pred_pos = out["structure_module"]["final_atom_positions"].astype(atom_pos_dtype)
            pred_mask = out["structure_module"]["final_atom_mask"].astype(bool)
            metrics = af2.alphafold_prediction_metrics(out, seq_mask, af2.interface_asym_ids(chain_tuple, chain_lengths))
            pred_pos = af2.align_prediction_to_target_template(
                pred_pos, pred_mask, template["atoms"], template["atom_mask"], template["flags"]
            )
            in_ch = split_residue_arrays_by_chain(
                chain_tuple, chain_lengths,
                sequence=seq_cat, atoms=template["atoms"], atom_mask=template["atom_mask"],
                flags=template["flags"], residue_index=template["residue_index"],
            )
            pr_ch = split_residue_arrays_by_chain(chain_tuple, chain_lengths, atoms=pred_pos, atom_mask=pred_mask)
            orig_comp = {c: Protein(**in_ch[c]) for c in chain_tuple}
            pred_comp = {c: orig_comp[c].replace(**pr_ch[c]) for c in chain_tuple}
            ps = {state_name: orig_comp}
            pr = {state_name: af2.StructurePrediction(protein_complex=pred_comp, metrics=dict(metrics))}
            w_losses = {
                n: weights[n] * e.function(ps, pr, **frozen_if.get(n, {}))
                for n, e in losses_ren.items()
            }
            total_loss = sum(w_losses.values())
            aux = {
                "loss_terms": w_losses,
                "plddt": metrics["plddt"],
                "iptm": metrics["iptm"],
                "ptm": metrics["ptm"],
                "pred_pos": pred_pos,
                "pred_mask": pred_mask,
                "real_pos": af2.real_residue_positions(
                    chain_lengths,
                    tuple(real_binder_len if c == binder_canon else l for c, l in zip(chain_tuple, chain_lengths)),
                ),
            }
            return total_loss, aux

        t0 = time.perf_counter()
        (loss, aux), grads = jax.jit(jax.value_and_grad(_loss_fn, has_aux=True))(sequences)
        loss.block_until_ready()
        cold_s = time.perf_counter() - t0
        jax.block_until_ready((grads, aux))

        raw_binder_grad = np.asarray(grads[binder_canon], dtype=np.float64)
        real_grad = raw_binder_grad[:real_binder_len]
        pad_grad = raw_binder_grad[real_binder_len:]
        pad_leak_max = float(np.max(np.abs(pad_grad))) if pad_grad.size else 0.0
        real_norm = float(np.linalg.norm(real_grad))
        pad_leak_rel = float(np.linalg.norm(pad_grad) / max(real_norm, 1e-12)) if pad_grad.size else 0.0
        real_idx = np.asarray(aux["real_pos"], dtype=np.int32)

        import bindcraft
        if bool(getattr(bindcraft, "__ariax_formers_explicit_api__", False)):
            from bindcraft.af import cuda_fallback as _accel_cuda
        else:  # Historical benchmark arm.
            from bindcraft import _accel_cuda
        cuda_sum = _accel_cuda.cuda_runtime_summary(
            fast_kernels=bool(model.fast_kernels),
            attention_backend=attention_backend,
            n_res=padded_total_len,
            use_remat=True,
            validation_mode=False,
        )
        return {
            "loss": float(np.asarray(loss, dtype=np.float64)),
            "loss_terms": {k: float(np.asarray(v, dtype=np.float64)) for k, v in aux["loss_terms"].items()},
            "real_binder_grad": real_grad,
            "padded_binder_len": int(padded_binder_len),
            "real_binder_len": int(real_binder_len),
            "padded_total_len": int(padded_total_len),
            "real_total_len": int(real_total_len),
            "pad_leak_max_abs": pad_leak_max,
            "pad_leak_l2_rel": pad_leak_rel,
            "plddt": np.asarray(aux["plddt"], dtype=np.float64)[real_idx],
            "iptm": float(np.asarray(aux["iptm"], dtype=np.float64)),
            "ptm": float(np.asarray(aux["ptm"], dtype=np.float64)),
            "pred_pos": np.asarray(aux["pred_pos"], dtype=np.float64)[real_idx],
            "pred_mask": np.asarray(aux["pred_mask"], dtype=bool)[real_idx],
            "cold_s": round(cold_s, 3),
            "is_ieee_fp32_oracle": bool(is_ieee_fp32_oracle),
            "fast_kernels": bool(model.fast_kernels),
            "bucket_size": int(bucket_size),
            "dropout": bool(dropout),
            "prng_seed": int(prng_seed),
            "cuda_runtime_summary": cuda_sum,
            "default_matmul_precision": str(getattr(jax.config, "jax_default_matmul_precision", None)),
        }
    finally:
        if orig_run_model is not None:
            af_model.RunModel = orig_run_model


def phase_make_inputs(args) -> int:
    import jax
    import jax.numpy as jnp
    import optax
    from bindcraft.af2 import AlphaFoldDesignModel

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = args.cases.split(",") if args.cases else list(CASES.keys())
    summary = {}
    for cname in cases:
        spec, p_states, mcb, losses = _load_case_setup(cname, seed=0)
        st = next(iter(p_states.values()))
        init_seq = np.asarray(st["binder"].sequence, dtype=np.float32)
        if spec["opt_steps"] > 0:
            model = AlphaFoldDesignModel(
                presets=(args.model_name,),
                data_dir=args.params_dir,
                num_recycle=args.num_recycle,
                dropout=False,
                subbatch_size="auto",
                length_bucket_size=32,
                attention_backend="auto",
                use_cueq=False,
                use_remat=True,
                fast_kernels=True,
                multi_chain_binders=mcb,
            )
            opt = optax.adam(0.15)
            seq_logits = jnp.asarray(init_seq, dtype=jnp.float32)
            opt_state = opt.init(seq_logits)
            cur_states = p_states
            loss_hist = []
            for step in range(spec["opt_steps"]):
                cur_states = _replace_binder_seq(cur_states, seq_logits, dtype=jnp.float16)
                preds, grads, loss = model.sequence_gradients(cur_states, losses, model=args.model_name)
                g = grads["binder"].astype(jnp.float32)
                gn = jnp.linalg.norm(g)
                g = g / jnp.maximum(gn, 1e-6)
                updates, opt_state = opt.update(g, opt_state, seq_logits)
                seq_logits = optax.apply_updates(seq_logits, updates)
                loss_hist.append(float(np.asarray(loss)))
            final_seq = np.asarray(seq_logits, dtype=np.float32)
            cur_states = _replace_binder_seq(p_states, final_seq, dtype=jnp.float16)
            preds = model.predict(cur_states, model=args.model_name)
            pr = next(iter(preds.values()))
            b_p = pr.protein_complex["binder"]
            t_name = next(k for k in pr.protein_complex if k != "binder")
            t_p = pr.protein_complex[t_name]
            all_pos = np.concatenate([np.asarray(b_p.atoms, np.float32), np.asarray(t_p.atoms, np.float32)], axis=0)
            all_mask = np.concatenate([np.asarray(b_p.atom_mask, bool), np.asarray(t_p.atom_mask, bool)], axis=0)
            geom = _geometry_diagnostics(all_pos, all_mask, spec["binder_len"])
            meta = {
                "case": cname,
                "binder_len": spec["binder_len"],
                "target": spec["target"],
                "opt_steps": spec["opt_steps"],
                "loss_first": round(loss_hist[0], 4),
                "loss_last": round(loss_hist[-1], 4),
                "plddt_mean": round(float(np.mean(np.asarray(pr.metrics["plddt"], np.float32))), 4),
                "iptm": round(float(np.asarray(pr.metrics["iptm"], np.float32)), 4),
                "ptm": round(float(np.asarray(pr.metrics["ptm"], np.float32)), 4),
                **geom,
            }
            del model
        else:
            final_seq = init_seq
            meta = {"case": cname, "binder_len": spec["binder_len"], "target": spec["target"], "opt_steps": 0}
        np.savez(out_dir / f"input_{cname}.npz", binder_seq=final_seq, meta_json=np.asarray(json.dumps(meta)))
        summary[cname] = meta
        print(json.dumps(meta), flush=True)
    (out_dir / "inputs_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


def _run_eval_phase(args, is_ref: bool) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    inp = np.load(out_dir / f"input_{args.case}.npz", allow_pickle=False)
    binder_seq = inp["binder_seq"]
    spec, p_states, mcb, losses = _load_case_setup(args.case, seed=0)
    import jax.numpy as jnp
    p_states = _replace_binder_seq(p_states, binder_seq, dtype=jnp.float32 if is_ref else jnp.float16)
    bucket = int(args.bucket) if args.bucket is not None else spec["default_bucket"]
    sb: int | None | str
    if is_ref:
        sb = spec["fp32_subbatch"] if args.subbatch == "auto" else (None if args.subbatch == "none" else int(args.subbatch))
    else:
        sb = None if args.subbatch == "none" else ("auto" if args.subbatch == "auto" else int(args.subbatch))
    res = _eval_padded_vjp(
        p_states=p_states,
        multi_chain_binders=mcb,
        losses=losses,
        params_dir=args.params_dir,
        model_name=args.model_name,
        num_recycle=args.num_recycle,
        bucket_size=bucket,
        dropout=bool(args.dropout),
        prng_seed=args.prng_seed,
        fast_kernels=False if is_ref else bool(args.fast_kernels),
        attention_backend="stock" if is_ref else args.attention_backend,
        subbatch_size=sb,
        is_ieee_fp32_oracle=is_ref,
    )
    tag = f"ref_{args.case}_d{args.dropout}_b{bucket}" if is_ref else f"cand_{args.label}_{args.case}_d{args.dropout}_b{bucket}"
    meta = {k: v for k, v in res.items() if not isinstance(v, np.ndarray)}
    np.savez(
        out_dir / f"{tag}.npz",
        real_binder_grad=res["real_binder_grad"],
        plddt=res["plddt"],
        pred_pos=res["pred_pos"],
        pred_mask=res["pred_mask"],
        meta_json=np.asarray(json.dumps(meta)),
    )
    print("VJP_PROBE_JSON:" + json.dumps({"tag": tag, **meta}), flush=True)
    return 0


def _cos(a: np.ndarray, b: np.ndarray) -> float | None:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return None
    return float(np.dot(a.ravel(), b.ravel()) / (na * nb))


def _tc2_masked_normalized_update(grad: np.ndarray, design_mask: np.ndarray | None = None,
                                   softmax_weight: float = 1.0, temperature: float = 1.0) -> np.ndarray:
    """Mirror bindcraft/sequence_optimization.py:93-112 (mask, normalize, temp-scale)."""
    g = grad.astype(np.float32)
    if design_mask is not None:
        g = np.where(design_mask[:, None], g, 0.0)
    n_designed = float(np.sum(np.sum(g * g, axis=-1, keepdims=True) > 0))
    norm = float(np.linalg.norm(g))
    u = g * np.sqrt(n_designed) / (norm + 1e-7)
    return u * (1.0 - softmax_weight + softmax_weight * temperature)


def _ca_rmsd(pos_a: np.ndarray, pos_b: np.ndarray, mask: np.ndarray) -> float:
    from bindcraft.protein import ATOM_INDEX

    ca = ATOM_INDEX["CA"]
    m = mask[:, ca].astype(bool)
    a, b = pos_a[m, ca, :].astype(np.float64), pos_b[m, ca, :].astype(np.float64)
    a = a - a.mean(axis=0, keepdims=True)
    b = b - b.mean(axis=0, keepdims=True)
    u, _, vt = np.linalg.svd(a.T @ b)
    r = u @ vt
    if np.linalg.det(r) < 0:
        vt[-1] *= -1
        r = u @ vt
    return float(np.sqrt(np.mean(np.sum((a @ r - b) ** 2, axis=-1))))


def phase_compare(args) -> int:
    out_dir = Path(args.out_dir)
    ref_npz = np.load(args.ref, allow_pickle=False)
    ref_meta = json.loads(str(ref_npz["meta_json"]))
    g_ref = ref_npz["real_binder_grad"].astype(np.float64)
    ref_norm = float(np.linalg.norm(g_ref))
    u_ref = _tc2_masked_normalized_update(g_ref, softmax_weight=1.0, temperature=1.0).astype(np.float64)
    u_ref_norm = float(np.linalg.norm(u_ref))
    rows = []
    for cpath in args.cands:
        cn = np.load(cpath, allow_pickle=False)
        cm = json.loads(str(cn["meta_json"]))
        g_c = cn["real_binder_grad"].astype(np.float64)
        c_norm = float(np.linalg.norm(g_c))
        u_c = _tc2_masked_normalized_update(g_c, softmax_weight=1.0, temperature=1.0).astype(np.float64)
        l_ref, l_c = ref_meta["loss"], cm["loss"]
        row_cos = [c for c in (_cos(g_c[i], g_ref[i]) for i in range(g_ref.shape[0])) if c is not None]
        g_cos = _cos(g_c, g_ref)
        # Sign agreement for non-tiny ref gradient entries (|g_ref| > 1e-4 * rms).
        rms = float(np.sqrt(np.mean(g_ref ** 2)))
        sig_m = np.abs(g_ref) > (1e-4 * max(rms, 1e-12))
        sign_agree = float(np.mean(np.sign(g_c[sig_m]) == np.sign(g_ref[sig_m]))) if np.any(sig_m) else None
        rows.append({
            "cand_file": Path(cpath).name,
            "ref_file": Path(args.ref).name,
            "dropout": cm["dropout"],
            "bucket_size": cm["bucket_size"],
            "padded_total_len": cm["padded_total_len"],
            "fast_kernels": cm["fast_kernels"],
            "remat_mode": (cm.get("cuda_runtime_summary") or {}).get("remat_policy", {}).get("mode"),
            "remat_tail": (cm.get("cuda_runtime_summary") or {}).get("remat_policy", {}).get("tail_blocks"),
            "remat_prevent_cse": (cm.get("cuda_runtime_summary") or {}).get("remat_policy", {}).get("prevent_cse"),
            "attn_backend": (cm.get("cuda_runtime_summary") or {}).get("executed_attention_backend"),
            "loss_ref": round(l_ref, 6),
            "loss_cand": round(l_c, 6),
            "loss_abs_err": round(abs(l_c - l_ref), 6),
            "loss_rel_err": round(abs(l_c - l_ref) / max(abs(l_ref), 1e-12), 6),
            "binder_grad_ref_norm": round(ref_norm, 6),
            "binder_grad_cand_norm": round(c_norm, 6),
            "binder_grad_cos": None if g_cos is None else round(g_cos, 6),
            "binder_grad_l2_rel": None if ref_norm == 0.0 else round(float(np.linalg.norm(g_c - g_ref) / ref_norm), 6),
            "binder_grad_norm_ratio": None if ref_norm == 0.0 else round(c_norm / ref_norm, 6),
            "normalized_update_rel": None if u_ref_norm == 0.0 else round(float(np.linalg.norm(u_c - u_ref) / u_ref_norm), 6),
            "binder_grad_row_cos_median": round(float(np.median(row_cos)), 6) if row_cos else None,
            "binder_grad_row_cos_min": round(float(np.min(row_cos)), 6) if row_cos else None,
            "binder_grad_max_abs_err": round(float(np.max(np.abs(g_c - g_ref))), 6),
            "sign_agreement": None if sign_agree is None else round(sign_agree, 6),
            "pad_leak_max_abs": cm["pad_leak_max_abs"],
            "pad_leak_l2_rel": cm["pad_leak_l2_rel"],
            "plddt_mae": round(float(np.mean(np.abs(cn["plddt"] - ref_npz["plddt"]))), 6),
            "iptm_abs_err": round(abs(cm["iptm"] - ref_meta["iptm"]), 6),
            "ptm_abs_err": round(abs(cm["ptm"] - ref_meta["ptm"]), 6),
            "ca_rmsd_A": round(_ca_rmsd(cn["pred_pos"], ref_npz["pred_pos"], ref_npz["pred_mask"] & cn["pred_mask"]), 4),
        })
    print(json.dumps(rows, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=("make-inputs", "ref", "cand", "compare"), required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--params-dir", default=os.environ.get("BINDCRAFT_AF2_PARAMS", "/tmp/af2_params"))
    p.add_argument("--model-name", default="model_1_multimer_v3")
    p.add_argument("--num-recycle", type=int, default=1)
    p.add_argument("--case", choices=tuple(CASES.keys()), default="179")
    p.add_argument("--cases", default=None)
    p.add_argument("--dropout", type=int, choices=(0, 1), default=0)
    p.add_argument("--prng-seed", type=int, default=1234)
    p.add_argument("--bucket", type=int, default=None)
    p.add_argument("--fast-kernels", type=int, choices=(0, 1), default=1)
    p.add_argument("--attention-backend", default="auto")
    p.add_argument("--subbatch", default="auto")
    p.add_argument("--remat-mode", default=None)
    p.add_argument("--tail-blocks", type=int, default=None)
    p.add_argument("--prevent-cse", type=int, choices=(0, 1), default=None)
    p.add_argument("--label", default="tc2")
    p.add_argument("--ref", default=None)
    p.add_argument("--cands", nargs="*", default=[])
    p.add_argument("--json-out", default=None)
    args = p.parse_args()

    if args.phase == "compare":
        return phase_compare(args)
    if args.phase == "make-inputs":
        _configure_env(False, True, "full", None, True, 32)
        return phase_make_inputs(args)
    if args.phase == "ref":
        _configure_env(True, False, "full", None, True, args.bucket)
        return _run_eval_phase(args, is_ref=True)
    _configure_env(
        False,
        bool(args.fast_kernels),
        args.remat_mode,
        args.tail_blocks,
        None if args.prevent_cse is None else bool(args.prevent_cse),
        args.bucket,
    )
    return _run_eval_phase(args, is_ref=False)


if __name__ == "__main__":
    raise SystemExit(main())
