# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
"""CPU-only unit tests for Wave 1 Lane L1: budget bypass in predict() & complex-aligned worker buckets."""
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from bindcraft import _accel_cuda as cuda
from bindcraft import af2, design_workers
from bindcraft.protein import Protein, ResidueFlags
from bindcraft.settings import read_settings


def _make_protein(n_res: int, *, designed: bool = True) -> Protein:
    flag = int(ResidueFlags.DESIGN) if designed else int(ResidueFlags.TEMPLATE)
    return Protein(
        sequence=jnp.eye(20, dtype=jnp.float32)[np.zeros(n_res, dtype=int)],
        atoms=jnp.zeros((n_res, 37, 3), dtype=jnp.float32),
        atom_mask=jnp.ones((n_res, 37), dtype=bool),
        flags=jnp.full((n_res,), flag, dtype=jnp.int32),
        residue_index=jnp.arange(n_res, dtype=jnp.int32),
    )


def _fake_pred_factory(fail_subbatches=(), log_subbatches=None):
    def fake_compiled_pred(m, padded_len, *, subbatch_size="auto", **kw):
        def run(*args):
            if log_subbatches is not None:
                log_subbatches.append((m, padded_len, subbatch_size))
            if subbatch_size in fail_subbatches:
                raise RuntimeError("RESOURCE_EXHAUSTED: simulated OOM")
            n = int(args[2].shape[0])
            pos = jnp.zeros((n, 37, 3), dtype=jnp.float16)
            mask = jnp.ones((n, 37), dtype=bool)
            metrics = {"plddt": jnp.full((n,), 0.9, dtype=jnp.float32)}
            return pos, mask, metrics

        return SimpleNamespace(
            lower=lambda *a: SimpleNamespace(compile=lambda: run),
            __call__=lambda self, *a: run(*a),
        )

    return fake_compiled_pred


@pytest.mark.parametrize("n_res", [4, 64, 179, 192, 384])
def test_resolve_subbatch_short_circuits_at_or_below_384_without_cuda_or_metal_probes(monkeypatch, n_res):
    # CUDA backend active: must never query cueq / VRAM / nvidia-smi for <= 384
    monkeypatch.setattr(af2._apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(cuda, "is_cuda_backend", lambda: True)
    monkeypatch.setattr(cuda, "cueq_tri_attn_available", lambda: pytest.fail("unexpected cueq probe"))
    monkeypatch.setattr(cuda, "recommended_cuda_unchunked_max_len", lambda *a, **kw: pytest.fail("unexpected CUDA VRAM probe"))
    assert af2.resolve_subbatch_size(n_res, "auto", fast_kernels=True, attention_backend="cudnn", is_inference=True) is None
    assert af2.resolve_subbatch_size(n_res, "auto", fast_kernels=True, attention_backend="cudnn", is_inference=False) is None

    # Metal backend active: must also never probe metal_unchunked_max_len for <= 384
    from bindcraft import _accel_metal

    monkeypatch.setattr(af2._apple, "is_metal_backend", lambda: True)
    monkeypatch.setattr(_accel_metal, "metal_unchunked_max_len", lambda *a, **kw: pytest.fail("unexpected Metal probe"))
    assert af2.resolve_subbatch_size(n_res, "auto", fast_kernels=True, attention_backend="chunked") is None
    assert af2.resolve_subbatch_size(n_res, "auto", fast_kernels=True, attention_backend="stock") is None


def test_resolve_subbatch_above_384_still_uses_cuda_tier_policy(monkeypatch):
    calls = []
    monkeypatch.setattr(af2._apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(cuda, "is_cuda_backend", lambda: True)
    monkeypatch.setattr(cuda, "cueq_tri_attn_available", lambda: True)

    def fake_max_len(*, is_inference=False):
        calls.append(is_inference)
        return 640 if is_inference else 480

    monkeypatch.setattr(cuda, "recommended_cuda_unchunked_max_len", fake_max_len)
    assert af2.resolve_subbatch_size(385, "auto", fast_kernels=True, attention_backend="cudnn", is_inference=False) is None
    assert af2.resolve_subbatch_size(512, "auto", fast_kernels=True, attention_backend="cudnn", is_inference=False) == 256
    assert af2.resolve_subbatch_size(512, "auto", fast_kernels=True, attention_backend="cudnn", is_inference=True) is None
    assert af2.resolve_subbatch_size(672, "auto", fast_kernels=True, attention_backend="cudnn", is_inference=True) == 256
    assert calls == [False, False, True, True]


def test_predict_avoids_repeated_vram_probes_below_and_above_384(monkeypatch):
    probe_calls = []
    monkeypatch.setattr(af2._apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(cuda, "is_cuda_backend", lambda: True)
    monkeypatch.setattr(cuda, "cueq_tri_attn_available", lambda: True)
    monkeypatch.setattr(cuda, "_preload_nvidia_pip_libs", lambda: 0)
    monkeypatch.setattr(cuda, "configure_cuda_async_mempool_release_threshold", lambda: False)

    def spy_max_len(*, is_inference=False):
        probe_calls.append(is_inference)
        return 768

    monkeypatch.setattr(cuda, "recommended_cuda_unchunked_max_len", spy_max_len)
    monkeypatch.setattr(af2.af_data, "get_model_haiku_params", lambda **kw: {"p": jnp.zeros((1,))})
    monkeypatch.setattr(af2.af_model, "RunModel", lambda cfg, params=None, use_multimer=False: SimpleNamespace(config=cfg))

    # Model initialization (resolve_subbatch_size(4, ...)) must make 0 probes
    model = af2.AlphaFoldDesignModel(
        ("model_3_multimer_v3", "model_4_multimer_v3", "model_5_multimer_v3"),
        data_dir="fixture-only",
        num_recycle=0,
        dropout=False,
        length_bucket_size=32,
        attention_backend="cudnn",
        subbatch_size="auto",
        is_validation=True,
    )
    assert probe_calls == []

    monkeypatch.setattr(model, "_compiled_complex_prediction", _fake_pred_factory())

    # Small complex (192 aa <= 384): 0 probes across repeated calls & models
    p_small = _make_protein(179)
    for m in ("model_3_multimer_v3", "model_4_multimer_v3", "model_5_multimer_v3", "model_3_multimer_v3"):
        model.predict({"complex": {"B": p_small}}, model=m)
    assert probe_calls == []

    # Medium complex (457 -> 480 aa > 384): 1 probe on first cold compile, 0 on all cached calls across same model family
    p_med = _make_protein(457)
    model.predict({"complex": {"B": p_med}}, model="model_3_multimer_v3", compile_only=True)
    assert probe_calls == [True]
    for m in ("model_3_multimer_v3", "model_4_multimer_v3", "model_5_multimer_v3", "model_3_multimer_v3"):
        model.predict({"complex": {"B": p_med}}, model=m)
    assert probe_calls == [True]


def test_predict_skips_vram_probe_when_learned_subbatch_set_and_reprobes_after_lru_eviction(monkeypatch):
    probe_calls = []
    monkeypatch.setattr(af2._apple, "is_metal_backend", lambda: False)
    monkeypatch.setattr(cuda, "is_cuda_backend", lambda: True)
    monkeypatch.setattr(cuda, "cueq_tri_attn_available", lambda: True)
    monkeypatch.setattr(cuda, "_preload_nvidia_pip_libs", lambda: 0)
    monkeypatch.setattr(cuda, "configure_cuda_async_mempool_release_threshold", lambda: False)

    def spy_max_len(*, is_inference=False):
        probe_calls.append(is_inference)
        return 768

    monkeypatch.setattr(cuda, "recommended_cuda_unchunked_max_len", spy_max_len)
    monkeypatch.setattr(af2.af_data, "get_model_haiku_params", lambda **kw: {"p": jnp.zeros((1,))})
    monkeypatch.setattr(af2.af_model, "RunModel", lambda cfg, params=None, use_multimer=False: SimpleNamespace(config=cfg))

    # Case 1: OOM step-down at 480 aa learns 128; subsequent calls make 0 probes
    model = af2.AlphaFoldDesignModel(
        "model_1_multimer_v3",
        data_dir="fixture-only",
        num_recycle=0,
        dropout=False,
        length_bucket_size=32,
        attention_backend="cudnn",
        subbatch_size="auto",
        is_validation=True,
    )
    log = []
    monkeypatch.setattr(model, "_compiled_complex_prediction", _fake_pred_factory(fail_subbatches=(None, 256), log_subbatches=log))
    p457 = _make_protein(457)
    model.predict({"complex": {"B": p457}}, model="model_1_multimer_v3")
    assert probe_calls == [True]
    assert [sb for _, _, sb in log] == [None, 256, 128]
    log.clear()
    model.predict({"complex": {"B": p457}}, model="model_1_multimer_v3")
    assert probe_calls == [True]  # no second probe!
    assert [sb for _, _, sb in log] == [128]

    # Case 2: Externally pre-populated learned_subbatch (empty _prediction_default_subbatch) makes 0 probes
    model2 = af2.AlphaFoldDesignModel(
        "model_1_multimer_v3",
        data_dir="fixture-only",
        num_recycle=0,
        dropout=False,
        length_bucket_size=32,
        attention_backend="cudnn",
        subbatch_size="auto",
        is_validation=True,
    )
    probe_calls.clear()
    log2 = []
    monkeypatch.setattr(model2, "_compiled_complex_prediction", _fake_pred_factory(log_subbatches=log2))
    base_key = model2._prediction_base_shape_key(
        "model_1_multimer_v3", 480, num_recycle=0, target_flexibility=False, large_complex_initialization=False, static_no_dropout=True,
    )
    model2.prediction_shape_subbatch[base_key] = 256
    model2.predict({"complex": {"B": p457}}, model="model_1_multimer_v3")
    assert probe_calls == []
    assert [sb for _, _, sb in log2] == [256]

    # Case 3: LRU eviction of cached 480 aa shape triggers a fresh live VRAM probe on re-entry
    model_lru = af2.AlphaFoldDesignModel(
        "model_1_multimer_v3",
        data_dir="fixture-only",
        num_recycle=0,
        dropout=False,
        length_bucket_size=32,
        max_cache_size=1,
        attention_backend="cudnn",
        subbatch_size="auto",
        is_validation=True,
    )
    probe_calls.clear()
    monkeypatch.setattr(model_lru, "_compiled_complex_prediction", _fake_pred_factory())
    p500 = _make_protein(500)
    model_lru.predict({"complex": {"B": p457}}, model="model_1_multimer_v3")  # probe 1 (480)
    model_lru.predict({"complex": {"B": p457}}, model="model_1_multimer_v3")  # cached -> no probe
    assert len(probe_calls) == 1
    model_lru.predict({"complex": {"B": p500}}, model="model_1_multimer_v3")  # probe 2 (512), evicts 480
    assert len(probe_calls) == 2
    model_lru.predict({"complex": {"B": p457}}, model="model_1_multimer_v3")  # evicted -> probe 3 (480)
    assert len(probe_calls) == 3

    # Case 4: Explicit subbatch_size != 'auto' never probes even above 384
    model_exp = af2.AlphaFoldDesignModel(
        "model_1_multimer_v3",
        data_dir="fixture-only",
        num_recycle=0,
        dropout=False,
        length_bucket_size=32,
        attention_backend="cudnn",
        subbatch_size=None,
        is_validation=True,
    )
    probe_calls.clear()
    monkeypatch.setattr(model_exp, "_compiled_complex_prediction", _fake_pred_factory())
    model_exp.predict({"complex": {"B": p457}}, model="model_1_multimer_v3")
    assert probe_calls == []


def test_campaign_length_buckets_align_with_complex_padding_for_fixed_targets():
    # hPDL1 (115 aa) + binder [60..100] with bucket=32 -> 192 (60..77) and 224 (78..100)
    pdl1_settings = read_settings("examples/pdl1.json", {"binder_lengths": [60, 100]})
    buckets = design_workers.campaign_length_buckets(pdl1_settings)
    assert buckets == (tuple(range(60, 78)), tuple(range(78, 101)))

    # Verify every length in each worker bucket pads to the exact same complex total in af2.padded_prediction_complex
    target_115 = _make_protein(115, designed=False)
    for bucket in buckets:
        padded_totals = {
            sum(len(p) for p in af2.padded_prediction_complex({"binder": _make_protein(b), "target": target_115}, 32).values())
            for b in bucket
        }
        assert len(padded_totals) == 1

    # hIL2R (387 aa) + binder [60..100] with bucket=32 -> 448 (60..61), 480 (62..93), 512 (94..100)
    il2r_settings = read_settings("examples/il2_receptor.json", {"binder_lengths": [60, 100]})
    il2r_buckets = design_workers.campaign_length_buckets(il2r_settings)
    assert il2r_buckets == (tuple(range(60, 62)), tuple(range(62, 94)), tuple(range(94, 101)))

    # Custom length_bucket_size=16 on hPDL1 (115 aa): 176 (60..61), 192 (62..77), 208 (78..93), 224 (94..100)
    pdl1_b16 = read_settings("examples/pdl1.json", {"binder_lengths": [60, 100], "length_bucket_size": 16})
    assert design_workers.campaign_length_buckets(pdl1_b16) == (
        tuple(range(60, 62)),
        tuple(range(62, 78)),
        tuple(range(78, 94)),
        tuple(range(94, 101)),
    )


def test_campaign_length_buckets_fallbacks_and_no_extra_io(monkeypatch, capsys):
    # Target-less synthetic settings -> binder-length bucketing
    assert design_workers.campaign_length_buckets({"binder_lengths": [60, 100]}) == (
        tuple(range(60, 65)),
        tuple(range(65, 97)),
        tuple(range(97, 101)),
    )

    # Homotrimer (copies=3) -> binder-length bucketing matching per-chain padding
    trimer_settings = read_settings("examples/pdl1_homotrimer.json", {"binder_lengths": [60, 100]})
    assert design_workers.campaign_length_buckets(trimer_settings) == (
        tuple(range(60, 65)),
        tuple(range(65, 97)),
        tuple(range(97, 101)),
    )

    # Multi-length ortholog targets (115 vs 116 -> target_pad_length=128) -> binder-length bucketing
    ortholog_settings = read_settings("examples/pdl1_ortholog_pair.json", {"binder_lengths": [60, 100]})
    assert design_workers.campaign_length_buckets(ortholog_settings) == (
        tuple(range(60, 65)),
        tuple(range(65, 97)),
        tuple(range(97, 101)),
    )

    # Disordered cropped target -> binder-length bucketing (variable target length)
    idr_settings = read_settings("examples/dynorphin_idr.json", {"binder_lengths": [60, 100]})
    assert design_workers.campaign_length_buckets(idr_settings) == (
        tuple(range(60, 65)),
        tuple(range(65, 97)),
        tuple(range(97, 101)),
    )

    # Scaffolded binder (VHH) -> empty buckets
    vhh_settings = read_settings("examples/pdl1_vhh.json")
    assert design_workers.campaign_length_buckets(vhh_settings) == ()

    # Fixed-length campaign -> skips prepare_targets completely
    from bindcraft import protein_preparation

    monkeypatch.setattr(protein_preparation, "prepare_targets", lambda *a, **kw: pytest.fail("unexpected target load"))
    fixed_settings = read_settings("examples/pdl1.json", {"binder_lengths": [64, 64]})
    assert design_workers.campaign_length_buckets(fixed_settings) == ((64,),)

    # Coldspots must NOT print to stdout during worker bucket planning
    monkeypatch.undo()
    coldspot_settings = read_settings("examples/il7ra_focused_epitope.json", {"binder_lengths": [60, 100]})
    buckets = design_workers.campaign_length_buckets(coldspot_settings)
    assert sum(len(b) for b in buckets) == 41
    assert capsys.readouterr().out == ""

    # Unreadable target structure path falls back gracefully to binder-length bucketing
    bad_target_settings = {
        "binder_lengths": [60, 100],
        "targets": [{"name": "missing", "target_path": "/nonexistent/target.pdb"}],
    }
    assert design_workers.campaign_length_buckets(bad_target_settings) == (
        tuple(range(60, 65)),
        tuple(range(65, 97)),
        tuple(range(97, 101)),
    )
