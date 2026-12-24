# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
"""Exercise AF2's actual JIT and optimizer on CPU with synthetic model outputs."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from bindcraft import af2, trajectory
from bindcraft.af import accel
from bindcraft.loss import DesignLoss
from bindcraft.protein import ResidueFlags
from bindcraft.sequence_optimization import LogitSequenceOptimizer
from bindcraft.target_schedule import FixedTargetSchedule
from tests.conftest import make_protein


def _key_after(n):
    key = jax.random.PRNGKey(17)
    for _ in range(n):
        key, _ = jax.random.split(key)
    return key


@pytest.fixture
def run_stage(monkeypatch):
    monkeypatch.setenv('BC2_FINITE_GRAD_GUARD', '1')
    monkeypatch.setenv('BC2_FAST_KERNELS', '1')
    monkeypatch.setattr('bindcraft.early_exit.should_evaluate_early_exit_synchronously', lambda: False)
    monkeypatch.setattr(af2.af_data, 'get_model_haiku_params', lambda **kw: {'p': jnp.zeros(1)})
    monkeypatch.setattr(af2.AlphaFoldDesignModel, '_alphafold_runner',
                        lambda self, family, sb, backend=None, **kw: kw.get('force_full_remat', False))
    third_key = _key_after(3)

    def predict(full_remat, params, key, inputs, *args, **kwargs):
        return {
            'structure_module': {'final_atom_positions': inputs['all_atom_positions'],
                                 'final_atom_mask': inputs['all_atom_mask']},
            'metrics': {'iptm': jnp.float32(0.25), 'third': jnp.all(key == third_key),
                        'draw': jax.random.uniform(key), 'full': jnp.asarray(full_remat),
                        'distogram': jnp.float32(0)},
        }

    monkeypatch.setattr(af2, 'recycled_alphafold_outputs', predict)
    monkeypatch.setattr(af2, 'alphafold_prediction_metrics', lambda out, *_: out['metrics'])
    protein = make_protein(6, flags=int(ResidueFlags.DESIGN), seq_dtype=np.float32)
    states = {'complex': {'binder': protein}}

    def run(fused, *, best=False, fault=None, checkpoint=None, iterations=5):
        monkeypatch.setenv('BC2_CUDA_ASYNC_STEP', str(int(fused)))
        model = af2.AlphaFoldDesignModel('model_1_multimer_v3', data_dir='fixture-only',
                                         num_recycle=0, length_bucket_size=8, fast_kernels=True)
        model._cpu_key_device = jax.devices('cpu')[0]
        model.key = _key_after(0)
        opt = LogitSequenceOptimizer(iterations, sequence_optimizer=optax.adam(0.05))
        schedule = FixedTargetSchedule(iterations)
        events, shadow, hooks = {}, {}, []
        model.set_post_first_gradient_hook(lambda: hooks.append(True))

        def loss(inputs, predictions):
            metrics = next(iter(predictions.values())).metrics
            seq = next(iter(next(iter(inputs.values())).values())).sequence
            value = (seq[:6, 0] ** 2 + seq[:6, 1]).sum() + metrics['draw']
            if fault == 'grad':
                delta = seq[0, 0] - jax.lax.stop_gradient(seq[0, 0])
                return value + jnp.sqrt(jnp.where(metrics['third'], delta**2, 1.))
            if fault == 'loss' or (fault == 'retry' and 'distogram' in metrics):
                return value + jnp.where(metrics['third'], jnp.nan, 0.)
            return value

        with accel.fast_kernels_context(True):
            result, preds = trajectory.run_gradient_design_stage(
                states, model, {'objective': DesignLoss(loss, 1., frozenset())}, opt, schedule,
                select_best_round=best, early_exit_outcome=events,
                early_exit_checkpoints=((checkpoint, 0.5),) if checkpoint else (),
                shadow_checkpoint_steps=(3, 7), shadow_checkpoint_values=shadow,
            )
        assert hooks == [True]
        assert model.key.device == model._cpu_key_device
        assert opt.sequence_update_count == schedule.completed_sequence_updates
        return (result['complex']['binder'].sequence, preds['complex'].metrics['draw'],
                model.key, opt.optimizer_state, opt.last_update_valid, opt.sequence_update_count,
                events, shadow, preds['complex'].metrics['full'])

    return run


@pytest.mark.parametrize('fault,checkpoint,best,accepted', [
    (None, None, False, 5), ('retry', None, True, 5), ('loss', None, False, 2),
    ('grad', None, True, 2), (None, 3, True, 3), (None, 7, False, 7),
])
def test_fused_step_parity(run_stage, fault, checkpoint, best, accepted):
    kwargs = dict(fault=fault, checkpoint=checkpoint, best=best, iterations=8 if checkpoint else 5)
    ref = run_stage(False, **kwargs)
    got = run_stage(True, **kwargs)
    assert got[5] == accepted
    assert got[6].get('checkpoint') == checkpoint
    assert got[6:8] == ref[6:8]
    np.testing.assert_array_equal(got[2], _key_after(3 if fault in ('loss', 'grad') else accepted))
    for x, y in zip(jax.tree.leaves(got[:5]), jax.tree.leaves(ref[:5]), strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-6, atol=1e-6)


def test_single_model_sampling_needs_no_host_scalar():
    # Parity alone would miss a synchronizing int(randint(...)) on every step.
    @jax.jit
    def advance(key):
        model = object.__new__(af2.AlphaFoldDesignModel)
        model.models = ('model_1_multimer_v3',)
        model._key = key
        assert model._sample_design_model() == model.models[0]
        return model.key

    np.testing.assert_array_equal(advance(_key_after(0)), _key_after(1))


def test_fused_oom_retries_full_remat_before_narrowing(run_stage, monkeypatch):
    monkeypatch.setenv('BC2_CUDA_REMAT_MODE', 'split')
    monkeypatch.setattr('bindcraft._accel_cuda.foldjet_trimul_enabled', lambda: True)
    block = jax.block_until_ready
    failures = []

    def oom_on_first_launch(payload):
        if isinstance(payload, tuple) and len(payload) == 2 and isinstance(payload[1], tuple) and not failures:
            failures.append(True)
            raise RuntimeError('RESOURCE_EXHAUSTED: synthetic device OOM')
        return block(payload)

    monkeypatch.setattr(jax, 'block_until_ready', oom_on_first_launch)
    result = run_stage(True)
    assert failures and bool(result[-1])
    assert result[5] == 5
    np.testing.assert_array_equal(result[2], _key_after(5))


def test_fused_oom_replays_from_committed_step(run_stage, monkeypatch):
    # Simulate exhaustion after two good steps, including any narrower retries.
    ref = run_stage(False)
    monkeypatch.setenv('BC2_TPU_FENCE_EVERY_STEP', '1')
    block = jax.block_until_ready
    attempts = 0

    def fail_fused(payload):
        nonlocal attempts
        if isinstance(payload, tuple) and len(payload) == 2 and isinstance(payload[1], tuple):
            attempts += 1
            if attempts >= 3:
                raise RuntimeError('RESOURCE_EXHAUSTED: synthetic device OOM')
        return block(payload)

    monkeypatch.setattr(jax, 'block_until_ready', fail_fused)
    got = run_stage(True)
    assert attempts >= 3 and got[5] == 5
    for x, y in zip(jax.tree.leaves(got[:8]), jax.tree.leaves(ref[:8]), strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize('failing_step', [3, 5])
def test_deferred_oom_restores_pending_step(run_stage, monkeypatch, failing_step):
    ref = run_stage(False)
    get = jax.device_get
    reads = 0

    def read(payload):
        nonlocal reads
        if isinstance(payload, tuple) and len(payload) == 2 and getattr(payload[1], 'dtype', None) == jnp.bool_:
            reads += 1
            if reads == failing_step:
                raise RuntimeError('RESOURCE_EXHAUSTED: deferred device OOM')
        return get(payload)

    monkeypatch.setattr(jax, 'device_get', read)
    got = run_stage(True)
    assert reads > failing_step and got[5] == 5
    for x, y in zip(jax.tree.leaves(got[:8]), jax.tree.leaves(ref[:8]), strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-6, atol=1e-6)


def test_command_buffer_opt_in_and_warmup_failure(monkeypatch):
    """Lower actual FFI calls on CPU. Only the CUDA library and registry are synthetic."""
    from types import SimpleNamespace
    from jaxlib import xla_client
    from bindcraft.cuda_foldjet import foldjet_ops as fj

    lib = SimpleNamespace(tc2_fj_trimul_warmup=lambda: 0, tc2_fj_triattn_warmup=lambda: 1,
                          FjTrimulPackHandler=1, FjTrimulFwdHandler=2, FjTrimulFwdNoSaveHandler=3,
                          FjTrimulBwdDxHandler=4, FjTrimulFwdDropHandler=5,
                          FjTrimulFwdNoSaveDropHandler=6, FjTrimulBwdDxDropHandler=7,
                          tc2_fj_trimul_gate_bwd_blocks=lambda *_: 1,
                          tc2_fj_trimul_lnin_bwd_blocks=lambda *_: 1)
    monkeypatch.setattr(fj, '_LIBS', dict(trimul=lib, triattn=lib))
    monkeypatch.setattr(fj, '_META', dict(trimul_sm120=1))
    monkeypatch.setattr(fj, '_REGISTERED', dict(trimul=True, triattn=True))
    monkeypatch.setattr(fj, '_CAPTURE_READY', set())
    monkeypatch.setattr(fj, '_CAPTURE_FAILED', set())
    monkeypatch.setattr('bindcraft._accel_cuda.cuda_compute_capability', lambda: (12, 0))
    registered = {}
    monkeypatch.setattr(jax.ffi, 'pycapsule', lambda x: x)
    monkeypatch.setattr(jax.ffi, 'register_ffi_target',
                        lambda name, obj, **kw: registered.update({name: kw['traits']}))

    def lower():
        def objective(z):
            w = jnp.zeros((256, 128), z.dtype)
            b = jnp.zeros((256,), z.dtype)
            v = jnp.ones((128,), jnp.float32)
            return fj.foldjet_trimul_residual(
                z, jnp.ones((208,), jnp.uint8), outgoing=True, wp=w, bp=b, wg=w, bg=b,
                wo=w[:128], bo=b[:128], wgo=w[:128], bgo=b[:128], gi=v, bi=v, go=v, bo_ln=v,
            ).sum()
        return jax.jit(jax.grad(objective)).lower(jax.ShapeDtypeStruct((208, 208, 128), jnp.bfloat16)).as_text()

    monkeypatch.setenv('BC2_CUDA_FOLDJET_CUBLASLT', '0')
    monkeypatch.setenv('BC2_CUDA_FOLDJET_CMDBUF', '0')
    identity = af2.AlphaFoldDesignModel._cuda_kernel_env_identity()
    assert fj.ensure_registered('trimul') and not registered
    monkeypatch.setenv('BC2_CUDA_FOLDJET_CMDBUF', '1')
    assert identity != af2.AlphaFoldDesignModel._cuda_kernel_env_identity()
    with pytest.warns(RuntimeWarning, match='warmup failed'):
        assert not fj.ensure_registered('triattn')
    assert not registered
    assert fj.ensure_registered('trimul')
    for suffix in ('fwd_drop', 'fwd_nosave_drop', 'bwd_dx_drop'):
        assert registered[f'tc2_fj_trimul_{suffix}_cmd'] == xla_client.CustomCallTargetTraits.COMMAND_BUFFER_COMPATIBLE
    ir = lower()
    for target in ('tc2_fj_trimul_fwd_cmd', 'tc2_fj_trimul_bwd_dx_cmd'):
        assert target in ir
        assert registered[target] == xla_client.CustomCallTargetTraits.COMMAND_BUFFER_COMPATIBLE
    assert '33554432xui8' in ir
    monkeypatch.setenv('BC2_CUDA_FOLDJET_CUBLASLT', '1')
    assert 'tc2_fj_trimul_bwd_dx_cmd' not in lower()
    monkeypatch.setenv('BC2_CUDA_FOLDJET_CMDBUF', '0')
    monkeypatch.setenv('BC2_CUDA_FOLDJET_CUBLASLT', '0')
    assert fj.ensure_registered('triattn')
    assert '_cmd' not in lower()
