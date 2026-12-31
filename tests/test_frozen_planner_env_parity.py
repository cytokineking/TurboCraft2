# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""AF2 must key its caches on the same planner flags as the direct API."""
from bindcraft import af2

from tests.conftest import HAS_ENGINE, requires_engine

if HAS_ENGINE:
    from ariax_formers.jax import batch_runner, trunk_ops

pytestmark = requires_engine


def test_batch_runner_and_af2_share_frozen_planner_env_keys(monkeypatch) -> None:
    py_keys = trunk_ops.FROZEN_PLANNER_ENV_KEYS
    assert batch_runner.FROZEN_PLANNER_ENV_KEYS is py_keys


    # af2 must not duplicate FROZEN_PLANNER_ENV_KEYS locally; it delegates to native_trunk_env_signature().
    assert not hasattr(af2.AlphaFoldDesignModel, "_TM_MR_ENV_KEYS")
    assert not hasattr(af2.AlphaFoldDesignModel, "_NATIVE_TRUNK_ENV_TAIL_LEN")

    sentinels = tuple(f" val_{i} " for i in range(len(py_keys)))
    for key, val in zip(py_keys, sentinels):
        monkeypatch.setenv(key, val)
    sig = trunk_ops.native_trunk_env_signature()
    assert af2.AlphaFoldDesignModel._cuda_kernel_env_identity()[-len(py_keys):] == sentinels
    assert sig[-len(py_keys):] == sentinels
