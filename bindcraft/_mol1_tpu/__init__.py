# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
# Governed by the Ariax Bio Source-Available License 1.1 (see LICENSE).

"""Vendored Cloud TPU Mol-1 inference engine (JAX + Pallas Mosaic).

Ports ``sokrypton/colabfold-cuda``'s fast ``cf-af3 --model=mol1`` execution graph
to Google Cloud TPUs (``v5e``, ``v6e`` Trillium, ``v5p`` Megacore), reusing
``sokrypton/colabfold-cpp``'s pure-CPU ``af3-featurise`` / ``fetch-weights``
front-end and TurboCraft2's ``bindcraft._engine.tpu`` Flash Triangle Attention.
"""
from __future__ import annotations
