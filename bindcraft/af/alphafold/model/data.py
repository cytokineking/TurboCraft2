# Copyright 2021 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modifications Copyright (c) 2026 Ariax Bio, LLC.
# SPDX-License-Identifier: Apache-2.0 AND LicenseRef-AriaxBio-SAL-1.0
# Modified for TurboCraft2 (BF16 weight residency and fast parameter loading);
# Ariax Bio, LLC modifications are governed by LICENSE; underlying AlphaFold 2
# code remains governed by Apache-2.0 (see LICENSES/Apache-2.0.txt).

"""Convenience functions for reading data."""

import os
from typing import List, Optional
from bindcraft.af.alphafold.model import utils
import haiku as hk
import numpy as np
# Internal import (7716).


def casp_model_names(data_dir: str) -> List[str]:
  params = os.listdir(os.path.join(data_dir, 'params'))
  return [os.path.splitext(filename)[0] for filename in params]


def get_model_haiku_params(
    model_name: str,
    data_dir: str,
    fuse: Optional[bool] = None,
    bf16_residency: Optional[bool] = None,
) -> hk.Params:
  """Get the Haiku parameters from a model name."""

  path = os.path.join(data_dir, 'params', f'params_{model_name}.npz')
  if not os.path.isfile(path): path = os.path.join(data_dir, f'params_{model_name}.npz')
  if not os.path.isfile(path): path = os.path.join(data_dir, 'params', f'{model_name}.npz')
  if not os.path.isfile(path): path = os.path.join(data_dir, f'{model_name}.npz')
  if os.path.isfile(path):
    with np.load(path, allow_pickle=False) as params:
      return utils.flat_params_to_haiku(
          params,
          fuse=fuse,
          bf16_residency=bf16_residency,
          model_name=model_name,
      )