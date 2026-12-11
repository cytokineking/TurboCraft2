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

"""A collection of utilities surrounding PRNG usage in protein folding."""

import os
import haiku as hk
import jax
import numpy as np

_FALSE_VALUES = frozenset({'0', 'false', 'f', 'no', 'n', 'off'})


def skip_dead_dropout_enabled() -> bool:
  """Return False only when BC2_SKIP_DEAD_DROPOUT explicitly disables dead-dropout bypass."""
  return os.environ.get('BC2_SKIP_DEAD_DROPOUT', '1').strip().lower() not in _FALSE_VALUES


def should_skip_dropout(rate, global_config, use_dropout) -> bool:
  """Return True when dropout is provably a no-op and dead-dropout bypass is enabled.

  Never calls ``bool()`` or ``float()`` on a JAX array/tracer; only known static
  scalar zeros and static Python/NumPy booleans trigger the compile-time bypass.
  """
  if not skip_dead_dropout_enabled():
    return False
  if (
      isinstance(rate, (int, float, np.integer, np.floating))
      and not isinstance(rate, bool)
      and float(rate) == 0.0
  ):
    return True
  if global_config is not None:
    deterministic = (
        global_config.get('deterministic', False)
        if hasattr(global_config, 'get')
        else getattr(global_config, 'deterministic', False)
    )
    if isinstance(deterministic, (bool, np.bool_)) and bool(deterministic):
      return True
  if isinstance(use_dropout, (bool, np.bool_)) and not bool(use_dropout):
    return True
  return False


def safe_dropout(*, tensor, safe_key, rate):
  """Applies dropout to a tensor."""
  keep_rate = 1.0 - rate
  keep = jax.random.bernoulli(safe_key.get(), keep_rate, shape=tensor.shape)
  return keep * tensor / keep_rate

class SafeKey:
  """Safety wrapper for PRNG keys."""

  def __init__(self, key):
    self._key = key
    self._used = False

  def _assert_not_used(self):
    if self._used:
      raise RuntimeError('Random key has been used previously.')

  def get(self):
    self._assert_not_used()
    self._used = True
    return self._key

  def split(self, num_keys=2):
    self._assert_not_used()
    self._used = True
    new_keys = jax.random.split(self._key, num_keys)
    return jax.tree_util.tree_map(SafeKey, tuple(new_keys))

  def duplicate(self, num_keys=2):
    self._assert_not_used()
    self._used = True
    return tuple(SafeKey(self._key) for _ in range(num_keys))


def _safe_key_flatten(safe_key):
  # Flatten transfers "ownership" to the tree
  return (safe_key._key,), safe_key._used  # pylint: disable=protected-access


def _safe_key_unflatten(aux_data, children):
  ret = SafeKey(children[0])
  ret._used = aux_data  # pylint: disable=protected-access
  return ret


jax.tree_util.register_pytree_node(
    SafeKey, _safe_key_flatten, _safe_key_unflatten)

