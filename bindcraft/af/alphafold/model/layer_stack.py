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
# Modified for TurboCraft2 (split-stack hk.scan seam for adaptive rematerialization);
# Ariax Bio, LLC modifications are governed by LICENSE; underlying AlphaFold 2 code
# remains governed by the Apache License, Version 2.0 above.

"""Function to stack repeats of a layer function without shared parameters."""

import collections
import contextlib
import functools
import inspect
from typing import Any, Callable, Optional, Tuple, Union

import haiku as hk
import jax
import jax.numpy as jnp

LayerStackCarry = collections.namedtuple('LayerStackCarry', ['x', 'rng'])
LayerStackScanned = collections.namedtuple('LayerStackScanned',
                                           ['i', 'args_ys'])

# WrappedFn should take in arbitrarily nested `jnp.ndarray`, and return the
# exact same type. We cannot express this with `typing`. So we just use it
# to inform the user. In reality, the typing below will accept anything.
NestedArray = Any
WrappedFn = Callable[..., Union[NestedArray, Tuple[NestedArray]]]


def _check_no_varargs(f):
  if list(inspect.signature(
      f).parameters.values())[0].kind == inspect.Parameter.VAR_POSITIONAL:
    raise ValueError(
        'The function `f` should not have any `varargs` (that is *args) '
        'argument. Instead, it should only use explicit positional'
        'arguments.')


@contextlib.contextmanager
def nullcontext():
  yield


def maybe_with_rng(key):
  if key is not None:
    return hk.with_rng(key)
  else:
    return nullcontext()


def maybe_fold_in(key, data):
  if key is not None:
    return jax.random.fold_in(key, data)
  else:
    return None


class _LayerStack(hk.Module):
  """Module to compose parameterized functions, implemented as a scan."""

  def __init__(self,
               count: int,
               unroll: int,
               name: Optional[str] = None,
               use_rng: bool = True):
    """Iterate a function `f` `count` times, with non-shared parameters."""
    super().__init__(name=name)
    self._count = count
    self._unroll = unroll
    self._use_rng = bool(use_rng)

  def __call__(self, x, *args_ys):
    count = self._count
    if hk.running_init():
      # At initialization time, we run just one layer but add an extra first
      # dimension to every initialized tensor, making sure to use different
      # random keys for different slices.
      def creator(next_creator, shape, dtype, init, context):
        del context

        def multi_init(shape, dtype):
          assert shape[0] == count
          key = hk.maybe_next_rng_key()

          def rng_context_init(slice_idx):
            slice_key = maybe_fold_in(key, slice_idx)
            with maybe_with_rng(slice_key):
              return init(shape[1:], dtype)

          return jax.vmap(rng_context_init)(jnp.arange(count))

        return next_creator((count,) + tuple(shape), dtype, multi_init)

      def getter(next_getter, value, context):
        trailing_dims = len(context.original_shape) + 1
        sliced_value = jax.lax.index_in_dim(
            value, index=0, axis=value.ndim - trailing_dims, keepdims=False)
        return next_getter(sliced_value)

      with hk.experimental.custom_creator(
          creator), hk.experimental.custom_getter(getter):
        if len(args_ys) == 1 and args_ys[0] is None:
          args0 = (None,)
        else:
          args0 = [
              jax.lax.dynamic_index_in_dim(ys, 0, keepdims=False)
              for ys in args_ys
          ]
        x, z = self._call_wrapped(x, *args0)
        if z is None:
          return x, z

        # Broadcast state to hold each layer state.
        def broadcast_state(layer_state):
          return jnp.broadcast_to(
              layer_state, [count,] + list(layer_state.shape))
        zs = jax.tree_util.tree_map(broadcast_state, z)
        return x, zs
    else:
      # Use scan during apply, threading through random seed so that it's
      # unique for each layer.
      def layer(carry: LayerStackCarry, scanned: LayerStackScanned):
        rng = carry.rng

        def getter(next_getter, value, context):
          # Getter slices the full param at the current loop index.
          trailing_dims = len(context.original_shape) + 1
          assert value.shape[value.ndim - trailing_dims] == count, (
              f'Attempting to use a parameter stack of size '
              f'{value.shape[value.ndim - trailing_dims]} for a LayerStack of '
              f'size {count}.')

          sliced_value = jax.lax.dynamic_index_in_dim(
              value, scanned.i, axis=value.ndim - trailing_dims, keepdims=False)
          return next_getter(sliced_value)

        with hk.experimental.custom_getter(getter):
          if rng is None:
            out_x, z = self._call_wrapped(carry.x, *scanned.args_ys)
          else:
            rng, rng_ = jax.random.split(rng)
            with hk.with_rng(rng_):
              out_x, z = self._call_wrapped(carry.x, *scanned.args_ys)
        return LayerStackCarry(x=out_x, rng=rng), z

      carry = LayerStackCarry(
          x=x, rng=hk.maybe_next_rng_key() if self._use_rng else None)
      scanned = LayerStackScanned(i=jnp.arange(count, dtype=jnp.int32),
                                  args_ys=args_ys)

      # Always use hk.scan (never raw jax.lax.scan): Haiku's internal trace-level
      # and parameter frame stay consistent under JAX AOT lower().compile(), and
      # hk.remat / nested Haiku modules inside `layer` require hk.scan's
      # internal_state threading and push_jax_trace_level() to avoid leaking
      # uint32[2] RNG tracers. When self._use_rng is False, carry.rng is None so
      # per-layer PRNG splits are skipped.
      carry, zs = hk.scan(
          layer, carry, scanned, length=count, unroll=self._unroll)
      return carry.x, zs

  def _call_wrapped(self,
                    x: jnp.ndarray,
                    *args,
                    ) -> Tuple[jnp.ndarray, Optional[jnp.ndarray]]:
    raise NotImplementedError()


class _LayerStackNoState(_LayerStack):
  """_LayerStack impl with no per-layer state provided to the function."""

  def __init__(self,
               f: WrappedFn,
               count: int,
               unroll: int,
               name: Optional[str] = None,
               use_rng: bool = True):
    super().__init__(count=count, unroll=unroll, name=name, use_rng=use_rng)
    _check_no_varargs(f)
    self._f = f

  @hk.transparent
  def _call_wrapped(self, args, y):
    del y
    ret = self._f(*args)
    if len(args) == 1:
      # If the function takes a single argument, the wrapped function receives
      # a tuple of length 1, and therefore it must return a tuple of length 1.
      ret = (ret,)
    return ret, None


class _LayerStackWithState(_LayerStack):
  """_LayerStack impl with per-layer state provided to the function."""

  def __init__(self,
               f: WrappedFn,
               count: int,
               unroll: int,
               name: Optional[str] = None,
               use_rng: bool = True):
    super().__init__(count=count, unroll=unroll, name=name, use_rng=use_rng)
    self._f = f

  @hk.transparent
  def _call_wrapped(self, x, *args):
    return self._f(x, *args)


def _effective_unroll(unroll: Any, length: int) -> Any:
  if isinstance(unroll, bool):
    return unroll
  if isinstance(unroll, int):
    return max(1, min(unroll, length))
  return unroll


class _SplitLayerStackNoState(_LayerStack):
  """Two-stage no-state LayerStack sharing a single ``(count, ...)`` parameter stack.

  During ``init``, delegates directly to ``_LayerStack.__call__`` so parameter keys,
  ``(count, ...)`` stacked shapes, and per-layer initialization RNG match stock
  ``_LayerStackNoState`` bit-for-bit.

  During ``apply``, executes blocks ``[0, count - tail_count)`` and
  ``[count - tail_count, count)`` as two chained ``hk.scan`` stages over the same
  stacked parameters while preserving global block indices and threading the exact
  Haiku RNG carry across the split boundary.
  """

  def __init__(
      self,
      f: WrappedFn,
      count: int,
      tail_count: int,
      unroll: int = 1,
      head_wrapper: Optional[Callable[[WrappedFn], WrappedFn]] = None,
      tail_wrapper: Optional[Callable[[WrappedFn], WrappedFn]] = None,
      head_context: Optional[Callable[[], contextlib.AbstractContextManager]] = None,
      tail_context: Optional[Callable[[], contextlib.AbstractContextManager]] = None,
      name: Optional[str] = None,
      use_rng: bool = True,
  ):
    super().__init__(
        count=count,
        unroll=unroll,
        name=name if name is not None else '__layer_stack_no_state',
        use_rng=use_rng,
    )
    _check_no_varargs(f)
    self._f = f
    self._tail_count = max(0, min(int(count), int(tail_count)))
    self._head_wrapper = head_wrapper
    self._tail_wrapper = tail_wrapper
    self._head_context = head_context
    self._tail_context = tail_context

  @hk.transparent
  def _call_wrapped(self, args, y):
    del y
    ret = self._f(*args)
    if len(args) == 1:
      ret = (ret,)
    return ret, None

  def __call__(self, x, *args_ys):
    if hk.running_init():
      init_ctx = self._head_context() if self._head_context is not None else nullcontext()
      with init_ctx:
        return super().__call__(x, *args_ys)

    count = self._count
    if count <= 0:
      return x, None

    head_count = count - self._tail_count
    tail_count = self._tail_count

    def _make_layer(wrapped_f):
      def layer(carry: LayerStackCarry, scanned: LayerStackScanned):
        rng = carry.rng

        def getter(next_getter, value, context):
          trailing_dims = len(context.original_shape) + 1
          assert value.shape[value.ndim - trailing_dims] == count, (
              f'Attempting to use a parameter stack of size '
              f'{value.shape[value.ndim - trailing_dims]} for a LayerStack of '
              f'size {count}.'
          )
          sliced_value = jax.lax.dynamic_index_in_dim(
              value, scanned.i, axis=value.ndim - trailing_dims, keepdims=False
          )
          return next_getter(sliced_value)

        with hk.experimental.custom_getter(getter):
          if rng is None:
            ret = wrapped_f(*carry.x)
          else:
            rng, rng_ = jax.random.split(rng)
            with hk.with_rng(rng_):
              ret = wrapped_f(*carry.x)
        if len(carry.x) == 1:
          ret = (ret,)
        return LayerStackCarry(x=ret, rng=rng), None

      return layer

    carry = LayerStackCarry(
        x=x, rng=hk.maybe_next_rng_key() if self._use_rng else None)

    # Always use hk.scan (never raw jax.lax.scan): hk.remat and nested Haiku
    # modules inside `layer` require hk.scan's internal_state threading and
    # push_jax_trace_level() to avoid leaking RNG tracers (Metal 65061e3).
    if head_count > 0:
      head_f = self._head_wrapper(self._f) if self._head_wrapper is not None else self._f
      scanned_head = LayerStackScanned(
          i=jnp.arange(0, head_count, dtype=jnp.int32),
          args_ys=None,
      )
      ctx = self._head_context() if self._head_context is not None else nullcontext()
      with ctx:
        carry, _ = hk.scan(
            _make_layer(head_f),
            carry,
            scanned_head,
            length=head_count,
            unroll=_effective_unroll(self._unroll, head_count),
        )

    if tail_count > 0:
      tail_f = self._tail_wrapper(self._f) if self._tail_wrapper is not None else self._f
      scanned_tail = LayerStackScanned(
          i=jnp.arange(head_count, count, dtype=jnp.int32),
          args_ys=None,
      )
      ctx = self._tail_context() if self._tail_context is not None else nullcontext()
      with ctx:
        carry, _ = hk.scan(
            _make_layer(tail_f),
            carry,
            scanned_tail,
            length=tail_count,
            unroll=_effective_unroll(self._unroll, tail_count),
        )

    return carry.x, None


def split_layer_stack(
    num_layers: int,
    tail_count: int,
    *,
    unroll: int = 1,
    head_wrapper: Optional[Callable[[WrappedFn], WrappedFn]] = None,
    tail_wrapper: Optional[Callable[[WrappedFn], WrappedFn]] = None,
    head_context: Optional[Callable[[], contextlib.AbstractContextManager]] = None,
    tail_context: Optional[Callable[[], contextlib.AbstractContextManager]] = None,
    name: Optional[str] = None,
    use_rng: bool = True,
):
  """No-state LayerStack running ``num_layers - tail_count`` head + ``tail_count`` tail layers.

  Preserves the exact ``(num_layers, ...)`` Haiku parameter stack, global layer indices,
  ``hk.running_init()`` behavior, and ``hk.scan`` RNG carry across the split seam.
  """
  def iterate(f):
    _check_no_varargs(f)

    @functools.wraps(f)
    def wrapped(*args):
      ret = _SplitLayerStackNoState(
          f,
          count=num_layers,
          tail_count=tail_count,
          unroll=unroll,
          head_wrapper=head_wrapper,
          tail_wrapper=tail_wrapper,
          head_context=head_context,
          tail_context=tail_context,
          name=name,
          use_rng=use_rng,
      )(args, None)[0]
      if len(args) == 1:
        ret = ret[0]
      return ret

    return wrapped

  return iterate


class _AlternatingLayerStackNoState(_LayerStack):
  """Paired even/odd no-state LayerStack sharing a single ``(count, ...)`` parameter stack.

  During ``init``, delegates directly to ``_LayerStack.__call__`` so parameter keys,
  ``(count, ...)`` stacked shapes, and per-layer initialization RNG match stock
  ``_LayerStackNoState`` bit-for-bit.

  During ``apply``, executes layer pairs ``(2k, 2k + 1)`` inside a single
  ``hk.scan(length=count // 2)`` over the exact same stacked parameters while
  preserving global block indices and sequential per-layer ``jax.random.split``
  PRNG advancement. If ``count`` is odd, the final even-indexed layer runs after
  the scan with ``even_wrapper`` / ``even_context``.
  """

  def __init__(
      self,
      f: WrappedFn,
      count: int,
      unroll: int = 1,
      even_wrapper: Optional[Callable[[WrappedFn], WrappedFn]] = None,
      odd_wrapper: Optional[Callable[[WrappedFn], WrappedFn]] = None,
      even_context: Optional[Callable[[], contextlib.AbstractContextManager]] = None,
      odd_context: Optional[Callable[[], contextlib.AbstractContextManager]] = None,
      name: Optional[str] = None,
      use_rng: bool = True,
  ):
    super().__init__(
        count=count,
        unroll=unroll,
        name=name if name is not None else '__layer_stack_no_state',
        use_rng=use_rng,
    )
    _check_no_varargs(f)
    self._f = f
    self._even_wrapper = even_wrapper
    self._odd_wrapper = odd_wrapper
    self._even_context = even_context
    self._odd_context = odd_context

  @hk.transparent
  def _call_wrapped(self, args, y):
    del y
    ret = self._f(*args)
    if len(args) == 1:
      ret = (ret,)
    return ret, None

  def __call__(self, x, *args_ys):
    if hk.running_init():
      init_ctx = self._even_context() if self._even_context is not None else nullcontext()
      with init_ctx:
        return super().__call__(x, *args_ys)

    count = self._count
    if count <= 0:
      return x, None

    even_f = self._even_wrapper(self._f) if self._even_wrapper is not None else self._f
    odd_f = self._odd_wrapper(self._f) if self._odd_wrapper is not None else self._f

    def _run_one(wrapped_f, ctx_factory, carry_x, rng, layer_idx):
      def getter(next_getter, value, context):
        trailing_dims = len(context.original_shape) + 1
        assert value.shape[value.ndim - trailing_dims] == count, (
            f'Attempting to use a parameter stack of size '
            f'{value.shape[value.ndim - trailing_dims]} for a LayerStack of '
            f'size {count}.'
        )
        sliced_value = jax.lax.dynamic_index_in_dim(
            value, layer_idx, axis=value.ndim - trailing_dims, keepdims=False
        )
        return next_getter(sliced_value)

      ctx = ctx_factory() if ctx_factory is not None else nullcontext()
      with hk.experimental.custom_getter(getter), ctx:
        if rng is None:
          ret = wrapped_f(*carry_x)
        else:
          rng, rng_ = jax.random.split(rng)
          with hk.with_rng(rng_):
            ret = wrapped_f(*carry_x)
      if len(carry_x) == 1:
        ret = (ret,)
      return ret, rng

    carry = LayerStackCarry(
        x=x, rng=hk.maybe_next_rng_key() if self._use_rng else None)

    num_pairs = count // 2
    if num_pairs > 0:
      def pair_layer(carry_in: LayerStackCarry, scanned: LayerStackScanned):
        x_mid, rng_mid = _run_one(
            even_f, self._even_context, carry_in.x, carry_in.rng, scanned.i
        )
        x_out, rng_out = _run_one(
            odd_f, self._odd_context, x_mid, rng_mid, scanned.i + jnp.int32(1)
        )
        return LayerStackCarry(x=x_out, rng=rng_out), None

      scanned_pairs = LayerStackScanned(
          i=jnp.arange(0, 2 * num_pairs, 2, dtype=jnp.int32),
          args_ys=None,
      )
      carry, _ = hk.scan(
          pair_layer,
          carry,
          scanned_pairs,
          length=num_pairs,
          unroll=_effective_unroll(self._unroll, num_pairs),
      )

    if count % 2 == 1:
      def last_layer(carry_in: LayerStackCarry, scanned: LayerStackScanned):
        x_out, rng_out = _run_one(
            even_f, self._even_context, carry_in.x, carry_in.rng, scanned.i
        )
        return LayerStackCarry(x=x_out, rng=rng_out), None

      scanned_last = LayerStackScanned(
          i=jnp.array([count - 1], dtype=jnp.int32),
          args_ys=None,
      )
      carry, _ = hk.scan(last_layer, carry, scanned_last, length=1, unroll=1)

    return carry.x, None


def alternating_layer_stack(
    num_layers: int,
    *,
    unroll: int = 1,
    even_wrapper: Optional[Callable[[WrappedFn], WrappedFn]] = None,
    odd_wrapper: Optional[Callable[[WrappedFn], WrappedFn]] = None,
    even_context: Optional[Callable[[], contextlib.AbstractContextManager]] = None,
    odd_context: Optional[Callable[[], contextlib.AbstractContextManager]] = None,
    name: Optional[str] = None,
    use_rng: bool = True,
):
  """No-state LayerStack alternating ``even_wrapper`` (2k) and ``odd_wrapper`` (2k+1).

  Preserves the exact ``(num_layers, ...)`` Haiku parameter stack, global layer indices,
  ``hk.running_init()`` behavior, and per-layer ``hk.scan`` RNG advancement.
  """
  def iterate(f):
    _check_no_varargs(f)

    @functools.wraps(f)
    def wrapped(*args):
      ret = _AlternatingLayerStackNoState(
          f,
          count=num_layers,
          unroll=unroll,
          even_wrapper=even_wrapper,
          odd_wrapper=odd_wrapper,
          even_context=even_context,
          odd_context=odd_context,
          name=name,
          use_rng=use_rng,
      )(args, None)[0]
      if len(args) == 1:
        ret = ret[0]
      return ret

    return wrapped

  return iterate


def layer_stack(num_layers: int,
                with_state=False,
                unroll: int = 1,
                name: Optional[str] = None,
                use_rng: bool = True):
  """Utility to wrap a Haiku function and recursively apply it to an input.

  A function is valid if it uses only explicit position parameters, and
  its return type matches its input type. The position parameters can be
  arbitrarily nested structures with `jnp.ndarray` at the leaf nodes. Note
  that kwargs are not supported, neither are functions with variable number
  of parameters (specified by `*args`).

  If `with_state=False` then the new, wrapped function can be understood as
  performing the following:
  ```
  for i in range(num_layers):
    x = f(x)
  return x
  ```

  And if `with_state=True`, assuming `f` takes two arguments on top of `x`:
  ```
  for i in range(num_layers):
    x, zs[i] = f(x, ys_0[i], ys_1[i])
  return x, zs
  ```
  The code using `layer_stack` for the above function would be:
  ```
  def f(x, y_0, y_1):
    ...
    return new_x, z
  x, zs = layer_stack.layer_stack(num_layers,
                                  with_state=True)(f)(x, ys_0, ys_1)
  ```

  Crucially, any parameters created inside `f` will not be shared across
  iterations.

  Args:
    num_layers: The number of times to iterate the wrapped function.
    with_state: Whether or not to pass per-layer state to the wrapped function.
    unroll: the unroll used by `scan`.
    name: Name of the Haiku context.

  Returns:
    Callable that will produce a layer stack when called with a valid function.
  """
  def iterate(f):
    if with_state:
      @functools.wraps(f)
      def wrapped(x, *args):
        for ys in args:
          assert ys.shape[0] == num_layers
        return _LayerStackWithState(
            f, num_layers, unroll=unroll, name=name, use_rng=use_rng)(x, *args)
    else:
      _check_no_varargs(f)
      @functools.wraps(f)
      def wrapped(*args):
        ret = _LayerStackNoState(
            f, num_layers, unroll=unroll, name=name, use_rng=use_rng)(args, None)[0]
        if len(args) == 1:
          # If the function takes a single argument, we must also return a
          # single value, and not a tuple of length 1.
          ret = ret[0]
        return ret

    return wrapped
  return iterate
