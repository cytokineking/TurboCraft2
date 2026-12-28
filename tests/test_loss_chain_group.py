"""The backward scatter must agree with the selected rows, including across gaps."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bindcraft.loss import _chain_group_metric, chain_group_rows


@pytest.mark.parametrize("chains", [("B", "C"), ("B", "D")])
def test_distogram_chain_group_exact_value_and_gradient(chains):
    lengths = {"A": range(3), "B": range(5), "C": range(4), "D": range(6)}
    rows = chain_group_rows(lengths, chains)
    metric = jax.random.normal(jax.random.PRNGKey(23), (18, 18, 64), dtype=jnp.float32)

    def loss(x, select):
        y = select(x)
        return jnp.sum(y * y), y

    step = jax.jit(jax.value_and_grad(loss, has_aux=True), static_argnums=1)
    expected = step(metric, lambda x: x[rows[:, None], rows[None, :]])
    actual = step(metric, lambda x: _chain_group_metric(x, lengths, chains, pair=True))
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(a, b)
