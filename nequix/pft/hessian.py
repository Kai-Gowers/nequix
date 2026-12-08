import jax
import jax.numpy as jnp


def hessian_linearized(model, graph, batch_size=None):
    cell_per_edge = jnp.repeat(
        graph.globals["cell"],
        graph.n_edge,
        axis=0,
        total_repeat_length=graph.edges["shifts"].shape[0],
    )
    offsets = jnp.einsum("ij,ijk->ik", graph.edges["shifts"], cell_per_edge)

    def total_energy_fn(positions):
        r = positions[graph.senders] - positions[graph.receivers] + offsets
        node_energies = model.node_energies(
            r, graph.nodes["species"], graph.senders, graph.receivers
        )
        return jnp.sum(node_energies)

    pos = graph.nodes["positions"]
    _, hvp = jax.linearize(jax.grad(total_energy_fn), pos)
    basis = jnp.eye(pos.shape[0] * pos.shape[1]).reshape(-1, *pos.shape)
    return (
        jax.lax.map(hvp, basis, batch_size=batch_size)
        .reshape(pos.shape + pos.shape)  # (n, 3, n, 3)
        .swapaxes(1, 2)  # (n, n, 3, 3)
    )


def _energy_fn(model, graph):
    cell_per_edge = jnp.repeat(
        graph.globals["cell"],
        graph.n_edge,
        axis=0,
        total_repeat_length=graph.edges["shifts"].shape[0],
    )
    offsets = jnp.einsum("ij,ijk->ik", graph.edges["shifts"], cell_per_edge)

    def total_energy_fn(positions):
        r = positions[graph.senders] - positions[graph.receivers] + offsets
        node_energies = model.node_energies(
            r, graph.nodes["species"], graph.senders, graph.receivers
        )
        return jnp.sum(node_energies)

    return total_energy_fn


def hessian_columns(model, graph, tangents):
    """H @ t for a block of tangents (B, n_pad, 3) by forward-over-reverse (jvp of grad).

    Unlike `hessian_linearized`, nothing from the linearization is kept between calls: peak
    memory is ~ one force evaluation plus B tangent copies of the backward pass, so it scales
    with the block size, not with the 3n columns.
    """
    grad_fn = jax.grad(_energy_fn(model, graph))
    pos = graph.nodes["positions"]
    return jax.vmap(lambda t: jax.jvp(grad_fn, (pos,), (t,))[1])(tangents)


def hessian_blocked(model, graph, n_atoms, block_size=64, jit=None):
    """Hessian (n_atoms, n_atoms, 3, 3) of the (padded) graph, `block_size` columns at a time.

    Only the 3 * n_atoms columns of real atoms are computed. The last block is zero-padded so
    every call has the same shape (one compilation). Returns a host numpy float64 array, the same
    layout as `hessian_linearized(...)[:n_atoms, :n_atoms]`.
    """
    import numpy as np

    if jit is None:
        import equinox as eqx

        jit = eqx.filter_jit
    fn = jit(hessian_columns)
    n_pad = graph.nodes["positions"].shape[0]
    ncol = 3 * n_atoms
    out = np.empty((ncol, n_atoms, 3), dtype=np.float64)
    for c0 in range(0, ncol, block_size):
        cols = np.arange(c0, min(c0 + block_size, ncol))
        t = np.zeros((block_size, n_pad * 3), dtype=graph.nodes["positions"].dtype)
        t[np.arange(len(cols)), cols] = 1.0
        h = fn(model, graph, jnp.asarray(t.reshape(block_size, n_pad, 3)))
        out[cols] = np.asarray(h[: len(cols), :n_atoms, :])
    return out.reshape(n_atoms, 3, n_atoms, 3).swapaxes(1, 2)
