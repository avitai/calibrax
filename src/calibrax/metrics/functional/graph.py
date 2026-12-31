"""Graph distance metrics -- pure JAX linear algebra on adjacency matrices.

Covers four graph distance categories from the Erlangen Program perspective:

**Between-graph distances** (compare two graphs):
- ``spectral_distance``: Laplacian eigenvalue spectrum comparison
- ``graph_edit_distance_approx``: Spectral relaxation of NP-hard GED

**Within-graph distances** (distance matrix for a single graph):
- ``resistance_distance``: Effective electrical resistance between nodes
- ``shortest_path_distance``: Floyd-Warshall all-pairs shortest paths

All metrics operate on adjacency matrices (square arrays) or graph
Laplacians. No external graph libraries required -- pure JAX.

Registered with ``domain="graph"``.
"""

from __future__ import annotations

import math
from typing import Final

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
from substrax.control_flow import segmented_remat_scan
from substrax.math import pow2_divisor, scaled_norm, working_float_dtype
from substrax.solver import nan_when_false

from calibrax.metrics._utils import _promote_working_float, safe_root


_ADJACENCY_NDIM: Final = 2


def spectral_distance(
    adj_a: ArrayLike,
    adj_b: ArrayLike,
    *,
    num_eigenvalues: int | None = None,
) -> jax.Array:
    """Distance between two graphs based on Laplacian eigenvalue spectra.

    Computes ``||lambda(L_G) - lambda(L_H)||_2`` where ``L = D - A`` is
    the graph Laplacian. Invariant to node permutation (graph isomorphism
    invariant). Complexity: O(n^3) for eigendecomposition.

    Args:
        adj_a: Adjacency matrix of first graph, shape (n, n).
        adj_b: Adjacency matrix of second graph, shape (m, m).
        num_eigenvalues: Number of smallest eigenvalues to compare.
            If None, uses all eigenvalues.

    Returns:
        L2 norm of the eigenvalue spectrum difference. Lower is better.
        0.0 for identical graphs.

    Examples:
        >>> import jax.numpy as jnp
        >>> adj = jnp.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=jnp.float32)
        >>> spectral_distance(adj, adj)
        0.0
    """
    a, b = _promote_working_float(jnp.asarray(adj_a), jnp.asarray(adj_b))
    scale = pow2_divisor(jnp.maximum(jnp.max(jnp.abs(a)), jnp.max(jnp.abs(b))))
    a_scaled = a / scale
    b_scaled = b / scale

    # Compute graph Laplacians: L = D - A
    laplacian_a = jnp.diag(jnp.sum(a_scaled, axis=1)) - a_scaled
    laplacian_b = jnp.diag(jnp.sum(b_scaled, axis=1)) - b_scaled

    # Eigenvalues (real and sorted for symmetric matrices)
    eig_a = jnp.linalg.eigvalsh(laplacian_a)
    eig_b = jnp.linalg.eigvalsh(laplacian_b)

    # Select subset of eigenvalues if requested
    if num_eigenvalues is not None:
        eig_a = eig_a[:num_eigenvalues]
        eig_b = eig_b[:num_eigenvalues]

    # Zero-pad shorter spectrum for different-sized graphs
    len_a, len_b = len(eig_a), len(eig_b)
    if len_a < len_b:
        eig_a = jnp.concatenate([eig_a, jnp.zeros(len_b - len_a, dtype=eig_a.dtype)])
    elif len_b < len_a:
        eig_b = jnp.concatenate([eig_b, jnp.zeros(len_a - len_b, dtype=eig_b.dtype)])

    return scaled_norm(eig_a - eig_b) * scale


def _star_mesh_eliminate(
    w_scaled: jax.Array, idx: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run forward star-mesh elimination on scaled non-negative edge conductances."""
    dtype = w_scaled.dtype
    zero = dtype.type(0.0)
    one = dtype.type(1.0)

    def _forward_step(
        w: jax.Array, k: jax.Array
    ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
        row = jnp.where(idx > k, w[k], zero)
        dk = jnp.sum(row)
        has_edge = dk > zero
        safe_dk = jnp.where(has_edge, dk, one)
        p = jnp.where(has_edge, row / safe_dk, zero)
        upd = jnp.outer(p, row).at[idx, idx].set(zero)
        return w + upd, (p, dk, has_edge)

    _, (ps, dks, has_edges) = jax.lax.scan(_forward_step, w_scaled, idx)
    return ps, dks, has_edges


def _back_substitute_resistances(
    ps: jax.Array, dks: jax.Array, has_edges: jax.Array, idx: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Recover all-pairs resistances and connectivity via anchored back-substitution."""
    n = ps.shape[0]
    dtype = ps.dtype
    half = dtype.type(0.5)
    zero = dtype.type(0.0)
    one = dtype.type(1.0)

    def _backward_step(
        carry: tuple[jax.Array, jax.Array], k: jax.Array
    ) -> tuple[tuple[jax.Array, jax.Array], None]:
        r_fin, conn = carry
        p = ps[k]
        dk = dks[k]
        has_edge = has_edges[k]
        safe_dk = jnp.where(has_edge, dk, one)
        conn_row = jnp.any((p > zero)[:, None] & conn, axis=0)

        anchor = jnp.argmax(p)
        p_a = p[anchor]
        p_rest = p.at[anchor].set(zero)
        s_rest = jnp.sum(p_rest)
        u = jnp.matmul(p_rest, r_fin, precision=jax.lax.Precision.HIGHEST)
        u_a = u[anchor]
        q_rest = half * jnp.dot(p_rest, u, precision=jax.lax.Precision.HIGHEST)

        inv_dk = jnp.where(has_edge, one / safe_dk, zero)
        raw = inv_dk + p_a * r_fin[anchor] + (u - u_a) + s_rest * u_a - q_rest
        r_row = jnp.where(conn_row, jnp.maximum(raw, zero), zero).at[k].set(zero)
        conn_row = conn_row.at[k].set(True)

        r_fin = r_fin.at[k, :].set(r_row).at[:, k].set(r_row)
        conn = conn.at[k, :].set(conn_row).at[:, k].set(conn_row)
        return (r_fin, conn), None

    r_init = jnp.zeros((n, n), dtype=dtype)
    conn_init = jnp.eye(n, dtype=jnp.bool_)
    (r_fin, conn), _ = segmented_remat_scan(
        _backward_step,
        (r_init, conn_init),
        idx[::-1],
        num_segments=max(1, math.isqrt(n)),
    )
    return r_fin, conn


def resistance_distance(adjacency_matrix: ArrayLike) -> jax.Array:
    """Effective electrical resistance distance matrix for a weighted undirected graph.

    Treats the symmetrized off-diagonal entries of ``adjacency_matrix`` as non-negative
    edge conductances (unit resistors for an unweighted 0/1 adjacency matrix) and computes
    all-pairs effective resistance via star-mesh (Schur complement) elimination on the edge
    weights (Alfa, Xue & Ye 2002) followed by anchored resistance back-substitution:

    1. **Forward star-mesh elimination**: eliminating node ``k`` adds
       ``(w_{ki} / d_k) * w_{kj}`` to edge ``(i, j)`` for ``i, j > k`` where
       ``d_k = sum_{i > k} w_{ki}``. All updates are non-negative, so no cancellation
       occurs during elimination regardless of the Laplacian's conditioning.
    2. **Anchored resistance back-substitution**: restoring node ``k`` recovers
       ``R_{k, j} = 1 / d_k + p_a R'_{a, j} + (u_j - u_a) + s_rest u_a - (1/2) p_rest^T u``
       anchored at ``k``'s heaviest active neighbor ``a = argmax_i p_i``, where
       ``p_i = w_{ki} / d_k``, ``p_rest = p`` with ``p_a`` zeroed, ``s_rest = sum(p_rest)``,
       and ``u = p_rest^T R'``. By Rayleigh monotonicity, ``R_{k, j} >= 1 / d_k`` and
       ``(1/2) p^T R' p <= (deg(k) - 1) / d_k``, so every entry stays accurate relative to
       its own magnitude without grounded-potential subtraction across weak cuts.

    Disconnected node pairs have effective resistance ``jnp.inf`` while within-component
    pairs keep finite values and exact finite gradients both eagerly and under ``jax.jit``.
    Gradient accuracy is relative to the largest gradient entry: when a scalar loss sums
    resistances across a very weak cut (for example, a ``1e-5`` bridge edge), that cut
    dominates the reverse-mode adjoints and gradient entries inside the clusters can lose
    relative accuracy (up to about ``1.5e-1`` of their own size), whereas a loss restricted
    to one cluster stays accurate to float32 precision. Preserves the input's working
    floating-point dtype (``float32`` or ``float64`` under ``jax.enable_x64(True)``) via
    :func:`substrax.math.working_float_dtype`. Returns ``NaN`` with zero gradient if any
    entry is non-finite or any symmetrized off-diagonal weight is negative.

    Note:
        Direction: LOWER (0.0 = identical node).
        Range: ``[0, inf]`` (``inf`` between disconnected components).
        True metric on graph vertices (extended metric with ``inf`` across components).
        Complexity: O(n^3) time via ``jax.lax.scan`` (forward) and
        :func:`substrax.control_flow.segmented_remat_scan` (backward, ``O(n^(5/2))``
        reverse-mode memory), using ``Precision.HIGHEST`` on back-substitution products and
        avoiding ``jnp.linalg.pinv`` / ``gesvdj``.

    Args:
        adjacency_matrix: Square adjacency / conductance matrix, shape ``(n, n)``, with
            non-negative off-diagonal edge weights.

    Returns:
        Symmetric resistance distance matrix, shape ``(n, n)``, with zero diagonal and
        ``jnp.inf`` for pairs in different connected components.

    Raises:
        ValueError: If ``adjacency_matrix`` is not a 2D square matrix.

    Examples:
        >>> import jax.numpy as jnp
        >>> adj = jnp.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=jnp.float32)
        >>> omega = resistance_distance(adj)
        >>> float(omega[0, 2])  # Path graph: endpoints are 2 apart
        2.0
    """
    adj_arr = jnp.asarray(adjacency_matrix)
    if adj_arr.ndim != _ADJACENCY_NDIM or adj_arr.shape[0] != adj_arr.shape[1]:
        msg = f"adjacency_matrix must be a 2D square matrix, got shape {adj_arr.shape}"
        raise ValueError(msg)

    dtype = working_float_dtype(adj_arr.dtype)
    adj_f = adj_arr.astype(dtype)
    n = adj_f.shape[0]
    if n <= 1:
        zero_out = jnp.zeros((n, n), dtype=dtype)
        return nan_when_false(jnp.all(jnp.isfinite(adj_f)), zero_out)

    half = dtype.type(0.5)
    zero = dtype.type(0.0)
    idx = jnp.arange(n)

    is_finite = jnp.all(jnp.isfinite(adj_f))
    off_diagonal = jnp.where(is_finite, adj_f, zero).at[idx, idx].set(zero)
    scale = pow2_divisor(jnp.max(jnp.abs(off_diagonal)))
    scaled = off_diagonal / scale
    symmetric = half * (scaled + scaled.T)
    valid_input = is_finite & jnp.all(symmetric >= zero)
    w_clean = jnp.where(valid_input, symmetric, zero)

    ps, dks, has_edges = _star_mesh_eliminate(w_clean, idx)
    r_fin, conn = _back_substitute_resistances(ps, dks, has_edges, idx)

    omega = jnp.where(conn, r_fin / scale, jnp.asarray(jnp.inf, dtype=dtype))
    return nan_when_false(valid_input, omega)


def shortest_path_distance(
    adjacency_matrix: ArrayLike,
    *,
    weighted: bool = False,
) -> jnp.ndarray:
    """All-pairs shortest path distances via Floyd-Warshall.

    JIT-compatible via ``jax.lax.fori_loop`` with fixed trip count.
    NOT differentiable because ``jnp.minimum`` has zero gradients
    almost everywhere.

    Complexity: O(n^3). Suitable for small graphs (n < 1000).

    Args:
        adjacency_matrix: Square adjacency matrix, shape (n, n).
            Positive values indicate edges. Zero means no edge.
        weighted: If True, uses edge weights. If False, treats
            all nonzero entries as unit edges.

    Returns:
        Shortest path distance matrix, shape (n, n). Unreachable
        pairs have value ``jnp.inf``.

    Examples:
        >>> import jax.numpy as jnp
        >>> adj = jnp.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=jnp.float32)
        >>> dist = shortest_path_distance(adj)
        >>> float(dist[0, 2])
        2.0
    """
    adj = jnp.asarray(adjacency_matrix, dtype=jnp.float32)
    n = adj.shape[0]

    dist = jnp.where(adj > 0, adj, jnp.inf) if weighted else jnp.where(adj > 0, 1.0, jnp.inf)

    # Zero diagonal
    dist = dist.at[jnp.arange(n), jnp.arange(n)].set(0.0)

    # Floyd-Warshall: vectorized inner loops, fori_loop for outer k
    def body_fn(k: int, d: jnp.ndarray) -> jnp.ndarray:
        # Use indexing instead of slicing for JIT compatibility
        dk_col = d[:, k].reshape(-1, 1)  # (n, 1)
        dk_row = d[k, :].reshape(1, -1)  # (1, n)
        return jnp.minimum(d, dk_col + dk_row)

    return jax.lax.fori_loop(0, n, body_fn, dist)


def graph_edit_distance_approx(adj_a: ArrayLike, adj_b: ArrayLike) -> jax.Array:
    """Approximate graph edit distance via spectral relaxation.

    The exact GED is NP-hard. This spectral approximation computes:
    (1) eigendecompositions of both adjacency matrices,
    (2) squared eigenvalue difference, and
    (3) 2-hop structural difference via Frobenius norm.

    Provides a lower bound on true GED in polynomial time.
    NOT a true metric (approximation may violate triangle inequality).

    Complexity: O(n^3) for eigendecomposition.

    Args:
        adj_a: Adjacency matrix of first graph, shape (n, n).
        adj_b: Adjacency matrix of second graph, shape (n, n).

    Returns:
        Approximate graph edit distance. Lower is better.
        0.0 for identical graphs.

    Examples:
        >>> import jax.numpy as jnp
        >>> adj = jnp.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=jnp.float32)
        >>> graph_edit_distance_approx(adj, adj)
        0.0
    """
    a = jnp.asarray(adj_a, dtype=jnp.float32)
    b = jnp.asarray(adj_b, dtype=jnp.float32)

    # Eigenvalue decomposition of adjacency matrices
    eig_a = jnp.linalg.eigvalsh(a)
    eig_b = jnp.linalg.eigvalsh(b)

    # Eigenvalue difference
    eigenvalue_diff = jnp.sum((eig_a - eig_b) ** 2)

    # 2-hop structural difference
    highest = jax.lax.Precision.HIGHEST
    structural_diff = jnp.sum(
        jnp.square(jnp.matmul(a, a, precision=highest) - jnp.matmul(b, b, precision=highest))
    )

    return safe_root(eigenvalue_diff + structural_diff)
