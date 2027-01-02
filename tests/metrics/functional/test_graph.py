"""Tests for graph distance metrics."""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from calibrax.metrics.functional.graph import (
    graph_edit_distance_approx,
    resistance_distance,
    shortest_path_distance,
    spectral_distance,
)
from tests.metrics._eigh_helpers import (
    eval_with_poison_zero_eigh,
    poison_gpu_allocator_with_nans,
)


# --- Test fixtures ---


def _path_graph(n: int) -> jnp.ndarray:
    """Create adjacency matrix for a path graph with n nodes."""
    adj = jnp.zeros((n, n))
    for i in range(n - 1):
        adj = adj.at[i, i + 1].set(1.0)
        adj = adj.at[i + 1, i].set(1.0)
    return adj


def _complete_graph(n: int) -> jnp.ndarray:
    """Create adjacency matrix for a complete graph with n nodes."""
    return jnp.ones((n, n)) - jnp.eye(n)


def _cycle_graph(n: int) -> jnp.ndarray:
    """Create adjacency matrix for a cycle graph with n nodes."""
    adj = _path_graph(n)
    adj = adj.at[0, n - 1].set(1.0)
    return adj.at[n - 1, 0].set(1.0)


class TestSpectralDistance:
    """Tests for spectral_distance."""

    def test_identical_graphs(self) -> None:
        """Spectral distance between identical graphs is 0."""
        adj = _path_graph(4)
        result = spectral_distance(adj, adj)
        assert result == pytest.approx(0.0, abs=1e-5)

    def test_known_value(self) -> None:
        """Spectral distance between path and complete 3-node graphs."""
        path = _path_graph(3)
        complete = _complete_graph(3)
        result = spectral_distance(path, complete)
        assert result > 0.0

    def test_symmetric(self) -> None:
        """d(G, H) = d(H, G)."""
        g = _path_graph(4)
        h = _complete_graph(4)
        assert spectral_distance(g, h) == pytest.approx(spectral_distance(h, g), abs=1e-5)

    def test_different_sizes(self) -> None:
        """Zero-padding for different-sized graphs."""
        small = _path_graph(3)
        large = _path_graph(5)
        result = spectral_distance(small, large)
        assert isinstance(result, jax.Array)
        assert result >= 0.0

    def test_permutation_invariant(self) -> None:
        """Same graph with permuted nodes gives same distance."""
        adj = _path_graph(4)
        # Permute: swap nodes 0 and 3
        perm = jnp.array([3, 1, 2, 0])
        adj_perm = adj[perm][:, perm]

        ref = _complete_graph(4)
        d1 = spectral_distance(adj, ref)
        d2 = spectral_distance(adj_perm, ref)
        assert d1 == pytest.approx(d2, abs=1e-5)

    def test_returns_jax_scalar(self) -> None:
        """Result should be a JAX scalar array."""
        adj = _path_graph(3)
        result = spectral_distance(adj, adj)
        assert isinstance(result, jax.Array)

    def test_empty_40_node_graph_is_zero_and_zero_eigh_safe(self) -> None:
        """Empty 40-node graph returns exact 0.0, finite grads, and never passes zero to eigh."""
        empty = jnp.zeros((40, 40), dtype=jnp.float32)
        path = _path_graph(40).astype(jnp.float32)

        # Positive control: bare jnp.linalg.eigvalsh fails the zero-triangle poison check.
        poison_raw, raw_calls = eval_with_poison_zero_eigh(jnp.linalg.eigvalsh, empty)
        assert raw_calls == 1
        assert bool(jnp.all(jnp.isnan(poison_raw)))

        for fn in (spectral_distance, jax.jit(spectral_distance)):
            assert float(fn(empty, empty)) == 0.0
            dist = fn(empty, path)
            assert bool(jnp.isfinite(dist))
            assert float(dist) > 0.0

        grad_empty = jax.jit(jax.grad(spectral_distance, argnums=0))(empty, empty)
        assert bool(jnp.all(jnp.isfinite(grad_empty)))

        guarded_same, calls_same = eval_with_poison_zero_eigh(spectral_distance, empty, empty)
        assert calls_same == 2
        assert float(guarded_same) == 0.0

        guarded_diff, calls_diff = eval_with_poison_zero_eigh(spectral_distance, empty, path)
        assert calls_diff == 2
        assert bool(jnp.isfinite(guarded_diff))
        assert float(guarded_diff) > 0.0

    @pytest.mark.gpu
    @pytest.mark.skipif(
        jax.default_backend() != "gpu",
        reason="cuSOLVER syevd workspace NaN reproduction requires a GPU backend",
    )
    def test_empty_40_node_graph_gpu_after_nan_filled_memory(self) -> None:
        """Empty 40-node graph stays finite on GPU after allocator memory held NaNs."""
        empty = jnp.zeros((40, 40), dtype=jnp.float32)
        path = _path_graph(40).astype(jnp.float32)
        jit_dist = jax.jit(spectral_distance)
        for _ in range(6):
            poison_gpu_allocator_with_nans()
            same = jit_dist(empty, empty).block_until_ready()
            diff = jit_dist(empty, path).block_until_ready()
            assert bool(jnp.isfinite(same))
            assert float(same) == 0.0
            assert bool(jnp.isfinite(diff))
            assert float(diff) > 0.0


def _two_clusters_weak_edge(cluster_size: int, bridge_weight: float) -> np.ndarray:
    """Two complete clusters joined by a single weak bridge edge."""
    n = 2 * cluster_size
    adj = np.zeros((n, n), dtype=np.float64)
    for start in (0, cluster_size):
        block = slice(start, start + cluster_size)
        adj[block, block] = 1.0
    np.fill_diagonal(adj, 0.0)
    adj[cluster_size - 1, cluster_size] = bridge_weight
    adj[cluster_size, cluster_size - 1] = bridge_weight
    return adj


class TestResistanceDistance:
    """Tests for resistance_distance."""

    @pytest.mark.parametrize("n", [4, 128, 256])
    def test_path_graph(self, n: int) -> None:
        """Path graph: resistance distance equals |i - j| for every pair."""
        adj = _path_graph(n)
        omega = jax.jit(resistance_distance)(adj)
        idx = np.arange(n, dtype=np.float64)
        expected = np.abs(idx[:, None] - idx[None, :])
        # By Rayleigh monotonicity and degree -1 homogeneity, componentwise condition is 1.
        assert_forward_error(omega, expected, condition=1.0, what=f"path({n}) resistance")

    def test_complete_graph(self) -> None:
        """Complete graph: resistance distance equals 2/n for all i != j."""
        n = 4
        adj = _complete_graph(n)
        omega = jax.jit(resistance_distance)(adj)
        expected = np.full((n, n), 2.0 / n, dtype=np.float64)
        np.fill_diagonal(expected, 0.0)
        assert_forward_error(omega, expected, condition=1.0, what="complete(4) resistance")

    @pytest.mark.parametrize("n", [5, 200])
    def test_cycle_graph(self, n: int) -> None:
        """Cycle graph: resistance distance equals k (n - k) / n."""
        adj = _cycle_graph(n)
        omega = jax.jit(resistance_distance)(adj)
        idx = np.arange(n, dtype=np.float64)
        dist = np.abs(idx[:, None] - idx[None, :])
        k = np.minimum(dist, n - dist)
        expected = k * (n - k) / float(n)
        assert_forward_error(omega, expected, condition=1.0, what=f"cycle({n}) resistance")

    @pytest.mark.parametrize("bridge_weight", [1e-4, 1e-5])
    def test_two_clusters_weak_edge_global_and_intra_cluster(self, bridge_weight: float) -> None:
        """Weakly connected clusters match the closed-form solution in float32 and float64."""
        c = 12
        adj64 = _two_clusters_weak_edge(c, bridge_weight)
        # Two complete graphs K_c joined by one bridge of conductance w: series-parallel
        # rules give 2/c inside each cluster, and 1/w plus 2/c for each non-bridge endpoint
        # across the bridge.
        side = np.arange(2 * c) // c
        to_bridge = np.full(2 * c, 2.0 / c, dtype=np.float64)
        to_bridge[[c - 1, c]] = 0.0
        across = 1.0 / bridge_weight + to_bridge[:, None] + to_bridge[None, :]
        expected = np.where(side[:, None] == side[None, :], 2.0 / c, across)
        np.fill_diagonal(expected, 0.0)

        with jax.enable_x64(True):
            got64 = jax.jit(resistance_distance)(jnp.asarray(adj64, jnp.float64))
            assert_forward_error(
                got64,
                expected,
                condition=1.0,
                what=f"two_clusters({bridge_weight}) float64 global",
            )
            assert_forward_error(
                got64[:c, :c],
                expected[:c, :c],
                condition=1.0,
                what=f"two_clusters({bridge_weight}) float64 intra-cluster A",
            )
            assert_forward_error(
                got64[c:, c:],
                expected[c:, c:],
                condition=1.0,
                what=f"two_clusters({bridge_weight}) float64 intra-cluster B",
            )

        got32 = jax.jit(resistance_distance)(jnp.asarray(adj64, jnp.float32))
        assert_forward_error(
            got32,
            expected,
            condition=1.0,
            what=f"two_clusters({bridge_weight}) float32 global",
        )
        # Intra-cluster resistances stay accurate relative to their own O(1) scale.
        assert_forward_error(
            got32[:c, :c],
            expected[:c, :c],
            condition=1.0,
            what=f"two_clusters({bridge_weight}) float32 intra-cluster A",
        )
        assert_forward_error(
            got32[c:, c:],
            expected[c:, c:],
            condition=1.0,
            what=f"two_clusters({bridge_weight}) float32 intra-cluster B",
        )

    def test_disconnected_graph_and_gradients(self) -> None:
        """Disconnected pairs have infinite resistance; within-component values and grads work."""
        adj = jnp.zeros((5, 5), dtype=jnp.float32)
        adj = adj.at[0, 1].set(2.0).at[1, 0].set(2.0)
        adj = adj.at[2, 3].set(4.0).at[3, 2].set(4.0)

        for label, fn in (("eager", resistance_distance), ("jit", jax.jit(resistance_distance))):
            omega = fn(adj)
            assert float(omega[0, 0]) == 0.0
            assert float(omega[4, 4]) == 0.0
            assert_forward_error(
                omega[0, 1], np.asarray(0.5, dtype=np.float64), condition=1.0, what=f"{label} R01"
            )
            assert_forward_error(
                omega[2, 3], np.asarray(0.25, dtype=np.float64), condition=1.0, what=f"{label} R23"
            )
            assert bool(jnp.isinf(omega[0, 2]))
            assert bool(jnp.isinf(omega[0, 4]))
            assert bool(jnp.isinf(omega[2, 4]))

            # Exact derivatives wrt symmetrized weights: d(1/w)/dw = -1/w^2, split 0.5 per entry.
            g01 = jax.grad(lambda a, f=fn: f(a)[0, 1])(adj)
            g23 = jax.grad(lambda a, f=fn: f(a)[2, 3])(adj)
            assert bool(jnp.all(jnp.isfinite(g01)))
            assert bool(jnp.all(jnp.isfinite(g23)))
            assert_forward_error(
                g01[0, 1], np.asarray(-0.125, dtype=np.float64), condition=1.0, what=f"{label} g01"
            )
            assert_forward_error(
                g23[2, 3],
                np.asarray(-0.03125, dtype=np.float64),
                condition=1.0,
                what=f"{label} g23",
            )

    def test_node_relabelling_equivariance(self) -> None:
        """Permuting node labels permutes rows and columns of the resistance matrix."""
        adj64 = _two_clusters_weak_edge(6, 1e-4)
        adj = jnp.asarray(adj64, dtype=jnp.float32)
        base = jax.jit(resistance_distance)(adj)
        perm = jnp.asarray(np.random.default_rng(168).permutation(12))
        permuted = jax.jit(resistance_distance)(adj[perm][:, perm])
        expected = np.asarray(base[perm][:, perm], dtype=np.float64)
        assert_forward_error(permuted, expected, condition=1.0, what="relabelling equivariance")

    def test_gradients_jit_vmap_and_float64_preservation(self) -> None:
        """Gradients match float64 closed form under jit and vmap, and float64 is preserved."""
        rng = np.random.default_rng(1681)
        raw = rng.uniform(0.2, 2.0, size=(8, 8))
        adj64 = 0.5 * (raw + raw.T)
        np.fill_diagonal(adj64, 0.0)

        with jax.enable_x64(True):
            a64 = jnp.asarray(adj64, dtype=jnp.float64)
            omega64 = resistance_distance(a64)
            assert omega64.dtype == jnp.float64
            ref_val = np.asarray(omega64, dtype=np.float64)
            cond_val = float(mixed_condition_number(resistance_distance, a64))
            ref_grad = np.asarray(
                jax.grad(lambda a: jnp.sum(resistance_distance(a)))(a64), dtype=np.float64
            )
            cond_grad = float(
                mixed_condition_number(jax.grad(lambda a: jnp.sum(resistance_distance(a))), a64)
            )

        a32 = jnp.asarray(adj64, dtype=jnp.float32)
        got_val = jax.jit(resistance_distance)(a32)
        assert_forward_error(got_val, ref_val, condition=max(cond_val, 1.0), what="weighted graph")
        got_grad = jax.jit(jax.grad(lambda a: jnp.sum(resistance_distance(a))))(a32)
        assert_forward_error(
            got_grad, ref_grad, condition=max(cond_grad, 1.0), what="grad(resistance_distance)"
        )

        # vmap across a batch of distinct graphs
        batch = jnp.stack([a32, _cycle_graph(8).astype(jnp.float32)])
        batched = jax.jit(jax.vmap(resistance_distance))(batch)
        assert batched.shape == (2, 8, 8)
        assert_forward_error(
            batched[0], ref_val, condition=max(cond_val, 1.0), what="vmap resistance[0]"
        )

    def test_cuda_export_omits_gesvdj(self) -> None:
        """Elimination does not lower to cuSOLVER gesvdj on CUDA."""
        adj = _complete_graph(6).astype(jnp.float32)
        mlir = jax.export.export(jax.jit(resistance_distance), platforms=["cuda"])(
            adj
        ).mlir_module()
        assert "gesvdj" not in mlir

    def test_invalid_shapes_and_edge_cases(self) -> None:
        """Non-square inputs raise ValueError; n=0/1 and NaN inputs are handled cleanly."""
        with pytest.raises(ValueError, match="square"):
            resistance_distance(jnp.ones((3, 4), dtype=jnp.float32))
        with pytest.raises(ValueError, match="square"):
            resistance_distance(jnp.ones((3,), dtype=jnp.float32))

        assert resistance_distance(jnp.zeros((0, 0), dtype=jnp.float32)).shape == (0, 0)
        assert float(resistance_distance(jnp.zeros((1, 1), dtype=jnp.float32))[0, 0]) == 0.0

        nan_adj = _path_graph(4).at[0, 1].set(jnp.nan)
        assert bool(jnp.all(jnp.isnan(resistance_distance(nan_adj))))
        g_nan = jax.grad(lambda a: jnp.sum(resistance_distance(a)))(nan_adj)
        assert bool(jnp.all(g_nan == 0.0))

        neg_adj = _path_graph(4).at[0, 1].set(-1.0).at[1, 0].set(-1.0)
        assert bool(jnp.all(jnp.isnan(resistance_distance(neg_adj))))
        g_neg = jax.grad(lambda a: jnp.sum(resistance_distance(a)))(neg_adj)
        assert bool(jnp.all(g_neg == 0.0))

    def test_symmetric_matrix(self) -> None:
        """Resistance distance matrix is symmetric."""
        adj = _cycle_graph(5)
        omega = resistance_distance(adj)
        assert_forward_error(
            omega, np.asarray(omega.T, dtype=np.float64), condition=1.0, what="symmetry"
        )

    def test_zero_diagonal(self) -> None:
        """Diagonal entries are 0."""
        adj = _path_graph(4)
        omega = resistance_distance(adj)
        assert bool(jnp.all(jnp.diag(omega) == 0.0))

    def test_triangle_inequality(self) -> None:
        """Ω(i,k) ≤ Ω(i,j) + Ω(j,k) within the derived forward-error slack."""
        adj = _cycle_graph(5)
        omega = resistance_distance(adj)
        # Each of the 3 entries has componentwise condition 1 and forward error <= 30 * u * max_R.
        unit_roundoff = 0.5 * float(np.finfo(np.float32).eps)
        slack = 3.0 * 30.0 * unit_roundoff * float(jnp.max(omega))
        n = omega.shape[0]
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    assert float(omega[i, k]) <= float(omega[i, j] + omega[j, k]) + slack

    @pytest.mark.parametrize("transform", [lambda f: f, jax.jit], ids=["eager", "jit"])
    @pytest.mark.parametrize("weight", [1e-30, 1.0, 2e38])
    def test_path_resistance_over_the_float32_range(
        self,
        transform: Callable[[Callable[..., jax.Array]], Callable[..., jax.Array]],
        weight: float,
    ) -> None:
        """Path resistance scales as 1/weight across 1e-30..2e38 without overflow."""
        adjacency = jnp.asarray(weight * (np.eye(4, k=1) + np.eye(4, k=-1)), jnp.float32)
        got = np.float64(transform(resistance_distance)(adjacency)[0, 3])
        np.testing.assert_allclose(
            got * np.float64(adjacency[0, 1]), 3.0, rtol=8.0 * float(np.finfo(np.float32).eps)
        )

    def test_gradient_does_not_store_one_matrix_per_node(self) -> None:
        """Reverse-mode temporary memory stays strictly below n^3 * 4 bytes."""
        n = 256
        gradient = jax.jit(jax.grad(lambda a: jnp.sum(resistance_distance(a))))
        compiled = gradient.lower(jax.ShapeDtypeStruct((n, n), jnp.float32)).compile()
        mem = compiled.memory_analysis()
        assert mem is not None
        assert mem.temp_size_in_bytes < n**3 * 4


class TestShortestPathDistance:
    """Tests for shortest_path_distance."""

    def test_path_graph(self) -> None:
        """Distance equals hop count on a path graph."""
        adj = _path_graph(4)
        dist = shortest_path_distance(adj)
        # dist[0, 3] = 3 hops
        assert float(dist[0, 3]) == pytest.approx(3.0, abs=1e-5)
        assert float(dist[0, 1]) == pytest.approx(1.0, abs=1e-5)
        assert float(dist[1, 3]) == pytest.approx(2.0, abs=1e-5)

    def test_complete_graph(self) -> None:
        """All distances = 1 on a complete graph (except diagonal)."""
        n = 4
        adj = _complete_graph(n)
        dist = shortest_path_distance(adj)
        for i in range(n):
            for j in range(n):
                if i == j:
                    assert float(dist[i, j]) == pytest.approx(0.0, abs=1e-5)
                else:
                    assert float(dist[i, j]) == pytest.approx(1.0, abs=1e-5)

    def test_disconnected(self) -> None:
        """Unreachable pairs have infinite distance."""
        # Two disconnected components: nodes {0,1} and {2,3}
        adj = jnp.zeros((4, 4))
        adj = adj.at[0, 1].set(1.0)
        adj = adj.at[1, 0].set(1.0)
        adj = adj.at[2, 3].set(1.0)
        adj = adj.at[3, 2].set(1.0)
        dist = shortest_path_distance(adj)
        assert jnp.isinf(dist[0, 2])
        assert jnp.isinf(dist[0, 3])

    def test_weighted_graph(self) -> None:
        """weighted=True uses edge weights."""
        adj = jnp.zeros((3, 3))
        adj = adj.at[0, 1].set(2.0)
        adj = adj.at[1, 0].set(2.0)
        adj = adj.at[1, 2].set(3.0)
        adj = adj.at[2, 1].set(3.0)
        adj = adj.at[0, 2].set(10.0)
        adj = adj.at[2, 0].set(10.0)

        dist = shortest_path_distance(adj, weighted=True)
        # Shortest 0→2 via 1: 2+3=5 < direct 10
        assert float(dist[0, 2]) == pytest.approx(5.0, abs=1e-5)

    def test_symmetric(self) -> None:
        """dist[i,j] = dist[j,i] for undirected graphs."""
        adj = _cycle_graph(5)
        dist = shortest_path_distance(adj)
        assert jnp.allclose(dist, dist.T, atol=1e-5)


class TestGraphEditDistanceApprox:
    """Tests for graph_edit_distance_approx."""

    def test_identical_graphs(self) -> None:
        """Distance between identical graphs is ~0."""
        adj = _path_graph(4)
        result = graph_edit_distance_approx(adj, adj)
        assert result == pytest.approx(0.0, abs=1e-4)

    def test_symmetric(self) -> None:
        """d(G, H) = d(H, G)."""
        g = _path_graph(4)
        h = _complete_graph(4)
        assert graph_edit_distance_approx(g, h) == pytest.approx(
            graph_edit_distance_approx(h, g), abs=1e-5
        )

    def test_more_different_larger(self) -> None:
        """More structural difference → larger distance."""
        base = _path_graph(5)
        # Slightly modified: add one edge
        slight = base.at[0, 2].set(1.0).at[2, 0].set(1.0)
        # Very different: complete graph
        very_diff = _complete_graph(5)

        d_slight = graph_edit_distance_approx(base, slight)
        d_very = graph_edit_distance_approx(base, very_diff)
        assert d_very > d_slight

    def test_returns_jax_scalar(self) -> None:
        """Result should be a JAX scalar array."""
        adj = _path_graph(3)
        result = graph_edit_distance_approx(adj, adj)
        assert isinstance(result, jax.Array)

    def test_empty_40_node_graph_is_zero_and_zero_eigh_safe(self) -> None:
        """Empty 40-node graph returns exact 0.0, finite grads, and never passes zero to eigh."""
        empty = jnp.zeros((40, 40), dtype=jnp.float32)
        path = _path_graph(40).astype(jnp.float32)

        for fn in (graph_edit_distance_approx, jax.jit(graph_edit_distance_approx)):
            assert float(fn(empty, empty)) == 0.0
            dist = fn(empty, path)
            assert bool(jnp.isfinite(dist))
            assert float(dist) > 0.0

        grad_empty = jax.jit(jax.grad(graph_edit_distance_approx, argnums=0))(empty, empty)
        assert bool(jnp.all(jnp.isfinite(grad_empty)))

        guarded_same, calls_same = eval_with_poison_zero_eigh(
            graph_edit_distance_approx, empty, empty
        )
        assert calls_same == 2
        assert float(guarded_same) == 0.0

        guarded_diff, calls_diff = eval_with_poison_zero_eigh(
            graph_edit_distance_approx, empty, path
        )
        assert calls_diff == 2
        assert bool(jnp.isfinite(guarded_diff))
        assert float(guarded_diff) > 0.0

    @pytest.mark.gpu
    @pytest.mark.skipif(
        jax.default_backend() != "gpu",
        reason="cuSOLVER syevd workspace NaN reproduction requires a GPU backend",
    )
    def test_empty_40_node_graph_gpu_after_nan_filled_memory(self) -> None:
        """Empty 40-node graph stays finite on GPU after allocator memory held NaNs."""
        empty = jnp.zeros((40, 40), dtype=jnp.float32)
        path = _path_graph(40).astype(jnp.float32)
        jit_dist = jax.jit(graph_edit_distance_approx)
        for _ in range(6):
            poison_gpu_allocator_with_nans()
            same = jit_dist(empty, empty).block_until_ready()
            diff = jit_dist(empty, path).block_until_ready()
            assert bool(jnp.isfinite(same))
            assert float(same) == 0.0
            assert bool(jnp.isfinite(diff))
            assert float(diff) > 0.0
