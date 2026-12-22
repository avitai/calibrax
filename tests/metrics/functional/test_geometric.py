"""Tests for geometric and point cloud metrics."""

from __future__ import annotations

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from substrax.testing import TraceCounter
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from calibrax.metrics import MetricRegistry
from calibrax.metrics.functional.divergence import wasserstein_1d
from calibrax.metrics.functional.geometric import (
    chamfer_distance,
    directed_hausdorff,
    earth_movers_distance,
    earth_movers_distance_1d,
    hausdorff_distance,
    pairwise_rmsd,
    rmsd,
)


class TestChamferDistance:
    """Tests for chamfer_distance."""

    def test_identical_sets(self) -> None:
        pts = jnp.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
        result = chamfer_distance(pts, pts)
        assert result == pytest.approx(0.0, abs=1e-3)

    def test_known_value(self) -> None:
        a = jnp.array([[0.0, 0.0]])
        b = jnp.array([[1.0, 0.0]])
        result = chamfer_distance(a, b)
        assert result == pytest.approx(1.0, abs=1e-3)

    def test_symmetry(self) -> None:
        a = jnp.array([[0.0, 0.0], [1.0, 0.0]])
        b = jnp.array([[0.5, 0.5], [1.5, 0.5]])
        assert chamfer_distance(a, b) == pytest.approx(chamfer_distance(b, a), abs=1e-5)

    def test_returns_jax_scalar(self) -> None:
        pts = jnp.array([[0.0, 0.0], [1.0, 1.0]])
        result = chamfer_distance(pts, pts)
        assert isinstance(result, jax.Array)


class TestEarthMoversDistance1D:
    """Tests for earth_movers_distance_1d."""

    def test_identical(self) -> None:
        a = jnp.array([1.0, 2.0, 3.0])
        result = earth_movers_distance_1d(a, a)
        assert result == pytest.approx(0.0, abs=1e-4)

    def test_known_shift(self) -> None:
        a = jnp.array([0.0, 1.0, 2.0])
        b = jnp.array([1.0, 2.0, 3.0])
        result = earth_movers_distance_1d(a, b)
        assert result == pytest.approx(1.0, abs=1e-4)

    def test_delegates_to_wasserstein(self) -> None:
        a = jnp.array([1.0, 3.0, 5.0])
        b = jnp.array([2.0, 4.0, 6.0])
        assert earth_movers_distance_1d(a, b) == pytest.approx(wasserstein_1d(a, b), abs=1e-6)


def _optimal_mean_cost(x: np.ndarray, y: np.ndarray, p: float) -> tuple[float, np.ndarray]:
    """``min_sigma mean_i |x_i - y_sigma(i)|^p`` in float64 by scipy, and the optimal ``sigma``."""
    cost = cdist(x, y) ** p
    rows, columns = linear_sum_assignment(cost)
    return float(cost[rows, columns].mean()), columns


def _emd_condition(n: int, d: int, p: float) -> float:
    """The matched cost is a mean of ``n`` non-negative terms, each a norm of ``d`` coordinates.

    Positive terms do not cancel, so the sum carries ``(n + d + 4) u`` (Higham 2002, eq. 4.4,
    with a few roundings per term); the ``p``-th power multiplies a norm's error by ``p`` and the
    ``1/p`` root divides the mean's by ``p``.
    """
    return n + p * (d + 4)


class TestEarthMoversDistance:
    """``earth_movers_distance``: the exact ``W_p`` between equal-size uniform point sets."""

    _X = np.random.default_rng(4).normal(size=(24, 3))
    _Y = np.random.default_rng(5).normal(size=(24, 3)) + np.array([0.5, -0.2, 0.1])

    @pytest.mark.parametrize("p", [1.0, 2.0, 3.0])
    def test_is_the_optimal_matching_cost(self, p: float) -> None:
        x, y = jnp.asarray(self._X, jnp.float32), jnp.asarray(self._Y, jnp.float32)
        # The reference sees the float32 points, so both solve the same assignment problem.
        mean_cost, _ = _optimal_mean_cost(np.asarray(x, np.float64), np.asarray(y, np.float64), p)

        value = earth_movers_distance(x, y, p=p)

        assert_forward_error(
            value, mean_cost ** (1.0 / p), condition=_emd_condition(24, 3, p), what=f"W_{p}"
        )

    def test_equals_the_minimum_over_every_permutation(self) -> None:
        """An oracle independent of scipy: brute force over the ``6!`` matchings, in float64."""
        x, y = self._X[:6], self._Y[:6]
        best = min(
            float(np.mean(np.sum((x - y[list(order)]) ** 2, axis=-1)))
            for order in itertools.permutations(range(6))
        )
        with jax.enable_x64(True):
            value = earth_movers_distance(jnp.asarray(x), jnp.asarray(y), p=2.0)
            assert_forward_error(
                value, np.sqrt(best), condition=_emd_condition(6, 3, 2.0), what="W_2"
            )

    def test_a_permuted_copy_is_at_distance_zero(self) -> None:
        x = jnp.asarray(self._X, jnp.float32)
        shuffled = x[np.random.default_rng(6).permutation(24)]
        assert float(earth_movers_distance(x, shuffled, p=2.0)) == 0.0

    def test_a_translation_moves_every_point_by_the_shift(self) -> None:
        """For the squared cost the optimal plan of ``y = x + t`` is the translation: ``W_2 = |t|``."""
        shift = np.array([0.3, -1.1, 0.7])
        x = jnp.asarray(self._X, jnp.float32)
        value = earth_movers_distance(x, x + jnp.asarray(shift, jnp.float32), p=2.0)
        assert_forward_error(
            value,
            np.linalg.norm(shift),
            condition=_emd_condition(24, 3, 2.0),
            what="W_2 of a shift",
        )

    def test_one_dimension_is_wasserstein_1d(self) -> None:
        """On the line the sorted matching is optimal, which is what ``wasserstein_1d`` computes."""
        a, b = self._X[:, 0], self._Y[:, 0]
        value = earth_movers_distance(
            jnp.asarray(a, jnp.float32), jnp.asarray(b, jnp.float32), p=1.0
        )
        expected = float(
            np.mean(np.abs(np.sort(a.astype(np.float32)) - np.sort(b.astype(np.float32))))
        )
        assert_forward_error(value, expected, condition=_emd_condition(24, 1, 1.0), what="W_1 on R")
        assert_forward_error(
            wasserstein_1d(jnp.asarray(a, jnp.float32), jnp.asarray(b, jnp.float32)),
            expected,
            condition=_emd_condition(24, 1, 1.0),
            what="wasserstein_1d",
        )

    def test_symmetric_and_blind_to_row_order(self) -> None:
        x, y = jnp.asarray(self._X, jnp.float32), jnp.asarray(self._Y, jnp.float32)
        mean_cost, _ = _optimal_mean_cost(np.asarray(x, np.float64), np.asarray(y, np.float64), 2.0)
        order = np.random.default_rng(7).permutation(24)
        for value in (
            earth_movers_distance(y, x, p=2.0),
            earth_movers_distance(x[order], y, p=2.0),
        ):
            assert_forward_error(
                value,
                np.sqrt(mean_cost),
                condition=_emd_condition(24, 3, 2.0),
                what="reordered W_2",
            )

    def test_the_gradient_is_the_matched_displacement(self) -> None:
        """Danskin: with the matching fixed at its optimum, ``d W_2 / d x_i = (x_i - y_s(i)) / (n W_2)``
        and ``d W_2 / d y_s(i)`` is its negative."""
        x, y = jnp.asarray(self._X, jnp.float32), jnp.asarray(self._Y, jnp.float32)
        x64, y64 = np.asarray(x, np.float64), np.asarray(y, np.float64)
        mean_cost, columns = _optimal_mean_cost(x64, y64, 2.0)
        displacement = (x64 - y64[columns]) / (24 * np.sqrt(mean_cost))
        expected_y = np.zeros_like(y64)
        expected_y[columns] = -displacement

        grad_x, grad_y = jax.jit(jax.grad(lambda u, v: earth_movers_distance(u, v, p=2.0), (0, 1)))(
            x, y
        )

        condition = _emd_condition(24, 3, 2.0) + 2.0
        assert_forward_error(grad_x, displacement, condition=condition, what="d W_2 / d x")
        assert_forward_error(grad_y, expected_y, condition=condition, what="d W_2 / d y")

    def test_forward_mode_agrees_with_reverse_mode(self) -> None:
        """The matching is held fixed by ``stop_gradient``, not a custom rule, so ``jvp`` works."""
        x, y = jnp.asarray(self._X, jnp.float32), jnp.asarray(self._Y, jnp.float32)
        tangent = jnp.asarray(np.random.default_rng(8).normal(size=(24, 3)), jnp.float32)
        gradient = np.asarray(jax.grad(lambda u: earth_movers_distance(u, y, p=2.0))(x), np.float64)

        _, derivative = jax.jvp(lambda u: earth_movers_distance(u, y, p=2.0), (x,), (tangent,))

        terms = gradient * np.asarray(tangent, np.float64)
        condition = (_emd_condition(24, 3, 2.0) + 2.0) * float(
            np.abs(terms).sum() / abs(terms.sum())
        )
        assert_forward_error(derivative, terms.sum(), condition=condition, what="jvp")
        hessian = jax.hessian(lambda u: earth_movers_distance(u, y, p=2.0))(x)
        assert bool(jnp.all(jnp.isfinite(hessian)))

    def test_vmap_gives_each_pairs_distance_with_one_host_call(self) -> None:
        xs = np.random.default_rng(9).normal(size=(4, 16, 2))
        ys = np.random.default_rng(10).normal(size=(4, 16, 2))
        x32, y32 = jnp.asarray(xs, jnp.float32), jnp.asarray(ys, jnp.float32)

        def batched(u: jax.Array, v: jax.Array) -> jax.Array:
            return jax.vmap(lambda a, b: earth_movers_distance(a, b, p=2.0))(u, v)

        assert str(jax.make_jaxpr(batched)(x32, y32)).count("pure_callback") == 1
        paired = jax.jit(batched)(x32, y32)
        shared = jax.jit(jax.vmap(lambda a: earth_movers_distance(a, y32[0], p=2.0)))(x32)
        nested = jax.jit(jax.vmap(jax.vmap(lambda a, b: earth_movers_distance(a, b, p=2.0))))(
            x32.reshape(2, 2, 16, 2), y32.reshape(2, 2, 16, 2)
        ).reshape(4)
        for k in range(4):
            x64, y64 = np.asarray(x32[k], np.float64), np.asarray(y32[k], np.float64)
            pair = np.sqrt(_optimal_mean_cost(x64, y64, 2.0)[0])
            with_first = np.sqrt(_optimal_mean_cost(x64, np.asarray(y32[0], np.float64), 2.0)[0])
            condition = _emd_condition(16, 2, 2.0)
            assert_forward_error(paired[k], pair, condition=condition, what=f"vmapped pair {k}")
            assert_forward_error(nested[k], pair, condition=condition, what=f"nested pair {k}")
            assert_forward_error(shared[k], with_first, condition=condition, what=f"shared y {k}")

    def test_one_trace_per_shape(self) -> None:
        counter = TraceCounter()
        distance = jax.jit(counter.wrap(lambda u, v: earth_movers_distance(u, v, p=2.0)))
        x, y = jnp.asarray(self._X, jnp.float32), jnp.asarray(self._Y, jnp.float32)
        with counter.expect(new_traces=1):
            distance(x, y)
        with counter.expect(new_traces=0):
            distance(y, x)

    def test_trains_an_nnx_module_through_nnx_transforms(self) -> None:
        """A point set held as ``nnx.Param`` moves toward its target under ``nnx.jit(nnx.grad)``."""

        class Cloud(nnx.Module):
            def __init__(self, points: jax.Array) -> None:
                self.points = nnx.Param(points)

        cloud = Cloud(jnp.asarray(self._X, jnp.float32))
        target = jnp.asarray(self._Y, jnp.float32)

        @nnx.jit
        def step(model: Cloud) -> jax.Array:
            loss, grads = nnx.value_and_grad(
                lambda m: earth_movers_distance(m.points[...], target, p=2.0)
            )(model)
            model.points[...] = model.points[...] - 0.5 * grads.points[...]
            return loss

        losses = [float(step(cloud)) for _ in range(5)]
        assert all(later < earlier for earlier, later in itertools.pairwise(losses))

    def test_float64_points_stay_float64(self) -> None:
        with jax.enable_x64(True):
            value = earth_movers_distance(jnp.asarray(self._X), jnp.asarray(self._Y), p=2.0)
            assert value.dtype == jnp.float64

    def test_a_non_finite_point_gives_nan_not_an_error(self) -> None:
        x = jnp.asarray(self._X, jnp.float32).at[3, 1].set(jnp.nan)
        assert bool(jnp.isnan(earth_movers_distance(x, jnp.asarray(self._Y, jnp.float32), p=2.0)))

    @pytest.mark.parametrize(
        ("x_shape", "y_shape"), [((24, 3), (23, 3)), ((24, 3), (24, 2)), ((2, 24, 3), (2, 24, 3))]
    )
    def test_point_sets_of_different_shapes_are_refused(
        self, x_shape: tuple[int, ...], y_shape: tuple[int, ...]
    ) -> None:
        with pytest.raises(ValueError, match="point"):
            earth_movers_distance(jnp.zeros(x_shape), jnp.zeros(y_shape), p=2.0)

    @pytest.mark.parametrize("p", [0.5, 0.0, float("inf"), float("nan")])
    def test_an_order_below_one_or_not_finite_is_refused(self, p: float) -> None:
        with pytest.raises(ValueError, match="p must"):
            earth_movers_distance(jnp.zeros((3, 2)), jnp.ones((3, 2)), p=p)


class TestDirectedHausdorff:
    """Tests for directed_hausdorff."""

    def test_identical_sets(self) -> None:
        pts = jnp.array([[0.0, 0.0], [1.0, 1.0]])
        result = directed_hausdorff(pts, pts)
        assert result == pytest.approx(0.0, abs=1e-3)

    def test_known_value(self) -> None:
        a = jnp.array([[0.0, 0.0], [3.0, 0.0]])
        b = jnp.array([[0.0, 0.0]])
        # Point [3,0] is 3.0 from [0,0] → directed Hausdorff = 3.0
        result = directed_hausdorff(a, b)
        assert result == pytest.approx(3.0, abs=1e-3)

    def test_asymmetric(self) -> None:
        a = jnp.array([[0.0, 0.0], [5.0, 0.0]])
        b = jnp.array([[0.0, 0.0]])
        # DH(A→B) = 5.0 (farthest point in A from nearest in B)
        # DH(B→A) = 0.0 (all points in B have nearest in A at 0)
        dh_ab = directed_hausdorff(a, b)
        dh_ba = directed_hausdorff(b, a)
        assert dh_ab != pytest.approx(dh_ba, abs=0.1)

    def test_returns_jax_scalar(self) -> None:
        pts = jnp.array([[0.0, 0.0], [1.0, 1.0]])
        result = directed_hausdorff(pts, pts)
        assert isinstance(result, jax.Array)


class TestHausdorffDistance:
    """Tests for hausdorff_distance."""

    def test_identical_sets(self) -> None:
        pts = jnp.array([[0.0, 0.0], [1.0, 1.0]])
        result = hausdorff_distance(pts, pts)
        assert result == pytest.approx(0.0, abs=1e-3)

    def test_known_value(self) -> None:
        a = jnp.array([[0.0, 0.0], [3.0, 0.0]])
        b = jnp.array([[0.0, 0.0]])
        result = hausdorff_distance(a, b)
        assert result == pytest.approx(3.0, abs=1e-3)

    def test_symmetry(self) -> None:
        a = jnp.array([[0.0, 0.0], [1.0, 0.0]])
        b = jnp.array([[0.5, 0.5]])
        assert hausdorff_distance(a, b) == pytest.approx(hausdorff_distance(b, a), abs=1e-5)

    def test_greater_than_chamfer(self) -> None:
        a = jnp.array([[0.0, 0.0], [5.0, 0.0]])
        b = jnp.array([[0.0, 0.0], [2.0, 0.0]])
        hd = hausdorff_distance(a, b)
        cd = chamfer_distance(a, b)
        assert hd >= cd - 1e-5

    def test_delegates_to_directed(self) -> None:
        a = jnp.array([[0.0, 0.0], [3.0, 0.0]])
        b = jnp.array([[1.0, 0.0]])
        expected = max(directed_hausdorff(a, b), directed_hausdorff(b, a))
        assert hausdorff_distance(a, b) == pytest.approx(expected, abs=1e-6)


class TestGeometricMetricRegistration:
    """Tests for geometric metric registration."""

    def test_all_registered(self) -> None:
        registry = MetricRegistry()
        expected = [
            "chamfer_distance",
            "earth_movers_distance",
            "earth_movers_distance_1d",
            "directed_hausdorff",
            "hausdorff_distance",
            "rmsd",
        ]
        for name in expected:
            assert registry.has(name), f"Metric '{name}' not registered"

    def test_geometric_domain(self) -> None:
        registry = MetricRegistry()
        geo_metrics = registry.list_by_domain("geometric")
        assert len(geo_metrics) == 6

    def test_hausdorff_is_true_metric(self) -> None:
        registry = MetricRegistry()
        hd = registry.get("hausdorff_distance")
        assert hd.properties.is_true_metric is True
        assert hd.properties.is_symmetric is True

    def test_directed_hausdorff_asymmetric(self) -> None:
        registry = MetricRegistry()
        dh = registry.get("directed_hausdorff")
        assert dh.properties.is_symmetric is False


class TestRmsd:
    """Tests for rmsd and pairwise_rmsd."""

    def test_identical_conformations_are_zero(self) -> None:
        coords = jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        assert rmsd(coords, coords) == pytest.approx(0.0, abs=1e-6)

    def test_translation_invariant(self) -> None:
        coords = jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        assert rmsd(coords, coords + 5.0) == pytest.approx(0.0, abs=1e-5)

    def test_known_value(self) -> None:
        a = jnp.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        b = jnp.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
        # After centering: a = (-1, 1), b = (-2, 2); squared diffs 1 and 1.
        assert rmsd(a, b) == pytest.approx(1.0, abs=1e-6)

    def test_mask_restricts_to_common_atoms(self) -> None:
        a = jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [9.0, 9.0, 9.0]])
        b = jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-9.0, -9.0, -9.0]])
        mask = jnp.array([True, True, False])
        assert rmsd(a, b, mask_a=mask, mask_b=mask) == pytest.approx(0.0, abs=1e-6)

    def test_no_common_atoms_is_infinite(self) -> None:
        a = jnp.zeros((2, 3))
        result = rmsd(a, a, mask_a=jnp.array([True, False]), mask_b=jnp.array([False, True]))
        assert bool(jnp.isinf(result))

    def test_pairwise_matrix_is_symmetric_with_zero_diagonal(self) -> None:
        rng = jax.random.key(0)
        coords = jax.random.normal(rng, (4, 6, 3))
        mask = jnp.ones((4, 6), dtype=bool)
        matrix = pairwise_rmsd(coords, mask)
        assert matrix.shape == (4, 4)
        assert bool(jnp.allclose(matrix, matrix.T, atol=1e-5))
        assert bool(jnp.allclose(jnp.diag(matrix), 0.0, atol=1e-5))
        assert matrix[0, 1] == pytest.approx(float(rmsd(coords[0], coords[1])), abs=1e-5)


class TestGeometricStrictDtypeAndPrecision:
    """Strict-promotion, float64 precision, overflow, and masked-NaN tests for geometric metrics."""

    @staticmethod
    def _ref_rmsd(x_in: jax.Array, y_in: jax.Array) -> jax.Array:
        cx = x_in - jnp.mean(x_in, axis=0, keepdims=True)
        cy = y_in - jnp.mean(y_in, axis=0, keepdims=True)
        return jnp.sqrt(jnp.mean(jnp.sum((cx - cy) ** 2, axis=-1)))

    def test_chamfer_and_hausdorff_exact_zero_float64_scale_and_finite_grad(self) -> None:
        """Chamfer and Hausdorff preserve float64, hit exact 0.0, scale cleanly, and have 0 grad."""
        with (
            jax.enable_x64(True),
            jax.numpy_dtype_promotion("strict"),
            jax.numpy_rank_promotion("raise"),
            jax.debug_nans(True),
            jax.debug_infs(True),
        ):
            base = jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=jnp.float64)
            pert = base + jnp.array(
                [[1e-9, 0.0, 0.0], [0.0, 1e-9, 0.0], [0.0, 0.0, 1e-9]], dtype=jnp.float64
            )
            # Identical point sets give exact 0.0 with finite zero gradient (no sqrt(eps) bias).
            assert chamfer_distance(base, base).dtype == jnp.float64
            assert float(chamfer_distance(base, base)) == 0.0
            assert float(directed_hausdorff(base, base)) == 0.0
            assert float(hausdorff_distance(base, base)) == 0.0
            grad_cd = jax.grad(chamfer_distance)(base, base)
            grad_hd = jax.grad(hausdorff_distance)(base, base)
            assert grad_cd.dtype == jnp.float64
            assert grad_hd.dtype == jnp.float64
            assert bool(jnp.all(grad_cd == 0.0))
            assert bool(jnp.all(grad_hd == 0.0))

            # 1e-9 perturbation vanishes under float32 truncation but is resolved in float64.
            expected = jnp.asarray(1e-9, dtype=jnp.float64)
            cd_val = chamfer_distance(base, pert)
            dh_val = directed_hausdorff(base, pert)
            hd_val = hausdorff_distance(base, pert)
            assert cd_val.dtype == jnp.float64
            assert dh_val.dtype == jnp.float64
            assert hd_val.dtype == jnp.float64

            def ref_cd(a_in: jax.Array, b_in: jax.Array) -> jax.Array:
                diff = a_in[:, None, :] - b_in[None, :, :]
                d = jnp.sqrt(jnp.sum(diff * diff, axis=-1))
                return jnp.asarray(0.5, dtype=a_in.dtype) * (
                    jnp.mean(jnp.min(d, axis=1)) + jnp.mean(jnp.min(d, axis=0))
                )

            def ref_dh(a_in: jax.Array, b_in: jax.Array) -> jax.Array:
                diff = a_in[:, None, :] - b_in[None, :, :]
                return jnp.max(jnp.min(jnp.sqrt(jnp.sum(diff * diff, axis=-1)), axis=1))

            def ref_hd(a_in: jax.Array, b_in: jax.Array) -> jax.Array:
                return jnp.maximum(ref_dh(a_in, b_in), ref_dh(b_in, a_in))

            assert_forward_error(
                cd_val,
                expected,
                condition=mixed_condition_number(ref_cd, base, pert),
                what="chamfer float64",
            )
            assert_forward_error(
                dh_val,
                expected,
                condition=mixed_condition_number(ref_dh, base, pert),
                what="directed_hausdorff f64",
            )
            assert_forward_error(
                hd_val,
                expected,
                condition=mixed_condition_number(ref_hd, base, pert),
                what="hausdorff float64",
            )

            # Extreme float32 scales (1e25 and 1e-25) neither overflow nor underflow via scaled_norm.
            for scale_lit in (1e25, 1e-25):
                s32 = jnp.asarray(scale_lit, dtype=jnp.float32)
                a_s = jnp.array([[0.0, 0.0], [1.0, 0.0]], dtype=jnp.float32) * s32
                b_s = jnp.array([[0.5, 0.0], [2.0, 0.0]], dtype=jnp.float32) * s32
                a_s64, b_s64 = a_s.astype(jnp.float64), b_s.astype(jnp.float64)
                assert_forward_error(
                    chamfer_distance(a_s, b_s),
                    ref_cd(a_s64, b_s64),
                    condition=mixed_condition_number(ref_cd, a_s64, b_s64),
                    what=f"chamfer scale {scale_lit}",
                )
                assert_forward_error(
                    hausdorff_distance(a_s, b_s),
                    ref_hd(a_s64, b_s64),
                    condition=mixed_condition_number(ref_hd, a_s64, b_s64),
                    what=f"hausdorff scale {scale_lit}",
                )

            # Narrow floats upcast cleanly to float32 under strict promotion.
            for narrow in (jnp.bfloat16, jnp.float16):
                a_n = jnp.array([[0.0, 0.0], [1.0, 0.0]], dtype=narrow)
                b_n = jnp.array([[0.0, 0.0], [2.0, 0.0]], dtype=narrow)
                assert chamfer_distance(a_n, b_n).dtype == jnp.float32
                assert directed_hausdorff(a_n, b_n).dtype == jnp.float32
                assert hausdorff_distance(a_n, b_n).dtype == jnp.float32

    def test_rmsd_preserves_float64_and_avoids_large_scale_overflow(self) -> None:
        """``rmsd`` preserves float64 precision and stays finite on 1e25 float32 coordinates."""
        with (
            jax.enable_x64(True),
            jax.numpy_dtype_promotion("strict"),
            jax.numpy_rank_promotion("raise"),
            jax.debug_nans(True),
            jax.debug_infs(True),
        ):
            a64 = jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=jnp.float64)
            b64 = jnp.array([[0.0, 0.0, 0.0], [1.0 + 2e-9, 0.0, 0.0]], dtype=jnp.float64)
            val64 = rmsd(a64, b64)
            assert val64.dtype == jnp.float64
            cond64 = mixed_condition_number(self._ref_rmsd, a64, b64)
            assert_forward_error(
                val64, jnp.asarray(1e-9, dtype=jnp.float64), condition=cond64, what="rmsd float64"
            )

            # Large scale (1e25 in float32): squaring directly overflows 1e50 -> inf, scaled_norm does not.
            scale = jnp.asarray(1e25, dtype=jnp.float32)
            a_big = jnp.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=jnp.float32) * scale
            b_big = jnp.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]], dtype=jnp.float32) * scale
            val_big, grad_big = jax.value_and_grad(rmsd)(a_big, b_big)
            assert val_big.dtype == jnp.float32
            assert bool(jnp.isfinite(val_big))
            assert bool(jnp.all(jnp.isfinite(grad_big)))
            a_big64, b_big64 = a_big.astype(jnp.float64), b_big.astype(jnp.float64)
            assert_forward_error(
                val_big,
                self._ref_rmsd(a_big64, b_big64),
                condition=mixed_condition_number(self._ref_rmsd, a_big64, b_big64),
                what="rmsd large-scale float32",
            )

        # Empty overlap returns inf in the matching working dtype (debug_infs off for expected inf).
        with (
            jax.enable_x64(True),
            jax.numpy_dtype_promotion("strict"),
            jax.numpy_rank_promotion("raise"),
            jax.debug_nans(True),
        ):
            a64_empty = jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=jnp.float64)
            empty64 = rmsd(
                a64_empty,
                a64_empty,
                mask_a=jnp.array([True, False]),
                mask_b=jnp.array([False, True]),
            )
            assert empty64.dtype == jnp.float64
            assert bool(jnp.isinf(empty64))

    @pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32, jnp.float64])
    def test_rmsd_and_pairwise_rmsd_masked_nonfinite_and_outlier_under_strict(
        self, dtype: jnp.dtype
    ) -> None:
        """Masked NaN, Inf, and huge finite outliers sanitize before casting under debug_nans."""
        with jax.enable_x64(True):
            # Construct fixtures outside debug_nans so NaN/Inf literals do not fault before call.
            outlier = 1e4 if dtype == jnp.float16 else 1e30
            a_raw = jnp.array(
                [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [jnp.nan, jnp.inf, 0.0], [outlier, 0.0, 0.0]],
                dtype=dtype,
            )
            b_raw = jnp.array(
                [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, jnp.nan, 0.0], [-outlier, 0.0, 0.0]],
                dtype=dtype,
            )
            mask_bool = jnp.array([True, True, False, False])
            mask_float_with_nan = jnp.array([1.0, 1.0, jnp.nan, 0.0], dtype=jnp.float32)
            confs = jnp.stack([a_raw, b_raw], axis=0)
            masks = jnp.stack([mask_bool, mask_bool], axis=0)
            expected_dtype = jnp.float64 if dtype == jnp.float64 else jnp.float32
            a_clean64 = a_raw[:2].astype(jnp.float64)
            b_clean64 = b_raw[:2].astype(jnp.float64)
            ref_val = self._ref_rmsd(a_clean64, b_clean64)
            cond_masked = mixed_condition_number(self._ref_rmsd, a_clean64, b_clean64)

            with (
                jax.numpy_dtype_promotion("strict"),
                jax.numpy_rank_promotion("raise"),
                jax.debug_nans(True),
                jax.debug_infs(True),
            ):
                # Both eager and jitted value_and_grad must stay free of convert_element_type faults.
                rmsd_vag = jax.value_and_grad(
                    lambda x: rmsd(x, b_raw, mask_a=mask_bool, mask_b=mask_bool)
                )
                for mode, fn in (("eager", rmsd_vag), ("jit", jax.jit(rmsd_vag))):
                    val, grad_a = fn(a_raw)
                    assert val.dtype == expected_dtype
                    assert bool(jnp.isfinite(val))
                    assert bool(jnp.all(jnp.isfinite(grad_a)))
                    assert bool(jnp.all(grad_a[2:] == jnp.zeros((), dtype=dtype)))
                    assert_forward_error(
                        val, ref_val, condition=cond_masked, what=f"rmsd masked {mode} {dtype}"
                    )

                # Float mask containing NaN treats NaN as False (excluded), not True.
                val_fmask = rmsd(a_raw, b_raw, mask_a=mask_float_with_nan, mask_b=mask_bool)
                assert bool(jnp.isfinite(val_fmask))
                assert_forward_error(
                    val_fmask, ref_val, condition=cond_masked, what=f"rmsd float-nan mask {dtype}"
                )

                # pairwise_rmsd sanitizes masked NaN/Inf before casting in both eager and jit AD.
                pw_vag = jax.value_and_grad(lambda c: pairwise_rmsd(c, masks)[0, 1])
                for mode, fn in (("eager", pw_vag), ("jit", jax.jit(pw_vag))):
                    mat, grad_c = fn(confs)
                    assert mat.dtype == expected_dtype
                    assert bool(jnp.isfinite(mat))
                    assert bool(jnp.all(jnp.isfinite(grad_c)))
                    assert bool(jnp.all(grad_c[:, 2:] == jnp.zeros((), dtype=dtype)))
                    assert_forward_error(
                        mat,
                        ref_val,
                        condition=cond_masked,
                        what=f"pairwise_rmsd masked {mode} {dtype}",
                    )

    def test_earth_movers_distance_p3_strict_under_x64(self) -> None:
        """``earth_movers_distance`` with ``p != 2`` traces and differentiates under x64 + strict."""
        with (
            jax.enable_x64(True),
            jax.numpy_dtype_promotion("strict"),
            jax.numpy_rank_promotion("raise"),
            jax.debug_nans(True),
            jax.debug_infs(True),
        ):
            x = jnp.array([[0.0, 0.0], [2.0, 0.0]], dtype=jnp.float32)
            y = jnp.array([[1.0, 0.0], [3.0, 0.0]], dtype=jnp.float32)
            val, grad_x = jax.value_and_grad(lambda a: earth_movers_distance(a, y, p=3.0))(x)
            assert val.dtype == jnp.float32
            assert grad_x.dtype == jnp.float32
            assert bool(jnp.all(jnp.isfinite(grad_x)))

            def ref_emd3(a_in: jax.Array, b_in: jax.Array) -> jax.Array:
                d = jnp.sqrt(jnp.sum((a_in - b_in) ** 2, axis=-1))
                return jnp.mean(d**3) ** (1.0 / 3.0)

            x64, y64 = x.astype(jnp.float64), y.astype(jnp.float64)
            assert_forward_error(
                val,
                ref_emd3(x64, y64),
                condition=mixed_condition_number(ref_emd3, x64, y64),
                what="emd p=3 strict",
            )
