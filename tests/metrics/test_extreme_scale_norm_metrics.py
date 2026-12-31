"""Extreme-scale accuracy, gradient, jit, and vmap tests for norm-type metrics (#167)."""

from __future__ import annotations

import itertools
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from calibrax.metrics.functional.distance import (
    euclidean_distance,
    mahalanobis_distance,
    minkowski_distance,
    randers_distance,
)
from calibrax.metrics.functional.divergence import (
    energy_distance,
    sliced_wasserstein,
    wasserstein_1d,
)
from calibrax.metrics.functional.geometric import earth_movers_distance
from calibrax.metrics.functional.graph import spectral_distance
from calibrax.metrics.functional.manifold import stiefel_distance
from calibrax.metrics.functional.regression import h1_error, per_sample_h1_error, rmse


_SCALES = (1e-30, 1e-20, 1.0, 1e20, 1e30)


def _check_homogeneous_value_and_grad(
    fn: Callable[[jax.Array, jax.Array], jax.Array],
    a64_np: np.ndarray,
    b64_np: np.ndarray,
    scale: float,
    label: str,
    *,
    expected_equal_grad: np.ndarray | None = None,
) -> None:
    """Check degree-1 value scaling and degree-0 gradient invariance against float64."""
    with jax.enable_x64(True):
        a64 = jnp.asarray(a64_np, jnp.float64)
        b64 = jnp.asarray(b64_np, jnp.float64)
        ref_val = np.asarray(fn(a64, b64), dtype=np.float64)
        cond_val = max(float(mixed_condition_number(fn, a64, b64)), 1.0)
        grad_fn = jax.grad(fn, argnums=0)
        ref_grad = np.asarray(grad_fn(a64, b64), dtype=np.float64)
        cond_grad = max(float(mixed_condition_number(grad_fn, a64, b64)), 1.0)

    a32 = jnp.asarray((a64_np * scale).astype(np.float32))
    b32 = jnp.asarray((b64_np * scale).astype(np.float32))
    got_val = jax.jit(fn)(a32, b32)
    assert_forward_error(got_val, ref_val * scale, condition=cond_val, what=f"{label}@{scale}")
    got_grad = jax.jit(jax.grad(fn, argnums=0))(a32, b32)
    assert_forward_error(got_grad, ref_grad, condition=cond_grad, what=f"grad({label})@{scale}")

    # Identical inputs must give 0 value and expected gradient (0 unless a linear drift is present).
    zero_val = jax.jit(fn)(a32, a32)
    assert float(zero_val) == 0.0
    equal_grad = jax.jit(jax.grad(fn, argnums=0))(a32, a32)
    if expected_equal_grad is None:
        assert bool(jnp.all(equal_grad == 0.0))
    else:
        assert_forward_error(
            equal_grad, expected_equal_grad, condition=1.0, what=f"grad({label})(a,a)@{scale}"
        )


class TestRmseExtremeScale:
    """Extreme-scale value, gradient, mask, weights, axis, and vmap tests for rmse."""

    @pytest.mark.parametrize("scale", _SCALES)
    def test_rmse_unweighted_masked_weighted_and_axis(self, scale: float) -> None:
        rng = np.random.default_rng(1670)
        p = rng.normal(size=(8, 12))
        t = rng.normal(size=(8, 12)) + 0.5
        mask = np.ones((8, 12), dtype=bool)
        mask[0, :3] = False
        weights = rng.uniform(0.2, 2.0, size=(8, 12))

        _check_homogeneous_value_and_grad(rmse, p, t, scale, "rmse")
        _check_homogeneous_value_and_grad(
            lambda a, b: rmse(a, b, mask=jnp.asarray(mask)), p, t, scale, "rmse(mask)"
        )
        _check_homogeneous_value_and_grad(
            lambda a, b: rmse(a, b, weights=jnp.asarray(weights, dtype=a.dtype)),
            p,
            t,
            scale,
            "rmse(weights)",
        )
        _check_homogeneous_value_and_grad(
            lambda a, b: rmse(a, b, axis=1, reduction="mean"), p, t, scale, "rmse(axis=1)"
        )

        # vmap across batch of problems
        p32 = jnp.asarray((p * scale).astype(np.float32))
        t32 = jnp.asarray((t * scale).astype(np.float32))
        with jax.enable_x64(True):
            ref_rows = np.asarray(
                jax.vmap(rmse)(jnp.asarray(p, jnp.float64), jnp.asarray(t, jnp.float64)),
                dtype=np.float64,
            )
        got_rows = jax.jit(jax.vmap(rmse))(p32, t32)
        assert_forward_error(got_rows, ref_rows * scale, condition=2.0, what=f"vmap(rmse)@{scale}")


class TestH1ErrorExtremeScale:
    """Extreme-scale value, gradient, quadrature weights, and vmap tests for h1_error."""

    @pytest.mark.parametrize("scale", _SCALES)
    @pytest.mark.parametrize("weighted", [False, True], ids=["uniform", "triangle"])
    def test_h1_error_uniform_and_weighted(self, scale: float, weighted: bool) -> None:
        rng = np.random.default_rng(1671)
        p = rng.normal(size=(3, 4))
        t = rng.normal(size=(3, 4)) + 0.5
        gp = rng.normal(size=(3, 4, 2))
        gt = rng.normal(size=(3, 4, 2)) + 0.25
        quad_w = np.array([-27.0, 25.0, 25.0, 25.0]) / 48.0 if weighted else None
        label = "h1_triangle" if weighted else "h1_uniform"

        with jax.enable_x64(True):
            p64, t64 = jnp.asarray(p, jnp.float64), jnp.asarray(t, jnp.float64)
            gp64, gt64 = jnp.asarray(gp, jnp.float64), jnp.asarray(gt, jnp.float64)
            w64 = None if quad_w is None else jnp.asarray(quad_w, jnp.float64)

            def _fn64(a: jax.Array, b: jax.Array, ga: jax.Array, gb: jax.Array) -> jax.Array:
                return h1_error(a, b, ga, gb, quadrature_weights=w64)

            ref_val = np.asarray(_fn64(p64, t64, gp64, gt64), dtype=np.float64)
            cond_val = max(float(mixed_condition_number(_fn64, p64, t64, gp64, gt64)), 1.0)
            ref_g = np.asarray(jax.grad(lambda a: _fn64(a, t64, gp64, gt64))(p64), dtype=np.float64)
            cond_g = max(
                float(mixed_condition_number(jax.grad(lambda a: _fn64(a, t64, gp64, gt64)), p64)),
                1.0,
            )

        p32 = jnp.asarray((p * scale).astype(np.float32))
        t32 = jnp.asarray((t * scale).astype(np.float32))
        gp32 = jnp.asarray((gp * scale).astype(np.float32))
        gt32 = jnp.asarray((gt * scale).astype(np.float32))
        w32 = None if quad_w is None else jnp.asarray(quad_w, jnp.float32)

        got_val = jax.jit(lambda a, b, ga, gb: h1_error(a, b, ga, gb, quadrature_weights=w32))(
            p32, t32, gp32, gt32
        )
        assert_forward_error(got_val, ref_val * scale, condition=cond_val, what=f"{label}@{scale}")
        got_g = jax.jit(jax.grad(lambda a: h1_error(a, t32, gp32, gt32, quadrature_weights=w32)))(
            p32
        )
        assert_forward_error(got_g, ref_g, condition=cond_g, what=f"grad({label})@{scale}")

        # Identical inputs -> 0 value and 0 gradient
        assert bool(
            jnp.all(per_sample_h1_error(p32, p32, gp32, gp32, quadrature_weights=w32) == 0.0)
        )
        z_g = jax.jit(jax.grad(lambda a: h1_error(a, p32, gp32, gp32, quadrature_weights=w32)))(p32)
        assert bool(jnp.all(z_g == 0.0))


class TestDistanceAndManifoldExtremeScale:
    """Extreme-scale value, gradient, jit, and vmap tests for remaining norm metrics."""

    @pytest.mark.parametrize("scale", _SCALES)
    def test_euclidean_minkowski_mahalanobis_randers(self, scale: float) -> None:
        rng = np.random.default_rng(1672)
        a = rng.normal(size=(6, 5))
        b = rng.normal(size=(6, 5)) + 0.5
        raw_p = rng.normal(size=(5, 5))
        prec = raw_p @ raw_p.T + 2.0 * np.eye(5)
        direction = np.array([1.0, -0.5, 0.25, 0.0, 0.75])

        _check_homogeneous_value_and_grad(euclidean_distance, a, b, scale, "euclidean")
        for order in (1.5, 2.0, 3.0):
            _check_homogeneous_value_and_grad(
                lambda x, y, p_ord=order: minkowski_distance(x, y, p=p_ord),
                a,
                b,
                scale,
                f"minkowski(p={order})",
            )
        _check_homogeneous_value_and_grad(mahalanobis_distance, a, b, scale, "mahalanobis(I)")
        _check_homogeneous_value_and_grad(
            lambda x, y: mahalanobis_distance(x, y, precision_matrix=jnp.asarray(prec, x.dtype)),
            a,
            b,
            scale,
            "mahalanobis(P)",
        )
        expected_randers_equal_grad = np.broadcast_to(
            -0.5 * (direction / np.linalg.norm(direction)) / a.shape[0], a.shape
        )
        _check_homogeneous_value_and_grad(
            lambda x, y: randers_distance(
                x, y, direction=jnp.asarray(direction, x.dtype), magnitude=0.5
            ),
            a,
            b,
            scale,
            "randers",
            expected_equal_grad=expected_randers_equal_grad,
        )

        # vmap across batches
        a32 = jnp.asarray((a * scale).astype(np.float32))
        b32 = jnp.asarray((b * scale).astype(np.float32))
        got_vmap = jax.jit(jax.vmap(euclidean_distance))(a32, b32)
        with jax.enable_x64(True):
            ref_vmap = np.asarray(
                jax.vmap(euclidean_distance)(
                    jnp.asarray(a, jnp.float64), jnp.asarray(b, jnp.float64)
                ),
                dtype=np.float64,
            )
        assert_forward_error(
            got_vmap, ref_vmap * scale, condition=2.0, what=f"vmap(euclidean)@{scale}"
        )

    @pytest.mark.parametrize("scale", _SCALES)
    def test_spectral_stiefel_emd_and_sliced_wasserstein(self, scale: float) -> None:
        rng = np.random.default_rng(1673)
        raw_a = rng.uniform(0.2, 1.0, size=(6, 6))
        raw_b = rng.uniform(0.2, 1.0, size=(6, 6))
        adj_a = 0.5 * (raw_a + raw_a.T) * (1.0 - np.eye(6))
        adj_b = 0.5 * (raw_b + raw_b.T) * (1.0 - np.eye(6))
        _check_homogeneous_value_and_grad(spectral_distance, adj_a, adj_b, scale, "spectral")

        u = np.linalg.qr(rng.normal(size=(6, 3)))[0]
        v = np.linalg.qr(rng.normal(size=(6, 3)))[0]
        _check_homogeneous_value_and_grad(stiefel_distance, u, v, scale, "stiefel")

        pts_x = rng.normal(size=(8, 3))
        pts_y = rng.normal(size=(8, 3)) + 0.5
        for order in (1.0, 2.0):
            _check_homogeneous_value_and_grad(
                lambda x, y, p_ord=order: earth_movers_distance(x, y, p=p_ord),
                pts_x,
                pts_y,
                scale,
                f"emd(p={order})",
            )
            _check_homogeneous_value_and_grad(
                lambda x, y, p_ord=order: sliced_wasserstein(
                    x, y, key=jax.random.key(167), num_projections=32, p=p_ord
                ),
                pts_x,
                pts_y,
                scale,
                f"sliced_wasserstein(p={order})",
            )


class TestHighOrderPowerAndAnisotropicPrecision:
    """High-order Lp scaling, anisotropic precision, empty-input, and tiled energy tests."""

    @pytest.mark.parametrize("largest", [1e-30, 0.9, 1.9])
    @pytest.mark.parametrize("p", [64.0, 160.0])
    def test_minkowski_high_order_value_and_gradient(self, largest: float, p: float) -> None:
        """Minkowski distance scales by exact max magnitude so high ``p`` stays accurate."""
        base = np.array([1.0, 0.5, 0.25], dtype=np.float64)
        a32 = jnp.asarray((largest * base).astype(np.float32), dtype=jnp.float32)
        b32 = jnp.zeros_like(a32)
        # Closed form in float64 on exact float32 inputs:
        # d = s * (1 + r1^p + r2^p)^(1/p), grad_i = (r_i / (1 + sum r^p)^(1/p))^(p - 1).
        a64 = np.asarray(a32, dtype=np.float64)
        s64 = float(np.max(np.abs(a64)))
        ratios = np.abs(a64) / s64
        sum_pow = float(np.sum(ratios**p))
        ref_val = s64 * (sum_pow ** (1.0 / p))
        ref_grad = np.sign(a64) * (ratios ** (p - 1.0)) * (sum_pow ** (1.0 / p - 1.0))

        fn = lambda x, y: minkowski_distance(x, y, p=p)  # noqa: E731
        got_val = jax.jit(fn)(a32, b32)
        got_grad = jax.jit(jax.grad(fn, argnums=0))(a32, b32)
        assert_forward_error(got_val, ref_val, condition=1.0, what=f"minkowski({largest}, p={p})")
        assert_forward_error(
            got_grad, ref_grad, condition=p, what=f"grad(minkowski)({largest}, p={p})"
        )

    def test_emd_wasserstein_and_sliced_wasserstein_high_order(self) -> None:
        """High-order EMD, 1D Wasserstein, and closely spaced sliced Wasserstein stay accurate."""
        # earth_movers_distance at p=160 with largest difference 0.9
        x_emd_np = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
        y_emd_np = x_emd_np + np.array([[0.9, 0.0], [0.45, 0.0], [0.225, 0.0]], dtype=np.float64)
        x_emd32 = jnp.asarray(x_emd_np.astype(np.float32))
        y_emd32 = jnp.asarray(y_emd_np.astype(np.float32))
        with jax.enable_x64(True):
            x_emd64 = jnp.asarray(np.asarray(x_emd32, dtype=np.float64))
            y_emd64 = jnp.asarray(np.asarray(y_emd32, dtype=np.float64))
            ref_emd = np.asarray(earth_movers_distance(x_emd64, y_emd64, p=160.0), dtype=np.float64)
        got_emd = jax.jit(lambda a, b: earth_movers_distance(a, b, p=160.0))(x_emd32, y_emd32)
        assert_forward_error(got_emd, ref_emd, condition=2.0, what="emd(0.9, p=160)")

        # wasserstein_1d at order=160 with largest difference 0.9
        p_w_np = np.array([0.0, 1.0, 2.0], dtype=np.float64)
        q_w_np = np.array([0.9, 1.45, 2.225], dtype=np.float64)
        p_w32 = jnp.asarray(p_w_np.astype(np.float32))
        q_w32 = jnp.asarray(q_w_np.astype(np.float32))
        with jax.enable_x64(True):
            p_w64 = jnp.asarray(np.asarray(p_w32, dtype=np.float64))
            q_w64 = jnp.asarray(np.asarray(q_w32, dtype=np.float64))
            ref_w1d = np.asarray(wasserstein_1d(p_w64, q_w64, order=160.0), dtype=np.float64)
        got_w1d = jax.jit(lambda a, b: wasserstein_1d(a, b, order=160.0))(p_w32, q_w32)
        assert_forward_error(got_w1d, ref_w1d, condition=2.0, what="wasserstein_1d(order=160)")

        # sliced_wasserstein at p=32 with clouds 1e-3 apart
        rng = np.random.default_rng(1679)
        x_sw_np = rng.normal(size=(16, 4))
        y_sw_np = x_sw_np + 1e-3
        x_sw32 = jnp.asarray(x_sw_np.astype(np.float32))
        y_sw32 = jnp.asarray(y_sw_np.astype(np.float32))
        key = jax.random.key(1679)
        with jax.enable_x64(True):
            x_sw64 = jnp.asarray(np.asarray(x_sw32, dtype=np.float64))
            y_sw64 = jnp.asarray(np.asarray(y_sw32, dtype=np.float64))

            def _sw64(a: jax.Array, b: jax.Array) -> jax.Array:
                return sliced_wasserstein(a, b, key=key, num_projections=32, p=32.0)

            ref_sw = np.asarray(_sw64(x_sw64, y_sw64), dtype=np.float64)
            cond_sw = max(float(mixed_condition_number(_sw64, x_sw64, y_sw64)), 1.0)
        got_sw = jax.jit(
            lambda a, b: sliced_wasserstein(a, b, key=key, num_projections=32, p=32.0)
        )(x_sw32, y_sw32)
        assert_forward_error(
            got_sw, ref_sw, condition=cond_sw, what="sliced_wasserstein(1e-3, p=32)"
        )

    def test_mahalanobis_anisotropic_precision_matrix(self) -> None:
        """Anisotropic precision diag(1e30, 1e-20) must not underflow the small eigenvalue."""
        prec = jnp.diag(jnp.array([1e30, 1e-20], dtype=jnp.float32))
        a = jnp.array([0.0, 1.0], dtype=jnp.float32)
        b = jnp.array([0.0, 0.0], dtype=jnp.float32)
        got = jax.jit(lambda x, y: mahalanobis_distance(x, y, precision_matrix=prec))(a, b)
        assert_forward_error(got, 1e-10, condition=1.0, what="mahalanobis(diag(1e30, 1e-20))")

    def test_empty_sample_sets_raise_clear_value_error(self) -> None:
        """Empty sample sets in EMD and sliced Wasserstein raise a clear ValueError."""
        empty_2d = jnp.zeros((0, 3), dtype=jnp.float32)
        with pytest.raises(ValueError, match="at least one sample"):
            earth_movers_distance(empty_2d, empty_2d)
        with pytest.raises(ValueError, match="at least one sample"):
            sliced_wasserstein(empty_2d, empty_2d, key=jax.random.key(0))

    def test_energy_distance_chunked_non_divisible_matches_unchunked(self) -> None:
        """Tiled energy_distance matches full evaluation on non-divisible block sizes."""
        rng = np.random.default_rng(1680)
        x = jnp.asarray(rng.normal(size=(10, 4)).astype(np.float32))
        y = jnp.asarray((rng.normal(size=(7, 4)) + 0.3).astype(np.float32))
        with jax.enable_x64(True):
            x64 = jnp.asarray(np.asarray(x, dtype=np.float64))
            y64 = jnp.asarray(np.asarray(y, dtype=np.float64))
            ref_val = np.asarray(energy_distance(x64, y64), dtype=np.float64)
            cond_val = max(float(mixed_condition_number(energy_distance, x64, y64)), 1.0)
            ref_grad = np.asarray(jax.grad(energy_distance, argnums=0)(x64, y64), dtype=np.float64)
            cond_grad = max(
                float(mixed_condition_number(jax.grad(energy_distance, argnums=0), x64, y64)), 1.0
            )
        got_val = jax.jit(lambda a, b: energy_distance(a, b, chunk_size=3))(x, y)
        got_grad = jax.jit(jax.grad(lambda a, b: energy_distance(a, b, chunk_size=3), argnums=0))(
            x, y
        )
        assert_forward_error(got_val, ref_val, condition=cond_val, what="chunked energy val")
        assert_forward_error(got_grad, ref_grad, condition=cond_grad, what="chunked energy grad")

    @pytest.mark.parametrize("cluster_distance", [1.0, 100.0, 10000.0])
    @pytest.mark.parametrize("p", [3.0, 9.0, 64.0, 160.0])
    def test_emd_clustered_points_high_order_matches_brute_force_permutations(
        self,
        cluster_distance: float,
        p: float,
    ) -> None:
        """Clustered point sets at high ``p`` find the true optimal matching without underflow."""
        rng = np.random.default_rng(1681 + int(cluster_distance) + int(p))
        all_perms = np.asarray(list(itertools.permutations(range(6))), dtype=np.int64)
        rows = np.arange(6)
        for case_idx in range(12):
            c0 = np.zeros(3, dtype=np.float64)
            c1 = np.array([cluster_distance, 0.0, 0.0], dtype=np.float64)
            x_np = np.vstack(
                [
                    c0 + 0.05 * rng.standard_normal((3, 3)),
                    c1 + 0.05 * rng.standard_normal((3, 3)),
                ]
            )
            if case_idx < 6:
                y_np = np.vstack(
                    [
                        c0 + 0.05 * rng.standard_normal((3, 3)),
                        c1 + 0.05 * rng.standard_normal((3, 3)),
                    ]
                )
            else:
                # Move one point across clusters so one matched pair spans cluster_distance.
                y_np = np.vstack(
                    [
                        c0 + 0.05 * rng.standard_normal((2, 3)),
                        c1 + 0.05 * rng.standard_normal((4, 3)),
                    ]
                )
            x32 = jnp.asarray(x_np.astype(np.float32), dtype=jnp.float32)
            y32 = jnp.asarray(y_np.astype(np.float32), dtype=jnp.float32)
            x64 = np.asarray(x32, dtype=np.float64)
            y64 = np.asarray(y32, dtype=np.float64)
            dists = np.linalg.norm(x64[:, None, :] - y64[None, :, :], axis=-1)
            # Evaluate every permutation's exact Lp mean via max-scaled powers in float64.
            matched = dists[rows[None, :], all_perms]  # (720, 6)
            m_max = np.max(matched, axis=1, keepdims=True)
            safe_max = np.where(m_max > 0.0, m_max, 1.0)
            perm_vals = (np.mean((matched / safe_max) ** p, axis=1) ** (1.0 / p)) * m_max[:, 0]
            ref_val = float(np.min(perm_vals))

            got = earth_movers_distance(x32, y32, p=p)
            assert_forward_error(
                got,
                ref_val,
                condition=10.0,
                what=f"emd cluster dist={cluster_distance} p={p} case={case_idx}",
            )
