"""Tests for unbalanced Sinkhorn optimal transport plan and divergence."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from substrax.testing.accuracy import assert_forward_error
from substrax.testing.compiles import expect_compiles

from calibrax.metrics import MetricRegistry
from calibrax.metrics.functional.divergence import (
    sinkhorn_divergence,
    unbalanced_sinkhorn_divergence,
    unbalanced_sinkhorn_plan,
)


def _unrolled_uot_ref(
    x_in: jax.Array,
    y_in: jax.Array,
    mu_in: jax.Array,
    nu_in: jax.Array,
    *,
    eps_v: jax.Array,
    rho_v: jax.Array,
) -> jax.Array:
    """Direct unrolled log-domain UOT fixed-point reference for exact AD verification."""
    tau_v = rho_v / (rho_v + eps_v)
    c = jnp.asarray(0.5, dtype=x_in.dtype) * jnp.sum(
        jnp.square(x_in[:, None, :] - y_in[None, :, :]), axis=-1
    )
    log_mu, log_nu = jnp.log(mu_in), jnp.log(nu_in)
    f = jnp.zeros_like(mu_in)
    g = jnp.zeros_like(nu_in)

    def _step(
        carry: tuple[jax.Array, jax.Array], _: None
    ) -> tuple[tuple[jax.Array, jax.Array], None]:
        _f_c, g_c = carry
        f_n = (
            -tau_v
            * eps_v
            * jax.scipy.special.logsumexp((g_c[None, :] - c) / eps_v + log_nu[None, :], axis=1)
        )
        g_n = (
            -tau_v
            * eps_v
            * jax.scipy.special.logsumexp((f_n[:, None] - c) / eps_v + log_mu[:, None], axis=0)
        )
        return (f_n, g_n), None

    (f_s, g_s), _ = jax.lax.scan(_step, (f, g), None, length=120)
    return (
        -rho_v * jnp.sum(mu_in * jnp.expm1(-f_s / rho_v))
        - rho_v * jnp.sum(nu_in * jnp.expm1(-g_s / rho_v))
        - eps_v
        * jnp.sum(
            mu_in[:, None] * nu_in[None, :] * jnp.expm1((f_s[:, None] + g_s[None, :] - c) / eps_v)
        )
    )


class TestUnbalancedSinkhorn:
    """Verify KL-relaxed unbalanced Sinkhorn primal KKT, debiased divergence, and AD."""

    def test_zero_on_identical_nonnegative_measures_and_positive_on_mass_mismatch(self) -> None:
        """Debiased unbalanced Sinkhorn divergence is 0 at x==y and > 0 for unequal total mass."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            x = jnp.array([[0.0, 0.0], [1.0, 0.5], [2.0, -0.5]], dtype=jnp.float64)
            w = jnp.array([0.4, 1.2, 0.7], dtype=jnp.float64)
            d_same = unbalanced_sinkhorn_divergence(
                x,
                x,
                mu=w,
                nu=w,
                regularization=0.1,
                rho=1.0,
                max_iter=500,
                threshold=1e-12,
            )
            u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
            assert abs(float(d_same)) <= 30.0 * float(jnp.sum(w)) * u_64

            # Different total mass on the same support: must stay strictly > 0 (Sejourne Eq. 9).
            d_mass = unbalanced_sinkhorn_divergence(
                x,
                x,
                mu=w,
                nu=2.0 * w,
                regularization=0.1,
                rho=0.5,
                max_iter=500,
                threshold=1e-12,
            )
            assert float(d_mass) > 0.05

            # Symmetry S(mu, nu) == S(nu, mu).
            y = jnp.array([[0.5, 0.2], [1.8, 0.9], [2.5, -0.1]], dtype=jnp.float64)
            v = jnp.array([0.8, 0.3, 1.5], dtype=jnp.float64)
            d_xy = unbalanced_sinkhorn_divergence(
                x,
                y,
                mu=w,
                nu=v,
                regularization=0.15,
                rho=0.8,
                max_iter=500,
                threshold=1e-12,
            )
            d_yx = unbalanced_sinkhorn_divergence(
                y,
                x,
                mu=v,
                nu=w,
                regularization=0.15,
                rho=0.8,
                max_iter=500,
                threshold=1e-12,
            )
            assert_forward_error(d_xy, d_yx, condition=10.0, what="unbalanced Sinkhorn symmetry")

    def test_recovers_balanced_sinkhorn_as_rho_grows_and_satisfies_uot_kkt(self) -> None:
        """Large rho converges to balanced Sinkhorn; finite rho satisfies exact KKT optimality."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            x = jnp.array([[0.0], [1.0], [2.5]], dtype=jnp.float64)
            y = jnp.array([[0.3], [1.4], [2.2]], dtype=jnp.float64)
            a = jnp.array([0.2, 0.5, 0.3], dtype=jnp.float64)
            b = jnp.array([0.35, 0.25, 0.4], dtype=jnp.float64)
            diff = x[:, None, :] - y[None, :, :]
            cost = jnp.asarray(0.5, dtype=jnp.float64) * jnp.sum(diff * diff, axis=-1)

            eps = 0.2
            rho = 0.7
            plan = unbalanced_sinkhorn_plan(
                cost,
                mu=a,
                nu=b,
                epsilon=eps,
                rho=rho,
                max_iter=1000,
                threshold=1e-13,
            )
            # Exact UOT KKT condition:
            # P_ij = a_i b_j exp((f_i + g_j - C_ij) / eps) and
            # f_i = -rho log((P 1)_i / a_i), g_j = -rho log((P^T 1)_j / b_j).
            row_sum = jnp.sum(plan, axis=1)
            col_sum = jnp.sum(plan, axis=0)
            f_kkt = -rho * jnp.log(row_sum / a)
            g_kkt = -rho * jnp.log(col_sum / b)
            plan_kkt = (
                a[:, None] * b[None, :] * jnp.exp((f_kkt[:, None] + g_kkt[None, :] - cost) / eps)
            )
            assert_forward_error(plan, plan_kkt, condition=50.0, what="UOT KKT optimality")

            # Large rho -> balanced Sinkhorn divergence on identical 0.5*||x-y||^2 cost scale.
            # Compare against balanced sinkhorn_divergence (whose cost is ||x-y||^2, i.e. 2x our
            # 0.5*||x-y||^2 convention, so halving regularization matches the scaled problem).
            bal = sinkhorn_divergence(
                x / jnp.sqrt(jnp.asarray(2.0, dtype=jnp.float64)),
                y / jnp.sqrt(jnp.asarray(2.0, dtype=jnp.float64)),
                regularization=eps,
                max_iter=1000,
                threshold=1e-12,
            )
            unbal_mid = unbalanced_sinkhorn_divergence(
                x, y, regularization=eps, rho=20.0, max_iter=2000, threshold=1e-10
            )
            unbal_large = unbalanced_sinkhorn_divergence(
                x, y, regularization=eps, rho=100.0, max_iter=4000, threshold=1e-10
            )
            # Monotone convergence toward balanced Sinkhorn as rho increases.
            assert abs(float(unbal_large) - float(bal)) < abs(float(unbal_mid) - float(bal))
            assert abs(float(unbal_large) - float(bal)) < 2e-2

    def test_implicit_ad_matches_unrolled_fixed_point_and_single_jit_compile(self) -> None:
        """Envelope-theorem grad and plan implicit JVP match unrolled references under strict."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            x0 = jnp.array([[0.1, 0.2], [1.1, -0.3], [2.0, 0.4]], dtype=jnp.float64)
            y0 = jnp.array([[0.4, -0.1], [1.5, 0.2], [2.2, 0.8]], dtype=jnp.float64)
            a0 = jnp.array([0.5, 1.0, 0.8], dtype=jnp.float64)
            b0 = jnp.array([0.7, 0.6, 0.9], dtype=jnp.float64)

            @jax.jit
            def div_fn(x: jax.Array, a: jax.Array) -> jax.Array:
                return unbalanced_sinkhorn_divergence(
                    x,
                    y0,
                    mu=a,
                    nu=b0,
                    regularization=0.25,
                    rho=0.8,
                    max_iter=800,
                    threshold=1e-12,
                )

            val1 = jax.block_until_ready(div_fn(x0, a0))
            assert bool(jnp.isfinite(val1))
            x1 = x0 + jnp.asarray(0.05, dtype=jnp.float64)
            a1 = a0 * jnp.asarray(1.1, dtype=jnp.float64)
            with expect_compiles(0):
                _ = jax.block_until_ready(div_fn(x1, a1))

            gx, ga = jax.grad(div_fn, argnums=(0, 1))(x0, a0)
            gx_fwd, ga_fwd = jax.jacfwd(div_fn, argnums=(0, 1))(x0, a0)
            assert_forward_error(gx, gx_fwd, condition=10.0, what="UOT div grad vs jacfwd (x)")
            assert_forward_error(ga, ga_fwd, condition=10.0, what="UOT div grad vs jacfwd (a)")

            # Unrolled primal-dual reference via direct log-domain fixed-point iterations
            # verifies envelope-theorem gradients independently to machine precision (no FD noise).
            eps_v = jnp.asarray(0.25, dtype=jnp.float64)
            rho_v = jnp.asarray(0.8, dtype=jnp.float64)

            def _unrolled_div(x_in: jax.Array, a_in: jax.Array) -> jax.Array:
                diff_m = jnp.sum(a_in) - jnp.sum(b0)
                return (
                    _unrolled_uot_ref(x_in, y0, a_in, b0, eps_v=eps_v, rho_v=rho_v)
                    - jnp.asarray(0.5, dtype=jnp.float64)
                    * (
                        _unrolled_uot_ref(x_in, x_in, a_in, a_in, eps_v=eps_v, rho_v=rho_v)
                        + _unrolled_uot_ref(y0, y0, b0, b0, eps_v=eps_v, rho_v=rho_v)
                    )
                    + jnp.asarray(0.125, dtype=jnp.float64) * diff_m * diff_m
                )

            gx_ref, ga_ref = jax.grad(_unrolled_div, argnums=(0, 1))(x0, a0)
            assert_forward_error(gx, gx_ref, condition=100.0, what="UOT div grad vs unrolled (x)")
            assert_forward_error(ga, ga_ref, condition=100.0, what="UOT div grad vs unrolled (a)")

            # Implicit JVP through unbalanced_sinkhorn_plan matches unrolled plan grad & jacfwd.
            def plan_loss(x: jax.Array) -> jax.Array:
                diff = x[:, None, :] - y0[None, :, :]
                cost_mat = jnp.asarray(0.5, dtype=x.dtype) * jnp.sum(diff * diff, axis=-1)
                p = unbalanced_sinkhorn_plan(
                    cost_mat,
                    mu=a0,
                    nu=b0,
                    epsilon=0.25,
                    rho=0.8,
                    max_iter=800,
                    threshold=1e-14,
                )
                weights_mat = jnp.arange(1, 10, dtype=jnp.float64).reshape(3, 3)
                return jnp.sum(weights_mat * p)

            gp_rev = jax.grad(plan_loss)(x0)
            gp_fwd = jax.jacfwd(plan_loss)(x0)
            assert_forward_error(
                gp_rev, gp_fwd, condition=20.0, what="UOT plan implicit jacrev vs jacfwd"
            )
            # Independent unrolled fixed-point plan gradient (avoids while_loop FD noise).
            weights_mat = jnp.arange(1, 10, dtype=jnp.float64).reshape(3, 3)

            def _unrolled_plan_loss(x_in: jax.Array) -> jax.Array:
                diff = x_in[:, None, :] - y0[None, :, :]
                cost_mat = jnp.asarray(0.5, dtype=x_in.dtype) * jnp.sum(diff * diff, axis=-1)
                tau_v = rho_v / (rho_v + eps_v)
                log_a, log_b = jnp.log(a0), jnp.log(b0)
                f_u = jnp.zeros(a0.shape, dtype=jnp.float64)
                g_u = jnp.zeros(b0.shape, dtype=jnp.float64)
                for _ in range(300):
                    f_u = (
                        -tau_v
                        * eps_v
                        * jax.nn.logsumexp(log_b[None, :] + (g_u[None, :] - cost_mat) / eps_v, 1)
                    )
                    g_u = (
                        -tau_v
                        * eps_v
                        * jax.nn.logsumexp(log_a[:, None] + (f_u[:, None] - cost_mat) / eps_v, 0)
                    )
                p_u = jnp.exp(
                    log_a[:, None]
                    + log_b[None, :]
                    + (f_u[:, None] + g_u[None, :] - cost_mat) / eps_v
                )
                return jnp.sum(weights_mat * p_u)

            gp_unrolled = jax.grad(_unrolled_plan_loss)(x0)
            assert_forward_error(
                gp_rev,
                gp_unrolled,
                condition=20.0,
                what="UOT plan implicit grad vs unrolled fixed-point",
            )

    def test_registry_entry_and_validation_errors(self) -> None:
        """unbalanced_sinkhorn_divergence is registered and rejects invalid hyperparameters."""
        registry = MetricRegistry()
        assert registry.has("unbalanced_sinkhorn_divergence")
        c = jnp.ones((3, 3), dtype=jnp.float32)
        with pytest.raises(ValueError, match="epsilon"):
            unbalanced_sinkhorn_plan(c, epsilon=0.0)
        with pytest.raises(ValueError, match="rho_a"):
            unbalanced_sinkhorn_plan(c, rho=-1.0)
        with pytest.raises(ValueError, match="max_iter"):
            unbalanced_sinkhorn_plan(c, max_iter=0)
        with pytest.raises(ValueError, match="non-empty"):
            unbalanced_sinkhorn_plan(jnp.zeros((0, 3), dtype=jnp.float32))
        with pytest.raises(ValueError, match="at least one point"):
            unbalanced_sinkhorn_divergence(
                jnp.zeros((0, 2), dtype=jnp.float32), jnp.ones((2, 2), dtype=jnp.float32)
            )

    def test_rectangular_batched_asymmetric_empty_measure_mixed_dtype_and_nan_poisoning(
        self,
    ) -> None:
        """Covers tall-Schur n>m, 3D batches, rho_a!=rho_b, empty mu, dtype symmetry, and NaN AD."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            # Tall matrix (n_rows=4 > n_cols=2) exercises column-side Schur branch & rho_a!=rho_b.
            c_tall = jnp.array([[0.1, 0.9], [0.4, 0.3], [0.8, 0.2], [1.2, 0.5]], dtype=jnp.float64)
            mu_tall = jnp.array([0.4, 0.6, 0.5, 0.3], dtype=jnp.float64)
            nu_tall = jnp.array([0.8, 0.7], dtype=jnp.float64)
            p_tall = unbalanced_sinkhorn_plan(
                c_tall,
                mu=mu_tall,
                nu=nu_tall,
                epsilon=0.2,
                rho_a=0.5,
                rho_b=1.5,
                max_iter=800,
                threshold=1e-14,
            )
            assert p_tall.shape == (4, 2)
            w_tall = jnp.arange(1, 9, dtype=jnp.float64).reshape(4, 2)

            def _tall_loss(c_in: jax.Array) -> jax.Array:
                p = unbalanced_sinkhorn_plan(
                    c_in,
                    mu=mu_tall,
                    nu=nu_tall,
                    epsilon=0.2,
                    rho_a=0.5,
                    rho_b=1.5,
                    max_iter=800,
                    threshold=1e-14,
                )
                return jnp.sum(p * w_tall)

            assert_forward_error(
                jax.grad(_tall_loss)(c_tall),
                jax.jacfwd(_tall_loss)(c_tall),
                condition=20.0,
                what="tall Schur rev vs fwd",
            )

            # 3D batched unbalanced_sinkhorn_plan matches per-slice plans.
            c_batch = jnp.stack([c_tall, c_tall * jnp.asarray(1.3, dtype=jnp.float64)])
            p_batch = unbalanced_sinkhorn_plan(
                c_batch,
                mu=mu_tall,
                nu=nu_tall,
                epsilon=0.2,
                rho_a=0.5,
                rho_b=1.5,
                max_iter=800,
                threshold=1e-14,
            )
            assert p_batch.shape == (2, 4, 2)
            assert_forward_error(p_batch[0], p_tall, condition=10.0, what="batched plan slice 0")

            # Empty measure boundary (mu=0, nu>0) is strictly positive; (0, 0) is exact 0.
            x_pts = jnp.array([[0.0], [1.0]], dtype=jnp.float64)
            z_w = jnp.zeros((2,), dtype=jnp.float64)
            pos_w = jnp.array([0.4, 0.6], dtype=jnp.float64)
            d_empty_pos = unbalanced_sinkhorn_divergence(
                x_pts, x_pts, mu=z_w, nu=pos_w, regularization=0.2, rho=1.0, threshold=1e-12
            )
            d_empty_empty = unbalanced_sinkhorn_divergence(
                x_pts, x_pts, mu=z_w, nu=z_w, regularization=0.2, rho=1.0, threshold=1e-12
            )
            assert float(d_empty_pos) > 0.0
            assert float(d_empty_empty) == 0.0

            # Mixed-dtype point clouds promote symmetrically to float64 regardless of arg order.
            x_f32 = jnp.array([[0.1], [0.9]], dtype=jnp.float32)
            y_f64 = jnp.array([[0.2], [1.1]], dtype=jnp.float64)
            d_32_64 = unbalanced_sinkhorn_divergence(
                x_f32, y_f64, regularization=0.2, rho=1.0, threshold=1e-14
            )
            d_64_32 = unbalanced_sinkhorn_divergence(
                y_f64, x_f32, regularization=0.2, rho=1.0, threshold=1e-14
            )
            assert d_32_64.dtype == jnp.float64
            assert d_64_32.dtype == jnp.float64
            assert_forward_error(d_32_64, d_64_32, condition=10.0, what="mixed-dtype symmetry")

        # Unconverged (max_iter=1) and invalid (mu < 0) solves poison primal, grad, AND jacfwd.
        with jax.enable_x64(True):
            c_small = jnp.array([[0.1, 1.5], [1.2, 0.2]], dtype=jnp.float64)
            mu_ok = jnp.array([0.6, 0.4], dtype=jnp.float64)
            nu_ok = jnp.array([0.5, 0.5], dtype=jnp.float64)

            def _plan_underbudget(c_in: jax.Array) -> jax.Array:
                return jnp.sum(
                    unbalanced_sinkhorn_plan(
                        c_in, mu=mu_ok, nu=nu_ok, epsilon=0.05, rho=1.0, max_iter=1, threshold=1e-14
                    )
                )

            assert bool(jnp.isnan(_plan_underbudget(c_small)))
            assert bool(jnp.all(jnp.isnan(jax.grad(_plan_underbudget)(c_small))))
            assert bool(jnp.all(jnp.isnan(jax.jacfwd(_plan_underbudget)(c_small))))

            x_s = jnp.array([[0.0], [1.0]], dtype=jnp.float64)
            y_s = jnp.array([[0.3], [1.4]], dtype=jnp.float64)

            def _div_underbudget(x_in: jax.Array) -> jax.Array:
                return unbalanced_sinkhorn_divergence(
                    x_in,
                    y_s,
                    mu=mu_ok,
                    nu=nu_ok,
                    regularization=0.05,
                    rho=1.0,
                    max_iter=1,
                    threshold=1e-14,
                )

            assert bool(jnp.isnan(_div_underbudget(x_s)))
            assert bool(jnp.all(jnp.isnan(jax.grad(_div_underbudget)(x_s))))
            assert bool(jnp.all(jnp.isnan(jax.jacfwd(_div_underbudget)(x_s))))

            mu_neg = jnp.array([-0.5, 1.0], dtype=jnp.float64)

            def _div_neg(x_in: jax.Array) -> jax.Array:
                return unbalanced_sinkhorn_divergence(
                    x_in, y_s, mu=mu_neg, nu=nu_ok, regularization=0.2, rho=1.0
                )

            assert bool(jnp.isnan(_div_neg(x_s)))
            assert bool(jnp.all(jnp.isnan(jax.grad(_div_neg)(x_s))))
            assert bool(jnp.all(jnp.isnan(jax.jacfwd(_div_neg)(x_s))))
